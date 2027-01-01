"""関数解析I 第5章「L^p 空間」の検算と、軟化子の誤差の数値実験。

目的    : 本文と解答に現れる数値、有限個で確かめられる反例、恒等式を再計算し、assert で判定する。
使い方  : python verify/check_ch05.py    （不一致なら非0で終了する。数秒）
          python verify/check_ch05.py coords    （図 5.1 の座標を表示する）
乱数    : 使わない（したがって sim_ch05.py は作っていない）。
注意    : ここで調べるのは有限個の値だけで、定理の証明の代わりにはならない。

数値実験（表 5.2、図 5.1）
  問い      : 軟化した関数の誤差 e(eps) = ||rho_eps * u - u||_2 は、eps とともにどの速さで減るか。
  関数      : u1 = 1_(0,1)、u2 = max(0, 1-|x|)、u3 = max(0, 1-x^2)^3。rho は本文の軟化子（1次元）。
  段階      : eps = 0.2, 0.1, 0.05, 0.025。
  計算      : 畳み込みと L^2 ノルムを、折れ目で区間を分けたガウス・ルジャンドル求積で直接計算する（理論の式は使わない）。
  理論値    : u1 は (2 A_2 eps)^(1/2)、u2 は (6 B_2)^(1/2) eps^(3/2)（どちらも等式）、
              u3 は e(eps)/eps^2 -> (m_2/2) ||u3''||_2（極限）。本文の命題「軟化の誤差の速さ」。
  合否の基準（誤差 e(eps) を計算する前に決めた）
              (a) u1、u2 は、4段階とも理論値との相対誤差が 1e-6 以下。
              (b) u3 は、eps=0.025 で e/eps^2 と極限の相対誤差が 1e-2 以下で、その相対誤差は eps とともに減る。
  失敗条件  : 格子の幅を eps にとって和で畳み込みを計算すると、eps を小さくしても誤差が 0 に近づかない（下で確かめる）。
"""
import math
import platform
import re
import sys
from pathlib import Path

import numpy as np
import scipy
import sympy as sp
from scipy.integrate import quad

done = []
TEX = Path(__file__).resolve().parents[1] / "parts"


def ok(name):
    done.append(name)
    print(f"ok  {name}")


GLX, GLW = np.polynomial.legendre.leggauss(60)


def nodes(breaks, m):
    """breaks で分けた各区間を m 等分したガウス・ルジャンドル点と重み"""
    xs, ws = [], []
    for a, b in zip(breaks[:-1], breaks[1:]):
        e = np.linspace(a, b, m + 1)
        for p, q in zip(e[:-1], e[1:]):
            xs.append((p + q) / 2 + (q - p) / 2 * GLX)
            ws.append((q - p) / 2 * GLW)
    return np.concatenate(xs), np.concatenate(ws)


def raw(t):
    t = np.asarray(t, dtype=float)
    s = 1 - t * t
    return np.where(s > 0, np.exp(-1 / np.where(s > 0, s, 1.0)), 0.0)


X0, W0 = nodes([-1, 1], 20)
Z = float(np.sum(W0 * raw(X0)))
C = 1 / Z


def rho(t):
    return C * raw(t)


m2 = float(np.sum(W0 * X0**2 * rho(X0)))
assert abs(quad(lambda t: float(raw(t)), -1, 1, epsabs=1e-13)[0] - Z) < 1e-10
assert abs(np.sum(W0 * X0 * rho(X0))) < 1e-14


def cumulative(s):
    """R(s) = int_{-1}^s rho"""
    s = np.atleast_1d(s).astype(float)
    out = np.where(s >= 1, 1.0, 0.0)
    for i, q in enumerate(s):
        if -1 < q < 1:
            x, w = nodes([-1, q], 6)
            out[i] = np.sum(w * rho(x))
    return out


def efun(s):
    """E(s) = int rho(t) (s-t)^+ dt - s^+"""
    s = np.atleast_1d(s).astype(float)
    out = np.zeros_like(s)
    for i, q in enumerate(s):
        if -1 < q < 1:
            x, w = nodes([-1, q], 6)
            out[i] = np.sum(w * rho(x) * (q - x)) - max(q, 0.0)
    return out


xs, ws = nodes([-1, 0, 1], 4)
A2 = float(np.sum(ws * (cumulative(xs) - (xs > 0)) ** 2))
B2 = float(np.sum(ws * efun(xs) ** 2))
c1, c2 = math.sqrt(2 * A2), math.sqrt(6 * B2)
x = sp.symbols("x", real=True)
u3s = (1 - x**2) ** 3
n3 = sp.integrate(sp.diff(u3s, x, 2) ** 2, (x, -1, 1))
assert n3 == sp.Rational(1024, 35)
for k in range(3):  # u3 は C^2 級（端点で 0,1,2 階の導関数が 0、3階は 0 でない）
    assert sp.diff(u3s, x, k).subs(x, 1) == 0
assert sp.diff(u3s, x, 3).subs(x, 1) != 0
c3 = m2 / 2 * math.sqrt(float(n3))
print(f"    c={C:.6f} m2={m2:.6f} A2={A2:.6f} B2={B2:.7f} c1={c1:.5f} c2={c2:.5f} c3={c3:.5f}")
ok("軟化子の定数（1/c = 0.443994、m_2 = 0.158114）と ||u3''||_2^2 = 1024/35")


# ------------------------------------------------ 数値実験：誤差の直接計算
FUNCS = {
    "u1": (lambda y: ((y > 0) & (y < 1)).astype(float), [0.0, 1.0]),
    "u2": (lambda y: np.maximum(0, 1 - np.abs(y)), [-1.0, 0.0, 1.0]),
    "u3": (lambda y: np.maximum(0, 1 - y * y) ** 3, [-1.0, 1.0]),
}


def conv_at(u, kinks, eps, xq):
    """(rho_eps * u)(x) = int rho(t) u(x - eps t) dt を、折れ目 t=(x-kink)/eps で分けて計算"""
    out = np.empty_like(xq)
    for i, xx in enumerate(xq):
        br = sorted({-1.0, 1.0, *[(xx - k) / eps for k in kinks if abs(xx - k) < eps]})
        t, w = nodes(br, 5)
        out[i] = np.sum(w * rho(t) * u(xx - eps * t))
    return out


def error(name, eps):
    u, kinks = FUNCS[name]
    br = sorted({b for k in kinks for b in (k - eps, k, k + eps)} | ({0.0} if name == "u3" else set()))
    xq, wq = nodes(br, 3)
    return math.sqrt(np.sum(wq * (conv_at(u, kinks, eps, xq) - u(xq)) ** 2))


EPS = (0.2, 0.1, 0.05, 0.025)
err = {f: [error(f, e) for e in EPS] for f in FUNCS}
for e, a, b, d in zip(EPS, err["u1"], err["u2"], err["u3"]):
    print(f"    eps={e:<6} {a:.5f} {b:.6f} {d:.7f}  e3/eps^2={d/e**2:.5f}")
for f in FUNCS:
    print("    order", f, [f"{math.log2(p/q):.3f}" for p, q in zip(err[f][:-1], err[f][1:])])
for i, e in enumerate(EPS):
    assert abs(err["u1"][i] / (c1 * e**0.5) - 1) < 1e-6
    assert abs(err["u2"][i] / (c2 * e**1.5) - 1) < 1e-6
rel = [abs(d / e**2 / c3 - 1) for e, d in zip(EPS, err["u3"])]
assert rel[-1] < 1e-2 and all(p > q for p, q in zip(rel[:-1], rel[1:]))
ok("実験 (a) u1 は eps^{1/2}、u2 は eps^{3/2} の等式。(b) u3 は eps^2 倍の極限")

# 失敗例：格子の幅 = eps（rho(±1)=0 なので、t=0 の1点だけが残る）
for e in EPS:
    grid = e * np.arange(-3, 4)
    assert math.isclose(np.sum(rho(grid / e) / e) * e, float(rho(0)))
assert 0.8285 < float(rho(0)) < 0.8287
ok("失敗例：幅 eps の格子では重みの和が rho(0) = 0.829 になる")

# 本文の表と照合する
tex = (TEX / "ch05.tex").read_text(encoding="utf-8")
rows = re.findall(r"^\$(0\.\d+)\$ & \$([\d.]+)\$ & \$([\d.]+)\$ & \$([\d.]+)\$ & \$([\d.]+)\$ \\\\", tex, re.M)
assert [float(r[0]) for r in rows] == list(EPS), rows
for i, r in enumerate(rows):
    want = (f"{err['u1'][i]:.4f}", f"{err['u2'][i]:.5f}", f"{err['u3'][i]:.6f}", f"{err['u3'][i]/EPS[i]**2:.4f}")
    assert r[1:] == want, (r, want)
ok("本文の表 5.2 の数値")


def printed(pattern, value):
    """本文から pattern の数値を1つだけ読み取り、value を同じ桁に丸めた値と比べる"""
    hit = re.findall(pattern, tex)
    assert len(hit) == 1, (pattern, hit)
    digits = len(hit[0].split(".")[1])
    assert hit[0] == f"{value:.{digits}f}", (pattern, hit[0], value)


NUM = r"(\d+\.\d+)"
printed(r"\$c\\fallingdotseq" + NUM + r"\$", C)
printed(r"\$m_2\\fallingdotseq" + NUM + r"\$", m2)
printed(r"\$\(2A_2\)\^\{1/2\}\\fallingdotseq" + NUM + r"\$", c1)
printed(r"\$\(6B_2\)\^\{1/2\}\\fallingdotseq" + NUM + r"\$", c2)
printed(r"\\frac\{m_2\}2\\norm\{u_3''\}_2\\fallingdotseq" + NUM + r"\$", c3)
printed(r"\$\\rho\(0\)u\(x\)\\fallingdotseq" + NUM + r"\\,u\(x\)\$", float(rho(0)))
assert tex.count(r"$\norm{u_3''}_2^2=\frac{1024}{35}$") == 1
ok("本文の例5.25 の定数（c、m_2、2つの係数、u_3 の極限、rho(0)）")


def moll_coords(e):
    """図 5.1 の左：u1 の軟化の折れ線の座標"""
    s = np.linspace(-1, 1, 21)
    r = cumulative(s)
    return [(-0.6, 0.0), *[(e * a, b) for a, b in zip(s, r)],
            *[(1 - e * a, b) for a, b in zip(s[::-1], r[::-1])], (1.6, 0.0)]


def plot_points(style):
    """addplot[style] の座標を読む"""
    hit = re.findall(r"\\addplot\[" + re.escape(style) + r"\] coordinates \{([^}]*)\};", tex)
    assert len(hit) == 1, (style, len(hit))
    return np.array([[float(a), float(b)] for a, b in re.findall(r"\(([-\d.]+),([-\d.]+)\)", hit[0])])


for e, style in ((0.3, "bkblue,thick,dashed"), (0.1, "bkred,thick")):
    got, want = plot_points(style), np.array(moll_coords(e))
    assert got.shape == want.shape, (style, got.shape, want.shape)
    assert np.max(np.abs(got[:, 0] - want[:, 0])) < 5.1e-4 and np.max(np.abs(got[:, 1] - want[:, 1])) < 5.1e-5
marks = ("only marks,mark=*,black,mark size=1.7pt", "only marks,mark=square*,bkblue,mark size=1.7pt",
         "only marks,mark=triangle*,bkred,mark size=2.1pt")
for col, style in enumerate(marks, start=1):  # 点は表 5.2 と同じ値
    assert np.array_equal(plot_points(style), np.array([[float(r[0]), float(r[col])] for r in rows]))
lines = re.findall(r"samples=2[^\]]*\] \{(\d\.\d+)\*x\^([\d.]+)\};", tex)
assert lines == [(f"{c1:.5f}", "0.5"), (f"{c2:.5f}", "1.5"), (f"{c3:.5f}", "2")], lines
ok("本文の図 5.1 の座標（左の2本の曲線、右の点と3本の線の係数）")

if len(sys.argv) > 1 and sys.argv[1] == "coords":
    for e in (0.3, 0.1):
        print(e, "".join(f"({p:.3f},{q:.4f})" for p, q in moll_coords(e)))

# ------------------------------------------------ 5.1 節
z = sp.symbols("z", positive=True)
assert sp.integrate(z ** sp.Rational(-1, 4), (z, 0, 1)) == sp.Rational(4, 3)
assert sp.sqrt(sp.integrate(z ** sp.Rational(-1, 2), (z, 0, 1))) == sp.sqrt(2) and 4 / 3 <= math.sqrt(2)
assert r"$\int_0^1x^{-1/4}dx=\frac43$、$\norm f_2=(\int_0^1x^{-1/2}dx)^{1/2}=\sqrt2$" in tex
ok("例5.3：4/3 <= sqrt 2")
for p in (0.25, 0.5, 0.9):
    half = 0.5 ** (1 / p)
    assert 1 > 2 * half and math.isclose(1 / (2 * half), 2 ** (1 / p - 1))  # ||f+g|| = 2^{1/p-1}(||f||+||g||)
ok("0<p<1 で ||f+g||_p / (||f||_p+||g||_p) = 2^{1/p-1} > 1")
j, p_ = sp.symbols("j p", positive=True)
y = sp.symbols("y", positive=True)
for pp in (1, 2, 5):
    assert sp.simplify(sp.integrate((1 - j * y) ** pp, (y, 0, 1 / j)) - 1 / (j * (pp + 1))) == 0
ok("境界で 1 となる u_j のノルム ||u_j||_p^p = 1/(j(p+1))")

# ------------------------------------------------ 5.4 節の反例
assert 2 * sp.integrate((1 + z) ** -2, (z, 0, sp.oo)) == 2 and sp.integrate(1 / (1 + z), (z, 0, sp.oo)) == sp.oo
assert r"$\int_\R(1+\abs x)^{-2}dx=2$" in tex
ok("反例5.16：g の2乗の積分は 2、g の積分は発散する")
for q in np.linspace(-1.5, 2.5, 81):  # (1/2)1_(-1,1) * 1_(0,1)
    val = max(0.0, min(q + 1, 1) - max(q - 1, 0)) / 2
    want = (q + 1) / 2 if -1 <= q <= 0 else 0.5 if 0 <= q <= 1 else (2 - q) / 2 if 1 <= q <= 2 else 0.0
    assert math.isclose(val, want, abs_tol=1e-12)
ok("反例5.20(1)：折れ線の式")

# ------------------------------------------------ 5.5、5.6 節の反例（区間の長さと高さだけで決まる）
for p, q in ((1, 2), (2, 3), (1.5, 6)):
    J = np.array([10.0, 1e3, 1e6])
    assert np.allclose(J * J ** (-1.0), 1)  # j^{-1/p}1_(0,j) の p 乗積分
    qn = J ** (1 / q - 1 / p)
    assert np.all(np.diff(qn) < 0) and qn[-1] < 0.11
    assert np.allclose((J ** (1 / q)) ** q / J, 1)  # j^{1/q}1_(0,1/j) の q 乗積分
    pn = (J ** (p / q) / J) ** (1 / p)
    assert np.all(np.diff(pn) < 0) and pn[-1] < 0.11
ok("5.6 節：L^q 収束と L^p 収束の反例のノルム（j=10, 1e3, 1e6）")
for k in range(0, 9):  # タイプライター列：同じ k の区間が (0,1] を1回ずつ覆う
    pts = np.linspace(1e-4, 1, 997)
    cover = sum(((m / 2**k < pts) & (pts <= (m + 1) / 2**k)).astype(int) for m in range(2**k))
    assert np.all(cover == 1)
ok("5.6 節：タイプライター列の区間は、段ごとに (0,1] をちょうど1回覆う")
a = 0.75
for N in (10, 100):
    assert quad(lambda t: t ** (-a), 1 / N, 1)[0] < 4 and math.isclose(
        quad(lambda t: t ** (-2 * a), 1 / N, 1)[0], 2 * (math.sqrt(N) - 1), rel_tol=1e-6)
ok("5.5 節：x^{-3/4} は (0,1) で L^1 に入り L^2 に入らない（切断した積分）")

# ------------------------------------------------ 5.7 節
for h in (0.3, 0.01):
    t = np.linspace(0, 2 * np.pi, 200001)
    for jj, kk in ((1, 2), (3, 7), (10, 11)):
        g = (np.sin(jj * t) - np.sin(kk * t)) ** 2
        assert math.isclose(scipy.integrate.trapezoid(g, t), 2 * np.pi, rel_tol=1e-9)
ok("5.7 節：||sin jx - sin kx||_2^2 = 2 pi")

# ------------------------------------------------ 演習
f = lambda t: 1 / (math.sqrt(t) * (1 + t))
val = 2 * (quad(lambda s: 2 / (1 + s * s), 0, np.inf)[0])  # x=s^2
assert math.isclose(val, 2 * math.pi, rel_tol=1e-10)
g2 = 2 * 2 * quad(lambda s: 1 / (1 + s) ** 2, 0, np.inf)[0]  # x=e^s
assert math.isclose(math.sqrt(g2), 2, rel_tol=1e-9)
ok("演習5.2：||f||_1 = 2 pi、||g||_2 = 2")
tent = sp.integrate(x**2, (x, 0, 1)) * 2
assert tent == sp.Rational(2, 3)
gx = np.linspace(0, 1, 2001)
assert abs(np.convolve(np.ones(2000), np.ones(2000)).max() / 2000 - 1) < 1e-12
ok("演習5.3、5.12：||1_(0,1)*1_(0,1)||_2^2 = 2/3")
for p in (1, 2, 3.5):  # 演習5.9
    for e in (0.5, 0.1):
        one = 2 * quad(lambda s: ((e - s) / (2 * e)) ** p, 0, e)[0]
        assert math.isclose(2 * one, 2 ** (2 - p) * e / (p + 1), rel_tol=1e-9)
v = u3s
e_ = sp.symbols("e", positive=True)
V = sp.integrate(v, x)
avg = sp.series((V.subs(x, x + e_) - V.subs(x, x - e_)) / (2 * e_) - v, e_, 0, 3).removeO()
assert sp.simplify(avg / e_**2 - sp.diff(v, x, 2) / 6) == 0
ok("演習5.9：移動平均の誤差 (2^{2-p} eps/(p+1))^{1/p} と、滑らかな関数での係数 1/6")
t = np.linspace(0, 2 * np.pi, 200001)
for jj, kk in ((1, 2), (3, 8), (20, 21)):
    d = np.abs(np.sin(jj * t) - np.sin(kk * t))
    assert scipy.integrate.trapezoid(d, t) >= math.pi
ok("演習5.7：||sin jx - sin kx||_1 >= pi")
for p, q in ((4 / 3, 4 / 3), (1.2, 1.5), (2, 1.1)):  # 演習5.12 の指数
    r = 1 / (1 / p + 1 / q - 1)
    p1, q1 = p * r / (r - p), q * r / (r - q)
    assert r > max(p, q) and math.isclose(1 / r + 1 / p1 + 1 / q1, 1)
    assert math.isclose((1 - p / r) * p1, p) and math.isclose((1 - q / r) * q1, q)
xx = np.linspace(-6, 6, 4001)
dx = xx[1] - xx[0]
F, G = np.exp(-np.abs(xx)), np.maximum(0, 1 - xx**2)
H = np.convolve(F, G, "same") * dx
nm = lambda w, s: (np.sum(np.abs(w) ** s) * dx) ** (1 / s)
for p, q in ((4 / 3, 4 / 3), (1.2, 1.5)):
    r = 1 / (1 / p + 1 / q - 1)
    assert nm(H, r) <= nm(F, p) * nm(G, q)
ok("演習5.12：3つの指数の関係と、数値例での不等式")
w = lambda s: math.exp(-s * s / 2)
for dl in (1.0, 0.25):
    for s in (0.0, 0.7, 2.0):
        lhs = quad(lambda q: math.cos(q * s) * math.exp(-dl * q * q / 2), -60, 60, limit=400)[0] / (2 * math.pi)
        assert math.isclose(lhs, math.exp(-s * s / (2 * dl)) / math.sqrt(2 * math.pi * dl), abs_tol=1e-9)
herm = [sp.Integer(1), x, x**2 - 1, x**3 - 3 * x]
gauss = sp.exp(-(x**2) / 2)
for i, hi in enumerate(herm):
    for k, hk in enumerate(herm):
        val = sp.integrate(hi * hk * gauss, (x, -sp.oo, sp.oo))
        assert sp.simplify(val - (sp.sqrt(2 * sp.pi) * sp.factorial(i) if i == k else 0)) == 0
ok("演習5.14：与えた積分の公式と、エルミート多項式の直交性（次数3まで）")
for k in range(4):  # x=e^s。山の中心 s=k のまわりで積分する
    val = quad(lambda s: math.sin(2 * math.pi * s) * math.exp(k * s - s * s / 2), k - 12, k + 12, limit=400)[0]
    assert abs(val) < 1e-8 * math.exp(k * k / 2)
ok("演習5.14(4)：sin(2 pi log x) と x^k の内積が 0（k=0,...,3）")

print(f"\n{len(done)} 項目すべて一致。Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}, SymPy {sp.__version__}")
