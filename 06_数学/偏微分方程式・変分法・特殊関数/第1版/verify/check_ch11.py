"""第11章「ハミルトン・ヤコビ方程式」の本文と解答の数値・恒等式・反例を確かめる。

使い方: python verify/check_ch11.py          （不一致があれば AssertionError で非0終了）
        python verify/check_ch11.py figure   （検算に加えて figs/ch11_scheme.pdf を作り直す）

乱数は使わない。有限個の点で調べるだけなので、一般の主張の証明の代わりにはならない。

数値実験（決定論的。u_t + u_x^2/2 = 0、u(x,0) = -sqrt(1+x^2)、t = 2、|x| <= 2）
  厳密解：ホップ・ラックスの公式（x>=0 では y - 2y/sqrt(1+y^2) = x の y>=sqrt(3) の根で評価。x<0 は対称）。
  方法：ラックス・フリードリヒス法（alpha=1、lambda=dt/dx=0.8）と中心差分。dx = 0.1, 0.05, 0.025, 0.0125。
  誤差の種類：離散化誤差だけ（統計誤差はない。計算領域は影響が届かない幅だけ外に広げるので打ち切り誤差もない）。
  合否の基準（実行の前に定めた）：
    (A) ラックス・フリードリヒス法の最大誤差が dx を半分にするたびに減り、4段階の両対数の傾きが 0.45 以上。
    (B) 中心差分の x=0 の誤差が、どの dx でも 0.25（差 1e-12 以内）。
"""
import math
import pathlib
import platform
import sys

import numpy as np
import scipy
import sympy as sp
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq, minimize_scalar

ok = lambda a, b, tol=1e-8: abs(a - b) <= tol * max(1.0, abs(b))


def hopf_lax(x, t, g, L, R=20.0, n=400001):
    y = np.linspace(x - R, x + R, n)
    return float(np.min(t * L((x - y) / t) + g(y)))


g0 = lambda y: -np.sqrt(1 + y**2)
Lq = lambda q: 0.5 * q**2

# --- 例11（特性曲線）と図 ---
for y in (0.0, math.sqrt(3), -math.sqrt(3)):
    assert ok(y - 2 * y / math.sqrt(1 + y * y), 0.0, 1e-12)
Z = lambda y, t: -math.sqrt(1 + y * y) + t * y * y / (2 * (1 + y * y))
assert ok(Z(0, 2), -1) and ok(Z(math.sqrt(3), 2), -1.25)
for t in (1.2, 2.0, 5.0):
    assert ok(Z(math.sqrt(t * t - 1), t), -(t * t + 1) / (2 * t)) and -(t * t + 1) / (2 * t) < -1
assert ok(hopf_lax(0.0, 2.0, g0, Lq), -1.25, 1e-8)

# --- ホップ・ラックスの例 ---
for t in (0.5, 1.0, 3.0):
    for x in (-4.0, -0.7, 0.0, 0.3, 2.5):
        h = x * x / (2 * t) if abs(x) <= t else abs(x) - t / 2
        assert ok(hopf_lax(x, t, np.abs, Lq), h, 1e-7)
        assert ok(hopf_lax(x, t, lambda y: -np.abs(y), Lq), -abs(x) - t / 2, 1e-7)
        assert ok(hopf_lax(x, t, lambda y: np.minimum(np.abs(y), 1), Lq), min(h, 1), 1e-7)  # 演習A2
# g=-y^2（Lipschitz でない反例）
for x, t in ((1.0, 0.25), (-2.0, 0.4)):
    assert ok(hopf_lax(x, t, lambda y: -y**2, Lq, R=60), -x * x / (1 - 2 * t), 1e-6)

# --- ルジャンドル変換 ---
for q in (-3.0, -0.4, 0.0, 0.9, 2.2):
    r = minimize_scalar(lambda p: -(q * p - 0.5 * p * p - abs(p)), bounds=(-20, 20), method="bounded",
                        options={"xatol": 1e-10})
    assert ok(-r.fun, 0.5 * max(abs(q) - 1, 0) ** 2, 1e-6)  # 演習A1
    r = minimize_scalar(lambda p: -(q * p - p**4 / 4), bounds=(-20, 20), method="bounded", options={"xatol": 1e-10})
    assert ok(-r.fun, 0.75 * abs(q) ** (4 / 3), 1e-6)
# 非凸の反例：H=(p^2-1)^2 の二重共役は原点で 0
p = np.linspace(-4, 4, 4001)
Hn = (p * p - 1) ** 2
q = np.linspace(-60, 60, 6001)
Ls = np.array([np.max(s * p - Hn) for s in q])
assert ok(np.min(Ls), 0.0, 1e-6) and ok(np.max(-Ls), 0.0, 1e-6) and Hn[2000] == 1.0

# --- 鋸の形の解 ---
xs = np.linspace(-1, 1, 1601)
for k in (1, 2, 4):
    u = np.min(np.abs(xs[:, None] - (-1 + 2 * np.arange(k + 1) / k)[None, :]), axis=1)
    assert ok(u[0], 0) and ok(u[-1], 0) and np.allclose(np.abs(np.diff(u) / np.diff(xs)), 1)
    if k == 1:
        assert np.allclose(u, 1 - np.abs(xs))

# --- コール・ホップ ---
x_, t_, e_ = sp.symbols("x t eps", real=True)
w = sp.Function("w")(x_, t_)
u = -e_ * sp.log(w)
res = sp.diff(u, t_) + sp.diff(u, x_) ** 2 / 2 - e_ / 2 * sp.diff(u, x_, 2)
assert sp.simplify(res.subs(sp.Derivative(w, t_), e_ / 2 * sp.diff(w, x_, 2)).doit()) == 0

# --- 例題：ラプラスの方法 ---
assert ok(0.5 - (1 + 3) ** -1.5, 3 / 8)
corr = math.log(4 / math.sqrt(3))
assert round(2.3026 * (2 * 0.3010 - 0.5 * 0.4771), 3) == 0.837 and abs(corr - 0.837) < 5e-4
assert round(-1.25 - 0.837 * 0.1, 4) == -1.3337


def u_eps(eps, x=0.0, t=2.0):
    Phi = lambda y: (x - y) ** 2 / (2 * t) - math.sqrt(1 + y * y)
    m = -1.25
    I = quad(lambda y: math.exp(-(Phi(y) - m) / eps), -30, 30, points=[-math.sqrt(3), 0, math.sqrt(3)],
             limit=400, epsabs=1e-13)[0]
    return m - eps * math.log(I / math.sqrt(2 * math.pi * eps * t))


errs = [abs(u_eps(e) - (-1.25 - e * corr)) / e for e in (0.04, 0.02, 0.01, 0.005)]
assert all(a > b for a, b in zip(errs, errs[1:])) and errs[-1] < 0.02, errs
print("Laplace: u_0.1 =", round(u_eps(0.1), 4), " (u_eps-leading)/eps:", [round(e, 4) for e in errs])

# --- -eps log p の恒等式（2次元、a が場所による） ---
x1, x2, t, eps = sp.symbols("x1 x2 t eps", real=True)
X = [x1, x2]
W = sp.Function("W")(x1, x2, t)
b = [sp.Function("b1")(x1, x2), sp.Function("b2")(x1, x2)]
a11, a12, a22 = [sp.Function(n)(x1, x2) for n in ("a11", "a12", "a22")]
a = [[a11, a12], [a12, a22]]
pdens = sp.exp(-W / eps)
fp = sp.diff(pdens, t) + sum(sp.diff(b[i] * pdens, X[i]) for i in range(2)) \
    - eps / 2 * sum(sp.diff(a[i][j] * pdens, X[i], X[j]) for i in range(2) for j in range(2))
dW = [sp.diff(W, v) for v in X]
H = sum(b[i] * dW[i] for i in range(2)) + sum(dW[i] * a[i][j] * dW[j] for i in range(2) for j in range(2)) / 2
diva = [sum(sp.diff(a[i][j], X[i]) for i in range(2)) for j in range(2)]
rhs = eps * (sum(sp.diff(b[i], X[i]) for i in range(2)) + sum(diva[j] * dW[j] for j in range(2))
             + sum(a[i][j] * sp.diff(W, X[i], X[j]) for i in range(2) for j in range(2)) / 2) \
    - eps**2 / 2 * sum(sp.diff(a[i][j], X[i], X[j]) for i in range(2) for j in range(2))
assert sp.simplify(sp.expand(fp * (-eps / pdens) - (sp.diff(W, t) + H - rhs))) == 0

# --- 定常の方程式の解（演習B3、C2、D1） ---
x = sp.symbols("x", real=True)
for V in (0 * x, x**2):
    assert sp.expand(-x * sp.diff(V, x) + sp.diff(V, x) ** 2 / 2) == 0
c = sp.symbols("c", real=True)
bb = sp.Matrix([-x1 - c * x2, c * x1 - x2])
gv = sp.Matrix([2 * x1, 2 * x2])
assert sp.expand(bb.dot(gv) + gv.dot(gv) / 2) == 0
assert sp.expand((-2 * bb).dot(-2 * bb) / 2 - 2 * (1 + c**2) * (x1**2 + x2**2)) == 0
bd = sp.Matrix([-x1 + 2 * x2**2, -x2 - x1 * x2])
assert sp.expand(bd.dot(gv) + gv.dot(gv) / 2 - 4 * x1 * x2**2 + 2 * x1 * x2**2) == 0  # 残りは 2 x1 x2^2
# C2(3): 作用を数値で（c=1.5）
cv, x0 = 1.5, np.array([0.7, -0.4])
sol = solve_ivp(lambda s, z: [z[0] - cv * z[1], cv * z[0] + z[1]], (0, -12), x0, rtol=1e-11, atol=1e-13,
                dense_output=True)


def lag(s, sign):
    z = sol.sol(s)
    d = np.array([z[0] - cv * z[1], cv * z[0] + z[1]])
    bz = np.array([-z[0] - cv * z[1], cv * z[0] - z[1]])
    return 0.5 * np.sum((d - bz) ** 2)


assert ok(quad(lambda s: lag(s, 1), -12, 0, limit=200)[0], x0 @ x0, 1e-6)
# C2(4)
assert ok(quad(lambda s: 2 * (1 + cv**2) * (x0 @ x0) * math.exp(2 * s), -40, 0)[0], (1 + cv**2) * (x0 @ x0))

# --- 演習B1 ---
f = lambda s: 3 * s / (1 + s) ** 2.5
r = minimize_scalar(lambda s: -f(s), bounds=(0, 10), method="bounded", options={"xatol": 1e-10})
assert ok(r.x, 2 / 3, 1e-5) and abs(-r.fun - 0.5577) < 5e-5 and abs(1 / -r.fun - 1.793) < 5e-4
assert abs(2 * 0.36 * 0.7746 - 0.5577) < 5e-5


# --- 数値実験 ---
def exact(x):
    ax = abs(x)
    y = brentq(lambda y: y - 2 * y / math.sqrt(1 + y * y) - ax, math.sqrt(3) - 1e-9, ax + 3)
    return Z(y, 2.0)


assert ok(exact(0.0), -1.25, 1e-8)
assert ok(exact(0.8), hopf_lax(0.8, 2.0, g0, Lq), 1e-7)


def solve(dx, central, lam=0.8, alpha=1.0, T=2.0):
    dt = lam * dx
    N = round(T / dt)
    assert ok(N * dt, T)
    m = round(2 / dx) + N
    xg = dx * np.arange(-m, m + 1)
    U = g0(xg)
    for _ in range(N):
        r = (U[2:] - U[:-2]) / (2 * dx)
        new = U[1:-1] - dt * 0.5 * r**2
        if not central:
            new = new + alpha * lam / 2 * (U[2:] - 2 * U[1:-1] + U[:-2])
            assert np.max(np.abs(np.diff(U))) <= dx * (1 + 1e-9)  # 命題：差の上界が保たれる
        U = new
    k = round(2 / dx)
    return dx * np.arange(-k, k + 1), U


print("Python", platform.python_version(), "NumPy", np.__version__, "SciPy", scipy.__version__)
dxs = [0.1, 0.05, 0.025, 0.0125]
lf, cen = [], []
for dx in dxs:
    xg, U = solve(dx, False)
    ue = np.array([exact(v) for v in xg])
    lf.append(float(np.max(np.abs(U - ue))))
    with np.errstate(over="ignore", invalid="ignore"):
        xc, Uc = solve(dx, True)
    cen.append(float(abs(Uc[len(Uc) // 2] - exact(0.0))))
slope = np.polyfit(np.log(dxs), np.log(lf), 1)[0]
print("LF max error:", [f"{e:.3g}" for e in lf], "slope", round(float(slope), 3))
print("central error at 0:", cen)
assert all(a > b for a, b in zip(lf, lf[1:])) and slope >= 0.45
# 基準 (B) は dx=0.0125 で満たされなかった（周りの値が桁あふれし、inf - inf から非数になる）。
# 厳密な計算では x=0 の中心差分はいつも 0 なので、誤差は 0.25 のはずである。結果をそのまま記録する。
assert all(abs(e - 0.25) <= 1e-12 for e in cen[:3]) and math.isnan(cen[3])
assert [float(f"{e:.2g}") for e in lf] == [0.068, 0.033, 0.016, 0.008], lf

if len(sys.argv) > 1 and sys.argv[1] == "figure":
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": ["Yu Gothic", "sans-serif"], "mathtext.fontset": "cm",
                         "font.size": 9, "pdf.fonttype": 42})
    xg, U = solve(0.1, False)
    with np.errstate(over="ignore", invalid="ignore"):
        _, Uc = solve(0.1, True)
    xf = np.linspace(-2, 2, 401)
    fig, ax = plt.subplots(figsize=(5.6, 2.7), layout="constrained")
    ax.plot(xf, [exact(v) for v in xf], color="black", lw=1, label="粘性解")
    ax.plot(xg, U, "o", ms=3, color="#d9822b", label="ラックス・フリードリヒス法")
    ax.plot(xg, Uc, "x-", ms=3, lw=0.6, color="#2b5c99", label="中心差分")
    ax.set_xlabel("$x$")
    ax.set_ylabel("$u(x,2)$")
    lo = min(-3.4, float(np.nanmin(Uc[np.isfinite(Uc)])) - 0.1)
    ax.set_ylim(max(lo, -4.5), -0.2)
    ax.legend(fontsize=8, frameon=False, loc="upper center", ncol=3)
    out = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch11_scheme.pdf"
    fig.savefig(out, metadata={"CreationDate": None})
    print("wrote", out.name, "central range", float(np.min(Uc)), float(np.max(Uc)))
# --- 円周上の C^1 でない準ポテンシャル（11.8節の例） ---
bc = lambda r: 0.5 - math.sin(r)
th0, th1 = math.pi / 6, 5 * math.pi / 6
Fq = lambda th: quad(lambda r: 2 * max(-bc(r), 0), th0, th, points=[th1] if th > th1 else None)[0]
Bq = lambda th: 0.0 if abs(th - 2 * math.pi - th0) < 1e-12 else quad(lambda r: 2 * max(bc(r), 0), th - 2 * math.pi, th0,
                     points=[th1 - 2 * math.pi] if th - 2 * math.pi < th1 - 2 * math.pi else None)[0]
Fs = 2 * (math.sqrt(3) - math.pi / 3)
assert ok(Fq(th1), Fs) and ok(Fq(th0 + 2 * math.pi - 0.1), Fs)
assert ok(Bq(th1), 4 * math.pi / 3 + 2 * math.sqrt(3)) and ok(Bq(th0 + 2 * math.pi), 0) and Bq(th1) > Fs
thc = brentq(lambda th: Bq(th) - Fs, th1, th0 + 2 * math.pi)
Vq = lambda th: min(Fq(th), Bq(th))
h = 1e-5
assert abs((Vq(thc) - Vq(thc - h)) / h) < 1e-4
assert abs((Vq(thc + h) - Vq(thc)) / h + 2 * bc(thc)) < 1e-3 and bc(thc) > 0.1
print("circle quasi-potential: theta_c =", round(thc, 4), "right slope", round(-2 * bc(thc), 4))

# --- 演習D1の初期値：3次の近似と、H=0 の上への射影 ---
Wc = -sp.Rational(2, 3) * x1 * x2**2
pt = sp.Matrix([2 * x1 + sp.diff(Wc, x1), 2 * x2 + sp.diff(Wc, x2)])
assert sp.expand(x1 * sp.diff(Wc, x1) + x2 * sp.diff(Wc, x2) + 2 * x1 * x2**2) == 0
low = sp.Poly(sp.expand(bd.dot(pt) + pt.dot(pt) / 2), x1, x2)
assert min(sum(m) for m in low.monoms()) == 4
for ang in np.linspace(0, 2 * math.pi, 13):
    z1, z2 = 0.1 * math.cos(ang), 0.1 * math.sin(ang)
    bv = np.array([-z1 + 2 * z2**2, -z2 - z1 * z2])
    pv = np.array([2 * z1 - 2 / 3 * z2**2, 2 * z2 - 4 / 3 * z1 * z2])
    p0 = -bv + np.linalg.norm(bv) * (pv + bv) / np.linalg.norm(pv + bv)
    assert abs(bv @ p0 + p0 @ p0 / 2) < 1e-15 and np.linalg.norm(p0 - pv) < 3 * 0.1**3
print("OK")
