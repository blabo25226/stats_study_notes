"""関数解析I 第6章「双対空間とハーン・バナッハの定理」の検算。

目的    : 本文と解答に現れる数値、有限個で確かめられる反例、恒等式を再計算し、assert で判定する。
使い方  : python verify/check_ch06.py    （不一致なら非0で終了する。数秒）
乱数    : 使わない（したがって sim_ch06.py は作っていない）。格子や規則的に選んだ点で調べる。
注意    : ここで調べるのは有限個の値だけで、定理の証明の代わりにはならない。
          無限次元の主張は、有限個の項で切った空間で、途中の等式や不等式だけを確かめている。
"""
import itertools
import math
import platform
import re
from pathlib import Path

import numpy as np
import scipy
import sympy as sp
from scipy.integrate import quad
from scipy.optimize import linprog

done = []
TEX = Path(__file__).resolve().parents[1] / "parts"


def ok(name):
    done.append(name)
    print(f"ok  {name}")


def dual(p):
    return math.inf if p == 1 else (1.0 if p == math.inf else p / (p - 1))


def norm(x, p):
    x = np.abs(np.asarray(x))
    return x.max() if p == math.inf else (x**p).sum() ** (1 / p)


def csgn(z):  # sgn z の複素共役
    return np.where(z == 0, 0, np.conj(z) / np.where(z == 0, 1, np.abs(z)))


# ---- 6.1 双対の同定 ----
k = np.arange(1, 13)
a = (1 / k) * np.exp(1j * k**2)
a[4] = 0
for p in (1.5, 2.0, 3.0, 7.0):
    q = dual(p)
    x = csgn(a) * np.abs(a) ** (q - 1)
    s = (np.abs(a) ** q).sum()
    assert np.allclose(norm(x, p), s ** (1 / p)) and np.allclose((a * x).sum(), s)
    assert np.allclose(abs((a * x).sum()) / norm(x, p), norm(a, q))
x = csgn(a)
assert norm(x, math.inf) <= 1 + 1e-15 and np.isclose((a * x).sum(), norm(a, 1))
ok("定理6.2：試験ベクトルの値とノルム（複素係数、0 の係数を含む）")

c = 2 - 3j
y = np.conj(a)
z = np.exp(1j * k) / k
assert np.isclose((a * z).sum(), (z * np.conj(y)).sum())
assert np.isclose(c * (a * z).sum(), (z * np.conj(np.conj(c) * y)).sum())
ok("p=2 の2つの対応：y=conj(a)、c*phi には ca と conj(c)y が対応する")

n1 = sum(sp.Rational(1, 2**j) for j in range(1, 60))
assert abs(float(n1) - 1) < 1e-15
kk = sp.symbols("kk", integer=True, positive=True)
assert sp.summation(sp.Rational(1, 4) ** kk, (kk, 1, sp.oo)) == sp.Rational(1, 3)
ok("例と演習6.1：係数 2^{-k} のノルムは l1 で 1、l^inf で 1/2、l2 で 1/sqrt3")

g_norm = quad(lambda t: t**1.5, 0, 1)[0] ** (2 / 3)
assert np.isclose(g_norm, (2 / 5) ** (2 / 3))
f = lambda t: math.sqrt(t)
assert np.isclose(quad(lambda t: t * f(t), 0, 1)[0] / quad(lambda t: f(t) ** 3, 0, 1)[0] ** (1 / 3), g_norm)
ok("L^3(0,1) の例：ノルム (2/5)^(2/3) と、sqrt(x) で達成すること")

# delta_0 - lambda のノルム 2：f(0)=1、すぐに -1 へ下りる関数
vals = [1 - quad(lambda t, e=e: max(-1, 1 - 2 * t / e), 0, 1, points=[e])[0] for e in (0.1, 0.01, 0.001)]
assert np.allclose(vals, [2 - e for e in (0.1, 0.01, 0.001)])
ok("C[0,1] の delta_0 - lambda：値が 2 - eps になる関数")

# ---- 6.2 1次元の拡張 ----
s = np.linspace(-50, 50, 200001)
assert np.isclose((s - (np.abs(s) + 1)).max(), -1) and np.isclose((np.abs(s) + 1 - s).min(), 1)
ok("図6.1：alpha=-1、beta=1")
for cc in np.linspace(-2, 2, 41):
    v = max(abs(1), abs(cc))  # (R^2, l1) の双対ノルム
    assert (abs(cc) <= 1 + 1e-12) == (v <= 1 + 1e-12)
    line_hits = min(abs(t) + abs((1 - t) / cc) for t in np.linspace(-3, 3, 6001)) if cc != 0 else 1
    assert (abs(cc) > 1 + 1e-9) == (line_hits < 1 - 1e-9)
ok("図6.1：直線 Phi=1 が開単位球と交わるのは |c|>1 のときだけ")

gam = lambda u, w: (math.sqrt(abs(u)) + math.sqrt(abs(w))) ** 2
assert gam(1, 1) == 4 and gam(1, 0) == 1 and gam(0, 1) == 1 and gam(1, 1) > gam(1, 0) + gam(0, 1)
assert all(np.isclose(gam(3.7 * u, 3.7 * w), 3.7 * gam(u, w)) for u in (-2, 0, 1.3) for w in (-1, 0.2))
ok("反例6.9(1)：正の同次性は成り立ち、劣加法性は壊れ、a+b=4 と a,b<=1 が矛盾する")

w = np.array([1 + 2j, -0.5 + 1j, 3 - 1j])
for v in (np.array([1, 1j, 2 - 1j]), np.array([0.3 - 2j, 1, 0])):
    u = lambda t: (w * t).sum().real
    assert np.isclose((w * v).sum(), u(v) - 1j * u(1j * v))
ok("補題6.10：phi(x)=u(x)-iu(ix)")
for ww in (w, np.array([1.0, -0.5, 3.0])):  # (iv)：K=C と K=R。l2 ノルムの開単位球の点 s*conj(w)/|w|
    for s_ in (0.9, 0.999, 1 - 1e-9):
        pt = s_ * np.conj(ww) / norm(ww, 2)
        assert norm(pt, 2) < 1 and np.isclose((ww * pt).sum().real, s_ * norm(ww, 2))
ok("補題6.10(iv)：開単位球の上の Re phi の値が、ノルムにいくらでも近づく（l2 の例、K=C と K=R）")

# ---- 6.3 ----
for p in (1.5, 3.0):
    x = z
    nn = norm(x, p)
    b = csgn(x) * np.abs(x) ** (p - 1) / nn ** (p - 1)
    assert np.isclose(norm(b, dual(p)), 1) and np.isclose((b * x).sum(), nn)
ok("系6.12：l^p でノルムを達成する汎関数の式")

t = np.linspace(0, 1, 100001)
e = t**2 - (t - 1 / 8)
assert np.isclose(e.max(), 1 / 8) and np.isclose(e.min(), -1 / 8)
psi = lambda h: h(0) / 4 - h(0.5) / 2 + h(1) / 4
assert psi(lambda u: 1) == 0 and psi(lambda u: u) == 0 and psi(lambda u: u * u) == 1 / 8
ok("例題6.1：距離 1/8（下からの評価と上からの評価）")

n = 1000
v = np.zeros(n + 2)
v[1 : n + 1] = 1 / n
assert np.isclose(norm(v, 1), 1) and norm(v, math.inf) < 2e-3 and norm(v, 2) < 0.04
d = -v.copy()
d[0] += 1
assert abs(d.sum()) < 1e-12  # e_1 - 平均 は和が 0 の有限列なので M に入る
ok("例題6.2：e_1 を M の元で近似する誤差")

for p in (0.3, 0.7):
    f = lambda t: 2 + math.cos(3 * t)
    I = quad(lambda t: f(t) ** p, 0, 1)[0]
    N = 8
    grid = np.linspace(0, 1, 4001)
    F = np.concatenate([[0], np.cumsum([(f(u) ** p + f(w_) ** p) / 2 / 4000 for u, w_ in zip(grid[:-1], grid[1:])])])
    cut = np.interp(np.arange(N + 1) / N * F[-1], F, grid)
    parts = [quad(lambda t: (N * f(t)) ** p, cut[i], cut[i + 1])[0] for i in range(N)]
    assert np.allclose(parts, N ** (p - 1) * I, rtol=1e-4)
ok("命題6.21：等分した部分の値が n^(p-1) I になる")

# ---- 6.4 ----
gC = lambda x: x / 2 if x >= 0 else -x
for x in np.linspace(-3, 3, 25):
    for y_ in np.linspace(-3, 3, 25):
        assert gC(x + y_) <= gC(x) + gC(y_) + 1e-12
    assert (gC(x) < 1) == (-1 < x < 2)
ok("ミンコフスキー汎関数の例 C=(-1,2)")

hyper = [1 / x1 for x1 in (1, 10, 1e3, 1e6)]
assert hyper == sorted(hyper, reverse=True) and hyper[-1] < 1e-5
ok("反例6.27(1)：B の上の x_2 の下限は 0")
# 反例6.27(2)：v=(0,(1/k)) は M+N に近づけるが、係数は (1,1,1,...) で l2 に入らない
for N in (10, 100, 1000):
    kN = np.arange(1, N + 1)
    assert np.allclose(1 / kN, np.ones(N) / kN) and np.isclose(norm(np.ones(N), 2), math.sqrt(N))
    assert math.pi**2 / 6 - (1.0 / kN**2).sum() < 1.01 / N
ok("反例6.27(2)：v への近似の誤差は 0 に近づき、係数のノルムは sqrt(N) で発散する")

F_ = sp.Rational
q1 = F_(1, 5) - F_(1, 2) + F_(1, 4)
assert q1 == -F_(1, 20) and F_(1, 2) - F_(3, 5) == -F_(1, 10)
for m1 in np.linspace(0.05, 0.95, 19):
    for wt in np.linspace(0, 1, 11):
        m2 = (1 - wt) * m1**2 + wt * m1
        ez = (1 - wt) * m1 + wt * m1
        assert np.isclose(ez, m1) and m1**2 - 1e-12 <= m2 <= m1 + 1e-12
ok("例題6.3：証拠の値 -1/20、-1/10 と、混合分布のモーメント")
tt = np.linspace(0, 1, 1001)
assert (0.25 - tt + tt**2 >= -1e-15).all() and 0.25 - 0.5 + 0.2 < 0
ok("図6.3：直線 1/4-m1+m2=0 は K_2 と (1/2,1/5) を分ける")

# ---- 6.5、6.6 ----
A = np.array([[1 + 1j, 2, 0], [3j, -1, 1 - 2j]])
x3, y2 = np.array([1, 2j, -1]), np.array([1 - 1j, 2])
assert np.isclose((y2 * (A @ x3)).sum(), ((A.T @ y2) * x3).sum())
assert np.isclose(np.vdot(y2, A @ x3), np.vdot(A.conj().T @ y2, x3))
R1TR2 = np.conj(A.T @ np.conj(y2))  # R_1 T^* R_2^{-1}
assert np.allclose(R1TR2, A.conj().T @ y2)
ok("表6.2 と式(6.8)：転置、共役転置、T^ad = R_1 T^* R_2^{-1}")

N = 9
S = np.eye(N, k=-1)
L = np.eye(N, k=1)
assert np.allclose(S.T, L)
b = np.exp(1j * np.arange(1, N + 1))
T = np.diag(b) @ S
aa = np.arange(1, N + 1) + 0.5j
assert np.allclose((T.T @ aa)[:-1], b[1:] * aa[1:]) and np.allclose((T.conj().T @ aa)[:-1], np.conj(b[1:]) * aa[1:])
assert np.allclose((1j * S).T, 1j * L) and np.allclose((1j * S).conj().T, -1j * L)
ok("演習6.4：シフトと掛け算の共役作用素・随伴作用素（切断した行列の、端を除いた成分）")

for p in (1, 2, 3.5):  # y_k=k^{-1-1/p}：|y|^p の和は収束、x_k=k y_k の p 乗は 1/k で発散
    kbig = np.arange(1, 200001, dtype=float)
    assert np.allclose((kbig * kbig ** (-1 - 1 / p)) ** p, 1 / kbig)
    assert (kbig ** (-(1 + 1 / p) * p)).sum() < 1 + 1 / p + 1e-9  # 積分判定法の上界 1+1/(p+1-1)
ok("例6.34(2)：y は l^p に入り、x の p 乗の和は調和級数になる")

# ---- 演習 A ----
s = np.linspace(-20, 20, 80001)
al = (2 * s - 2 * np.maximum(np.abs(s - 1), np.abs(s))).max()
be = (2 * np.maximum(np.abs(s + 1), np.abs(s)) - 2 * s).min()
assert abs(al) < 1e-12 and np.isclose(be, 2)
for cc in np.linspace(-1, 3, 41):
    assert (abs(cc) + abs(2 - cc) <= 2 + 1e-12) == (-1e-12 <= cc <= 2 + 1e-12)
    assert math.hypot(cc, 2 - cc) >= math.sqrt(2) - 1e-12
ok("演習6.2：alpha=0、beta=2、拡張の範囲")
for N in (3, 10, 30):
    kN = np.arange(1, N + 1)
    m = -np.ones(N) / (2 * (1 - 2.0**-N))
    dist = np.abs(m).max()
    m[0] += 1
    assert abs((m * 2.0**-kN).sum()) < 1e-12 and dist > 0.5
assert dist - 0.5 < 1e-8
ok("演習6.3：核の点までの距離が 1/2 に近づく")
th = np.linspace(0, 2 * np.pi, 100001)
assert np.isclose((np.cos(th) + np.sin(th)).max(), math.sqrt(2)) and math.sqrt(2) < 2
ok("演習6.5(2)：単位円板の上の上限 sqrt2")

# ---- 演習 B ----
aa = np.array([0.3, -1.2, 2.0, 0.7, 0.0])  # 最後の 0 も数列の値の1つ
nv = aa.size
res = linprog(np.concatenate([-aa, aa]), A_ub=np.ones((1, 2 * nv)), b_ub=[1],
              A_eq=np.concatenate([np.ones(nv), -np.ones(nv)])[None], b_eq=[0], bounds=(0, None), method="highs")
assert np.isclose(-res.fun, (aa.max() - aa.min()) / 2)
ok("演習6.7(3)：和が 0 の部分空間への制限のノルムは (sup-inf)/2（5項の場合を線形計画で）")

for x_, y_ in ((0.2, 0.9), (0.0, 0.001)):
    h = lambda t: max(-1, 1 - 2 * abs(t - x_) / abs(x_ - y_))
    assert np.isclose(h(x_), 1) and np.isclose(h(y_), -1)
ok("演習6.12(3)：||delta_x - delta_y||=2 を与える関数")

# ---- 演習 C ----
x = np.tile([1.0, 0.0], 50000)
sn = np.cumsum(x) / np.arange(1, x.size + 1)
assert abs(sn[-1] - 0.5) < 1e-12 and abs(sn[-2] - 0.5) < 1e-4
Lx = np.append(x[1:], 1.0)
assert (x + Lx == 1).all() and (x * Lx == 0).all()
ok("演習6.13(3)：平均 1/2、x+Lx=1、x*Lx=0")

for n in range(1, 13):
    tj = np.cos(np.arange(n + 1) * np.pi / n)
    om = np.array([np.prod(np.delete(tj[j] - tj, j)) for j in range(n + 1)])
    assert (np.sign(om) == (-1.0) ** np.arange(n + 1)).all()
    assert np.isclose(np.abs(1 / om).sum(), 2.0 ** (n - 1))
    for deg in range(n):
        assert abs((tj**deg / om).sum()) < 1e-9 * 2.0**n
    assert np.isclose((tj**n / om).sum(), 1)
    cheb = np.polynomial.chebyshev.cheb2poly([0] * n + [1])
    assert np.isclose(cheb[-1], 2.0 ** (n - 1))
ok("演習6.16：psi の値、符号、ノルム 2^(n-1)、チェビシェフ多項式の最高次の係数（n=1..12）")

# ---- 演習 D ----
m = [1, 1 / 2, 1 / 3, 1 / 4]
opts = dict(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10)
table = {}
for N in (10, 11, 100, 101):
    g = np.arange(N + 1) / N
    A = np.vander(g, 4, increasing=True).T
    lo = linprog(g**4, A_eq=A, b_eq=m, bounds=(0, None), method="highs", options=opts).fun
    hi = -linprog(-(g**4), A_eq=A, b_eq=m, bounds=(0, None), method="highs", options=opts).fun
    table[N] = (lo - 7 / 36, 5 / 24 - hi)
    assert table[N][0] > -1e-10 and table[N][1] > -1e-10
for N in (10, 11):  # 線形計画の値を、4点以下の台をすべて試す厳密な計算で確かめる
    best = []
    mr = sp.Matrix([1, F_(1, 2), F_(1, 3), F_(1, 4)])
    for idx in itertools.combinations(range(N + 1), 4):
        g = np.array(idx) / N
        wt = np.linalg.solve(np.vander(g, 4, increasing=True).T, m)
        if (wt >= -1e-12).all():
            best.append(((wt * g**4).sum(), idx))
    lo, hi = min(best), max(best)
    assert abs(lo[0] - 7 / 36 - table[N][0]) < 1e-9 and abs(5 / 24 - hi[0] - table[N][1]) < 1e-9
    for val, idx in (lo, hi):
        ptsr = [F_(i, N) for i in idx]
        Vr = sp.Matrix(4, 4, lambda i, j: ptsr[j] ** i)
        wr = Vr.LUsolve(mr)
        assert min(wr) >= 0 and abs(float(sum(wr[j] * ptsr[j] ** 4 for j in range(4))) - val) < 1e-12
ok("演習6.17(3)：格子の上の線形計画と、台をすべて試した計算が一致する（N=10,11）")
ans = (TEX / "ch06_ans.tex").read_text(encoding="utf-8")
num = r"\$(?:([\d.]+)\\times10\^\{(-\d+)\}|0)\$"
for N, (lo, hi) in table.items():
    hit = re.search(rf"^\${N}\$ & {num} & {num}", ans, re.M)
    got = [float(hit[1]) * 10 ** int(hit[2]), float(hit[3]) * 10 ** int(hit[4]) if hit[3] else 0.0]
    for shown, val in zip(got, (lo, hi)):
        assert (shown == 0 and val < 1e-10) or abs(shown / val - 1) < 0.03, (N, shown, val)
ok("演習6.17(3)：解答の表の数値")

T_ = sp.symbols("t")
mom = [sp.Integer(1), F_(1, 2), F_(1, 3), F_(1, 4)]
M4 = sp.symbols("m4")
ell = lambda pol: sp.expand(sum(cf * (mom + [M4])[mon[0]] for mon, cf in sp.Poly(sp.expand(pol), T_).terms()))
assert sp.simplify(ell((T_**2 - T_ + F_(1, 6)) ** 2) - (M4 - F_(7, 36))) == 0
assert sp.simplify(ell(T_ * (1 - T_) * (T_ - F_(1, 2)) ** 2) - (F_(5, 24) - M4)) == 0
r = 1 / (2 * sp.sqrt(3))
for pts, wts, m4 in (([F_(1, 2) - r, F_(1, 2) + r], [F_(1, 2)] * 2, F_(7, 36)),
                     ([0, F_(1, 2), 1], [F_(1, 6), F_(4, 6), F_(1, 6)], F_(5, 24))):
    for deg, target in enumerate(mom + [m4]):
        assert sp.simplify(sum(wj * sp.Integer(1) * (pj**deg if deg else 1) for wj, pj in zip(wts, pts)) - target) == 0
assert F_(7, 36) < F_(1, 5) < F_(5, 24)
ok("演習6.17(3)：両端 7/36、5/24 の多項式の証拠と、等号を与える分布")
# (2) 格子点で q>=0 でも間で負になる例と、補正
h = 0.1
q = lambda t: (t - 0.55) ** 2 - 0.0025  # 0.5 と 0.6 で 0、間で負
grid = np.arange(11) / 10
assert (q(grid) >= -1e-15).all() and q(0.55) < 0 and (q(tt) + h**2 / 8 * 2 >= -1e-15).all()
ok("演習6.17(2)：格子点だけでの確認では足りない例と、h^2 B/8 の補正")


def decide(m, N):
    """演習6.17 の (1)、(2) の手順。m=(m_1,...,m_k) が K_k に入るかを、格子 i/N で調べる。

    戻り値：("in", 重み)、("out", 補正した多項式の係数 v_0..v_k, 補正した ell の値)、("unknown", None)
    """
    m1_ = np.concatenate([[1.0], np.asarray(m, float)])
    deg_ = m1_.size - 1
    V = np.vander(np.arange(N + 1) / N, deg_ + 1, increasing=True)
    r1 = linprog(np.zeros(N + 1), A_eq=V.T, b_eq=m1_, bounds=(0, None), method="highs", options=opts)
    if r1.status == 0:
        return "in", r1.x
    r2 = linprog(m1_, A_ub=-V, b_ub=np.zeros(N + 1), bounds=(-1, 1), method="highs", options=opts)
    assert r2.status == 0
    j_ = np.arange(deg_ + 1)
    v_ = r2.x.copy()
    v_[0] += (j_ * (j_ - 1) * np.abs(v_)).sum() / (8 * N**2)
    val = float(v_ @ m1_)
    return ("out", v_, val) if val < 0 else ("unknown", None)


fine = np.linspace(0, 1, 100001)
for N in (50, 200):
    for m_ in ((0.5, 1 / 3, 0.25, 0.2), (0.5, 0.3)):  # 範囲内
        kind, wt = decide(m_, N)
        g = np.arange(N + 1) / N
        assert kind == "in" and wt.min() >= -1e-10 and abs(wt.sum() - 1) < 1e-8
        assert all(abs((wt * g ** (i + 1)).sum() - mi) < 1e-8 for i, mi in enumerate(m_))
    for m_ in ((0.5, 0.2), (0.5, 0.6), (0.5, 1 / 3, 0.25, 0.19), (0.5, 1 / 3, 0.25, 0.21)):  # 範囲外
        kind, v_, val = decide(m_, N)
        # 格子より細かい点でも q>=0（線形計画の許容誤差 1e-10 の分だけ緩める）、m から計算した値は負
        assert kind == "out" and val < -1e-6 and np.polynomial.polynomial.polyval(fine, v_).min() >= -1e-9
assert decide((0.35, 0.35**2), 10)[0] == "unknown"  # 格子にない1点の分布：K_2 に入るが、N=10 では決まらない
ok("演習6.17(1)(2)：手順の全体（範囲内では分布、範囲外では補正後も負になる多項式、境界では判定できない）")

print(f"\n{len(done)} 項目すべて一致。Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}, SymPy {sp.__version__}")
