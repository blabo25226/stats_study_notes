"""第6章の本文と解答の数値・恒等式・有限の反例を確かめる。不一致なら assert で非0終了する。

乱数は演習B3の試行点だけで使う（種は固定）。凸包の数値比較の合格基準（実行前に固定）:
  40000点の格子の下側凸包の v=1.5 での値と、等面積則で求めた2相の値の差が 1e-4 未満。
  失敗条件: 40点の粗い格子では同じ基準を満たさない。
"""
import itertools
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar


def close(a, b, tol=1e-6):
    assert abs(a - b) <= tol * max(1.0, abs(b)), (a, b)


# ---- 反例: 首座小行列式だけでは足りない
M = np.array([[0.0, 0.0], [0.0, -1.0]])
assert M[0, 0] >= 0 and np.linalg.det(M) >= 0 and np.linalg.eigvalsh(M).min() < 0

# ---- 理想気体の U(S,V) のヘッセ行列（差分で確認）と C_p/C_V = kappa_T/kappa_S
c, Nk, K = 1.5, 1.0, 1.0
U = lambda S, V: K * V ** (-1 / c) * np.exp(S / (c * Nk))
S0, V0, h = 0.7, 1.3, 1e-4
Uss = (U(S0 + h, V0) - 2 * U(S0, V0) + U(S0 - h, V0)) / h**2
Uvv = (U(S0, V0 + h) - 2 * U(S0, V0) + U(S0, V0 - h)) / h**2
Usv = (U(S0 + h, V0 + h) - U(S0 + h, V0 - h) - U(S0 - h, V0 + h) + U(S0 - h, V0 - h)) / (4 * h * h)
u = U(S0, V0)
close(Uss, u / (c * Nk) ** 2, 1e-5)
close(Uvv, (1 + 1 / c) * u / (c * V0**2), 1e-5)
close(Usv, -u / (c**2 * Nk * V0), 1e-5)
D = Uss * Uvv - Usv**2
close(D, u**2 / (c**3 * Nk**2 * V0**2), 1e-4)
T = u / (c * Nk)
close(T / Uss, c * Nk, 1e-5)
close(T * Uvv / D, (c + 1) * Nk, 1e-4)

# ---- 局所で凸でも大域でない: f=(x^2-1)^2
f1 = lambda x: (x * x - 1) ** 2
d1 = lambda x: 4 * x * (x * x - 1)
assert 12 * 0.8**2 - 4 > 0
close(f1(0.8) + d1(0.8) * (-1 - 0.8), 2.2032, 1e-4)

# ---- ルシャトリエ（シューア補行列）: 決まった行列の格子で確認
for a, b, d, x in itertools.product([0.5, 2, 5], [-1.5, -0.3, 0, 1.0], [0.7, 3], [-2, 1]):
    if a * d - b * b <= 0:
        continue
    Sc = a - b * b / d
    res = minimize_scalar(lambda y: 0.5 * (a * x * x + 2 * b * x * y + d * y * y))
    close(res.fun, 0.5 * Sc * x * x, 1e-6)
    assert Sc <= a + 1e-12
    assert 1 / Sc >= 1 / a - 1e-12

# ---- アンモニアの反例: x_N2>1/2 で窒素を加えると Q>K
def logQ(n1, n2, n3):
    n = n1 + n2 + n3
    return 2 * np.log(n3 / n) - np.log(n1 / n) - 3 * np.log(n2 / n)


for n in [(0.6, 0.2, 0.2), (0.4, 0.4, 0.2)]:
    slope = (logQ(n[0] + 1e-6, n[1], n[2]) - logQ(n[0] - 1e-6, n[1], n[2])) / 2e-6
    close(slope, (2 * n[0] / sum(n) - 1) / n[0], 1e-6)
assert (2 * 0.6 - 1) > 0 > (2 * 0.4 - 1)

# ---- 共役と二重共役（総当たり）
xs = np.linspace(-6, 6, 4801)
ts = np.linspace(-12, 12, 4801)


def conj(vals, grid_x, grid_t):
    return np.array([np.max(t * grid_x - vals) for t in grid_t])


fx = (xs**2 - 1) ** 2
fs = conj(fx, xs, np.linspace(-200, 200, 8001))
tt = np.linspace(-200, 200, 8001)
for x0, expect in [(0.0, 0.0), (0.5, 0.0), (2.0, 9.0)]:
    close(np.max(tt * x0 - fs), expect, 2e-3)
# 演習 A3
x3 = np.linspace(-1, 1, 4001)
for t in [0.3, -0.8, 2.0, -3.0]:
    close(np.max(t * x3 - x3**2 / 2), t * t / 2 if abs(t) <= 1 else abs(t) - 0.5, 1e-5)
# 端点で下半連続でない凸関数: f**(0)=0 != f(0)=1
xo = np.concatenate([[0.0], np.linspace(1e-6, 1 - 1e-6, 2001), [1.0]])
fo = np.zeros_like(xo)
fo[0] = fo[-1] = 1.0
fso = conj(fo, xo, ts * 1e3)
assert np.max(0 - fso) < 0.02

# 演習 B2
f2 = np.minimum((xs - 1) ** 2, (xs - 3) ** 2)
for t in [-1.0, -0.2, 0.0, 0.3, 1.0]:
    close(np.max(t * xs - f2), t * t / 4 + 2 * t + abs(t), 1e-4)


# ---- ファンデルワールス
def fr(v, T):
    return -8 * T / 3 * np.log(3 * v - 1) - 3 / v


def pr(v, T):
    return 8 * T / (3 * v - 1) - 3 / v**2


def spinodal(T):
    r = sorted(z.real for z in np.roots([4 * T, -9, 6, -1]) if abs(z.imag) < 1e-10 and z.real > 1 / 3)
    assert len(r) == 2
    return r


def binodal(T):
    s1, s2 = spinodal(T)
    vl = lambda P: brentq(lambda v: pr(v, T) - P, 0.3334, s1)
    vg = lambda P: brentq(lambda v: pr(v, T) - P, s2, 1e7)
    D = lambda P: (fr(vg(P), T) + P * vg(P)) - (fr(vl(P), T) + P * vl(P))
    P = brentq(D, max(pr(s1, T), 1e-6) + 1e-9, pr(s2, T) - 1e-9, xtol=1e-13)
    return P, vl(P), vg(P)


close(-(fr(1.7 + 1e-6, 0.9) - fr(1.7 - 1e-6, 0.9)) / 2e-6, pr(1.7, 0.9), 1e-6)
close((pr(1 + 1e-6, 0.9) - pr(1 - 1e-6, 0.9)) / 2e-6, 0.6, 1e-5)
P, vl, vg = binodal(0.9)
close(P, 0.647, 1e-3)
close(vl, 0.603, 1e-3)
close(vg, 2.349, 1e-3)
area = quad(lambda v: pr(v, 0.9), vl, vg)[0]
close(area, P * (vg - vl), 1e-8)
close(fr(vl, 0.9) + P * vl, fr(vg, 0.9) + P * vg, 1e-9)
lam = (vg - 1.5) / (vg - vl)
close(1 - lam, 0.51, 1e-2)
two = lam * fr(vl, 0.9) + (1 - lam) * fr(vg, 0.9)
close(fr(1.5, 0.9), -5.007, 1e-3)
close(two, -5.047, 1e-3)


def lower_hull_value(x, y, x0):
    hull = []
    for p in zip(x, y):
        while len(hull) >= 2:
            (x1, y1), (x2, y2) = hull[-2], hull[-1]
            if (x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1) <= 0:
                hull.pop()
            else:
                break
        hull.append(p)
    hx, hy = zip(*hull)
    return float(np.interp(x0, hx, hy))


def grid_err(n):
    g = np.linspace(0.4, 6.0, n)
    return abs(lower_hull_value(g, fr(g, 0.9), 1.5) - two)


assert grid_err(40000) < 1e-4, grid_err(40000)
assert grid_err(40) > 1e-4, grid_err(40)
print("hull err fine %.2e coarse %.2e hull value %.6f" % (grid_err(40000), grid_err(40), two))

# 本文の実単位
a, b, R = 0.364, 4.27e-5, 8.314
Tc = 8 * a / (27 * R * b)
pc = a / (27 * b * b)
vc = 3 * b
close(pc, 7.39e6, 2e-3)
close(vc, 1.28e-4, 2e-3)
close(0.9 * Tc, 273, 2e-3)
close(P * pc, 4.8e6, 1e-2)
close(pc * vc, 3 / 8 * R * Tc, 1e-9)
dG = (fr(1.5, 0.9) - two) * pc * vc
close(dG, 38, 2e-2)
close(dG / (R * 0.9 * Tc), 0.017, 3e-2)
close(vg / vl, 3.9, 1e-2)

# 3つの範囲
s1, s2 = spinodal(0.9)
close(s1, 0.719, 1e-3)
close(s2, 1.53, 1e-3)
close(pr(0.65, 0.9), 0.48, 1e-2)
ell = lambda v: fr(vl, 0.9) - P * (v - vl)
grid = np.linspace(0.37, 12, 20000)
assert np.min(fr(grid, 0.9) - ell(grid)) > -1e-9
assert fr(0.65, 0.9) > ell(0.65)
for T in [0.6, 0.85, 0.9, 0.95, 0.98, 0.999]:
    Pt, l, g = binodal(T)
    assert np.min(fr(grid, T) - (fr(l, T) - Pt * (grid - l))) > -1e-9
# 図の点
for T, Pe, le, ge in [(0.81, 0.4059, 0.5238, 3.936), (0.82, 0.4293, 0.5306, 3.714), (0.84, 0.4786, 0.5453, 3.311), (0.85, 0.5045, 0.5534, 3.128), (0.95, 0.8119, 0.6841, 1.727), (0.98, 0.9219, 0.7755, 1.376)]:
    Pt, l, g = binodal(T)
    close(Pt, Pe, 1e-3)
    close(l, le, 1e-3)
    close(g, ge, 1e-3)

# 臨界点近くのスピノーダル幅（演習 B4）
s1, s2 = spinodal(0.999)
close(s2 - s1, 2 * np.sqrt(4 * 0.001 / 3), 2e-2)
close(pr(2 / 3, 27 / 32), 0.0, 1e-9)

# 3つの井戸の反例
g3 = lambda x: (x * x - 4) ** 2 * (x * x - 1)
assert g3(0) == -16 and g3(2) == 0 and g3(-2) == 0
close((g3(2 + 1e-6) - g3(2 - 1e-6)) / 2e-6, 0.0, 1e-4)

# ---- 演習の数値
close(R * 300 / 2.5e-2, 1.0e5, 3e-3)
close((0.99) ** (-5 / 3) - 1, 0.017, 2e-2)
close(2.5e-2 / (R * 300), 1.0e-5, 3e-3)
close((2.35 - 1.2) / (2.35 - 0.60), 0.657, 1e-3)
close((2.35 - 1.8) / 1.75, 0.31, 2e-2)
# B1: U = a S^{4/3} V^{-1/3}
U1 = lambda S, V: S ** (4 / 3) * V ** (-1 / 3)
S0, V0 = 2.0, 1.5
h = 1e-4
Uss = (U1(S0 + h, V0) - 2 * U1(S0, V0) + U1(S0 - h, V0)) / h**2
Uvv = (U1(S0, V0 + h) - 2 * U1(S0, V0) + U1(S0, V0 - h)) / h**2
Usv = (U1(S0 + h, V0 + h) - U1(S0 + h, V0 - h) - U1(S0 - h, V0 + h) + U1(S0 - h, V0 - h)) / (4 * h * h)
close(Uss * Uvv - Usv**2, 0.0, 1e-5)
T = (U1(S0 + h, V0) - U1(S0 - h, V0)) / (2 * h)
p = -(U1(S0, V0 + h) - U1(S0, V0 - h)) / (2 * h)
close(T / Uss, 3 * S0, 1e-5)
close(1 / (V0 * Uvv), 3 / (4 * p), 1e-5)

# C1: dmu/dN = V/(N^2 kappa_T)（理想気体）
kT, N0, V0 = 1.0, 3.0, 2.0
mu = lambda N: kT * np.log(N / V0)
close((mu(N0 + 1e-6) - mu(N0 - 1e-6)) / 2e-6, V0 / (N0**2 * (V0 / (N0 * kT))), 1e-6)

# D1: 球の泡の模型で、一様が最小になる範囲の端 eps ~ V^{-1/4}
def edge(V, W=1.0, s=1.0):
    F = lambda e: V * W * (1 - (1 - e) ** 2) ** 2 - s * (36 * np.pi) ** (1 / 3) * (e / 2 * V) ** (2 / 3)
    return brentq(F, 1e-9, 0.9)


V1, V2 = 1e8, 1e10
slope = np.log(edge(V2) / edge(V1)) / np.log(V2 / V1)
close(slope, -0.25, 3e-2)

# 定理6.3(4) の反例: U=N{s^2+(v-1)^4} は v=1 で Delta=0 だが S=NT/2 で C_p が有限
N1, h = 1.0, 1e-4
Ux = lambda S, V: S**2 / N1 + (V - N1) ** 4 / N1**3
S0 = 0.7
close((Ux(S0 + h, N1) - 2 * Ux(S0, N1) + Ux(S0 - h, N1)) / h**2, 2 / N1, 1e-5)
assert abs((Ux(S0, N1 + h) - 2 * Ux(S0, N1) + Ux(S0, N1 - h)) / h**2) < 1e-5

# 定理6.7 の後の反例: D=-1 では S_c=2>A
assert 1 - 1 * (1 / -1) * 1 == 2

# 演習B3（正の物質量をいくつか試す。乱数の種は固定）: dlog Q/dxi = sum nu^2/n - (dnu)^2/n > 0
for n in np.random.default_rng(0).uniform(0.01, 5, size=(200, 3)):
    nu = np.array([-1.0, -3.0, 2.0])
    assert np.sum(nu**2 / n) - nu.sum() ** 2 / n.sum() > 0

# D1: h(theta)=theta^(4/3)(1-theta)^2 の形と3つの場合
hh = lambda t: t ** (4 / 3) * (1 - t) ** 2
tm = minimize_scalar(lambda t: -hh(t), bounds=(0.01, 0.5), method="bounded").x
close(tm, 0.4, 1e-4)
close(hh(0.4), 0.10610, 1e-4)
close(hh(0.5), 0.09921, 1e-4)
r1 = brentq(lambda t: hh(t) - 0.102, 0.01, 0.4)
r2 = brentq(lambda t: hh(t) - 0.102, 0.4, 0.5)
close(r1, 0.327, 2e-3)
close(r2, 0.476, 2e-3)

print("all checks passed")
