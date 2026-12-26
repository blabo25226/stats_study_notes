"""第16章の本文と解答の数値・指数の計算・有限の反例を確かめる（乱数は使わない）。

本文の式を写すだけにせず、求積・有限差分・有理数の計算など別の方法で同じ値を出して比べる。
不一致なら AssertionError で非0終了する。
"""
from fractions import Fraction as F

import numpy as np
import sympy as sm
from scipy.integrate import dblquad, quad
import scipy.linalg as sl

pi = np.pi
count = 0


def close(a, b, tol=1e-8, msg=""):
    global count
    count += 1
    assert abs(a - b) <= tol * max(1.0, abs(b)), (msg, a, b)


def true(c, msg=""):
    global count
    count += 1
    assert c, msg


def bump(x, c=0.0, r=1.0):
    y = (x - c) / r
    return np.exp(-1 / (1 - y * y)) if abs(y) < 1 else 0.0


def dbump(x, c=0.0, r=1.0):
    y = (x - c) / r
    return np.exp(-1 / (1 - y * y)) * (-2 * y / (1 - y * y) ** 2) / r if abs(y) < 1 else 0.0


def I(f, a, b, pts=None):
    return quad(f, a, b, points=pts, limit=500, epsabs=1e-13, epsrel=1e-12)[0]


# 冒頭の弦と点の力: P1 の離散化で J を最小化する（本文の折れ線と別の方法）
N = 200
h = 1 / N
K = (2 * np.eye(N - 1) - np.eye(N - 1, k=1) - np.eye(N - 1, k=-1)) / h


def point_solve(x0, weight):
    b = np.zeros(N - 1)
    b[int(round(x0 * N)) - 1] = weight
    u = np.linalg.solve(K, b)
    return u, 0.5 * u @ K @ u - b @ u


x = h * np.arange(1, N)
u, J = point_solve(0.5, 2.0)
close(np.max(np.abs(u - np.minimum(x, 1 - x))), 0, msg="tent")
close(J, -0.5, msg="J min")
w, _ = point_solve(0.5, 1.0)  # int v'w' = v(1/2)
close(np.sqrt(w @ K @ w), 0.5, msg="dual norm of delta")
# 演習 C5: delta_{1/4}
u, J = point_solve(0.25, 1.0)
close(J, -3 / 32)
close(u[N // 4 - 1], 3 / 16)
# 演習 A6: (-1,1), v(0)
M = 400
hh = 2 / M
K2 = (2 * np.eye(M - 1) - np.eye(M - 1, k=1) - np.eye(M - 1, k=-1)) / hh
b = np.zeros(M - 1)
b[M // 2 - 1] = 1
w = np.linalg.solve(K2, b)
close(np.sqrt(w @ K2 @ w), 1 / np.sqrt(2))

# 弱微分 |x| と階段関数
phi = lambda t: bump(t, 0.2, 0.7)
dphi = lambda t: dbump(t, 0.2, 0.7)
close(I(lambda t: abs(t) * dphi(t), -1, 1, [0]), -I(lambda t: np.sign(t) * phi(t), -1, 1, [0]))
close(I(lambda t: (t > 0) * dphi(t), -1, 1, [0]), -phi(0))

# A2, A3: 指数の境目（有理数）
for p in [F(1), F(2), F(7, 2), F(39, 10), F(4), F(5)]:
    true(((F(3, 4) - 1) * p > -1) == (p < 4), "A2")
for s in np.linspace(0, 1, 201):
    x0, y0 = s, 1.0
    true(abs(x0**0.75 - y0**0.75) <= abs(x0 - y0) ** 0.75 + 1e-12, "Holder 3/4")
# ヘッセ行列の2乗和（記号計算）
X, Y, Z, a = sm.symbols("x y z a", positive=True)
r = sm.sqrt(X**2 + Y**2 + Z**2)
H = sm.hessian(r ** (-a), (X, Y, Z))
val = sum(e**2 for e in H).subs({X: 1, Y: 2, Z: 2, a: sm.Rational(1, 3)})
expect = (a**2 * ((a + 1) ** 2 + 2) * sm.Integer(3) ** (-2 * a - 4)).subs(a, sm.Rational(1, 3))
close(float(sm.N(val, 30)), float(sm.N(expect, 30)))

# H^s の定数
close(I(lambda t: 1 / (1 + t * t), -np.inf, np.inf) / (2 * pi), 0.5)
close(4 * pi * I(lambda t: t * t / (1 + t * t) ** 2, 0, np.inf), pi**2)
close(pi**2 / (2 * pi) ** 3, 1 / (8 * pi))
close(2 * I(lambda t: np.exp(-2 * t), 0, np.inf) * 2 * 0.5, 1.0)  # (||u||^2+||u'||^2)/2 = |u(0)|^2

# loglog: n=2,3 で int |grad w|^n を半径の積分で（t = log(1/r)）
for n in (2, 3, 4):
    w_ = lambda rr: np.log(1 + np.log(1 / rr))
    d = 1e-6
    for rr in (0.01, 0.3, 0.9):
        close((w_(rr + d) - w_(rr - d)) / (2 * d), -1 / (rr * (1 + np.log(1 / rr))), 1e-6)
    close(I(lambda t: (1 + t) ** (-n), 0, np.inf), 1 / (n - 1))

# スリット: u = eta(r) theta, Q=(1/2,3/4)x(-h,h) では eta=1
for hq in (0.05, 0.2, 0.249):
    th = lambda y, xx: np.arctan2(y, xx) % (2 * pi)
    upper = dblquad(th, 0.5, 0.75, 0, hq)[0]
    lower = dblquad(th, 0.5, 0.75, -hq, 0)[0]
    true(lower - upper >= hq / 4 * (2 * pi - 4 * hq), "slit lower bound")
    dy = dblquad(lambda y, xx: xx / (xx * xx + y * y), 0.5, 0.75, -hq, hq)[0]
    true(hq * dy <= hq**2 + 1e-12, "slit upper bound")
    true(hq / 4 * (2 * pi - 4 * hq) > hq**2, "slit contradiction")

# 尖った領域の指数
for p in [F(1), F(3, 2), F(19, 10)]:
    for beta in [F(11, 10), F(2), F(5)]:
        ps = 2 * p / (2 - p)
        aa = (beta + 1) / ps
        true(beta - (aa + 1) * p > -1 and beta - aa * p > -1 and beta - aa * ps == -1, "cusp")

# GNS の指数の恒等式
for n in range(2, 7):
    for p in [F(11, 10), F(3, 2), F(9, 5), F(7, 3)]:
        if p >= n:
            continue
        g = p * (n - 1) / (n - p)
        ps = n * p / (n - p)
        pc = p / (p - 1)
        true(g > 1 and g * n / (n - 1) == ps and (g - 1) * pc == ps and g - ps / pc == 1, "gns")
# GNS の定数を n=3, p=2 の動径関数で確認（p^*=6, 定数 4）
for f, df, R in [(lambda t: np.exp(-t * t), lambda t: -2 * t * np.exp(-t * t), 12),
                 (lambda t: (1 + t * t) ** -1, lambda t: -2 * t / (1 + t * t) ** 2, np.inf),
                 (bump, dbump, 1)]:
    l6 = (4 * pi * I(lambda t: f(t) ** 6 * t * t, 0, R)) ** (1 / 6)
    g2 = (4 * pi * I(lambda t: df(t) ** 2 * t * t, 0, R)) ** 0.5
    true(l6 <= 4 * g2, "gns ineq")
# Rellich の r の指数
for n in range(2, 7):
    for q in [F(1), F(3, 2), F(5), F(40)]:
        rr = n * (q + 1) / (n + q + 1)
        true(1 <= rr < n and n * rr / (n - rr) == q + 1, "rellich r")
# 集中: n=3, p=2 の動径関数
for lam in (1.0, 3.0, 10.0):
    f = lambda t: lam**0.5 * bump(lam * t)
    df = lambda t: lam**1.5 * dbump(lam * t)
    R = 1 / lam
    close(I(lambda t: df(t) ** 2 * t * t, 0, R), I(lambda t: dbump(t) ** 2 * t * t, 0, 1))
    close(I(lambda t: f(t) ** 6 * t * t, 0, R), I(lambda t: bump(t) ** 6 * t * t, 0, 1), 1e-7)
    close(I(lambda t: f(t) ** 2 * t * t, 0, R) * lam**2, I(lambda t: bump(t) ** 2 * t * t, 0, 1), 1e-7)

# ポアンカレ: p の定数 p^{-1/p} L（sin 型で）と最良定数の Fourier と別の確認（Legendre Galerkin）
for p in (1, 1.5, 2, 4):
    lhs = I(lambda t: np.sin(pi * t) ** p, 0, 1) ** (1 / p)
    rhs = p ** (-1 / p) * I(lambda t: abs(pi * np.cos(pi * t)) ** p, 0, 1, [0.5]) ** (1 / p)
    true(lhs <= rhs, "p1")
from numpy.polynomial import Polynomial as P, Legendre
for L, bc in [(1, "D"), (3, "D"), (1, "N"), (3, "N")]:
    leg = [Legendre.basis(k, domain=[0, L]).convert(kind=P, domain=[-1, 1], window=[-1, 1]) for k in range(9)]
    if bc == "D":
        basis = [P([0, L, -1]) * leg[k] for k in range(7)]
    else:
        basis = leg[1:9]  # 平均0
    integ = lambda q: q.integ()(L) - q.integ()(0)
    Mm = np.array([[integ(f * g) for g in basis] for f in basis])
    Km = np.array([[integ(f.deriv() * g.deriv()) for g in basis] for f in basis])
    lam = sl.eigh(Km, Mm, eigvals_only=True)[0]
    close(lam**-0.5, L / pi, 1e-5, "best constant")
t = sm.symbols("t")
# A4
n2 = sm.integrate((t * (2 - t)) ** 2, (t, 0, 2))
d2 = sm.integrate((2 - 2 * t) ** 2, (t, 0, 2))
true(n2 == sm.Rational(16, 15) and d2 == sm.Rational(8, 3) and n2 / d2 == sm.Rational(2, 5), "A4")
true(float(sm.sqrt(n2 / d2)) <= 2 / pi, "A4 ineq")
# B1
var = sm.integrate(t**4, (t, 0, 1)) - sm.integrate(t**2, (t, 0, 1)) ** 2
true(var == sm.Rational(4, 45) and float(var) <= 4 / (3 * pi**2), "B1")
# B2: C = 2 (l + 1/l)^{1/2}
for L in (0.3, 1.0, 4.0):
    C = 2 * (min(1, L) + 1 / min(1, L)) ** 0.5
    fs = [(lambda s: 1.0, lambda s: 0.0), (np.exp, np.exp), (lambda s: np.cos(3 * s), lambda s: -3 * np.sin(3 * s)),
          (lambda s: np.exp(-20 * s), lambda s: -20 * np.exp(-20 * s))]
    h1 = lambda f, df: I(lambda s: f(s) ** 2 + df(s) ** 2, 0, L) ** 0.5
    for f, df in fs:
        for g, dg in fs:
            lhs = h1(lambda s: f(s) * g(s), lambda s: df(s) * g(s) + f(s) * dg(s))
            true(lhs <= C * h1(f, df) * h1(g, dg), "B2")
# B3: A_1 = 2 pi（打ち切り + 遠方は 2/T）
T = 2000.0
A1 = 2 * (quad(lambda s: 4 * np.sin(s / 2) ** 2 / s**2, 1e-12, T, limit=4000)[0] + 2 / T)
close(A1, 2 * pi, 1e-5)
# B5 等号, B8 等号, 半空間のトレースの定数
close(I(lambda s: (pi * np.cos(pi * s)) ** 2, 0, 1), pi**2 / 2)
close((I(lambda s: np.sin(pi * s) ** 2, 0, 1) * I(lambda s: (pi**2 * np.sin(pi * s)) ** 2, 0, 1)) ** 0.5, pi**2 / 2)
for p in (1, 2, 3.5):
    v = p * I(lambda s: np.exp(-p * s), 0, np.inf) ** ((p - 1) / p) * I(lambda s: np.exp(-p * s), 0, np.inf) ** (1 / p)
    close(v, 1.0)
# B6: ガウス型 exp(-|x|^2/2)
l44 = 2 * pi * I(lambda s: np.exp(-2 * s * s) * s, 0, np.inf)
l22 = 2 * pi * I(lambda s: np.exp(-s * s) * s, 0, np.inf)
g22 = 2 * pi * I(lambda s: s * s * np.exp(-s * s) * s, 0, np.inf)
true(l44**0.5 <= 2 * (l22 * g22) ** 0.5, "B6")
# L^2 に境界値がない例
for j in (1, 7, 100):
    close(I(lambda s: max(0, 1 - j * s) ** 2, 0, 1 / j), 1 / (3 * j))
# 有限要素と差分の固有値の展開（記号計算）
z = sm.symbols("z", positive=True)  # z = pi h
c_fd = (z / 2) / sm.sin(z / 2)
lam_fem = 6 * (1 - sm.cos(z)) / (z**2 * (2 + sm.cos(z)))
true(sm.series(c_fd, z, 0, 4).removeO() == 1 + z**2 / 24, "fd series")
true(sm.series(1 / sm.sqrt(lam_fem), z, 0, 4).removeO() == 1 - z**2 / 24, "fem series")
# H^k の重みの比較: 多項定理の係数は 1 以上 k! 以下
x1, x2, x3 = sm.symbols("x1 x2 x3")
for k in (1, 2, 3, 4):
    cs = sm.Poly((1 + x1 + x2 + x3) ** k, x1, x2, x3).coeffs()
    true(min(cs) >= 1 and max(cs) <= sm.factorial(k), "multinomial")
# 重みつき: p = e^{-|x|}/2 の反例
for aj in (10, 20, 50):
    pw = lambda s: 0.5 * np.exp(-abs(s))
    close(I(lambda s: bump(s - aj) ** 2 / pw(aj) * pw(s), aj - 1, aj + 1), I(lambda y: bump(y) ** 2 * np.exp(-y), -1, 1))
# W の式: V(-L)V^{-1} = -d^2 + W を記号計算で確かめる
s = sm.symbols("s", real=True)
g = sm.Function("g")(s)
for Phi in (s**2 / 2, (1 + s**2) ** sm.Rational(1, 2), (1 + s**2) ** sm.Rational(3, 4)):
    f = sm.exp(Phi / 2) * g
    lhs = sm.exp(-Phi / 2) * (-sm.diff(f, s, 2) + sm.diff(Phi, s) * sm.diff(f, s))
    W = sm.diff(Phi, s) ** 2 / 4 - sm.diff(Phi, s, 2) / 2
    true(sm.simplify(lhs - (-sm.diff(g, s, 2) + W * g)) == 0, "W formula")
true(sm.limit((s**2 / 4 - sm.Rational(1, 2)), s, sm.oo) == sm.oo, "gauss W")
Phi = sm.sqrt(1 + s**2)
true(sm.limit(sm.diff(Phi, s) ** 2 / 4 - sm.diff(Phi, s, 2) / 2, s, sm.oo) == sm.Rational(1, 4), "a=1 W")

# 本文の追加の例: 折れ線の H^1 ノルム、sin の列の距離
close(I(lambda s: min(s, 1 - s) ** 2, 0, 1, [0.5]) + 1.0, 13 / 12)
close(I(lambda s: (np.sin(3 * s) - np.sin(5 * s)) ** 2, 0, pi), pi)
# フーリエ変換の例（求積と閉じた式）
for xi in (0.3, 2.0, 7.0):
    close(I(lambda s: np.cos(s * xi), -1, 1) / np.sqrt(2 * pi), np.sqrt(2 / pi) * np.sin(xi) / xi)
    close(2 * quad(lambda s: np.exp(-s), 0, np.inf, weight="cos", wvar=xi)[0] / np.sqrt(2 * pi),
          np.sqrt(2 / pi) / (1 + xi * xi), 1e-7)
# 長方形の最良定数: 差分行列の固有値
for a_, b_ in ((1, 1), (2, 1)):
    n_ = 40
    vals = []
    for L_ in (a_, b_):
        hL = L_ / n_
        T_ = (2 * np.eye(n_ - 1) - np.eye(n_ - 1, k=1) - np.eye(n_ - 1, k=-1)) / hL**2
        vals.append(np.linalg.eigvalsh(T_)[0])
    close(sum(vals) ** -0.5, 1 / (pi * np.sqrt(a_**-2 + b_**-2)), 1e-3, "rect")
# H^{-1} の振動する右辺: -w'' = sin(m pi x) を差分で解く
for m_ in (1, 4, 9):
    b_ = h * np.sin(m_ * pi * h * np.arange(1, N))
    w_ = np.linalg.solve(K, b_)
    close(np.sqrt(w_ @ K @ w_), 1 / (np.sqrt(2) * m_ * pi), 2e-3, "dual osc")
# 単位円板の r^{|m|} e^{i m theta} のエネルギー
for m_ in (1, 3, 8):
    close(2 * pi * I(lambda s: 2 * m_**2 * s ** (2 * m_ - 1), 0, 1), 2 * pi * m_)

print("check_ch16: all", count, "assertions passed")
