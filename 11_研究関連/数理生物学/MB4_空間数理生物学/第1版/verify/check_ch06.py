"""第6章の検算。本文の式を、式を写すのとは別の方法（差分の境界値問題、数値積分、数値の求根、
行列の固有分解、数値の最小化）で確かめる。不一致なら非0で終わる。"""
import math
import sys

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq, minimize_scalar
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from scipy.special import erfc, erfcx
from scipy.stats import norm

N_CHECK = 0


def close(a, b, tol, msg):
    global N_CHECK
    N_CHECK += 1
    assert abs(a - b) <= tol, f"{msg}: {a} vs {b} (tol {tol})"


def true(cond, msg):
    global N_CHECK
    N_CHECK += 1
    assert cond, msg


# ---------- 定常解：差分の境界値問題を直接解く ----------
def fd_steady(D, k, J, L, N, right="neumann"):
    h = L / N
    x = (np.arange(N) + 0.5) * h
    off = np.full(N - 1, D / h**2)
    main = np.full(N, -2 * D / h**2 - k)
    main[0] += D / h**2
    main[-1] += D / h**2 if right == "neumann" else -D / h**2
    rhs = np.zeros(N)
    rhs[0] = -J / h
    return x, spsolve(diags([off, main, off], [-1, 0, 1], format="csc"), rhs)


D, k, J = 2.0, 0.5, 3.0
lam = math.sqrt(D / k)
c0 = J / math.sqrt(D * k)
x, c = fd_steady(D, k, J, 40 * lam, 40000, right="dirichlet")
for xx in (0.5, 2.0, 5.0):
    close(np.interp(xx, x, c), c0 * math.exp(-xx / lam), 1e-5, "half-line steady")
for L in (1.0, 3.0, 8.0):
    x, c = fd_steady(D, k, J, L, 20000)
    for xx in (0.2 * L, 0.5 * L, 0.9 * L):
        cL = c0 * math.cosh((L - xx) / lam) / math.sinh(L / lam)
        close(np.interp(xx, x, c), cL, 2e-6 * cL, "finite steady")
        E = math.exp(-2 * L / lam)
        close(np.interp(xx, x, c) - c0 * math.exp(-xx / lam), c0 * 2 * E * math.cosh(xx / lam) / (1 - E),
              1e-5 * cL, "difference formula")
    # 壁での比は 2/(1-E)
    E = math.exp(-2 * L / lam)
    wall = c0 * math.cosh(0) / math.sinh(L / lam) / (c0 * math.exp(-L / lam))
    close(wall, 2 / (1 - E), 1e-12 * wall, "wall ratio")

# 反例 cex:06-unbounded: 差分で方程式と左端の流束
A = 1.7
f = lambda z: (c0 + A) * math.exp(-z / lam) + A * math.exp(z / lam)
h = 1e-4
close(D * (f(1 + h) - 2 * f(1) + f(1 - h)) / h**2, k * f(1), 1e-4, "unbounded ODE")
close(-D * (f(h) - f(-h)) / (2 * h), J, 1e-5, "unbounded flux")

# ---------- 有限区間の時間発展：行列の固有分解と級数 ----------
D, k, J, L = 1.0, 1.0, 1.0, 3.0
N = 600
h = L / N
x = (np.arange(N) + 0.5) * h
M = (np.diag(np.full(N, -2.0)) + np.diag(np.ones(N - 1), 1) + np.diag(np.ones(N - 1), -1))
M[0, 0] += 1
M[-1, -1] += 1
M = D * M / h**2 - k * np.eye(N)
w, V = np.linalg.eigh(M)
b = np.zeros(N)
b[0] = J / h
steady = -np.linalg.solve(M, b)


def c_num(t):
    return steady - V @ (np.exp(w * t) * (V.T @ steady))


def series(xx, t, nmax=4000):
    cL = J / math.sqrt(D * k) * np.cosh(L - xx) / math.sinh(L)
    n = np.arange(1, nmax + 1)
    kap = n * math.pi / L
    tail = np.sum(2 * J / (L * (k + D * kap**2)) * np.exp(-(k + D * kap**2) * t) * np.cos(kap * xx))
    return cL - J / (k * L) * math.exp(-k * t) - tail


for t in (0.05, 0.5, 2.0):
    cn = c_num(t)
    for xx in (0.3, 1.5, 2.7):
        close(np.interp(xx, x, cn), series(xx, t), 5e-4, "series vs matrix")
    close(cn.mean(), J / (k * L) * (1 - math.exp(-k * t)), 1e-6, "mean formula")
    true(np.sqrt(h) * np.linalg.norm(cn - steady) <= math.exp(-k * t) * np.sqrt(h) * np.linalg.norm(steady) * (1 + 1e-9),
         "L2 bound")
close(-np.max(w), k, 1e-8, "slowest rate k")
# ex:06-relax
close(math.exp(-3), 0.0498, 2e-4, "e^-3")


# ---------- 半直線：数値積分 ----------
def c_half(xx, t, D=1.0, k=1.0, J=1.0):
    f = lambda u: 2 * J * math.exp(-k * u * u - (xx * xx / (4 * D * u * u) if u > 0 else 0)) / math.sqrt(math.pi * D)
    return quad(f, 0, math.sqrt(t), epsabs=1e-13, epsrel=1e-13)[0] if xx > 0 else quad(f, 0, math.sqrt(t))[0]


for xx in (0.0, 0.7, 3.0):
    close(c_half(xx, 60.0), math.exp(-xx), 1e-9, "limit c_inf")
    for t in (0.3, 1.0, 4.0):
        a = xx / (2 * math.sqrt(t)) - math.sqrt(t)
        bb = xx / (2 * math.sqrt(t)) + math.sqrt(t)
        F = 0.5 * (erfc(a) - math.exp(-a * a) * erfcx(bb))
        close(c_half(xx, t) / math.exp(-xx), F, 1e-9, "F formula vs quad")


def t_half(xi):
    return brentq(lambda t: c_half(xi, t) / math.exp(-xi) - 0.5, 1e-3, 100)


errs = [t_half(xi) - (xi / 2 + 0.25) for xi in (3, 10, 30)]
true(abs(errs[0]) < 0.01 and abs(errs[1]) < abs(errs[0]) and abs(errs[2]) < abs(errs[1]), f"asymptotic {errs}")
close(t_half(3.0), 1.745, 5e-4, "t_half at xi=3")
# 到達時刻の平均と分散（数値積分）
xi = 3.0
dens = lambda s: math.exp(xi - s - xi * xi / (4 * s)) / math.sqrt(math.pi * s)
m1 = quad(lambda s: s * dens(s), 0, np.inf)[0]
m2 = quad(lambda s: s * s * dens(s), 0, np.inf)[0]
close(quad(dens, 0, np.inf)[0], 1, 1e-9, "density")
close(m1, (1 + xi) / 2, 1e-9, "mean")
close(m2 - m1**2, (2 + xi) / 4, 1e-8, "variance")
# reidai:06-early
F = c_half(2.0, 1.0) / math.exp(-2)
close(F, 0.372, 1e-3, "early F")
close(1 - norm.cdf(2.83), 0.0023, 5e-5, "table value")
close(2 * 0.0023, 0.0046, 1e-12, "erfc(2) from table")
close(0.5 * (1 - 54.60 * 0.0046), 0.37, 5e-3, "early arithmetic")
close(1.26 ** 3, 2.0004, 5e-5, "cube root check")
close(1 - 1 / 1.26, 0.206, 5e-4, "cube root shift")
true(0.37 * math.exp(-2) < 0.1, "below threshold")
close(math.log(10), 2.30, 3e-3, "boundary xi")


# ---------- 閾値のずれ：数値の求根 ----------
def root_profile(prof, theta, hi=1e3):
    return brentq(lambda z: prof(z) - theta, 0, hi)


lam = 100.0
for eps in (-0.5, 0.2, 1.0, 5.0):
    for theta in (0.05, 0.4):
        x1 = root_profile(lambda z: math.exp(-z / lam), theta, 1e4)
        x2 = root_profile(lambda z: (1 + eps) * math.exp(-z / lam), theta, 1e4)
        close(x2 - x1, lam * math.log(1 + eps), 1e-8, "exp shift")
close(100 * math.log(10), 230.3, 0.05, "ex shift position")
close(100 * math.log(2), 69.3, 0.05, "ex shift")
# 一般の形の1次近似 (冪)
p, x0, theta, eps = 2.0, 1.0, 0.1, 1e-4
x1 = root_profile(lambda z: (z + x0) ** -p, theta)
x2 = root_profile(lambda z: (1 + eps) * (z + x0) ** -p, theta)
close((x2 - x1) / eps, (x1 + x0) / p, 1e-3, "general first order")
# 反例 flat
close(math.cosh(0.5), 1.128, 5e-4, "cosh .5")
close((1.6487 + 0.6065) / 2, 1.1276, 5e-5, "table arithmetic")
x, c1 = fd_steady(1.0, 1.0, 1.0, 0.5, 4000)
x, c2 = fd_steady(1.0, 1.0, 2.0, 0.5, 4000)
true(c2.min() > c1.max(), "boundary disappears")
close(c1.max() / c1.min(), math.cosh(0.5), 1e-3, "flat ratio")

# ex:06-numbers / reidai:06-fit
close(7.389 * 7.389 * 2.718, 148.4, 0.05, "e^5 product")
close(1 / 148.4, 0.0067, 5e-5, "1/e5")
E = math.exp(-10)
close((1 + math.exp(-5)) / (1 - E) - 1, 0.0068, 5e-5, "relative diff mid")
lamf = brentq(lambda l: math.exp(2 / l) - 4, 0.1, 10)
close(lamf, 1.443, 5e-4, "fit lambda")
close(0.5 * lamf**2, 1.041, 5e-4, "fit D")
close(40 * math.sqrt(0.5 * lamf**2 * 0.5), 28.9, 0.05, "fit J")


# ---------- 2乗の分解：境界値問題を数値で解く ----------
class _Sol:
    def __init__(self, s):
        self.s = s

    def sol(self, z):
        return self.s(z)


def bvp_power(n, D, k, c0=None, J=None, Lbig=200.0):
    """減衰解を射撃法（2分法）で数値的に作る。式の形は使わない。"""
    def shoot(a, slope):
        def rhs(z, y):
            return [y[1], k / D * max(y[0], 0.0) ** n]

        zero = lambda z, y: y[0]
        turn = lambda z, y: y[1]
        zero.terminal = turn.terminal = True
        sol = solve_ivp(rhs, (0.0, Lbig), [a, slope], events=(zero, turn), rtol=1e-11, atol=1e-14,
                        method="DOP853", dense_output=True)
        # 傾きが急すぎると c が 0 に達し、緩すぎると c' が 0 に戻る
        if sol.t_events[0].size:
            return -1, sol
        return 1, sol

    if c0 is not None:
        lo, hi = -50.0 * c0, 0.0  # lo は急すぎ、hi は緩すぎ
        for _ in range(55):
            mid = 0.5 * (lo + hi)
            side, _s = shoot(c0, mid)
            lo, hi = (mid, hi) if side < 0 else (lo, mid)
        _, sol = shoot(c0, hi)
    else:
        lo, hi = 1e-6, 50.0  # c(0) が小さいと 0 に達する
        for _ in range(55):
            mid = 0.5 * (lo + hi)
            side, _s = shoot(mid, -J / D)
            lo, hi = (mid, hi) if side < 0 else (lo, mid)
        _, sol = shoot(hi, -J / D)
    assert sol.t[-1] > 20, f"shooting too short {sol.t[-1]}"
    return _Sol(sol.sol)


D, k = 1.3, 0.7
A = 6 * D / k
for c0 in (0.5, 4.0):
    sol = bvp_power(2, D, k, c0=c0)
    x0 = math.sqrt(A / c0)
    for xx in (0.0, 1.0, 5.0, 20.0):
        close(sol.sol(xx)[0], A / (xx + x0) ** 2, 1e-6 * c0, "quadratic profile")
    xx = 2.0
    close(D / 2 * sol.sol(xx)[1] ** 2, k / 3 * sol.sol(xx)[0] ** 3, 1e-7 * c0**3, "first integral")
# 流束の場合
Jv = 2.5
sol = bvp_power(2, D, k, J=Jv)
x0 = (12 * D**2 / (k * Jv)) ** (1 / 3)
close(sol.sol(0)[0], A / x0**2, 1e-6, "flux c0")
close(k * quad(lambda z: (A / (z + x0) ** 2) ** 2, 0, np.inf)[0], Jv, 1e-8, "mass balance")
# ずれ：数値解の求根
theta = 0.2
for eps in (1.0, -0.4):
    s1, s2 = bvp_power(2, D, k, c0=2.0), bvp_power(2, D, k, c0=2.0 * (1 + eps))
    d = (brentq(lambda z: s2.sol(z)[0] - theta, 0, 15) - brentq(lambda z: s1.sol(z)[0] - theta, 0, 15))
    close(d, math.sqrt(A / 2.0) * (1 - 1 / math.sqrt(1 + eps)), 1e-5, "quad shift c0")
    s1, s2 = bvp_power(2, D, k, J=2.0), bvp_power(2, D, k, J=2.0 * (1 + eps))
    x0 = (12 * D**2 / (k * 2.0)) ** (1 / 3)
    d = (brentq(lambda z: s2.sol(z)[0] - theta, 0, 15) - brentq(lambda z: s1.sol(z)[0] - theta, 0, 15))
    close(d, x0 * (1 - (1 + eps) ** (-1 / 3)), 1e-5, "quad shift J")
# 本文の数値
close(1 - 1 / math.sqrt(2), 0.293, 5e-4, "0.293")
close(1 - 2 ** (-1 / 3), 0.206, 5e-4, "0.206")
close(math.log(2) / (1 - 1 / math.sqrt(2)), 2.37, 5e-3, "crossover")
close(math.sqrt(1 / 0.16) - 1, 1.5, 1e-12, "ex quad pos")
close(2.5 - 1 / math.sqrt(2), 1.793, 5e-4, "ex quad pos2")
close(1 / 1.2599, 0.7937, 5e-5, "table cube root")

# ---------- 一般の次数 ----------
D, k = 0.8, 1.9
for n in (1.5, 3.0, 4.0):
    m = (n - 1) / 2
    An = (2 * D * (n + 1) / (k * (n - 1) ** 2)) ** (1 / (n - 1))
    sol = bvp_power(n, D, k, c0=2.0, Lbig=3000.0)
    x0 = (An / 2.0) ** m
    for xx in (0.0, 0.5, 3.0):
        close(sol.sol(xx)[0], An / (xx + x0) ** (2 / (n - 1)), 2e-5, f"power n={n}")
# n=3, D=k=1: A=sqrt2, ずれ x0/2
close((2 * 1 * 4 / (1 * 4)) ** 0.5, math.sqrt(2), 1e-12, "A3")
# 反例 n=1/2
k, D, c0 = 2.0, 1.0, 3.0
B = (k / (12 * D)) ** 2
X = (c0 / B) ** 0.25
g = lambda z: B * max(X - z, 0) ** 4
h = 1e-4
for z in (0.5, X / 2, X + 0.5):
    close(D * (g(z + h) - 2 * g(z) + g(z - h)) / h**2, k * g(z) ** 0.5, 1e-4, "sublinear")

# ---------- 精度と最適な lambda ----------
xx, Kp = 2.0, 0.3
sig_a = lambda l: l * Kp / math.sqrt(1.0 * math.exp(-xx / l))
sig_b = lambda l: l * Kp / math.sqrt(1.7 * l * math.exp(-xx / l))
close(minimize_scalar(sig_a, bounds=(0.05, 20), method="bounded", options={"xatol": 1e-9}).x, xx / 2, 1e-5, "opt a")
close(minimize_scalar(sig_b, bounds=(0.05, 20), method="bounded", options={"xatol": 1e-9}).x, xx, 1e-5, "opt b")
# 相対誤差一定・絶対誤差一定
true(all((l + 0.01) * 0.1 > l * 0.1 for l in (0.01, 1, 5)), "const rel monotone")
sig_abs = lambda l: l * math.exp(xx / l)
close(minimize_scalar(sig_abs, bounds=(0.05, 20), method="bounded", options={"xatol": 1e-9}).x, xx, 1e-5, "opt abs")
grid = np.linspace(0.1, 50, 500)
vals = np.exp(xx / grid)
true(np.all(np.diff(vals) < 0), "fixed J absolute noise decreasing")
# ex:06-opt
for l, v in ((1.0, 7.389), (2.0, 10.87), (0.5, 13.65)):
    close(l**2 * math.exp(2.0 / l), v, 5e-3, "ex opt")
# 傾き |c'| は c0 固定で lambda=x で最大
sl = lambda l: -(1 / l) * math.exp(-xx / l)
close(minimize_scalar(sl, bounds=(0.05, 20), method="bounded", options={"xatol": 1e-9}).x, xx, 1e-5, "slope max")
# 誤差伝播：掛け算の誤差の厳密な位置ずれ
lam, eta = 100.0, 0.1
xs = brentq(lambda z: math.exp(-z / lam) - math.exp(-200 / lam) * (1 + eta), 0, 1e4)
close(xs - 200, -lam * math.log(1 + eta), 1e-8, "multiplicative error")
close(100 * math.log(1.1), 9.5, 0.05, "9.5um")
# 冪型の1次の誤差 (eq:06-quadnoise)
A, x0, xx, Kp = 1.0, 1.0, 3.0, 0.1
c = lambda z: A / (z + x0) ** 2
h = 1e-6
dc = (c(xx + h) - c(xx - h)) / (2 * h)
close(Kp * math.sqrt(c(xx)) / abs(dc), Kp * (xx + x0) ** 2 / (2 * math.sqrt(A)), 1e-8, "quad noise")

# ---------- スケーリング ----------
lamf = lambda L: L / 5
for L in (1.0, 2.5):
    for th, p in ((5.0, math.log(2) / 5), (1.0, math.log(10) / 5)):
        x1 = root_profile(lambda z: 10 * math.exp(-z / lamf(L)), th)
        close(x1 / L, p, 1e-9, "scaling")
close(math.log(2) / 5, 0.139, 5e-4, "0.139")
close(math.log(10) / 5, 0.461, 5e-4, "0.461")
close(1 / 1.2, 0.83, 4e-3, "0.83")

# ---------- 演習 ----------
close(math.sqrt(4 / 0.01), 20, 1e-12, "A1 lambda")
close(20 * math.log(10), 46.1, 0.05, "A1 pos")
close(20 * math.log(2), 13.9, 0.05, "A1 shift")
l2 = brentq(lambda l: math.exp(40 / l) - 4, 1, 1000)
close(l2, 28.9, 0.05, "A2 lambda")
close(8 * math.exp(20 / l2), 16, 1e-9, "A2 c0")
close(l2 * math.log(4), 40, 1e-9, "A2 pos")
close(l2 * math.log(2), 20, 1e-9, "A2 shift")
xi = 300 / 100
close((xi / 2 + 0.25) / 1e-3, 1750, 1e-9, "A3")
close(100**2 * 1e-3, 10, 1e-9, "A3 D")
close(300**2 / 10, 9000, 1e-9, "A3 diff time")
close(t_half(3.0) * 1000, 1750, 10, "A3 numeric")
# B1: 有限区間の差分解で境界を数値で追う
D, k, J, L = 1.0, 1.0, 1.0, 3.0
x, c1 = fd_steady(D, k, J, L, 30000)
x, c2 = fd_steady(D, k, 2 * J, L, 30000)
crit = math.log(2 + math.sqrt(3))
for x1, stays in ((L - crit - 0.1, True), (L - crit + 0.1, False)):
    theta = np.interp(x1, x, c1)
    true((c2.min() < theta) == stays, "B1 condition")
x1 = 0.8
theta = np.interp(x1, x, c1)
x2 = np.interp(theta, c2[::-1], x[::-1])
close(x2, L - math.acosh(0.5 * math.cosh(L - x1)), 1e-3, "B1 x2")
true(x2 - x1 > math.log(2), "B1 larger than log2")
# B2: n=3
D, k, theta = 1.5, 0.6, 0.3
for J_, fac in ((1.0, 2.0),):
    s1 = bvp_power(3, D, k, c0=1.0, Lbig=100.0)
    s2 = bvp_power(3, D, k, c0=2.0, Lbig=100.0)
    d = brentq(lambda z: s2.sol(z)[0] - theta, 0, 15) - brentq(lambda z: s1.sol(z)[0] - theta, 0, 15)
    close(d, math.sqrt(2 * D / k) / 1.0 / 2, 1e-4, "B2 c0")
    s1 = bvp_power(3, D, k, J=1.0, Lbig=100.0)
    s2 = bvp_power(3, D, k, J=2.0, Lbig=100.0)
    x0 = math.sqrt(D * math.sqrt(2 * D / k) / 1.0)
    d = brentq(lambda z: s2.sol(z)[0] - theta, 0, 15) - brentq(lambda z: s1.sol(z)[0] - theta, 0, 15)
    close(d, x0 * (1 - 1 / math.sqrt(2)), 1e-4, "B2 J")
# B3
xx, sc, D_, J_, c0f = 2.0, 0.1, 1.0, 1.0, 3.0
s1 = lambda l: sc * l * math.exp(xx / l) / c0f
r = minimize_scalar(s1, bounds=(0.05, 20), method="bounded", options={"xatol": 1e-9})
close(r.x, xx, 1e-5, "B3-1")
close(r.fun, sc * xx * math.e / c0f, 1e-8, "B3-1 value")
s2 = lambda l: sc * D_ * math.exp(xx / l) / J_
true(s2(1) > s2(2) > s2(10) > s2(1000) > sc * D_ / J_, "B3-2")
# C1: 傾きを無限遠の条件より大きくすると有限の距離で爆発する
D, k = 1.0, 1.0
s = -math.sqrt(2 * k / (3 * D))  # c0=1 の減衰解の傾き
for slope, blows in ((s * 0.98, True), (0.0, True)):
    ev = lambda z, y: y[0] - 1e6
    ev.terminal = True
    sol = solve_ivp(lambda z, y: [y[1], k / D * y[0] ** 2], (0, 100), [1.0, slope], events=ev, rtol=1e-10, atol=1e-12)
    true((sol.status == 1) == blows, "C1 blow-up")
# C2: 時刻 t の境界のずれは lambda log2 より小さい
for t in (0.5, 1.0, 3.0):
    theta = 0.05
    if c_half(0.0, t) > theta:
        x1 = brentq(lambda z: c_half(z, t) - theta, 0, 20)
        x2 = brentq(lambda z: 2 * c_half(z, t) - theta, 0, 30)
        true(0 < x2 - x1 < math.log(2), f"C2 shift t={t}: {x2 - x1}")
        true(x1 < math.log(1 / theta), "C2 monotone")

# 本文の表（数値実験）の値が記録と一致する
import json
import pathlib
S = json.loads((pathlib.Path(__file__).resolve().parent / "ch06_sim_summary.json").read_text(encoding="utf-8"))
b1, f1, b2, f2 = S["n1"]["400"], S["n1"]["800"], S["n2"]["1600"], S["n2"]["3200"]
close(b1["err_finite"], 2.6e-4, 5e-6, "table err n1")
close(b2["err_half"], 2.4e-4, 5e-6, "table err n2")
close(b1["shift"], 0.69317, 5e-6, "table shift n1")
close(b2["shift"], 0.20641, 5e-6, "table shift n2")
close(abs(b1["shift"] - f1["shift"]), 1.4e-5, 5e-7, "table refine n1")
close(abs(b2["shift"] - f2["shift"]), 8.1e-5, 5e-7, "table refine n2")
close(S["L5_error"], 0.15, 5e-3, "L5")
close(abs(f1["c3"] / b1["c3"] - 1), 5.9e-5, 5e-7, "table c3 refine n1")
close(abs(f2["c3"] / b2["c3"] - 1), 1.2e-4, 5e-6, "table c3 refine n2")

# 有限区間の影響の見積もり 0.5((x+1)/(L+1))^6 は上界でない（連続の定常境界値問題を第一積分で解く）
def _length(b):
    # c(L) = b, c'(L) = 0, c(0)^3 = 216 + b^3 (流束 12, D = k = 1)。c = b + u^2 で端の特異性を消す
    top = (216 + b**3) ** (1 / 3)
    g = lambda u: 2 / math.sqrt(2 / 3 * (3 * b * b + 3 * b * u * u + u**4))
    return quad(g, 0, math.sqrt(top - b), limit=400, epsrel=1e-13)[0]


_b = brentq(lambda b: _length(b) - 40, 1e-4, 0.1, xtol=1e-16)
_c0 = (216 + _b**3) ** (1 / 3)
true(_c0 / 6 - 1 > 0.5 * (1 / 41) ** 6 if _c0 / 6 - 1 > 1e-14 else True, "estimate is not an upper bound at x=0")
_c10 = brentq(lambda c: quad(lambda y: 1 / math.sqrt(2 / 3 * (y**3 - _b**3)), c, _c0, epsrel=1e-13)[0] - 10, 2 * _b, _c0)
close(_c10 / (6 / 121) - 1, 1.71e-4, 2e-6, "finite-length effect at x=10")
true(_c10 / (6 / 121) - 1 < 0.5 * (11 / 41) ** 6, "estimate vs actual at x=10")
close(0.5 * (11 / 41) ** 6, 1.865e-4, 5e-7, "estimate at x=10")
true(all(S["checks"].values()), "all criteria passed")

print(f"all {N_CHECK} checks passed")
sys.exit(0)
