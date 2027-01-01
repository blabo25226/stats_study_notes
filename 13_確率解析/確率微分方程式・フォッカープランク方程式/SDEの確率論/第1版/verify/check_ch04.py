# -*- coding: utf-8 -*-
"""SDEの確率論 第4章の本文・解答の数値と恒等式の検算。

不一致があれば終了コード 1。乱数は使わない（実験は sim_ch04.py）。
"""
import math
import sys

import numpy as np
from scipy import integrate, special, stats

FAIL = []
COUNT = 0


def check(name, got, want, tol=1e-6):
    global COUNT
    COUNT += 1
    if not abs(got - want) <= tol * max(1.0, abs(want)):
        FAIL.append(f"{name}: got {got!r}, want {want!r}")


def check_true(name, cond):
    global COUNT
    COUNT += 1
    if not cond:
        FAIL.append(f"{name}: False")


def quad(f, a, b, **kw):
    return integrate.quad(f, a, b, limit=200, **kw)[0]


E = math.e

# ---- 例題 4.1, 4.2: dX = -dt/2 + dW, (0,3), x=1
s = math.exp
p3 = (s(1) - s(0)) / (s(3) - s(0))
check("reidai exit closed", p3, 1 / (E**2 + E + 1), 1e-12)
check("reidai exit value", p3, 0.0900, 6e-4)
check("reidai ratio", (E**3 - E) / (E - 1), 10.1, 5e-3)


def green(x, y, a, b, sc):
    return (sc(min(x, y)) - sc(a)) * (sc(b) - sc(max(x, y))) / (sc(b) - sc(a))


m1 = lambda y: 2 * math.exp(-y)  # s'=e^x, a=1
tau = quad(lambda y: green(1, y, 0, 3, s) * m1(y), 0, 1) + quad(
    lambda y: green(1, y, 0, 3, s) * m1(y), 1, 3)
check("mean exit Green vs ODE", tau, 2 - 6 * (E - 1) / (E**3 - 1), 1e-9)
check("mean exit value", tau, 1.460, 5e-4)
check("Wald", 2 * (1 - 3 * p3), tau, 1e-9)

# ---- 例題: 占有時間 (0,1), x=1/4
occ = quad(lambda y: 0.25 * 0 + y * 0.75 * 2, 0, 0.25) + quad(lambda y: 0.25 * (1 - y) * 2, 0.25, 0.5)
check("occupation", occ, 1 / 8, 1e-12)
check("occupation share", occ / (0.25 * 0.75), 2 / 3, 1e-12)

# ---- 例 4.11(ii): X^3 の尾の評価
for z in (1.0, 1.5, 2.0):
    lhs = quad(lambda y: math.exp(-y**4 / 2), z, np.inf)
    check_true(f"x3 tail z={z}", lhs <= math.exp(-z**4 / 2) / (2 * z**3))
# (iii) X^2 dt + X dW の確率
for x in (0.5, 2.0):
    sc = lambda y: -math.exp(-2 * y) / 2
    check("x2 explode prob", (sc(x) - sc(0)) / (0 - sc(0)), 1 - math.exp(-2 * x), 1e-12)

# ---- 4 つの場合 (Sigma, N)
check("BM Sigma", quad(lambda z: 2 * z, 0, 1), 1)
check("BM N", quad(lambda y: 2 * (1 - y), 0, 1), 1)
check("sqrt Sigma", quad(lambda z: z * 2 / z, 0, 1), 2)
check("q=2 N", quad(lambda y: (1 / y - 1) * 2 * y, 0, 1), 1)
check_true("sqrt N diverges", quad(lambda y: 2 * (1 - y) / y, 1e-8, 1) > 25)

# ---- 例題 (1+X^2)dW
dens = lambda y: 2 / (1 + y * y)**2
check("m total", quad(dens, -np.inf, np.inf), math.pi)
check("N inf", quad(lambda y: y * dens(y), 0, np.inf), 1)
for x in (0.3, 1.0, 5.0):
    val = quad(lambda y: y * dens(y), 0, x) + x * quad(dens, x, np.inf)
    check("Etau0", val, x * math.atan(1 / x), 1e-9)

# ---- 例題 CIR 定常確率
check("cir prob", stats.gamma(2, scale=0.5).cdf(0.5), 1 - 2 / E, 1e-12)
check("cir prob value", 1 - 2 / E, 0.264, 2e-3)

# ---- 定常密度の流れ 0（OU, CIR, c 型）
h = 1e-5
for b, a, pi, x in [
    (lambda x: -x, lambda x: 1.0, lambda x: math.exp(-x * x), 0.7),
    (lambda x: 1 - x, lambda x: x, lambda x: x * math.exp(-2 * x), 0.8),
    (lambda x: -1.3 * x / (1 + x * x), lambda x: 1.0, lambda x: (1 + x * x)**-1.3, 0.6),
]:
    d = (a(x + h) * pi(x + h) - a(x - h) * pi(x - h)) / (2 * h)
    check("zero flux", 0.5 * d, b(x) * pi(x), 1e-7)

# ---- 田中: E|Z-1|, E L^1_1
EZ1 = quad(lambda z: abs(z - 1) * stats.norm.pdf(z), -12, 1) + quad(
    lambda z: abs(z - 1) * stats.norm.pdf(z), 1, 12)
check("E|Z-1|", EZ1, 2 * stats.norm.pdf(1) + 2 * stats.norm.cdf(1) - 1, 1e-10)
check("E|Z-1| table", 2 * 0.2420 + 2 * 0.8413 - 1, 1.1666, 1e-10)
check("EL1", EZ1 - 1, 0.167, 3e-3)
check("EL1 density", quad(lambda t: stats.norm.pdf(1, scale=math.sqrt(t)), 0, 1), EZ1 - 1, 1e-8)
check("EL0", math.sqrt(2 / math.pi), 0.798, 1e-3)

# ---- 比較定理の数値
check("P(Z>1)", stats.norm.sf(1), 0.1587, 1e-4)
check("P(Z>2)", stats.norm.sf(2), 0.0228, 2e-3)

# ---- Feller 拡散: psi の ODE と公式
for r, sig in [(0.5, 1.0), (-0.5, 1.0), (0.0, 1.3)]:
    def psi(t, lam):
        k = sig**2 * t / 2 if r == 0 else sig**2 * (math.exp(r * t) - 1) / (2 * r)
        return lam * math.exp(r * t) / (1 + lam * k), k
    for t in (0.4, 1.7):
        lam = 0.8
        d = (psi(t + h, lam)[0] - psi(t - h, lam)[0]) / (2 * h)
        v, k = psi(t, lam)
        check("psi ODE", d, r * v - sig**2 / 2 * v * v, 1e-7)
        x = 2.0
        lim = math.exp(-x * psi(t, 1e12)[0])
        check("P(T<=t)", lim, math.exp(-x * math.exp(r * t) / k), 1e-8)
# 例 4.28 と演習 4.8
check("extinction prob", math.exp(-2 * 0.5 * 2), math.exp(-2), 1e-12)
check("e^-2", math.exp(-2), 0.1353, 4e-4)
check("survival", 1 - 0.1353, 0.8647, 1e-12)
u = math.log(2) / (2 + math.log(2))
check("u median", u, 0.2574, 3e-4)
tm = -2 * math.log(u)
check("median", tm, 2.71, 2e-3)
S = lambda t: 1 - math.exp(-2 * math.exp(-t / 2) / (1 - math.exp(-t / 2)))
check("S(median)", S(tm), 0.5, 1e-12)
check("hazard", -(math.log(S(30 + h)) - math.log(S(30 - h))) / (2 * h), 0.5, 1e-5)
check("log3.885", math.log(3.885), 1.357, 3e-4)

# ---- 止めた CIR: PDE と公式
kap, m_, sig = 1.0, 0.5, 1.5
q = 2 * kap * m_ / sig**2
kp = 2 * kap / sig**2


def Scir(t, x):
    return special.gammainc(1 - q, kp * x / math.expm1(kap * t))


for t, x in [(0.5, 0.4), (2.0, 1.1)]:
    h2 = 1e-4
    dt = (Scir(t + h2, x) - Scir(t - h2, x)) / (2 * h2)
    dx = (Scir(t, x + h2) - Scir(t, x - h2)) / (2 * h2)
    dxx = (Scir(t, x + h2) - 2 * Scir(t, x) + Scir(t, x - h2)) / h2**2
    check("CIR PDE", dt, kap * (m_ - x) * dx + sig**2 * x / 2 * dxx, 1e-5)
t = 12.0
check("CIR hazard", -(math.log(Scir(t + h, 1)) - math.log(Scir(t - h, 1))) / (2 * h), kap * (1 - q), 1e-3)
z = 0.7
check("q=0 reduces", special.gammainc(1, z), 1 - math.exp(-z), 1e-12)

# ---- CIR の下側の往復の式（定理4.19）: u' と Lu=-f
f = lambda y: 1 + y
spr = lambda x: x**-q * math.exp(kp * (x - 1))
mpr = lambda x: 2 * math.exp(kp) / sig**2 * x**(q - 1) * math.exp(-kp * x)
up = lambda x: -spr(x) * quad(lambda y: f(y) * mpr(y), 0, x)
for x in (0.2, 0.9):
    d = (up(x + h) - up(x - h)) / (2 * h)
    check("Lu=-f", kap * (m_ - x) * up(x) + sig**2 * x / 2 * d, -f(x), 1e-5)
check("u'(0+)", up(1e-7), -2 * f(0) / (sig**2 * q), 1e-5)

# ---- 演習
check("ex1", (1 - math.exp(1)) / (math.exp(-1) - math.exp(1)), E / (E + 1), 1e-12)
check("ex1 value", E / (E + 1), 0.7311, 2e-4)
sc = lambda x: 2 * math.sqrt(x)
check("ex2", (sc(1) - sc(0.5)) / (sc(2) - sc(0.5)), math.sqrt(2) - 1, 1e-12)
for x in (0.2, 0.7):
    val = quad(lambda y: y * (1 - x) * y * 2, 0, x) + quad(lambda y: x * (1 - y) * y * 2, x, 1)
    check("ex3", val, (x - x**3) / 3, 1e-10)
for sg, qq, var in [(2, 1.0, 1.0), (3, 4 / 9, 9 / 4)]:
    check("ex4 q", 4 / sg**2, qq)
    g = stats.gamma(qq, scale=1 / qq)
    check("ex4 mean", g.mean(), 1.0)
    check("ex4 var", g.var(), var)
check("ex5 mass", quad(lambda x: 2 * x * (1 - x), 0, 1), 1 / 3)
check("ex5 norm", quad(lambda x: 6 * x * (1 - x), 0, 1), 1)
for z_ in (1.0, 1.7):
    check_true("ex6 tail", 2 * quad(lambda y: math.exp(-y**4 / 2), z_, np.inf) <= math.exp(-z_**4 / 2) / z_**3)
    check_true("ex7 tail", quad(lambda y: math.exp(-2 * y**3 / 3), z_, np.inf) <= math.exp(-2 * z_**3 / 3) / (2 * z_**2))
u_wf = lambda x: -2 * (x * math.log(x) + (1 - x) * math.log(1 - x))
for x in (0.1, 0.6):
    val = quad(lambda y: y * (1 - x) * 2 / (y * (1 - y)), 0, x) + quad(
        lambda y: x * (1 - y) * 2 / (y * (1 - y)), x, 1)
    check("ex11 Green", val, u_wf(x), 1e-9)
check("ex11 value", u_wf(0.1), 0.65, 1e-3)
check("ex11 table", -2 * (0.1 * -2.3026 + 0.9 * -0.1055), 0.6504, 5e-5)
check("log0.9 table", -0.0458 * 2.3026, -0.1055, 5e-5)
for x in (0.1, 0.37, 0.8):
    two = 2 * (1 - x) * quad(lambda y: 1 / (1 - y), 0, x) + 2 * x * quad(lambda y: 1 / y, x, 1)
    check("ex11 split integral", two, -2 * (x * math.log(x) + (1 - x) * math.log(1 - x)), 1e-9)
# 定常でない時刻のCIRのラプラス変換（reidai 4.half の P(X_t=0)=0）
_kap, _m, _sig, _x, _lam, _h = 1.0, 0.25, 1.0, 0.5, 3.0, 1e-5
_q = 2 * _kap * _m / _sig**2
_k = lambda t: _sig**2 * (1 - math.exp(-_kap * t)) / (2 * _kap)
_psi = lambda t: _lam * math.exp(-_kap * t) / (1 + _lam * _k(t))
_phi = lambda t: _q * math.log(1 + _lam * _k(t))
for t in (0.3, math.log(3)):
    check("laplace psi", (_psi(t + _h) - _psi(t - _h)) / (2 * _h), -_kap * _psi(t) - _sig**2 / 2 * _psi(t)**2, 1e-7)
    check("laplace phi", (_phi(t + _h) - _phi(t - _h)) / (2 * _h), _kap * _m * _psi(t), 1e-7)
for c in (0.8, 2.0):
    Z = quad(lambda x: (1 + x * x)**-c, -np.inf, np.inf)
    nu = 2 * c - 1
    x0 = 0.9
    check("ex12 t", (1 + x0 * x0)**-c / Z, math.sqrt(nu) * stats.t(nu).pdf(math.sqrt(nu) * x0), 1e-6)

# ---- 演習 4.14: 累積量
k_d = 3.0  # lambda = k/delta
shape, rate = 4 * k_d, 2.0
cum = [shape * math.factorial(n - 1) / rate**n for n in range(1, 5)]
check("ex14 mean", cum[0] - k_d, k_d)
check("ex14 var", cum[1], k_d)
check("ex14 third", cum[2], k_d)
check("ex14 fourth", cum[3], 1.5 * k_d)

# ---- ロジスティックの定常分布（p>1）
p_, K = 2.5, 3.0
dens_l = lambda x: x**(p_ - 2) * math.exp(-p_ * x / K)
Z = quad(dens_l, 0, np.inf)
check("logistic stationary", dens_l(1.2) / Z, stats.gamma(p_ - 1, scale=K / p_).pdf(1.2), 1e-6)
# ベッセル: s, m
for d in (0.5, 3.0):
    x = 1.3
    spx = lambda y: y**(1 - d)
    dsp = (spx(x + h) - spx(x - h)) / (2 * h)
    check("bessel Ls", (d - 1) / (2 * x) * spx(x) + 0.5 * dsp, 0.0, 1e-7)

# ---- 例題 alpha, ロジスティックの定常
for al in (0.3, 0.45):
    check("alpha Sigma0", quad(lambda z: 2 * z**(1 - 2 * al), 0, 1), 1 / (1 - al), 1e-7)
    check("alpha N0", quad(lambda y: 2 * (1 - y) * y**(-2 * al), 0, 1), 2 / ((1 - 2 * al) * (2 - 2 * al)), 1e-6)
al = 1.5
check("alpha Ninf", quad(lambda y: 2 * (y - 1) * y**(-2 * al), 1, np.inf), 2 / ((2 * al - 2) * (2 * al - 1)), 1e-7)
g_l = stats.gamma(1, scale=50)
check("logistic mean", g_l.mean(), 50)
check("logistic prob", g_l.cdf(5), 0.0952, 1e-3)

check("half gamma", special.gammainc(0.5, 0.5), 2 * stats.norm.cdf(1) - 1, 1e-12)
check("half value", special.gammainc(0.5, 2 * 0.5 / math.expm1(math.log(3))), 0.6826, 2e-4)

print(f"checks: {COUNT}, failures: {len(FAIL)}")
for msg in FAIL:
    print("FAIL", msg)
sys.exit(1 if FAIL else 0)
