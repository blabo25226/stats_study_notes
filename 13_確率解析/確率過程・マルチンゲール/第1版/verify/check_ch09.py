"""PR3 第9章「ブラウン運動 II」の本文と解答の数値・有限の反例・恒等式を assert で確かめる。

使い方: python verify/check_ch09.py   （不一致があれば AssertionError で非0終了）

乱数は使わない（離散化の実験は sim_ch09.py）。決めた母数での値と、有限の場合の恒等式だけを調べるので、
一般の主張（強マルコフ性、a.s. の収束、可測性）の証明の代わりにはならない。
両側の壁の級数は、固有関数展開と、単純ランダムウォークの全経路の数え上げという、本文とは別の経路でも確かめた。
"""
from fractions import Fraction as F
from itertools import product
from math import asin, atan, e, exp, inf, isclose, log, pi, sin, sqrt

import sympy as sp
from scipy.integrate import dblquad, quad
from scipy.optimize import minimize
from scipy.stats import norm

Phi = norm.cdf


def near(a, b, tol=1e-8):
    assert isclose(a, b, rel_tol=tol, abs_tol=tol), (a, b)


def phi(t, x):
    return exp(-x * x / (2 * t)) / sqrt(2 * pi * t)


# ---- 同時密度 eq:09-joint ----
m, y, t = sp.symbols("m y t", positive=True)
phit = lambda z: sp.exp(-z ** 2 / (2 * t)) / sp.sqrt(2 * sp.pi * t)
assert sp.simplify(-sp.diff(phit(2 * m - y), m) - 2 * (2 * m - y) / t * phit(2 * m - y)) == 0
p_joint = lambda mm, yy, tt: 2 * (2 * mm - yy) / tt * phi(tt, 2 * mm - yy)
for m0, b in [(0.5, -1.0), (0.5, 1.3), (1.0, 1.0)]:
    lhs = dblquad(lambda yy, mm: p_joint(mm, yy, 1.0), m0, 12, lambda mm: -12, lambda mm: min(mm, b))[0]
    rhs = norm.sf(2 * m0 - b) if b <= m0 else 2 * norm.sf(m0) - norm.sf(b)
    near(lhs, rhs, 1e-6)
# E[S W] = t/2（enshu:09-B3）
near(dblquad(lambda yy, mm: mm * yy * p_joint(mm, yy, 2.0), 0, 20, lambda mm: -25, lambda mm: mm)[0], 1.0, 1e-6)


# ---- 両側の壁 eq:09-two：固有関数展開との一致 ----
def images(x, a, b, tt, K=60):
    c = a + b
    return sum(phi(tt, x + 2 * n * c) - phi(tt, x - 2 * b + 2 * n * c) for n in range(-K, K + 1))


def eigen(x, a, b, tt, K=200):
    c = a + b
    return sum(2 / c * sin(k * pi * a / c) * sin(k * pi * (x + a) / c) * exp(-(k * pi / c) ** 2 * tt / 2)
               for k in range(1, K + 1))


for a, b, tt, x in [(1, 1, 1, 0.0), (1, 2, 0.5, 1.3), (0.5, 1.5, 2, -0.2)]:
    near(images(x, a, b, tt), eigen(x, a, b, tt), 1e-9)

# b→∞ で残るのは phi(x) - phi(x+2a)
near(images(0.3, 1, 60, 1), phi(1, 0.3) - phi(1, 2.3), 1e-12)

# 単純ランダムウォークでの同じ恒等式（全経路、厳密な有理数）
N = 12
paths = []
for steps in product((-1, 1), repeat=N):
    s, lo, hi = 0, 0, 0
    for d in steps:
        s += d
        lo, hi = min(lo, s), max(hi, s)
    paths.append((s, lo, hi))
cnt = {}
for s, _, _ in paths:
    cnt[s] = cnt.get(s, 0) + 1
for a, b in [(2, 3), (1, 1), (3, 2), (4, 4)]:
    c = a + b
    for x in range(-a + 1, b):
        stay = sum(1 for s, lo, hi in paths if s == x and lo > -a and hi < b)
        series = sum(cnt.get(x + 2 * n * c, 0) - cnt.get(2 * b - x + 2 * n * c, 0) for n in range(-20, 21))
        assert stay == series, (a, b, x)
# 鏡像原理（離散）
for a in (1, 2, 3):
    for bb in range(-4, a + 1):
        assert sum(1 for s, lo, hi in paths if hi >= a and s <= bb) == sum(1 for s, _, _ in paths if s >= 2 * a - bb)

# ---- 到達時刻 ----
f_tau = lambda s, a: a / sqrt(2 * pi * s ** 3) * exp(-a * a / (2 * s))
for a, T in [(1, 0.7), (2, 5.0)]:
    near(quad(f_tau, 0, T, args=(a,))[0], 2 * norm.sf(a / sqrt(T)), 1e-8)
near(2 * norm.sf(1), 0.317310507, 1e-8)
near(norm.isf(0.25), 0.67449, 1e-4)
near(1 / norm.isf(0.25) ** 2, 2.198, 1e-3)


def f_drift(s, a, mu):
    return a / sqrt(2 * pi * s ** 3) * exp(-(a - mu * s) ** 2 / (2 * s))


def cdf_drift(s, a, mu):
    return Phi((mu * s - a) / sqrt(s)) + exp(2 * mu * a) * Phi((-mu * s - a) / sqrt(s))


for a, mu in [(1, 1), (1, -1), (2, 0.5), (2, -0.5), (1.5, 0.0)]:
    for s in (0.3, 1.0, 4.0):
        near(quad(f_drift, 0, s, args=(a, mu))[0], cdf_drift(s, a, mu), 1e-7)
    for lam in (0.3, 2.0):
        lhs = quad(lambda u: exp(-lam * u) * f_drift(u, a, mu), 0, inf)[0]
        near(lhs, exp(a * mu - a * sqrt(mu * mu + 2 * lam)), 1e-7)
    mass = quad(f_drift, 0, inf, args=(a, mu), limit=500)[0]
    near(mass, min(1.0, exp(2 * mu * a)), 1e-6)
for a, mu in [(2, 0.5), (1, 2.0)]:
    mean = quad(lambda u: u * f_drift(u, a, mu), 0, inf, limit=500)[0]
    sec = quad(lambda u: u * u * f_drift(u, a, mu), 0, inf, limit=500)[0]
    near(mean, a / mu, 1e-6)
    near(sec - mean ** 2, a / mu ** 3, 1e-5)
# enshu:09-B1
near(cdf_drift(4, 2, 0.5), 0.668, 1e-3)
near(cdf_drift(4, 2, -0.5), 0.0904, 1e-3)
near(cdf_drift(4, 2, -0.5) / exp(-2), 0.668, 1e-3)
near(0.5 + 7.389 * 0.02275, 0.668, 1e-3)
assert f"{0.09042 / 0.13534:.3f}" == "0.668"

# ---- 重複対数の法則で使う裾の評価 ----
for yy in (0.0, 0.3, 1.0, 2.5, 6.0):
    assert norm.sf(yy) <= 0.5 * exp(-yy * yy / 2) + 1e-18
    assert norm.sf(yy) >= yy / (1 + yy * yy) * norm.pdf(yy)
    near(norm.sf(yy), exp(-yy * yy / 2) * quad(lambda u: norm.pdf(u) * exp(-yy * u), 0, inf)[0], 1e-8)
z = sp.symbols("z")
dens = sp.exp(-z ** 2 / 2) / sp.sqrt(2 * sp.pi)
assert sp.simplify(sp.diff(-z / (1 + z ** 2) * dens, z) - dens + 2 * dens / (1 + z ** 2) ** 2) == 0

# ---- ブラウン橋 ----
cov = lambda s, u: min(s, u) - s * u
near(cov(0.2, 0.8), 0.04)
near(cov(0.2, 0.8) / sqrt(cov(0.2, 0.2) * cov(0.8, 0.8)), 0.25)
near(norm.sf(0.5 / sqrt(cov(0.5, 0.5))), 0.158655, 1e-5)
for s, u in [(F(1, 5), F(1, 2)), (F(1, 3), F(3, 4))]:
    assert min(s, u) - u * s - s * u + s * u == min(s, u) - s * u
    assert (1 - s) * (1 - u) * s / (1 - s) == s - s * u
for u, v in [(F(1, 2), F(3)), (F(2), F(5))]:
    a1, a2 = u / (1 + u), v / (1 + v)
    assert (1 + u) * (1 + v) * (min(a1, a2) - a1 * a2) == u
# enshu:09-C1
for a in (0.4, 1.0, 1.36):
    near(phi(1, 2 * a) / phi(1, 0), exp(-2 * a * a))
    lhs = images(0.0, a, a, 1.0) / phi(1, 0)
    rhs = sum((-1) ** (k % 2) * exp(-2 * k * k * a * a) for k in range(-60, 61))
    near(lhs, rhs, 1e-10)
near(sum((-1) ** (k % 2) * exp(-2 * k * k * 1.36 ** 2) for k in range(-60, 61)), 0.95, 2e-3)

# ---- 逆正弦法則 ----
for s in (0.1, 0.25, 0.5, 0.9):
    h1 = lambda x, s=s: 2 * norm.cdf(abs(x) / sqrt(1 - s)) - 1  # P(|Z'| sqrt(1-s) < |x|)
    val = quad(lambda x: h1(x) * phi(s, x), -inf, inf)[0]
    near(val, 2 / pi * asin(sqrt(s)), 1e-8)
    near(2 / pi * atan(sqrt(s / (1 - s))), 2 / pi * asin(sqrt(s)))
near(2 / pi * asin(sqrt(0.25)), 1 / 3)
near(2 / pi * asin(sqrt(0.1)), 0.2048, 1e-3)
near(1 - 2 / pi * asin(sqrt(0.9)), 0.2048, 1e-3)

# ---- 演習の数値 ----
near(2 * norm.sf(1), 0.3173, 1e-4)
near(norm.sf(2), 0.0228, 2e-3)
near(0.5 - norm.sf(2), 0.4772, 1e-4)
near(2 * sqrt(2 / pi) * 2 / 2, sqrt(8 / pi))

# ---- 最尤推定（enshu:09-C4） ----
data = [1.0, 2.0, 2.0, 4.0]
tbar = sum(data) / 4
inv = sum(1 / s for s in data) / 4
assert F(9, 16) - F(4, 9) == F(17, 144)
ahat = (inv - 1 / tbar) ** -0.5
muhat = ahat / tbar
near(ahat, 12 / sqrt(17))
near(muhat, 16 / (3 * sqrt(17)))
res = minimize(lambda v: -sum(log(f_drift(s, exp(v[0]), v[1])) for s in data), [0.0, 0.0], method="Nelder-Mead",
               options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 5000})
near(exp(res.x[0]), ahat, 1e-5)
near(res.x[1], muhat, 1e-5)

# ---- 単位円板の時間（enshu:09-C2）で使う評価 ----
for tt in (1.0, 5.0, 50.0):
    assert (2 * norm.cdf(1 / sqrt(tt)) - 1) <= 2 * phi(tt, 0) + 1e-15

# ---- 本文の例題と系 ----
near(dblquad(lambda xx, r: (1.7 + xx) ** 2 * phi(r, xx), 1e-6, 2, lambda r: -12, lambda r: 12)[0],
     2 * 1.7 ** 2 + 2, 1e-4)
near(norm.sf(1 / sqrt(2)), 0.2398, 1e-3)
near(0.2389, norm.sf(0.71), 1e-3)
for a, tt, yy in [(1.0, 1.0, 0.3), (0.5, 2.0, -1.0)]:
    near(quad(lambda mm: p_joint(mm, yy, tt), a, inf)[0], phi(tt, 2 * a - yy), 1e-8)
    near(phi(tt, 2 * a - yy) / phi(tt, yy), exp(-2 * a * (a - yy) / tt))
band = sum(Phi(1 + 4 * n) - Phi(-1 + 4 * n) - (Phi(-1 + 4 * n) - Phi(-3 + 4 * n)) for n in range(-10, 11))
near(band, 0.3708, 1e-4 / 0.37)
near(band, quad(lambda x: eigen(x, 1, 1, 1.0), -1, 1)[0], 1e-8)
near(0.6826 + 0.0027 - 2 * 0.1574, 0.371, 1e-3)
# ハザードの極限（mu>0 は mu^2/2、mu=0 は 1/(2t) の程度）
for a, mu in [(1.0, 1.0), (2.0, 0.5)]:
    s_big = 2000.0
    near(3 / (2 * s_big) - a * a / (2 * s_big ** 2) + mu * mu / 2, mu * mu / 2, 1e-2)
near(f_drift(1e6, 1.0, 0.0) / (2 * norm.cdf(1e-3) - 1) * 2e6, 1.0, 1e-4)
near(log(100) / (log(100) - log(0.01)), 0.5)

print("check_ch09: ALL OK")
