"""第9章の本文と解答の数値・有限の反例・恒等式の確認。不一致なら非0で終了する。"""
import math
import sys
from fractions import Fraction as Fr

import numpy as np

rng = np.random.default_rng(20261232)
bad = []


def check(cond, name):
    if not cond:
        bad.append(name)


def h(u):
    return max(0.0, 1.0 - abs(u))


# 反例 09-H1：山の位置・高さ・台
for n in (1, 2, 6, 50):
    def Mn(t, n=n):
        return -t + 2 * h(4 * n * (t - 1 + 1 / (2 * n)))
    grid = np.linspace(0, 1, 200001)
    v = np.array([Mn(t) for t in grid]) if n <= 6 else None
    c = 1 - 1 / (2 * n)
    check(abs(Mn(c) - (1 + 1 / (2 * n))) < 1e-12, "H1 peak")
    if v is not None:
        check(abs(grid[v.argmax()] - c) < 1e-4, "H1 argmax")
        check(abs(np.max(np.abs(v + grid)) - 2) < 1e-3, "H1 sup=2")
    check(Mn(1.0) == -1.0, "H1 at 1")
check(abs((-0.75 + 2) - 1.25) < 1e-12 and abs((-(1 - 1 / 12) + 2) - 1.083333) < 1e-5, "figure peaks")

# 反例 09-H2
for n in (1, 10, 100):
    check(abs((0 - (-(n ** 2) / (1 + n ** 4))) - n ** 2 / (1 + n ** 4)) < 1e-15, "H2")

# 反例 09-env：P m_theta = 1/2、x<=3/4 で m_{2x/3}(x)=3/(2x)
for th in (0.5, 0.1, 0.01):
    xs = np.linspace(th, 2 * th, 100001)
    vals = np.array([h((x - 1.5 * th) / (th / 2)) / th for x in xs])
    check(abs(np.trapz(vals, xs) - 0.5) < 1e-6, "env mean")
for x in (0.75, 0.2, 0.003):
    th = 2 * x / 3
    check(abs(h((x - 1.5 * th) / (th / 2)) / th - 1.5 / x) < 1e-9, "env sup")
    check(th <= 0.5, "env theta range")
check(1 - (1 - 1 / 10000) ** 10000 > 0.63, "env prob")

# 反例 09-cos：鳩の巣の議論（小さい n）
for n, Q in ((1, 4), (2, 5), (3, 6)):
    X = rng.uniform(size=n)
    alpha = n * X / (2 * math.pi)
    qs = np.arange(1, Q ** n + 1)
    dist = np.abs(np.outer(qs, alpha) - np.round(np.outer(qs, alpha))).max(axis=1)
    good = qs[dist <= 1 / Q + 1e-12]
    check(len(good) > 0, "dirichlet")
    q = good[0]
    Mn = np.cos(q * n * X).mean()
    check(Mn >= math.cos(2 * math.pi / Q) - 1e-12, "cos value")
    check(abs(math.sin(q * n) / (q * n)) <= 1 / n + 1e-12, "cos M")

# 情報不等式（指数分布）：M = log u - u + 1
for u in (0.2, 0.9, 1.0, 1.1, 5.0):
    check(math.log(u) - u + 1 <= 0, "exp info")

# コーシー 2点の根
for a in (1.5, 3.0):
    def G(t, a=a):
        return (1 + (t + a) ** 2) * (1 + (t - a) ** 2)
    for t in (-2.0, 0.3, 1.7):
        check(abs(G(t) - (t ** 4 - 2 * (a * a - 1) * t * t + (a * a + 1) ** 2)) < 1e-9, "cauchy G")
    for r in (0.0, math.sqrt(a * a - 1), -math.sqrt(a * a - 1)):
        score = sum(2 * (x - r) / (1 + (x - r) ** 2) for x in (-a, a))
        check(abs(score) < 1e-12, "cauchy root")
    check(G(0) > G(math.sqrt(a * a - 1)), "cauchy local min of likelihood")

# ファーガソンの例：面積、delta の単調性、x=theta の値
c = 4


def delta(t):
    return 0.0 if t == 1 else (1 - t) * math.exp(1 - (1 - t) ** (-c))


ts = np.linspace(0, 0.6, 601)
ds = [delta(t) for t in ts]
check(abs(ds[0] - 1) < 1e-12, "delta0")
check(all(a > b for a, b in zip(ds, ds[1:])), "delta decreasing")
check(all(d <= 1 - t + 1e-12 for t, d in zip(ts, ds)), "delta<=1-theta")
for t in (0.0, 0.2, 0.5):
    d = delta(t)
    xs = np.linspace(t - d, t + d, 20001)
    tri = (1 - t) / d * np.clip(1 - np.abs(xs - t) / d, 0, None)
    check(xs[0] >= -1 - 1e-12 and xs[-1] <= 1 + 1e-12, "support")
    check(abs(np.trapz(tri, xs) - (1 - t)) < 1e-8, "triangle area")
    check(abs((1 - t) / d - math.exp((1 - t) ** (-c) - 1)) <= 1e-9 * math.exp((1 - t) ** (-c) - 1), "peak")
for t in (0.9, 0.99):
    check(abs(1 - t) >= delta(t), "x=1 outside triangle")
check(-0.0 <= 1 / math.e <= 1, "t log t bound")

# ネイマン・スコット：極限と分散
for m, lim in ((2, Fr(1, 2)), (5, Fr(4, 5)), (20, Fr(19, 20))):
    check(Fr(m - 1, m) == lim, "NS limit")
    n = 7
    var_hat = Fr(n * 2 * (m - 1), (n * m) ** 2)
    check(var_hat == Fr(2 * (m - 1), n * m * m), "NS var")
    check(Fr(m, m - 1) ** 2 * var_hat == Fr(2, n * (m - 1)), "NS corrected var")
check(Fr(2, 3) * 4 == Fr(8, 3), "A4 limit")
check(abs(2 * 16 / (200 * 2) - 0.08) < 1e-15, "A4 var")

# 図 09-mix：sigma を小さくすると観測値の位置で山が立つ
data = [-1.2, -0.3, 0.4, 1.1, 2.5]


def phi(z):
    return math.exp(-z * z / 2) / math.sqrt(2 * math.pi)


def ll(mu, s):
    return sum(math.log(0.5 * phi(x) + 0.5 * phi((x - mu) / s) / s) for x in data)


for x in data:
    check(ll(x, 1e-12) > ll(x, 1e-6) > ll(x, 0.02), "mixture divergence")
print("figure values sigma=0.02 at data:", [round(ll(x, 0.02), 2) for x in data])
print("figure values sigma=0.6 range:", round(min(ll(m, .6) for m in np.linspace(-2, 3.5, 551)), 2),
      round(max(ll(m, .6) for m in np.linspace(-2, 3.5, 551)), 2))

# 中央値の恒等式と分位点の恒等式
for _ in range(50):
    x, a, b, tau = rng.normal(size=3).tolist() + [rng.uniform()]
    t = np.linspace(a, b, 200001)
    lhs = abs(x - b) - abs(x - a)
    rhs = np.trapz(np.where(x <= t, 1.0, -1.0), t)
    check(abs(lhs - rhs) < 1e-4, "median identity")
    rho = lambda u: u * (tau - (u < 0))
    check(abs((rho(x - b) - rho(x - a)) - np.trapz((x < t) - tau, t)) < 1e-4, "check loss identity")

# 演習 C1：E log(1+Z^2) = 2 log 2 は有限（z=tan(u) で数値積分）
u = (np.arange(2_000_000) + 0.5) / 2_000_000 * math.pi - math.pi / 2
val = np.mean(np.log1p(np.tan(u) ** 2))
check(abs(val - 2 * math.log(2)) < 1e-4, "cauchy log moment")

# 演習 C2：組の上限
for x1, x2 in ((0.3, 1.9), (-2.0, -1.7)):
    d = (x1 - x2) ** 2 / 2
    mu, s2 = (x1 + x2) / 2, d / 2
    v = -math.log(2 * math.pi) - math.log(s2) - ((x1 - mu) ** 2 + (x2 - mu) ** 2) / (2 * s2)
    check(abs(v - (-math.log(math.pi * (x1 - x2) ** 2 / 2) - 1)) < 1e-12, "pair sup")
    for _ in range(2000):
        m2, s = rng.normal(mu, 2), rng.uniform(0.01, 4)
        w = -math.log(2 * math.pi) - 2 * math.log(s) - ((x1 - m2) ** 2 + (x2 - m2) ** 2) / (2 * s * s)
        check(w <= v + 1e-12, "pair sup is max")

# 擬似真値の非一意の例：Theta=[-2,-1] u [1,2]
for xb in (0.01, 0.5, 3.0):
    cand = np.concatenate([np.linspace(-2, -1, 1001), np.linspace(1, 2, 1001)])
    check(cand[np.argmin((cand - xb) ** 2)] >= 1, "nearest point positive")
    check(abs(cand[np.argmin((cand - xb) ** 2)] - min(max(xb, 1.0), 2.0)) < 1e-3, "nearest point value")
for xb in (1.25, 1.5, 2.0):
    check(abs(cand[np.argmin((cand - xb) ** 2)] - xb) < 1e-3, "nearest point is xbar on (1,2]")
# P(hat=1) = P(0 < Xbar <= 1) = Phi(sqrt n) - 1/2 < 1/2
for n in (1, 4, 25):
    p1 = 0.5 * math.erf(math.sqrt(n / 2))
    z = rng.normal(0, 1 / math.sqrt(n), 400000)
    est = np.mean(np.clip(np.abs(z), 1, 2) * np.sign(z) == 1)
    check(abs(est - p1) < 0.004 and p1 <= 0.5, "P(hat=1)")

# 例題 reidai:09-unif：U=X/θ0 として P log(θ0/x) = ∫_0^1 -log u du = ∫_0^∞ t e^{-t} dt = 1
_t = (np.arange(400000) + 0.5) * 1e-4
check(abs(np.sum(_t * np.exp(-_t)) * 1e-4 - 1) < 1e-6, "unif P log(theta0/x)=1")

# 指数型分布族の微分の優関数：|T| e^{(eta+s)T} <= h^{-1}{e^{(eta+2h)T}+e^{(eta-2h)T}}（|s|<=h）
for _ in range(20000):
    _T, _eta, _h = rng.uniform(-30, 30), rng.uniform(-2, 2), rng.uniform(0.01, 1)
    _s = rng.uniform(-_h, _h)
    check(abs(_T) * math.exp((_eta + _s) * _T)
          <= (math.exp((_eta + 2 * _h) * _T) + math.exp((_eta - 2 * _h) * _T)) / _h * (1 + 1e-12), "expfam bound")

if bad:
    print("NG:", sorted(set(bad)))
    sys.exit(1)
print("check_ch09: all passed")
