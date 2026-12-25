"""PR3 第10章の数値・有限の恒等式・反例の検算。不一致なら assert で非0終了する。"""
import itertools
import math

import numpy as np
from scipy.stats import norm

FACT = math.factorial
comb = math.comb
NCHECK = 0


def ok(cond, msg):
    global NCHECK
    assert cond, msg
    NCHECK += 1


def u(n):
    return comb(2 * n, n) / 4 ** n


# 正の側の辺の数（prop:10-discrete）と第1・2段を全列挙
for n in range(1, 9):
    m = 2 * n
    cnt = [0] * (n + 1)
    nonzero = nonneg = 0
    for xs in itertools.product((1, -1), repeat=m):
        s = np.concatenate([[0], np.cumsum(xs)])
        L = int(np.sum(s[:-1] + s[1:] > 0))
        ok(L % 2 == 0, "L even")
        cnt[L // 2] += 1
        nonzero += bool(np.all(s[1:] != 0))
        nonneg += bool(np.all(s >= 0))
    for k in range(n + 1):
        ok(abs(cnt[k] / 2 ** m - u(k) * u(n - k)) < 1e-12, f"arcsine n={n} k={k}")
    ok(abs(nonzero / 2 ** m - u(n)) < 1e-12, "step1")
    ok(abs(nonneg / 2 ** m - u(n)) < 1e-12, "step2")
ok(abs(u(2000) * math.sqrt(math.pi * 2000) - 1) < 1e-3, "stirling")


# reidai:10-max
def P_S(N, a):  # P(S_N >= a)
    return sum(comb(N, b) for b in range(N + 1) if 2 * b - N >= a) / 2 ** N


exact = P_S(400, 30) + P_S(400, 31)  # P(M>=a)=P(S>=a)+P(S>a)
for N, a in [(6, 2), (7, 3), (10, 4)]:
    brute = np.mean([max(itertools.accumulate(x)) >= a for x in itertools.product((1, -1), repeat=N)])
    ok(abs(brute - P_S(N, a) - P_S(N, a + 1)) < 1e-12, "reflection")
ok(abs(exact - 0.1340) < 5e-5, f"exact max {exact}")
ok(round(norm.sf(1.5), 4) == 0.0668 and abs(2 * 0.0668 - 0.134) < 5e-4, "tab 1.5")
ok(abs(2 * norm.sf(1.475) - 0.140) < 5e-4 and abs(exact - 2 * norm.sf(1.5)) < abs(exact - 2 * norm.sf(1.475)), "cc worse")
ok(round(norm.sf(0.5), 4) == 0.3085 and abs(1 - 2 * 0.3085 - 0.383) < 5e-4, "A2")


# コルモゴロフ分布
def K(a):
    return sum((-1) ** abs(m) * math.exp(-2 * m * m * a * a) for m in range(-60, 61))


ok(abs(2 * 1.36 ** 2 - 3.6992) < 1e-12 and round(math.exp(-3.6992), 4) == 0.0247, "KS table")
ok(abs((1 - K(1.36)) - 0.049) < 6e-4 and 1 - K(1.36) < 0.05, "KS p")
ok(abs((1 - K(1.2)) - 0.112) < 5e-4, "B3 p")
ok(abs(math.exp(-2.88) - 0.0561) < 1e-4, "B3 exp")
ok(abs(K(1.0) - 0.730) < 5e-4 and abs(norm.cdf(2) - norm.cdf(-2) - 0.954) < 6e-4, "Bernoulli")
a = math.sqrt(math.log(20) / 2)
ok(abs(a - 1.224) < 5e-4 and abs(math.exp(-2 * a * a) - 0.05) < 1e-12, "B4")
H = lambda x: 2 / math.pi * math.asin(math.sqrt(x))
ok(abs(H(0.75) - H(0.25) - 1 / 3) < 1e-12, "B5")

# A1、B2、A1 の分散
for n in (10, 100, 1000):
    var = sum(min(i, j) for i in range(1, n + 1) for j in range(1, n + 1)) / n ** 3
    ok(abs(var - (n + 1) * (2 * n + 1) / (6 * n * n)) < 1e-9, "A1 var")
    ok(abs(sum(range(1, n + 1)) / n ** 2 - (n + 1) / (2 * n)) < 1e-12, "B2 mean")

# 三角形の列と傾斜の反例
for n in (2, 5, 50, 500):
    t = np.linspace(0, 1, 100001)
    x = np.maximum(0, 1 - n * np.abs(t - 1 / n))
    ok(x[0] == 0 and abs(x.max() - 1) < 1e-3, "triangle")
    ok(max(0, 1 - n * abs(0.6 - 1 / n)) == 0 or n <= 2 / 0.6, "triangle pointwise")
U = (np.arange(200000) + 0.5) / 200000
for n in (3, 10, 100):
    for s, t in [(0.0, 0.001), (0.3, 0.3005), (0.2, 0.7), (0.5, 0.5 + 1 / n), (0.99, 1.0)]:
        inc = np.clip(n * (t - U), 0, 1) - np.clip(n * (s - U), 0, 1)
        for al in (1, 2, 4):
            ok(np.mean(inc ** al) <= 2 * (t - s) + 1e-4, f"ramp n={n} {s} {t} {al}")

# 4次モーメントの式（ex:10-fourth）。xi は -1,0,2 型の非対称な分布
vals, pr = [-1.0, 2.0], [2 / 3, 1 / 3]
var = sum(p * v * v for v, p in zip(vals, pr))
sv = [v / math.sqrt(var) for v in vals]
mu4 = sum(p * v ** 4 for v, p in zip(sv, pr))
for m in range(1, 9):
    e4 = sum(math.prod(pr[i] for i in c) * sum(sv[i] for i in c) ** 4
             for c in itertools.product((0, 1), repeat=m))
    ok(abs(e4 - (m * mu4 + 3 * m * (m - 1))) < 1e-9, "4th")

# lem:10-max を単純ランダムウォークで
for m in (8, 12, 16):
    paths = np.array(list(itertools.product((1, -1), repeat=m))).cumsum(axis=1)
    for lam in (1.5, 2.0, 2.5, 3.0):
        lhs = np.mean(np.abs(paths).max(axis=1) >= lam * math.sqrt(m))
        rhs = 2 * np.mean(np.abs(paths[:, -1]) >= (lam - math.sqrt(2)) * math.sqrt(m))
        ok(lhs <= rhs + 1e-12, "max ineq")

# thm:10-emp 第2段の不等式（道ごとの恒等式なので乱数の標本で確かめる）
rng = np.random.default_rng(10)
for n in (1, 2, 7, 50, 400):
    for _ in range(20):
        m = n + 1
        G = np.cumsum(rng.exponential(size=m))
        V = np.concatenate([[0], G / G[-1]])
        V[-1] = 1.0
        kg = np.arange(m + 1) / m
        Yk = math.sqrt(n) * (V - kg)
        t = np.unique(np.concatenate([V, V[1:] - 1e-12, kg, np.linspace(0, 1, 2001)]))
        t = t[(t >= 0) & (t <= 1)]
        k = np.searchsorted(V[1:-1], t, side="right")
        alpha = math.sqrt(n) * (k / n - t)
        Y = lambda s: np.interp(s, kg, Yk)

        def w(d):
            # 折れ線の連続率は、片方の端が節点である組で最大になる
            pts = np.clip(np.concatenate([kg, kg + d, kg - d]), 0, 1)
            pts = np.unique(pts)
            yv = Y(pts)
            return max(np.ptp(yv[(pts >= p - 1e-15) & (pts <= p + d + 1e-15)]) for p in pts)

        Delta = 1 / m + np.abs(Yk).max() / math.sqrt(n)
        ok(np.all(np.abs(t - k / m) <= Delta + 1e-9), "Delta")
        ok(np.abs(alpha + Y(t)).max() <= n ** -0.5 + w(1 / m) + w(min(Delta, 1)) + 1e-9, "step2 emp")

# C3：MA(1) の和の分散
for th in (0.5, -0.4, 2.0):
    for n in (10, 1000):
        coef = np.zeros(n + 1)
        coef[1:] += 1
        coef[:-1] += th
        v = np.sum(coef ** 2) / n
        ok(abs(v - (1 + th) ** 2) < 3 * abs(th) * 2 / n + 1e-9, "MA")

# D1：分散の式
k, d, V = 1.3, 0.7, 40
for t in (0.3, 1.0, 2.5):
    n0 = V * k / d
    p = math.exp(-d * t)
    var = n0 * p * (1 - p) + n0 * (1 - p)
    v = k / d * (1 - math.exp(-2 * d * t))
    ok(abs(var / V - v) < 1e-12, "D1 var")
    h = 1e-5
    f = lambda s: k / d * (1 - math.exp(-2 * d * s))
    ok(abs((f(t + h) - f(t - h)) / (2 * h) - (-2 * d * f(t) + k + d * (k / d))) < 1e-6, "D1 ode")

print(f"check_ch10: {NCHECK} 個の検査がすべて通った（P(max>=30)={exact:.5f}）")
