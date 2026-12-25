"""第5章の本文・解答の数値と恒等式の確認。不一致なら非0で終わる。"""
from fractions import Fraction as F
from math import comb, exp, log, sqrt

import numpy as np

from sim_ch05 import exact_bias


def close(a, b, tol=6e-4):
    assert abs(a - b) <= tol, (a, b)


def km(data, t):
    """data: (時刻, イベント指示)。返り値 (S_hat, Lambda_hat, greenwood)。"""
    S, L, G = F(1), F(0), F(0)
    for u in sorted({x for x, d in data if d and x <= t}):
        n = sum(x >= u for x, _ in data)
        d = sum(x == u and e for x, e in data)
        S *= F(n - d, n)
        L += F(d, n)
        if n > d:
            G += F(d, n * (n - d))
    return S, L, G


def rmst(data, tau):
    ts = sorted({x for x, d in data if d and x < tau})
    knots = [0] + ts + [tau]
    mu = sum(km(data, a)[0] * (b - a) for a, b in zip(knots, knots[1:]))
    V = F(0)
    for u in ts:
        k = [u] + [x for x in knots if x > u]
        psi = sum(km(data, a)[0] * (b - a) for a, b in zip(k, k[1:]))
        n = sum(x >= u for x, _ in data)
        d = sum(x == u and e for x, e in data)
        V += psi**2 * F(d, n * (n - d))
    return mu, V


D8 = [(2, 1), (3, 0), (4, 1), (5, 1), (6, 0), (7, 1), (9, 1), (10, 0)]
S, L, G = km(D8, 7)
assert S == F(7, 18)
close(float(L), 0.825)
close(float(G), 0.2679, 5e-5)
se = float(S) * sqrt(G)
close(se, 0.2013, 5e-5)
close(float(S) - 1.96 * se, -0.006)
close(float(S) + 1.96 * se, 0.783)
# RMST tau=7（8人）
mu, V = rmst(D8, 7)
close(float(mu), 5.646)
close(float(V), 0.425)
close(sqrt(V), 0.652)
# 帯（8人）
for t, g, ng, s, hw in ((2, .0179, .143, .875, .480), (4, .0512, .410, .729, .493),
                        (5, .1012, .810, .583, .507), (7, .2679, 2.143, .389, .587)):
    S, _, G = km(D8, t)
    close(float(G), g, 5e-5)
    close(8 * float(G), ng)
    close(float(S), s)
    close(1.358 / sqrt(8) * (1 + 8 * float(G)) * float(S), hw)
for t, lo, hi in ((2, .40, 1), (4, .24, 1), (5, .08, 1), (7, 0, .98)):
    S, _, G = km(D8, t)
    h = 1.358 / sqrt(8) * (1 + 8 * float(G)) * float(S)
    close(max(float(S) - h, 0), lo, 0.006)
    close(min(float(S) + h, 1), hi, 0.006)

# 6人（演習 A1, A3, B2）
D6 = [(3, 1), (5, 0), (6, 1), (8, 1), (11, 0), (12, 1)]
S, _, G = km(D6, 8)
assert S == F(5, 12)
close(float(G), 0.2833, 5e-5)
se = float(S) * sqrt(G)
close(se, 0.2218, 5e-5)
close(float(S) - 1.96 * se, -0.02, 5e-3)
close(float(S) + 1.96 * se, 0.85, 5e-3)
mu, V = rmst(D6, 10)
close(float(mu), 7.583)
close(float(V), 1.178)
close(sqrt(V), 1.085)
e = 1.96 * sqrt(G) / -log(S)
close(-log(S), 0.8755, 5e-5)
close(e, 1.192)
close(exp(1.192), 3.294, 5e-4)
close(float(S) ** exp(e), 0.056)
close(float(S) ** exp(-e), 0.767, 5e-4)

# 左切断（時刻1より後だけ観察、打ち切りなし）の反例。2項分布の和と模擬
r = 1 - exp(-1)
for n in (1, 2, 8):
    e0 = sum(comb(n, k) * exp(-k) * r ** (n - k)
             * sum(comb(k, j) * exp(-j) * r ** (k - j) * j / k for j in range(k + 1))
             for k in range(1, n + 1))
    close(e0, exp(-1) * (1 - r**n), 1e-12)
close(exp(-1) * (1 - r**2), 0.221, 5e-4)
close(exp(-1) * (1 - r**2) + r**2, 0.620, 5e-4)
close(exp(-2), 0.135, 5e-4)
sim = np.random.default_rng(20261506)
T = sim.exponential(1.0, (200000, 2))
obs = np.where(T > 1, T, np.inf)
obs.sort(axis=1)
k1 = (T > 1).sum(1)
s = np.ones(len(T))
for i in range(2):
    s *= np.where(obs[:, i] <= 2, 1 - 1 / np.maximum(k1 - i, 1), 1.0)
close(s.mean(), 0.620, 4e-3)
close(np.where((T >= 2).any(1), s, 0).mean(), 0.221, 4e-3)

# 一般のデュアメル方程式（跳びあり・タイあり、乱数の離散ハザード）
rng = np.random.default_rng(1)
for _ in range(2000):
    l1, l2 = rng.uniform(0, 0.9, (2, 6))
    s1 = np.cumprod(1 - l1)
    s2 = np.cumprod(1 - l2)
    s1m = np.concatenate([[1], s1[:-1]])
    close(s1[-1] / s2[-1] - 1, -np.sum(s1m / s2 * (l1 - l2)), 1e-6 * (1 + s1[-1] / s2[-1]))
close(0.8 / 0.5 - 1, -(1 / 0.5) * (0.2 - 0.5), 1e-12)

# 演習 A2
S4 = 0.5
lhs = S4 * exp(0.4) - 1
rhs = -0.5 * exp(0.2) + (exp(0.2) - 1) + 0.5 * (exp(0.4) - exp(0.2))
close(lhs, rhs, 1e-12)
close(lhs, -0.254)

# 反例 右連続: E = -t（求積）
for t in (0.5, 1.0, 2.0):
    s = np.linspace(0, t, 100001)
    f = (np.exp(s) - 1) * np.exp(-s)
    val = -(((f[1:] + f[:-1]) / 2).sum() * (s[1] - s[0]) + (exp(t) - 1) * exp(-t))
    close(val, -t, 1e-6)
    close((1 - exp(-t)) + (1 - exp(t)) * exp(-t), 0, 1e-12)

# 偏り（例題・表・演習 B3）
q = 1 - exp(-2)
c, z = exact_bias(2, 1.0, 1.0)
close(c, 0.474)
close(z, 0.194)
close(c - exp(-1), 0.106)
close(z - exp(-1), -0.174)
close((1 - exp(-1)) * q**2, 0.473)
close(q**2, 0.748)
for t, a, b in ((0.5, .6069, .6019), (1.0, .3803, .3189), (1.5, .2703, .1398)):
    c, z = exact_bias(8, t, 1.0)
    close(c, a, 5e-5)
    close(z, b, 5e-5)
# n=3 の閉じた式を全列挙の積分（順位の指示は独立ベルヌーイ）で確認
q, p, n = 0.6, 0.5, 3
tot = 0.0
for mask in range(1 << (2 * n)):
    small = [(mask >> i) & 1 for i in range(n)]
    dl = [(mask >> (n + i)) & 1 for i in range(n)]
    k = sum(small)
    w = q**k * (1 - q) ** (n - k) * 0.5**n
    s = 1.0
    for i in range(k):
        s *= 1 - dl[i] / (n - i)
    tot += w * s
ref, prod = 0.0, 1.0
for k in range(n + 1):
    if k:
        prod *= 1 - p / (n - k + 1)
    ref += comb(n, k) * q**k * (1 - q) ** (n - k) * prod
close(tot, ref, 1e-12)
q = 1 - exp(-1.5)
c, z = exact_bias(2, 1.0, 0.5)
close(q, 0.7769, 5e-5)
close(c, (1 - q) ** 2 + 4 / 3 * q * (1 - q) + 2 / 9 * q * q, 1e-12)
close(c, 0.4150)
close(z, 0.2809)
close(c - exp(-1), 0.047)
close(z - exp(-1), -0.087)

# 打ち切りなし: S^2 sigma_G^2 = S(1-S)/n（タイあり）
for _ in range(500):
    x = rng.integers(1, 6, 12)
    data = [(int(v), 1) for v in x]
    for t in range(1, 6):
        S, _, G = km(data, t)
        if S > 0:
            assert S * S * G == S * (1 - S) / 12
# 依存する打ち切りの極限
close(2 / (1 + exp(1)), 0.538)
# RMST 打ち切りなしの恒等式（Exp(1), tau=1）
s = np.linspace(0, 1, 200001)
f = (np.exp(-s) - exp(-1)) ** 2 * np.exp(s)
val = ((f[1:] + f[:-1]) / 2).sum() * (s[1] - s[0])
close(val, 1 - 2 * exp(-1) - exp(-2), 1e-8)
close((1 - exp(-1)) + exp(-1), 1, 1e-12)
close(1 - exp(-2), 0.865)
# 中央値（例題）
close((2**1.5 - 1) / 1.5, 1.219)
assert 384 < 384.16 * 1 <= 385 and 468 < 384.16 * (2**1.5 - 1) / 1.5 <= 469
# 演習 B1
S = [1, F(1, 2), F(1, 4)]
V, acc = [], F(0)
for u in (1, 2):
    acc += F(1, 2) / ((1 - F(1, 2)) * S[u - 1])
    V.append(acc)
assert V == [1, 3]
assert S[1] ** 2 * V[0] == S[1] * (1 - S[1]) and S[2] ** 2 * V[1] == S[2] * (1 - S[2])
# 演習 B4
v = (exp(1.5) - 1) / 1.5
close(v, 2.3211, 1e-4)
var = exp(-2) * v
close(var, 0.3141, 1e-4)
assert 482 < (1.96 / 0.05) ** 2 * var <= 483
var0 = exp(-1) * (1 - exp(-1))
close(var0, 0.2325, 2e-4)
assert 357 < (1.96 / 0.05) ** 2 * var0 <= 358
print("check_ch05: OK")
# 追加した本文の数値（有限の積、2日のタイ）
close(35 / 48 / 0.72, 1.01273, 5e-6)
close(-(1 / 0.8) * (0.125 - 0.2), 0.09375, 1e-12)
close(-(0.875 / 0.72) * (1 / 6 - 0.1), -0.08102, 5e-6)
close(0.09375 - 0.08102, 35 / 48 / 0.72 - 1, 2e-5)
S, L, G = km([(1, 1)] * 2 + [(2, 1)] * 3 + [(3, 0)] * 5, 2)
assert S == F(1, 2) and G == F(1, 10)
close(0.5 * sqrt(0.1), 0.158)
close(0.5 * sqrt(2 / 100 + 3 / 64), 0.129)
print("check_ch05 (追加): OK")
close((exp(0.75) - 1) / 1.5, 0.7447, 5e-5)
close(sqrt((exp(0.75) - 1) / (exp(1.5) - 1)), 0.566)
print("check_ch05 (相関): OK")
