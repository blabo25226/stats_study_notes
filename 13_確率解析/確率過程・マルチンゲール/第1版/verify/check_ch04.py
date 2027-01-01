"""PR3 第4章の本文と解答の数値・有限の反例・恒等式の検算。不一致なら非0で終わる。

使い方: python check_ch04.py
"""
import itertools
import math
from fractions import Fraction as F

import numpy as np
from scipy.integrate import quad
from scipy.stats import binom, norm


def close(a, b, tol=1e-9):
    assert abs(a - b) <= tol, (a, b)


phi = norm.pdf
# 角谷：正規、指数、ベルヌーイ
for th in (0.3, 1.0, 2.5):
    close(quad(lambda x: math.sqrt(phi(x) * phi(x - th)), -20, 25)[0], math.exp(-th * th / 8))
for t in (0.1, 0.5, 1.0):
    a = quad(lambda x: math.sqrt(1 + t) * math.exp(-(2 + t) * x / 2), 0, np.inf)[0]
    close(a, 2 * math.sqrt(1 + t) / (2 + t))
    close(1 - a * a, t * t / (2 + t) ** 2)
    assert t * t / 9 <= 1 - a * a < t * t / 4
for d in (0.01, 0.2, 0.49):
    a = 0.5 * (math.sqrt(1 + 2 * d) + math.sqrt(1 - 2 * d))
    close(a * a, (1 + math.sqrt(1 - 4 * d * d)) / 2)
    assert d * d <= 1 - a * a <= 2 * d * d and d * d / 2 <= 1 - a <= 2 * d * d

# 反例 cex:dep4(1)：条件付き平均1、1-a_n <= 2^(1-n)
for n in range(2, 25):
    prev = F(1, 2) * (1 + 2 ** (n - 1))
    vals = [F(1, 2) / prev, F(1, 2) * (1 + 2 ** n) / prev]
    assert sum(vals) / 2 == 1
    pa = F(1, 2 ** (n - 1))
    a = 1 - float(pa) + float(pa) * 0.5 * sum(math.sqrt(v) for v in vals)
    assert -1e-12 <= 1 - a <= float(pa)

# 混合の例
close(1024 * math.factorial(5) ** 2 / math.factorial(11), 0.3694, 5e-4)
close(quad(lambda t: t ** 3 * (1 - t) ** 4, 0, 1)[0], math.factorial(3) * math.factorial(4) / math.factorial(8))

# 逐次検定
for a0, b0 in ((0.05, 0.05), (0.01, 0.2), (0.3, 0.6)):
    u, l = (1 - b0) / a0, b0 / (1 - a0)
    assert l < 1 < u
    # ワルドの不等式をみたす (alpha,beta) はすべて alpha+beta <= a0+b0
    for al in np.linspace(0, 1, 401):
        for be in np.linspace(0, 1, 401):
            if al <= (1 - be) / u and be <= l * (1 - al):
                assert al + be <= a0 + b0 + 1e-12


def d(a, b):
    return a * math.log(a / b) + (1 - a) * math.log((1 - a) / (1 - b))


close(math.log10(19), 1.2788, 5e-5)
close(d(0.05, 0.95), 0.9 * math.log(19))
close(d(0.05, 0.95) / 0.5, 5.30, 0.005)
close(d(0.0285, 1 - 0.0286) / 0.5, 6.65, 0.01)
close(0.05 / 0.95, 0.0527, 5e-4)
assert all(d(a, 1 - b) >= d(0.05, 0.95) - 1e-12 for a in np.linspace(1e-4, 0.05, 60) for b in np.linspace(1e-4, 0.05, 60))
assert math.ceil((2 * norm.isf(0.05)) ** 2) == 11
close(sum(4.0 ** -k for k in range(1, 60)), 1 / 3)
assert abs((1 / 3) / 6.25 - 4 / 75) < 1e-12 and 2.5 + 1 / 6 < 3

# 分枝過程：母関数、分散の漸化式（子が 0,1,2）
p = [F(1, 4), F(1, 4), F(1, 2)]
f = lambda s: p[0] + p[1] * s + p[2] * s * s
assert f(F(1, 2)) == F(1, 2) and f(f(F(0))) == F(11, 32)
m = p[1] + 2 * p[2]
v = p[1] + 4 * p[2] - m * m
assert m == F(5, 4) and v == F(11, 16) and v / (m * (m - 1)) == F(11, 5)
dist = {1: F(1)}
for n in range(1, 6):
    new = {}
    for z, pr in dist.items():
        conv = {0: F(1)}
        for _ in range(z):
            c2 = {}
            for s, q in conv.items():
                for j in range(3):
                    c2[s + j] = c2.get(s + j, 0) + q * p[j]
            conv = c2
        for s, q in conv.items():
            new[s] = new.get(s, 0) + pr * q
    dist = new
    EW = sum(z * q for z, q in dist.items()) / m ** n
    EW2 = sum(z * z * q for z, q in dist.items()) / m ** (2 * n)
    assert EW == 1 and EW2 == 1 + v * sum(m ** (-k - 2) for k in range(n))
# 幾何分布（臨界）
s = F(0)
for n in range(0, 30):
    assert s == F(n, n + 1)
    s = 1 / (2 - s)
# Po(1.5)
q = 0.0
for _ in range(200):
    q = math.exp(1.5 * (q - 1))
close(q, 0.417, 5e-4)
close(1.5 / (1.5 * 0.5), 2.0)
# 4.4節の数値例：付表の値と 0.4<q<0.5、多型の反例（型がそのまま引き継がれる）
close(math.exp(0.9), 2.4596, 5e-5)
close(math.exp(0.75), 2.1170, 5e-5)
assert 1 / 2.4596 > 0.4 and 1 / 2.1170 < 0.5 and 0.4 < q < 0.5
assert 2 * 0.8 > 1 > 2 * 0.3
# 4.5節の段落：P(X=±x)=1/(2x^2) なら分散は1
for x in (1.0, 3.0, 50.0):
    close(2 * x * x / (2 * x * x), 1.0)
# 分裂と死
for pp in (0.6, 0.9):
    qq = (1 - pp) / pp
    close(1 - pp + pp * qq * qq, qq)

# 吾妻・ヘフディング
for pr in np.linspace(0, 1, 101):
    for h in np.linspace(-30, 30, 601):
        assert -pr * h + math.log1p(pr * math.expm1(h)) <= h * h / 8 + 1e-9
for n in (10, 100):
    for x in range(1, n + 1):
        # P(S_n >= x)、c=2
        assert binom.sf(math.ceil((x + n) / 2) - 1, n, 0.5) <= math.exp(-x * x / (2 * n)) + 1e-15
close(math.exp(-4.5), 0.0111, 5e-5)
close(2.7183 ** 4 * 1.6487, 90.0, 0.05)
close(math.sqrt(200 * math.log(40)), 27.16, 0.01)
close(2.3026 * 1.6021, 3.689, 5e-4)
close(2 * math.exp(-3.6), 0.0546, 5e-5)
assert sum(1 / (20 + k) ** 2 for k in range(1, 100000)) < 1 / 20
# 壺：マルチンゲールと幅
for k in range(1, 30):
    mk = 20 + k
    for red in range(10, 10 + k):
        R = F(red, mk - 1)
        d1, d0 = F(red + 1, mk) - R, F(red, mk) - R
        assert R * d1 + (1 - R) * d0 == 0 and d1 - d0 == F(1, mk)
# 空の箱（全列挙）
N, n = 3, 5
Z = [N - len(set(w)) for w in itertools.product(range(N), repeat=n)]
close(sum(Z) / len(Z), N * (1 - 1 / N) ** n)

# MCLT の反例と演習
for t in (0.5, 1.0, 2.0):
    n = 10 ** 6
    lim = 0.5 * (math.exp(-t * t / 2) + math.exp(-2 * t * t))
    close(0.5 * (math.cos(t / math.sqrt(n)) ** n + math.cos(2 * t / math.sqrt(n)) ** n), lim, 1e-5)
assert (1 + 4) / 2 == 2.5 and all((5 - 3 * e) / 2 == h * h for e, h in ((1, 1), (-1, 2)))

# 演習 C2：調和和
acc = 0.0
for k in range(1, 100000):
    acc += 1 / k
    assert acc >= math.log(k + 1)
# 演習 C4：有限の場合の分解（P が点を落とす例）
P = np.array([0.5, 0.5, 0.0])
Q = np.array([0.2, 0.3, 0.5])
L = np.where(P > 0, Q / np.where(P > 0, P, 1), np.inf)
for A in itertools.product([0, 1], repeat=3):
    A = np.array(A)
    lhs = (Q * A).sum()
    rhs = (P[:2] * L[:2] * A[:2]).sum() + Q[2] * A[2]
    close(lhs, rhs)

print("check_ch04: OK")
