"""第4章の本文と解答の数値・恒等式・有限の反例を確かめる。不一致なら非0で終了する。

乱数を使う実験は sim_ch04.py にある。
"""
import itertools
import math
from fractions import Fraction as Fr

import numpy as np
from scipy.integrate import quad
from scipy.stats import binom

from sim_ch04 import F_ep, F_hw, c_ep, c_hw, exact_A, exact_A2


def close(a, b, tol=1e-3):
    assert abs(a - b) <= tol, (a, b)


def na(records, t):
    """records = [(時刻, delta)]。Lambda_hat, アーレン型, 二項型を返す。"""
    L = A = B = Fr(0)
    for u in sorted({x for x, d in records if d and x <= t}):
        Y = sum(1 for x, _ in records if x >= u)
        d = sum(1 for x, e in records if x == u and e)
        L += Fr(d, Y)
        A += Fr(d, Y * Y)
        B += Fr(d * (Y - d), Y**3)
    return L, A, B


# 3人の道の分解
L, _, _ = na([(1, 1), (2, 0), (4, 1)], 5)
assert L == Fr(4, 3)
close(float(L) - 0.25 * 4, 1 / 3, 1e-12)

# 有限標本の恒等式：離散時間 n=3, 2期を全列挙
p, q, n, m = Fr(1, 3), Fr(1, 4), 3, 2
vals = [(j, p * (1 - p) ** (j - 1)) for j in range(1, m + 1)] + [(m + 1, (1 - p) ** m)]
cvals = [(j, q * (1 - q) ** (j - 1)) for j in range(1, m + 1)] + [(m + 1, (1 - q) ** m)]
one = [((min(t, c), int(t <= c)), a * b) for t, a in vals for c, b in cvals]
EX = EX2 = EQ = EA = EB = EQA = EQB = Fr(0)
for combo in itertools.product(one, repeat=n):
    w = math.prod(x[1] for x in combo)
    rec = [x[0] for x in combo]
    L, A, B = na(rec, m)
    Ls = sum(p for j in range(1, m + 1) if any(x >= j for x, _ in rec))
    qv = sum(p * (1 - p) / sum(1 for x, _ in rec if x >= j) for j in range(1, m + 1) if any(x >= j for x, _ in rec))
    qb = sum(p * (1 - p) * Fr(Y - 1, Y * Y) for j in range(1, m + 1) if (Y := sum(1 for x, _ in rec if x >= j)))
    qa = sum(p / Y for j in range(1, m + 1) if (Y := sum(1 for x, _ in rec if x >= j)))
    X = L - Ls
    EX += w * X
    EX2 += w * X * X
    EQ += w * qv
    EA += w * A
    EB += w * B
    EQA += w * qa
    EQB += w * qb
assert EX == 0 and EX2 == EQ and EA == EQA and EB == EQB

# 偏り（例: 1人と2人、演習4.2）
for t in (0.5, 1.0, 2.0):
    close(t - (1 - math.exp(-t)), quad(lambda s: 1 - math.exp(-s), 0, t)[0], 1e-10)
    close(t - 2 * (1 - math.exp(-t)) + 0.5 * (1 - math.exp(-2 * t)), quad(lambda s: (1 - math.exp(-s)) ** 2, 0, t)[0], 1e-10)
close(1 - 2 * (1 - 0.3679) + 0.5 * (1 - 0.1353), 0.168)

# 反例: 将来に依存する打ち切り
lim = quad(lambda s: 0.5 * math.exp(-s) / (0.5 * (math.exp(-2 * s) + math.exp(-s))), 0, 1)[0]
close(lim, math.log((1 + math.e) / 2), 1e-10)
close(lim, 0.620, 5e-4)

# 例題: 必要な人数
assert math.ceil((1.96 / 0.1) ** 2 * (math.e - 1)) == 661
assert math.ceil((1.96 / 0.1) ** 2 * (math.exp(1.5) - 1) / 1.5) == 892
close(892 / 661, 1.35, 5e-3)
# 本文に書いた丸め値からも同じ n になる
close(math.e, 2.7183, 5e-5)
close(math.exp(1.5), 4.4817, 5e-5)
for sig2, shown, num in ((2.7183 - 1, 1.7183, 661), ((4.4817 - 1) / 1.5, 2.3211, 892)):
    close(sig2, shown, 5e-5)
    n_req = (1.96 / 0.1) ** 2 * shown
    assert math.ceil(n_req) == num
close((1.96 / 0.1) ** 2 * 1.7183, 660.1, 5e-2)
close((1.96 / 0.1) ** 2 * 2.3211, 891.7, 5e-2)

# 例題: 8人
rec8 = [(2, 1), (3, 0), (4, 1), (5, 1), (6, 0), (7, 1), (9, 1), (10, 0)]
L, A, _ = na(rec8, 7)
close(float(L), 0.825, 1e-12)
close(float(A), 0.1945, 5e-5)
s = math.sqrt(A)
close(s, 0.4410, 5e-5)
close(float(L) - 1.96 * s, -0.04, 5e-3)
close(float(L) + 1.96 * s, 1.69, 5e-3)
close(1.96 * s / float(L), 1.048, 5e-4)
close(float(L) / math.exp(1.048), 0.29, 5e-3)
close(float(L) * math.exp(1.048), 2.35, 5e-3)
for t, lam, hw, ep, V, K in ((2, 0.125, 0.540, 0.368, 0.125, 0.111), (4, 0.292, 0.647, 0.612, 0.347, 0.258),
                             (5, 0.492, 0.800, 0.849, 0.667, 0.400), (7, 0.825, 1.227, 1.297, 1.556, 0.609)):
    L, A, _ = na(rec8, t)
    v = 8 * float(A)
    close(float(L), lam, 5e-4)
    close(v, V, 5e-4)
    close(v / (1 + v), K, 5e-4)
    close(1.358 / math.sqrt(8) * (1 + v), hw, 1e-3)
    close(2.94 * math.sqrt(A), ep, 1e-3)
close(1.96 * s, 0.86, 5e-3)

# 例題: 2日のタイ
A = Fr(2, 100) + Fr(3, 64)
B = Fr(16, 1000) + Fr(15, 512)
close(float(A), 0.0669, 5e-5)
close(float(B), 0.0453, 5e-5)
close(math.sqrt(A), 0.259, 5e-4)
close(math.sqrt(B), 0.213, 5e-4)

# 反例: 混合正規の4次モーメント
v = 1.7
close(0.5 * (3 * v**2 + 3 * (2 * v) ** 2), 7.5 * v**2, 1e-10)
assert abs(3 * (1.5 * v) ** 2 - 6.75 * v**2) < 1e-10

# 丸めた記録
h = 0.25
lim = quad(lambda u: math.exp(-1.5 * u), 0, h)[0] / 1.0
close(lim, (1 - math.exp(-1.5 * h)) / 1.5, 1e-12)
close((1 - math.exp(-1.5 * h)) / 1.5, 0.208, 5e-4)
close(1 - math.exp(-h), 0.221, 5e-4)

# 数値実験Aの比
ex = exact_A()
close(ex["EX2"], 0.03553, 5e-6)
close(ex["EsA"], 0.04441, 5e-6)
close(ex["EsB"], 0.03349, 5e-6)
close(ex["EsA"] / ex["EX2"], 1.25, 5e-3)
close(1 - ex["EsB"] / ex["EX2"], 0.06, 5e-3)
ex2 = exact_A2()
close(ex2["EX2"], 0.04827, 5e-6)
close(ex2["EsB"], 0.04530, 5e-6)
close(1 - ex2["EsB"] / ex2["EX2"], 0.06, 5e-3)

# ブラウン橋の変換の共分散
V = lambda t: t**2 + 0.3 * t
K = lambda t: V(t) / (1 + V(t))
for s_, t_ in ((0.2, 0.7), (0.5, 0.5), (1.0, 2.0)):
    close(V(s_) / ((1 + V(s_)) * (1 + V(t_))), K(s_) * (1 - K(t_)), 1e-12)
    close(math.sqrt(K(s_) * (1 - K(s_))), math.sqrt(V(s_)) / (1 + V(s_)), 1e-12)

# 棄却点
for kap, c in ((0.5, 1.273), (0.75, 1.354), (0.9, 1.358), (1.0, 1.358)):
    close(c_hw(kap), c, 6e-4)
close(F_hw(1.358, 1.0), 0.95, 3e-4)
close(c_ep(0.1, 0.7), 2.94, 5e-3)
close(c_ep(0.1, 0.9), 3.05, 5e-3)

# 演習4.1
rec6 = [(3, 1), (5, 0), (6, 1), (8, 1), (11, 0), (12, 1)]
L, A, B = na(rec6, 8)
assert L == Fr(3, 4)
close(float(A), 0.2014, 5e-5)
close(float(B), 0.1441, 5e-5)
s = math.sqrt(A)
close(s, 0.4488, 5e-5)
close(0.75 - 1.96 * s, -0.13, 5e-3)
close(0.75 + 1.96 * s, 1.63, 5e-3)
close(1.96 * s / 0.75, 1.173, 5e-4)
close(0.75 / math.exp(1.173), 0.23, 5e-3)
close(0.75 * math.exp(1.173), 2.42, 5e-3)

# 演習4.3
for t in (0.5, 1.5):
    y = lambda u: (1 - u / 2) / (1 + u)
    close(quad(lambda u: 1 / (1 + u) / y(u), 0, t)[0], -2 * math.log(1 - t / 2), 1e-10)

# 演習4.4
v2 = (1 - math.exp(-1)) * (math.exp(2) - math.e)
close(v2, 2.95, 5e-3)
y = lambda u: min(u, 1) * math.exp(-u) / (1 - math.exp(-1))
close(quad(lambda u: 1 / y(u), 1, 2)[0], v2, 1e-10)

# 演習4.6 のコーシー・シュワルツ
y = lambda u: math.exp(-1.5 * u)
tau = 1.3
assert tau**2 / quad(y, 0, tau)[0] <= quad(lambda u: 1 / y(u), 0, tau)[0]

# 演習4.7
for Y, pp in ((2, 0.3), (7, 0.6)):
    d = np.arange(Y + 1)
    w = binom.pmf(d, Y, pp)
    close((w * d / Y**2).sum(), pp / Y, 1e-12)
    close((w * d * (Y - d) / Y**3).sum(), pp * (1 - pp) * (Y - 1) / Y**2, 1e-12)
    close((w * d * (Y - d) / (Y**2 * (Y - 1))).sum(), pp * (1 - pp) / Y, 1e-12)

# 演習4.8
lam, t = 0.7, 1.4
S = math.exp(-lam * t)
close(S**2 * quad(lambda u: lam * math.exp(lam * u), 0, t)[0], S * (1 - S), 1e-10)

# 演習4.10 の分散
sig = lambda t: math.exp(1.5 * t) - 1
close((sig(1.0) - sig(0.5)) + sig(0.5), sig(1.0), 1e-12)

print("check_ch04: all passed")
