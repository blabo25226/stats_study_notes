"""第7章「収束の諸概念と一様可積分性」の本文と解答に出る数値・有限の反例・恒等式を assert で確かめる。

使い方: python verify/check_ch07.py   （不一致があれば AssertionError で非0終了）

乱数は使わない（この章に乱数の実験はない）。値が有限個の関数の積分は分数で厳密に、そのほかは SymPy か数値積分で調べる。
極限・上限は有限の範囲でしか調べられないので、証明の代わりにはならない。
"""
from fractions import Fraction as F
from itertools import product
from math import e, exp, factorial, floor, inf, log, log2, pi, sin, sqrt

import numpy as np
import sympy as sp
from scipy import integrate


def quad(f, a, b, pts=()):
    p = [a, *pts, b]
    return sum(integrate.quad(f, l, u, limit=400, epsabs=1e-12, epsrel=1e-11)[0] for l, u in zip(p, p[1:]))


def close(a, b, tol=1e-8):
    return abs(a - b) <= tol * max(1, abs(a), abs(b))


# ---- タイプライター列：n=2^k+j の書き方、各段に x を含む区間が 1 つ、図の色つきの区間 ----
def interval(n):
    k = n.bit_length() - 1
    return F(n - 2 ** k, 2 ** k), F(n - 2 ** k + 1, 2 ** k)


for x in (F(0), F(3, 10), F(1, 2), F(999, 1000)):
    for k in range(12):
        assert sum(a <= x < b for a, b in map(interval, range(2 ** k, 2 ** (k + 1)))) == 1
hit = [n for n in range(1, 16) if interval(n)[0] <= F(3, 10) < interval(n)[1]]
assert hit == [1, 2, 5, 10]  # 図 7.1
for N in (1, 5, 37):  # 裾の和集合は [0,1) 全体
    k = N.bit_length()  # N 以後で最初の完全な段
    assert interval(2 ** k)[0] == 0 and interval(2 ** (k + 1) - 1)[1] == 1 and 2 ** k >= N
assert all(interval(2 ** k) == (0, F(1, 2 ** k)) for k in range(8))  # 部分列 n=2^k

# ---- 補題 7.2：有限個の点の空間、有限の長さの列での総当たり（裾の集合の包含） ----
for vals in product((0, 1, 2), repeat=6):  # 1 点での |f_n-f| の値
    tail = [any(v > 1 for v in vals[N:]) for N in range(6)]
    assert tail == sorted(tail, reverse=True)  # B_N は減少
    assert tail[-1] == all(tail)               # 共通部分は最後の B_N

# ---- 概一様収束の例 x^n、反例 7.5、7.7 ----
assert (1 - 0.01) ** 2000 < 1e-8 and (1 - 1e-9) ** 2000 > 0.999
for n in (2, 5, 40):
    for p in (1, 2, 3):
        assert F(n) ** p * F(1, n) == F(n) ** (p - 1) >= 1

# ---- 部分列の選び方：Σ_{k>=N} 2^-k = 2^(1-N) ----
assert all(sum(F(1, 2 ** k) for k in range(N, 200)) == F(2, 2 ** N) - F(1, 2 ** 199) for N in range(1, 10))
# ルジン：Σ_j 2^(-j-1) = 1/2（演習 B6 の区間の長さの和も同じ）
assert sum(F(1, 2 ** (j + 1)) for j in range(1, 60)) == F(1, 2) - F(1, 2 ** 60)
assert 2 * F(1, 2 ** (3 + 2)) == F(1, 2 ** (3 + 1))

# ---- 図 7.2：sup_n ∫_{f_n>K} f_n ----
R = range(1, 4000)
for K in (0.0, 0.5, 1.0, 1.3, 2.0, 2.5, 3.9, 6.99):
    assert max(1 if n > K else 0 for n in R) == 1
    assert close(max(1 / sqrt(n) for n in R if n > K * K), 1 / sqrt(floor(K * K) + 1))
    assert close(max(n / (n * (n + 1)) for n in R if n > K), 1 / (floor(K) + 2))

# ---- 定理 7.13 の分け方と、定理 7.15 の Φ（指数分布の族、平均 θ<=1 で構成を試す） ----
tail_exp = lambda K, th=1.0: (K + th) * exp(-K / th)
for K, th in ((0.5, 0.3), (2.0, 1.0), (3.0, 4.0)):
    assert close(quad(lambda y: y / th * exp(-y / th), K, K + 60 * th), tail_exp(K, th))
ths = np.linspace(0.01, 1, 200)
assert all(np.all(np.diff([tail_exp(K, t) for t in ths]) >= 0) for K in (0.5, 2, 10))
Kn = []
for n in range(1, 41):  # K_n>=n で (K_n+1)e^{-K_n}<=2^-n
    K = n
    while tail_exp(K) > 2.0 ** -n:
        K += 1
    Kn.append(K)
Phi = lambda t: sum(max(t - k, 0) for k in Kn)
assert Phi(2 * Kn[9]) / (2 * Kn[9]) >= 10 / 2 and Phi(2 * Kn[29]) / (2 * Kn[29]) >= 30 / 2
# E(Y-K)^+ = θe^{-K/θ} なので E[Φ(Y)] は級数で計算できる
for th in (0.2, 1.0):
    assert sum(th * exp(-k / th) for k in Kn) <= 1

# ---- |a-b|^p <= 2^p(|a|^p+|b|^p) と、演習 A4 の点ごとの不等式 ----
g = np.linspace(-3, 3, 61)
A, B = np.meshgrid(g, g)
for p in (1, 1.5, 2, 4):
    assert np.all(abs(A - B) ** p <= 2 ** p * (abs(A) ** p + abs(B) ** p) + 1e-12)
h = np.linspace(0, 10, 2001)
for p, q, eta in ((1, 2, 0.1), (1.5, 4, 1), (2, 2.5, 3)):
    assert np.all(h ** p <= eta ** p + eta ** (p - q) * h ** q + 1e-9)

# ---- 例題 7.1 ----
for a in (0.5, 1.0, 1.5, 2.5):
    s = lambda M: sum(k ** a / (k * (k + 1)) for k in range(1, M))
    assert all(0.5 * k ** (a - 2) - 1e-12 <= k ** a / (k * (k + 1)) <= k ** (a - 2) + 1e-12 for k in range(1, 300))
    grow = s(40000) - s(20000)  # 2 倍まで足したときの増分：α<1 なら 0 に近づき、α>=1 なら log2 以上残る
    assert (grow < 0.02) == (a < 1) and (a < 1 or grow > 0.69)
    n = 10 ** 6
    assert (n ** a / (n * (n + 1)) < 0.01) == (a < 2)
for k in range(1, 30):  # x∈[1/(k+1),1/k) で f_n(x)≠0 となる n は 1..k
    for x in (F(1, k + 1), F(1, 2) * (F(1, k) + F(1, k + 1))):
        assert [n for n in range(1, 60) if 0 < x < F(1, n)] == list(range(1, k + 1))

# ---- A1 ----
for n in range(1, 300):
    k = n.bit_length() - 1
    assert sqrt(n) * 2.0 ** -k <= sqrt(2) * 2 ** (-k / 2) + 1e-12 and 1 <= n / 2 ** k < 2
# ---- A2 ----
fn = lambda n, x: n * x / (1 + n * n * x * x)
assert fn(7, 1 / 7) == 0.5
xs = np.linspace(0.005, 1, 20001)
assert fn(20000, xs).max() <= 0.01 and close(1 / (0.005 * 0.01), 20000)
assert close(fn(50, np.linspace(0, 1, 10001)).max(), 0.5)  # 格子点 x=1/50 で最大値 1/2
# ---- A3(4) ----
for K in (1.0, 3.7, 12.0):
    assert max(1 / sqrt(n) for n in range(1, 10000) if sqrt(n) > K) <= 1 / K

# ---- B1(3) ----
a, b, t, th = sp.symbols("a b t theta", positive=True)
assert sp.expand(((a + b) ** 2 - (a - b) ** 2) / 4 - a * b) == 0
# ---- B2：区間 [n,n+1/n] は端点のほかは重ならない ----
assert all(n + F(1, n) <= n + 1 for n in range(1, 100))
# ---- B4 ----
assert exp(0.5) < 2 and all(n * log(n) > 1 for n in range(2, 1000))
assert 2.72 ** 3 < 21 and e < 2.72 and all(log(log(n)) > 1 for n in range(21, 1000))
for n in (21, 1000, 10 ** 6):
    L = 1 / (n * log(log(n)))
    assert 0 < L < 1 and close(n * log(n) * L, log(n) / log(log(n)))
assert [log(n) / log(log(n)) for n in (10 ** 3, 10 ** 6, 10 ** 12)] == sorted(log(n) / log(log(n)) for n in (10 ** 3, 10 ** 6, 10 ** 12))
# ---- B5 ----
for n, th0 in ((3, 2.0), (4, 0.7), (9, 1.3)):
    dens = lambda s: th0 ** n * s ** (n - 1) * exp(-th0 * s) / factorial(n - 1)
    top = 80 / th0
    assert close(quad(dens, 0, top), 1) and close(quad(lambda s: s * dens(s), 0, top), n / th0)
    assert close(quad(lambda s: s * s * dens(s), 0, top) - (n / th0) ** 2, n / th0 ** 2)
    assert close(quad(lambda s: n / s * dens(s), 0, top), n * th0 / (n - 1))
    assert close(quad(lambda s: (n / s) ** 2 * dens(s), 0, top), n * n * th0 ** 2 / ((n - 1) * (n - 2)))
r2 = [F(n * n, (n - 1) * (n - 2)) for n in range(3, 200)]
assert r2[0] == F(9, 2) and r2 == sorted(r2, reverse=True)
# ---- B6(2)：区分的に 1 次の延長が、隣り合う 2 点の値の間に入る ----
D = np.array([0.0, 0.1, 0.35, 0.7, 1.0])
fD = np.array([1.0, -2.0, 0.5, 0.4, 3.0])
for y in np.linspace(0, 1, 501):
    i = min(np.searchsorted(D, y, side="right") - 1, 3)
    assert min(fD[i], fD[i + 1]) - 1e-12 <= np.interp(y, D, fD) <= max(fD[i], fD[i + 1]) + 1e-12

# ---- C1 ----
v = [F(i, 4) for i in range(9)]
assert all(min(s + u, 1) <= min(s, 1) + min(u, 1) for s in v for u in v)
assert all(2 ** k * F(1, 4 ** k) == F(1, 2 ** k) for k in range(10))
# ---- C2(4)：小さい n で同時分布を総当たりし、E|Ȳ_n|>=1/4 と P(F_i) の下界を厳密に調べる ----
for n in range(1, 11):
    dist = {0: F(1)}
    for i in range(1, n + 1):
        new = {}
        for s, q in dist.items():
            for y, w in ((2 ** i, F(1, 2 ** (i + 1))), (-2 ** i, F(1, 2 ** (i + 1))), (0, 1 - F(1, 2 ** i))):
                new[s + y] = new.get(s + y, 0) + q * w
        dist = new
    assert sum(dist.values()) == 1 and sum(s * q for s, q in dist.items()) == 0
    assert sum(abs(s) * q for s, q in dist.items()) / n >= F(1, 4)
    for i in range(1, n + 1):
        pr = F(1, 2 ** i)
        for j in range(1, n + 1):
            if j != i:
                pr *= 1 - F(1, 2 ** j)
        assert pr >= F(1, 4) * F(1, 2 ** i)
assert all(2 * 2 ** i * F(1, 2 ** (i + 1)) == 1 for i in range(1, 20))  # E|Y_i|=1
assert all(sum(2 ** j for j in range(1, M + 1)) < 2 ** (M + 1) for M in range(1, 20))
# ---- C2(2)：独立同分布の有限分布で E|Ū-E U|<=K/√n ----
U = {-2: F(1, 5), 0: F(1, 2), 1: F(3, 10)}
m = sum(u * q for u, q in U.items())
dist = {0: F(1)}
for n in range(1, 9):
    new = {}
    for s, q in dist.items():
        for u, w in U.items():
            new[s + u] = new.get(s + u, 0) + q * w
    dist = new
    assert sum(abs(F(s) / n - m) * q for s, q in dist.items()) <= 2 / sqrt(n)
# ---- C3(4) ----
for n in (2, 5, 9):
    assert n * F(1, n) - n * (F(2, n) - F(1, n)) == 0 and n * F(2, n) == 2 and F(2, n) <= 1
# ---- C4(4)：E=[0,M] として、外の積分が 1 に近づくこと ----
for M in (3, 50):
    assert max(0, min(1, 10 ** 4 + 1 - M)) == 1 and 1 - M / 10 ** 6 > 0.9999
# ---- D1 ----
xs = (np.arange(1_200_000) + 0.5) / 1_200_000
for n in (1, 3, 7):
    assert abs(np.mean(np.abs(np.sin(2 * pi * n * xs)) > 0.5) - 2 / 3) < 1e-4
    for a0, b0 in ((0.1, 0.63), (0.0, 0.25)):
        assert abs(quad(lambda x: sin(2 * pi * n * x), a0, b0)) <= 1 / (pi * n) + 1e-12
u = np.linspace(1e-9, 1, 200001)
assert (u * np.log(u)).min() >= -1 / e - 1e-12
for n in (2, 8):
    assert close(n * log(n) * (1 / n), log(n))

# ---- A1(ア)(イ)、A4(3)、B4(2)：関数の定義どおりに数値積分する ----
def power(height, a, b, p, lo, hi):
    """height*1_[a,b] の p 乗を [lo,hi] で積分する。"""
    f = lambda x: height ** p if a <= x <= b else 0.0
    return quad(f, lo, hi, pts=sorted({q for q in (a, b) if lo < q < hi}))


for n in (2, 5, 40):
    assert close(power(sqrt(n), 0, 1 / n, 1, 0, 1), 1 / sqrt(n)) and close(power(sqrt(n), 0, 1 / n, 2, 0, 1), 1)
    assert close(power(1 / n, n, 2 * n, 1, 0, 3 * n), 1) and close(power(1 / n, n, 2 * n, 2, 0, 3 * n), 1 / n)
    for p, q in ((1, 2), (1.5, 4), (2, 2.5)):
        assert close(power(n ** (-1 / p), 0, n, q, 0, 2 * n), n ** (1 - q / p))
        assert close(power(n ** (-1 / p), 0, n, p, 0, 2 * n), 1)
        assert close(power(n ** (1 / q), 0, 1 / n, p, 0, 1), n ** (p / q - 1))
        assert close(power(n ** (1 / q), 0, 1 / n, q, 0, 1), 1)
    L = 1 / (n * log(n))
    assert close(quad(lambda x: n * log(n) if x < L else 0.0, 0, 1, pts=(L,)), 1)
    for p in (1.1, 2):
        assert close(power(n, 0, L, p, 0, 1), n ** (p - 1) / log(n))
# ---- B5：対数尤度 n log θ - θ s の停留点は n/s、2 階微分は負 ----
s_, n_ = sp.symbols("s n", positive=True)
loglik = n_ * sp.log(th) - th * s_
assert sp.solve(sp.diff(loglik, th), th) == [n_ / s_] and sp.simplify(sp.diff(loglik, th, 2) + n_ / th ** 2) == 0
# ---- B5(4)：E[T_n]-(θ+1)=θ/(n-1) ----
assert sp.simplify(n_ * th / (n_ - 1) + n_ * (1 / n_) - (th + 1) - th / (n_ - 1)) == 0
# ---- C2(3)：E|Ȳ-m|<=2r(K)+K/√n ----
W = {-3: F(1, 10), 0: F(1, 2), 1: F(3, 10), 5: F(1, 10)}
m = sum(y * q for y, q in W.items())
dist = {0: F(1)}
for n in range(1, 9):
    new = {}
    for s, q in dist.items():
        for y, w in W.items():
            new[s + y] = new.get(s + y, 0) + q * w
    dist = new
    err = sum(abs(F(s) / n - m) * q for s, q in dist.items())
    for K in (1, 3, 5):
        rK = sum(abs(y) * q for y, q in W.items() if abs(y) > K)
        assert err <= 2 * rK + K / sqrt(n)
# ---- C2(4)：P(F_i) の下界の途中の式（i=1 と i>=2 の両方） ----
for n in range(1, 25):
    half = F(1, 2) * (1 - sum(F(1, 2 ** j) for j in range(2, n + 1)))
    assert half >= F(1, 4)
    for i in range(1, n + 1):
        pr = F(1)
        for j in range(1, n + 1):
            if j != i:
                pr *= 1 - F(1, 2 ** j)
        assert pr >= half
# ---- C4(4) の表の (ii)：高さ K を超える部分の積分の上限 ----
for K in (1, 5, 50):
    assert max(n * F(1, n) if n > K else 0 for n in range(1, 200)) == 1         # 集中
    assert max(F(1) if 1 > K else 0 for n in range(1, 200)) == 0                 # 逃走
    assert max(F(1, n) * n if F(1, n) > K else 0 for n in range(1, 200)) == 0    # 希薄化
# ---- 定理 7.9 の後：2 進小数の第 m 位と第 n 位が異なる集合の長さは 1/2 ----
digit = lambda j, n: (j >> (8 - n)) & 1  # x=j/2^8 から長さ 2^-8 の区間の上で一定
assert all(digit(j, n) == floor(F(2 ** n * j, 256)) % 2 for j in range(256) for n in range(1, 9))
assert all(F(sum(digit(j, a1) != digit(j, a2) for j in range(256)), 256) == F(1, 2)
           for a1 in range(1, 9) for a2 in range(1, a1))
# ---- 反例 7.14(2)：1 点の空間では (U2) が空しく成り立ち、積分は有界でない ----
assert [A for A in ((), ("a",)) if len(A) < 0.5] == [()] and max(n * 1 for n in range(1, 100)) == 99
# ---- 反例 7.17(4)：1/x^p は (0,1) で可積分でない ----
x_, c_ = sp.symbols("x c", positive=True)
for p in (1, F(3, 2), 2):
    p = sp.Rational(p)
    assert sp.limit(sp.integrate(x_ ** (-p), (x_, c_, 1)), c_, 0, "+") == sp.oo
# ---- 接続の枠の例：P(Y_n=n^{3/4})=1/n では E→0、Var→∞ ----
for n, m1, m2 in ((10 ** 4, 0.1, 100), (10 ** 8, 0.01, 10 ** 4)):
    y = n ** 0.75
    assert close(y / n, m1) and close(y * y / n, m2) and y * y / n - (y / n) ** 2 > 0.99 * m2
# ---- D1(3)：|f^K-f^L|<=|f|1_{|f|>K}（K<L） ----
cut = lambda y, K: y if abs(y) <= K else 0
assert all(abs(cut(y, K) - cut(y, K + d)) <= (abs(y) if abs(y) > K else 0)
           for y in np.linspace(-9, 9, 181) for K in range(1, 8) for d in (1, 3))

print("check_ch07: すべて一致")
