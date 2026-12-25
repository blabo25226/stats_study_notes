"""ST1 第3章の本文・解答の有限の反例、恒等式、数値を確かめる。不一致なら非0で終わる。

厳密な分数計算を使う。連続分布の主張は、モーメントや多項式の積分で確かめられる部分だけを扱う。
測度論の証明（ラプラス変換の一意性、完備性、独立性）そのものは、この検算の対象ではない。
"""
import sys
from fractions import Fraction as F
from itertools import product
from math import comb, exp, factorial

FAIL = []


def check(cond, name):
    if not cond:
        FAIL.append(name)
    print(("ok   " if cond else "NG   ") + name)


def rank(rows):
    m = [list(r) for r in rows]
    r = 0
    for c in range(len(m[0]) if m else 0):
        piv = next((i for i in range(r, len(m)) if m[i][c] != 0), None)
        if piv is None:
            continue
        m[r], m[piv] = m[piv], m[r]
        for i in range(len(m)):
            if i != r and m[i][c] != 0:
                f = m[i][c] / m[r][c]
                m[i] = [a - f * b for a, b in zip(m[i], m[r])]
        r += 1
    return r


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


# ---- 例 Bin(2,p) ----
def q(p):
    return [(1 - p) ** 2, 2 * p * (1 - p), p ** 2]


g = [3, -5, 3]
q14, q34, q12 = q(F(1, 4)), q(F(3, 4)), q(F(1, 2))
check([16 * x for x in q14] == [9, 6, 1] and [16 * x for x in q34] == [1, 6, 9], "16q の値")
check(dot(g, q14) == 0 and dot(g, q34) == 0, "g は p=1/4,3/4 で平均0")
check(dot(g, q12) == -1, "q_1/2 との内積は -1")
check(rank([q14, q34]) == 2 and rank([q14, q34, q12]) == 3, "2点では階数2、3点で階数3")

# ---- 演習 A1 ----
for t in [F(1, 10), F(1, 3), F(2, 5)]:
    check(dot([-1, 0, 1], [t, 1 - 2 * t, t]) == 0, f"A1: g(x)=x は平均0 (theta={t})")
check(rank([[1 - F(1, 5), F(1, 5)], [1 - F(3, 5), F(3, 5)]]) == 2, "A1: |X| の確率ベクトルは R^2 を張る")


# ---- N(theta, theta^2) ----
def e_s1sq(n, t):
    return n * 2 * t * t + n * (n - 1) * t * t


for n in [2, 3, 7]:
    for t in [F(1, 3), F(5, 2)]:
        es1sq, es2 = e_s1sq(n, t), n * 2 * t * t
        ex2 = es1sq / F(n * n)
        es = (es2 - es1sq / F(n)) / (n - 1)
        check(ex2 == t * t / n + t * t and es == t * t, f"E Xbar^2, E S^2 (n={n}, theta={t})")
        check(F(n, n + 1) * ex2 - es == 0, "g(T) の平均は0")
        v = t * t / n                       # Var Xbar
        m4 = t ** 4 + 6 * t * t * v + 3 * v * v
        v1 = F(n, n + 1) ** 2 * (m4 - (t * t + v) ** 2)
        v2 = 2 * t ** 4 / F(n - 1)
        check(v1 == F(4 * n + 2, (n + 1) ** 2) * t ** 4, "Var delta1")
    g_at_ones = F(n, n + 1) - 0
    check(g_at_ones > 0, "全観測1の点で g>0")
a, b = F(10, 9), F(2)
w1 = b / (a + b)
check(F(4 * 2 + 2, 9) == a and w1 == F(9, 14) and a * b / (a + b) == F(5, 7), "n=2 の重み 9/14 と分散 5/7")

# ---- 有界完備だが完備でない分布 ----
for t in [F(1, 7), F(1, 2), F(4, 5)]:
    N = 60
    partial = sum(x * t ** x for x in range(N))
    exact = t / (1 - t) ** 2
    tail = t ** N * (N / (1 - t) + t / (1 - t) ** 2)
    check(exact - partial == tail, f"sum x t^x の公式 (theta={t})")
    check(-t + (1 - t) ** 2 * exact == 0, "g(x)=x は平均0")
    check(t + (1 - t) ** 2 / (1 - t) == 1, "確率の和は1")
    s2 = t * (1 + t) / (1 - t) ** 3
    ex2 = t + (1 - t) ** 2 * s2
    check(ex2 == 2 * t / (1 - t), "E X^2 = 2theta/(1-theta)")

    def mse(c):
        return t - 2 * c * t + c * c * ex2

    c0 = (1 - t) / 2
    check(mse(c0) < mse(c0 + F(1, 100)) and mse(c0) < mse(c0 - F(1, 100)), "C1: c=(1-theta)/2 が最小")


# ---- 一様分布の順序統計量 ----
def beta_int(a, b):  # int_0^1 x^a (1-x)^b dx
    return F(factorial(a) * factorial(b), factorial(a + b + 1))


for n in range(2, 9):
    dens = lambda k: n * (n - 1) * beta_int(n - 2 + k, 1)  # E R^k
    check(dens(0) == 1 and dens(1) == F(n - 1, n + 1), f"E R (n={n})")
    cond = (dens(0) - 2 * dens(1) + dens(2)) / 12
    check(cond == F(1, 2 * (n + 1) * (n + 2)), "E (1-R)^2/12 はミッドレンジの分散")
    # E[u/v]: int_0^v u (v-u)^{n-2} du = v^n/(n(n-1))
    inner = sum(F((-1) ** j * comb(n - 2, j), j + 2) for j in range(n - 1))
    check(inner == F(1, n * (n - 1)), "内側の積分")
    check(n * (n - 1) * inner * F(1, n) == F(1, n), "E X(1)/X(n) = 1/n")
    # X1/sum ~ Beta(1, n-1)
    ev2 = (n - 1) * beta_int(2, n - 2)
    check(ev2 == F(2, n * (n + 1)), "E (X1/sum)^2 = 2/(n(n+1))")
    # 最小の間隔: P(min>t) = (1-nt)^{n-1}
    check(sum(F((-n) ** j * comb(n - 1, j), (j + 1) * n ** (j + 1)) for j in range(n)) == F(1, n * n),
          "E X(1)/sum = 1/n^2")
    for th in [F(-3, 2), F(4)]:
        check(n * (th + 1) - n * (th + F(1, n)) == n - 1, "B2: E W = n-1")

# ---- 演習 B5 ----
for p in [F(1, 9), F(1, 2), F(7, 8)]:
    pm = {(x, n): F(1, 2) * comb(n, x) * p ** x * (1 - p) ** (n - x) for n in (1, 2) for x in range(n + 1)}
    check(sum(pm.values()) == 1, "B5: 確率の和")
    check(sum((n - F(3, 2)) * v for (x, n), v in pm.items()) == 0, "B5: N-3/2 は平均0")
    check(pm[(0, 1)] / (pm[(0, 1)] + pm[(0, 2)]) == 1 / (2 - p), "B5: P(N=1|X=0)")

# ---- 多項分布の表し方 ----
p1, p2, p3 = F(1, 2), F(1, 3), F(1, 6)
for n1, n2 in product(range(5), range(5)):
    if n1 + n2 <= 4:
        n3 = 4 - n1 - n2
        check(p1 ** n1 * p2 ** n2 * p3 ** n3 == (p1 / p3) ** n1 * (p2 / p3) ** n2 * p3 ** 4, f"多項の書き換え {n1},{n2}")
        p = F(2, 7)
        lhs = (p * p) ** n1 * (2 * p * (1 - p)) ** n2 * ((1 - p) ** 2) ** n3
        k = 2 * n1 + n2
        check(lhs == 2 ** n2 * p ** k * (1 - p) ** (8 - k), "HW の形は 2n1+n2 だけによる")


# ---- 例 多項分布の (p^2, 2p(1-p), (1-p)^2) の形の完備性 ----
def mn(n, p):
    pr = (p * p, 2 * p * (1 - p), (1 - p) ** 2)
    return {(a, b): F(factorial(n), factorial(a) * factorial(b) * factorial(n - a - b))
            * pr[0] ** a * pr[1] ** b * pr[2] ** (n - a - b)
            for a in range(n + 1) for b in range(n + 1 - a)}


ps = [F(k, 11) for k in range(1, 11)]
for n in range(1, 6):
    keys = sorted(mn(n, ps[0]))
    r = rank([[mn(n, p)[k] for k in keys] for p in ps])
    check((r == len(keys)) == (n == 1), f"多項の形は n=1 のときだけ完備 (n={n})")
    if n >= 2:
        for p in ps:
            d = mn(n, p)
            check(d[(0, 2)] - 2 * (n - 1) * d[(1, 0)] == 0, f"g の平均は0 (n={n}, p={p})")

# ---- 曲線 eta=(t,t^2) 上でも完備になる3点の例 ----
# 1, e^t, e^{t^2} の1次独立を t=0,1,2 の行列式で確かめる
M = [[1.0, exp(t), exp(t * t)] for t in (0, 1, 2)]
det = sum(M[0][i] * (M[1][(i + 1) % 3] * M[2][(i + 2) % 3] - M[1][(i + 2) % 3] * M[2][(i + 1) % 3])
          for i in range(3))
check(abs(det) > 1, "1, e^t, e^{t^2} は1次独立")

# ---- ニュートンの公式（演習 C4） ----
def elem_from_power(xs):
    n = len(xs)
    pw = [None] + [sum(F(x) ** k for x in xs) for k in range(1, n + 1)]
    e = [F(1)]
    for k in range(1, n + 1):
        e.append(sum((-1) ** (i - 1) * e[k - i] * pw[i] for i in range(1, k + 1)) / k)
    return e


for xs in [(1, 2, 3), (0, -1, 5, 5), (2, 2, 2, 7, -3)]:
    poly = [F(1)]
    for x in xs:
        poly = [a - x * b for a, b in zip(poly + [0], [0] + poly)]
    e = elem_from_power(xs)
    check(all(poly[k] == (-1) ** k * e[k] for k in range(len(xs) + 1)), f"べき和から基本対称式 {xs}")

if FAIL:
    print("FAILED:", len(FAIL), FAIL[:10])
    sys.exit(1)
print("all passed")
