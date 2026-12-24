"""PR2 第2章「独立性と0-1法則」の本文と解答に出る数値・有限の反例・恒等式を assert で確かめる。

使い方: python verify/check_ch02.py   （不一致があれば AssertionError で非0終了）

乱数は使わない（乱数の実験は sim_ch02.py）。有限の確率空間は分数で厳密に、積分は SymPy で調べる。
すべての n や、概収束についての主張は、有限個の場合しか調べていないので、証明の代わりにはならない。
"""
from fractions import Fraction as F
from itertools import combinations, permutations, product
from math import ceil, exp, factorial, floor, log, log2, pi, sqrt

import sympy as sp

import sim_ch02 as sim

H = F(1, 2)


def P(sp_, ev):
    return sum((p for w, p in sp_.items() if ev(w)), F(0))


def indep_events(sp_, evs, sizes=None):
    """指定した大きさの部分集合のすべてで積の等式を調べる"""
    sizes = sizes or range(2, len(evs) + 1)
    for r in sizes:
        for J in combinations(evs, r):
            q = F(1)
            for e in J:
                q *= P(sp_, e)
            if P(sp_, lambda w: all(e(w) for e in J)) != q:
                return False
    return True


# ---- 反例「対ごとに独立だが、独立でない」と、その使い回し ----
xor = {(a, b, a ^ b): F(1, 4) for a, b in product((0, 1), repeat=2)}
A = [lambda w, i=i: w[i] == 1 for i in range(3)]
assert set(xor) == {(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0)}
assert all(P(xor, e) == H for e in A) and indep_events(xor, A, [2]) and not indep_events(xor, A)
assert P(xor, lambda w: sum(w) == 3) == 0
s_law = {k: P(xor, lambda w: sum(w) == k) for k in range(4)}
assert s_law == {0: F(1, 4), 1: 0, 2: F(3, 4), 3: 0}
mean = sum(k * p for k, p in s_law.items())
assert mean == F(3, 2) and sum(k * k * p for k, p in s_law.items()) - mean ** 2 == F(3, 4)
# P(A∩B∩C)=積だけでは足りない（C=空集合、A=B）
two = {0: H, 1: H}
assert P(two, lambda w: False) == 0 and P(two, lambda w: w == 0) != P(two, lambda w: w == 0) ** 2
# π-系でない P_2={A1,A2}：A3 は A1 とも A2 とも独立だが、A1∩A2 とは独立でない
assert P(xor, lambda w: all(w)) == 0 != P(xor, A[2]) * P(xor, lambda w: w[0] and w[1])
# 組を独立に並べると対ごとに独立（2組で調べる）
xx = {u + v: p * q for u, p in xor.items() for v, q in xor.items()}
A6 = [lambda w, i=i: w[i] == 1 for i in range(6)]
assert indep_events(xx, A6, [2]) and not indep_events(xx, A6, [3])

# ---- グルーピング：重ならない組は独立、重なる組は独立でない ----
coin = lambda n: {w: H ** n for w in product((0, 1), repeat=n)}
c3 = coin(3)
assert P(c3, lambda w: w[0] + w[1] == 2 and w[1] + w[2] == 0) == 0
assert P(c3, lambda w: w[0] + w[1] == 2) * P(c3, lambda w: w[1] + w[2] == 0) == F(1, 16)
c5 = coin(5)
for u in range(3):
    for v in range(2):
        e1, e2 = (lambda w: w[0] + w[1] == u), (lambda w: max(w[2], w[3]) * w[4] == v)
        assert P(c5, lambda w: e1(w) and e2(w)) == P(c5, e1) * P(c5, e2)
c4 = coin(4)  # 図：ずらした窓
z1, z2 = (lambda w: all(w[:3])), (lambda w: all(w[1:]))
assert P(c4, lambda w: z1(w) and z2(w)) == F(1, 16) != P(c4, z1) * P(c4, z2)

# ---- 積の期待値、無相関だが独立でない例 ----
x, y = sp.symbols("x y", positive=True)
assert sp.integrate(2 * x ** -3, (x, 1, sp.oo)) == 1 and sp.integrate(2 * x ** -2, (x, 1, sp.oo)) == 2
assert sp.integrate(2 / x, (x, 1, sp.oo)) == sp.oo
z = sp.symbols("z", real=True)
phi = sp.exp(-z ** 2 / 2) / sp.sqrt(2 * sp.pi)
assert all(sp.integrate(z ** k * phi, (z, -sp.oo, sp.oo)) == v for k, v in ((0, 1), (1, 0), (2, 1), (3, 0)))

# ---- 反例 (0,1/n) ----
for n in (1, 2, 5, 30):
    m = sum(F(1, k) for k in range(1, n + 1))
    s2 = sum(F(1, max(i, j)) for i in range(1, n + 1) for j in range(1, n + 1))
    assert s2 == sum(F(2 * k - 1, k) for k in range(1, n + 1)) == 2 * n - m
    # E[S_n^2] を直接：S_n=min(n,N)。1/(j+1)<=w<1/j で N=j
    d = sum(min(n, j) ** 2 * (F(1, j) - F(1, j + 1)) for j in range(1, n)) + n * n * F(1, n)
    assert d == s2
m = sum(1 / k for k in range(1, 201))
assert 4 * (400 - m - m * m) / m ** 2 > 1

# ---- 0-1法則の例：第1座標を変えると S_n=0 が起こらなくなる ----
S = lambda w: [sum(w[:k + 1]) for k in range(len(w))]
w0 = [(-1) ** k for k in range(20)]
assert S(w0)[:4] == [1, 0, 1, 0] and S([-1] + w0[1:])[:4] == [-1, -2, -1, -2] and 0 not in S([-1] + w0[1:])
assert min(S(w0)) >= 0  # 演習A5(4)

# ---- 最長連：μ、2つの上界、c を使った形、漸化式 ----


def run(w):
    b = c = 0
    for a in w:
        c = c + 1 if a else 0
        b = max(b, c)
    return b


def qrec(n, k):
    """P(L_n<k) を分数の漸化式で"""
    q = [F(1)] * k + [1 - F(1, 2 ** k)]
    for j in range(k + 1, n + 1):
        q.append(q[j - 1] - F(1, 2 ** (k + 1)) * q[j - k - 1])
    return q[n]


for n in (1, 2, 3, 6, 10):
    sp_ = coin(n)
    runs = [run(w) for w in sp_]
    for k in range(1, n + 1):
        q = F(sum(r < k for r in runs), 2 ** n)
        assert q == qrec(n, k)
        # W を直接数えた平均と分散
        W = [sum(all(w[i:i + k]) and (i == 0 or w[i - 1] == 0) for i in range(n - k + 1)) for w in sp_]
        mu = F(n - k + 2, 2 ** (k + 1))
        assert F(sum(W), 2 ** n) == mu and all((v >= 1) == (r >= k) for v, r in zip(W, runs))
        var = F(sum(v * v for v in W), 2 ** n) - mu ** 2
        assert var <= mu and 1 - q <= mu and q <= 1 / mu
        assert q <= (1 - F(1, 2 ** k)) ** (n // k)  # 演習C1(2)
for n in (2, 3, 5, 17, 64, 200, 1000):
    qs = [0.0] + [float(qrec(n, k)) for k in range(1, 40)]
    for c in (0.1, 0.5, 1, 1.7, 2.5, 4, 6):
        k1, k2 = ceil(log2(n) + c), ceil(log2(n) - c)
        assert (0 if k1 > n else 1 - qs[k1]) <= 2 ** (-c - 1) + 1e-12
        assert (0 if k2 <= 0 else qs[k2]) <= 2 ** (3 - c) + 1e-12
    assert log2(n) <= n / 2 + 1
assert abs(float(qrec(300, 7)) - sim.exact_q(300, 7)) < 1e-12 and abs(float(qrec(3000, 12)) - sim.exact_q(3000, 12)) < 1e-12
means, sds = [], []
for mm in (8, 12, 16, 20):
    q = sim.exact_dist(2 ** mm)
    e = sum(1 - q[1:])
    e2 = sum((2 * k - 1) * (1 - q[k]) for k in range(1, len(q)))
    means.append(round(float(e) - mm, 2))
    sds.append(round(sqrt(float(e2 - e * e)), 2))
assert means == [-0.66, -0.67, -0.67, -0.67] and sds == [1.84, 1.87, 1.87, 1.87]
g = 0.5772156649
assert round(g / log(2) - 1.5, 2) == -0.67 and round(sqrt(pi ** 2 / (6 * log(2) ** 2) + 1 / 12), 2) == 1.87
assert round(1.87 / 20, 2) == 0.09 and round(1.87 / 0.01) == 187 and 2 ** 20 == 1048576
for mm in (10, 20, 40):  # n=floor(2^{m+1/2}) では log2 n の小数部分が 1/2 に近づく
    assert abs(log2(floor(2 ** (mm + 0.5))) % 1 - 0.5) < 2 ** -mm * 2

# 散らばりが 0 に近づかないこと：P(L_n>=k)>=μ/(1+μ)、k=ceil(log2 n) で 1/8<=μ<=1/2（n>=3）
for n in (1, 2, 3, 6, 10, 40):
    for k in range(1, n + 1):
        mu = F(n - k + 2, 2 ** (k + 1))
        assert 1 - qrec(n, k) >= mu / (1 + mu)
for n in list(range(3, 300)) + [2 ** 12 - 1, 2 ** 12, 2 ** 12 + 1, 2 ** 16, 2 ** 20, floor(2 ** 20.5), floor(2 ** 20.99)]:
    k = (n - 1).bit_length()  # ceil(log2 n)
    mu = F(n - k + 2, 2 ** (k + 1))
    q = float(qrec(n, k)) if n < 300 else sim.exact_q(n, k)
    assert k >= 2 and F(n, 2) <= n - k + 2 <= n and F(1, 8) <= mu <= F(1, 2)
    assert 1 - q >= 1 / 9 and q >= 1 / 2

# ---- 無相関と独立：2値どうしなら無相関から独立が出る ----
for a_, b_, c_ in product(range(5), repeat=3):  # P(1,1),P(1,0),P(0,1) を 1/8 刻みで
    if a_ + b_ + c_ <= 8:
        q2 = {(1, 1): F(a_, 8), (1, 0): F(b_, 8), (0, 1): F(c_, 8), (0, 0): F(8 - a_ - b_ - c_, 8)}
        px, py = F(a_ + b_, 8), F(a_ + c_, 8)
        prod_ok = all(q2[u, v] == (px if u else 1 - px) * (py if v else 1 - py) for u, v in q2)
        assert (q2[1, 1] - px * py == 0) == prod_ok

# ---- 演習A ----
o8 = {w: F(1, 8) for w in range(1, 9)}
for sets, pw, ind in ((({1, 2, 3, 4}, {1, 2, 5, 6}, {1, 3, 5, 7}), True, True),
                      (({1, 2, 3, 4}, {1, 2, 5, 6}, {3, 4, 5, 6}), True, False),
                      (({1, 2, 3, 4}, {1, 5, 6, 7}, {1, 2, 5, 8}), False, False)):
    ev = [lambda w, s=s: w in s for s in sets]
    assert indep_events(o8, ev, [2]) == pw and indep_events(o8, ev) == ind
assert P(o8, lambda w: w in {1, 2, 3, 4} & {1, 5, 6, 7} & {1, 2, 5, 8}) == F(1, 8)
assert sp.integrate(4 * x * y, (x, 0, 1), (y, 0, 1)) == 1 and sp.integrate(8 * x * y, (x, 0, y), (y, 0, 1)) == 1
h = sp.Rational(1, 2)
assert sp.integrate(x + y, (x, 0, h), (y, 0, 1)) == sp.Rational(3, 8)
assert sp.integrate(x + y, (x, 0, h), (y, 0, h)) == sp.Rational(1, 8) != sp.Rational(9, 64)
pmc = lambda n: {w: H ** n for w in product((-1, 1), repeat=n)}
e3 = pmc(3)
for a, b in product((-1, 1), repeat=2):
    assert P(e3, lambda w: w[0] * w[1] == a and w[1] * w[2] == b) == F(1, 4)
assert P(e3, lambda w: w[0] * w[1] == w[1] * w[2] == w[0] * w[2] == -1) == 0
n_ = sp.symbols("n", positive=True)
assert sp.limit((n_ + 1) / (2 * n_), n_, sp.oo) == h and 1 / (2 * log(2)) < 1

# ---- 演習B ----
for v in (0, 0.3, 1, 1.5, 2, 7.9):  # B2(1)
    c = sum(v >= k for k in range(1, 50))
    assert c == floor(v) and c <= v <= 1 + c
for mm in (2, 3, 4):  # B4
    subs = [s for r in range(1, mm + 1) for s in combinations(range(mm), r)]
    sp_ = pmc(mm)
    val = {w: [sp.prod([w[i] for i in s]) for s in subs] for w in sp_}
    for i, j in combinations(range(len(subs)), 2):
        for a, b in product((-1, 1), repeat=2):
            assert P(sp_, lambda w: val[w][i] == a and val[w][j] == b) == F(1, 4)
    T = {w: sum(val[w]) for w in sp_}
    assert P(sp_, lambda w: T[w] == 2 ** mm - 1) == F(1, 2 ** mm) and P(sp_, lambda w: T[w] == -1) == 1 - F(1, 2 ** mm)
    assert sum(p * int(T[w]) for w, p in sp_.items()) == 0
    assert sum(p * int(T[w]) ** 2 for w, p in sp_.items()) == 2 ** mm - 1 == len(subs)
assert 2 ** 5 - 1 == 31


def ewait(w):
    """w が初めて完成する時刻の平均：接頭辞の状態の連立方程式（公平な硬貨）"""
    k = len(w)

    def nxt(s, a):
        u = w[:s] + (a,)
        return next(r for r in range(min(k, len(u)), -1, -1) if u[len(u) - r:] == w[:r])
    M = sp.zeros(k, k)
    for s in range(k):
        M[s, s] += 1
        for a in (0, 1):
            r = nxt(s, a)
            if r < k:
                M[s, r] -= sp.Rational(1, 2)
    return M.LUsolve(sp.ones(k, 1))[0]


for k in (1, 2, 3, 4):  # B6(3)
    ew = [ewait(w) for w in product((0, 1), repeat=k)]
    assert (max(ew) < k * 2 ** k) if k > 1 else set(ew) == {2}
assert ewait((1, 0)) == 4 and ewait((1, 1)) == 6

# ---- 演習C ----
assert qrec(3, 2) == F(5, 8) and F(3, 4) ** 2 == F(9, 16) and F(3, 4) ** (3 // 2) == F(3, 4) >= F(5, 8)
for n in (4, 9, 12):  # C1(1)
    assert all(1 - qrec(n, k) <= F(n, 2 ** k) for k in range(1, n + 1))
# C2：m_{n_j} の範囲（P(A_n)=1/sqrt(n) で確かめる）
ms, tot = [0.0], 0.0
for n in range(1, 40000):
    tot += 1 / sqrt(n)
    ms.append(tot)
nj = []
for j in range(1, 15):
    i = next(i for i, v in enumerate(ms) if v >= j * j)
    assert j * j <= ms[i] < j * j + 1
    nj.append(i)
assert all(a < b for a, b in zip(nj, nj[1:]))
# C3：順位の同時分布、記録の独立性、続けて更新される回数の平均
for n in (3, 5):
    pr = {w: F(1, factorial(n)) for w in permutations(range(n))}
    rk = {tuple(sum(w[i] >= w[k] for i in range(k + 1)) for k in range(n)) for w in pr}
    assert len(rk) == factorial(n) and rk == set(product(*[range(1, k + 2) for k in range(n)]))
    rec = [lambda w, k=k: all(w[k] > w[i] for i in range(k)) for k in range(n)]
    assert [P(pr, r) for r in rec] == [F(1, k) for k in range(1, n + 1)] and indep_events(pr, rec)
for w in product(range(3), repeat=4):  # 等しい値があっても A_k={R_k=1}
    assert all((sum(w[i] >= w[k] for i in range(k + 1)) == 1) == all(w[k] > w[i] for i in range(k)) for k in range(4))
assert sum(F(1, n * (n + 1)) for n in range(2, 1000)) == H - F(1, 1000)
assert all(log(n) <= sum(1 / k for k in range(1, n + 1)) <= 1 + log(n) for n in (1, 2, 10, 500))
# C4(1)：|s| と |s+2K| の少なくとも一方は K 以上
assert all(max(abs(s), abs(s + 2 * K)) >= K for K in range(1, 8) for s in range(-30, 31))
# D1：P(B_i) の下界、上からの確率の上界
l2 = log2
for i in (4, 5, 9, 100, 12345):
    k = ceil(l2(i) + l2(l2(i)))
    assert 2.0 ** (-k - 1) >= 1 / (4 * i * l2(i)) - 1e-18
    k = ceil(l2(i) + 1.3 * l2(l2(i)))
    assert 2.0 ** -k <= 1 / (i * l2(i) ** 1.3) + 1e-18
# P(L_n<k) の指数近似（D1 の「最初の一手」）
assert abs(sim.exact_q(2 ** 16, 16) - exp(-2 ** 16 / 2 ** 17)) < 1e-3

print("check_ch02: ok")
