"""PR2 第1章「確率空間・確率変数・分布」の本文と解答に出る数値・有限の反例・恒等式を assert で確かめる。

使い方: python verify/check_ch01.py   （不一致があれば AssertionError で非0終了）

乱数は使わない（乱数の実験は sim_ch01.py）。有限の分布は分数で厳密に、積分は SymPy で調べる。
すべての u や n についての主張は、有限個の値でしか調べていないので、証明の代わりにはならない。
"""
from collections import defaultdict
from fractions import Fraction as F
from itertools import product
from math import comb, factorial, floor

import sympy as sp

H = F(1, 2)


def law(pairs):
    d = defaultdict(F)
    for x, p in pairs:
        d[x] += p
    return dict(d)


def cdf(mu, x, left=False):
    return sum((p for v, p in mu.items() if (v < x if left else v <= x)), F(0))


def quant(mu, u):
    """有限分布の inf{x: F(x)>=u}"""
    return min(x for x in mu if cdf(mu, x) >= u)


def binom(n, p=H):
    return {k: comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n + 1)}


# ---- 反例「同分布でも、a.s.で等しいとは限らない」 ----
pm = {1: H, -1: H}
assert law((-x, p) for x, p in pm.items()) == pm
assert law((x + x, p) for x, p in pm.items()) == {2: H, -2: H} and law((x - x, p) for x, p in pm.items()) == {0: 1}

# ---- 雨量の例、コーシー分布、マルコフの不等式の例 ----
x, t, lam, p, R, a, b, c = sp.symbols("x t lambda p R a b c", positive=True)
f = lam * sp.exp(-lam * x)
m1, m2 = [p * sp.integrate(x ** k * f, (x, 0, sp.oo)) for k in (1, 2)]
assert sp.simplify(m1 - p / lam) == 0 and sp.simplify(m2 - 2 * p / lam ** 2) == 0
assert sp.simplify(m2 - m1 ** 2 - p * (2 - p) / lam ** 2) == 0
cau = sp.log(1 + x ** 2) / (2 * sp.pi)
assert sp.simplify(sp.diff(cau, x) - x / (sp.pi * (1 + x ** 2))) == 0
assert sp.limit(cau.subs(x, 2 * R) - cau.subs(x, R), R, sp.oo) - sp.log(2) / sp.pi == 0
for k in range(1, 8):
    assert sp.integrate(x ** k * sp.exp(-x), (x, 0, sp.oo)) == factorial(k)
bound = [F(factorial(k), 4 ** k) for k in range(1, 40)]
assert bound[0] == F(1, 4) and bound[1] == F(1, 8) and bound[2] == bound[3] == F(3, 32) == min(bound)
assert all(bound[k] < bound[k + 1] for k in range(3, 38))
assert round(3 / 32, 3) == 0.094
assert round(2.7183 ** 2, 4) == 7.3892 and round(7.3892 ** 2, 2) == 54.60 and round(1 / 54.60, 4) == 0.0183
assert round(float(sp.exp(-4)), 4) == 0.0183

# ---- 分位点関数：いろいろな有限分布と、例題の F で (a)(b)(c)(d) ----
us = [F(i, 48) for i in range(1, 48)]
for mu in ({0: F(1, 4), 1: F(1, 4), 5: H}, binom(3), {-2: F(1, 3), 0: F(2, 3)}, {7: F(1)}):
    pts = sorted({v + d for v in mu for d in (F(-1, 3), F(0), F(1, 3))})
    for u in us:
        q = quant(mu, u)
        assert cdf(mu, q, left=True) <= u <= cdf(mu, q)
        assert all((q <= y) == (u <= cdf(mu, y)) for y in pts)
    qs = [quant(mu, u) for u in us]
    assert qs == sorted(qs)
    # 分布関数による変換 (a)：P(F(X)<=u)<=u。等号は u が 0 か F の値のときだけ
    fx = law((cdf(mu, v), pr) for v, pr in mu.items())
    for u in [F(0)] + us + [F(1)]:
        val = cdf(fx, u)
        assert val <= u and (val == u) == (u == 0 or u in fx)


def FF(y):  # 図と例題の F
    return F(0) if y < 0 else (1 + F(y)) / 4 if y < 1 else H if y < 2 else F(1)


def QQ(u):
    return F(0) if u <= F(1, 4) else 4 * u - 1 if u <= H else F(2)


for u in us:
    assert all((QQ(u) <= y) == (u <= FF(y)) for y in [F(i, 24) for i in range(-24, 73)])
assert FF(QQ(F(3, 4))) == 1 and QQ(FF(F(3, 2))) == 1 and QQ(H) == 1
u_ = sp.symbols("u")
e1 = sp.integrate(4 * u_ - 1, (u_, sp.Rational(1, 4), sp.Rational(1, 2))) + 1
e2 = sp.integrate(x / 4, (x, 0, 1)) + 1
assert e1 == e2 == sp.Rational(9, 8)
assert F(1, 4) + F(1, 4) + H == 1
# 例題(3)：F(X)=FF(QQ(U)) の分布関数。u の区間 (i/240,(i+1)/240) の中点で調べる（境目も t も 1/240 の倍数なので厳密）
mids = [F(2 * i + 1, 480) for i in range(240)]
fxs = [FF(QQ(u)) for u in mids]
for i in range(241):
    lev = F(i, 240)
    ans = F(1, 4) * (lev >= F(1, 4)) + max(min(lev, H) - F(1, 4), F(0)) + H * (lev >= 1)
    assert F(sum(v <= lev for v in fxs), 240) == ans
assert [F(sum(v <= lev for v in fxs), 240) for lev in (F(1, 5), F(1, 4), F(3, 10), F(2, 5), H, F(3, 4), F(1))] \
    == [0, F(1, 4), F(3, 10), F(2, 5), H, H, 1]

# 仮定を外す反例
G1 = lambda y: F(0) if y < 0 else F(1) if y < 1 else F(1, 4) if y < 2 else F(1)
grid = [F(i, 12) for i in range(-24, 49)]
assert min(y for y in grid if G1(y) >= H) == 0 and G1(1) < H
G2 = lambda y: F(int(y > 0))
assert all((G2(F(1, n)) >= H) for n in range(1, 50)) and G2(0) < H
G3 = lambda y: H if y >= 0 else F(0)
assert not any(G3(y) >= F(3, 4) for y in grid)
G4 = lambda y: H if y < 0 else F(1)  # x -> -inf の極限が 1/2：u<=1/2 なら下に有界でない
assert all(G4(F(-10 ** k)) >= u for k in range(12) for u in us if u <= H)

# 標本空間の拡張：6点（1/6 ずつ）と4点（1/4 ずつ）の間には、像測度を合わせる写像がどちらの向きにもない
for n1, n2 in ((6, 4), (4, 6)):
    assert not any(all(F(rho.count(j), n1) == F(1, n2) for j in range(n2)) for rho in product(range(n2), repeat=n1))

# Bin(3,1/2) の F(X)
b3 = binom(3)
assert [cdf(b3, k) for k in range(4)] == [F(1, 8), H, F(7, 8), F(1)]
assert law((cdf(b3, k), q) for k, q in b3.items()) == {F(1, 8): F(1, 8), H: F(3, 8), F(7, 8): F(3, 8), F(1): F(1, 8)}


# ---- 2進展開の桁 ----
def bit(w, k):
    return floor(2 ** k * w) - 2 * floor(2 ** (k - 1) * w)


for w in [F(i, 77) for i in range(77)] + [F(i, 64) for i in range(64)]:
    s = F(0)
    for k in range(1, 30):
        assert bit(w, k) in (0, 1)
        s += F(bit(w, k), 2 ** k)
        assert s == F(floor(2 ** k * w), 2 ** k) and 0 <= w - s < F(1, 2 ** k)
assert all(any(bit(F(i, 64), k) == 0 for k in range(7, 12)) for i in range(64))
n = 6
for i in range(2 ** n):  # [i/2^n,(i+1)/2^n) の上で、最初の n 桁が i の2進表示
    dg = [bit(F(i, 2 ** n) + d, k) for d in (F(0), F(1, 200)) for k in range(1, n + 1)]
    assert dg[:n] == dg[n:] and sum(a_ * 2 ** (n - k) for k, a_ in enumerate(dg[:n], 1)) == i

# 2通りの展開：最初に異なる番号の後は 0 と 1 が並ぶ（末尾が一定の列を総当たり）
L = 6
vals = defaultdict(list)
for a_ in product((0, 1), repeat=L):
    for tail in (0, 1):
        v = sum(F(d, 2 ** k) for k, d in enumerate(a_, 1)) + tail * F(1, 2 ** L)
        vals[v].append((a_, tail))
for v, reps in vals.items():
    if 0 < v < 1:
        assert len(reps) == 2
        (r1, t1), (r2, t2) = sorted(reps, reverse=True)
        s1, s2 = r1 + (t1,), r2 + (t2,)
        i = next(j for j in range(L + 1) if s1[j] != s2[j])
        assert s1[i] == 1 and set(s1[i + 1:]) <= {0} and set(s2[i + 1:]) <= {1}
    else:
        assert len(reps) == 1

# ---- 独立な一様乱数の列：m 桁で切った組は、格子の上の一様分布 ----
kappa = lambda i, j: 2 ** (i - 1) * (2 * j - 1)
ks = [kappa(i, j) for i in range(1, 9) for j in range(1, 200)]
assert len(set(ks)) == len(ks) and set(range(1, 250)) <= set(ks)
for idx, m_ in (((1, 2), 3), ((1, 2, 3), 2)):
    M = max(kappa(i, j) for i in idx for j in range(1, m_ + 1))
    cnt = defaultdict(int)
    for w in range(2 ** M):
        d = [(w >> (M - k)) & 1 for k in range(1, M + 1)]
        cnt[tuple(sum(d[kappa(i, j) - 1] * 2 ** (m_ - j) for j in range(1, m_ + 1)) for i in idx)] += 1
    assert len(cnt) == 2 ** (m_ * len(idx)) and len(set(cnt.values())) == 1
for y in us:
    for m_ in (3, 7, 12):
        k = sum(1 for l in range(2 ** m_) if F(l, 2 ** m_) <= y)
        assert k == floor(2 ** m_ * y) + 1 and y < F(k, 2 ** m_) <= y + F(1, 2 ** m_)
# omega=1/3：奇数番目の桁は 0、偶数番目は 1
assert all(bit(F(1, 3), k) == (k + 1) % 2 for k in range(1, 40))
# 使い回した桁：U<1/4 かつ U'<1/4 <=> U<1/8
D = 10
hit = [w for w in range(2 ** D) if F(w, 2 ** D) < F(1, 4) and F(2 * w % 2 ** D, 2 ** D) < F(1, 4)]
assert hit == list(range(2 ** D // 8)) and F(1, 8) != F(1, 16)
# 公平でない桁：n 桁で切ると P(V_n<=1/2)=(1-p)+p(1-p)^(n-1)。n を増やすと 1-p に減少する
for p_ in (F(1, 5), F(7, 10)):
    prev = F(1)
    for n in range(2, 11):
        got = F(0)
        for dg in product((0, 1), repeat=n):
            if sum(F(d, 2 ** k) for k, d in enumerate(dg, 1)) <= H:
                got += p_ ** sum(dg) * (1 - p_) ** (n - sum(dg))
        assert got == (1 - p_) + p_ * (1 - p_) ** (n - 1) and 1 - p_ < got < prev
        prev = got
    assert 1 - p_ != H
# b_k=b_1（すべての k）：V は 0 か Σ2^{-k}=1
kk = sp.symbols("k", integer=True, positive=True)
assert sp.summation(sp.Integer(1) / 2 ** kk, (kk, 1, sp.oo)) == 1
assert (F(1, 4) * H + H * F(1, 3)) == F(7, 24)  # E[UU']（sim_ch01.py の理論値）

# ==== 演習の解答 ====
# A1
X, Y = [w % 3 for w in range(1, 7)], [(w + 1) % 3 for w in range(1, 7)]
s6 = F(1, 6)
third = {0: F(1, 3), 1: F(1, 3), 2: F(1, 3)}
assert X == [1, 2, 0, 1, 2, 0] and Y == [2, 0, 1, 2, 0, 1]
assert law((v, s6) for v in X) == law((v, s6) for v in Y) == third and not any(u == v for u, v in zip(X, Y))
assert law((u + v, s6) for u, v in zip(X, Y)) == {1: F(1, 3), 2: F(1, 3), 3: F(1, 3)}
assert law((2 * u, s6) for u in X) == {0: F(1, 3), 2: F(1, 3), 4: F(1, 3)}


# A2
def FA(y):
    y = F(y)
    return F(0) if y < 0 else (y * y + 1) / 4 if y < 1 else (y + 1) / 4 if y < 2 else F(1)


assert FA(0) == F(1, 4) and FA(1) == H and F(1 + 1, 4) == H and FA(1) - FA(0) == F(1, 4)
assert F(2 + 1, 4) - FA(1) == F(1, 4) and 1 - F(3, 4) == F(1, 4)
g2 = [F(i, 120) for i in range(-60, 361)]
for u, q in ((F(1, 4), 0), (F(5, 16), H), (H, 1), (F(9, 10), 2)):
    assert min(y for y in g2 if FA(y) >= u) == q
# A3
EE = lambda g: g.subs(x, 1) / 2 + sp.integrate(g / 2, (x, 0, 2)) / 2
assert EE(x + 0) == 1 and EE(x ** 2) == sp.Rational(7, 6)
assert EE(sp.Piecewise((x, x <= 1), (1, True))) == sp.Rational(7, 8)  # E[min(X,1)]
assert EE(sp.Piecewise((1, x <= 1), (0, True))) == sp.Rational(3, 4)  # P(X<=1)
assert F(1, 2) + H * (F(1, 4) + H) == F(7, 8) and F(7, 6) - 1 == F(1, 6) and H + H * H == F(3, 4)
# A4
q4 = (1 - u_) ** sp.Rational(-1, 2) - 1
assert sp.simplify(1 - (1 + q4) ** -2 - u_) == 0
mu4 = {0: F(2, 10), 1: F(5, 10), 2: F(3, 10)}
assert [quant(mu4, F(k, 100)) for k in (20, 21, 70, 95)] == [0, 1, 1, 2]
# A5
w = F(5, 16)
assert [bit(w, k) for k in range(1, 12)] == [0, 1, 0, 1] + [0] * 7
assert F(1, 4) + F(1, 16) == w and [floor(2 ** k * w) for k in range(5)] == [0, 0, 1, 2, 5]
assert all((bit(F(i, 64), 2) == 1) == (F(1, 4) <= F(i, 64) < H or F(3, 4) <= F(i, 64)) for i in range(64))
assert F(sum(bit(F(i, 32), 2) == 1 and bit(F(i, 32), 5) == 0 for i in range(32)), 32) == F(1, 4)
assert sum(F(bit(w, 2 * j - 1), 2 ** j) for j in range(1, 20)) == 0
assert sum(F(bit(w, 2 * (2 * j - 1)), 2 ** j) for j in range(1, 10)) == H
# B1 (1) 3点の上の同時分布（分母6）を総当たり：同分布で X<=Y a.s. なら X=Y a.s. (2) 巡回
cells = [(i, j) for i in range(3) for j in range(3) if i <= j]
for w_ in product(range(7), repeat=len(cells)):
    if sum(w_) == 6:
        mx = [sum(v for (i, j), v in zip(cells, w_) if i == k) for k in range(3)]
        my = [sum(v for (i, j), v in zip(cells, w_) if j == k) for k in range(3)]
        if mx == my:
            assert all(v == 0 for (i, j), v in zip(cells, w_) if i < j)
for n in range(2, 12):
    yy = [k + 1 if k < n else 1 for k in range(1, n + 1)]
    assert sorted(yy) == list(range(1, n + 1)) and sum(k < v for k, v in zip(range(1, n + 1), yy)) == n - 1
# B2
b5 = binom(5)
pv = [1 - cdf(b5, k, left=True) for k in range(6)]
assert pv == [F(v, 32) for v in (32, 31, 26, 16, 6, 1)]
lp = law((pv[k], b5[k]) for k in range(6))
assert cdf(lp, F(1, 20)) == F(1, 32) and float(F(1, 32)) == 0.03125
assert cdf(lp, F(1, 5)) == F(6, 32) and float(F(6, 32)) == 0.1875
assert all(cdf(lp, F(i, 64)) <= F(i, 64) for i in range(65))
# B3
s, tt = sp.symbols("sigma t", positive=True)
expr = (s ** 2 + tt ** 2) / (a + tt) ** 2
assert sp.simplify(expr.subs(tt, s ** 2 / a) - s ** 2 / (s ** 2 + a ** 2)) == 0
assert sp.simplify(sp.diff(expr, tt) * (a + tt) ** 3 / 2 - (tt * a - s ** 2)) == 0
p1, p2 = s ** 2 / (s ** 2 + a ** 2), a ** 2 / (s ** 2 + a ** 2)
assert sp.simplify(p1 * a - p2 * s ** 2 / a) == 0 and sp.simplify(p1 * a ** 2 + p2 * s ** 4 / a ** 2 - s ** 2) == 0
for mu in (binom(5, F(1, 5)), {0: F(3, 5), 10: F(2, 5)}, {-3: F(1, 10), 0: F(2, 5), 4: H}):
    m0 = sum(k * q for k, q in mu.items())
    v0 = sum((k - m0) ** 2 * q for k, q in mu.items())
    assert (quant(mu, H) - m0) ** 2 <= v0
# B4：恒等式（区分的に積分）と最小性
for xx in [F(i, 4) for i in range(-8, 17)]:
    q, cc = F(0), F(3)
    mid = min(max(xx, q), cc)
    assert abs(xx - cc) - abs(xx - q) == (cc - mid) - (mid - q)
    cc = F(-3)
    mid = min(max(xx, cc), q)
    assert abs(xx - cc) - abs(xx - q) == (mid - cc) - (q - mid)
for mu in ({0: F(1, 4), 1: F(1, 4), 5: H}, binom(4), {0: H, 1: H}):
    q = quant(mu, H)
    L1 = lambda cc: sum(abs(v - cc) * pr for v, pr in mu.items())
    assert all(L1(F(i, 8)) >= L1(q) for i in range(-16, 60))
    assert all(L1(F(i, 8)) > L1(q) for i in range(-16, int(8 * q)))
assert all(H * cc + H * (1 - cc) == H for cc in us)
# B5
for al in (F(1, 3), F(1, 4), F(5, 7), F(3, 8)):
    ad = [bit(al, k) for k in range(1, 11)]
    A = EN = F(0)
    for w_ in range(2 ** 10):
        B_ = [(w_ >> (10 - k)) & 1 for k in range(1, 11)]
        N_ = next((k for k in range(1, 11) if B_[k - 1] != ad[k - 1]), None)
        if N_ is not None:
            EN += F(N_, 2 ** 10)
            if B_[N_ - 1] == 0:
                A += F(1, 2 ** 10)
                assert F(w_ + 1, 2 ** 10) <= al  # この区間の V はすべて alpha 未満
            else:
                assert F(w_, 2 ** 10) >= al
    assert A == sum(F(d, 2 ** k) for k, d in enumerate(ad, 1)) and 0 <= al - A < F(1, 2 ** 10)
    assert EN == sum(F(k, 2 ** k) for k in range(1, 11)) and 2 - EN == F(12, 2 ** 10)
# C1：W の分布関数 = Σ_k P(X=k) P(F(k-)+V p_k <= u)
clip = lambda v: min(max(v, F(0)), F(1))
for mu in (b5, b3, {0: F(1, 4), 1: F(1, 4), 5: H}):
    for u in us:
        assert sum(q * clip((u - cdf(mu, k, left=True)) / q) for k, q in mu.items()) == u
        k = quant(mu, u)
        assert cdf(mu, k, left=True) <= u <= cdf(mu, k)  # F^{-1}(W)=X
pr = [1 - clip((F(95, 100) - cdf(b5, k, left=True)) / b5[k]) for k in range(6)]
assert pr == [0, 0, 0, 0, F(12, 100), 1] and sum(b5[k] * pr[k] for k in range(6)) == F(5, 100)
assert float(F(26, 32)) == 0.8125 and float(F(31, 32)) == 0.96875 and F(1375, 15625) * 10 == F(88, 100)
# C2 (3)：8点の一様分布を半分ずつに分けると、桁の同時分布は 2^{-n}
part = {(): list(range(8))}
for _ in range(3):
    part = {aa + (e,): (v[len(v) // 2:] if e else v[:len(v) // 2]) for aa, v in part.items() for e in (0, 1)}
assert len(part) == 8 and all(len(v) == 1 for v in part.values())
# C3
Fa, Gb = 1 - sp.exp(-a * t), 1 - sp.exp(-b * t)
low = sp.integrate(sp.expand(Fa - Gb), (t, 0, sp.oo))
ind = sp.integrate(sp.expand(Fa * (1 - Gb) + Gb * (1 - Fa)), (t, 0, sp.oo))
assert sp.simplify(low - (1 / b - 1 / a)) == 0 and sp.simplify(ind - (1 / a + 1 / b - 2 / (a + b))) == 0
assert low.subs({a: 2, b: 1}) == sp.Rational(1, 2) and sp.nsimplify(ind.subs({a: 2, b: 1})) == sp.Rational(5, 6)
# 有限分布での (1)〜(3)：すべての結合（分母6）の最小値が ∫|F-G| で、分位点による組で達する
mx, my = {0: H, 2: H}, {0: F(1, 3), 1: F(1, 3), 3: F(1, 3)}
xs = [0, 1, 2, 3]
W1 = sum((xs[i + 1] - xs[i]) * abs(cdf(mx, xs[i]) - cdf(my, xs[i])) for i in range(3))
best = min(sum(F(n_, 6) * abs(u - v) for n_, (u, v) in zip((i, j, 3 - i - j, 2 - i, 2 - j, i + j - 1), product(mx, my)))
           for i in range(3) for j in range(3) if 1 <= i + j <= 3)
qc = sum(F(1, 6) * abs(quant(mx, F(2 * i + 1, 12)) - quant(my, F(2 * i + 1, 12))) for i in range(6))
assert W1 == best == qc

print("check_ch01: ok")
