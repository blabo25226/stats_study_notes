"""第4章「可測関数」の本文と解答に出る数値・有限の反例・恒等式を assert で確かめる。

使い方: python verify/check_ch04.py   （不一致があれば AssertionError で非0終了）

有限集合の部分集合を frozenset で表す。乱数は使わない。
有限集合か有限個の点でしか調べられないので、一般の可測性の主張（可算個の演算、単調族定理、
ドゥーブ・ディンキンの補題）の証明の代わりにはならない。非可測集合 V を使う反例は計算では確かめられない。
"""
from fractions import Fraction as F
from itertools import combinations, product
from math import cos, floor, inf, isqrt, pi, sqrt

fs = frozenset


def sigma(gens, full):
    full = fs(full)
    cur = {fs(g) for g in gens} | {fs(), full}
    while True:
        new = {full - a for a in cur} | {a | b for a in cur for b in cur}
        if new <= cur:
            return cur
        cur |= new


def atoms(fam, full):
    return {fs.intersection(*[a for a in fam if x in a]) for x in full}


def measurable(f, fam, full):
    """定義どおりに、値の部分集合すべての逆像を調べる"""
    vals = sorted({f(x) for x in full})
    return all(fs(x for x in full if f(x) in c) in fam
               for r in range(len(vals) + 1) for c in combinations(vals, r))


def levels_ok(f, fam, full):
    """{f<=a} だけを調べる（系「実数値関数の判定」）"""
    return all(fs(x for x in full if f(x) <= a) in fam for a in {f(x) for x in full})


# ---- 演習A1、例「分割で決まる場合」 ----
X5 = range(1, 6)
fam5 = sigma([{1, 2}, {2, 3}], X5)
assert atoms(fam5, X5) == {fs({1}), fs({2}), fs({3}), fs({4, 5})}
assert measurable(lambda x: min(x, 4), fam5, X5)
assert not measurable(lambda x: x, fam5, X5)
assert measurable(lambda x: (x - 4) * (x - 5), fam5, X5)
count = 0
for v in product(range(3), repeat=5):
    f = lambda x: v[x - 1]
    m = measurable(f, fam5, X5)
    assert m == levels_ok(f, fam5, X5) == (v[3] == v[4])
    count += m
assert count == 81

# ---- 演算と可測性：拡張実数の恒等式を格子点で調べる ----
grid = [-inf] + [F(k, 2) for k in range(-6, 7)] + [inf]
Q = [F(k, 8) for k in range(-200, 201)]  # 格子点の比較に足りる細かさの有理数


def mul(a, b):
    if a == 0 or b == 0:
        return F(0)
    return a * b


def undefined_sum(a, b):
    return {a, b} == {inf, -inf}


for a, b in product(grid, repeat=2):
    for c in [F(k, 4) for k in range(-13, 14)]:
        # 式(sum)：和が定まり f+g<c  <=>  ある有理数 q で f<q, g<c-q
        lhs = (not undefined_sum(a, b)) and a + b < c
        assert lhs == any(a < q and b < c - q for q in Q)
        if a >= 0 and b >= 0 and c >= 0:
            # 積：fg>c  <=>  ある有理数 q>0 で f>q, g>c/q（格子点の間に入る q を直接作る）
            rhs_q = []
            if b > 0 and a > 0:
                lo = F(0) if b == inf else F(c) / b
                hi = lo + 2 if a == inf else a
                if lo < hi:
                    rhs_q = [(lo + hi) / 2]
            rhs = any(q > 0 and a > q and b > F(c) / q for q in rhs_q + [q for q in Q if q > 0])
            assert (mul(a, b) > c) == rhs
    p = lambda t: max(t, F(0))
    n = lambda t: max(-t, F(0))
    parts = [mul(p(a), p(b)), mul(n(a), n(b)), mul(p(a), n(b)), mul(n(a), p(b))]
    assert sum(t != 0 for t in parts) <= 1
    assert parts[0] + parts[1] - (parts[2] + parts[3]) == mul(a, b)

# 1/n * n = 1 は 0*inf = 0 に近づかない
assert all(F(1, k) * k == 1 for k in range(1, 50)) and mul(F(0), inf) == 0


# ---- 単関数による近似 ----
def approx(y, k):
    """min(2^{-k} floor(2^k y), k)。y=inf なら k"""
    return F(k) if y == inf else min(F(floor(2 ** k * y), 2 ** k), F(k))


assert [approx(F(23, 10), k) for k in (1, 2, 3)] == [1, 2, F(9, 4)]
for y in [F(k, 97) for k in range(0, 600)] + [inf]:
    seq = [approx(y, k) for k in range(1, 12)]
    assert all(s <= t for s, t in zip(seq, seq[1:])) and all(s <= y for s in seq)
    if y != inf:
        assert all(0 <= y - approx(y, k) < F(1, 2 ** k) for k in range(1, 12) if y < k)
# 図：f(x)=x^2 の f_1、f_2 が値を変える点（図の座標と一致すること）
fig_f2 = [(0, .5, 0), (.5, .7071, .25), (.7071, .8660, .5), (.8660, 1, .75), (1, 1.1180, 1),
          (1.1180, 1.2247, 1.25), (1.2247, 1.3229, 1.5), (1.3229, 1.4142, 1.75), (1.4142, 1.62, 2)]
for k, (lo, hi, v) in enumerate(fig_f2):
    assert v == k / 4 and abs(lo - sqrt(k) / 2) < 1e-4
    assert approx(F(((lo + hi) / 2) ** 2), 2) == F(k, 4)
assert [approx(F(x) ** 2, 1) for x in (.6, .8, 1.3)] == [0, F(1, 2), 1]

# 演習A3：floor(2^n sqrt3) は整数の平方根で厳密に計算する
f3 = [min(F(isqrt(3 * 4 ** k), 2 ** k), F(k)) for k in (1, 2, 3)]
assert f3 == [1, F(3, 2), F(13, 8)]
assert 0.107 < sqrt(3) - 13 / 8 < 0.108
lens = [F((k + 1) ** 2 - k ** 2, 16) for k in range(4)]
assert lens == [F(1, 16), F(3, 16), F(5, 16), F(7, 16)]
low = sum(F(k, 4) * lens[k] for k in range(4))
assert low == F(17, 32) and F(2, 3) - low == F(13, 96) and F(13, 96) < F(1, 4)

# ---- 関数版の単調族定理の反例 ----
X4 = range(1, 5)
P4 = [fs({1, 2}), fs({2, 3})]
mu, nu = [F(1, 4)] * 4, [F(1, 2), F(0), F(1, 2), F(0)]
mean = lambda w, f: sum(w[x - 1] * f[x - 1] for x in X4)
for f in product(range(-2, 3), repeat=4):
    assert (mean(mu, f) == mean(nu, f)) == (f[0] - f[1] + f[2] - f[3] == 0)
ind = lambda A: tuple(int(x in A) for x in X4)
assert all(mean(mu, ind(A)) == mean(nu, ind(A)) for A in P4 + [fs(X4)])
assert fs({2}) in sigma(P4, X4) and mean(mu, ind({2})) != mean(nu, ind({2}))
assert fs({2}) in sigma([{1}], {1, 2})  # 1 を含まない H の例

# ---- ドゥーブ・ディンキン：小さい集合で (a)<=>(b) を総当たりで調べる ----
Y3 = range(3)
for famY in (sigma([{0}, {1}, {2}], Y3), sigma([{0}], Y3), {fs(), fs(Y3)}):
    gs = [g for g in product(range(2), repeat=3) if measurable(lambda y: g[y], famY, Y3)]
    for T in product(Y3, repeat=4):
        sT = {fs(x for x in X4 if T[x - 1] in B) for B in famY}
        for f in product(range(2), repeat=4):
            a = measurable(lambda x: f[x - 1], sT, X4)
            b = any(all(f[x - 1] == g[T[x - 1]] for x in X4) for g in gs)
            assert a == b

# 式(unique)：g1∘T=g2∘T が零集合を除いて成り立てば、像測度でも g1=g2 が零集合を除いて成り立つ
for T in product(Y3, repeat=3):
    for w in product((0, 1), repeat=3):  # 3点の重み。0 の点が零集合
        image_w = [sum(w[x] for x in range(3) if T[x] == y) for y in Y3]
        for g1, g2 in product(product(range(2), repeat=3), repeat=2):
            up = sum(w[x] for x in range(3) if g1[T[x]] != g2[T[x]])
            down = sum(image_w[y] for y in Y3 if g1[y] != g2[y])
            assert up == down

# 例題：さいころ2個
Om = list(product(range(1, 7), repeat=2))
Tsum = {w: sum(w) for w in Om}
assert len(set(Tsum.values())) == 11 and 2 ** 11 == 2048
func_of_T = lambda f: all(f(u) == f(w) for u in Om for w in Om if Tsum[u] == Tsum[w])
assert not func_of_T(max) and func_of_T(lambda w: (-1) ** sum(w))
assert not func_of_T(lambda w: (w[0] - w[1]) ** 2) and func_of_T(lambda w: sum(w) >= 10)
assert (max((1, 3)), max((2, 2))) == (3, 2) and ((1 - 3) ** 2, 0) == (4, 0)
assert all(abs(cos(pi * t) - (-1) ** t) < 1e-12 for t in range(2, 13))
law = {t: F(sum(v == t for v in Tsum.values()), 36) for t in range(2, 13)}
assert all(law[t] == F(6 - abs(t - 7), 36) for t in law)
dist = [sum(p for t, p in law.items() if abs(t - 7) == j) for j in range(6)]
assert dist == [F(k, 36) for k in (6, 10, 8, 6, 4, 2)] and sum(dist) == 1
assert [w for w in Om if sum(w) == 4] == [(1, 3), (2, 2), (3, 1)]
# 節の冒頭：T=x1+x2 は同じ 2 でも平方和は 2 と 4
assert 1 + 1 == 0 + 2 and 1 ** 2 + 1 ** 2 == 2 and 0 ** 2 + 2 ** 2 == 4

# ---- 演習A2(2)：{phi<=a}（phi(y)=1/y、phi(0)=0） ----
phi = lambda y: F(0) if y == 0 else 1 / F(y)
for y in [F(k, 6) for k in range(-40, 41)]:
    for a in [F(k, 5) for k in range(-15, 16)]:
        if a < 0:
            inset = 1 / a <= y < 0
        elif a == 0:
            inset = y <= 0
        else:
            inset = y <= 0 or y >= 1 / a
        assert (phi(y) <= a) == inset

# ---- 演習A4：像測度 2(sqrt b - sqrt a)。x^2 を細かい格子で数えて比べる ----
M = 200000
for a, b in [(0, F(1, 4)), (F(1, 9), F(4, 9)), (F(1, 4), 1), (0, 1)]:
    # 小区間 ((i-1)/M, i/M] の中点を代表にとる（端の誤差は区間の端4か所で各 1/M 以下）
    cnt = sum(a < F((2 * i - 1) ** 2, 4 * M * M) <= b for i in range(1, M + 1, 1)) * 2
    assert abs(cnt / M - 2 * (sqrt(b) - sqrt(a))) <= 4 / M

# ---- 演習B1(2) ----
famB = sigma([{1}], {1, 2, 3})
assert famB == {fs(), fs({1}), fs({2, 3}), fs({1, 2, 3})} and fs({2}) not in famB

# ---- 演習B3(1)：f_n = min(1, max(0, n(x-a))) は増加して 1_{x>a} に近づく ----
for x in [F(k, 50) for k in range(-100, 101)]:
    s = [min(F(1), max(F(0), k * x)) for k in range(1, 60)]
    assert all(u <= v for u, v in zip(s, s[1:])) and s[-1] == (1 if x > 0 else 0)

# ---- 演習B4：連続な分布（指数分布）では mu(F<=u)=u、2点の分布では 1/2 と 1 に質量 1/2 ----
from math import exp, log
for k in range(1, 20):
    u = k / 20
    s = -log(1 - u)  # {F<=u} = (-inf, s]
    assert abs((1 - exp(-s)) - u) < 1e-12
Fd = lambda x: F(0) if x < 0 else (F(1, 2) if x < 1 else F(1))
image = {}
for pt in (0, 1):
    image[Fd(pt)] = image.get(Fd(pt), 0) + F(1, 2)
assert image == {F(1, 2): F(1, 2), F(1): F(1, 2)}
# 解答の最後：X~N(m,1)、H0: m<=0 の上側検定。m=0 なら P(p<=0.05)=0.05、m=-1 なら一様分布から外れる
from statistics import NormalDist
Z = NormalDist()
size = lambda m: 1 - Z.cdf(Z.inv_cdf(0.95) - m)
assert abs(size(0) - 0.05) < 1e-12 and 0.0040 < size(-1) < 0.0042

# ---- 演習C1：theta を格子に限った場合に {theta_hat<=a}={M_a=M_1} と L(theta_hat)=M_1 を総当たりで調べる ----
for L in product(range(3), repeat=5):
    M1 = max(L)
    th = min(i for i in range(5) if L[i] == M1)
    assert L[th] == M1 and all((th <= a) == (max(L[:a + 1]) == M1) for a in range(5))

print("check_ch04: すべて一致")
