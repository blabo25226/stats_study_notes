"""ST1 第2章の本文・解答の有限の反例、恒等式、数値を確かめる。不一致なら非0で終わる。

厳密な分数計算を使う。連続分布の主張は、有限個の点や多項式の係数で確かめられる部分だけを扱う。
測度論の証明そのものは、この検算の対象ではない。
"""
import sys
from fractions import Fraction as F
from itertools import product
from math import comb

FAIL = []


def check(cond, name):
    if not cond:
        FAIL.append(name)
    print(("ok   " if cond else "NG   ") + name)


def bern(x, p):
    r = F(1)
    for xi in x:
        r *= p if xi else 1 - p
    return r


PS = [F(1, 5), F(1, 2), F(2, 3), F(9, 10)]
cube3 = list(product([0, 1], repeat=3))


def conditional(points, pmf, stat, theta):
    """各点の、統計量の値を与えたときの条件付き確率。"""
    mass = {}
    for x in points:
        mass[stat(x)] = mass.get(stat(x), 0) + pmf(x, theta)
    return {x: pmf(x, theta) / mass[stat(x)] for x in points if mass[stat(x)] > 0}


def is_sufficient(points, pmf, stat, thetas):
    seen = {}
    for t in thetas:
        for x, v in conditional(points, pmf, stat, t).items():
            if seen.setdefault(x, v) != v:
                return False
    return True


# 図2.1：硬貨3回
c = conditional(cube3, bern, sum, F(1, 5))
check(all(c[x] == F(1, comb(3, sum(x))) for x in cube3), "硬貨3回の条件付き確率")
check(is_sufficient(cube3, bern, sum, PS), "硬貨の表の回数は十分")
check(not is_sufficient(cube3, bern, lambda x: x[0], PS), "例: X1 は十分でない")


# 演習 A1（幾何分布）
def geo(x, p):
    return p * p * (1 - p) ** (x[0] + x[1])


for p in PS:
    c = conditional([(i, j) for i in range(8) for j in range(8) if i + j < 8], geo, sum, p)
    check(all(v == F(1, x[0] + x[1] + 1) for x, v in c.items()), f"A1(1) p={p}")
    s2 = geo((2, 0), p) / (geo((2, 0), p) + geo((0, 1), p))
    check(s2 == (1 - p) / (2 - p), f"A1(2) p={p}")

# 演習 A5
for p in [F(1, 2), F(1, 3)]:
    n = 3
    pts = list(product([0, 1], repeat=n))
    delta = {x: int(x[0] == 1 and x[1] == 0) for x in pts}
    eta = {x: F(sum(x) * (n - sum(x)), n * (n - 1)) for x in pts}
    c = conditional(pts, bern, sum, p)
    check(all(eta[x] == sum(c[y] * delta[y] for y in pts if sum(y) == sum(x)) for x in pts), f"A5 eta p={p}")

    def var(f):
        m = sum(bern(x, p) * f[x] for x in pts)
        return sum(bern(x, p) * (f[x] - m) ** 2 for x in pts), m

    vd, md = var(delta)
    ve, me = var(eta)
    check(md == me == p * (1 - p), f"A5 不偏 p={p}")
    check(vd == ve + sum(bern(x, p) * (delta[x] - eta[x]) ** 2 for x in pts), f"A5 分解 p={p}")
    if p == F(1, 2):
        check(vd == F(3, 16) and ve == F(1, 48), "A5 分散 3/16, 1/48")


# 演習 B4（マルコフ連鎖）
def mk(x, q):
    r = F(1, 2)
    for a, b in zip(x, x[1:]):
        r *= q if a == b else 1 - q
    return r


def changes(x):
    return sum(a != b for a, b in zip(x, x[1:]))


for n in (3, 4, 5):
    pts = list(product([0, 1], repeat=n))
    check(is_sufficient(pts, mk, changes, PS), f"B4 変化の回数は十分 n={n}")
    for x in pts:
        for y in pts:
            same = len({mk(x, q) / mk(y, q) for q in PS}) == 1
            assert same == (changes(x) == changes(y))
check(True, "B4 比の一定と変化の回数が同値 (n=3,4,5)")
for q in PS:
    c = conditional(cube3, mk, sum, q)
    check(c[(0, 1, 0)] == (1 - q) / (1 + q), f"B4(2) q={q}")


# 演習 C1：有限の標本空間で、比の同値類が十分かつ最小（台が共通でない例）
table = {0: [F(1, 2), F(1, 2), 0, 0, 0],
         1: [F(1, 4), F(1, 4), F(1, 4), F(1, 4), 0],
         2: [F(1, 6), F(1, 6), F(1, 2), F(1, 6), 0]}
pts = list(range(5))


def pm(x, t):
    return table[t][x]


def equivalent(x, y):
    nz = [t for t in table if table[t][y] != 0]
    if not nz:
        return False
    cst = table[nz[0]][x] / table[nz[0]][y]
    return cst > 0 and all(table[t][x] == cst * table[t][y] for t in table)


plus = [x for x in pts if any(table[t][x] for t in table)]


def cls(x):
    return min(y for y in plus if equivalent(x, y)) if x in plus else -1


check(is_sufficient(pts, pm, cls, list(table)), "C1 同値類の番号は十分")
check(len({cls(x) for x in plus}) == 3, "C1 同値類は {0,1},{2},{3}")


# すべての分割を調べて、十分な分割はどれも同値類の分割より細かいことを確かめる
def partitions(items):
    if not items:
        yield []
        return
    head, rest = items[0], items[1:]
    for part in partitions(rest):
        for i in range(len(part)):
            yield part[:i] + [[head] + part[i]] + part[i + 1:]
        yield [[head]] + part


ok = True
for part in partitions(plus):
    lab = {x: i for i, b in enumerate(part) for x in b}
    lab[4] = -1
    if is_sufficient(pts, pm, lambda x: lab[x], list(table)):
        ok &= all(cls(x) == cls(y) for x in plus for y in plus if lab[x] == lab[y])
check(ok, "C1 最小性（全分割の総当たり）")


# 演習 C2(2)：eta=(theta, 2 theta) では T は最小でない
def c2(x, th):  # th は e^theta にあたる正の有理数
    pts_ = [(0, 0), (2, 0), (0, 1)]
    w = {t: th ** (t[0] + 2 * t[1]) for t in pts_}
    return w[x] / sum(w.values())


pts_ = [(0, 0), (2, 0), (0, 1)]
TH = [F(1, 2), F(2), F(3)]
check(is_sufficient(pts_, c2, lambda t: t[0] + 2 * t[1], TH), "C2(2) T1+2T2 は十分")
check(all(c2((2, 0), t) == c2((0, 1), t) for t in TH), "C2(2) 比が1")


# 演習 C2(3)：N(theta, theta^2)
def eta(th):
    return (F(1, th), F(-1, 2 * th * th))


d1 = [a - b for a, b in zip(eta(2), eta(1))]
d2 = [a - b for a, b in zip(eta(3), eta(1))]
check(d1 == [F(-1, 2), F(3, 8)] and d2 == [F(-2, 3), F(4, 9)], "C2(3) 差のベクトル")
check(d1[0] * d2[1] - d1[1] * d2[0] == F(1, 36), "C2(3) 行列式 1/36")


# 例 t分布：多項式 prod((x_i - theta)^2 + nu) の係数
def poly(xs, nu):
    co = [F(1)]
    for x in xs:
        fac = [x * x + nu, -2 * x, F(1)]
        new = [F(0)] * (len(co) + 2)
        for i, a in enumerate(co):
            for j, b in enumerate(fac):
                new[i + j] += a * b
        co = new
    return co


grid = [F(v, 2) for v in range(-4, 5)]
ok = True
for nu in (F(1), F(5)):
    seen = {}
    for xs in product(grid, repeat=3):
        key = tuple(poly(xs, nu))
        ok &= seen.setdefault(key, tuple(sorted(xs))) == tuple(sorted(xs))
        ok &= key[-1] == 1
check(ok, "t分布の多項式は順序統計量を決める（格子点で確認）")


# 演習 B2：ラプラス。格子点の上で、差が定数なら順序統計量が一致
def lap_diff_const(x, y):
    knots = sorted(set(x) | set(y))
    pts_ = [knots[0] - 1] + knots + [knots[-1] + 1]
    mids = [(a + b) / 2 for a, b in zip(pts_, pts_[1:])]
    vals = {sum(abs(a - t) for a in x) - sum(abs(a - t) for a in y) for t in pts_ + mids}
    return len(vals) == 1


small = [F(v) for v in range(4)]
ok = all(lap_diff_const(x, y) == (sorted(x) == sorted(y))
         for x in product(small, repeat=3) for y in product(small, repeat=3))
check(ok, "B2 ラプラスの比の条件")


# 一様分布の例と演習 B3：有理点の集合が両端を決める
def support_set(lo, hi, grid_):
    return frozenset(q for q in grid_ if lo < q < hi)


qs = [F(k, 40) for k in range(-200, 401)]
data = [F(v, 10) for v in range(0, 8)]
ok = True
seen = {}
for x in product(data, repeat=3):
    s = support_set(max(x) - F(1, 2), min(x) + F(1, 2), qs)
    ok &= bool(s) == (max(x) - min(x) < 1)
    ok &= seen.setdefault(s, (min(x), max(x))) == (min(x), max(x))
check(ok, "U(theta±1/2): 台の有理点が最小値と最大値を決める")
data = [F(v, 10) for v in range(10, 26, 3)]
seen, ok = {}, True
for x in product(data, repeat=3):
    s = support_set(max(x) / 2, min(x), qs)
    if max(x) < 2 * min(x):
        ok &= seen.setdefault(s, (min(x), max(x))) == (min(x), max(x))
check(ok, "B3 U(theta,2theta): 台の有理点が最小値と最大値を決める")


# 反例：密度の版。p_theta(x) = 1 + 1{x=theta}
def pv(x, th):
    return 2 if x == th else 1


x, y = F(1, 3), F(2, 3)
check(len({F(pv(x, th), pv(y, th)) for th in (x, y)}) == 2, "版の反例: 全thetaなら比は定数でない")
check({F(pv(x, th), pv(y, th)) for th in (F(1, 7), F(5, 7))} == {1}, "版の反例: x,y を含まない可算部分では比は1")

# 演習 B1：(d, v) が違えば比は beta に依存する（対数微分 (d-d')/beta - (v-v')）
ok = True
for d, v, d2_, v2 in product(range(3), range(1, 4), range(3), range(1, 4)):
    vals = {F(d - d2_) / b - (v - v2) for b in (F(1), F(2), F(3))}
    ok &= (vals == {0}) == (d == d2_ and v == v2)
check(ok, "B1 比の条件は (D,V) の一致と同値")

# 定理2.7の離散の場合の注記：r_theta(x) = P_theta(T=t)/lambda(T=t)（lambda({x})>0）
w = {0: F(1, 2), 1: F(1, 4), 2: F(1, 4)}
lam = {x: sum(w[t] * table[t][x] for t in table) for x in pts}
ok = all(table[t][x] / lam[x]
         == sum(table[t][y] for y in plus if cls(y) == cls(x)) / sum(lam[y] for y in plus if cls(y) == cls(x))
         for t in table for x in plus)
check(ok, "定理2.7の離散の場合の r_theta")

# 演習 B4：q=1/2 では独立なベルヌーイ(1/2)
check(all(mk(x, F(1, 2)) == F(1, 8) for x in cube3), "B4 q=1/2 は独立")

if FAIL:
    print("FAILED:", FAIL)
    sys.exit(1)
print("all passed")
