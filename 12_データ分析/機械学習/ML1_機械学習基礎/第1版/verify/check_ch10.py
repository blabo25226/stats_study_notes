"""第10章（決定木・バギング・ランダムフォレスト）の本文と解答の数値、有限の反例、恒等式の検算。

本文の式を写すのではなく、総当たり（全分割、全ブートストラップ標本、全ての部分木）で同じ値を出す。
不一致があれば非0で終了する。乱数は恒等式の点検にだけ使い、シードを固定する。
scikit-learn が入っていれば、費用複雑度の経路の比較にだけ使う。
"""
import itertools
import math
import sys
from collections import Counter
from fractions import Fraction as F

import numpy as np

FAILS = []


def chk(name, ok):
    if not ok:
        FAILS.append(name)
    print(("ok  " if ok else "NG  ") + name)


def mean(v):
    return F(sum(v), len(v))


def S(v):
    m = mean(v)
    return sum((a - m) ** 2 for a in v)


def splits(pts):
    xs = sorted({p[0] for p in pts})
    for a, b in zip(xs, xs[1:]):
        t = F(a + b, 2)
        yield t, [y for x, y in pts if x <= t], [y for x, y in pts if x > t]


def gains(pts):
    ys = [y for _, y in pts]
    return {t: S(ys) - S(L) - S(R) for t, L, R in splits(pts)}


# ---- 6点の例 ----
pts = list(zip(range(1, 7), (5, 1, 2, 6, 8, 8)))
ys = [y for _, y in pts]
chk("6pt S=44", S(ys) == 44)
g = gains(pts)
chk("6pt gains", [g[F(k, 2)] for k in (3, 5, 7, 9, 11)] == [0, 12, F(98, 3), 27, F(54, 5)])
chk("gain formula = direct", all(F(len(L) * len(R), 6) * (mean(L) - mean(R)) ** 2 == g[t] for t, L, R in splits(pts)))
alt = list(zip(range(1, 7), (5, 1, 2, 2, 8, 8)))
ga = gains(alt)
t_alt = max(ga, key=ga.get)
chk("y4=2: best split 4.5, means 2.5 and 8", t_alt == F(9, 2) and mean([5, 1, 2, 2]) == F(5, 2))


def build(p):
    v = [y for _, y in p]
    if len({x for x, _ in p}) < 2 or S(v) == 0:
        return (S(v), None)
    gs = gains(p)
    t = max(sorted(gs), key=lambda k: gs[k])
    return (S(v), (t, build([q for q in p if q[0] <= t]), build([q for q in p if q[0] > t])))


def subtrees(node):
    yield 1, node[0]
    if node[1]:
        for a in subtrees(node[1][1]):
            for b in subtrees(node[1][2]):
                yield a[0] + b[0], a[1] + b[1]


best = {}
for leaves, err in subtrees(build(pts)):
    best[leaves] = min(err, best.get(leaves, err))
chk("pruning errors", [best[k] for k in range(1, 6)] == [44, F(34, 3), F(19, 6), F(1, 2), 0])
chk("pruning thresholds", [best[k] - best[k + 1] for k in range(1, 5)] == [F(98, 3), F(49, 6), F(8, 3), F(1, 2)])
chk("pruning inner gains", S([5, 1, 2]) - S([5]) - S([1, 2]) == F(49, 6) and S([6, 8, 8]) - S([6]) - S([8, 8]) == F(8, 3))
for alpha, want in [(F(1, 4), 5), (1, 4), (5, 3), (20, 2), (40, 1)]:
    chk(f"alpha={alpha} leaves", min(best, key=lambda k: best[k] + alpha * k) == want)
try:
    from sklearn.tree import DecisionTreeRegressor

    X6 = np.arange(1, 7).reshape(-1, 1)
    path = DecisionTreeRegressor(random_state=0).cost_complexity_pruning_path(X6, np.array(ys, float))
    chk("sklearn ccp_alpha = alpha/n", np.allclose(path.ccp_alphas, [0, 1 / 12, 4 / 9, 49 / 36, 49 / 9])
        and np.allclose(path.impurities * 6, [float(best[k]) for k in (5, 4, 3, 2, 1)]))
except ImportError:
    print("skip: scikit-learn がない")

# ---- 定理の恒等式と反例 ----
rng = np.random.default_rng(10)
ok = True
for _ in range(2000):
    n = int(rng.integers(2, 9))
    v = rng.standard_normal(n)
    mask = np.zeros(n, bool)
    mask[rng.choice(n, int(rng.integers(1, n)), replace=False)] = True
    L, R = v[mask], v[~mask]
    s = lambda a: ((a - a.mean()) ** 2).sum()
    d = s(v) - s(L) - s(R)
    c = rng.standard_normal()
    ok &= abs(d - len(L) * len(R) / n * (L.mean() - R.mean()) ** 2) < 1e-9
    ok &= abs(((v - c) ** 2).sum() - s(v) - n * (v.mean() - c) ** 2) < 1e-9
chk("leaf theorem identities (random)", ok)
lhs = S([0, 2]) - S([0, 2]) - S([2])
chk("overlap counterexample 0 vs 2/3", lhs == 0 and F(2 * 1, 3) * (mean([0, 2]) - 2) ** 2 == F(2, 3))
chk("abs loss: mean 4, median 3", sum(abs(y - 1) for y in (0, 0, 3)) == 4 and sum(abs(y) for y in (0, 0, 3)) == 3)


def nphi_gini(node):
    n = sum(node)
    return n * sum(F(a, n) * (1 - F(a, n)) for a in node)


def miss(node):
    return sum(node) - max(node)


P, L, R = (70, 20), (40, 0), (30, 20)
chk("miss counterexample", miss(P) == 20 and miss(L) + miss(R) == 20)
chk("gini 280/9 -> 24", nphi_gini(P) == F(280, 9) and nphi_gini(L) + nphi_gini(R) == 24 and F(280, 9) - 24 == F(64, 9))
phi = lambda p: sum(x * x for x in p)
chk("convex phi increases 1 -> 2", 2 * phi((F(1, 2), F(1, 2))) == 1 and phi((1, 0)) + phi((0, 1)) == 2)
ok = True
ent = lambda p: -sum(x * math.log(x) for x in p if x > 0)
for _ in range(3000):
    a, b = rng.dirichlet([1, 1, 1]), rng.dirichlet([1, 1, 1])
    lam = rng.random()
    m = lam * a + (1 - lam) * b
    gini = lambda p: 1 - (p ** 2).sum()
    ok &= abs(gini(m) - lam * gini(a) - (1 - lam) * gini(b) - lam * (1 - lam) * ((a - b) ** 2).sum()) < 1e-10
    ok &= ent(m) >= lam * ent(a) + (1 - lam) * ent(b) - 1e-12
chk("gini identity, entropy concave", ok)
counts = np.array([5, 3, 2])
phat = counts / 10
ll = lambda th: (counts * np.log(th)).sum()
chk("multinomial MLE = proportions", all(ll(rng.dirichlet([1, 1, 1])) <= ll(phat) for _ in range(5000))
    and abs(ll(phat) + 10 * ent(phat)) < 1e-12)
chk("two class: n*gini = 2 S", all(nphi_gini((a, n - a)) == 2 * S([1] * a + [0] * (n - a))
                                   for n in range(1, 8) for a in range(n + 1)))

# ---- 排他的論理和の8点 ----
rows = [(0, 0, 0, 0), (0, 1, 0, 1), (1, 0, 0, 1), (1, 1, 0, 0), (0, 0, 0, 0), (0, 1, 1, 1), (1, 0, 1, 1), (1, 1, 0, 0)]
chk("xor table: y = x1 xor x2", all(r[3] == r[0] ^ r[1] for r in rows))


def bgain(rs, j):
    L = [r[3] for r in rs if r[j] == 0]
    R = [r[3] for r in rs if r[j] == 1]
    return S([r[3] for r in rs]) - S(L) - S(R) if L and R else None


chk("root gains 0,0,2/3", [bgain(rows, j) for j in range(3)] == [0, 0, F(2, 3)])
left = [r for r in rows if r[2] == 0]
chk("x3=0: 6 points, gains 0 and S=4/3", len(left) == 6 and bgain(left, 0) == 0 and bgain(left, 1) == 0
    and S([r[3] for r in left]) == F(4, 3) and S([r[3] for r in rows if r[2] == 1]) == 0)
chk("x1 then x2 gives 0", all(S([r[3] for r in rows if r[0] == a and r[1] == b]) == 0 for a in (0, 1) for b in (0, 1)))

# ---- 相関のある平均 ----
ok = True
for B in (2, 3, 5, 8):
    J = np.ones((B, B)) / B
    for rho in (-1 / (B - 1), -0.5 / (B - 1), 0.0, 0.3, 1.0):
        A = np.sqrt(max(1 - rho, 0)) * (np.eye(B) - J) + np.sqrt(max(1 + (B - 1) * rho, 0)) * J
        C = 4 * A @ A.T
        ok &= np.allclose(C, 4 * ((1 - rho) * np.eye(B) + rho * np.ones((B, B))))
        ok &= abs(C.sum() / B ** 2 - (rho * 4 + (1 - rho) * 4 / B)) < 1e-10
chk("equicorrelated construction and variance", ok)
w = np.array([2 / 3, 1 / 3])
chk("(H3) counterexample 5/9", abs(w @ w - 5 / 9) < 1e-12)

# ---- バギング：全列挙で定理10-bag と系 ----
th, n = F(3, 10), 2
boots = list(itertools.product(range(n), repeat=n))


def bern(d):
    return math.prod(th if a else 1 - th for a in d)


datasets = list(itertools.product((0, 1), repeat=n))
G = {d: mean([mean([d[i] for i in I]) for I in boots]) for d in datasets}
CV = {d: mean([mean([d[i] for i in I]) ** 2 for I in boots]) - G[d] ** 2 for d in datasets}
EG = sum(bern(d) * G[d] for d in datasets)
VG = sum(bern(d) * (G[d] - EG) ** 2 for d in datasets)
EV = sum(bern(d) * CV[d] for d in datasets)
for B in (1, 2, 3):
    m2 = sum(bern(d) * mean([mean([mean([d[i] for i in I]) for I in Is]) ** 2
                             for Is in itertools.product(boots, repeat=B)]) for d in datasets)
    chk(f"Var f_B = Var G + E Var/B (B={B})", m2 - EG ** 2 == VG + EV / B)
chk("rho = n/(2n-1)", VG / (VG + EV) == F(n, 2 * n - 1))


# C1 を大きさ3の標本と3点の分布で総当たり
def c1_check():
    vals, probs = (0, 1, 4), (F(1, 2), F(1, 3), F(1, 6))
    n = 3
    mu = sum(v * p for v, p in zip(vals, probs))
    s2 = sum((v - mu) ** 2 * p for v, p in zip(vals, probs))
    ds = [(tuple(vals[i] for i in idx), math.prod(probs[i] for i in idx))
          for idx in itertools.product(range(3), repeat=n)]
    ok = True
    for draws, rho in [(list(itertools.product(range(n), repeat=n)), F(n, 2 * n - 1)),
                       (list(itertools.combinations(range(n), 2)), F(2, n))]:
        fs = {d: [mean([d[i] for i in I]) for I in draws] for d, _ in ds}
        var = sum(p * mean([f * f for f in fs[d]]) for d, p in ds) - mu ** 2
        cov = sum(p * mean(fs[d]) ** 2 for d, p in ds) - mu ** 2
        ok &= cov == s2 / n and cov / var == rho
        if len(draws[0]) == n:
            ok &= var == (2 * n - 1) * s2 / n ** 2
            ok &= all(mean([f * f for f in fs[d]]) - mean(fs[d]) ** 2 == S(list(d)) / n ** 2 for d, _ in ds)
        else:
            m = 2
            ok &= var == s2 / m
    return ok


chk("C1: bootstrap and subsample formulas", c1_check())

# ---- 最大値の反例 ----
theta = F(95, 100)
single = ideal = bag = F(0)
pm = {d: math.prod(theta if a else 1 - theta for a in d) for d in itertools.product((0, 1), repeat=2)}
Eg = sum(p * max(d) for d, p in pm.items())
for d, p in pm.items():
    boot = mean([max(d[i] for i in I) for I in boots])
    single += p * (max(d) - theta) ** 2
    bag += p * (boot - theta) ** 2
    ideal += p * (Eg - theta) ** 2
print("   max example:", float(single), float(bag), float(ideal))
chk("max example values", [single, bag, ideal] == [F(475, 100000), F(83125, 10 ** 7), F(225625, 10 ** 8)])

# ---- 多数決 ----
ok = True
for eta in [F(i, 10) for i in range(11)]:
    for p in [F(i, 10) for i in range(11)]:
        if p == F(1, 2):
            continue
        one = eta * (1 - p) + (1 - eta) * p
        maj = (1 - eta) if p > F(1, 2) else eta
        ok &= maj - one == ((1 - 2 * eta) * (1 - p) if p > F(1, 2) else (2 * eta - 1) * p)
chk("majority difference formula", ok)
loss = lambda y, a: int(abs(y - a) >= 0.5)
chk("(H2) counterexample 0.6 vs 1", 0.4 * loss(1, 1) + 0.6 * loss(1, 0) == 0.6 and loss(1, 0.4) == 1
    and all(loss(y, a) == int(y != a) for y in (0, 1) for a in (0, 1)))


# ---- 切り株のバギング（6^6 通り） ----
def stump(sample):
    gs = gains(sample)
    if not gs:
        return lambda x, m=mean([y for _, y in sample]): m
    t = max(sorted(gs), key=lambda k: gs[k])
    a, b = mean([y for x, y in sample if x <= t]), mean([y for x, y in sample if x > t])
    return lambda x: a if x <= t else b


cnt = Counter(tuple(sorted(c)) for c in itertools.product(range(6), repeat=6))
grid = [F(k, 4) for k in (3, 7, 9, 11, 13, 15, 17, 19, 21, 23)]
tot = [F(0)] * len(grid)
for key, m in cnt.items():
    f = stump([pts[i] for i in key])
    for k, x in enumerate(grid):
        tot[k] += m * f(x)
vals = [round(float(v / 6 ** 6), 3) for v in tot]
print("   bagged stump:", vals)
chk("figure values", vals == [2.792, 2.733, 2.727, 2.730, 3.586, 5.770, 6.793, 7.245, 7.277, 7.277])
s1 = stump(pts)
chk("single stump 8/3, 22/3", s1(1) == F(8, 3) and s1(6) == F(22, 3))

# ---- OOB の確率 ----
pi = [F(n - 1, n) ** n for n in range(1, 200)]
chk("pi_n strictly increasing below e^-1", all(a < b for a, b in zip(pi, pi[1:])) and float(pi[-1]) < math.exp(-1))
chk("pi values", pi[1] == F(1, 4) and round(float(pi[9]), 3) == 0.349 and round(float(pi[99]), 3) == 0.366)
for n in (2, 3, 4):
    seqs = list(itertools.product(range(n), repeat=n))
    out = [s for s in seqs if 0 not in s]
    chk(f"OOB: conditional draws uniform on the rest (n={n})",
        F(len(out), len(seqs)) == F(n - 1, n) ** n and sorted(out) == sorted(itertools.product(range(1, n), repeat=n)))
B, n = 25, 100
q = (1 - 1 / n) ** n
pk = [math.comb(B, k) * q ** k * (1 - q) ** (B - k) for k in range(B + 1)]
Einv = sum(pk[k] / k for k in range(1, B + 1)) / (1 - pk[0])
chk("E[1/K|K>=1]=0.119, 1/EK=0.109", round(Einv, 3) == 0.119 and round(1 / (B * q), 3) == 0.109)

# 学習点の残差（4点を全列挙、木は分けきり）
data = [(1, 3), (2, 7), (4, 2), (7, 9)]


def full_tree(sample):
    if len({x for x, _ in sample}) == 1:
        v = mean([y for _, y in sample])
        return lambda x: v
    gs = gains(sample)
    t = max(sorted(gs), key=lambda k: gs[k])
    a = full_tree([p for p in sample if p[0] <= t])
    b = full_tree([p for p in sample if p[0] > t])
    return lambda x: a(x) if x <= t else b(x)


seqs = list(itertools.product(range(4), repeat=4))
trees = [full_tree([data[i] for i in s]) for s in seqs]
ok = True
for i, (x, y) in enumerate(data):
    Gx = mean([f(x) for f in trees])
    ci = mean([f(x) for f, s in zip(trees, seqs) if i not in s])
    ok &= y - Gx == F(3, 4) ** 4 * (y - ci)
chk("training residual = pi_n (y - c)", ok)


# ---- 効果のない分割 ----
def two_gains(y):
    a, b, c = y
    return [F(2, 3) * (a - F(b + c, 2)) ** 2, F(2, 3) * (F(a + b, 2) - c) ** 2]


cases = list(itertools.product((-1, 1), repeat=3))
chk("fixed split E=1", all(mean([two_gains(y)[k] for y in cases]) == 1 for k in (0, 1)))
chk("chosen split E=1.5", mean([max(two_gains(y)) for y in cases]) == F(3, 2))

# ---- 置換重要度 ----
for c in (-1, 0, 2, 10):
    imp = mean([(z - (z2 + c * (z2 - z))) ** 2 for z in (-1, 1) for z2 in (-1, 1)])
    chk(f"permutation importance c={c}", imp == 2 * (1 + c) ** 2)
chk("c=10 gives 242", 2 * 11 ** 2 == 242)

# ---- 演習 ----
a1 = list(zip(range(1, 6), (1, 3, 2, 8, 9)))
g1 = gains(a1)
chk("A1", S([y for _, y in a1]) == F(266, 5) and [g1[F(k, 2)] for k in (3, 5, 7, 9)]
    == [F(81, 5), F(338, 15), F(507, 10), F(121, 5)] and S([1, 3, 2]) == 2 and S([8, 9]) == F(1, 2))
P, s1c, s2c = (60, 40), [(54, 16), (6, 24)], [(38, 0), (22, 40)]
chk("A2 split sums", all(tuple(map(sum, zip(*s))) == P for s in (s1c, s2c)))
chk("A2 misclassification 18, 18", all(miss(P) - sum(map(miss, s)) == 18 for s in (s1c, s2c)))
chk("A2 gini 96/7, 608/31", [nphi_gini(P) - sum(map(nphi_gini, s)) for s in (s1c, s2c)] == [F(96, 7), F(608, 31)])
v3 = lambda B: 4 * (F(1, 4) + F(3, 4) / B)
chk("A3", [v3(B) for B in (1, 4, 16)] == [4, F(7, 4), F(19, 16)]
    and min(B for B in range(1, 100) if v3(B) <= F(11, 10)) == 30)
med = [sorted(s)[1] for s in itertools.product((0, 1, 5), repeat=3)]
m1, m2 = mean(med), mean([m * m for m in med])
chk("B1", Counter(med) == {0: 7, 1: 13, 5: 7} and m1 == F(16, 9) and m2 - m1 ** 2 == F(308, 81)
    and (m2 - m1 ** 2) / 10 == F(154, 405))
for p, want in [(F(7, 10), (F(38, 100), F(3296, 10000), F(1, 5))), (F(4, 10), (F(56, 100), F(5888, 10000), F(4, 5)))]:
    eta = F(8, 10)
    err = [F(0), F(0)]
    for k, B in enumerate((1, 3)):
        for c in itertools.product((0, 1), repeat=B):
            pr = math.prod(p if a else 1 - p for a in c)
            vote = int(2 * sum(c) > B)
            err[k] += pr * ((1 - eta) if vote else eta)
    chk(f"B2 p={p}", (err[0], err[1], (1 - eta) if p > F(1, 2) else eta) == want)
pi5 = F(4, 5) ** 5
chk("B3", pi5 == F(1024, 3125) and float(10 * pi5) == 3.2768 and abs(float((1 - pi5) ** 10) - 0.0189) < 5e-5)
both = [s for s in itertools.product(range(5), repeat=5) if 0 not in s and 1 not in s]
chk("B3 joint", F(len(both), 5 ** 5) == F(3, 5) ** 5 and F(3, 5) ** 5 < pi5 ** 2)


def chosen(errs, alpha):
    return min(range(1, 5), key=lambda k: errs[k - 1] + alpha * k)


chk("B4 (2)", [chosen((30, 12, 7, 5), a) for a in (1, 3, 10, 20)] == [4, 3, 2, 1])
chk("B4 (3) 3 leaves never", all(chosen((30, 12, 11, 5), F(a, 8)) != 3 for a in range(0, 400))
    and 12 + 2 * F(7, 2) == 5 + 4 * F(7, 2))

print("FAILS:", FAILS)
sys.exit(1 if FAILS else 0)
