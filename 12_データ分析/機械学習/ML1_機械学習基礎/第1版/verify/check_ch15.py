"""第15章の数値・反例・恒等式の検算。本文の式を、正規方程式の直接の解法、並べ方の総当たり、
公理を連立1次方程式にした解、数値積分、乱数など別の方法で確かめる。不一致なら非0で終わる。"""
import itertools
import pathlib
import sys
from fractions import Fraction as F
from math import factorial

import numpy as np
import sympy as sp
from scipy.integrate import quad, dblquad

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import sim_ch15 as sim  # noqa: E402

rng = np.random.default_rng(15)


def close(a, b, tol=1e-9):
    assert np.all(np.abs(np.asarray(a, float) - np.asarray(b, float)) <= tol), (a, b)


def subsets(it):
    it = list(it)
    for r in range(len(it) + 1):
        yield from (frozenset(c) for c in itertools.combinations(it, r))


def shap(v, p):
    """式 (15.shapley)。v は frozenset -> 値。"""
    N = range(p)
    return [sum(F(factorial(len(S)) * factorial(p - len(S) - 1), factorial(p)) * (v[S | {j}] - v[S])
                for S in subsets(set(N) - {j})) for j in N]


def shap_perm(v, p):
    phi = [F(0)] * p
    for perm in itertools.permutations(range(p)):
        S = frozenset()
        for j in perm:
            phi[j] += v[S | {j}] - v[S]
            S = S | {j}
    return [x / factorial(p) for x in phi]


def moebius(v, p):
    return {T: sum((-1) ** (len(T) - len(R)) * v[R] for R in subsets(T)) for T in subsets(range(p))}


# ---------- 冒頭の例：正規方程式を直接解く ----------
S = sp.Matrix([[1, 1], [1, sp.Rational(9, 4)]])          # (X1, Z) の共分散
c = sp.Matrix([1, 2])                                    # Cov((X1,Z), Y)
b = S.solve(c)
assert b == sp.Matrix([sp.Rational(1, 5), sp.Rational(4, 5)])
assert 2 - (c.T * b)[0] == sp.Rational(1, 5)             # MSE, Var Y = 2
assert 2 - 1 == 1 and sp.sqrt(sp.Rational(9, 4)) * sp.Rational(4, 5) == sp.Rational(6, 5)

# ---------- 部分従属と ALE ----------
for cc in [-1.0, 0.0, 3.0]:
    f = lambda x1, x2: x1 + cc * (x1 - x2) ** 2
    for x1 in [0.0, 0.3, 0.8]:
        close(quad(lambda t: f(x1, t), 0, 1)[0], x1 + cc * (x1 ** 2 - x1 + 1 / 3))
    h = 1e-6
    for z in [0.2, 0.7]:
        close((f(z + h, z) - f(z - h, z)) / (2 * h), 1.0, 1e-6)
    g = lambda x1, x2: x1 + cc * (x1 - x2)
    close((g(0.4 + h, 0.4) - g(0.4 - h, 0.4)) / (2 * h), 1 + cc, 1e-6)
    close(g(0.4, 0.4), 0.4)

# ---------- シャープレイ値：総当たり、メビウス、公理の連立方程式 ----------
for p in [2, 3, 4]:
    v = {S: F(int(rng.integers(-9, 10))) for S in subsets(range(p))}
    a = shap(v, p)
    assert a == shap_perm(v, p)
    cT = moebius(v, p)
    for S in subsets(range(p)):
        assert sum(cT[T] for T in subsets(S)) == v[S]
    assert a == [sum(cT[T] / len(T) for T in cT if j in T) for j in range(p)]
    assert sum(a) == v[frozenset(range(p))] - v[frozenset()]
# 一意性：p=3 で、線形な phi = M v（8次元の v から3次元）について (A1)-(A3) を方程式にすると解は1つ
p = 3
subs = list(subsets(range(p)))
M = sp.Matrix(p, len(subs), sp.symbols(f"m0:{p * len(subs)}"))
eqs = []
for T in subs:  # 基底 u_T の定数倍（加法性で v = 和）
    u = sp.Matrix([1 if T <= S else 0 for S in subs])
    phi = M * u
    eqs.append(sum(phi) - (u[subs.index(frozenset(range(p)))] - u[subs.index(frozenset())]))
    for j in range(p):
        if all(u[subs.index(S | {j})] == u[subs.index(S)] for S in subsets(set(range(p)) - {j})):
            eqs.append(phi[j])
    for i, j in itertools.combinations(range(p), 2):
        if all(u[subs.index(S | {i})] == u[subs.index(S | {j})] for S in subsets(set(range(p)) - {i, j})):
            eqs.append(phi[i] - phi[j])
sol = sp.solve(eqs, list(M), dict=True)
assert len(sol) == 1 and not (M.subs(sol[0])).free_symbols
for T in subs:
    u = {S: F(1 if T <= S else 0) for S in subs}
    got = M.subs(sol[0]) * sp.Matrix([1 if T <= S else 0 for S in subs])
    assert [F(str(x)) for x in got] == shap(u, p)


# 公理を1つずつ外した規則
def unanimity(T, p):
    return {S: F(1 if set(T) <= S else 0) for S in subsets(range(p))}


def null(v, p, j):
    return all(v[S | {j}] == v[S] for S in subsets(set(range(p)) - {j}))


def symm(v, p, i, j):
    return all(v[S | {i}] == v[S | {j}] for S in subsets(set(range(p)) - {i, j}))


def r_last(v, p):
    N = frozenset(range(p))
    return [v[N] - v[N - {j}] for j in range(p)]


def r_order(v, p):
    return [v[frozenset(range(j + 1))] - v[frozenset(range(j))] for j in range(p)]


def r_equal(v, p):
    return [(v[frozenset(range(p))] - v[frozenset()]) / p] * p


def r_nonnull(v, p):
    act = [j for j in range(p) if not null(v, p, j)]
    d = v[frozenset(range(p))] - v[frozenset()]
    return [d / len(act) if j in act else F(0) for j in range(p)]


assert r_last(unanimity([0, 1], 2), 2) == [1, 1]
assert r_order(unanimity([0, 1], 2), 2) == [0, 1]
assert r_equal(unanimity([0], 2), 2) == [F(1, 2), F(1, 2)]
v1, v2 = unanimity([0], 3), unanimity([1, 2], 3)
vv = {S: v1[S] + v2[S] for S in v1}
assert r_nonnull(v1, 3) == [1, 0, 0] and r_nonnull(v2, 3) == [0, F(1, 2), F(1, 2)]
assert r_nonnull(vv, 3) == [F(2, 3)] * 3
# 残りの3性質が成り立つことを乱数のゲーム（値を -1..1 にして対称・何もしない場合が多く出る）で確かめる
for _ in range(1500):
    v = {S: F(int(rng.integers(-1, 2))) for S in subsets(range(3))}
    T = [j for j in range(3) if rng.random() < 0.5]
    w = unanimity(T, 3) if T else v
    for g in (v, w):
        d = g[frozenset(range(3))] - g[frozenset()]
        for rule, skip in [(r_last, "A1"), (r_order, "A2"), (r_equal, "A3"), (r_nonnull, "A4")]:
            out = rule(g, 3)
            if skip != "A1":
                assert sum(out) == d, (skip, g)
            if skip != "A2":
                for i, j in itertools.combinations(range(3), 2):
                    if symm(g, 3, i, j):
                        assert out[i] == out[j], (skip, g)
            if skip != "A3":
                for j in range(3):
                    if null(g, 3, j):
                        assert out[j] == 0, (skip, g)
            if skip != "A4":
                assert rule({S: v[S] + w[S] for S in v}, 3) == [x + y for x, y in zip(rule(v, 3), rule(w, 3))]

# 例題（3変数）
tab = {(): 1, (0,): 3, (1,): 1, (2,): 1, (0, 1): 3, (0, 2): 3, (1, 2): 4, (0, 1, 2): 8}
v = {frozenset(k): F(x) for k, x in tab.items()}
cT = moebius(v, 3)
assert [cT[frozenset(k)] for k in tab] == [1, 2, 0, 0, 0, 0, 3, 2]
assert shap(v, 3) == shap_perm(v, 3) == [F(8, 3), F(13, 6), F(13, 6)]

# 例題（交互作用の打ち消し）：X1 を平均0の2点分布、X2 を ±1 にして総当たり。点 (3, 1)
d1, d2 = [-2, 2], [-1, 1]
v = {S: F(sum((3 if 0 in S else a) * (1 if 1 in S else b_) for a in d1 for b_ in d2), 4)
     for S in subsets(range(2))}
assert [v[frozenset(k)] for k in [(), (0,), (1,), (0, 1)]] == [0, 0, 0, 3]
assert shap(v, 2) == [F(3, 2)] * 2
for x1 in [-1, 2, 3]:
    assert sum(x1 * b_ for b_ in d2) == 0  # PD_1 = 0

# 重要度の比：E|phi_Z| / E|phi_1|（phi_Z = 0.8 z, z の標準偏差 1.5、phi_1 = 0.2 x1）
mean_abs = lambda c_, s: quad(lambda t: abs(c_ * t) * np.exp(-t * t / (2 * s * s)) / np.sqrt(2 * np.pi) / s,
                              -30, 30, points=[0])[0]
close(mean_abs(0.8, 1.5) / mean_abs(0.2, 1.0), 6, 1e-7)


# 累積局所効果の差分の推定式
def ale_hat(f_, data, z):
    out = [0.0]
    for k in range(1, len(z)):
        inside = (data[:, 0] <= z[k]) & ((data[:, 0] > z[k - 1]) | ((k == 1) & (data[:, 0] >= z[0])))
        assert inside.any()
        hi, lo = data[inside].copy(), data[inside].copy()
        hi[:, 0], lo[:, 0] = z[k], z[k - 1]
        out.append(out[-1] + np.mean(f_(hi) - f_(lo)))
    return np.array(out)


data = rng.uniform(-1, 1, (500, 2))
z = np.linspace(-1, 1, 8)  # 0 は区切りの点でない
close(ale_hat(lambda d: (d[:, 0] > 0).astype(float), data, z), (z > 0).astype(float))
close(ale_hat(lambda d: d[:, 0] ** 3 + np.sin(d[:, 1]), data, z), z ** 3 - z[0] ** 3)

# ---------- 線形な式、条件付き型 ----------
for p in [2, 4]:
    beta = [F(int(rng.integers(-5, 6))) for _ in range(p)]
    x = [F(int(rng.integers(-5, 6))) for _ in range(p)]
    mu = [F(int(rng.integers(-5, 6))) for _ in range(p)]
    v = {S: 2 + sum(beta[k] * (x[k] if k in S else mu[k]) for k in range(p)) for S in subsets(range(p))}
    assert shap(v, p) == [beta[k] * (x[k] - mu[k]) for k in range(p)]
b1, b2, x1, x2, rho = sp.symbols("b1 b2 x1 x2 rho")
e, A_, B_ = frozenset(), frozenset([0]), frozenset([1])
vc = {e: 0, A_: b1 * x1 + b2 * rho * x1, B_: b1 * rho * x2 + b2 * x2, A_ | B_: b1 * x1 + b2 * x2}
phi1 = sp.Rational(1, 2) * (vc[A_] - vc[e]) + sp.Rational(1, 2) * (vc[A_ | B_] - vc[B_])
phi2 = sp.Rational(1, 2) * (vc[B_] - vc[e]) + sp.Rational(1, 2) * (vc[A_ | B_] - vc[A_])
assert sp.expand(phi1 - (b1 * x1 + rho / 2 * (b2 * x1 - b1 * x2))) == 0
assert sp.expand(phi2 - (b2 * x2 + rho / 2 * (b1 * x2 - b2 * x1))) == 0
num = {b1: 1, b2: 0, x1: 1, x2: 2, rho: sp.Rational(4, 5)}
assert phi1.subs(num) == sp.Rational(1, 5) and phi2.subs(num) == sp.Rational(4, 5)
# 乱数：X1 の近くの標本で条件付き平均を確かめる
z = rng.standard_normal((2, 2_000_000))
X1, X2 = z[0], 0.8 * z[0] + 0.6 * z[1]
near = np.abs(X1 - 1) < 0.02
close(X1[near].mean(), 1.0, 0.01)
close(X2[near].mean(), 0.8, 0.02)

# 数値実験の条件付きの平均の公式を、乱数で確かめる
L = np.linalg.cholesky(sim.SIG)
for mask in [0, 0b00000101, 0b10110000]:
    m, cov = sim.moments(mask, True)
    C = [j for j in range(8) if not mask >> j & 1]
    Z = np.tile(m, (2_000_000, 1))
    w, V = np.linalg.eigh(cov[np.ix_(C, C)])
    Z[:, C] += rng.standard_normal((2_000_000, len(C))) @ (V * np.sqrt(np.clip(w, 0, None))) @ V.T
    fz = Z @ sim.BETA + Z[:, 0] * Z[:, 1] + Z[:, 2] * Z[:, 3] * Z[:, 4]
    close(fz.mean(), sim.value(mask, True), 5 * fz.std() / np.sqrt(len(fz)) + 1e-12)

# ---------- 3つの構造：構造方程式の係数行列から共分散を作り、正規方程式を解く ----------
al, ga, ta, de, ka = sp.symbols("alpha gamma tau delta kappa")
sA, sY, sZ = sp.symbols("sA sY sZ", positive=True)


def regress(load, var, y, xs):
    """load[name] は乱れへの係数の辞書、var は乱れの分散。係数と二乗誤差の平均を返す。"""
    cov = lambda a, b_: sum(load[a].get(k, 0) * load[b_].get(k, 0) * var[k] for k in var)
    G = sp.Matrix([[cov(a, b_) for b_ in xs] for a in xs])
    g = sp.Matrix([cov(a, y) for a in xs])
    coef = G.solve(g)
    return dict(zip(xs, map(sp.factor, coef))), sp.factor(cov(y, y) - (g.T * coef)[0])


def same(a, b_):
    assert sp.simplify(a - b_) == 0, (a, b_)


var = {"z": sZ, "a": sA, "y": sY}
load = {"Z": {"z": 1}, "A": {"z": al, "a": 1}}
load["Y"] = {"z": ta * al + ga, "a": ta, "y": 1}
co, mse = regress(load, var, "Y", ["A"])
same(co["A"], ta + ga * al * sZ / (al ** 2 * sZ + sA))
same(mse, sY + ga ** 2 * sZ * sA / (al ** 2 * sZ + sA))
co, mse = regress(load, var, "Y", ["A", "Z"])
same(co["A"], ta)
same(mse, sY)

load = {"A": {"a": 1}, "Y": {"a": ta, "y": 1}}
load["Z"] = {"a": ka + de * ta, "y": de, "z": 1}
Db = de ** 2 * sY + sZ
co, mse = regress(load, var, "Y", ["A"])
same(co["A"], ta)
same(mse, sY)
co, mse = regress(load, var, "Y", ["A", "Z"])
same(co["A"], (ta * sZ - de * ka * sY) / Db)
same(co["A"] - ta, -de * sY * (ka + de * ta) / Db)
same(mse, sY * sZ / Db)

var = {"u1": 1, "u2": 1, "a": sA, "y": sY, "z": sZ}
load = {"A": {"u1": 1, "a": 1}, "Z": {"u1": 1, "u2": 1, "z": 1}, "Y": {"u1": ta, "a": ta, "u2": 1, "y": 1}}
Dc = (1 + sA) * (2 + sZ) - 1
co, mse = regress(load, var, "Y", ["A"])
same(co["A"], ta)
same(mse, 1 + sY)
co, mse = regress(load, var, "Y", ["A", "Z"])
same(co["A"], ta - 1 / Dc)
same(mse, 1 + sY - (1 + sA) / Dc)
assert Dc.subs({sA: 1, sZ: 1}) == 5

var = {"u": 1, "z": 1, "a": sA, "y": sY}
load = {"Z": {"z": 1}, "A": {"z": al, "u": 1, "a": 1}, "Y": {"z": ta * al, "u": ta + 1, "a": ta, "y": 1}}
co, mse = regress(load, var, "Y", ["A"])
same(co["A"], ta + 1 / (al ** 2 + 1 + sA))
same(mse, 1 + sY - 1 / (al ** 2 + 1 + sA))
co, mse = regress(load, var, "Y", ["A", "Z"])
same(co["A"], ta + 1 / (1 + sA))
same(mse, 1 + sY - 1 / (1 + sA))
assert F(1, 2) - F(1, 3) == F(1, 6)

# 例題（3つの構造に数を入れる）：tau=1、分散はすべて1、(a) alpha=gamma=1、(b) delta=1, kappa=0
unit = {"a": 1, "y": 1, "z": 1, "u1": 1, "u2": 1}
ex3 = [
    {"Z": {"z": 1}, "A": {"z": 1, "a": 1}, "Y": {"z": 2, "a": 1, "y": 1}},
    {"A": {"a": 1}, "Y": {"a": 1, "y": 1}, "Z": {"a": 1, "y": 1, "z": 1}},
    {"A": {"u1": 1, "a": 1}, "Z": {"u1": 1, "u2": 1, "z": 1}, "Y": {"u1": 1, "a": 1, "u2": 1, "y": 1}},
]
want3 = [(F(3, 2), F(3, 2), 1, 1), (1, 1, F(1, 2), F(1, 2)), (1, 2, F(4, 5), F(8, 5))]
for load, want_ in zip(ex3, want3):
    got = []
    for xs in (["A"], ["A", "Z"]):
        co, mse = regress(load, unit, "Y", xs)
        got += [co["A"], mse]
    assert got == [sp.Rational(str(w)) for w in want_], (got, want_)

# ---------- 演習 ----------
# A1：独立な X の分布を2点分布にして総当たり（平均 1 と 2）
f = lambda a, b_: 2 + 3 * a - b_ + a * b_
d1, d2 = [0, 2], [1, 3]
x = (2, 5)
v = {S: F(sum(f(x[0] if 0 in S else a, x[1] if 1 in S else b_) for a in d1 for b_ in d2), 4)
     for S in subsets(range(2))}
assert [v[frozenset(k)] for k in [(), (0,), (1,), (0, 1)]] == [5, 10, 5, 13]
assert shap(v, 2) == [F(13, 2), F(3, 2)]
# A2
for x1 in [-0.5, 0.2, 0.9]:
    fa = lambda a, b_: a * a + a * b_ + b_
    close(quad(lambda t: fa(x1, t) / 2, 0, 2)[0], x1 ** 2 + x1 + 1)
    ale = quad(lambda z_: quad(lambda t: (2 * z_ + t) / 2, 0, 2)[0], -1, x1)[0]
    close(ale, x1 ** 2 + x1)
# B1
for t in [F(0), F(1, 3), F(5, 2)]:
    mu_, bb = F(1), F(4)
    v = {e: t * mu_ + (1 - t) * mu_, A_: t * bb + (1 - t) * mu_, B_: t * mu_ + (1 - t) * bb, A_ | B_: bb}
    assert shap(v, 2) == [t * (bb - mu_), (1 - t) * (bb - mu_)]
    v = {e: mu_, A_: bb, B_: bb, A_ | B_: bb}
    assert shap(v, 2) == [(bb - mu_) / 2] * 2
# B2
var = {"a": 1, "y": 1, "z": 1}
for k_, coef, m_ in [(0, 1, F(1, 2)), (-2, 2, F(1, 2))]:
    load = {"A": {"a": 1}, "Y": {"a": 2, "y": 1}, "Z": {"a": k_ + 2, "y": 1, "z": 1}}
    co, mse = regress(load, var, "Y", ["A", "Z"])
    assert co["A"] == coef and co["Z"] == sp.Rational(1, 2) and mse == sp.Rational(m_.numerator, m_.denominator)
# B3：乱数
n, reps = 10, 400_000
Z = rng.standard_normal((reps, n))
Ae = Z + rng.standard_normal((reps, n))
ey = rng.standard_normal((reps, n))
h1 = (Ae * ey).sum(1) / (Ae ** 2).sum(1)
r = Ae - Z * ((Ae * Z).sum(1) / (Z ** 2).sum(1))[:, None]
h2 = (r * ey).sum(1) / (r ** 2).sum(1)
for h, truth in [(h1, 1 / (2 * (n - 2))), (h2, 1 / (n - 3))]:
    assert abs(h.mean()) < 4 * h.std() / np.sqrt(reps)
    assert abs((h ** 2).mean() - truth) < 4 * (h ** 2).std() / np.sqrt(reps), ((h ** 2).mean(), truth)
# B4
rr = 0.6
for x1 in [-1.3, 0.7]:
    dens = lambda t, m, s: np.exp(-(t - m) ** 2 / (2 * s * s)) / np.sqrt(2 * np.pi) / s
    close(quad(lambda t: x1 * t * dens(t, 0, 1), -12, 12)[0], 0)
    ale = quad(lambda z_: quad(lambda t: t * dens(t, rr * z_, 0.8), -12, 12)[0], 0, x1)[0]
    close(ale, rr * x1 ** 2 / 2, 1e-7)
    close(quad(lambda t: x1 * t * dens(t, rr * x1, 0.8), -12, 12)[0], rr * x1 ** 2, 1e-7)
# C1：独立な離散分布で総当たり
dom = [[0, 1, 4], [-1, 2], [3, 5]]
g = [lambda t: t * t, lambda t: 2 * t, lambda t: t ** 3]
x = (2, 3, 1)
for h in [lambda a, b_: a * b_, lambda a, b_: max(a, b_) ** 2]:
    ff = lambda z_: sum(g[k](z_[k]) for k in range(3)) + h(z_[0], z_[1])
    E = lambda fun, doms: F(sum(fun(q) for q in itertools.product(*doms)), int(np.prod([len(d) for d in doms])))
    v = {S: E(ff, [[x[k]] if k in S else dom[k] for k in range(3)]) for S in subsets(range(3))}
    a = E(lambda q: h(*q), dom[:2])
    bb1 = E(lambda q: h(x[0], q[0]), [dom[1]])
    bb2 = E(lambda q: h(q[0], x[1]), [dom[0]])
    cc_ = h(x[0], x[1])
    gm = [g[k](x[k]) - E(lambda q, k=k: g[k](q[0]), [dom[k]]) for k in range(3)]
    want = [gm[0] + F(1, 2) * ((bb1 - a) + (cc_ - bb2)), gm[1] + F(1, 2) * ((bb2 - a) + (cc_ - bb1)), gm[2]]
    assert shap(v, 3) == want
    mu1, mu2 = E(lambda q: q[0], [dom[0]]), E(lambda q: q[0], [dom[1]])
    if h(2, 3) == 6:
        assert want[0] - gm[0] == (x[0] - mu1) * (x[1] + mu2) / 2
        assert want[1] - gm[1] == (x[1] - mu2) * (x[0] + mu1) / 2
# C2
var = {"w": 1, "a": 1, "y": 1, "z": 1}
load = {"W": {"w": 1}, "A": {"w": 1, "a": 1}, "Y": {"w": ta + 1, "a": ta, "y": 1},
        "Z": {"w": ta + 1, "a": ta, "y": 1, "z": 1}}
half = sp.Rational(1, 2)
for C, coef, m_ in [([], ta + half, 3 * half), (["W"], ta, 1), (["Z"], (2 * ta + 1) / 5, sp.Rational(3, 5)),
                    (["W", "Z"], ta / 2, half)]:
    co, mse = regress(load, var, "Y", ["A"] + C)
    same(co["A"], coef)
    same(mse, m_)
assert sp.solve((2 * ta + 1) / 5 - ta, ta) == [sp.Rational(1, 3)]
# D1：離散な (X,V,eps) で総当たり
Xs, Vs, Es = [-1, 0, 2], [-1, 1], [-2, 2]
m_f = {-1: F(1), 0: F(-2), 2: F(3)}
g_f = {-1: F(2), 0: F(5), 2: F(-1)}
dm = {-1: F(1, 3), 0: F(-1, 2), 2: F(1, 4)}
dg = {-1: F(2, 3), 0: F(1, 5), 2: F(-1, 7)}
dl = {-1: F(1, 6), 0: F(3, 5), 2: F(-2, 7)}
tau = F(7, 3)
pts = [(x_, tau * (m_f[x_] + v_) + g_f[x_] + e_, m_f[x_] + v_, v_) for x_ in Xs for v_ in Vs for e_ in Es]
E = lambda fun: sum(fun(*q) for q in pts) / len(pts)
th = E(lambda x_, y, a, v_: a * (y - g_f[x_] - dg[x_])) / E(lambda x_, y, a, v_: a * a)
assert th - tau == -E(lambda x_, y, a, v_: m_f[x_] * dg[x_]) / E(lambda x_, y, a, v_: a * a)
res_a = lambda x_, a: a - m_f[x_] - dm[x_]
res_y = lambda x_, y: y - (tau * m_f[x_] + g_f[x_]) - dl[x_]
th = E(lambda x_, y, a, v_: res_a(x_, a) * res_y(x_, y)) / E(lambda x_, y, a, v_: res_a(x_, a) ** 2)
assert th - tau == (E(lambda x_, y, a, v_: dm[x_] * (dl[x_] - tau * dm[x_]))
                    / (E(lambda x_, y, a, v_: F(v_ * v_)) + E(lambda x_, y, a, v_: dm[x_] ** 2)))
print("check_ch15: all passed")
