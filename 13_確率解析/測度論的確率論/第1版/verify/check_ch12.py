"""第12章（拡張定理）の検算。1つでも合わなければ assert で止まり、終了コードは 0 以外になる。

使い方: python check_ch12.py
有限の場合は分数で厳密に、連続分布は scipy で計算する。乱数は使わない。
有限個の例の検査で、証明の代わりではない（拡張定理や非可測性そのものは、数値では確かめられない）。
"""
from fractions import Fraction as F
from itertools import combinations, permutations, product

import numpy as np
from scipy import integrate, optimize, stats

COUNT = 0


def ok(cond, name):
    global COUNT
    assert bool(cond), name
    COUNT += 1


def close(a, b, name, tol=1e-9):
    ok(np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=0, atol=tol), name)


def marg(mu, keep):
    """有限分布 {点: 質量} の、位置 keep の座標への像測度（並べ替えにも使う）。"""
    out = {}
    for x, m in mu.items():
        y = tuple(x[i] for i in keep)
        out[y] = out.get(y, F(0)) + m
    return {k: v for k, v in out.items() if v != 0}


# ---- 反例 12.3：条件を1つだけ外す（正規分布の例は 2点分布に置き換えて同じ構造を見る）----
half = F(1, 2)
m1 = {(0,): half, (1,): half}
m12 = {p: F(1, 4) for p in product((0, 1), repeat=2)}
m21 = {(0, 0): half, (1, 1): half}
ok(marg(m12, [0]) == m1 and marg(m21, [0]) == m1, "整2 は成り立つ")
ok(marg(m12, [1, 0]) != m21, "整1 が破れる")
d = {(1, 1): F(1)}
ok(marg(d, [1, 0]) == d and marg(d, [0]) != {(0,): F(1)}, "整1 は成り立ち整2 が破れる")

# ---- A1：±1 の3つの確率変数 ----
pts = list(product((1, -1), repeat=3))
pairs = list(combinations(range(3), 2))


def feasible(a):
    A, b = [[1.0] * 8], [1.0]
    for i in range(3):
        A.append([float(x[i] == 1) for x in pts]); b.append(0.5)
    for i, j in pairs:
        A.append([float(x[i] != x[j]) for x in pts]); b.append(a)
    return optimize.linprog([0] * 8, A_eq=A, b_eq=b, bounds=[(0, 1)] * 8).status == 0


for a, want in ((0, True), (0.3, True), (0.66, True), (2 / 3 - 1e-6, True), (0.6667 + 1e-3, False), (0.8, False), (1, False)):
    ok(feasible(a) == want, f"A1 の範囲 a={a}")
ok({sum(x[i] != x[j] for i, j in pairs) for x in pts} == {0, 2}, "異なる対の個数は0か2")
for a in (F(0), F(1, 3), half, F(2, 3)):
    mu = {x: (half - 3 * a / 4 if len(set(x)) == 1 else a / 4) for x in pts}
    ok(min(mu.values()) >= 0 and sum(mu.values()) == 1, "A1 の構成は確率")
    for i in range(3):
        ok(marg(mu, [i]) == {(1,): half, (-1,): half}, "A1 の1つの分布")
    for i, j in pairs:
        want = {(1, 1): (1 - a) / 2, (-1, -1): (1 - a) / 2, (1, -1): a / 2, (-1, 1): a / 2}
        ok(marg(mu, [i, j]) == {k: v for k, v in want.items() if v}, "A1 の2つの分布")

# ---- 命題 12.2：ガウス分布の族（共分散行列の並べ替えと部分行列）、例題 12.1、A2 ----
t = np.array([0.5, 1, 2, 4.0]); K = np.minimum.outer(t, t)
for perm in permutations(range(4)):
    p = list(perm); close(K[np.ix_(p, p)], np.minimum.outer(t[p], t[p]), "並べ替え")
ok(np.linalg.eigvalsh(K).min() > 0, "min(s,t) の行列")
Phi = stats.norm.cdf
val = integrate.quad(lambda x: stats.norm.pdf(x) * (1 - Phi(0)), -np.inf, 1)[0]
close(val, 0.8413 * 0.5, "例題1(1) 0.4207", 1e-4)
close(stats.multivariate_normal([0, 0], [[1, 0], [0, 1]]).cdf([1, 0]), val, "例題1(1) 別計算", 1e-5)
close([1 - Phi(1.0), 1 - Phi(1.73), 1 - Phi(1.74)], [0.1587, 0.0418, 0.0409], "付表の値", 5e-5)
close(4 - 2 * min(1, 4) + 1, 3, "A2 の分散"); close(1 - Phi(3 / 3 ** 0.5), 0.0416, "A2(2)", 5e-5)

# ---- B1：nu_s * nu_t = nu_{s+t} ----
s_, t_, lam = 0.7, 1.9, 1.3
k = np.arange(60)
close(np.convolve(stats.poisson.pmf(k, lam * s_), stats.poisson.pmf(k, lam * t_))[:60], stats.poisson.pmf(k, lam * (s_ + t_)), "ポアソン")
for x in (-1.0, 0.4, 3.0):
    g = lambda y: stats.norm.pdf(y, 0, s_ ** .5) * stats.norm.pdf(x - y, 0, t_ ** .5)
    close(integrate.quad(g, -15, 15, limit=300)[0], stats.norm.pdf(x, 0, (s_ + t_) ** .5), "正規", 1e-8)
    c = lambda y: stats.cauchy.pdf(y, 0, s_) * stats.cauchy.pdf(x - y, 0, t_)
    v = sum(integrate.quad(c, lo, hi, limit=400)[0] for lo, hi in ((-np.inf, -20), (-20, 20), (20, np.inf)))
    close(v, stats.cauchy.pdf(x, 0, s_ + t_), "コーシー", 1e-7)
ok(abs((s_ ** 2 + t_ ** 2) / 12 - (s_ + t_) ** 2 / 12) > 0.1, "一様分布の分散は合わない")
ok(abs((s_ ** 2 + t_ ** 2) - (s_ + t_) ** 2) > 0.1, "N(0,t^2) の分散は合わない")

# ---- 系 12.11、B2：マルコフ連鎖の有限次元分布 ----
p = {(0, 0): F(3, 4), (0, 1): F(1, 4), (1, 0): half, (1, 1): half}


def chain(q, n):
    mu = {}
    for x in product((0, 1), repeat=n + 1):
        m = q[x[0]]
        for u, v in zip(x, x[1:]):
            m *= p[u, v]
        mu[x] = m
    return mu


q = (F(1, 5), F(4, 5)); pi = (F(2, 3), F(1, 3))
for n in range(1, 6):
    ok(marg(chain(q, n), range(n)) == chain(q, n - 1), "右端を落とす")
    ok(marg(chain(pi, n), range(n)) == chain(pi, n - 1), "定常：右端を落とす")
    ok(marg(chain(pi, n), range(1, n + 1)) == chain(pi, n - 1), "定常：左端を落とす")
ok(marg(chain(q, 2), [1, 2]) != chain(q, 1), "定常でなければ左端は落とせない")
ok(all(sum(pi[i] * p[i, j] for i in (0, 1)) == pi[j] for j in (0, 1)), "定常分布")
two = marg(chain(pi, 2), [0, 2])
ok(two[1, 0] / (two[0, 0] + two[1, 0]) == F(5, 16), "B2(2) 5/16")
ok(sum(p[1, j] * p[j, 0] for j in (0, 1)) == F(5, 8), "2段階の遷移確率 5/8")

# ---- 命題 12.5、定理 12.8：積測度の筒集合の確率は表し方によらない（有限の空間）----
mus = [(F(1, 3), F(2, 3)), (F(1, 4), F(3, 4)), (F(2, 5), F(3, 5))]
prod3 = {x: mus[0][x[0]] * mus[1][x[1]] * mus[2][x[2]] for x in product((0, 1), repeat=3)}
prod2 = {x: mus[0][x[0]] * mus[1][x[1]] for x in product((0, 1), repeat=2)}
ok(marg(prod3, [0, 1]) == prod2, "積測度の整合性")
# C1(2)：切片の確率の積分がもとの確率に戻り、切片の確率が eps 以上の点がある
B = {(0, 0, 0), (0, 1, 1), (1, 1, 0), (1, 1, 1), (1, 0, 1)}
P0 = sum(prod3[x] for x in B)
sl = [sum(mus[1][x[1]] * mus[2][x[2]] for x in B if x[0] == z) for z in (0, 1)]
ok(sum(mus[0][z] * sl[z] for z in (0, 1)) == P0 and max(sl) >= P0, "切片の積分")

# ---- B4(1)、例 12.16(2) ----
ok(all((1 - e) ** (20 / e) < 1e-8 for e in (0.5, 0.1, 0.01, 1e-3)), "(1-e)^N -> 0")
v = 2 * (1 - Phi(1 / 2 ** .5)); ok(0.4 < v < 0.5, "P(|N(0,2)|>1) は正")

# ---- C2：r_k(t) = floor(2^k t)/2^k ----
for t0, s0 in ((2 ** .5, 1.3), (0.1, 0.1003), (3.0, 2.999)):
    for kk in range(1, 30):
        rt, rs = np.floor(2 ** kk * t0) / 2 ** kk, np.floor(2 ** kk * s0) / 2 ** kk
        ok(0 <= t0 - rt < 2.0 ** -kk and abs(rt - rs) <= abs(t0 - s0) + 2.0 ** -kk, "r_k")

# ---- C3(2)：F + r_i が互いに素になる有理数 r_i を (0,1) から順にとる ----
Q7 = sorted({F(a, b) for b in range(1, 5) for a in range(-2 * b, 2 * b + 1)}, key=lambda z: (z.denominator, abs(z), z))
Fs, rs_ = Q7[:12], []
for r in (F(a, b) for b in range(2, 60) for a in range(1, b)):
    if r not in rs_ and all(r != rj + u - w for rj in rs_ for u in Fs for w in Fs):
        rs_.append(r)
    if len(rs_) == 40:
        break
sets = [{u + r for u in Fs} for r in rs_]
ok(len(rs_) == 40 and all(0 < r < 1 for r in rs_) and all(not (a & b) for a, b in combinations(sets, 2)), "F+r_i は互いに素")

print(f"すべて一致（{COUNT} 個の検査）")
