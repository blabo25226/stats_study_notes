"""第10章の数値・有限の反例・恒等式の確認。不一致なら非0で終わる。

本文の式を写すのではなく、例の構造モデル（U を含む全部の場合）の列挙を出発点にして、
条件つき期待値・回帰・重み・g-formula を分数で計算し直す。
"""
from __future__ import annotations

import itertools
import math
from fractions import Fraction as F

import numpy as np

H = F(1, 2)
half = (0, 1)


def l1_prob(u, a0):
    return F(4, 10) + F(4, 10) * u - F(2, 10) * a0


def y_prob(u, a0, l1, a1, extra=F(0)):
    return F(7, 10) - F(3, 10) * u - F(2, 10) * l1 + F(1, 10) * a0 + F(1, 10) * a1 + extra * a1 * l1


def joint(a1_prob, extra=F(0)):
    """P(u,a0,l1,a1) と E[Y|...] の一覧。"""
    out = []
    for u, a0, l1, a1 in itertools.product(half, half, half, half):
        pl = l1_prob(u, a0)
        pa = a1_prob(u, l1)
        w = F(1, 4) * (pl if l1 else 1 - pl) * (pa if a1 else 1 - pa)
        out.append((u, a0, l1, a1, w, y_prob(u, a0, l1, a1, extra)))
    assert sum(r[4] for r in out) == 1
    return out


def E(rows, cond, val=None):
    den = sum(r[4] for r in rows if cond(r))
    num = sum(r[4] * (r[5] if val is None else val(r)) for r in rows if cond(r))
    return num / den


def P(rows, cond):
    return sum(r[4] for r in rows if cond(r))


def truth(a0, a1, extra=F(0)):
    tot = F(0)
    for u, l1 in itertools.product(half, half):
        pl = l1_prob(u, a0)
        tot += H * (pl if l1 else 1 - pl) * y_prob(u, a0, l1, a1, extra)
    return tot


def mean_y(rows, a0, a1):
    return E(rows, lambda r: r[1] == a0 and r[3] == a1)


def cell(rows, a0, l, a1):
    return E(rows, lambda r: r[1:4] == (a0, l, a1))


def pl1(rows, l, a0):
    return P(rows, lambda r: r[1] == a0 and r[2] == l) / P(rows, lambda r: r[1] == a0)


def gform(rows, a0, a1):
    return sum(cell(rows, a0, l, a1) * pl1(rows, l, a0) for l in half)


def d1(rows, a1, a0, l):
    return P(rows, lambda r: r[1:4] == (a0, l, a1)) / P(rows, lambda r: r[1:3] == (a0, l))


def nu1(rows, a1, a0):
    return P(rows, lambda r: r[1] == a0 and r[3] == a1) / P(rows, lambda r: r[1] == a0)


def sw(rows, a0, l, a1):
    return nu1(rows, a1, a0) / d1(rows, a1, a0, l)


def ipw(rows, a0, a1):
    sel = lambda r: r[1] == a0 and r[3] == a1
    num = sum(r[4] * r[5] * sw(rows, a0, r[2], a1) for r in rows if sel(r))
    den = sum(r[4] * sw(rows, a0, r[2], a1) for r in rows if sel(r))
    return num / den


base = joint(lambda u, l: F(2, 10) + F(6, 10) * l)

# 真値の式
for a0, a1 in itertools.product(half, half):
    assert truth(a0, a1) == F(43, 100) + F(14, 100) * a0 + F(1, 10) * a1
    assert gform(base, a0, a1) == truth(a0, a1) == ipw(base, a0, a1)
assert truth(1, 1) - truth(0, 0) == F(24, 100)

# 表（1000人）
table = {(0, 0, 0): (160, 100), (0, 0, 1): (40, 29), (0, 1, 0): (60, 18), (0, 1, 1): (240, 96),
         (1, 0, 0): (240, 168), (1, 0, 1): (60, 48), (1, 1, 0): (40, 15), (1, 1, 1): (160, 76)}
for (a0, l, a1), (n, y) in table.items():
    assert P(base, lambda r: r[1:4] == (a0, l, a1)) * 1000 == n
    assert cell(base, a0, l, a1) == F(y, n)
    # 加法的な回帰がちょうど一致
    assert cell(base, a0, l, a1) == F(625, 1000) + F(75, 1000) * a0 - F(325, 1000) * l + F(1, 10) * a1

assert mean_y(base, 0, 0) == F(59, 110) and mean_y(base, 1, 1) == F(31, 55)
naive = mean_y(base, 1, 1) - mean_y(base, 0, 0)
assert naive == F(3, 110)

# 加法的な回帰の最小2乗（重みつきの正規方程式を別に解く）
X = np.array([[1, a0, l, a1] for a0, l, a1 in table], float)
w = np.array([n for n, _ in table.values()], float)
y = np.array([s / n for n, s in table.values()])
beta = np.linalg.solve((X * w[:, None]).T @ X, (X * w[:, None]).T @ y)
assert np.allclose(beta, [0.625, 0.075, -0.325, 0.1])

# 合流点：P(U=1|a0,l)
pu = lambda a0, l: E(base, lambda r: r[1:3] == (a0, l), lambda r: r[0])
assert [pu(0, 1), pu(1, 1), pu(0, 0), pu(1, 0)] == [F(2, 3), F(3, 4), F(1, 4), F(1, 3)]

# 取り違え
marg = lambda a0, a1: sum(cell(base, a0, l, a1) * P(base, lambda r: r[2] == l) for l in half)
assert (marg(1, 1), marg(0, 0)) == (F(6375, 10000), F(4625, 10000))
allc = lambda a0, a1: sum(cell(base, a0, l, a1) * P(base, lambda r: r[1:4] == (a0, l, a1))
                          / P(base, lambda r: r[1] == a0 and r[3] == a1) for l in half)
assert allc(1, 1) - allc(0, 0) == naive

# 反例：A1=U（逐次交換可能性だけを外す）
bad = joint(lambda u, l: F(u))
assert [gform(bad, 1, 1), gform(bad, 0, 0)] == [F(52, 100), F(58, 100)]
for a0, l in itertools.product(half, half):
    assert F(1, 4) <= E(bad, lambda r: r[1:3] == (a0, l), lambda r: r[3]) <= F(3, 4)
for a0, l in itertools.product(half, half):   # H1 = Y - 0.1 A1 が a1 で 0.3 違う
    assert (cell(bad, a0, l, 0)) - (cell(bad, a0, l, 1) - F(1, 10)) == F(3, 10)

# 反例：A1=L1（正値性）。世界2の E[Y^{01}] = P(L1^0=0)
assert sum(H * (1 - l1_prob(u, 0)) for u in half) == F(4, 10)

# 重み
swt = {k: sw(base, *k) for k in table}
assert [swt[k] for k in table] == [F(11, 20), F(14, 5), F(11, 5), F(7, 10), F(7, 10), F(11, 5), F(14, 5), F(11, 20)]
assert [swt[k] * table[k][0] for k in table] == [88, 112, 132, 168, 168, 132, 112, 88]
assert sum(swt[k] * table[k][0] for k in table) == 1000
assert table[0, 0, 0][1] * swt[0, 0, 0] + table[0, 1, 0][1] * swt[0, 1, 0] == F(946, 10)
assert table[1, 0, 1][1] * swt[1, 0, 1] + table[1, 1, 1][1] * swt[1, 1, 1] == F(1474, 10)
# A1=L1 のとき E[SW]
for a0 in half:
    assert sum(nu1(joint(lambda u, l: F(l)), a, a0) ** 2 for a in half) == F(52, 100)

# 誤ったMSM E[Y^a] = b0 + b1 a1
pa = lambda a0, a1: H * nu1(base, a1, a0)


def msm_slope(weight):
    m = lambda a1: sum(weight(a0, a1) * truth(a0, a1) for a0 in half) / sum(weight(a0, a1) for a0 in half)
    return m(1) - m(0)


assert msm_slope(lambda a0, a1: 1) == F(1, 10)
assert msm_slope(pa) == F(832, 10000)


# g 推定
def gest(rows):
    """gamma1 = a1(p11 + p12 l), gamma0 = a0 psi0 の推定方程式を組の表から解く。"""
    e1 = lambda a0, l: d1(rows, 1, a0, l)
    M = [[F(0)] * 2 for _ in range(2)]
    v = [F(0)] * 2
    for _, a0, l, a1, p, ey in rows:
        z = (1, l)
        r = a1 - e1(a0, l)
        for i in range(2):
            v[i] += p * z[i] * r * ey
            for j in range(2):
                M[i][j] += p * z[i] * r * a1 * z[j]
    det = M[0][0] * M[1][1] - M[0][1] * M[1][0]
    p11 = (M[1][1] * v[0] - M[0][1] * v[1]) / det
    p12 = (M[0][0] * v[1] - M[1][0] * v[0]) / det
    h = lambda a0: E(rows, lambda r: r[1] == a0, lambda r: r[5] - r[3] * (p11 + p12 * r[2]))
    return p11, p12, h(1) - h(0)


assert gest(base) == (F(1, 10), 0, F(14, 100))
assert E(base, lambda r: r[1] == 0, lambda r: r[5] - r[3] / F(10)) == F(43, 100)
assert P(base, lambda r: r[1] == 0 and r[3] == 1) * 1000 == 280
assert E(base, lambda r: r[1] == 0) * 500 == 243 and E(base, lambda r: r[1] == 1) * 500 == 307

# 演習B2
mod = joint(lambda u, l: F(2, 10) + F(6, 10) * l, extra=F(1, 10))
assert (cell(mod, 0, 1, 1), cell(mod, 1, 1, 1)) == (F(1, 2), F(575, 1000))
p11, p12, p0 = gest(mod)
assert (p11, p12, p0) == (F(1, 10), F(1, 10), F(14, 100))
assert truth(1, 1, F(1, 10)) - truth(0, 0, F(1, 10)) == F(28, 100) == p0 + p11 + p12 * pl1(mod, 1, 1)

# 演習C2：定数のモデルを当てはめた極限
e1 = lambda a0, l: d1(mod, 1, a0, l)
num = sum(p * (a1 - e1(a0, l)) * ey for _, a0, l, a1, p, ey in mod)
den = sum(p * (a1 - e1(a0, l)) * a1 for _, a0, l, a1, p, ey in mod)
c1 = num / den
h = lambda a0: E(mod, lambda r: r[1] == a0, lambda r: r[5] - r[3] * c1)
assert c1 == F(15, 100) and h(1) - h(0) == F(13, 100)
assert truth(1, 0, F(1, 10)) - truth(0, 0, F(1, 10)) == F(14, 100)


# 1時点の g 推定の極限
def one_time(e, tau, mu0):
    num = sum(F(1, 2) * ((e[x] * (1 - e[x])) * tau[x]) for x in half)
    den = sum(F(1, 2) * (e[x] * (1 - e[x])) for x in half)
    return num / den


assert one_time((F(1, 2), F(9, 10)), (2, 6), None) == F(52, 17)
assert abs(float(one_time((F(1, 2), F(8, 10)), (1, 6), None)) - 121 / 41) < 1e-12
e = (F(2, 10), F(8, 10))
mu0 = (0, 2)
m1 = sum(e[x] * (mu0[x] + 1) for x in half) / sum(e)
m0 = sum((1 - e[x]) * mu0[x] for x in half) / sum(1 - v for v in e)
assert (m1, m0, m1 - m0) == (F(26, 10), F(4, 10), F(22, 10))


# g-null の命題：2階差分は c=a0+a1 が0でなく a1≠0 なら0でない
def expit(x):
    return 1 / (1 + math.exp(-x))


rng = np.random.default_rng(1)
for _ in range(20000):
    al0, al1 = rng.uniform(-4, 4, 2)
    if abs(al0 + al1) < 0.05 or abs(al1) < 0.05:
        continue
    d2 = expit(al0 + 2 * al1) - 2 * expit(al0 + al1) + expit(al0)
    assert d2 * (al0 + al1) < 0
assert abs(expit(1) - 2 * expit(0) + expit(-1)) < 1e-12   # c=0 の例外

# 効果がない分布に2つのモデルを当てはめると、g-formula が一定にならない例
# A0∈{0,1,2} は等確率、L1 は P(L1=1|a0,u)、Y は U だけで決まる（A1 は L1 だけで決める）
cells, ww, yy = [], [], []
for u, a0, l, a1 in itertools.product(half, (0, 1, 2), half, half):
    pl = 0.2 + 0.5 * u + 0.15 * a0
    pa1 = 0.2 + 0.6 * l
    ww.append(0.5 / 3 * (pl if l else 1 - pl) * (pa1 if a1 else 1 - pa1))
    cells.append((1, a0, l, a1))
    yy.append(0.7 - 0.3 * u)
Xg, ww, yy = np.array(cells, float), np.array(ww), np.array(yy)
bg = np.linalg.solve((Xg * ww[:, None]).T @ Xg, (Xg * ww[:, None]).T @ yy)
pa0 = [0.45, 0.60, 0.75]
# ロジスティックの最尤（母集団版）をニュートン法で
al = np.zeros(2)
Z = np.array([[1, a] for a in (0, 1, 2)], float)
for _ in range(50):
    p = 1 / (1 + np.exp(-Z @ al))
    al += np.linalg.solve((Z * (p * (1 - p))[:, None]).T @ Z, Z.T @ (np.array(pa0) - p))
g0 = [bg[0] + bg[1] * a + bg[2] * expit(al[0] + al[1] * a) for a in (0, 1, 2)]
assert abs(bg[2]) > 0.05 and max(g0) - min(g0) > 1e-4
print("g-null demo values:", np.round(g0, 5))


# 不死時間（数値積分で別に確かめる）
def integ(f, a=0.0, b=60.0, n=600000):
    t = np.linspace(a, b, n + 1)
    v = f(t)
    return float(((v[1:] + v[:-1]) / 2).sum() * (b - a) / n)


for a, lam in ((1.0, 1.0), (2.0, 1.0), (0.5, 1.5)):
    S = lambda t: np.exp(-lam * t)
    pre_time = integ(lambda t: S(t) * np.exp(-a * t))
    pre_d = integ(lambda t: lam * S(t) * np.exp(-a * t))
    post_time = integ(lambda t: S(t) * (1 - np.exp(-a * t)))
    post_d = integ(lambda t: lam * S(t) * (1 - np.exp(-a * t)))
    assert abs(pre_d / pre_time - lam) < 1e-6 and abs(post_d / post_time - lam) < 1e-6
    # 群の分け方：治療群の人時は E[T 1{W<T}]
    tr_time = integ(lambda t: t * lam * S(t) * (1 - np.exp(-a * t)))
    tr_d = integ(lambda t: lam * S(t) * (1 - np.exp(-a * t)))
    un_time = integ(lambda t: t * lam * S(t) * np.exp(-a * t))
    un_d = integ(lambda t: lam * S(t) * np.exp(-a * t))
    assert abs((tr_d / tr_time) / (un_d / un_time) - lam / (a + 2 * lam)) < 1e-5

# ハザード 1→2 の反例
haz = lambda t: np.where(t < 1, 1.0, 2.0)
S = lambda t: np.where(t < 1, np.exp(-t), np.exp(-1 - 2 * (t - 1)))
tot_t = integ(S, 0, 1) + integ(S, 1, 40)
tot_d = integ(lambda t: haz(t) * S(t), 0, 1 - 1e-12) + integ(lambda t: 2 * S(t), 1, 40)
pre_t = integ(lambda t: S(t) * np.exp(-t), 0, 1) + integ(lambda t: S(t) * np.exp(-t), 1, 40)
pre_d = integ(lambda t: S(t) * np.exp(-t), 0, 1) + integ(lambda t: 2 * S(t) * np.exp(-t), 1, 40)
assert abs(tot_t - 0.8161) < 1e-3 and abs(tot_d - 1) < 1e-5
assert abs(pre_t - 0.4774) < 1e-4 and abs(pre_d - 0.5226) < 1e-4
ratio = ((tot_d - pre_d) / (tot_t - pre_t)) / (pre_d / pre_t)
assert abs(ratio - 1.29) < 0.005
assert abs((tot_d - pre_d) / (tot_t - pre_t) - 1.41) < 0.005 and abs(pre_d / pre_t - 1.09) < 0.006

# 演習A1〜A4
assert (15 * F(8, 10) + 11 * F(2, 10)) - (10 * F(1, 2) + 6 * F(1, 2)) == F(62, 10)
assert ipw(base, 1, 0) == F(57, 100) and ipw(base, 0, 1) == F(53, 100)
assert 168 * F(7, 10) + 15 * F(14, 5) == F(1596, 10) and 29 * F(14, 5) + 96 * F(7, 10) == F(1484, 10)
rec = [(1, None), (2, None), (4, 1), (6, 3), (7, 2)]
tr = [T for T, W in rec if W is not None]
un = [T for T, W in rec if W is None]
assert F(F(len(tr), sum(tr)), 1) / F(len(un), sum(un)) == F(9, 34)
pre = sum(T if W is None else W for T, W in rec)
post = sum(T - W for T, W in rec if W is not None)
assert F(len(tr), post) / F(len(un), pre) == F(27, 22)

# 演習B1
pv = {0: F(2, 10), 1: F(8, 10)}
ey = lambda a, v: a * (1 + 2 * v) + 3 * v
m = lambda a: sum((pv[v] if a else 1 - pv[v]) * ey(a, v) for v in half) / sum((pv[v] if a else 1 - pv[v]) for v in half)
assert (m(1), m(0)) == (5, F(6, 10))

# 演習B3：任意の人数の表で、重み＝g-formula
for _ in range(200):
    n = {k: int(rng.integers(1, 50)) for k in table}
    s = {k: int(rng.integers(0, n[k] + 1)) for k in table}
    for a0, a1 in itertools.product(half, half):
        na0 = sum(v for k, v in n.items() if k[0] == a0)
        naa = sum(v for k, v in n.items() if k[0] == a0 and k[2] == a1)
        wt = {l: F(naa, na0) / F(n[a0, l, a1], n[a0, l, 0] + n[a0, l, 1]) for l in half}
        lhs = sum(s[a0, l, a1] * wt[l] for l in half) / sum(n[a0, l, a1] * wt[l] for l in half)
        rhs = sum(F(s[a0, l, a1], n[a0, l, a1]) * F(n[a0, l, 0] + n[a0, l, 1], na0) for l in half)
        assert lhs == rhs

# 演習C1：逐次の二重ロバストの式（分母か回帰の片方が正しければ平均0）を全列挙で
q1 = {(a0, l): {a1: cell(base, a0, l, a1) for a1 in half} for a0 in half for l in half}
for a0, a1 in itertools.product(half, half):
    psi = truth(a0, a1)
    p0 = H
    p1 = {l: d1(base, a1, a0, l) for l in half}
    tq0 = gform(base, a0, a1)
    tq1 = {l: q1[a0, l][a1] for l in half}

    def phi_mean(pi0, pi1, qq0, qq1):
        tot = F(0)
        for _, b0, l, b1, p, ey_ in base:
            v = qq0 - psi
            if b0 == a0:
                v += (qq1[l] - qq0) / pi0
                if b1 == a1:
                    v += (ey_ - qq1[l]) / (pi0 * pi1[l])
            tot += p * v
        return tot

    wrong_q = (F(9, 10), {0: F(1, 10), 1: F(8, 10)})
    wrong_p = (F(3, 10), {0: F(6, 10), 1: F(1, 3)})
    assert phi_mean(p0, p1, *wrong_q) == 0
    assert phi_mean(*wrong_p, tq0, tq1) == 0
    assert phi_mean(*wrong_p, *wrong_q) != 0

# 設定B（数値実験）の (i) の極限
bset = joint(lambda u, l: F(2, 100) + F(96, 100) * l)
print("setting B naive limit:", float(mean_y(bset, 1, 1) - mean_y(bset, 0, 0)))
assert abs(float(mean_y(bset, 1, 1) - mean_y(bset, 0, 0)) + 0.13) < 0.005
for a0, a1 in itertools.product(half, half):
    assert gform(bset, a0, a1) == truth(a0, a1)

# 重みをつけた分布の分解（例の分布、nu1 = P(A1|A0)）
for a0, l, a1 in table:
    pw = P(base, lambda r: r[1:4] == (a0, l, a1)) * sw(base, a0, l, a1)
    assert pw == H * pl1(base, l, a0) * nu1(base, a1, a0)

# E[SW^2] と、割り付けが偏る設定
esw2 = lambda rows: sum(P(rows, lambda r: r[1:4] == k) * sw(rows, *k) ** 2 for k in table)
assert esw2(base) == F(154, 100)

# 引き去った結果の表と、L1 を P(L1|A0) で平均した値
for a0 in half:
    for l in half:
        for a1 in half:
            assert cell(base, a0, l, a1) - F(a1, 10) == cell(base, a0, l, 0)
    assert sum((cell(base, a0, l, 0) - F(14, 100) * a0) * pl1(base, l, a0) for l in half) == F(43, 100)

# 連続の例：乱数を使わず、同時正規の共分散の行列で回帰の係数を解く
# (L1, U) | A0 : L1 = -a0 + U + eL, Var L1 = 2, Cov(U, L1) = 1
# 独立な (U, eL)（分散 1）への係数で U と L1+a0 = U+eL を表し、傾き Cov/Var を計算する
load_u, load_l = (1, 0), (1, 1)
slope_u = F(sum(x * y for x, y in zip(load_u, load_l)), sum(x * x for x in load_l))
assert slope_u == F(1, 2)
for a0 in half:
    for l in (-1, 0, 2):
        for a1 in half:
            ey_ = a0 + a1 - l - 2 * slope_u * (l + a0)
            assert ey_ == -2 * l + a1
    for a1 in half:
        assert -2 * (-a0) + a1 == 2 * a0 + a1

# 割り付けが偏る設定の重み
assert P(bset, lambda r: r[1] == 0 and r[3] == 1) / P(bset, lambda r: r[1] == 0) == F(596, 1000)
assert abs(float(esw2(bset)) - 12.3) < 0.05
print("E[SW^2]:", float(esw2(base)), float(esw2(bset)))

# 重みを 10 で切り詰める（偏った割り付け）
def trunc(a0, a1, cap):
    num = den = F(0)
    for l in half:
        pr = P(bset, lambda r: r[1:4] == (a0, l, a1))
        w = min(sw(bset, a0, l, a1), cap)
        num += pr * w * cell(bset, a0, l, a1)
        den += pr * w
    return num / den


assert P(bset, lambda r: r[1:4] == (1, 0, 1)) * 1000 == 6 and P(bset, lambda r: r[1:4] == (1, 1, 1)) * 1000 == 196
assert abs(float(trunc(1, 1, 10)) - 0.61) < 0.005 and abs(float(trunc(0, 0, 10)) - 0.49) < 0.005
assert abs(float(trunc(1, 1, 10) - trunc(0, 0, 10)) - 0.127) < 0.001
assert trunc(1, 1, 10 ** 6) - trunc(0, 0, 10 ** 6) == F(24, 100)


# cumulative-dose MSM (reidai:10-cum)
from fractions import Fraction as _F
def _wls(ws, xs, ys):
    ws = [_F(w) for w in ws]; W = sum(ws); xb = sum(w*x for w, x in zip(ws, xs))/W; yb = sum(w*y for w, y in zip(ws, ys))/W
    b = sum(w*(x-xb)*(y-yb) for w, x, y in zip(ws, xs, ys))/sum(w*(x-xb)**2 for w, x in zip(ws, xs))
    return yb - b*xb, b
_ys = [_F(43,100), _F(53,100), _F(57,100), _F(67,100)]
assert _wls([220,280,280,220], [0,1,1,2], _ys) == (_F(43,100), _F(12,100))
assert _wls([1,1,1,1], [0,1,1,2], _ys) == (_F(43,100), _F(12,100))

# enshu:10-D1(b) の8通りの値と、系の後の E[H0]
_want = {0: [43, 49, 47, 53], 1: [57, 61, 63, 67]}
for a0 in half:
    got = [sum(cell(base, a0, l, g[l]) * pl1(base, l, a0) for l in half)
           for g in itertools.product(half, half)]
    assert got == [F(x, 100) for x in _want[a0]]
assert sum(P(base, lambda r: r[1:4] == (a0, l, a1)) * (cell(base, a0, l, a1) - F(1, 10) * a1 - F(14, 100) * a0)
           for a0, l, a1 in itertools.product(half, half, half)) == F(43, 100)

print("check_ch10: all assertions passed")
