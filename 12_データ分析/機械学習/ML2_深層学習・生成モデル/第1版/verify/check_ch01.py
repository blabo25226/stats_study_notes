"""第1章の本文と解答の数値・有限の反例・恒等式を確かめる。不一致なら非0で終わる。

本文の式を写すだけにせず、素子の数は有限個の候補（素子の位置と向き）の総当たりと格子点の上の最小2乗、
1次式による最良近似は線形計画、恒等式は乱数の点で確かめる。素子の数の検査は候補の範囲の有限の検算で、
位置が任意の実数である網についての最小性は、本文の下界の証明による。
"""
from fractions import Fraction as F
from itertools import combinations, product

import numpy as np
from scipy import optimize

rng = np.random.default_rng(7)


def relu(z):
    return np.maximum(z, 0)


# ---- 冒頭の山と母数の個数 ----
x = np.linspace(-2, 4, 601)
hat = relu(x) - 2 * relu(x - 1) + relu(x - 2)
assert np.allclose(hat, np.clip(1 - np.abs(x - 1), 0, None))


def count(ds):
    return sum(ds[l] * (ds[l - 1] + 1) for l in range(1, len(ds)))


assert count([1, 3, 1]) == 10 and count([3, 5, 4, 2]) == 54
for d, m in product(range(1, 4), range(1, 5)):
    assert count([d, m, 1]) == m * (d + 2) + 1

# 非凸の例
loss = lambda w, v: (v * max(w, 0) - 1) ** 2
assert loss(1, 1) == 0 and loss(2, .5) == 0 and loss(1.5, .75) == 0.125 ** 2

# 並べ替えと正の倍数
W1, b1, W2 = rng.normal(size=(4, 3)), rng.normal(size=4), rng.normal(size=(2, 4))
P = np.eye(4)[rng.permutation(4)]
c = np.array([2.0, .5, 3.0, 1.7])
X = rng.normal(size=(3, 50))
f0 = W2 @ relu(W1 @ X + b1[:, None])
assert np.allclose(f0, (W2 @ P.T) @ relu(P @ W1 @ X + (P @ b1)[:, None]))
assert np.allclose(f0, (W2 / c) @ relu(c[:, None] * W1 @ X + (c * b1)[:, None]))

# ---- 必要な素子の数：小さい例の総当たり ----
# 折れる点 t、傾き s を整数で与え、幅 m の網（各素子は位置と向きと係数）で表せるかを調べる。
# 素子の位置を格子（折れる点とその間・外）から選び、係数と切片は最小2乗で解く。


def can_represent(t, s, m, interval=None):
    pts = sorted(set(t) | {-1.5, 0.5, 1.5, 4.0} | ({interval[0]} if interval else set()))
    lo, hi = interval if interval else (-8.0, 10.0)
    xs = np.linspace(lo, hi, 721)
    target = s[0] * xs + sum((s[i + 1] - s[i]) * relu(xs - t[i]) for i in range(len(t)))
    atoms = [relu(o * (xs - p)) for p in pts for o in (1, -1)]
    for combo in combinations(range(len(atoms)), m):
        A = np.column_stack([np.ones_like(xs)] + [atoms[i] for i in combo])
        coef = np.linalg.lstsq(A, target, rcond=None)[0]
        if np.max(np.abs(A @ coef - target)) < 1e-8:
            return True
    return False


def formula(t, s, interval=False):
    K = len(t)
    if K == 0:
        return 0 if s[0] == 0 else (1 if interval else 2)
    d = [s[i + 1] - s[i] for i in range(K)]
    ok = any(-sum(I) == s[0] for r in range(K + 1) for I in combinations(d, r))
    return K if ok else K + 1


def brute(t, s, interval=None):
    m = 0
    while not can_represent(t, s, m, interval):
        m += 1
        assert m <= len(t) + 2
    return m


cases = [((), (0,)), ((), (2,))]
for K in (1, 2, 3):
    ts = (0.0, 1.0, 3.0)[:K]
    for s in product((-2, -1, 0, 1, 2), repeat=K + 1):
        if all(s[i] != s[i + 1] for i in range(K)) and rng.random() < (1 if K < 3 else 0.12):
            cases.append((ts, s))
for t, s in cases:
    assert brute(t, s) == formula(t, s), (t, s)
    assert brute(t, s, (-0.5, 3.5)) == formula(t, s, True), (t, s, "interval")
print("unit-count cases checked:", len(cases))

# 例1.6
assert formula((0, 1), (-1, 0, 1)) == 2 and formula((0,), (-1, 1)) == 2
assert formula((0, 1, 2), (0, 1, -1, 0)) == 3
assert np.allclose(relu(-x) + relu(x - 1), np.where(x < 0, -x, np.where(x < 1, 0, x - 1)))

# ---- 折れ線の誤差、x^2 の下界、sqrt ----
xx = np.linspace(0, 1, 100001)
for n in (1, 3, 4, 10):
    h = 1 / n
    nodes = np.arange(n + 1) * h
    g = np.interp(xx, nodes, nodes ** 2)
    assert abs(np.max(g - xx ** 2) - h * h / 4) < 1e-9 and np.min(g - xx ** 2) > -1e-12
    assert np.max(np.abs(g - h * h / 8 - xx ** 2)) <= h * h / 8 + 1e-9
s = np.diff(np.array([0, 1, 4, 9, 16]) / 16) * 4
assert np.allclose(s, [.25, .75, 1.25, 1.75]) and np.allclose(np.r_[s[0], np.diff(s)], [.25, .5, .5, .5])
assert 15 ** 2 < 250 <= 16 ** 2
for h in (0.5, 0.01):
    t = np.linspace(0, h, 100001)
    assert abs(np.max(np.sqrt(t) - t / np.sqrt(h)) - np.sqrt(h) / 4) < 1e-6
# (H3) だけを外した反例 |x-1/2|, n=1
assert np.max(np.abs(np.interp(xx, [0, 1], [.5, .5]) - np.abs(xx - .5))) == .5
# 階段の関数：どの n でも折れ線の誤差は 1/2 以上
sx = np.linspace(-1, 1, 200001)
for n in range(1, 60):
    nd = np.linspace(-1, 1, n + 1)
    assert np.max(np.abs(np.interp(sx, nd, (nd > 0) * 1.0) - (sx > 0))) >= .499
# 長さ l の区間の1次式による最良近似は l^2/8（線形計画で解く）
for l in (0.3, 1.0, 2.0):
    t = np.linspace(1, 1 + l, 2001)
    A = np.column_stack([t, np.ones_like(t), -np.ones_like(t)])
    res = optimize.linprog([0, 0, 1], A_ub=np.vstack([A, np.column_stack([-t, -np.ones_like(t), -np.ones_like(t)])]),
                           b_ub=np.r_[t ** 2, -t ** 2], bounds=[(None, None)] * 3)
    assert abs(res.fun - l * l / 8) < 1e-6
# 例 x1 x2
u = np.linspace(0, 2, 4001)
v = np.linspace(-1, 1, 4001)
for n in (2, 7):
    for grid, lo in ((u, 0), (v, -1)):
        nodes = lo + np.arange(n + 1) * 2 / n
        err = np.max(np.abs(np.interp(grid, nodes, nodes ** 2 / 4) - grid ** 2 / 4))
        assert err <= 1 / (4 * n * n) + 1e-9

# ---- 反例 ----
for k in range(1, 6):
    a, b = 1 / (np.pi / 2 + 2 * np.pi * k), 1 / (3 * np.pi / 2 + 2 * np.pi * k)
    assert abs(np.sin(1 / a) - 1) < 1e-9 and abs(np.sin(1 / b) + 1) < 1e-9
# 多項式：K={0,1,2} で x^2,(x+1)^2,(x-1)^2 と定数が全部を表す
K3 = np.array([0., 1, 2])
A = np.column_stack([np.ones(3), K3 ** 2, (K3 + 1) ** 2, (K3 - 1) ** 2])
assert np.linalg.matrix_rank(A) == 3
assert np.allclose(((x + 1) ** 2 - (x - 1) ** 2) / 4, x)
# 次数の上限
assert np.linalg.matrix_rank(np.column_stack([np.ones(50)] + [(w * x[:50] + b) ** 2 for w, b in rng.normal(size=(20, 2))])) == 3

# 積を和に直す公式
al, be = rng.uniform(-9, 9, 100), rng.uniform(-9, 9, 100)
assert np.allclose(np.cos(al) * np.cos(be), (np.cos(al - be) + np.cos(al + be)) / 2)
assert np.allclose(np.sin(al) * np.sin(be), (np.cos(al - be) - np.cos(al + be)) / 2)
assert np.allclose(np.sin(al) * np.cos(be), (np.sin(al + be) + np.sin(al - be)) / 2)


# ---- テント写像 ----
def T(z):
    return np.where(z <= .5, 2 * z, 2 - 2 * z)


z = np.arange(2 ** 14 + 1) / 2 ** 14
for k in range(1, 8):
    y = z.copy()
    for _ in range(k):
        y = T(y)
    nodes = np.arange(2 ** k + 1) / 2 ** k
    assert np.allclose(np.interp(z, nodes, np.arange(2 ** k + 1) % 2), y)
    h1, h2 = relu(z), relu(z - .5)
    for _ in range(k - 1):
        q = 2 * h1 - 4 * h2
        h1, h2 = relu(q), relu(q - .5)
    assert np.allclose(2 * h1 - 4 * h2, y)
    assert count([1] + [2] * k + [1]) == 6 * k + 1
    slopes = np.diff(np.arange(2 ** k + 1) % 2) * 2 ** k
    delta = np.diff(slopes)
    assert slopes[0] == 2 ** k and np.all(np.abs(delta) == 2 ** (k + 1))
    assert formula(tuple(nodes[1:-1]), tuple(int(v_) for v_ in slopes), True) == 2 ** k if k <= 4 else True
assert count([1, 1024, 1]) == 3073 and 6 * 10 + 1 == 61
assert np.allclose(np.abs(T(T(T(z))) - .5).max(), .5)
# T^2 の浅い網、母数の個数
assert np.allclose(4 * relu(z) - 8 * relu(z - .25) + 8 * relu(z - .5) - 8 * relu(z - .75), T(T(z)))
assert (6 * 2 + 1, 3 * 4 + 1, 6 * 3 + 1, 3 * 8 + 1) == (13, 13, 19, 25)


# ---- データの補間（射影と幅 n-1） ----
def fit_net(t, y):
    order = np.argsort(t)
    t, y = t[order], y[order]
    s_ = np.diff(y) / np.diff(t)
    coef = np.r_[s_[:1], np.diff(s_)]
    return lambda q: y[0] + sum(c_ * relu(q - p) for c_, p in zip(coef, t[:-1])), len(coef)


for d, n in product((1, 2, 3, 5), (2, 4, 9)):
    pts = rng.integers(-3, 4, size=(n * 4, d))
    pts = np.unique(pts, axis=0)[:n].astype(float)
    if len(pts) < 2:
        continue
    y = rng.normal(size=len(pts))
    for lam in (0.7310, 1.618, 2.9):
        u_ = lam ** np.arange(d)
        t = pts @ u_
        if len(np.unique(np.round(t, 9))) == len(t):
            break
    g, width = fit_net(t, y)
    assert width == len(pts) - 1 and np.allclose(g(t), y)
q = np.array([0., 1, 2])
assert np.allclose(relu(q) - 2 * relu(q - 1), [0, 1, 0])
for R in (1, 10, 30):
    assert abs(4 * np.log1p(np.exp(-R))) > 0

# ---- 判別的であることの道具 r ----
r = relu(x) - relu(x - 1)
assert np.allclose(r, np.clip(x, 0, 1))

# ---- 遠くでの振る舞いと図の網 ----
nodes = np.linspace(0, 2 * np.pi, 9)
val = np.sin(nodes)
sl = np.diff(val) / np.diff(nodes)
coef = np.r_[sl[:1], np.diff(sl)]
net = lambda q: sum(c_ * relu(q - p) for c_, p in zip(coef, nodes[:-1]))
assert np.allclose(net(nodes), val) and abs(net(-3.2)) < 1e-12
assert abs(sl[-1] - 0.9003) < 5e-5 and abs(net(9.5) - 2.8964) < 5e-4
assert np.allclose(val[1:4], [0.7071, 1, 0.7071], atol=5e-5)

# ---- 演習 ----
f = lambda q: 1 + 2 * relu(3 * q - 1) - relu(-q + 2)
g = lambda q: 1 + relu(6 * q - 2) - relu(-3 * q + 6) / 3
assert np.allclose(f(x), g(x)) and f(1.0) == 4
assert 1 - 2 * relu(-3 * 1.0 + 1) - relu(-1.0 + 2) == 0
# A2
g = lambda q: -3 + 3 * relu(q) - 2 * relu(q - 1) + relu(3 - q)
assert g(0.) == 0 and g(1.) == 2 and g(3.) == 2
assert np.allclose(np.diff(g(np.array([-2., -1, .2, .8, 1.5, 2.5, 4, 5])))[::2] / [1, .6, 1, 1], [-1, 2, 0, 1])
assert formula((0, 1, 3), (-1, 2, 0, 1)) == 3 and brute((0., 1., 3.), (-1, 2, 0, 1)) == 3
# A3
g = lambda q: relu(q) / 4 + 1.5 * relu(q - .5)
err = np.max(np.abs(g(xx) - xx ** 3))
assert abs(err - 0.141) < 5e-4 and abs(err - (7 / 6 * np.sqrt(7 / 12) - .75)) < 1e-8
assert abs(1 / (6 * np.sqrt(12)) - 0.048) < 5e-4
assert 27 ** 2 < 750 <= 28 ** 2
# B2
nodes = [F(-1), F(-1, 2), F(1, 2), F(1)]
lam = [F(-2, 3), F(4, 3), F(-4, 3), F(2, 3)]
assert [sum(l * t ** k for l, t in zip(lam, nodes)) for k in range(4)] == [0, 0, 0, 1]
assert sum(abs(l) for l in lam) == 4
t = np.linspace(-1, 1, 200001)
assert abs(np.max(np.abs(t ** 3 - .75 * t)) - .25) < 1e-9
# C1
pts = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], float)
yv = np.array([0, 1, 1, 0], float)
assert np.allclose(1 - relu(1 - pts @ [1, 2]) - relu(pts @ [1, 2] - 2), yv)
assert np.allclose(1 - relu(1 - pts @ [1, 1]) - relu(pts @ [1, 1] - 1), yv)
A = np.column_stack([np.ones(4), pts])
assert np.linalg.lstsq(A, yv, rcond=None)[1][0] > .5
# 素子1個では無理：乱数の出発点からの最小化で損失が 0 に近づかない
best = min(optimize.minimize(lambda p: np.sum((p[0] + p[1] * relu(pts @ p[2:4] + p[4]) - yv) ** 2),
                             rng.normal(size=5) * 2, method="BFGS").fun for _ in range(200))
assert best > 0.3, best
# C2(2)
assert np.allclose(np.cos(3 * 0 + 1.2), np.cos(3 * 2 * np.pi + 1.2))
print("check_ch01: all assertions passed; best one-unit XOR loss =", round(float(best), 4))
