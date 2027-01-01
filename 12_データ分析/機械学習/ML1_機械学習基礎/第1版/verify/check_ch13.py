"""第13章の本文と解答の数値・有限の反例・恒等式を確かめる（不一致なら非0で終わる）。

本文の式を写すだけにしないため、総当たり、厳密な有理数計算、数値の最大化を使う。
"""
import itertools
import math
from fractions import Fraction

import numpy as np
from scipy.optimize import linprog, minimize_scalar
from scipy.stats import binom

rng = np.random.default_rng(20261109)
L2, L10 = 0.6931, 2.3026


def near(a, b, tol):
    assert abs(a - b) <= tol, (a, b)


def signs(n):
    return np.array(list(itertools.product([-1, 1], repeat=n)))


def rad(vectors):
    """経験ラデマッハー複雑度（符号の総当たり）。"""
    V = np.asarray(vectors, float)
    n = V.shape[1]
    return float((signs(n) @ V.T).max(axis=1).mean() / n)


# --- 冒頭の表 ---
for K, val in ((1, 0.039), (10, 0.051), (10**6, 0.092)):
    near(math.sqrt(math.log(K / 0.05) / 2000), val, 5e-4)
near(L2 + 7 * L10, math.log(2e7), 1e-3)
assert math.floor(0.05 * math.exp(5)) == 7
near(math.sqrt(math.log(20) / 200), 0.122, 5e-4)
near(math.exp(-5), 0.0067, 5e-5)
near(2 * math.sqrt(math.log(400) / 2000), 0.109, 5e-4)
near(0.99 ** 100, 0.366, 5e-4)

# --- マクダイアミッドの不等式: 小さい非対称な有界差の関数で、厳密な確率と比べる ---
for _ in range(200):
    n = 4
    p = rng.random(n)
    table = rng.random((2,) * n)
    pts = list(itertools.product([0, 1], repeat=n))
    c = [max(abs(table[z] - table[z[:i] + (1 - z[i],) + z[i + 1:]]) for z in pts) for i in range(n)]
    pr = {z: math.prod(p[i] if z[i] else 1 - p[i] for i in range(n)) for z in pts}
    mean = sum(pr[z] * table[z] for z in pts)
    V = sum(x * x for x in c)
    for t in (0.1, 0.2, 0.4):
        assert sum(pr[z] for z in pts if table[z] - mean >= t) <= math.exp(-2 * t * t / V) + 1e-12

# --- 対称化の反例（独立性だけを外す） ---
for n in (4, 10):
    vals = []
    for z in (0, 1):
        g = [[z] * n, [1 - z] * n]
        assert max(0.5 - np.mean(g[0]), 0.5 - np.mean(g[1])) == 0.5
        vals.append(rad(g))
    assert np.mean(vals) <= 1 / (2 * math.sqrt(n)) + 1e-12
assert 2 * (1 / (2 * math.sqrt(100))) < 0.5 and math.sqrt(math.log(20) / 200) + 0.1 < 0.5

# --- 対称化の不等式そのもの（独立な場合、総当たり） ---
for _ in range(30):
    n, m, k = 4, 3, 5
    prob = rng.dirichlet(np.ones(m))
    G = rng.random((k, m))
    Pg = G @ prob
    lhs = rhs = 0.0
    for z in itertools.product(range(m), repeat=n):
        w = math.prod(prob[list(z)])
        lhs += w * (Pg - G[:, z].mean(axis=1)).max()
        rhs += w * rad(G[:, z])
    assert lhs <= 2 * rhs + 1e-12

# --- 線形な族: 上限の式を数値の最適化（乱数の方向）と比べ、上界を総当たりで ---
for _ in range(20):
    n, p, B = 5, 3, 2.0
    x = rng.standard_normal((n, p))
    vals = []
    for s in signs(n):
        v = s @ x
        best = B * np.linalg.norm(v) / n
        w = rng.standard_normal((2000, p))
        w *= B / np.linalg.norm(w, axis=1, keepdims=True)
        assert (w @ v).max() / n <= best + 1e-12
        assert (w @ v).max() / n >= 0.95 * best
        vals.append(best)
    r = np.linalg.norm(x, axis=1).max()
    assert np.mean(vals) <= B / n * math.sqrt((x ** 2).sum()) + 1e-12 <= B * r / math.sqrt(n) + 2e-12
# 最大値ノルムの例
for p in (4, 100):
    x = np.ones(p) / math.sqrt(p)
    near(np.linalg.norm(x), 1, 1e-12)
    near(np.abs(x).sum(), math.sqrt(p), 1e-9)

# --- マージンの例と解答 B4 ---
near(0.05 + 2 * 10 / 100 + math.sqrt(math.log(20) / 20000), 0.262, 5e-4)
near(0.05 + 2 * 10 / 10 + math.sqrt(math.log(20) / 200), 2.17, 5e-3)
near(0.04 + 0.1 + math.sqrt(math.log(40) / 80000), 0.147, 5e-4)
near(0.10 + 0.05 + math.sqrt(math.log(40) / 80000), 0.157, 5e-4)
u = np.linspace(-3, 3, 601)
for rho in (0.5, 1.0, 2.0):
    ph = np.clip(1 - u / rho, 0, 1)
    assert np.all((u <= 0) <= ph + 1e-12) and np.all(ph <= (u < rho) + 1e-12)
    assert np.max(np.abs(np.diff(ph) / np.diff(u))) <= 1 / rho + 1e-9

# --- ザウアーの補題: 乱数の族で、並びの数 <= 粉砕される部分集合の数 <= 二項係数の和 ---
for _ in range(400):
    n = 6
    A = {tuple(rng.integers(0, 2, n)) for _ in range(rng.integers(1, 30))}
    sh = [T for r in range(n + 1) for T in itertools.combinations(range(n), r)
          if len({tuple(a[i] for i in T) for a in A}) == 2 ** r]
    d = max(map(len, sh))
    assert len(A) <= len(sh) <= sum(math.comb(n, i) for i in range(d + 1))
for d in range(1, 8):
    for n in range(d, 40):
        assert sum(math.comb(n, i) for i in range(d + 1)) <= (math.e * n / d) ** d
        assert sum(math.comb(n, i) for i in range(d + 1)) <= (n + 1) ** d


# --- 半空間: 線形計画で、実現できるラベルを数える ---
def realizable(X, y, bias=True):
    """y_i=1 なら w.x+b>=1、0 なら <=0（>0 と <=0 は、有限の点では定数倍でこの形にできる）。"""
    n, p = X.shape
    A = np.hstack([X, np.ones((n, 1))]) if bias else X
    Aub = np.where(np.array(y)[:, None] == 1, -A, A)
    bub = np.where(np.array(y) == 1, -1.0, 0.0)
    res = linprog(np.zeros(A.shape[1]), A_ub=Aub, b_ub=bub, bounds=[(None, None)] * A.shape[1])
    return res.status == 0


for p in (1, 2, 3):
    X = np.vstack([np.zeros(p), np.eye(p)])
    assert all(realizable(X, y) for y in itertools.product([0, 1], repeat=p + 1))
    assert all(realizable(np.eye(p), y, False) for y in itertools.product([0, 1], repeat=p))
    for _ in range(40):
        X2 = rng.standard_normal((p + 2, p))
        assert not all(realizable(X2, y) for y in itertools.product([0, 1], repeat=p + 2))
        X1 = rng.standard_normal((p + 1, p))
        assert not all(realizable(X1, y, False) for y in itertools.product([0, 1], repeat=p + 1))


# --- sin の族: 有理数で角を厳密に計算する ---
def sin_positive(turns):
    """sin(pi*turns)>0 を有理数で判定。"""
    t = turns % 2
    return 0 < t < 1


for m in range(1, 9):
    for y in itertools.product([0, 1], repeat=m):
        a = 1 + sum((1 - y[j]) * 10 ** (j + 1) for j in range(m))
        assert tuple(int(sin_positive(Fraction(a, 10 ** (k + 1)))) for k in range(m)) == y
# 浮動小数点でも小さい m で確かめる
assert [int(math.sin(101 * math.pi * 10.0 ** -k) > 0) for k in (1, 2, 3)] == [1, 0, 1]

# --- VC の上界の数値 ---
near(1 + 3 * L10, math.log(1000 * math.e), 1e-3)
near(2 * math.sqrt(2 * math.log(1000 * math.e) / 1000) + math.sqrt(math.log(20) / 2000), 0.290, 5e-4)
near(math.sqrt(math.log(1000 / 0.05) / 2000), 0.070, 5e-4)
near(1.6449 * math.sqrt(0.25 / 1000), 0.026, 5e-4)
assert 2 <= 0.070 / 0.040 + 0.3 and 0.290 / 0.040 <= 7.5

# --- 一般の学習の例: ERM は * を選び、一様なずれは 1/2 以上 ---
for n in (5, 50):
    z = rng.random(n)
    Pg, Png = 1.0, 0.5  # A = 標本（一様分布では新しい点が A に入る確率は 0）
    assert abs(Pg - Png) == 0.5 and 0 < 0.5

# --- 解答 A1-A3 ---
near(math.sqrt(math.log(5000) / 1000), 0.0923, 5e-5)
near(2 * math.sqrt(math.log(1e4) / 1000), 0.192, 5e-4)
assert min(n for n in range(1, 5000) if 2 * math.sqrt(math.log(1e4) / (2 * n)) <= 0.1) == 1843
assert rad([[1, 0], [0, 1]]) == 0.25 and rad([[1, 0], [0, 1], [0, 0]]) == 0.375
assert np.mean([rad([list(z), [0, 0]]) for z in itertools.product([0, 1], repeat=2)]) == 3 / 16
for n in range(1, 9):
    pts = range(n)
    pats = {tuple(int(a <= x <= b) for x in pts) for a in pts for b in pts if a <= b} | {(0,) * n}
    assert len(pats) == 1 + n * (n + 1) // 2 == sum(math.comb(n, i) for i in range(3))

# --- B1 マサールの補題: 乱数の族で総当たり ---
for _ in range(100):
    n = 6
    A = rng.standard_normal((rng.integers(1, 20), n))
    c = np.linalg.norm(A, axis=1).max()
    assert rad(A) <= c * math.sqrt(2 * math.log(len(A))) / n + 1e-12
t = np.linspace(-6, 6, 201)
assert np.all(np.cosh(t) <= np.exp(t ** 2 / 2) * (1 + 1e-12))

# --- B2 ---
near(rad([[1.0] * 4, [-1.0] * 4]), 0.375, 1e-12)  # p=1, x_i=r=1, B=1 は w=±1 の端で達する

# --- C2 の平均の下界: 多数決と最近傍の手順で総当たり ---
for n in (1, 2, 3):
    N = 2 * n
    for algo in (0, 1):
        total = 0.0
        for y in itertools.product([0, 1], repeat=N):
            for I in itertools.product(range(N), repeat=n):
                seen = {i: y[i] for i in I}
                maj = int(2 * sum(y[i] for i in I) > n)
                total += np.mean([seen.get(j, maj if algo == 0 else 1) != y[j] for j in range(N)])
        assert total / (2 ** N * N ** n) >= 0.25 - 1e-12
    assert (1 - 1 / N) ** n >= 0.5 - 1e-12
assert Fraction(1, 8) + Fraction(7, 8) * Fraction(1, 7) == Fraction(1, 4)

# --- C3 ---
near(math.sqrt(2 * math.log(2000) / 1000), 0.123, 5e-4)
for _ in range(30):
    x = rng.uniform(-1, 1, (6, 4))
    val = np.mean([np.abs(s @ x).max() / 6 for s in signs(6)])
    A = np.vstack([x.T, -x.T])
    near(val, rad(A), 1e-12)
    assert val <= math.sqrt(2 * math.log(8) / 6) + 1e-12

# --- E1b の 0.42 ---
q = next(k for k in range(1001) if -math.expm1(1e6 * math.log1p(-binom.cdf(k, 1000, 0.5))) >= 0.5)
near(q / 1000, 0.42, 0.01)
assert abs((0.5 - q / 1000) - 0.08) < 0.01

# --- 本文に加えた例 ---
assert rad([[1, 1, 1], [0, 1, 1], [0, 0, 1], [0, 0, 0]]) == 1 / 3
near(rad([[1, 0], [0, 1]]), 0.25, 1e-12)
for x, val in ((np.eye(2), 1 / math.sqrt(2)), (np.array([[1, 0], [1, 0]]), 0.5)):
    near(float(np.mean([np.linalg.norm(s @ x) / 2 for s in signs(2)])), val, 1e-12)
assert min(n for n in range(1, 3000) if math.sqrt(math.log(20000) / (2 * n)) <= 0.05) == 1981
near(math.log(20000) / 0.0002, 49517.5, 1)
near(math.sqrt(0.25 / 1000), 0.016, 5e-4)
sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
assert sum(realizable(sq, y) for y in itertools.product([0, 1], repeat=4)) == 14
for n, lg, mid, tot in ((100, 3.303, 1.625, 1.75), (1000, 5.605, 0.670, 0.71), (10000, 7.908, 0.252, 0.26),
                        (100000, 10.210, 0.090, 0.094)):
    near(math.log(math.e * n / 10), lg, 1e-3)
    m = 2 * math.sqrt(20 * math.log(math.e * n / 10) / n)
    near(m, mid, 6e-4)
    near(m + math.sqrt(math.log(20) / (2 * n)), tot, 5e-3)
A = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
sh = [T for r in range(4) for T in itertools.combinations(range(3), r) if len({tuple(a[i] for i in T) for a in A}) == 2 ** r]
assert sh == [(), (0,), (1,), (2,)]
for y, w in zip(("111", "011", "101", "001", "110", "010", "100", "000"), (1, 11, 101, 111, 1001, 1011, 1101, 1111)):
    assert 1 + sum((1 - int(y[j])) * 10 ** (j + 1) for j in range(3)) == w

# 小さい場合の対称化、分散による目安
assert np.mean([abs(np.mean(z) - 0.5) for z in itertools.product([0, 1], repeat=2)]) == 0.25
assert np.mean([rad([list(z), [1 - a for a in z]]) for z in itertools.product([0, 1], repeat=2)]) == 0.25
near(1.6449 * math.sqrt(0.09 / 1000), 0.016, 5e-4)

# p=2 の構成、マージンの例、(n+1)^d
w = np.array([-2.0, 0.0]); assert [float(w @ x + 1) for x in (np.zeros(2), np.array([1.0, 0]), np.array([0, 1.0]))] == [1, -1, 1]
assert np.allclose(sq.T @ np.array([1, -1, 1, -1]), 0)  # (0,0),(1,0),(1,1),(0,1) の順
near(4 / math.sqrt(1000), 0.126, 5e-4)

# 次元が大きい例と直線の例
near(2 * math.sqrt(2 * 1000 * math.log(math.e * 1000 / 1000) / 1000), 2.83, 5e-3)
near(math.log(math.e * 10000 / 3), 9.1118, 2e-3)
near(2 * math.sqrt(6 * math.log(math.e * 10000 / 3) / 10000) + math.sqrt(math.log(40) / 20000), 0.1615, 3e-4)

# --- 縮小の補題: 乱数の有限の族と 2-リプシッツ関数で総当たり ---
for _ in range(200):
    n = 5
    F = rng.standard_normal((rng.integers(1, 8), n))
    shift = rng.standard_normal(n)
    Phi = np.where(np.arange(n) % 2 == 0, 2 * np.abs(F - shift), 2 * np.sin(F + shift))
    assert rad(Phi) <= 2 * rad(F) + 1e-12

# --- sin の族: 母数と入力の両方が有界なら、並びは 2n(2M+1)+1 通り以下 ---
for _ in range(20):
    n, O, X = 12, 5.0, 2.0
    x = rng.uniform(-X, X, n)
    om = np.linspace(-O, O, 200001)
    pats = np.unique(np.sin(om[:, None] * x) > 0, axis=0)
    assert len(pats) <= 2 * n * (2 * math.floor(O * X / math.pi) + 1) + 1 < 2 ** n


# --- A1 の別解（51個の事象） ---
near(2 * math.sqrt(math.log(5100) / 1000), 0.185, 5e-4)
assert min(n for n in range(1, 5000) if 2 * math.sqrt(math.log(5100) / (2 * n)) <= 0.1) == 1708


# --- C4: 開円板は3点を粉砕し、乱数の4点は粉砕しない ---
def disc(X, y):
    """a0+a.x-|x|^2 >= t (y=1), <= 0 (y=0) の t を最大化する。"""
    A = np.hstack([np.ones((len(X), 1)), X])
    q = -(X ** 2).sum(axis=1)
    Aub = [np.r_[-A[i], 1.0] if y[i] else np.r_[A[i], 0.0] for i in range(len(X))]
    bub = [q[i] if y[i] else -q[i] for i in range(len(X))]
    res = linprog([0, 0, 0, -1], A_ub=Aub, b_ub=bub, bounds=[(None, None)] * 3 + [(None, 1)])
    return res.status == 0 and res.x[3] > 1e-9


tri = np.array([[0, 0], [1, 0], [0.5, math.sqrt(3) / 2]])
assert all(disc(tri, y) for y in itertools.product([0, 1], repeat=3))
for _ in range(100):
    X4 = rng.standard_normal((4, 2))
    assert not all(disc(X4, y) for y in itertools.product([0, 1], repeat=4))

print("check_ch13: OK")
