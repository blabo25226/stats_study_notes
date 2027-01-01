"""第1章の本文と解答の数値・有限の例・恒等式の確認。不一致なら非0で終わる。"""
import itertools
import math

import numpy as np


# ---------- ブーリアン：総当たり ----------
def states(d):
    return list(itertools.product((0, 1), repeat=d))


def sync_attractors(f, d):
    out = set()
    for s in states(d):
        seen = []
        while s not in seen:
            seen.append(s)
            s = f(s)
        out.add(frozenset(seen[seen.index(s):]))
    return out


def async_succ(f, s):
    fs = f(s)
    return [s[:i] + (fs[i],) + s[i + 1:] for i in range(len(s)) if fs[i] != s[i]]


def async_attractors(f, d):
    S = states(d)
    R = {}
    for s in S:
        seen, stack = {s}, [s]
        while stack:
            for t in async_succ(f, stack.pop()):
                if t not in seen:
                    seen.add(t)
                    stack.append(t)
        R[s] = frozenset(seen)
    # 到達集合の全要素が同じ到達集合をもつ集合が、出ていく矢印のない強連結成分
    return {R[s] for s in S if all(R[t] == R[s] for t in R[s])}


F = frozenset
toggle = lambda b: (1 - b[1], 1 - b[0])
assert sync_attractors(toggle, 2) == {F({(0, 0), (1, 1)}), F({(1, 0)}), F({(0, 1)})}
assert async_attractors(toggle, 2) == {F({(1, 0)}), F({(0, 1)})}

rep = lambda b: (1 - b[2], 1 - b[0], 1 - b[1])
table = {"000": "111", "001": "011", "010": "110", "011": "010", "100": "101", "101": "001", "110": "100", "111": "000"}
for k, v in table.items():
    assert rep(tuple(map(int, k))) == tuple(map(int, v))
ring = F(tuple(map(int, k)) for k in ("001", "011", "010", "110", "100", "101"))
assert sync_attractors(rep, 3) == {ring, F({(0, 0, 0), (1, 1, 1)})}
assert async_attractors(rep, 3) == {ring}
assert all(len(async_succ(rep, s)) == 1 for s in ring)
assert len(async_succ(rep, (0, 0, 0))) == 3 and len(async_succ(rep, (1, 1, 1))) == 3

act = lambda b: (b[1], b[0])
assert sync_attractors(act, 2) == {F({(0, 0)}), F({(1, 1)}), F({(1, 0), (0, 1)})}
assert async_attractors(act, 2) == {F({(0, 0)}), F({(1, 1)})}
neg = lambda b: (1 - b[1], b[0])
assert sync_attractors(neg, 2) == async_attractors(neg, 2) == {F(states(2))}

# すべての2遺伝子の写像と、乱数で選んだ3・4遺伝子の写像で、固定点の一致とアトラクターの存在
rng = np.random.default_rng(1)
for d, trials in ((2, None), (3, 2000), (4, 300)):
    S = states(d)
    maps = itertools.product(S, repeat=len(S)) if trials is None else (
        [S[i] for i in rng.integers(len(S), size=len(S))] for _ in range(trials))
    for m in maps:
        tab = dict(zip(S, m))
        f = tab.__getitem__
        att = async_attractors(f, d)
        assert len(att) >= 1
        assert {s for s in S if f(s) == s} == {next(iter(a)) for a in att if len(a) == 1}


# ---------- ODE：大きいヒル係数 ----------
def hp(x, th, n):
    x = max(x, 0.0)
    return x ** n / (th ** n + x ** n)


def newton(Fv, x, it=60):
    x = np.array(x, float)
    for _ in range(it):
        J = np.empty((len(x), len(x)))
        for j in range(len(x)):
            e = np.zeros(len(x)); e[j] = 1e-7
            J[:, j] = (Fv(x + e) - Fv(x - e)) / 2e-7
        x = x - np.linalg.solve(J, Fv(x))
    return x, J


def tog(n, k=2.0):
    return lambda x: np.array([k * (1 - hp(x[1], 1, n)) - x[0], k * (1 - hp(x[0], 1, n)) - x[1]])


prev = 9.0
for n in (4, 8, 16, 32):
    z, J = newton(tog(n), [2.0, 0.0])
    d = np.max(np.abs(z - [2, 0]))
    assert d < prev and max(np.linalg.eigvals(J).real) < 0
    prev = d
assert prev < 1e-6
z4 = newton(tog(4), [2.0, 0.1])[0]
print("toggle n=4 stable state", z4)
assert np.allclose(z4, [1.9996, 0.1177], atol=1e-4)
z, J = newton(tog(4), [1.0, 1.0])
assert np.allclose(z, [1, 1]) and max(np.linalg.eigvals(J).real) > 0
assert np.allclose(sorted(np.linalg.eigvals(J).real), [-3, 1], atol=1e-5)  # -1 ± n/2

# 自分を抑える遺伝子：平衡点は閾値に近づき、安定
prev = 9.0
for n in (1, 4, 16, 64, 256):
    lo, hi = 0.0, 3.0
    for _ in range(100):
        u = (lo + hi) / 2
        lo, hi = (u, hi) if 1.5 / (1 + u ** n) - u > 0 else (lo, u)
    assert abs(u - 1) <= prev
    prev = abs(u - 1)
assert prev < 0.01
for n in (1, 3, 10):  # 演習 A3：k/delta = 2 theta
    k, th, de = 3.0, 1.5, 1.0
    g = lambda x: k * th ** n / (th ** n + x ** n) - de * x
    assert abs(g(th)) < 1e-12
    assert abs((g(th + 1e-6) - g(th - 1e-6)) / 2e-6 - (-de - n * k / (4 * th))) < 1e-5

# 閾値を超えない自己活性化（演習 B2）：焦点 0.8 の近くに平衡点はない
for n in (20, 60, 200):
    xs = np.linspace(0.6, 0.95, 2000)
    assert all(0.8 * hp(x, 1, n) - x < -0.4 for x in xs)

# リプレッシレーターの安定の境目（α_H -> 1）
assert abs(1000 / 998 * (2 / 998) ** (1 / 1000) - 1) < 0.01

# 相互活性化（演習 C1）
for n in (3, 4, 8, 20):
    roots = [r.real for r in np.roots([1, -2] + [0] * (n - 2) + [1]) if abs(r.imag) < 1e-9 and r.real > 0]
    roots = sorted(roots)
    assert len(roots) == 2 and abs(roots[0] - 1) < 1e-8 and roots[1] > 2 * (n - 1) / n
    w = roots[1]
    gp = lambda u: 2 * n * u ** (n - 1) / (1 + u ** n) ** 2
    assert abs(gp(w) - n / (2 * w ** (n - 1))) < 1e-6 and gp(w) < 1 < gp(1.0)
    for s in np.linspace(0.05, 3, 20):
        x = np.array([s, 3.05 - s])
        for _ in range(20000):
            x = x + 0.005 * (2 * np.array([hp(x[1], 1, n), hp(x[0], 1, n)]) - x)
        assert min(np.max(np.abs(x - c)) for c in (0, 1, w)) < 1e-3

# 負の2遺伝子の輪（演習 B1）：収束と固有値
for n in (2, 4, 20):
    f = lambda x: np.array([2 * (1 - hp(x[1], 1, n)) - x[0], 2 * hp(x[0], 1, n) - x[1]])
    z, J = newton(f, [1.0, 1.0])
    assert np.allclose(np.linalg.eigvals(J).real, -1, atol=1e-4)
    for x0 in ([0, 0], [2, 0], [0, 2], [2, 2]):
        x = np.array(x0, float)
        for _ in range(40000):
            x = x + 0.001 * f(x)
        assert np.max(np.abs(x - z)) < 1e-4


# ---------- 定常分散：打ち切った生成行列を直接解く ----------
def telegraph(K, k, de, a, b, kappa, M):
    n = 2 * (M + 1)
    Q = np.zeros((n, n))
    idx = lambda g, m: g * (M + 1) + m
    for g in (0, 1):
        for m in range(M + 1):
            i = idx(g, m)
            if g and m < M:
                Q[i, idx(g, m + 1)] += K * k
            if m:
                Q[i, idx(g, m - 1)] += de * m
            Q[i, idx(1 - g, m)] += kappa * (b if g else a)
            Q[i, i] -= Q[i].sum()
    A = np.vstack([Q.T[:-1], np.ones(n)])
    rhs = np.zeros(n); rhs[-1] = 1
    pi = np.linalg.solve(A, rhs)
    m = np.tile(np.arange(M + 1), 2)
    mean = pi @ m
    return mean / K, (pi @ m ** 2 - mean ** 2) / K ** 2


for K, kap, a, b, k in ((1, 1, 1, 1, 10), (5, 2, 1, 3, 4), (10, 0.5, 2, 1, 3)):
    mean, var = telegraph(K, k, 1.0, a, b, kap, int(K * k + 12 * math.sqrt(K * k) + 20))
    p = a / (a + b)
    assert abs(mean - k * p) < 1e-8
    assert abs(var - (k * p / K + k ** 2 * p * (1 - p) / (kap * (a + b) + 1))) < 1e-7
assert abs((5 + 25 / 3) - 40 / 3) < 1e-12
m1, v1 = telegraph(1, 10, 1, 1, 1, 1, 80)
assert abs(v1 - 40 / 3) < 1e-7 and abs(v1 / m1 - 8 / 3) < 1e-7

# 演習 B3 の積分：差分の和（中点）と閉じた式
for t, de, c in ((1.0, 1.0, 5.0), (3.0, 0.5, 20.0)):
    N = 2000
    s = (np.arange(N) + 0.5) * t / N
    w = np.exp(-de * s)
    val = sum(w[i] * np.sum(w * np.exp(-c * np.abs(s[i] - s))) for i in range(N)) * (t / N) ** 2
    exact = 2 / (c - de) * ((1 - math.exp(-2 * de * t)) / (2 * de) - (1 - math.exp(-(de + c) * t)) / (de + c))
    assert abs(val - exact) < 1e-4 * exact

# 反例：誕生の率に上限がないと定常分布がない（λ_n=2n+1, μ_n=n）
term, ratios = 1.0, []
for n in range(1, 60):
    term *= (2 * (n - 1) + 1) / n
    ratios.append(term)
assert ratios[-1] > 1e10
# 双安定の例の零点
for z, v in ((0.1367, 0), (0.5, 0), (1.4633, 0)):
    assert abs(0.1 + 2 * z * z / (1 + z * z) - z) < 1e-4
# 合成の率の上限 f_+(z)<=2.1（命題の (H2) の確認）：格子と大きい値
for z in list(np.linspace(0.0, 50.0, 5001)) + [1e3, 1e6]:
    assert 0 < 0.1 + 2 * z * z / (1 + z * z) <= 2.1
print("check_ch01: OK")
