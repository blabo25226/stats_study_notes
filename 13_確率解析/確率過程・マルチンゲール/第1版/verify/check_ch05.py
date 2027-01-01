"""PR3 第5章の本文と解答の数値・有限の反例・恒等式の検算。不一致なら非0で終わる。"""
import itertools
import math
import sys
from fractions import Fraction as F

import numpy as np

fails = []


def check(name, cond):
    if not cond:
        fails.append(name)


def stationary(P):
    n = len(P)
    A = np.vstack([np.array(P, float).T - np.eye(n), np.ones(n)])
    b = np.r_[np.zeros(n), 1.0]
    return np.linalg.lstsq(A, b, rcond=None)[0]


def close(a, b, tol=1e-9):
    return np.allclose(a, b, atol=tol, rtol=0)


# 中心二項係数の上下の評価
c = 1.0
for n in range(1, 2000):
    c *= (2 * n - 1) / (2 * n)
    check(f"c_n {n}", 1 / (2 * math.sqrt(n)) - 1e-15 <= c <= 1 / math.sqrt(2 * n + 1) + 1e-15)
# lazy walk の p00 = c_n
for n in (1, 2, 5):
    dist = {0: F(1)}
    for _ in range(n):
        new = {}
        for x, pr in dist.items():
            for d, w in ((-1, F(1, 4)), (0, F(1, 2)), (1, F(1, 4))):
                new[x + d] = new.get(x + d, 0) + pr * w
        dist = new
    check("lazy", dist[0] == F(math.comb(2 * n, n), 4 ** n))

# 上がりやすいウォーク（大きい箱で打ち切って解く）
for p in (0.3, 0.7):
    N = 400
    A = np.eye(N)
    h = np.zeros(N)
    h[0] = 1
    k = np.zeros(N)
    for i in range(1, N - 1):
        A[i, i + 1] -= p
        A[i, i - 1] -= 1 - p
        k[i] = 1
    hs = np.linalg.solve(A, h)  # 右端は h=0
    if p > 0.5:
        check("hit h", close(hs[1:6], [((1 - p) / p) ** i for i in range(1, 6)]))
    else:
        ks = np.linalg.solve(A, k)
        check("hit k", close(ks[1:6], [i / (1 - 2 * p) for i in range(1, 6)], 1e-6))
        check("hit h=1", close(hs[1:6], 1))

# 巡回連鎖：固有値の絶対値、流れ、周期3
for p in (0.5, 0.7, 1.0):
    P = np.array([[0, p, 1 - p], [1 - p, 0, p], [p, 1 - p, 0]])
    ev = sorted(np.abs(np.linalg.eigvals(P)))
    check("cycle ev", close(ev[0] ** 2, 0.25 + 0.75 * (2 * p - 1) ** 2))
    check("cycle pi", close(stationary(P), 1 / 3))
    check("cycle flux", close((P[0, 1] - P[1, 0]) / 3, (2 * p - 1) / 3))
check("ev .37", close(0.25 + 0.75 * 0.16, 0.37))

# 2状態の p11^(n)、有限幾何収束、TV の縮小
a, b = 0.3, 0.45
P = np.array([[1 - a, a], [b, 1 - b]])
for n in range(8):
    check("two state", close(np.linalg.matrix_power(P, n)[0, 0], b / (a + b) + a / (a + b) * (1 - a - b) ** n))
rng = np.random.default_rng(1)
for _ in range(200):
    n = 4
    Q = rng.random((n, n)) * (rng.random((n, n)) < 0.6)
    Q += np.roll(np.eye(n), 1, 1) * 0.1
    Q[0, 0] += 0.1
    Q /= Q.sum(1, keepdims=True)
    pi = stationary(Q)
    r = next(r for r in range(1, 40) if (np.linalg.matrix_power(Q, r) > 0).all())
    eps = np.linalg.matrix_power(Q, r).min(0).sum()
    for m in (1, 3, 10, 25):
        tv = max(0.5 * np.abs(np.linalg.matrix_power(Q, m)[i] - pi).sum() for i in range(n))
        check("geom", tv <= (1 - eps) ** (m // r) + 1e-12)

# エーレンフェスト
for N in (4, 10):
    P = np.zeros((N + 1, N + 1))
    for i in range(N + 1):
        if i:
            P[i, i - 1] = i / N
        if i < N:
            P[i, i + 1] = (N - i) / N
    pi = np.array([math.comb(N, i) / 2 ** N for i in range(N + 1)])
    check("ehrenfest", close(pi @ P, pi))
    if N == 4:
        check("B3 even", close(np.linalg.matrix_power(P, 200)[0, 0], 1 / 8))
        avg = sum(np.linalg.matrix_power(P, m)[0, 0] for m in range(4000)) / 4000
        check("B3 avg", abs(avg - 1 / 16) < 1e-3)

# 2状態の漸近分散（a=0.1）
a = 0.1
lam = 1 - 2 * a
sig = 0.25 + 2 * sum(0.25 * lam ** k for k in range(1, 2000))
check("sigma2", close(sig, (1 - a) / (4 * a)) and close(sig, 2.25))

# A1
P = np.array([[0, 1, 0], [0, .5, .5], [.5, 0, .5]])
check("A1 pi", close(stationary(P), [.2, .4, .4]))
check("A1 p3", close(np.linalg.matrix_power(P, 3)[0, 0], .25))
check("A1 p4", np.linalg.matrix_power(P, 4)[0, 0] > 0)
# A2
P = np.zeros((5, 5))
P[0, 0] = P[0, 1] = .5
P[1, 0], P[1, 1] = 1 / 3, 2 / 3
P[2, 1], P[2, 2], P[2, 3] = .25, .5, .25
P[3, 4] = P[4, 3] = 1
for t in (0, .3, 1):
    pi = t * np.array([.4, .6, 0, 0, 0]) + (1 - t) * np.array([0, 0, 0, .5, .5])
    check("A2", close(pi @ P, pi))
# A3
P = np.array([[.8, .2], [.1, .9]])
for n in range(15):
    check("A3", close(np.linalg.matrix_power(P, n)[0, 0], 1 / 3 + 2 / 3 * .7 ** n))
check("A3 n", 2 / 3 * .7 ** 12 <= .01 < 2 / 3 * .7 ** 11)
# A4
pi = [F(1, 6), F(1, 3), F(1, 2)]
M = [[F(0)] * 3 for _ in range(3)]
for i in range(3):
    for j in range(3):
        if i != j:
            M[i][j] = F(1, 2) * min(F(1), pi[j] / pi[i])
    M[i][i] = 1 - sum(M[i])
check("A4", M == [[0, F(1, 2), F(1, 2)], [F(1, 4), F(1, 4), F(1, 2)], [F(1, 6), F(1, 3), F(1, 2)]])
# A5
adj = [[1, 2], [0, 2], [0, 1, 3], [2]]
P = np.zeros((4, 4))
for i, nb in enumerate(adj):
    P[i, nb] = 1 / len(nb)
check("A5", close(stationary(P), [.25, .25, .375, .125]))
# B1
for n in range(30):
    p1 = np.prod([(k + 1) / (k + 2) for k in range(n)])
    p3 = np.prod([1 - 1 / (k + 2) ** 2 for k in range(n)])
    check("B1", close(p1, 1 / (n + 1)) and close(p3, (n + 2) / (2 * (n + 1))))
# B2: HTH
states = list(itertools.product("HT", repeat=3))
P = np.zeros((8, 8))
for i, s in enumerate(states):
    for x in "HT":
        P[i, states.index(s[1:] + (x,))] += .5
check("B2 return", close(1 / stationary(P)[states.index(("H", "T", "H"))], 8))
k = np.linalg.solve(np.array([[.5, -.5, 0], [0, .5, -.5], [-.5, 0, 1]]), np.ones(3))
check("B2 wait", close(k, [10, 8, 6]))
# B5
p0, p1, p2 = .5, .2, .3
mu = p1 + 2 * p2
N = 600
P = np.zeros((N, N))
for i in range(N):
    for x, w in enumerate((p0, p1, p2)):
        P[i, min(max(i - 1, 0) + x, N - 1)] += w
check("B5", close(stationary(P)[0], 1 - mu, 1e-8))
# B6: pi=2x の独立 MH（格子）で密度の下からの評価
g = (np.arange(200) + .5) / 200
for x in g:
    check("B6", (np.minimum(1.0, g / x) >= 0.5 * 2 * g - 1e-12).all())
# 命題の (H1) を外した反例: prod_{n>=2}(1-n^-2)=1/2（部分積は (N+1)/(2N)）
_p = F(1)
for n in range(2, 200):
    _p *= 1 - F(1, n * n)
    check("harris product", _p == F(n + 1, 2 * n))
# B7
Q = rng.random((5, 5))
Q /= Q.sum(1, keepdims=True)
pi = stationary(Q)


def H(target):
    idx = [i for i in range(5) if i != target]
    sol = np.linalg.solve(np.eye(4) - Q[np.ix_(idx, idx)], np.ones(4))
    out = np.zeros(5)
    out[idx] = sol
    return out


i, j = 0, 3
# P_i(H_j < T_i)
others = [s for s in range(5) if s not in (i, j)]
u = np.linalg.solve(np.eye(3) - Q[np.ix_(others, others)], Q[others, j])
s = Q[i, j] + Q[i, others] @ u
check("B7", close(s, 1 / (pi[i] * (H(j)[i] + H(i)[j]))))
# C2: 周期のある連鎖でポアソン方程式と分散
P = np.array([[0, 1, 0], [.5, 0, .5], [0, 1, 0]])
pi = stationary(P)
f = np.array([1.0, 0, 2.0])
f -= pi @ f
g_ = np.linalg.lstsq(np.eye(3) - P, f, rcond=None)[0]
check("C2 solve", close((np.eye(3) - P) @ g_, f))
s2 = pi @ g_ ** 2 - pi @ (P @ g_) ** 2
# 分散の直接計算：n^-1 Var(sum f)
n = 4000
cov = [pi @ (f * (np.linalg.matrix_power(P, k) @ f)) for k in (0, 1, 2)]
var = n * cov[0] + 2 * sum((n - k) * cov[1 if k % 2 else 2] for k in range(1, n))
check("C2 var", abs(var / n - s2) < 2e-3)
# C4
for rho in (.1, .5, .9):
    V = lambda i: rho ** (-abs(i) / 2)
    for i in (1, 2, 7):
        ratio = (rho / 2 * V(i + 1) + .5 * V(i - 1) + (1 - rho) / 2 * V(i)) / V(i)
        check("C4", close(ratio, 1 - (1 - math.sqrt(rho)) ** 2 / 2))
    check("C4 zero", close(rho * V(1) + (1 - rho), math.sqrt(rho) + 1 - rho))
# cex:clt5 の評価
for d in (.5, .1, .01, .001):
    check("delta", (1 - d) ** (1 / d) >= .25 - 1e-12 and (1 - d) ** math.floor(1 / d) >= .25 - 1e-12)

print(f"failures: {len(fails)}", sorted(set(fails)))
if fails:
    sys.exit(1)


def extra():
    bad = []
    P = np.array([[.8, .2], [.3, .7]])
    if not np.allclose(P @ P, [[.7, .3], [.45, .55]]):
        bad.append("gene P2")
    if not np.allclose(stationary(P), [.6, .4]):
        bad.append("gene pi")
    k = np.linalg.solve(np.array([[.5, -.5], [-.5, 1]]), np.ones(2))
    if not np.allclose(k, [6, 4]):
        bad.append("HH")
    for c in (0.8, -0.5):
        s = 1 + 2 * sum(c ** k for k in range(1, 3000))
        if not np.isclose(s, (1 + c) / (1 - c)):
            bad.append("ar sigma")
        for x in np.linspace(-6, 6, 241):
            pv = 2 - c * c + c * c * x * x
            lam = (1 + c * c) / 2
            if pv > lam * (1 + x * x) + (2 * (1 - c * c) if abs(x) <= math.sqrt(3) else 0) + 1e-9:
                bad.append("drift")
    print(f"extra failures: {len(bad)}", sorted(set(bad)))
    return bad


if extra():
    sys.exit(1)


def cex_gap():
    """反例5.30（既約性）の格子による有限近似。状態は区間[-1,4]を幅1/20に分けた中点。"""
    m = 20
    xs = [(i + 0.5) / m for i in range(-m, 4 * m)]
    n = len(xs)
    pi = np.array([1.0 if (0 < x < 1 or 2 < x < 3) else 0.0 for x in xs])
    pi /= pi.sum()
    half = m // 2  # 提案の半幅 1/2
    P = np.zeros((n, n))
    for i in range(n):
        for j in range(max(0, i - half), min(n, i + half + 1)):
            a = 1.0 if pi[i] == 0 else min(1.0, pi[j] / pi[i])
            P[i, j] += a / (2 * half + 1)
        P[i, i] += 1 - P[i].sum()
    bad = []
    if P.min() < -1e-12 or not np.allclose(P.sum(1), 1):
        bad.append("stochastic")
    if not np.allclose(pi @ P, pi):
        bad.append("invariant")
    right = np.array([2 < x < 3 for x in xs])
    d = np.zeros(n)
    d[[i for i, x in enumerate(xs) if 0 < x < 1][3]] = 1
    for _ in range(3000):
        d = d @ P
        if d[right].sum() != 0 or 0.5 * np.abs(d - pi).sum() < 0.5 - 1e-9:
            bad.append("gap")
            break
    # [0,1] の中では収束する（欠けているのは2つの区間の行き来だけ）
    left = pi * np.array([0 < x < 1 for x in xs]) * 2
    if 0.5 * np.abs(d - left).sum() > 1e-6 or not np.all(np.diag(P) > 0):
        bad.append("block")
    print(f"cex_gap failures: {len(bad)}", bad)
    return bad


if cex_gap():
    sys.exit(1)
