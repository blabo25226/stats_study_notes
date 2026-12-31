"""第12章の本文と解答の数値・反例・恒等式の検算。不一致なら非0で終わる。

式を写すだけでなく、総当たり、数値最適化、乱数の行列で確かめる。
"""
import itertools

import numpy as np
import sympy as sp
from scipy.optimize import minimize

rng = np.random.default_rng(12)
R = sp.Rational


def cov(X):
    Xc = X - X.mean(0)
    return Xc.T @ Xc / len(X)


def eig_desc(S):
    lam, U = np.linalg.eigh(S)
    return lam[::-1], U[:, ::-1]


def f(C, S):
    return np.linalg.slogdet(C)[1] + np.trace(np.linalg.solve(C, S))


def rec(X, b, V):
    P = V @ np.linalg.pinv(V)
    Y = X - b
    return ((Y - Y @ P) ** 2).sum(1).mean()


# --- PCA の定理：乱数の行列。射影と平行移動を数値最適化 ---
for _ in range(5):
    X = rng.standard_normal((12, 4)) @ rng.standard_normal((4, 4)) + rng.standard_normal(4)
    lam, U = eig_desc(cov(X))
    for q in (1, 2, 3):
        best = min(minimize(lambda t: rec(X, t[:4], t[4:].reshape(4, q)), rng.standard_normal(4 + 4 * q),
                            method="BFGS").fun for _ in range(3))
        assert abs(best - lam[q:].sum()) < 1e-6
        assert abs(rec(X, X.mean(0), U[:, :q]) - lam[q:].sum()) < 1e-10

# 正方形の反例
X = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], float)
assert np.allclose(cov(X), np.eye(2) / 2)
for th in rng.random(5) * np.pi:
    assert abs(rec(X, 0, np.array([[np.cos(th)], [np.sin(th)]])) - 0.5) < 1e-12

# 尺度の例
lam = sp.symbols("l")
M = sp.Matrix([[100, 5], [5, 1]])
assert sp.expand(M.charpoly(lam).as_expr() - (lam**2 - 101 * lam + 75)) == 0
top = (101 + sp.sqrt(9901)) / 2
assert abs(float(top) - 100.25) < 0.01 and abs(float((top - 100) / 5) - 0.050) < 0.001

# --- トレースの下界：乱数の C, S ---
for _ in range(2000):
    d = int(rng.integers(2, 6))
    A, B = rng.standard_normal((d, d)), rng.standard_normal((d, int(rng.integers(1, d + 1))))
    C, S = A @ A.T + 0.01 * np.eye(d), B @ B.T
    g, _v = eig_desc(C)
    l, _u = eig_desc(S)
    assert np.trace(np.linalg.solve(C, S)) >= (l / g).sum() - 1e-7


# --- 確率的 PCA：例題、A3、B4 を数値最適化で確かめる ---
def numeric_min(S, q, starts=8):
    d = len(S)

    def obj(t):
        W = t[:-1].reshape(d, q)
        return f(W @ W.T + np.exp(t[-1]) * np.eye(d), S)

    res = [minimize(obj, np.r_[rng.standard_normal(d * q), 0.0], method="BFGS", options={"gtol": 1e-9})
           for _ in range(starts)]
    b = min(res, key=lambda r: r.fun)
    W = b.x[:-1].reshape(d, q)
    return b.fun, W, np.exp(b.x[-1]), res


S = np.array([[5, 3, 0], [3, 5, 0], [0, 0, 1]], float)
val, W, s2, _ = numeric_min(S, 1)
assert abs(s2 - 1.5) < 1e-5 and np.allclose(np.abs(W[:, 0]), [np.sqrt(13) / 2] * 2 + [0], atol=1e-4)
assert np.allclose(W @ W.T + s2 * np.eye(3), [[4.75, 3.25, 0], [3.25, 4.75, 0], [0, 0, 1.5]], atol=1e-4)
assert abs(val - (np.log(8) + 2 * np.log(1.5) + 3)) < 1e-8

S = np.diag([6, 4, 1.5, 0.5])
val, W, s2, _ = numeric_min(S, 2)
assert abs(s2 - 1) < 1e-4 and np.allclose(W @ W.T, np.diag([5, 3, 0, 0]), atol=1e-3)
assert abs(val - (np.log(24) + 4)) < 1e-8

S = np.diag([3.0, 3, 1])
val, W, s2, _ = numeric_min(S, 1)
assert abs(val - (np.log(3) + 2 * np.log(2) + 3)) < 1e-8
for th in (0.0, 0.7, 2.0):
    u = np.array([np.cos(th), np.sin(th), 0])
    assert abs(f(2 * np.eye(3) + np.outer(u, u), S) - val) < 1e-8
assert abs(f(np.eye(3), np.eye(3)) - numeric_min(np.eye(3), 1)[0]) < 1e-8

# (H1) を外す：直線上の点
S = np.array([[1.0, 1], [1, 1]])
u, v = np.array([1, 1]) / np.sqrt(2), np.array([1, -1]) / np.sqrt(2)
vals = [f(2 * np.outer(u, u) + s * np.outer(v, v), S) for s in (1e-2, 1e-4, 1e-6)]
assert vals[0] > vals[1] > vals[2] and abs(vals[2] - (np.log(2) + 1 + np.log(1e-6))) < 1e-6

# C2：分散が既知
for _ in range(5):
    B = rng.standard_normal((4, 6))
    S = B @ B.T / 6
    l, U = eig_desc(S)
    for v in (0.3 * l[1], (l[0] + l[1]) / 2):
        def obj(t):
            W = t.reshape(4, 2)
            return f(W @ W.T + v * np.eye(4), S)

        best = min(minimize(obj, rng.standard_normal(8), method="BFGS").fun for _ in range(5))
        g = np.r_[np.maximum(l[:2], v), v, v]
        assert abs(best - (np.log(g) + l / g).sum()) < 1e-6

# --- 因子分析との違い ---
Sig = sp.Matrix([[4, 1, 1], [1, 2, 1], [1, 1, 2]])
assert Sig == sp.ones(3, 3) + sp.diag(3, 1, 1)
for vec, ev in (((2, 1, 1), 5), ((-1, 1, 1), 2), ((0, 1, -1), 1)):
    assert Sig * sp.Matrix(vec) == ev * sp.Matrix(vec)
assert abs(4 / np.sqrt(18) - 0.943) < 1e-3 and 18 < np.degrees(np.arccos(4 / np.sqrt(18))) < 20
# B5
S = np.array([[4.0, 1], [1, 2]])
assert np.allclose(np.outer([1, 1], [1, 1]) + np.diag([3, 1]), S)
l, U = eig_desc(S)
assert np.allclose(l, [3 + np.sqrt(2), 3 - np.sqrt(2)]) and abs(U[1, 0] / U[0, 0] - (np.sqrt(2) - 1)) < 1e-12
assert np.allclose(np.outer([1.5, 2 / 3], [1.5, 2 / 3]) + np.diag([7 / 4, 14 / 9]), S)

# --- M 段階（A2）：数値最適化でも同じ ---
x = np.array([0.0, 1, 3, 4])
r = np.array([[0.9, 0.8, 0.2, 0.1], [0.1, 0.2, 0.8, 0.9]]).T


def negQ(t):
    p = 1 / (1 + np.exp(-t[0]))
    pi, mu, s2 = np.array([p, 1 - p]), t[1:3], np.exp(t[3:])
    return -(r * (np.log(pi) - 0.5 * np.log(2 * np.pi * s2) - (x[:, None] - mu) ** 2 / (2 * s2))).sum()


t = minimize(negQ, [0.3, 0, 4, 0, 0], method="BFGS", options={"gtol": 1e-9}).x
assert np.allclose([1 / (1 + np.exp(-t[0])), t[1], t[2], np.exp(t[3]), np.exp(t[4])], [0.5, 0.9, 3.1, 1.29, 1.29],
                   atol=1e-5)


# --- 尤度の非有界性と、C1 の共通分散 ---
def mixll(X, pi, mu, Sig):
    d = X.shape[1]
    tot = 0
    for p in X:
        s = 0
        for w, m, C in zip(pi, mu, Sig):
            s += w * np.exp(-0.5 * (p - m) @ np.linalg.solve(C, p - m)) / np.sqrt((2 * np.pi) ** d * np.linalg.det(C))
        tot += np.log(s)
    return tot


X = np.array([[0.0], [1], [2], [3]])
a = [mixll(X, [0.5, 0.5], [X[0], [1.5]], [t * np.eye(1), np.eye(1)]) for t in (1e-2, 1e-4, 1e-8)]
assert a[0] < a[1] < a[2]
# (N) が壊れる：2本の平行な直線に乗る点
X = np.array([[0.0, 0], [1, 0], [2, 0], [0, 1], [3, 1]])
b = [mixll(X, [0.5, 0.5], [np.array([0.0, 0]), np.array([0.0, 1])], [np.diag([1, t])] * 2) for t in (1e-1, 1e-3, 1e-5)]
assert b[0] < b[1] < b[2]

# --- ε→0 の3つの仮定を外す例 ---
def em_step(x, mu, pi, eps):
    A = (x[:, None] - mu[None]) ** 2
    with np.errstate(divide="ignore"):
        L = np.log(pi) - A / (2 * eps)
    L -= L.max(1, keepdims=True)
    Rm = np.exp(L)
    Rm /= Rm.sum(1, keepdims=True)
    N = Rm.sum(0)
    return Rm, N, Rm.T @ x / np.where(N > 0, N, np.nan)


for eps in (1.0, 0.01):
    Rm, N, m = em_step(np.array([-1.0, 0, 1]), np.array([-1.0, 1]), np.array([0.5, 0.5]), eps)
    assert np.allclose(Rm[1], 0.5)
assert np.allclose(m, [-2 / 3, 2 / 3])
Rm, N, m = em_step(np.array([0.0, 1]), np.array([0.0, 1]), np.array([1.0, 0]), 0.01)
assert N[1] == 0
Rm, N, m = em_step(np.array([0.0, 1]), np.array([0.5, 3]), np.array([0.5, 0.5]), 0.01)
assert N[1] > 0 and abs(m[1] - 1) < 1e-10 and (9 - 0.25, 4 - 0.25) == (8.75, 3.75)


# --- k-means：総当たり ---
def brute(X, K):
    best = (np.inf, None)
    for c in itertools.product(range(K), repeat=len(X)):
        c = np.array(c)
        J = sum(((X[c == k] - X[c == k].mean(0)) ** 2).sum() for k in range(K) if np.any(c == k))
        if J < best[0] - 1e-12:
            best = (J, c)
    return best


X = np.array([[0.0, 0], [2, 0], [0, 1], [2, 1]])
assert abs(brute(X, 2)[0] - 1) < 1e-12
c = np.array([0, 0, 1, 1])
mu = np.array([[1.0, 0], [1, 1]])
D = ((X[:, None] - mu[None]) ** 2).sum(2)
assert np.array_equal(D.argmin(1), c) and D.min(1).sum() == 4
assert np.allclose(cov(X), np.diag([1, 0.25]))
# C3 の下界と K 組すべてを使うこと
for _ in range(20):
    X = rng.standard_normal((7, 3))
    l = eig_desc(cov(X))[0]
    vals = []
    for K in (2, 3):
        J, c = brute(X, K)
        assert J >= 7 * l[K - 1:].sum() - 1e-9 and len(set(c)) == K
        xb = X.mean(0)
        identity = ((X - xb) ** 2).sum() - sum((c == k).sum() * ((X[c == k].mean(0) - xb) ** 2).sum() for k in range(K))
        assert abs(identity - J) < 1e-9
        vals.append(J)
    assert vals[1] < vals[0]

# B1：一様分布の g を数値最適化
grid = (np.arange(200000) + 0.5) / 200000
for K in (1, 2, 3, 4):
    res = min((minimize(lambda m: ((grid[:, None] - m[None]) ** 2).min(1).mean(), rng.random(K),
                        method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-12, "maxiter": 3000})
               for _ in range(3)), key=lambda z: z.fun)
    assert abs(res.fun - 1 / (12 * K**2)) < 1e-6

# B2：極限
x0, mu = np.array([0.3, 1.0]), np.array([[0.0, 0], [2, 1], [0.3, 1]])
for pi, target in (([0.5, 0.3, 0.2], 0.0), ([0.6, 0.4, 0.0], 1.09)):
    a = ((x0 - mu) ** 2).sum(1)
    for eps in (1e-4, 1e-6):
        pos = np.array(pi) > 0
        m0 = a[pos].min()
        lp = -np.log(2 * np.pi * eps) + np.log(np.sum(np.array(pi)[pos] * np.exp(-(a[pos] - m0) / (2 * eps)))) - m0 / (2 * eps)
        assert abs(-2 * eps * lp - target) < 50 * eps

# B3
for a_, rho in ((2.0, 0.5), (10.0, 0.9)):
    l, U = eig_desc(np.array([[a_**2, rho * a_], [rho * a_, 1]]))
    th = np.arctan(U[1, 0] / U[0, 0])
    assert abs(np.tan(2 * th) - 2 * rho * a_ / (a_**2 - 1)) < 1e-10

# A1
X = np.array([[7.0, 5], [1, -1], [5, 1], [3, 3]])
assert np.allclose(X.mean(0), [4, 2]) and np.allclose(cov(X), [[5, 4], [4, 5]])
u = np.array([[1.0], [1]])
assert abs(rec(X, X.mean(0), u) - 1) < 1e-12 and abs(rec(X, 0, u) - 3) < 1e-12

# 寄与率の例
assert np.allclose(np.cumsum([6, 4, 1.5, 0.5]) / 12, [1 / 2, 5 / 6, 23 / 24, 1])
# 潜在変数の条件付き分布と、縮めた復元（同時正規分布の条件付けの公式と比べる）
for _ in range(5):
    B = rng.standard_normal((5, 8))
    S = B @ B.T / 8
    l, U = eig_desc(S)
    s2 = l[2:].mean()
    Q = np.linalg.qr(rng.standard_normal((2, 2)))[0]
    W = U[:, :2] * np.sqrt(l[:2] - s2) @ Q
    C_ = W @ W.T + s2 * np.eye(5)
    G = W.T @ W + s2 * np.eye(2)
    assert np.allclose(W.T @ np.linalg.inv(C_), np.linalg.solve(G, W.T))
    assert np.allclose(np.eye(2) - W.T @ np.linalg.solve(C_, W), s2 * np.linalg.inv(G))
    assert np.allclose(G, Q.T @ np.diag(l[:2]) @ Q)
    assert np.allclose(W @ np.linalg.solve(G, W.T), (U[:, :2] * (1 - s2 / l[:2])) @ U[:, :2].T)
# ロイド法の例題
x = np.array([0.0, 1, 3, 4, 10])
mu, Js = np.array([0.0, 1]), []
for _ in range(5):
    lab = np.abs(x[:, None] - mu).argmin(1)
    mu = np.array([x[lab == k].mean() for k in (0, 1)])
    Js.append(((x - mu[lab]) ** 2).sum())
assert np.allclose(Js, [45, 175 / 6, 68 / 3, 10, 10]) and np.allclose(mu, [2, 10])
# 観測尤度の勾配（差分と比べる）
x = rng.standard_normal(20)
mu = np.array([-0.5, 0.7])


def ll(m):
    return np.log((0.5 * np.exp(-((x[:, None] - m) ** 2) / 2) / np.sqrt(2 * np.pi)).sum(1)).sum()


w = np.exp(-((x[:, None] - mu) ** 2) / 2)
w /= w.sum(1, keepdims=True)
num = [(ll(mu + 1e-6 * e) - ll(mu - 1e-6 * e)) / 2e-6 for e in np.eye(2)]
assert np.allclose(num, (w * (x[:, None] - mu)).sum(0), atol=1e-6)

# 仮定を外す例：λ_q=λ̄ なら、回転 R を掛けても階数が落ちる（列は 0 とは限らない）
W = np.diag(np.sqrt([2.0, 0.0, 0.0]))[:, :2]
c_ = np.cos(np.pi / 4)
WR = W @ np.array([[c_, -c_], [c_, c_]])
assert np.linalg.matrix_rank(WR) == 1 and np.linalg.norm(WR[:, 1]) > 0.5
# B5(2)：w' が ±w でない例
w1 = np.array([1.5, 1 / 1.5])
assert np.allclose(np.outer(w1, w1) + np.diag([7 / 4, 14 / 9]), [[4, 1], [1, 2]])

print("check_ch12: all assertions passed")
