"""第2章の数値・恒等式・反例の確認。本文の式を、数値の最小化・総当たり・数値積分など別の方法で確かめる。
不一致があれば assert で非0終了する。"""
import warnings

import numpy as np
from scipy import integrate, optimize, stats

rng = np.random.default_rng(2)
close = lambda a, b, tol=1e-8: np.testing.assert_allclose(a, b, rtol=tol, atol=tol)


def ridge(X, y, lam):
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)


def A(G, lam):
    return np.linalg.inv(G + lam * np.eye(len(G)))


# --- 2.1 相関 0.98 の数値と、楕円の図（相関 0.9） ---
G = np.array([[1, .98], [.98, 1]])
close(np.diag(np.linalg.inv(G)), [1 / 0.0396] * 2)
close(1 / (1 - .98**2), 25.2525, 1e-4)
G9 = np.array([[1, .9], [.9, 1]])
b0 = np.array([2, -.8])
b1 = np.linalg.solve(G9 + .1 * np.eye(2), G9 @ b0)
close(b1, [1.270, -0.130], 2e-3)
close(np.linalg.norm(b1), 1.277, 1e-3)
rss = lambda b: (b - b0) @ G9 @ (b - b0)
th = np.linspace(0, 2 * np.pi, 200001)
circ = np.linalg.norm(b1) * np.c_[np.cos(th), np.sin(th)]
d = circ - b0
close(np.min(np.einsum("ij,jk,ik->i", d, G9, d)), rss(b1), 1e-6)  # 円上の総当たりで接点
close([np.sqrt(rss(b1) / 1.9), np.sqrt(rss(b1) / .1)], [.231, 1.007], 3e-3)

# --- 解の公式・経路・球の上の最小（数値最小化と比べる。階数落ちを含む） ---
for n, p, rank in [(6, 3, 3), (6, 4, 2), (3, 5, 3)]:
    X = rng.standard_normal((n, rank)) @ rng.standard_normal((rank, p))
    y = rng.standard_normal(n)
    lam = .7
    J = lambda b: np.sum((y - X @ b) ** 2) + lam * np.sum(b**2)
    num = optimize.minimize(J, np.zeros(p), jac=lambda b: -2 * X.T @ (y - X @ b) + 2 * lam * b,
                            method="BFGS", options={"gtol": 1e-11}).x
    close(ridge(X, y, lam), num, 1e-6)
    close(X.T @ np.linalg.solve(X @ X.T + lam * np.eye(n), y), num, 1e-6)  # 双対
    Xa, ya = np.vstack([X, np.sqrt(lam) * np.eye(p)]), np.r_[y, np.zeros(p)]
    close(np.linalg.lstsq(Xa, ya, rcond=None)[0], num, 1e-6)
    close(ridge(X, y, 1e-7), np.linalg.pinv(X, rcond=1e-10) @ y, 1e-4)
    norms = [np.linalg.norm(ridge(X, y, l)) for l in np.logspace(-3, 3, 50)]
    assert np.all(np.diff(norms) < 0)

# --- 例題 ---
X = np.array([[2, 2], [1, 0], [0, 1]], float)
y = np.array([4, 3, 1], float)
close(np.linalg.lstsq(X, y, rcond=None)[0], [19 / 9, 1 / 9])
close(ridge(X, y, 1), [1.5, .5])
J = lambda b, l: np.sum((y - X @ b) ** 2) + l * np.sum(b**2)
close([J(np.array([19 / 9, 1 / 9]), 1), J(np.array([1.5, .5]), 1)], [506 / 81, 5.0])
G = X.T @ X
B = np.ones(2)
for lam, M_, nP in [(1, .36, 1.24), (0, 1 / 9 + 1, 2.0)]:
    a = A(G, lam)
    Mm = a @ (G + lam**2 * np.outer(B, B)) @ a
    close(np.trace(Mm), M_)
    close(np.trace(Mm @ G), nP)
    S = X @ a @ X.T
    T = np.sum((y - S @ y) ** 2) / 3
    close(T + 2 * np.trace(S) / 3, {1: 2.5 / 3 + 2.8 / 3, 0: 16 / 27 + 4 / 3}[lam])
close(A(G, 1), [[.3, -.2], [-.2, .3]])
close(A(G, 1) @ G @ A(G, 1), [[.17, -.08], [-.08, .17]])

# --- 相関 0.98、β=(1,1) の表 ---
G = np.array([[1, .98], [.98, 1]])
for lam, M_, nP in [(0, 50.505, 2.0), (.5, .477, .800)]:
    a = A(G, lam)
    Mm = a @ (G + lam**2 * np.ones((2, 2))) @ a
    close([np.trace(Mm), np.trace(Mm @ G)], [M_, nP], 2e-3)

# --- 偏り・共分散・MSE の式（全ての符号の誤差の総当たり：平均0、共分散 I） ---
import itertools
n = 5
X = rng.standard_normal((n, 3))
beta = np.array([1.0, -2, .5])
E = np.array(list(itertools.product([-1, 1], repeat=n)), float)
U, dd, Vt = np.linalg.svd(X, full_matrices=False)
al = Vt @ beta
for lam in [.1, 1, 10]:
    Bh = np.array([ridge(X, X @ beta + e, lam) for e in E])
    D = Bh - beta
    close(np.mean(np.sum(D**2, 1)), np.sum((lam**2 * al**2 + dd**2) / (dd**2 + lam) ** 2))
    close(np.mean(np.sum((D @ X.T) ** 2, 1)) / n,
          np.sum(dd**2 * (lam**2 * al**2 + dd**2) / (dd**2 + lam) ** 2) / n)
    S = X @ A(X.T @ X, lam) @ X.T
    cov = sum(np.mean((E @ S.T)[:, i] * E[:, i]) for i in range(n))
    close(cov, np.sum(dd**2 / (dd**2 + lam)))
    # 楽観（新しい誤差も総当たり）
    mu = X @ beta + rng.standard_normal(n)  # 線形でない平均
    fit = (mu + E) @ S.T
    err = np.mean([np.sum((mu + e2 - fit) ** 2, 1).mean() for e2 in E]) / n
    T = np.mean(np.sum((mu + E - fit) ** 2, 1)) / n
    close(err - T, 2 * np.trace(S) / n)

# --- 定理2.6：範囲内の乱数の問題で M0 - M_λ が正定値（境界 λ|β|^2=2σ^2 を含む） ---
for _ in range(3000):
    p = rng.integers(1, 5)
    X = rng.standard_normal((p + rng.integers(0, 4), p))
    beta = rng.standard_normal(p) * rng.uniform(.1, 3)
    s2 = rng.uniform(.1, 3)
    lam = 2 * s2 / (beta @ beta) * rng.choice([1.0, rng.uniform(.01, 1)])
    G = X.T @ X
    if np.linalg.cond(G) > 1e5:
        continue
    a = A(G, lam)
    diff = s2 * np.linalg.inv(G) - a @ (s2 * G + lam**2 * np.outer(beta, beta)) @ a
    assert np.linalg.eigvalsh(diff).min() > 0

# --- 方向ごとの条件と右微分 ---
for al_, d2 in [(2.0, 1.0), (.3, .5), (5, 4)]:
    Mj = lambda l: (l**2 * al_**2 + d2) / (d2 + l) ** 2
    h = 1e-6
    close((Mj(h) - Mj(0)) / h, -2 / d2**2, 1e-4)
    for l in np.linspace(.01, 5, 500):
        assert (Mj(l) < Mj(0)) == (l * (al_**2 - 1 / d2) < 2) or abs(l * (al_**2 - 1 / d2) - 2) < 1e-6
M2 = lambda l: (4 * l**2 + 1) / (1 + l) ** 2
close([M2(1), M2(2 / 3), M2(.25)], [1.25, 1, .8])
close(optimize.minimize_scalar(M2, bounds=(0, 3), method="bounded").x, .25, 1e-5)

# --- 反例：相関した誤差 ---
X = np.diag([1, .1])
V = np.array([[1, .5], [.5, 1]])
a_ = np.array([30, -1.0])
w0 = a_ @ np.linalg.inv(X)
wl = a_ @ A(X.T @ X, .01) @ X.T
close([w0 @ V @ w0, wl @ V @ wl], [700, 758.7], 1e-3)
close(wl @ V @ wl - w0 @ V @ w0, 58.75, 1e-3)

# --- データで選んだ λ の1次元の例 ---
def R(b):
    return integrate.quad(lambda t: (t**3 / (1 + t**2) - b) ** 2 * stats.norm.pdf(t - b), b - 12, b + 12, limit=400)[0]


for b, v in zip([0, 1, 2, 3, 5, 10], [.467, .784, 1.182, 1.245, 1.119, 1.030]):
    close(R(b), v, 1e-3)
    h = integrate.quad(lambda t: (3 * t**2 - 2) / (1 + t**2) ** 2 * stats.norm.pdf(t - b), b - 12, b + 12, limit=400)[0]
    close(R(b), 1 + h)  # スタインの等式を使った表示
assert R(0) < 1 < R(5)
assert stats.norm.cdf(-4) <= np.exp(-8) < .001 and stats.norm.cdf(1) - stats.norm.cdf(-1) >= .68
assert .68 / 37 - .002 > 0

# --- 信用区間の被覆確率 ---
half = 1.96 * np.sqrt(2)
for b, v in [(0, .994), (3, .41)]:
    close(stats.norm.cdf(half + b) - stats.norm.cdf(b - half), v, 2e-3)

# --- 事後分布（p=2 の格子上の数値積分と比べる） ---
X = rng.standard_normal((4, 2))
y = rng.standard_normal(4)
s2, t2 = .8, .5
g = np.linspace(-6, 6, 601)
B1, B2 = np.meshgrid(g, g, indexing="ij")
pts = np.stack([B1.ravel(), B2.ravel()], 1)
logw = -np.sum((y - pts @ X.T) ** 2, 1) / (2 * s2) - np.sum(pts**2, 1) / (2 * t2)
w = np.exp(logw - logw.max())
w /= w.sum()
m = w @ pts
close(m, ridge(X, y, s2 / t2), 1e-6)
close((pts - m).T @ ((pts - m) * w[:, None]), s2 * A(X.T @ X, s2 / t2), 1e-6)

# --- 切片と尺度 ---
x = np.array([1.0, 2, 3])
y = np.array([2.0, 3, 7])
f = lambda b, pen0, yy, xx, lam=2: np.sum((yy - b[0] - b[1] * xx) ** 2) + lam * (b[1] ** 2 + pen0 * b[0] ** 2)
opt = lambda *a: optimize.minimize(f, [0, 0], args=a, method="BFGS", options={"gtol": 1e-10}).x
close(opt(0, y, x), [1.5, 1.25], 1e-5)
close(opt(1, y, x), [9 / 22, 73 / 44], 1e-5)
close(opt(0, y + 10, x), [11.5, 1.25], 1e-5)
close(opt(1, y + 10, x)[1], 193 / 44, 1e-5)
close(opt(0, y, 10 * x)[1] * 10, 500 / 202, 1e-5)

# --- ソフトウェアの換算（scikit-learn があるときだけ比較） ---
try:
    import sklearn
    from sklearn.linear_model import ElasticNet, Ridge
    print("scikit-learn", sklearn.__version__)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for mdl in (Ridge(alpha=2), ElasticNet(alpha=2 / 3, l1_ratio=0, tol=1e-14, max_iter=100000)):
            mdl.fit(x[:, None], y)
            close([mdl.intercept_, mdl.coef_[0]], [1.5, 1.25], 1e-6)
except ImportError:
    print("scikit-learn なし：換算の比較は省略")

# --- 演習 ---
close(ridge(np.diag([2, .5]), np.array([4, 2.0]), 1), [1.6, .8])
close(ridge(np.array([[1, 2, 2.0]]), np.array([9.0]), 1e-9), [1, 2, 2], 1e-6)
close(10 - np.array([3, -1]) @ [2, .5], 4.5)
close((100 + .9899) / (.01 + .9899), 101, 1e-6)
xx, yy = np.array([0, 1, 2.0]), np.array([1, 2, 6.0])
c1, c10 = opt(0, yy, xx), opt(0, yy, 10 * xx)
close([c1[0] + c1[1] * 3, c10[0] + c10[1] * 30], [5.5, 1606 / 202], 1e-5)
# C2：直交計画で λ=p/|b|^2 のリスク < p（数値積分：|b|^2 は非心カイ二乗）
for p in [4, 5, 10]:
    for nc in [0.0, 1, 9, 50, 400]:
        dist = stats.chi2(p) if nc == 0 else stats.ncx2(p, nc)
        val = integrate.quad(lambda r: ((p - 4) * r + 2 * p**2) / (r + p) ** 2 * dist.pdf(r), max(0, p + nc - 40 * np.sqrt(2 * p + 4 * nc)), p + nc + 40 * np.sqrt(2 * p + 4 * nc),
                             limit=400, points=[p + nc])[0]
        risk = p - p * val
        assert risk < p
        Z = rng.standard_normal((200000, p))
        Z[:, 0] += np.sqrt(nc)
        r2 = np.sum(Z**2, 1, keepdims=True)
        bt = np.zeros(p); bt[0] = np.sqrt(nc)
        loss = np.sum((Z * r2 / (r2 + p) - bt) ** 2, 1)
        assert abs(loss.mean() - risk) < 4.5 * loss.std() / np.sqrt(len(loss))
# C2 (3)：p<=3 では |β| が大きいと |β|^2 (リスク-p) → p(4-p) > 0
for p in [1, 2, 3]:
    nc = 1e4
    w = 40 * np.sqrt(2 * p + 4 * nc)
    val = integrate.quad(lambda r: ((4 - p) * r - 2 * p**2) / (r + p) ** 2 * stats.ncx2.pdf(r, p, nc),
                         p + nc - w, p + nc + w, limit=400, points=[p + nc])[0]
    close(nc * p * val, p * (4 - p), 5e-3)

# --- 本文の残りの数値・恒等式 ---
# df（相関 0.98、λ=0.5）
G = np.array([[1, .98], [.98, 1]])
close(np.trace(G @ A(G, .5)), .837, 1e-3)
# 反例：相関した誤差の楽観（S は平均、ε=z(1,1)）
S = np.full((2, 2), .5)
one = np.ones(2)
close(np.sum(((np.eye(2) - S) @ one) ** 2), 0)  # T=0
close(np.mean([np.mean((e2 * one - e * (S @ one)) ** 2) for e in (-1, 1) for e2 in (-1, 1)]), 2)
close(2 * np.trace(S) / 2, 1)
# 反例：データで選んだ λ の自由度
for b in [0.0, 1, 3]:
    E_ = lambda h: integrate.quad(lambda t: h(t) * stats.norm.pdf(t - b), b - 12, b + 12, limit=400)[0]
    cov = E_(lambda t: (t - b) * t**3 / (1 + t**2))
    close(cov, E_(lambda t: (t**4 + 3 * t**2) / (1 + t**2) ** 2))
    close(cov - E_(lambda t: t**2 / (1 + t**2)), E_(lambda t: 2 * t**2 / (1 + t**2) ** 2))
# 反例：平均が0でない事前分布
X = rng.standard_normal((4, 2))
y = rng.standard_normal(4)
m0, lam = np.array([1.0, -1]), .7
num = optimize.minimize(lambda b: np.sum((y - X @ b) ** 2) + lam * np.sum((b - m0) ** 2), [0, 0],
                        method="BFGS", options={"gtol": 1e-10}).x
close(num - ridge(X, y, lam), lam * A(X.T @ X, lam) @ m0, 1e-5)
# 演習 B1（同じ列2本）
x, beta_, lam, s2 = np.array([1.0, 2, -1]), np.array([1.5, -.5]), .8, 1.3
X = np.c_[x, x]
s = x @ x
H = np.ones(2) @ A(X.T @ X, lam) @ X.T
close((H @ X @ beta_ - beta_.sum()) ** 2 + s2 * H @ H, (lam**2 * beta_.sum() ** 2 + 4 * s2 * s) / (2 * s + lam) ** 2)
y = rng.standard_normal(3)
close(ridge(X, y, lam), x @ y / (2 * s + lam) * np.ones(2))
# 演習 B2（G=d^2 I）
p, d2, s2, beta_ = 3, 2.0, 1.5, np.array([1.0, 2, -1])
nb = beta_ @ beta_
M = lambda l: (l**2 * nb + p * s2 * d2) / (d2 + l) ** 2
num = optimize.minimize_scalar(M, bounds=(0, 50), method="bounded").x
close(num, p * s2 / nb, 1e-5)
close(M(p * s2 / nb), p * s2 * nb / (d2 * nb + p * s2))
# 演習 B4（分散の式）
rho, lam = .6, .4
G = np.array([[1, rho], [rho, 1]])
V = A(G, lam) @ G @ A(G, lam)
for v, t in [(np.array([1, 1.0]), 1 + rho), (np.array([1, -1.0]), 1 - rho)]:
    close(v @ V @ v, 2 * t / (t + lam) ** 2)

# --- 切片があるときの偏り・分散・自由度（符号の誤差の総当たり） ---
n, lam, th0 = 6, .9, 2.0
X = rng.standard_normal((n, 3)) + 1.5
beta_ = np.array([1.0, -1, .5])
E = np.array(list(itertools.product([-1, 1], repeat=n)), float)
xbar = X.mean(0)
Xt = X - xbar
J = np.full((n, n), 1 / n)
H = A(Xt.T @ Xt, lam) @ Xt.T
Y = th0 + X @ beta_ + E
B = (Y - Y.mean(1, keepdims=True)) @ H.T
T0 = Y.mean(1) - B @ xbar
G = Xt.T @ Xt
a = A(G, lam)
Ml = a @ (G + lam**2 * np.outer(beta_, beta_)) @ a
close((B - beta_).T @ (B - beta_) / len(E), Ml)
S = J + Xt @ H
close(T0[:, None] + B @ X.T, Y @ S.T)
close(np.trace(S), 1 + np.trace(Xt @ H))
close(np.mean(np.sum((T0[:, None] + B @ X.T - th0 - X @ beta_) ** 2, 1)) / n,
      np.trace(Ml @ G) / n + 1 / n)
x0 = np.array([.3, -2, 1])
close(np.mean((T0 + B @ x0 - th0 - x0 @ beta_) ** 2), 1 / n + (x0 - xbar) @ Ml @ (x0 - xbar))

# C1：ベイズリスクの比較
G = X.T @ X
assert np.trace(A(G, 1.6)) < np.trace(np.linalg.inv(G))

print("check_ch02: OK")
