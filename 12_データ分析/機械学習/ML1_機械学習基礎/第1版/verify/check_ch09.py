"""第9章の数値、反例、恒等式の検算。本文の式を写すだけでなく、数値の最小化、総当たり、
scikit-learn でも同じ結果になることを確かめる。不一致があれば非0で終わる。"""
import numpy as np
import sympy as sp
from scipy.optimize import minimize
from sklearn.svm import SVC

rng = np.random.default_rng(909)
COUNT = 0


def ok(cond, msg):
    global COUNT
    COUNT += 1
    assert cond, msg


def close(a, b, tol=1e-6):
    return np.allclose(a, b, atol=tol, rtol=0)


def hard(X, y):
    """ハードマージンを SLSQP で解く。"""
    p = X.shape[1]
    cons = {"type": "ineq", "fun": lambda z: y * (X @ z[:p] + z[p]) - 1,
            "jac": lambda z: np.c_[y[:, None] * X, y]}
    res = minimize(lambda z: 0.5 * z[:p] @ z[:p], np.zeros(p + 1), jac=lambda z: np.r_[z[:p], 0],
                   constraints=[cons], method="SLSQP", options={"ftol": 1e-13, "maxiter": 500})
    return res.x[:p], res.x[p]


def J(w, b, X, y, C):
    return 0.5 * np.dot(w, w) + C * np.maximum(0, 1 - y * (X @ w + b)).sum()


def dual(K, y, C):
    """双対を SLSQP で解く。"""
    n = len(y)
    Q = np.outer(y, y) * K
    res = minimize(lambda a: 0.5 * a @ Q @ a - a.sum(), np.full(n, min(C, 1) / 2) * 0, jac=lambda a: Q @ a - 1,
                   bounds=[(0, C)] * n, constraints=[{"type": "eq", "fun": lambda a: a @ y, "jac": lambda a: y}],
                   method="SLSQP", options={"ftol": 1e-14, "maxiter": 1000})
    return res.x, -res.fun


# ---- 冒頭の例 ----
X5 = np.array([[2, 2], [3, 1], [1, 0], [0, 1], [0, 0]], float)
y5 = np.array([1, 1, -1, -1, -1.0])
w, b = hard(X5, y5)
ok(close(w, [2 / 3, 2 / 3], 1e-6) and close(b, -5 / 3, 1e-6), "opening")
ok(close(y5 * (X5 @ np.array([2, 0.0]) - 3), [1, 3, 1, 3, 3]), "x1=1.5")
ok(close(y5 * (X5 @ np.array([2 / 3] * 2) - 5 / 3), [1, 1, 1, 1, 5 / 3]), "margins")
ok(close(np.linalg.norm([1.5, 1.5]) / 2, 3 / (2 * np.sqrt(2))) and close(1 / np.linalg.norm(w), 3 / (2 * np.sqrt(2))), "half dist")
# α の1径数族
for t in np.linspace(0, 2 / 9, 5):
    a = np.array([4 / 9 - t, t, 2 / 9 + t, 2 / 9 - t, 0])
    ok(a.min() >= -1e-15 and close(a @ y5, 0) and close((a * y5) @ X5, [2 / 3, 2 / 3]), "alpha family")
    v = (a * y5) @ X5
    ok(close(a.sum() - 0.5 * v @ v, 4 / 9), "dual value")
    ok(a.max() <= 4 / 9 + 1e-15, "C>=4/9")

# XOR は分離できない（線形計画の代わりに、乱数の総当たりでも分離がないことを見る）
Xx = np.array([[1, 0], [0, 1], [0, 0], [1, 1]], float)
yx = np.array([1, 1, -1, -1.0])
W = rng.standard_normal((200000, 3))
ok(not np.any(np.all((Xx @ W[:, :2].T + W[:, 2]).T * yx > 0, axis=1)), "xor")

# ---- 恒等式 eq:09-gap ----
for _ in range(100):
    n, p = 6, 3
    X = rng.standard_normal((n, p))
    y = np.array([1, 1, 1, -1, -1, -1.0])
    C = rng.uniform(0.2, 3)
    a = np.zeros(n)
    a[:3] = rng.uniform(0, C, 3)
    a[3:] = rng.permutation(a[:3])
    w, b, xi = rng.standard_normal(p), rng.standard_normal(), rng.standard_normal(n)
    v = (a * y) @ X
    lhs = 0.5 * w @ w + C * xi.sum() - (a.sum() - 0.5 * v @ v)
    rhs = 0.5 * (w - v) @ (w - v) + a @ (y * (X @ w + b) - 1 + xi) + (C - a) @ xi
    ok(close(lhs, rhs, 1e-9), "gap identity")

# ---- 解の存在、双対、3分類、b の区間（乱数の問題） ----
for trial in range(30):
    n = 12
    y = np.repeat([1.0, -1.0], 6)
    X = rng.standard_normal((n, 2)) + 0.7 * y[:, None]
    C = float(rng.choice([0.1, 1.0, 5.0]))
    m = SVC(C=C, kernel="linear", tol=1e-12).fit(X, y)
    w, b = m.coef_[0], m.intercept_[0]
    a = np.zeros(n)
    a[m.support_] = np.abs(m.dual_coef_[0])
    v = (a * y) @ X
    ok(close(J(w, b, X, y, C), a.sum() - 0.5 * v @ v, 1e-5), "strong duality")
    yf = y * (X @ w + b)
    ok(np.all(yf[a < 1e-9] >= 1 - 1e-5), "case0")
    ok(np.all(yf[a > C - 1e-9] <= 1 + 1e-5), "caseC")
    free = (a > 1e-7) & (a < C - 1e-7)
    ok(close(yf[free], 1, 1e-5), "free")
    r = y - X @ w
    lo = ((a < 1e-9) & (y > 0)) | ((a > C - 1e-9) & (y < 0))
    up = ((a < 1e-9) & (y < 0)) | ((a > C - 1e-9) & (y > 0))
    ok(lo.any() and up.any() and r[lo].max() <= b + 1e-5 and b <= r[up].min() + 1e-5, "b interval")

# ---- 例 b の区間と α=C で余白の上 ----
X2, y2 = np.array([[-1.0], [1.0]]), np.array([-1.0, 1.0])
for C, w0, lo, hi in [(0.25, 0.5, -0.5, 0.5), (0.5, 1.0, 0.0, 0.0), (2.0, 1.0, 0.0, 0.0)]:
    best = J(np.array([w0]), lo, X2, y2, C)
    ok(close(J(np.array([w0]), hi, X2, y2, C), best), "flat b")
    for ww in np.linspace(0, 2, 201):
        for bb in np.linspace(-1.5, 1.5, 301):
            val = J(np.array([ww]), bb, X2, y2, C)
            if val < best - 1e-9:
                raise AssertionError("grid found lower")
    ok(J(np.array([w0]), hi + 0.01, X2, y2, C) > best and J(np.array([w0]), lo - 0.01, X2, y2, C) > best, "interval end")

# ---- XOR を2次のカーネルで ----
Xq = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]], float)
yq = Xq[:, 0] * Xq[:, 1]
Kq = (Xq @ Xq.T + 1) ** 2
ok(close(Kq, 8 * np.eye(4) + 1), "gram xor")
a, val = dual(Kq, yq, 10)
ok(close(a, 1 / 8, 1e-5) and close(val, 1 / 4), "xor dual")
for x in rng.standard_normal((10, 2)):
    ok(close(np.sum(yq / 8 * (Xq @ x + 1) ** 2), x[0] * x[1], 1e-9), "xor f")
ok(close(np.full(4, 1 / 8) @ (np.outer(yq, yq) * Kq) @ np.full(4, 1 / 8), 0.5), "norm")

# ---- 正定値性 ----
for _ in range(50):
    X = rng.standard_normal((8, 3))
    A, B = rng.standard_normal((8, 3)), rng.standard_normal((8, 8))
    G1, G2 = A @ A.T, B @ B.T
    ok(np.linalg.eigvalsh(G1 * G2).min() > -1e-8, "schur")
    ok(np.linalg.eigvalsh((X @ X.T + 0.5) ** 3).min() > -1e-7, "poly")
    d2 = ((X[:, None] - X[None]) ** 2).sum(-1)
    ok(np.linalg.eigvalsh(np.exp(-d2 / 2)).min() > -1e-10, "gauss")
# 積の期待値の式をモンテカルロでも確かめる
A = np.array([[1, 0.5], [0.5, 1]])
B = np.array([[2, -0.6], [-0.6, 1]])
U = rng.multivariate_normal([0, 0], A, 400000)
V = rng.multivariate_normal([0, 0], B, 400000)
ok(close((U * V).T @ (U * V) / 400000, A * B, 0.05), "schur mc")

# ---- 表現定理の反例と非存在の例 ----
def Jflat(w):
    return (w[0] - 0.5) ** 2 + max(0, np.linalg.norm(w) - 1)


ok(Jflat(np.array([0.5, 0.5])) == 0 and Jflat(np.array([0.5, 0])) == 0, "flat minimizers")
ts = np.r_[np.linspace(-3, 0, 1000), np.logspace(-8, 0.5, 1000)]
vals = np.where(ts <= 0, 1.0, ts) + ts ** 2
ok(vals.min() > 0 and vals.min() < 1e-7, "no minimizer")

# ---- カーネル Ridge と ガウス過程 ----
Kmin = lambda s, t: np.minimum(s[:, None], t[None, :])
x = np.array([0.5, 1.0])
yk = np.array([1.0, 0.0])
lam = 0.5
K = Kmin(x, x)
res = minimize(lambda d: ((yk - K @ d) ** 2).sum() + lam * d @ K @ d, np.zeros(2), tol=1e-12)
ok(close(res.x, [1.2, -0.4], 1e-5), "krr c")
ok(close(K @ np.array([1.2, -0.4]), [0.4, 0.2]), "krr fit")
k1 = Kmin(np.array([1.0]), x)[0]
ok(close(1 - k1 @ np.linalg.solve(K + lam * np.eye(2), k1), 0.3), "gp var")
# 同時分布から精度行列を使って条件付き分布を出す（別の方法）
for tau2, s2 in [(1.0, 0.5), (2.0, 0.3)]:
    z = np.array([0.5, 1.0, 0.8])
    Sig = tau2 * Kmin(z, z)
    full = np.zeros((3, 3))
    full[:2, :2] = Sig[:2, :2] + s2 * np.eye(2)
    full[2, 2] = Sig[2, 2]
    full[2, :2] = full[:2, 2] = Sig[2, :2]
    P = np.linalg.inv(full)
    mean, var = -P[2, :2] @ yk / P[2, 2], 1 / P[2, 2]
    lm = s2 / tau2
    kk = Kmin(z[2:], x)[0]
    ok(close(mean, kk @ np.linalg.solve(K + lm * np.eye(2), yk)), "gp mean")
    ok(close(var, tau2 * (0.8 - kk @ np.linalg.solve(K + lm * np.eye(2), kk))), "gp var2")
# 独立でない雑音
f = rng.standard_normal(400000)
Y = f + 2 * f
ok(close(np.dot(f, Y) / np.dot(Y, Y), 1 / 3, 1e-9), "noise dependent slope")
# 係数の2乗和
ok(close(np.mean(rng.standard_normal(10 ** 6) ** 2), 1, 0.01), "slln")
# 切片なしの線形カーネルは Ridge の双対の形
X = rng.standard_normal((5, 8))
yy = rng.standard_normal(5)
b1 = np.linalg.solve(X.T @ X + 0.7 * np.eye(8), X.T @ yy)
ok(close(b1, X.T @ np.linalg.solve(X @ X.T + 0.7 * np.eye(5), yy), 1e-9), "ridge dual")

# ---- 単位行列の極限 ----
yb = np.array([1, 1, 1, -1.0, 1, -1, 1])
n = len(yb)
a, _ = dual(np.eye(n), yb, 2.0)
ok(close(a, 1 - yb * yb.mean(), 1e-5), "memo alpha")
Xm = rng.uniform(-1, 1, (n, 2))
m = SVC(C=2, kernel="rbf", gamma=1 / (2 * 1e-3 ** 2), tol=1e-10).fit(Xm, yb)
ok(close(m.decision_function(Xm), yb, 1e-6) and close(m.decision_function([[9, 9]]), yb.mean(), 1e-6), "memo svc")

# ---- 半正定値でない類似度 ----
q2 = lambda a: 2 * a - 0.5 * (np.array([a, -a]) @ np.array([[0, 1], [1, 0]]) @ np.array([a, -a]))
ok(close(q2(0.7), 1.4 + 0.49) and q2(0.5) < (q2(0) + q2(1)) / 2, "convex 2pt")
K3 = np.array([[1, 4, 2], [4, 1, 1.9], [2, 1.9, 1]])


def q3(a, b):
    c = np.array([a, b, -(a + b)])
    return 2 * a + 2 * b - 0.5 * c @ K3 @ c


for a, b in rng.uniform(0, 1, (20, 2)):
    ok(close(q3(a, b), 2 * a + 2 * b + a * a - 1.1 * a * b + 0.9 * b * b, 1e-9), "q3 formula")
grid = [(i / 200, j / 200) for i in range(201) for j in range(201 - i)]
vals = {g: q3(*g) for g in grid}
ok(close(max(vals.values()), 3) and close(q3(0, 1), 2.9), "global")
ok(all(v < 2.9 for g, v in vals.items() if 0 < abs(g[0]) + abs(g[1] - 1) < 0.05), "local max")

# ---- 演習 ----
ok(close(abs(-12) / 5, 12 / 5) and close((12 + 20 - 12) / 5, 4) and close(np.hypot(4, 5) / 2, np.sqrt(41) / 2), "A1")
w, b = hard(np.array([[0, 0], [4, 5.0]]), np.array([-1.0, 1]))
ok(close(1 / np.linalg.norm(w), np.sqrt(41) / 2, 1e-5) and close(b / w[0] * 4, -20.5, 1e-4), "A1(3)")
XA = np.array([[3], [1], [-1], [0.5], [-0.5]])
yA = np.array([1, 1, -1, 1, -1.0])
m = SVC(C=0.5, kernel="linear", tol=1e-10).fit(XA, yA)
ok(close(m.coef_[0], 1, 1e-6) and close(m.intercept_, 0, 1e-6), "A2")
aA = np.array([0, 0.25, 0.25, 0.5, 0.5])
ok(close(aA @ yA, 0) and close((aA * yA) @ XA, 1) and close(J(np.array([1.0]), 0, XA, yA, 0.5), 1)
   and close(aA.sum() - 0.5, 1), "A2 alpha")
ok(close(1 / (2 * 200 * 0.01), 0.25), "A3")
x = np.array([0.25, 0.75])
K = Kmin(x, x)
c = np.linalg.solve(K + 0.25 * np.eye(2), [1, 2])
ok(close(c, [8 / 7, 12 / 7]) and close(K @ c, [5 / 7, 11 / 7]), "A3 krr")
XB = np.array([[0, 2], [2, 2], [1, 0], [1, -1.0]])
yB = np.array([1, 1, -1, -1.0])
w, b = hard(XB, yB)
ok(close(w, [0, 1], 1e-6) and close(b, -1, 1e-6), "B1")
for _ in range(20):
    a0 = rng.uniform(0, 1, 4)
    res = minimize(lambda a: 0.5 * np.sum(((a * yB) @ XB) ** 2) - a.sum(), a0, bounds=[(0, 1)] * 4,
                   constraints=[{"type": "eq", "fun": lambda a: a @ yB}], method="SLSQP", options={"ftol": 1e-14})
    ok(close(res.x, [0.25, 0.25, 0.5, 0], 1e-4) and close(-res.fun, 0.5), "B1 dual")
XC = np.array([[-1], [1], [1.0]])
yC = np.array([-1, 1, 1.0])
ws, bs = np.linspace(0, 1.5, 301), np.linspace(-0.5, 1.5, 401)
W_, B_ = np.meshgrid(ws, bs, indexing="ij")
for C in [0.1, 0.3, 0.5, 2.0]:
    V = 0.5 * W_ ** 2 + C * sum(np.maximum(0, 1 - yi * (W_ * xi + B_)) for xi, yi in zip(XC[:, 0], yC))
    i, j = np.unravel_index(V.argmin(), V.shape)
    w0, b0 = (2 * C, 1 - 2 * C) if C < 0.5 else (1.0, 0.0)
    ok(close(ws[i], w0) and close(bs[j], b0) and (V <= V.min() + 1e-12).sum() == 1, "B2 %g" % C)
    s = min(C, 0.5)
    for u in [0, 0.3, 1]:
        a = np.array([s, u * s, (1 - u) * s])
        ok(close(a @ yC, 0) and close(a.sum() - 0.5 * ((a * yC) @ XC) ** 2, V.min()), "B2 dual")
z = rng.uniform(-0.9, 0.9, 6)
ok(np.linalg.eigvalsh(1 / (1 - np.outer(z, z))).min() > -1e-10, "B3")
t = rng.uniform(-5, 5, 7)
ok(np.linalg.eigvalsh(np.cos(t[:, None] - t[None])).min() > -1e-10, "B3 cos")
ok(np.array([1, 1]) @ -np.abs(np.subtract.outer([0, 1], [0, 1])) @ np.array([1, 1]) == -2, "B3 abs")
X = rng.standard_normal((6, 2))
yl = np.array([1, -1, 1, 1, -1, -1.0])
K = np.exp(-((X[:, None] - X[None]) ** 2).sum(-1) / 2)
lam = 0.3
obj = lambda d: np.logaddexp(0, -yl * (K @ d)).sum() + lam * d @ K @ d
res = minimize(obj, np.zeros(6), method="BFGS", options={"gtol": 1e-10})
ok(close(res.x, yl / (2 * lam * (1 + np.exp(yl * (K @ res.x)))), 1e-5), "B4")
for tt, lam in [(0.2, 0.5), (0.9, 2.0)]:
    Sig = np.array([[0.5 + lam, min(tt, 0.5)], [min(tt, 0.5), tt]])
    P = np.linalg.inv(Sig)
    ok(close(-P[1, 0] / P[1, 1], min(tt, 0.5) / (0.5 + lam)) and close(1 / P[1, 1], tt - min(tt, 0.5) ** 2 / (0.5 + lam)), "B5")
# C1
X = rng.standard_normal((10, 2))
yc = np.repeat([1.0, -1.0], 5)
X = X + 0.5 * yc[:, None]
C = 1.7
obj = lambda z: 0.5 * z[:2] @ z[:2] + C / 2 * np.sum(z[3:] ** 2)
res = minimize(obj, np.zeros(13), method="SLSQP", options={"ftol": 1e-14, "maxiter": 1000},
               constraints=[{"type": "ineq", "fun": lambda z: yc * (X @ z[:2] + z[2]) - 1 + z[3:]}])
Q = np.outer(yc, yc) * (X @ X.T) + np.eye(10) / C
d = minimize(lambda a: 0.5 * a @ Q @ a - a.sum(), np.zeros(10), bounds=[(0, None)] * 10,
             constraints=[{"type": "eq", "fun": lambda a: a @ yc}], method="SLSQP", options={"ftol": 1e-14, "maxiter": 1000})
ok(close(res.fun, -d.fun, 1e-5) and close(res.x[3:], d.x / C, 1e-4) and close(res.x[:2], (d.x * yc) @ X, 1e-4), "C1")
# C2: 一つ抜き
errs = 0
for i in range(5):
    keep = np.arange(5) != i
    w, b = hard(X5[keep], y5[keep])
    pred = X5[i] @ w + b
    errs += y5[i] * pred <= 0
    if i == 0:
        ok(close(w, [0.8, 0.4], 1e-5) and close(b, -1.8, 1e-5) and close(pred, 0.6, 1e-5), "C2 P1")
    elif i == 2:
        ok(close(w, [0.8, 0.4], 1e-5) and close(b, -1.4, 1e-5) and close(pred, -0.6, 1e-5), "C2 P3")
    else:
        ok(close(w, [2 / 3, 2 / 3], 1e-5) and close(b, -5 / 3, 1e-5), "C2 same %d" % i)
ok(errs == 0, "LOO errors")
# C3
for _ in range(30):
    X = rng.standard_normal((6, 3))
    c = rng.standard_normal(6)
    c -= c.mean()
    K = -((X[:, None] - X[None]) ** 2).sum(-1)
    ok(close(c @ K @ c, 2 * np.sum((c @ X) ** 2), 1e-8), "C3")
    x = rng.standard_normal(3)
    kx = -((X - x) ** 2).sum(1)
    ok(close(c @ kx, 2 * (c @ X) @ x - c @ (X ** 2).sum(1), 1e-8), "C3 f")

# D1: 分散の等しい正規分布なら対数オッズは1次式
s, m0, m1, v, pi = sp.symbols("s m0 m1 v pi", positive=True)
lo = sp.log(pi / (1 - pi)) - (s - m1) ** 2 / (2 * v) + (s - m0) ** 2 / (2 * v)
ok(sp.simplify(sp.expand(lo) - (sp.log(pi / (1 - pi)) + (m1 - m0) * s / v - (m1 ** 2 - m0 ** 2) / (2 * v))) == 0, "D1")

# ヒンジの形への書き直し
w, b, C, n = rng.standard_normal(2), 0.3, 0.8, 9
X, y = rng.standard_normal((n, 2)), np.where(rng.random(n) < 0.5, 1.0, -1)
ok(close(J(w, b, X, y, C), C * n * (np.maximum(0, 1 - y * (X @ w + b)).mean() + w @ w / (2 * n * C))), "hinge form")

# 外れた1点の例題
Xo = np.array([-1, -1, -1, 1, 1, 1, -0.8])[:, None]
yo = np.array([-1, -1, -1, 1, 1, 1, 1.0])
w, b = hard(Xo, yo)
ok(close(w, 10, 1e-5) and close(b, 9, 1e-5), "outlier hard")
m = SVC(C=1, kernel="linear", tol=1e-12).fit(Xo, yo)
ok(close(m.coef_[0], 1, 1e-6) and close(m.intercept_, 0, 1e-6), "outlier soft")
ao = np.r_[[1.4 / 3] * 3, [0.4 / 3] * 3, 1]
ok(close(ao @ yo, 0) and close((ao * yo) @ Xo, 1) and close(J(np.array([1.0]), 0, Xo, yo, 1), 2.3)
   and close(ao.sum() - 0.5, 2.3), "outlier dual")
# 乗数の重み平均が凸包の最近点
for t in [0, 0.1]:
    a = np.array([4 / 9 - t, t, 2 / 9 + t, 2 / 9 - t, 0])
    s = a[:2].sum()
    p, q = a[:2] @ X5[:2] / s, a[2:] @ X5[2:] / s
    ok(close(np.linalg.norm(p - q) / 2, 3 / (2 * np.sqrt(2))), "hull points")

# 2次のカーネルの特徴量と、残差と係数の関係
phi = lambda x: np.array([1, 2 ** 0.5 * x[0], 2 ** 0.5 * x[1], x[0] ** 2, 2 ** 0.5 * x[0] * x[1], x[1] ** 2])
u, v = rng.standard_normal((2, 2))
ok(close(phi(u) @ phi(v), (u @ v + 1) ** 2, 1e-9), "phi")
ok(close(sum(yq[i] / 8 * phi(Xq[i]) for i in range(4)), [0, 0, 0, 0, 2 ** -0.5, 0], 1e-12), "w phi")
A = rng.standard_normal((5, 5))
K = A @ A.T
yy = rng.standard_normal(5)
c = np.linalg.solve(K + 0.4 * np.eye(5), yy)
ok(close(yy - K @ c, 0.4 * c, 1e-9), "residual")

# K が特異でも α が一意になる例（本文の2点）と、XOR のグラム行列の固有値
ok(np.linalg.matrix_rank(np.outer([-1, 1], [-1, 1])) == 1, "singular K")
for C in [0.2, 0.5, 2.0]:
    s = np.linspace(0, C, 2001)
    vals = 2 * s - 2 * s ** 2
    ok((vals >= vals.max() - 1e-12).sum() == 1 and close(s[vals.argmax()], min(C, 0.5), 1e-3), "unique alpha")
ok(close(np.sort(np.linalg.eigvalsh(Kq)), [8, 8, 8, 12]), "xor eig")

# 単位を変えると判定が入れ替わる例
for scale, d2, sign in [(1, (9.0001, 1.01), -1), (100, (10, 101), 1)]:
    Xs = np.array([[3, 0.01], [1, 0.1]]) * [1, scale]
    ok(close(np.sum(Xs ** 2, 1), d2, 1e-9), "scale dist")
    for h in [0.7, 2.0, 20.0]:
        kk = np.exp(-np.sum((Xs[0] - Xs[1]) ** 2) / (2 * h * h))
        m = SVC(C=2 / (1 - kk), kernel="rbf", gamma=1 / (2 * h * h), tol=1e-12).fit(Xs, [1, -1])
        ok(m.predict([[0, 0]])[0] == sign, "scale sign")

# C4: 切片つきカーネル Ridge
X = rng.standard_normal((6, 2))
yy = rng.standard_normal(6) + 2
K = np.exp(-((X[:, None] - X[None]) ** 2).sum(-1) / 2)
lam = 0.4
one = np.ones(6)
M = np.linalg.inv(K + lam * np.eye(6))
b = one @ M @ yy / (one @ M @ one)
c = M @ (yy - b)
obj = lambda z: np.sum((yy - z[0] - K @ z[1:]) ** 2) + lam * z[1:] @ K @ z[1:]
res = minimize(obj, np.zeros(7), method="BFGS", options={"gtol": 1e-10})
ok(close(obj(np.r_[b, c]), res.fun, 1e-6) and obj(np.r_[b, c]) <= res.fun + 1e-9 and close(c.sum(), 0, 1e-9), "C4 min")
x = rng.standard_normal(2)
kx = np.exp(-((X - x) ** 2).sum(1) / 2)
u = M @ one / (one @ M @ one)
sx = kx @ M @ (np.eye(6) - np.outer(one, u)) + u
ok(close(sx @ yy, b + kx @ c, 1e-9) and close(sx.sum(), 1, 1e-9), "C4 smoother")
Mb = np.linalg.inv(K + 1e7 * np.eye(6))
bb = one @ Mb @ yy / (one @ Mb @ one)
ok(close(bb, yy.mean(), 1e-5) and close(kx @ Mb @ (yy - bb), 0, 1e-5), "C4 large lambda")
for kap in [3.0, 1e6]:
    ck = np.linalg.solve(K + kap + lam * np.eye(6), yy)
    s = one @ M @ one
    ok(close(kap * ck.sum(), b * kap * s / (1 + kap * s), 1e-6), "C4 const")
ok(close((kx + kap) @ ck, b + kx @ c, 1e-4) and close(ck, c, 1e-4), "C4 limit")

print("all checks passed:", COUNT)
