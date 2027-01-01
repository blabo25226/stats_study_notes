"""第4章（汎化・正則化・暗黙の偏り）の検算。

本文と解答の数値、有限の反例、恒等式を assert で確かめる。不一致なら非0で終わる。
式を写すだけでなく、反復の実行、総当たり、数値の最小化など別の方法でも確かめる。
乱数は行列を作るためだけに使い（種は固定）、統計的な判定はしない（それは sim_ch04.py）。
"""
import itertools
import math

import numpy as np
import sympy as sp
from scipy.optimize import minimize

rng = np.random.default_rng(20270101)
R = sp.Rational
n_assert = 0


def ok(cond, msg=""):
    global n_assert
    n_assert += 1
    assert cond, msg


def gd(X, y, th0, eta, k):
    th = th0.copy()
    for _ in range(k):
        th = th - eta * X.T @ (X @ th - y)
    return th


# ---------------------------------------------------------------- 1. 勾配降下の行き先
# 最初の例：X=(1 2)、y=5
X = np.array([[1.0, 2.0]])
y = np.array([5.0])
ok(np.allclose(np.linalg.pinv(X) @ y, [1, 2]))
ok(np.allclose(gd(X, y, np.zeros(2), 0.1, 200), [1, 2]))
# 0.1 の刻みでは 1 歩ごとに残りが半分：theta_k=(1-2^{-k})(1,2)
for k in range(1, 6):
    ok(np.allclose(gd(X, y, np.zeros(2), 0.1, k), (1 - 0.5**k) * np.array([1, 2])))
# 初期値 (2,-1) は零空間の元。行き先は (3,1)
ok(abs((X @ np.array([2.0, -1.0]))[0]) < 1e-15)
ok(np.allclose(gd(X, y, np.array([2.0, -1.0]), 0.1, 200), [3, 1]))
# 反例：eta=2/d^2=0.4 では 0 と (2,4) を往復する
t1, t2, t3 = (gd(X, y, np.zeros(2), 0.4, k) for k in (1, 2, 3))
ok(np.allclose(t1, [2, 4]) and np.allclose(t2, [0, 0]) and np.allclose(t3, [2, 4]))
# eta=0.5>0.4 では発散（|1-eta d^2|=1.5）
ok(np.linalg.norm(gd(X, y, np.zeros(2), 0.5, 40) - np.array([1, 2])) > 1e6)

# 一般の場合：階数落ち、y が像の外、初期値は任意
for trial in range(20):
    n, p, r = rng.integers(2, 7), rng.integers(2, 9), None
    r = rng.integers(1, min(n, p) + 1)
    X = rng.standard_normal((n, r)) @ rng.standard_normal((r, p))
    y = rng.standard_normal(n)
    th0 = rng.standard_normal(p)
    d = np.linalg.svd(X, compute_uv=False)
    d = d[d > 1e-10 * d[0]]
    ok(len(d) == r)
    eta = rng.uniform(0.2, 1.9) / d[0] ** 2
    Xp = np.linalg.pinv(X)
    PN = np.eye(p) - Xp @ X
    lim = PN @ th0 + Xp @ y
    rho = max(abs(1 - eta * d[0] ** 2), abs(1 - eta * d[-1] ** 2))
    ok(rho < 1)
    # 行き先は最小二乗解（正規方程式）
    ok(np.allclose(X.T @ (X @ lim - y), 0, atol=1e-9))
    # 速さの上界：|theta_k-lim| <= rho^k |theta_0-lim|
    th = th0.copy()
    e0 = np.linalg.norm(th0 - lim)
    for k in range(1, 60):
        th = th - eta * X.T @ (X @ th - y)
        ok(np.linalg.norm(th - lim) <= rho**k * e0 * (1 + 1e-9) + 1e-12)
        # 反復の差は行空間にある
        ok(np.linalg.norm(PN @ (th - th0)) < 1e-9)
    kk = int(np.ceil(np.log(1e-11) / np.log(rho))) + 5
    ok(np.allclose(gd(X, y, th0, eta, min(kk, 200000)), lim, atol=1e-7))
    # 別の方法：最小二乗解のうち theta_0 に最も近い点を、制約つきの最小化で求める
    # 解の全体は X^+y+ker X。ker X の基底 N をとり、|X^+y+N c-theta_0|^2 を c について最小化
    _, _, Vt = np.linalg.svd(X)
    Nb = Vt[r:].T
    if Nb.shape[1] > 0:
        c, *_ = np.linalg.lstsq(Nb, th0 - Xp @ y, rcond=None)
        ok(np.allclose(Xp @ y + Nb @ c, lim, atol=1e-8))
    else:
        ok(np.allclose(lim, Xp @ y))
    # 原点から始めれば X^+ y
    ok(np.allclose(gd(X, y, np.zeros(p), eta, min(kk, 200000)), Xp @ y, atol=1e-7))

# ---------------------------------------------------------------- 2. 早期停止と Ridge
for trial in range(10):
    n, p = rng.integers(2, 6), rng.integers(2, 8)
    X = rng.standard_normal((n, p))
    y = rng.standard_normal(n)
    U, d, Vt = np.linalg.svd(X, full_matrices=False)
    eta = rng.uniform(0.2, 1.9) / d[0] ** 2
    k = int(rng.integers(1, 12))
    lam = rng.uniform(0.1, 3)
    coef_gd = 1 - (1 - eta * d**2) ** k
    ok(np.allclose(gd(X, y, np.zeros(p), eta, k), Vt.T @ (coef_gd * (U.T @ y) / d)))
    ridge = np.linalg.solve(X.T @ X + lam * np.eye(p), X.T @ y)
    ok(np.allclose(ridge, Vt.T @ ((d**2 / (d**2 + lam)) * (U.T @ y) / d)))
    # Ridge の目的関数（和、1/2 なし）を数値で最小化しても同じ
    res = minimize(lambda b: np.sum((y - X @ b) ** 2) + lam * b @ b, np.zeros(p), method="BFGS",
                   options={"gtol": 1e-10})
    ok(np.allclose(res.x, ridge, atol=1e-5))
    # 1/2 を付けた目的関数 (1/2)|.|^2+(lam/2)|.|^2 でも同じ最小点
    res2 = minimize(lambda b: 0.5 * np.sum((y - X @ b) ** 2) + 0.5 * lam * b @ b, np.zeros(p), method="BFGS",
                    options={"gtol": 1e-10})
    ok(np.allclose(res2.x, ridge, atol=1e-5))

# 本文の例：eta d_1^2=1/2、eta d_2^2=1/4、k=2
g1, g2 = 1 - (1 - R(1, 2)) ** 2, 1 - (1 - R(1, 4)) ** 2
ok(g1 == R(3, 4) and g2 == R(7, 16))
c = sp.symbols("c", positive=True)
c1 = sp.solve(sp.Eq(R(1, 2) / (R(1, 2) + c), g1), c)[0]
ok(c1 == R(1, 6))
ok(R(1, 4) / (R(1, 4) + c1) == R(3, 5) and R(3, 5) != g2)
# 合わせるのに要る eta*lam は x について狭義に減る：1/c=sum_{m=1}^k t^{-m}、t=1-x
for k in (1, 2, 3, 7, 20):
    xs = np.linspace(0.01, 0.99, 197)
    cs = xs * (1 - xs) ** k / (1 - (1 - xs) ** k)
    ok(np.all(np.diff(cs) < 0))
    ts = 1 - xs
    ok(np.allclose(1 / cs, sum(ts ** (-m) for m in range(1, k + 1))))

# 挟み撃ち：tau/(1+tau) <= 1-e^{-tau} <= 1-(1-x)^k <= min(1,tau) <= 2tau/(1+tau)
for k in list(range(1, 40)) + [100, 1000, 10**5]:
    xs = np.concatenate([np.linspace(1e-6, 1, 400), np.logspace(-9, 0, 200)])
    tau = k * xs
    a, b, cc, dd, e = tau / (1 + tau), -np.expm1(-tau), -np.expm1(k * np.log1p(-xs[xs < 1])), np.minimum(1, tau), 2 * tau / (1 + tau)
    cc = np.concatenate([cc, np.ones(np.sum(xs >= 1))]) if np.any(xs >= 1) else cc
    order = np.argsort(xs >= 1, kind='stable')
    a, b, dd, e = a[order], b[order], dd[order], e[order]
    tol = 1e-12
    ok(np.all(a <= b + tol) and np.all(b <= cc + tol) and np.all(cc <= dd + tol) and np.all(dd <= e + tol))
# 定数 2 は x=1、k=1 でちょうど達成される
ok(1 - (1 - 1) ** 1 == 2 * (1 / (1 + 1)))
# 反例：x=19/10、k=1 では上の不等式が破れる
x, k = R(19, 10), 1
ok(1 - (1 - x) ** k == R(19, 10) and 2 * (k * x) / (1 + k * x) == R(38, 29) and R(19, 10) > R(38, 29))
# 反例：x=19/10、k=2 では下の不等式が破れる（Ridge 19/24 > 勾配降下 19/100）
x, k = R(19, 10), 2
ok(1 - (1 - x) ** k == R(19, 100) and (k * x) / (1 + k * x) == R(19, 24) and R(19, 100) < R(19, 24))

# ---------------------------------------------------------------- 3. ロジスティック損失
# 1次元の例：w_{t+1}=w_t+eta/(1+e^{w_t})
for eta, w0 in [(0.5, 0.0), (4.0, -3.0), (0.1, 2.0), (10.0, 0.0), (1.0, -8.0)]:
    w = w0
    z0 = math.exp(w0)
    c0 = eta * z0 / (1 + z0)
    up = eta * math.exp(eta)
    T = 200000
    for t in range(1, T + 1):
        wn = w + eta / (1 + math.exp(w))
        ok(wn > w)
        w = wn
        if t < 2000 or t % 1000 == 0:
            ok(math.log(c0 * t) <= w + 1e-12 and w <= math.log(z0 + up * t) + 1e-12)
    # w_t-log t -> log eta、t J(w_t) -> 1/eta（収束は遅いので緩い許容幅で見る）
    ok(abs(w - math.log(T) - math.log(eta)) < 0.02, (eta, w0, w - math.log(T) - math.log(eta)))
    ok(abs(T * math.log1p(math.exp(-w)) * eta - 1) < 0.02)

# 最大マージン：本文の例 z=(2,0),(0,1),(2,2) と演習 B2 の z=(1,-1),(0,2)
for Z, what in [(np.array([[2.0, 0], [0, 1], [2, 2]]), np.array([0.5, 1.0])),
                (np.array([[1.0, -1], [0, 2]]), np.array([1.5, 0.5]))]:
    ok(np.all(Z @ what >= 1 - 1e-12))
    # 数値の最小化（別の方法1）
    res = minimize(lambda w: w @ w, np.array([3.0, 3.0]), constraints=[{"type": "ineq", "fun": lambda w: Z @ w - 1}],
                   method="SLSQP", options={"ftol": 1e-14})
    ok(np.allclose(res.x, what, atol=1e-6))
    # 向きの総当たり（別の方法2）：単位ベクトル u の min_i z_i・u を最大にする
    ang = np.linspace(0, 2 * np.pi, 720001)
    Uu = np.stack([np.cos(ang), np.sin(ang)], axis=1)
    marg = (Uu @ Z.T).min(axis=1)
    j = marg.argmax()
    ok(np.allclose(Uu[j], what / np.linalg.norm(what), atol=1e-4))
    ok(abs(marg[j] - 1 / np.linalg.norm(what)) < 1e-4)
ok(abs(np.linalg.norm([0.5, 1.0]) - math.sqrt(5) / 2) < 1e-15)
# 本文の例の刻みの条件：Z^T Z の最大固有値
Z = np.array([[2.0, 0], [0, 1], [2, 2]])
mu = np.linalg.eigvalsh(Z.T @ Z).max()
ok(abs(mu - (13 + math.sqrt(73)) / 2) < 1e-12 and 0.5 < 2 / (0.25 * mu) and 2 / (0.25 * mu) < 0.75)
# ノルムの下界：J(w)>=log(1+exp(-|w| R))
for _ in range(2000):
    w = rng.standard_normal(2) * rng.uniform(0.1, 6)
    J = np.log1p(np.exp(-(Z @ w))).sum()
    Rm = np.linalg.norm(Z, axis=1).max()
    ok(J >= math.log1p(math.exp(-np.linalg.norm(w) * Rm)) - 1e-12)
    ok(np.linalg.norm(w) >= math.log(1 / math.expm1(J)) / Rm - 1e-9)
# 分離できない例：1次元で (x,y)=(1,+1),(1,-1)。最小点は w=0、最小値 2 log 2
ws = sp.symbols("w", real=True)
Jn = sp.log(1 + sp.exp(-ws)) + sp.log(1 + sp.exp(ws))
ok(sp.simplify(sp.diff(Jn, ws).subs(ws, 0)) == 0 and sp.simplify(sp.diff(Jn, ws, 2).subs(ws, 0)) == R(1, 2))
ok(sp.simplify(Jn.subs(ws, 0) - 2 * sp.log(2)) == 0)
# 実験 B の J t の極限 2.5=(alpha_1+alpha_2)/eta、w_hat=alpha_1 z_1+alpha_2 z_2
ok(np.allclose(0.25 * Z[0] + 1.0 * Z[1], [0.5, 1.0]))

# ---------------------------------------------------------------- 4. 平坦さ
w1, w2, al = sp.symbols("w1 w2 alpha", positive=True)
Sp, cc = sp.symbols("S c", positive=True)
Jf = Sp / 2 * (w1 * w2 - cc) ** 2
H = sp.hessian(Jf, (w1, w2)).subs(w2, cc / w1)
ok(sp.simplify(H - Sp * sp.Matrix([[cc**2 / w1**2, cc], [cc, w1**2]])) == sp.zeros(2, 2))
ok(sp.simplify(H.det()) == 0)
ok(sp.simplify(H.trace() - Sp * (w1**2 + cc**2 / w1**2)) == 0)
# 族 (alpha w1, w2/alpha) の上の跡と、その最小 2 S c
tr = Sp * (al**2 * w1**2 + (cc / w1) ** 2 / al**2)
ok(sp.simplify(tr - 2 * Sp * cc - Sp * (al * w1 - cc / (w1 * al)) ** 2) == 0)
ok(sp.limit(tr, al, sp.oo) == sp.oo and sp.limit(tr, al, 0, "+") == sp.oo)
# データから J を直接作って確かめる（別の方法）：一般のデータで J=(S/2)(a-c)^2+定数
for _ in range(5):
    xs = rng.standard_normal(6)
    ys = rng.standard_normal(6)
    rr = np.maximum(xs, 0)
    Sv, cv = np.mean(rr**2), (ys @ rr) / (rr @ rr)
    f = lambda w: np.mean((ys - w[1] * np.maximum(w[0] * xs, 0)) ** 2) / 2
    jmin = np.mean((ys - cv * rr) ** 2) / 2
    for _ in range(5):
        w = np.array([rng.uniform(0.2, 3), rng.standard_normal()])
        ok(abs(f(w) - (Sv / 2 * (w[0] * w[1] - cv) ** 2 + jmin)) < 1e-12)
    # 数値のヘッセ行列（中心差分）と式の比較
    w = np.array([1.7, cv / 1.7])
    h = 1e-4
    Hn = np.zeros((2, 2))
    for i in range(2):
        for j in range(2):
            ei, ej = np.eye(2)[i] * h, np.eye(2)[j] * h
            Hn[i, j] = (f(w + ei + ej) - f(w + ei - ej) - f(w - ei + ej) + f(w - ei - ej)) / (4 * h * h)
    ok(np.allclose(Hn, Sv * np.outer([w[1], w[0]], [w[1], w[0]]), atol=1e-5))
# 本文の例：S=1、c=1。(1,1) で 2、(10,1/10) で 100.01
ok(1 * (1 + 1) == 2 and abs(1 * (100 + 0.01) - 100.01) < 1e-12)
# 演習 B3：データ (2,3),(-1,5)
xs, ys = np.array([2.0, -1.0]), np.array([3.0, 5.0])
rr = np.maximum(xs, 0)
ok(np.mean(rr**2) == 2 and (ys @ rr) / (rr @ rr) == 1.5)
f = lambda w: np.mean((ys - w[1] * np.maximum(w[0] * xs, 0)) ** 2) / 2
ok(abs(f([1, 1.5]) - 25 / 4) < 1e-12 and abs(f([3, 0.5]) - 25 / 4) < 1e-12 and abs(f([1, 1]) - (0.25 + 25 / 4)) < 1e-12)
ok(np.allclose(np.linalg.eigvalsh(np.array([[4.5, 3], [3, 2]])), [0, 6.5]))
ok(np.allclose(np.linalg.eigvalsh(np.array([[0.5, 3], [3, 18]])), [0, 18.5]))
ok(abs(2 * (1.5 + 1.5) - 6) < 1e-12)

# ---------------------------------------------------------------- 5. ドロップアウト
q = sp.symbols("q", positive=True)


def dropout_expect(Xm, yv, th, qv, shared=False):
    """マスクの全通りを数え上げた期待値（厳密）。shared=True は行ごとに1つのマスク。"""
    nn, pp = Xm.shape
    tot = 0
    if shared:
        for ms in itertools.product([0, 1], repeat=nn):
            pr = sp.Mul(*[qv if m else 1 - qv for m in ms])
            Xt = sp.Matrix(nn, pp, lambda i, j: Xm[i, j] * ms[i] / qv)
            tot += pr * ((yv - Xt * th).T * (yv - Xt * th))[0]
    else:
        for ms in itertools.product([0, 1], repeat=nn * pp):
            pr = sp.Mul(*[qv if m else 1 - qv for m in ms])
            Xt = sp.Matrix(nn, pp, lambda i, j: Xm[i, j] * ms[i * pp + j] / qv)
            tot += pr * ((yv - Xt * th).T * (yv - Xt * th))[0]
    return sp.simplify(tot)


def dropout_formula(Xm, yv, th, qv):
    pen = sum((Xm[:, j].T * Xm[:, j])[0] * th[j] ** 2 for j in range(Xm.shape[1]))
    return sp.simplify(((yv - Xm * th).T * (yv - Xm * th))[0] + (1 - qv) / qv * pen)


Xm, yv = sp.Matrix([[1, 2], [3, 0]]), sp.Matrix([1, 2])
a1, a2 = sp.symbols("a1 a2", real=True)
ok(sp.simplify(dropout_expect(Xm, yv, sp.Matrix([a1, a2]), q) - dropout_formula(Xm, yv, sp.Matrix([a1, a2]), q)) == 0)
Xm3, yv3 = sp.Matrix([[1, -2, 3], [2, 5, -1]]), sp.Matrix([R(1, 3), -2])
th3 = sp.Matrix([2, R(-1, 2), 1])
ok(sp.simplify(dropout_expect(Xm3, yv3, th3, q) - dropout_formula(Xm3, yv3, th3, q)) == 0)
# 演習 A2：theta=(1,-1)
th = sp.Matrix([1, -1])
ok(dropout_formula(Xm, yv, th, R(1, 2)) == 19 and dropout_formula(Xm, yv, th, R(4, 5)) == R(17, 2))
ok(dropout_expect(Xm, yv, th, R(1, 2)) == 19 and dropout_expect(Xm, yv, th, R(4, 5)) == R(17, 2))
ok(R(1, 2) * (2 - 6) ** 2 + R(1, 2) * (2 - 0) ** 2 == 10 and (2 - 3) ** 2 + 9 == 10)
# 反例：行ごとに同じマスク。X=(1 1)、theta=(1,-1)、y=0 では真の値 0、式は 2(1-q)/q
Xc, yc, thc = sp.Matrix([[1, 1]]), sp.Matrix([0]), sp.Matrix([1, -1])
ok(dropout_expect(Xc, yc, thc, q, shared=True) == 0)
ok(sp.simplify(dropout_formula(Xc, yc, thc, q) - 2 * (1 - q) / q) == 0)
ok(sp.simplify(dropout_expect(Xc, yc, thc, q) - 2 * (1 - q) / q) == 0)
# 最小点：(X^T X+((1-q)/q) D) theta=X^T y
Xn = rng.standard_normal((5, 3))
yn = rng.standard_normal(5)
qq = 0.7
D = np.diag((Xn**2).sum(axis=0))
sol = np.linalg.solve(Xn.T @ Xn + (1 - qq) / qq * D, Xn.T @ yn)
res = minimize(lambda b: np.sum((yn - Xn @ b) ** 2) + (1 - qq) / qq * np.sum((Xn**2).sum(axis=0) * b**2), np.zeros(3),
               method="BFGS", options={"gtol": 1e-10})
ok(np.allclose(res.x, sol, atol=1e-6))

# ---------------------------------------------------------------- 6. 補間と二重降下（ML1 定理14.6 の式の値）
n = 40


def risk(p, s2=1, r2=4):
    if p <= n - 2:
        return R(s2 * p, n - p - 1)
    if p >= n + 2:
        return r2 * (1 - R(n, p)) + R(s2 * n, p - n - 1)
    return sp.oo


ok(risk(20) == R(20, 19) and risk(38) == 38 and risk(42) == 4 * R(2, 42) + 40 and risk(80) == 2 + R(40, 39))
ok(risk(10) == R(10, 29) and risk(30) == R(10, 3) and risk(50) == R(4, 5) + R(40, 9))
ok(all(risk(p) < risk(p + 1) for p in range(1, 38)))
# p>=42 での最小は p=82（|theta*|=2、s=1 のとき p*=2*41/(2-1)=82）
pm = min(range(42, 2000), key=risk)
ok(pm == 82 and risk(82) == 4 * R(42, 82) + R(40, 41))
ok(abs(float(risk(82)) - 3.0244) < 1e-4 and risk(82) < 4)
# |theta*|^2=1/100 なら p を大きくすると 1/38 を下回る
ok(risk(4000, r2=R(1, 100)) < R(1, 38))
# 補題の値を小さい例で直接確かめる：E tr (XX^T)^{-1}=n/(p-n-1)、E[X^+X]=(n/p)I（n=2、p=6、20万回）
G = rng.standard_normal((200000, 2, 6))
GG = G @ np.swapaxes(G, 1, 2)
tr = np.trace(np.linalg.inv(GG), axis1=1, axis2=2)
ok(abs(tr.mean() - 2 / 3) < 5 * tr.std() / math.sqrt(tr.size))
P = np.swapaxes(G, 1, 2) @ np.linalg.solve(GG, G)
ok(np.allclose(P.mean(axis=0), np.eye(6) / 3, atol=0.01))

# ---------------------------------------------------------------- 7. 一様収束の上界の値
ok(2 * math.sqrt(2 * 20 * math.log(math.e * 20 / 20) / 20) > 2.8)
# マージンの上界の第2項 2Br/(rho sqrt n)：B=|w_hat|、rho=1、r=max|z_i| の例
ok(abs(2 * (math.sqrt(5) / 2) * math.sqrt(8) / math.sqrt(3) - 3.651) < 1e-3)

# ---------------------------------------------------------------- 8. 演習
# A1：X=(3 4)、y=10、eta=1/50
X = np.array([[3.0, 4.0]])
y = np.array([10.0])
ok(np.allclose(np.linalg.pinv(X) @ y, [1.2, 1.6]))
ok(np.allclose(gd(X, y, np.zeros(2), 0.02, 1), [0.6, 0.8]) and np.allclose(gd(X, y, np.zeros(2), 0.02, 2), [0.9, 1.2]))
for k in range(1, 8):
    ok(np.allclose(gd(X, y, np.zeros(2), 0.02, k), (1 - 0.5**k) * np.array([1.2, 1.6])))
lim = gd(X, y, np.array([1.0, 1.0]), 0.02, 300)
ok(np.allclose(lim, [34 / 25, 37 / 25]) and abs((X @ lim)[0] - 10) < 1e-12)
ok(np.allclose(np.array([1.0, 1.0]) - 7 / 25 * np.array([3.0, 4.0]), [4 / 25, -3 / 25]))
ok(np.linalg.norm(lim - [1, 1]) < np.linalg.norm(np.array([1.2, 1.6]) - [1, 1]))
ok(abs(np.linalg.norm(lim - [1, 1]) - 0.6) < 1e-12)
# B1：eta d_1^2=1/2、eta d_2^2=1/10、k=3（d_1^2=5、d_2^2=1、eta=1/10）
ok(1 - R(1, 2) ** 3 == R(7, 8) and 1 - R(9, 10) ** 3 == R(271, 1000))
lam = 1 / (R(1, 10) * 3)
ok(lam == R(10, 3) and 5 / (5 + lam) == R(3, 5) and 1 / (1 + lam) == R(3, 13))
ok(R(3, 5) <= R(7, 8) <= R(6, 5) and R(3, 13) <= R(271, 1000) <= R(6, 13))
lam2 = sp.solve(sp.Eq(5 / (5 + c), R(7, 8)), c)[0]
ok(lam2 == R(5, 7) and 1 / (1 + lam2) == R(7, 12) and R(7, 12) != R(271, 1000))
# 行列で直接：X=diag(sqrt5,1)、y=(sqrt5,1)
Xd = np.diag([math.sqrt(5), 1.0])
yd = np.array([math.sqrt(5), 1.0])
ok(np.allclose(gd(Xd, yd, np.zeros(2), 0.1, 3), [7 / 8, 0.271]))
ok(np.allclose(np.linalg.solve(Xd.T @ Xd + 10 / 3 * np.eye(2), Xd.T @ yd), [3 / 5, 3 / 13]))
# B2：z_1=(1,-1)、z_2=(0,2)
Z2 = np.array([[1.0, -1], [0, 2]])
ok(np.all(Z2 @ np.array([3.0, 1.0]) > 0) and np.allclose(Z2 @ np.array([1.5, 0.5]), [1, 1]))
ok(abs(1 / np.linalg.norm([1.5, 0.5]) - math.sqrt(10) / 5) < 1e-15)
ok(np.allclose(1.5 * Z2[0] + 1.0 * Z2[1], [1.5, 0.5]))
for cv in (0.5, 1, 3, 10):
    ok(abs(np.log1p(np.exp(-(Z2 @ (cv * np.array([1.5, 0.5]))))).sum() - 2 * math.log1p(math.exp(-cv))) < 1e-12)
ok(np.linalg.norm(Z2, axis=1).max() == 2)
for _ in range(2000):
    w = rng.standard_normal(2) * rng.uniform(0.1, 5)
    if np.log1p(np.exp(-(Z2 @ w))).sum() <= math.log1p(math.exp(-6)):
        ok(np.linalg.norm(w) >= 3)
ok(np.log1p(np.exp(-(Z2 @ np.array([12.0, 4.0])))).sum() <= math.log1p(math.exp(-6)))
# C1：前処理つきの勾配降下。X=(1 2)、y=5、A=diag(4,1)
X = np.array([[1.0, 2.0]])
y = np.array([5.0])
A = np.diag([4.0, 1.0])
lim = A @ X.T @ np.linalg.solve(X @ A @ X.T, y)
ok(np.allclose(lim, [2.5, 1.25]))
th = np.zeros(2)
eta = 0.1  # 2/mu_max=2/8=0.25 より小さい
for _ in range(500):
    th = th - eta * A @ X.T @ (X @ th - y)
ok(np.allclose(th, lim))
ok(abs(lim @ np.linalg.solve(A, lim) - 25 / 8) < 1e-12 and abs(np.array([1, 2.0]) @ np.linalg.solve(A, [1, 2.0]) - 17 / 4) < 1e-12)
res = minimize(lambda b: b @ np.linalg.solve(A, b), np.array([1.0, 2.0]),
               constraints=[{"type": "eq", "fun": lambda b: X @ b - y}], method="SLSQP", options={"ftol": 1e-14})
ok(np.allclose(res.x, lim, atol=1e-6))
# 一般の X（行フルランク）と A でも
for _ in range(5):
    n, p = 3, 6
    X = rng.standard_normal((n, p))
    y = rng.standard_normal(n)
    B = rng.standard_normal((p, p))
    A = B @ B.T + 0.5 * np.eye(p)
    mu = np.linalg.eigvalsh(X @ A @ X.T).max()
    th = np.zeros(p)
    for _ in range(20000):
        th = th - (1.0 / mu) * A @ X.T @ (X @ th - y)
    lim = A @ X.T @ np.linalg.solve(X @ A @ X.T, y)
    ok(np.allclose(th, lim, atol=1e-7))
    for _ in range(20):
        v = rng.standard_normal(p)
        v = v - np.linalg.pinv(X) @ (X @ v)  # ker X の元
        ok((lim + v) @ np.linalg.solve(A, lim + v) >= lim @ np.linalg.solve(A, lim) - 1e-10)
# C2：勾配流と早期停止
ts, dsym, asym, ssym = sp.symbols("t d a s", positive=True)
g = 1 - sp.exp(-ts * dsym**2)
term = sp.exp(-2 * ts * dsym**2) * asym**2 + ssym**2 * g**2 / dsym**2
ok(sp.simplify(term - ssym**2 / dsym**2
               - sp.exp(-ts * dsym**2) * (sp.exp(-ts * dsym**2) * (asym**2 + ssym**2 / dsym**2) - 2 * ssym**2 / dsym**2)) == 0)
# 勾配流の解を常微分方程式に入れて確かめる
uy = sp.symbols("b", real=True)
cj = g * uy / dsym
ok(sp.simplify(sp.diff(cj, ts) - (-dsym**2 * cj + dsym * uy)) == 0 and cj.subs(ts, 0) == 0)
# 数値：リスクの式をシミュレーションなしで直接（雑音の共分散から）計算して比べる
n, p = 6, 3
X = rng.standard_normal((n, p))
U, d, Vt = np.linalg.svd(X, full_matrices=False)
ths = rng.standard_normal(p)
s2 = 0.7
a = Vt @ ths


def risk_flow(t):
    gg = 1 - np.exp(-t * d**2)
    M = Vt.T @ np.diag(gg / d) @ U.T  # theta(t)=M y
    bias = M @ X @ ths - ths
    return bias @ bias + s2 * np.trace(M @ M.T)


for t in (0.01, 0.3, 2.0, 15.0):
    gg = 1 - np.exp(-t * d**2)
    ok(abs(risk_flow(t) - np.sum(np.exp(-2 * t * d**2) * a**2 + s2 * gg**2 / d**2)) < 1e-10)
t0 = max(0.0, np.max(np.log((a**2 * d**2 + s2) / (2 * s2)) / d**2))
Rinf = s2 * np.sum(1 / d**2)
for t in t0 + np.array([1e-3, 0.1, 1.0, 5.0, 20.0]):
    ok(risk_flow(t) < Rinf)
# 挟み撃ち（連続時間）：tau/(1+tau) <= 1-e^{-tau} <= min(1,tau) <= 2tau/(1+tau)
tau = np.logspace(-6, 4, 2000)
ok(np.all(tau / (1 + tau) <= 1 - np.exp(-tau)) and np.all(1 - np.exp(-tau) <= np.minimum(1, tau))
   and np.all(np.minimum(1, tau) <= 2 * tau / (1 + tau) + 1e-15))
# オイラー法で勾配流を解いて式と比べる（別の方法）
yv = rng.standard_normal(n)
th = np.zeros(p)
h = 1e-4
for _ in range(int(0.5 / h)):
    th = th - h * X.T @ (X @ th - yv)
ok(np.allclose(th, Vt.T @ ((1 - np.exp(-0.5 * d**2)) * (U.T @ yv) / d), atol=2e-3))

# 数値実験「向きとノルム」の極限の値（原文の定理4の式に当てはめた値）
import math  # noqa: E402

L2 = math.log(2)
zs = ((2.0, 0.0), (0.0, 1.0), (2.0, 2.0))
eta4 = 0.5
# w_hat = (1/4) z_1 + z_2、eta*exp(-z_i^T w~) = nu_i (i=1,2)
ok(abs(0.25 * 2 - 0.5) < 1e-15 and abs(0.25 * 0 + 1 - 1) < 1e-15)
wt = (0.5 * L2, -L2)
ok(abs(eta4 * math.exp(-2 * wt[0]) - 0.25) < 1e-12 and abs(eta4 * math.exp(-wt[1]) - 1) < 1e-12)
uh = (1 / math.sqrt(5), 2 / math.sqrt(5))
par = uh[0] * wt[0] + uh[1] * wt[1]
perp = math.sqrt(wt[0] ** 2 + wt[1] ** 2 - par**2)
ok(abs(par + 3 * L2 / (2 * math.sqrt(5))) < 1e-12 and abs(par + 0.465) < 5e-4)
ok(abs(perp / (math.sqrt(5) / 2) - 4 * L2 / 5) < 1e-12 and abs(4 * L2 / 5 - 0.5545) < 5e-5)
for w0 in ((0.0158, -0.3174), (-0.6782, 0.2586), (-0.2721, 1.1543), (-2.1868, -1.6906)):
    w1, w2 = w0
    for _ in range(10**5):
        g1 = g2 = 0.0
        for za, zb in zs:
            sg = 1.0 / (1.0 + math.exp(za * w1 + zb * w2))
            g1 += za * sg
            g2 += zb * sg
        w1 += eta4 * g1
        w2 += eta4 * g2
    lt = math.log(10**5)
    ok(math.hypot(w1 - 0.5 * lt - wt[0], w2 - lt - wt[1]) < 1e-3)

print(f"check_ch04: {n_assert} 個の assert がすべて通った")
