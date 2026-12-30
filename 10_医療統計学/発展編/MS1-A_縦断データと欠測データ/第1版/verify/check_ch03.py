"""MS1 第3章の本文と解答の数値・恒等式・反例の確認。不一致なら非0で終了する。"""
import numpy as np
from scipy import integrate, linalg, optimize, stats

rng = np.random.default_rng(31003)
n_checks = 0


def ok(cond, msg):
    global n_checks
    assert cond, msg
    n_checks += 1


def close(a, b, msg, tol=1e-8):
    ok(np.allclose(a, b, rtol=tol, atol=tol), f"{msg}: {a} != {b}")


def spd(n):
    A = rng.standard_normal((n, n))
    return A @ A.T + n * np.eye(n) * 0.3


# ---------- 識別の命題と反例 ----------
for Z in (np.eye(2),):
    close(Z @ np.eye(2) @ Z.T + np.eye(2), Z @ (0.5 * np.eye(2)) @ Z.T + 1.5 * np.eye(2), "Z=I の反例")
Z = rng.standard_normal((4, 2)); G = spd(2); s2 = 0.7
V = Z @ G @ Z.T + s2 * np.eye(4)
a = linalg.null_space(Z.T)[:, 0]
s2r = a @ V @ a
Zp = np.linalg.pinv(Z)
close(Zp @ (V - s2r * np.eye(4)) @ Zp.T, G, "識別の復元")
ok(np.all(np.linalg.eigvalsh(1.3 * np.eye(3) - 0.3 * np.ones((3, 3))) > 0), "相関-0.3は正定値")

# ---------- REML：積分の式と誤差対比 ----------
N, p = 7, 3
X = rng.standard_normal((N, p)); V = spd(N); y = rng.standard_normal(N)
Vi = np.linalg.inv(V); H = X.T @ Vi @ X
bh = np.linalg.solve(H, X.T @ Vi @ y); r = y - X @ bh


def lR(X, V, y):
    N, p = X.shape
    Vi = np.linalg.inv(V); H = X.T @ Vi @ X
    r = y - X @ np.linalg.solve(H, X.T @ Vi @ y)
    return -(N - p) / 2 * np.log(2 * np.pi) - .5 * np.linalg.slogdet(V)[1] - .5 * np.linalg.slogdet(H)[1] - .5 * r @ Vi @ r


A = linalg.null_space(X.T) @ spd(N - p)
direct = stats.multivariate_normal(np.zeros(N - p), A.T @ V @ A).logpdf(A.T @ y)
close(direct, lR(X, V, y) + .5 * np.linalg.slogdet(X.T @ X)[1] - .5 * np.linalg.slogdet(A.T @ A)[1], "誤差対比の尤度")
# 積分を1次元で数値確認
x1 = np.ones((4, 1)); V1 = spd(4); y1 = rng.standard_normal(4)
val = integrate.quad(lambda b: stats.multivariate_normal(x1[:, 0] * b, V1).pdf(y1), -30, 30, points=[0])[0]
close(np.log(val), lR(x1, V1, y1), "REMLの積分", 1e-6)
T = spd(p)
close(lR(X @ T, V, y), lR(X, V, y) - np.log(abs(np.linalg.det(T))), "Xの取り替え")


# ---------- 一元配置 ----------
def oneway_fit(Y, reml):
    K, n = Y.shape
    m = Y.mean(1); ssb = n * ((m - Y.mean()) ** 2).sum(); ssw = ((Y - m[:, None]) ** 2).sum()
    lam = ssb / (K - 1 if reml else K); s = ssw / (K * (n - 1))
    if lam >= s:
        return s, (lam - s) / n
    return (ssb + ssw) / (K * n - (1 if reml else 0)), 0.0


def oneway_num(Y, reml):
    K, n = Y.shape
    X = np.ones((K * n, 1)); y = Y.ravel()

    def neg(th):
        s, sb = th
        V = linalg.block_diag(*[s * np.eye(n) + sb * np.ones((n, n))] * K)
        v = lR(X, V, y) if reml else stats.multivariate_normal(np.full(K * n, y.mean()), V).logpdf(y)
        return -v

    res = [optimize.minimize(neg, x0, bounds=[(1e-4, None), (0, None)], method="L-BFGS-B",
                             options={"ftol": 1e-14, "gtol": 1e-10}) for x0 in ([1, 1], [2, .01])]
    return min(res, key=lambda z: z.fun).x


for k in range(6):
    Y = rng.standard_normal((4, 3)) + rng.standard_normal((4, 1)) * (0 if k < 3 else 2)
    for reml in (True, False):
        close(oneway_fit(Y, reml), oneway_num(Y, reml), "一元配置の閉じた式", 2e-4)

# F_{2,6} の閉じた式と確率
for x in (0.25, 1.0, 1.5):
    close(stats.f.sf(x, 2, 6), (1 + x / 3) ** -3, "F(2,6)")
close(stats.f.cdf(1, 2, 6), 37 / 64, "REML 0 の確率")
close(stats.f.cdf(1.5, 2, 6), 19 / 27, "ML 0 の確率")
close(stats.f.cdf(0.25, 2, 6), 469 / 2197, "gamma=1")
ok(abs(stats.chi2.cdf(3, 2) - 0.777) < 5e-4 and abs(np.exp(-1.5) - 0.2231) < 5e-5, "K固定の極限")
ok(abs(stats.f.cdf(1.5, 2, 3 * 10**6) - stats.chi2.cdf(3, 2)) < 1e-4, "n大")
ok(abs(stats.chi2.isf(0.1, 1) - 2.706) < 1e-3, "2.706")


def h(u, n):
    return n * np.log((n - 1 + u) / n) - np.log(u)


eps = 1e-4
close((h(1 + eps, 4) - 2 * h(1, 4) + h(1 - eps, 4)) / eps**2, 3 / 4, "h''", 1e-5)

# ---------- ヘンダーソン、BLUP ----------
N, p, q = 8, 3, 4
X = rng.standard_normal((N, p)); Z = rng.standard_normal((N, q)); G = spd(q); R = spd(N); y = rng.standard_normal(N)
V = Z @ G @ Z.T + R; Vi = np.linalg.inv(V); Ri = np.linalg.inv(R); H = X.T @ Vi @ X
C = np.block([[X.T @ Ri @ X, X.T @ Ri @ Z], [Z.T @ Ri @ X, Z.T @ Ri @ Z + np.linalg.inv(G)]])
W = np.hstack([X, Z]); sol = np.linalg.solve(C, W.T @ Ri @ y)
bh = np.linalg.solve(H, X.T @ Vi @ y)
close(sol[:p], bh, "GLS"); close(sol[p:], G @ Z.T @ Vi @ (y - X @ bh), "BLUP")
M = Z.T @ Ri @ Z + np.linalg.inv(G)
close(Vi, Ri - Ri @ Z @ np.linalg.solve(M, Z.T @ Ri), "Woodbury")
# 誤差の共分散: 推定量の係数から直接
L = np.linalg.solve(C, W.T @ Ri)  # u_hat = L Y
E = np.vstack([np.zeros((p, q)), np.eye(q)])
A_b = L @ Z - E  # u_hat - (0,b) = L W(beta,b) + L eps - (0,b)
close(L @ X, np.vstack([np.eye(p), np.zeros((q, p))]), "不偏性")
close(A_b @ G @ A_b.T + L @ R @ L.T, np.linalg.inv(C), "C^-1 が誤差の共分散")
Lb = L[p:]
close(Lb @ V @ Lb.T, G - np.linalg.inv(C)[p:, p:], "Var b_hat = G - Var(err)")
# 最良性: 不偏な別の予測量の誤差は大きい
cb, cz = rng.standard_normal(p), rng.standard_normal(q)
a_star = np.concatenate([cb, cz]) @ L
mse = lambda a: a @ V @ a - 2 * a @ (Z @ G @ cz) + cz @ G @ cz
N0 = linalg.null_space(X.T)
for _ in range(20):
    d = N0 @ rng.standard_normal(N - p) * 0.3
    close(mse(a_star + d), mse(a_star) + d @ V @ d, "最良性の分解")
# 反例 eps=2b
ok(np.isclose((3 / 5 - 1) ** 2, 4 / 25), "反例の平均2乗誤差")

# ---------- 3回の患者 ----------
Z = np.array([[1, 0], [1, 1], [1, 2.]]); G = np.diag([8, 2.]); r = np.array([2, -1, -4.])
bhat = np.linalg.solve(Z.T @ Z / 8 + np.linalg.inv(G), Z.T @ r / 8)
close(bhat, [0, -1], "b_hat"); close(G @ Z.T @ np.linalg.solve(Z @ G @ Z.T + 8 * np.eye(3), r), [0, -1], "別の式")
close(np.polyfit([0, 1, 2], r, 1), [-3, 2], "個人の直線")
close(np.linalg.inv(Z.T @ Z / 8 + np.linalg.inv(G))[1, 1], 32 / 27, "予測誤差の分散")

# ---------- 正規でない反例 ----------
dens = lambda y: 0.5 * (stats.norm.pdf(y - 1) + stats.norm.pdf(y + 1))
mse_tanh = integrate.quad(lambda y: (1 - np.tanh(y) ** 2) * dens(y), -12, 12)[0]
ok(abs(mse_tanh - 0.450) < 0.002 and mse_tanh < 0.5, f"tanh の誤差 {mse_tanh}")

# ---------- ジェームズ・スタイン ----------
close(integrate.quad(lambda x: stats.chi2.pdf(x, 5) / x, 0, np.inf)[0], 1 / 3, "E 1/chi2_5")

# ---------- Kackar-Harville の反例 ----------
m2 = integrate.dblquad(lambda y2, y1: (0.8 * y1 + 0.2 * y2) ** 2 * stats.norm.pdf(y1) * stats.norm.pdf(y2) * 8,
                       0, 9, lambda y1: y1, lambda y1: 9)[0]
# 第1象限の |y1|<|y2| の領域。符号の違いで交差項が消えるので2乗の項だけを比べる
m2 = integrate.dblquad(lambda y2, y1: (0.64 * y1**2 + 0.04 * y2**2) * stats.norm.pdf(y1) * stats.norm.pdf(y2) * 8,
                       0, 9, lambda y1: y1, lambda y1: 9)[0]
close(m2, 0.68 - 1.2 / np.pi, "反例の分散", 1e-6)
ok(m2 < 0.5 and abs(m2 - 0.298) < 5e-4, "0.298")

# ---------- 凹性 ----------
N, p = 5, 2
X = rng.standard_normal((N, p))
phi = lambda V: np.linalg.inv(X.T @ np.linalg.solve(V, X))
for _ in range(50):
    V1, V2 = spd(N), spd(N)
    ok(np.linalg.eigvalsh(phi((V1 + V2) / 2) - (phi(V1) + phi(V2)) / 2).min() > -1e-10, "凹性")

# ---------- 積分OU ----------
al, tau = 1.3, 0.9
for s, t in [(0.5, 2.0), (1.7, 1.7), (3.0, 0.4)]:
    f = lambda v, u: tau**2 / (2 * al) * np.exp(-al * abs(u - v))
    # |u-v| の折れ目で分けて積分
    num = integrate.quad(lambda u: integrate.quad(f, 0, t, args=(u,), points=[u] if u < t else None)[0], 0, s,
                         points=[t] if t < s else None, limit=200)[0]
    formula = tau**2 / (2 * al**3) * (2 * al * min(s, t) + np.exp(-al * s) + np.exp(-al * t) - 1 - np.exp(-al * abs(t - s)))
    close(num, formula, "積分OUの共分散", 1e-7)
# 別法: (U,I) の線形SDE の厳密な共分散
F = np.array([[-al, 0], [1, 0.]]); Q = np.array([[tau**2, 0], [0, 0.]]); S0 = np.diag([tau**2 / (2 * al), 0])


def var_I(t):
    big = linalg.expm(np.block([[-F, Q], [np.zeros((2, 2)), F.T]]) * t)
    Phi = big[2:, 2:].T
    return (Phi @ S0 @ Phi.T + Phi @ big[:2, 2:])[1, 1]


close(var_I(1.4), tau**2 / al**3 * (al * 1.4 - 1 + np.exp(-al * 1.4)), "分散（線形SDE）", 1e-8)
k = 0.8
for a_ in (1e2, 1e4):
    cov = k**2 * a_**2 / (2 * a_**3) * (2 * a_ * 1 + np.exp(-a_) + np.exp(-2 * a_) - 1 - np.exp(-a_))
    ok(abs(cov - k**2) < k**2 / a_, "ブラウン運動の極限")

# 演習B4
x = al * 0.6; h_ = 0.6
I = lambda s, t: tau**2 / (2 * al**3) * (2 * al * min(s, t) + np.exp(-al * s) + np.exp(-al * t) - 1 - np.exp(-al * abs(t - s)))
close(I(h_, h_), tau**2 / al**3 * (x - 1 + np.exp(-x)), "B4 分散")
close(I(h_, 2 * h_) - I(h_, h_), tau**2 / (2 * al**3) * (1 - np.exp(-x)) ** 2, "B4 共分散")

# ---------- 3時点の非識別 ----------
def cov3(sb, v, rho, s2):
    return [sb + v + s2, sb + v * rho, sb + v * rho**2]


close(cov3(1, 1, .5, .5), [2.5, 1.5, 1.25], "3時点1")
close(cov3(7 / 8, 25 / 24, .6, 7 / 12), [2.5, 1.5, 1.25], "3時点2")


# フィッシャー情報量
def se(times, K=100):
    al, v, s2 = np.log(2), 1.0, .5
    p = np.array([al, 2 * al * v, s2])
    d = np.abs(times[:, None] - times[None, :])
    Vf = lambda p: p[1] / (2 * p[0]) * np.exp(-p[0] * d) + p[2] * np.eye(len(times))
    Vi = np.linalg.inv(Vf(p))
    D = [(Vf(p + 1e-6 * e) - Vf(p - 1e-6 * e)) / 2e-6 for e in np.eye(3)]
    I = K / 2 * np.array([[np.trace(Vi @ a @ Vi @ b) for b in D] for a in D])
    C = np.linalg.inv(I)
    s = np.sqrt(np.diag(C))
    return s, C[0, 2] / s[0] / s[2]


for n, ref in [(3, (.53, 1.80, .55)), (6, (.25, .85, .27)), (12, (.16, .54, .17))]:
    s, rho = se(np.arange(n.__float__()))
    ok(np.all(np.abs(s - ref) < 0.006), f"表 n={n}: {s}")
    if n == 3:
        ok(abs(rho + 0.94) < 0.005, f"相関 {rho}")

# ---------- ムンドラック ----------
for n, val in [(2, 1.5), (8, 1.125), (50, 1.02)]:
    Sw, Sb, lam = n - 1, n + 1, 1 + n
    close(1 + (Sb / lam) / (Sw + Sb / lam), val, "極限")
# 大きな標本で直接 GLS
K, n = 200000, 2
m = rng.standard_normal((K, 1)); x = m + rng.standard_normal((K, n))
yy = x + x.mean(1, keepdims=True) + rng.standard_normal((K, 1)) + rng.standard_normal((K, n))
Vi = np.linalg.inv(np.eye(n) + np.ones((n, n)))
Xd = np.stack([np.ones_like(x), x], axis=2)
coef = np.linalg.solve(np.einsum("kia,ij,kjb->ab", Xd, Vi, Xd), np.einsum("kia,ij,kj->a", Xd, Vi, yy))
ok(abs(coef[1] - 1.5) < 0.01, f"GLSの極限 {coef}")
# 不つり合いでの(b)
ni = rng.integers(2, 6, 20)
xs = [rng.standard_normal(k) + rng.standard_normal() for k in ni]; ys = [rng.standard_normal(k) + u for k, u in zip(ni, xs)]
Xf = np.vstack([np.column_stack([np.ones(k), u, np.full(k, u.mean())]) for k, u in zip(ni, xs)])
Vf = linalg.block_diag(*[np.eye(k) + 0.7 * np.ones((k, k)) for k in ni]); yf = np.concatenate(ys)
co = np.linalg.solve(Xf.T @ np.linalg.solve(Vf, Xf), Xf.T @ np.linalg.solve(Vf, yf))
within = sum((u - u.mean()) @ w for u, w in zip(xs, ys)) / sum(((u - u.mean()) ** 2).sum() for u in xs)
close(co[1], within, "クラスタ内推定量")
# 演習B3
close(1 - 1.5 * (9 / 5) / (3 + 9 / 5), 0.4375, "B3")

# ---------- 演習の数値 ----------
Y = np.array([[4, 5, 6], [7, 8, 9], [5, 7, 6.]])
close(oneway_fit(Y, True), [1, 2], "A1 REML"); close(oneway_fit(Y, False), [1, 11 / 9], "A1 ML")
close(6 / 7 * (Y.mean(1) - Y.mean()), [-8 / 7, 10 / 7, -2 / 7], "A1 b")
ok(abs(stats.f.isf(.05, 2, 6) - 5.14) < 0.005, "F(2,6)")
for n, w, b, v in [(3, .5, 3, 2), (12, .8, 4.8, .8)]:
    close([4 * n / (4 * n + 12), 6 * w, 4 * 12 / (12 + 4 * n)], [w, b, v], "A2")
t = np.array([0, 1, 3.])
close(2 + 4 * 0.5 ** np.abs(t[:, None] - t[None, :]) + np.eye(3), [[7, 4, 2.5], [4, 7, 3], [2.5, 3, 7]], "A3")
close([.5 * 4 * (1 - 1 / 5), 4 - 1.6], [1.6, 2.4], "B1")
lr = 50 * h(1.6, 4)
ok(abs(lr - 4.46) < 0.01 and abs(stats.chi2.sf(lr, 1) / 2 - 0.0174) < 3e-4, f"B2 {lr}")
# C2: REML の尤度比の式を尤度から確かめる
for _ in range(5):
    Y = rng.standard_normal((5, 3)) + rng.standard_normal((5, 1))
    K, n = Y.shape; m = Y.mean(1)
    Fv = (n * ((m - Y.mean()) ** 2).sum() / (K - 1)) / (((Y - m[:, None]) ** 2).sum() / (K * (n - 1)))
    X = np.ones((15, 1))
    V_of = lambda s, sb: linalg.block_diag(*[s * np.eye(n) + sb * np.ones((n, n))] * K)
    s1, sb1 = oneway_fit(Y, True)
    s0 = ((Y - Y.mean()) ** 2).sum() / 14
    got = 2 * (lR(X, V_of(s1, sb1), Y.ravel()) - lR(X, V_of(s0, 0), Y.ravel()))
    want = 14 * np.log((4 * Fv + 10) / 14) - 4 * np.log(Fv) if Fv > 1 else 0.0
    close(got, want, "C2", 1e-7)
# C3(b)
tt = np.array([0, .4, 1.5]); al, v = .7, 2.0
Vm = v * np.exp(-al * np.abs(tt[:, None] - tt[None, :])); c = v * np.exp(-al * (1.5 + .8 - tt))
close(np.linalg.solve(Vm, c), [0, 0, np.exp(-al * .8)], "C3b")

# ---------- 本文の追加の例 ----------
G = np.array([[4, -1], [-1, 1.]])
Zt = np.array([[1, 0], [1, 1], [1, 2], [1, 4.]])
S = Zt @ G @ Zt.T + 2 * np.eye(4)
close(np.diag(S), [6, 5, 6, 14], "傾きの分散")
close([S[0, 2], S[2, 3]], [2, 6], "傾きの共分散")
close(S[2, 3] / np.sqrt(S[2, 2] * S[3, 3]), np.sqrt(3 / 7), "相関")
# REML のスコアを数値微分と比べる
N, p = 6, 2
X = rng.standard_normal((N, p)); y = rng.standard_normal(N); V0, V1 = spd(N), spd(N)
Vi = np.linalg.inv(V0); Ph = np.linalg.inv(X.T @ Vi @ X); Q = Vi - Vi @ X @ Ph @ X.T @ Vi
num = (lR(X, V0 + 1e-6 * V1, y) - lR(X, V0 - 1e-6 * V1, y)) / 2e-6
close(num, -.5 * np.trace(Q @ V1) + .5 * y @ Q @ V1 @ Q @ y, "REMLのスコア", 1e-5)
close(Q @ V0 @ Q, Q, "QVQ=Q")
# 3人の例
Y = np.array([[12, 14, 13], [9, 8, 10], [15, 17, 16.]])
W = np.hstack([np.ones((9, 1)), np.kron(np.eye(3), np.ones((3, 1)))])
C = W.T @ W / 2 + np.diag([0, .25, .25, .25])
close(np.linalg.solve(C, W.T @ Y.ravel() / 2), [38 / 3, 2 / 7, -22 / 7, 20 / 7], "3人の例")
close(np.diag(np.linalg.inv(C)), [14 / 9, 12 / 7, 12 / 7, 12 / 7], "3人の例の誤差分散")
# alpha -> 0 で傾きの変量効果
v, a_ = 1.7, 1e-4
cov = v / a_**2 * (2 * a_ * 1 + np.expm1(-a_) + np.expm1(-2 * a_) - np.expm1(-a_))
ok(abs(cov - v * 1 * 2) < 1e-2, f"傾きの極限 {cov}")

# ---------- 不つり合いの変量切片の式 ----------
ni = np.array([2, 3, 5, 1])
ys = [rng.standard_normal(k) + rng.standard_normal() for k in ni]
yv = np.concatenate(ys); Nn = len(yv); X = np.ones((Nn, 1))
def crit(g):
    wi = ni / (1 + ni * g); m = np.array([u.mean() for u in ys]); mu = wi @ m / wi.sum()
    Q = sum(((u - u.mean()) ** 2).sum() for u in ys) + wi @ (m - mu) ** 2
    return (Nn - 1) * np.log(Q) + np.log1p(ni * g).sum() + np.log(wi.sum()), Q
diffs = []
for g in (0.0, 0.3, 2.0):
    c_, Q = crit(g)
    Vg = Q / (Nn - 1) * linalg.block_diag(*[np.eye(k) + g * np.ones((k, k)) for k in ni])
    diffs.append(-2 * lR(X, Vg, yv) - c_)
close(diffs, diffs[0], "profile REML（定数差）")
# ---------- 変量傾きを落とす ----------
tt = np.arange(4.0); St = ((tt - tt.mean()) ** 2).sum()
close((1 + St) / St / ((1 + St / 3) / St), 9 / 4, "分散の比")
K = 100000
bb = rng.standard_normal((K, 2)); Ys = bb[:, :1] + bb[:, 1:] * tt + rng.standard_normal((K, 4))
s_i = (Ys @ (tt - tt.mean())) / St
res = Ys - Ys.mean(1, keepdims=True) - s_i.mean() * (tt - tt.mean())
ok(abs((res**2).sum() / (K * 3 - 1) - (1 + St / 3)) < 0.05, "残差分散の極限")
ok(abs(s_i.var() - (1 + 1 / St)) < 0.03, "傾きの分散")
Xs = np.column_stack([np.ones(4), tt]); Vw = np.linalg.inv(np.eye(4) + 2.7 * np.ones((4, 4)))
gls = np.linalg.solve(K * Xs.T @ Vw @ Xs, Xs.T @ Vw @ Ys.sum(0))
close(gls[1], s_i.mean(), "GLSの傾き")

# ---------- 分散比の区間 ----------
Y = np.array([[12, 14, 13], [9, 8, 10], [15, 17, 16.]]); m = Y.mean(1)
ssb = 3 * ((m - Y.mean()) ** 2).sum(); ssw = ((Y - m[:, None]) ** 2).sum()
close([ssb, ssw, (ssb / 2) / (ssw / 6)], [74, 6, 37], "区間の例の平方和")
fU, fL = stats.f.isf(.025, 2, 6), stats.f.ppf(.025, 2, 6)
ok(abs(fU - 7.26) < 0.005 and abs(1 / fL - 39.33) < 0.005, "F の点")
ok(abs((37 / fU - 1) / 3 - 1.37) < 0.005 and abs((37 / fL - 1) / 3 - 485) < 1, "区間の両端")

# ---------- G が特異なヘンダーソン ----------
N, p, q = 8, 3, 4
X = rng.standard_normal((N, p)); Z = rng.standard_normal((N, q)); A2 = rng.standard_normal((q, 2)); G = A2 @ A2.T
R = spd(N); y = rng.standard_normal(N); Ri = np.linalg.inv(R); Vi = np.linalg.inv(Z @ G @ Z.T + R)
C2 = np.block([[X.T @ Ri @ X, X.T @ Ri @ Z @ G], [Z.T @ Ri @ X, np.eye(q) + Z.T @ Ri @ Z @ G]])
u = np.linalg.solve(C2, np.concatenate([X.T @ Ri @ y, Z.T @ Ri @ y]))
bh = np.linalg.solve(X.T @ Vi @ X, X.T @ Vi @ y)
close(u[:p], bh, "特異G: beta"); close(G @ u[p:], G @ Z.T @ Vi @ (y - X @ bh), "特異G: b")

# ---------- U(0)=0 の積分 OU ----------
def var_I0(t):
    F = np.array([[-al, 0], [1, 0.]])
    Q = np.array([[tau**2, 0], [0, 0.]])
    big = linalg.expm(np.block([[-F, Q], [np.zeros((2, 2)), F.T]]) * t)
    return (big[2:, 2:].T @ big[:2, 2:])[1, 1]


close(var_I0(1e-3) / (tau**2 * 1e-9 / 3), 1, "U(0)=0 の分散", 2e-3)

# ---------- ケンワード・ロジャー（つり合い型。平均だけ、2群） ----------
def kr(K, n, X, l, s2=1.3, sb=0.7):
    Vr = [np.eye(K * n), np.kron(np.eye(K), np.ones((n, n)))]
    V = s2 * Vr[0] + sb * Vr[1]
    Vi = np.linalg.inv(V); Phi = np.linalg.inv(X.T @ Vi @ X)
    Pm = Vi - Vi @ X @ Phi @ X.T @ Vi
    W = np.linalg.inv(np.array([[np.trace(Pm @ a @ Pm @ b) / 2 for b in Vr] for a in Vr]))
    P = [-X.T @ Vi @ a @ Vi @ X for a in Vr]
    U = sum(W[r, s] * (X.T @ Vi @ Vr[r] @ Vi @ Vr[s] @ Vi @ X - P[r] @ Phi @ P[s]) for r in range(2) for s in range(2))
    PhiA = Phi + 2 * Phi @ U @ Phi
    a = np.array([l @ Phi @ Pr @ Phi @ l for Pr in P]) / (l @ Phi @ l)
    eta = a @ W @ a
    B = 7 * eta / 2
    E = 1 / (1 - eta)
    VF = 2 * (1 - B / 7) / ((1 - 2 * B / 7) ** 2 * (1 - 4 * B / 7))
    m = 4 + 3 / (VF / (2 * E**2) - 1)
    return Phi, PhiA, eta, m, m / (E * (m - 2))


for K, n in ((6, 3), (10, 4)):
    Phi, PhiA, eta, m, kf = kr(K, n, np.ones((K * n, 1)), np.array([1.0]))
    close(PhiA, Phi, "KR 補正0"); close([eta, m, kf], [2 / (K - 1), K - 1, 1], "KR 一元配置")
K, n = 8, 3
g = np.repeat((np.arange(K) >= 3).astype(float), n)
Phi, PhiA, eta, m, kf = kr(K, n, np.column_stack([np.ones(K * n), g]), np.array([0.0, 1.0]))
close(PhiA, Phi, "KR 2群の補正0"); close([eta, m, kf], [2 / (K - 2), K - 2, 1], "KR 2群")

# ---------- クラスタ内推定量は時間で変わらない a_i を消す ----------
x = rng.standard_normal((1000, 4)) * (1 + rng.random((1000, 1)))
d = x - x.mean(1, keepdims=True)
for ai in (x.var(1, keepdims=True), d[:, :1], d[:, :1] ** 3):
    close((d * (x + ai)).sum() / (d**2).sum(), 1.0, "a_i が消える")

print(f"check_ch03: {n_checks} 件すべて一致")
