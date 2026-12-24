"""第9章（ガウス系）の検算。1つでも合わなければ assert で止まり、終了コードは 0 以外になる。

使い方: python check_ch09.py
厳密値は sympy、数値は numpy / scipy（既定の許容誤差 1e-9）。有限個の例の検査で、証明の代わりではない。
(M) と書いた所だけ乱数を使う（シード 9009。行列の例を作るためで、推定はしない）。
"""
import numpy as np
import sympy as sp
from scipy import integrate, stats

Phi = stats.norm.cdf
COUNT = 0


def ok(cond, name):
    global COUNT
    assert bool(cond), name
    COUNT += 1


def close(a, b, name, tol=1e-9):
    ok(np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=0, atol=tol), name)


def cond(S, a, b):
    """平均0のガウスベクトルで、成分 b を与えたときの成分 a の係数と条件付き共分散（一般逆行列）。"""
    S = np.asarray(S, float)
    G = np.linalg.pinv(S[np.ix_(b, b)], rcond=1e-10)
    B = S[np.ix_(a, b)] @ G
    return B, S[np.ix_(a, a)] - B @ S[np.ix_(b, a)]


rng = np.random.default_rng(9009)  # (M)

# ---- 9.1 ----
f = lambda y, x: 2 * np.exp(-(x * x + y * y) / 2) / (2 * np.pi) * x * y
close(2 * integrate.dblquad(f, 0, 12, 0, 12)[0], 2 / np.pi, "共分散 2/pi", 1e-7)
S3 = rng.normal(size=(3, 3)); S3 = S3 @ S3.T; m3 = np.array([1.0, -2.0, 0.5]); x3 = np.array([0.3, 0.1, -1.0])
dens = np.exp(-0.5 * (x3 - m3) @ np.linalg.solve(S3, x3 - m3)) / np.sqrt((2 * np.pi) ** 3 * np.linalg.det(S3))
close(dens, stats.multivariate_normal(m3, S3).pdf(x3), "密度の式")

# ---- 9.3 補題・定理：特異な Sigma_YY と一般逆行列（M）----
A = rng.normal(size=(5, 3)); S = A @ A.T                       # 階数3、X=成分0、Y=成分1..4
SY, SXY = S[1:, 1:], S[:1, 1:]
G0 = np.linalg.pinv(SY, rcond=1e-10)
P = SY @ G0
W1, W2 = rng.normal(size=(4, 4)), rng.normal(size=(4, 4))
G1 = G0 + (np.eye(4) - G0 @ SY) @ W1 + W2 @ (np.eye(4) - P)    # 別の一般逆行列（非対称）
close(SY @ G1 @ SY, SY, "一般逆行列", 1e-8)
B0, B1 = SXY @ G0, SXY @ G1
ok(np.max(np.abs(B0 - B1)) > 1e-3, "解が違う")
for B in (B0, B1):
    close(B @ SY, SXY, "正規方程式", 1e-8)
close(B0 @ A[1:], B1 @ A[1:], "B(Y-m) は同じ", 1e-8)
close(B0 @ SXY.T, B1 @ SXY.T, "B Sigma_YX は同じ", 1e-8)

# 図の条件付き分布（相関 0.6）
B, C = cond([[1, .6], [.6, 1]], [0], [1]); close([B[0, 0], C[0, 0]], [.6, .64], "図2")
# 例題1
SS = sp.Matrix([[100, 100, 100], [100, 150, 100], [100, 100, 150]])
B = SS[0, 1:] * SS[1:, 1:].inv()
ok(B == sp.Matrix([[sp.Rational(2, 5)] * 2]) and SS[0, 0] - (B * SS[1:, 0])[0] == 20, "例題1(1)")
close(50 + .4 * 12 + .4 * 6, 57.2, "例題1 平均")
close((60 - 57.2) / np.sqrt(20), .626, "例題1 z", 5e-4); close(1 - Phi(np.array([.62, .63])), [.2676, .2643], "付表", 5e-5)
close(.2676 - .6 * .0033, .2656, "例題1 補間", 5e-5); close(1 - Phi((60 - 57.2) / np.sqrt(20)), .266, "例題1 確率", 5e-4)
T = sp.Matrix([[1, 0], [0, 1], [sp.Rational(1, 2)] * 2]); SY3 = T * SS[1:, 1:] * T.T; SX3 = SS[0, 1:] * T.T
ok(SY3.det() == 0 and SX3 == sp.Matrix([[100, 100, 100]]), "例題1(3) 特異")
for b in ([sp.Rational(2, 5)] * 2 + [0], [0, 0, sp.Rational(4, 5)]):
    b = sp.Matrix([b]); ok(b * SY3 == SX3 and 100 - (b * SX3.T)[0] == 20, "例題1(3) 解")
close([50 + .8 * 9, 50 + .8 * 20], [57.2, 66], "例題1(3) 値")

# ---- 9.5 ----
c = sp.Matrix([1, -sp.sqrt(2), 1]); r = sp.Rational(9, 10)
q = (c.T * sp.Matrix([[1, r, 0], [r, 1, r], [0, r, 1]]) * c)[0]
ok(sp.simplify(q - (4 - sp.Rational(18, 5) * sp.sqrt(2))) == 0 and q < 0, "正定値でない相関")
r1, r2 = sp.symbols("r1 r2", real=True)
ok(sp.expand(sp.Matrix([[1, r1, 0], [r1, 1, r2], [0, r2, 1]]).det() - (1 - r1 ** 2 - r2 ** 2)) == 0, "相関行列の行列式")
ok(np.linalg.eigvalsh([[1, .7, 0], [.7, 1, .7], [0, .7, 1]]).min() > 0, "相関 0.7, 0.7, 0 は許される")
t = np.sort(rng.uniform(0, 1, 7))
L = np.where(np.tri(7) > 0, np.sqrt(np.diff(np.r_[0, t]))[None, :], 0)
close(np.linalg.cholesky(np.minimum.outer(t, t)), L, "s^t のコレスキー")

# ---- A1〜A4 ----
SA = sp.Matrix([[4, 2, 0], [2, 3, 1], [0, 1, 2]]); u = sp.Matrix([1, -2, 1])
ok((u.T * SA * u)[0] == 6 and SA * u == sp.Matrix([0, -3, 0]) and SA.det() == 12, "A1")
ok(SA[0, 1] - sp.Rational(2, 3) * SA[1, 1] == 0, "A1(3)")
close(3 / np.sqrt(6), 1.2247, "A1 z", 5e-5); close(1 - Phi(np.array([1.22, 1.23])), [.1112, .1093], "A1 付表", 5e-5)
close(.1112 - .47 * .0019, .1103, "A1 補間", 5e-5); close(1 - Phi(3 / np.sqrt(6)), .110, "A1 確率", 5e-4)
AA = sp.Matrix([[1, 1], [1, -1], [2, 0]]); S2 = sp.Matrix([[2, 0, 2], [0, 2, 2], [2, 2, 4]])
ok(AA * AA.T == S2 and S2 * sp.Matrix([1, 1, -1]) == sp.zeros(3, 1), "A2")
B, C = cond(S2.tolist(), [0], [2]); close([B[0, 0], C[0, 0]], [.5, 1], "A2(3)")
B, C = cond(S2.tolist(), [2], [0, 1]); close(np.r_[B[0], C[0]], [1, 1, 0], "A2(3) 退化")
ok(sp.Rational(3 * (1 + 16), 2) != 3 * sp.Rational(5, 2) ** 2, "A3(エ)")
close([130 + .6 * 30, 225 * (1 - .36), 1 - Phi(1)], [148, 144, .1587], "A4", 5e-5)

# ---- B1 ----
val, vec = np.linalg.eigh(S); pos = val > 1e-9
ok(pos.sum() == 3, "階数")
Ar = vec[:, pos] * np.sqrt(val[pos]); G = np.linalg.pinv(S, rcond=1e-10)
G = G + (np.eye(5) - G @ S) @ rng.normal(size=(5, 5)) + rng.normal(size=(5, 5)) @ (np.eye(5) - S @ G)
ok(np.max(np.abs(G - G.T)) > 1e-3, "非対称な一般逆行列"); close(Ar.T @ G @ Ar, np.eye(3), "B1(2)", 1e-7)
# ---- B2 ----
close(stats.norm.expect(abs) ** 3 * 6, 6 * (2 / np.pi) ** 1.5, "B2(3)", 1e-7)
close(6 * (2 / np.pi) ** 1.5, 3.05, "B2 値", 5e-3)
# ---- B3 ----
n = 5; one = np.ones(n)
SB = np.block([[np.eye(n), one[:, None] / n], [one[None] / n, np.array([[1 / n]])]])
B, C = cond(SB, list(range(n)), [n]); close(B[:, 0], one, "B3 係数"); close(C, np.eye(n) - np.ones((n, n)) / n, "B3 共分散")
ok(np.linalg.matrix_rank(C) == n - 1, "B3 階数")
# ---- B4 ----
s_, t_, u_, r_ = sp.symbols("s t u r", positive=True)
w = ((u_ - t_) / (u_ - s_), (t_ - s_) / (u_ - s_))
ok(sp.simplify(t_ - w[0] * s_ - w[1] * u_) == 0, "B4 X_u と無相関")
ok(sp.simplify(r_ - w[0] * r_ - w[1] * r_) == 0, "B4 X_r (r<=s) と無相関")
ok(sp.simplify(t_ - w[0] * s_ - w[1] * t_ - (t_ - s_) * (u_ - t_) / (u_ - s_)) == 0, "B4 分散")
# ---- B5 ----
ts = np.array([0., .3, .7, 1.6, 2.]); K = np.exp(-1.3 * np.abs(np.subtract.outer(ts, ts)))
B, C = cond(K, [4], [0, 1, 2, 3]); close(B[0], [0, 0, 0, np.exp(-1.3 * .4)], "B5(2)"); close(C, 1 - np.exp(-2.6 * .4), "B5(2) 分散")
ts = np.arange(3.); K = np.exp(-np.subtract.outer(ts, ts) ** 2 / 2)
B, C = cond(K, [2], [0, 1]); e = np.exp(-1)
close(B[0], [-e, np.exp(-.5) * (1 + e)], "B5(3)"); close(C, (1 - e) * (1 - e * e), "B5(3) 分散")
close([-e, np.exp(-.5) * (1 + e), (1 - e) * (1 - e * e), 1 - e], [-.368, .830, .547, .632], "B5 小数", 5e-4)
# ---- B6 ----
x, y = sp.symbols("x y", positive=True)
V = 2 * sp.integrate(sp.integrate(x, (x, 0, y)), (y, 0, 1)); ct = sp.integrate(x, (x, 0, t_)) + sp.integrate(t_, (x, t_, 1))
ok(V == sp.Rational(1, 3) and sp.expand(ct - (t_ - t_ ** 2 / 2)) == 0, "B6")
ok(sp.Rational(1, 2) / V == sp.Rational(3, 2) and 1 - sp.Rational(1, 4) / V == sp.Rational(1, 4), "B6(3)")
# ---- C1 ----
for al in (.5, 1., 1.5, 1.9):
    g = lambda v: 2 * np.sin(v / 2) ** 2 / v ** (1 + al)
    def I(xx):
        # [0,40] は直接、尾は 1/v^{1+al} の積分から cos の部分を引く
        a = integrate.quad(lambda v: 2 * np.sin(xx * v / 2) ** 2 / v ** (1 + al), 0, 40, limit=2000)[0]
        c_ = integrate.quad(lambda v: v ** (-1 - al), 40, np.inf, weight="cos", wvar=xx)[0]
        return 2 * (a + 40 ** (-al) / al - c_)
    close(I(1.7) / I(1.0), 1.7 ** al, "C1(3) 積分表示", 1e-5)
pts = np.r_[-2.0, -.7, .2, 1, 2, 3.1]
Kal = lambda al: .5 * (np.abs(pts)[:, None] ** al + np.abs(pts)[None] ** al - np.abs(np.subtract.outer(pts, pts)) ** al)
for al in (.3, 1, 1.7, 2):
    ok(np.linalg.eigvalsh(Kal(al)).min() > -1e-10, "C1(3)(4) 正定値")
for al in (2.1, 3, 4):
    det = 2 ** al - 4 ** (al - 1); ok(det < 0, "C1(4)"); close(det, 2 ** al * (1 - 2 ** (al - 2)), "C1(4) 式")
    ok(np.linalg.eigvalsh(Kal(al)).min() < 0, "C1(4) 固有値")
# ---- C2(3) ----
tt = np.array([1, .5, .25, .75]); K = np.minimum.outer(tt, tt)
for k, (b, s2) in {1: ([.5], .25), 2: ([0, .5], .125), 3: ([.5, .5, 0], .125)}.items():
    B, C = cond(K, [k], list(range(k))); close(B[0], b, "C2 係数"); close(C, s2, "C2 分散")
# ---- C3 ----
S6 = rng.normal(size=(6, 6)); S6 = S6 @ S6.T; La = np.linalg.inv(S6); a, b = [0, 3], [1, 2, 4, 5]
B, C = cond(S6, a, b); IA = np.linalg.inv(La[np.ix_(a, a)])
close(B, -IA @ La[np.ix_(a, b)], "C3(1)", 1e-7); close(C, IA, "C3(1) 共分散", 1e-7)
rho = .7; d = 5; K = rho ** np.abs(np.subtract.outer(np.arange(d), np.arange(d)))
Lam = (np.diag([1, 1 + rho ** 2, 1 + rho ** 2, 1 + rho ** 2, 1]) - rho * (np.eye(d, k=1) + np.eye(d, k=-1))) / (1 - rho ** 2)
close(Lam @ K, np.eye(d), "C3(3)")
B, C = cond(K, [2], [0, 1, 3, 4]); close(B[0], [0, rho / (1 + rho ** 2), rho / (1 + rho ** 2), 0], "C3(3) 係数")
close(C, (1 - rho ** 2) / (1 + rho ** 2), "C3(3) 分散")
B, C = cond(K, [0], [1, 2, 3, 4]); close(B[0], [rho, 0, 0, 0], "C3(3) 端 j=1")
B, C = cond(K, [4], [0, 1, 2, 3]); close(B[0], [0, 0, 0, rho], "C3(3) 端 j=d")
ok(sp.Matrix([[1, 0, 1], [0, 1, 1], [1, 1, 3]]).inv() == sp.Matrix([[2, 1, -1], [1, 2, -1], [-1, -1, 1]]), "C3(4)")

# ---- D1 ----  間違った共分散関数での被覆率（誤差は正規分布に従うので、乱数なしで計算できる）
def coverage(K, Kt, n, s2, xs):
    X = (np.arange(1, n + 1) - .5) / n
    out = []
    for x0 in xs:
        a = np.linalg.solve(Kt(X[:, None], X[None]) + s2 * np.eye(n), Kt(X, x0))
        St = Kt(x0, x0) - a @ Kt(X, x0)
        mse = K(x0, x0) - 2 * a @ K(X, x0) + a @ (K(X[:, None], X[None]) + s2 * np.eye(n)) @ a
        best = K(x0, x0) - K(X, x0) @ np.linalg.solve(K(X[:, None], X[None]) + s2 * np.eye(n), K(X, x0))
        ok(mse >= best - 1e-10, "D1(4) 平均二乗誤差の下限")
        out.append(2 * Phi(1.96 * np.sqrt(St / mse)) - 1)
    return np.mean(out)


ell = .2
K1 = lambda s, t: np.exp(-np.abs(s - t) / ell) + 0.0
K2 = lambda s, t: np.exp(-(s - t) ** 2 / (2 * ell ** 2)) + 0.0
xs = np.arange(1, 100) / 100
res = [coverage(a, b, 20, .01, xs) for a, b in ((K1, K1), (K2, K2), (K1, K2), (K2, K1))]
print("D1 95%予測区間の被覆率（x=0.01,...,0.99 の平均。n=20、l=0.2、sigma^2=0.01）")
print("  正しい指数型/指数型 %.4f  ガウス型/ガウス型 %.4f  真=指数型,計算=ガウス型 %.4f  真=ガウス型,計算=指数型 %.4f" % tuple(res))
close(res[:2], [.95, .95], "正しい K の被覆率", 1e-4)
close(res[2], .23, "真=指数型, 計算=ガウス型 の被覆率", 5e-3); ok(res[3] >= .999, "真=ガウス型, 計算=指数型 の被覆率")

print(f"すべて一致（{COUNT} 個の検査）")
