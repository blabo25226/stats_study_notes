"""MB3 第4章の本文と解答の検算。不一致なら AssertionError で非0終了する。

本文の式を写して微分するだけにせず、リヤプノフ方程式の数値解、作用の直接の最小化、数値積分など別の方法でも確かめる。
"""
from fractions import Fraction as F

import numpy as np
import sympy as sy
from scipy.integrate import quad
from scipy.linalg import expm, solve_continuous_lyapunov
from scipy.optimize import minimize

x, y, e, c, k = sy.symbols("x y epsilon c k", real=True)
rng = np.random.default_rng(4)
G = np.array([[0.0, -1.0], [1.0, 0.0]])
count = 0


def ok(cond, name):
    global count
    assert cond, name
    count += 1


def Z(expr):
    return sy.simplify(expr) == 0


def flux(p, b, a):
    """J_i = b_i p - eps/2 sum_j d_j (a_ij p)"""
    X = (x, y)
    return [b[i] * p - e / 2 * sum(sy.diff(a[i][j] * p, X[j]) for j in range(2)) for i in range(2)]


def div(J):
    return sy.diff(J[0], x) + sy.diff(J[1], y)


I2 = [[1, 0], [0, 1]]
# --- 勾配系、反例 (a != I) ---
U = (x**2 - 1) ** 2 / 4 + y**2 / 2
p = sy.exp(-2 * U / e)
ok(all(Z(j / p) for j in flux(p, [-sy.diff(U, x), -sy.diff(U, y)], I2)), "gradient J=0")
U = (x**2 + y**2 + x * y) / 2
p = sy.exp(-2 * U / e)
J = flux(p, [-sy.diff(U, x), -sy.diff(U, y)], [[1, 0], [0, 2]])
ok(Z(J[0] / p) and Z(J[1] / p - (y + x / 2)), "aniso J")
ok(Z(div(J) / p - (1 - 2 / e * (y + x / 2) ** 2)), "aniso div")

# --- 線形の系: リヤプノフ方程式を別に解く ---
for _ in range(200):
    d = int(rng.integers(2, 5))
    M = rng.standard_normal((d, d))
    Sig = M @ M.T + 0.3 * np.eye(d)
    N = rng.standard_normal((d, d))
    a = N @ N.T + 0.3 * np.eye(d)
    R = rng.standard_normal((d, d)) * 3
    Q = R - R.T
    eps = rng.uniform(0.05, 1)
    A = -(eps * a / 2 + Q) @ np.linalg.inv(Sig)
    ok(np.linalg.eigvals(A).real.max() < 0, "stable")
    S2 = solve_continuous_lyapunov(A, -eps * a)
    ok(np.allclose(S2, Sig, rtol=1e-7, atol=1e-7), "lyap")

# 回転する OU: 2時点の相関
for w in (-1.5, 0.7, 2.0):
    tau, eps = 0.4, 0.3
    C = expm((-np.eye(2) + w * G) * tau) * eps / 2
    ok(np.allclose(C, eps / 2 * np.exp(-tau) * (np.cos(w * tau) * np.eye(2) + np.sin(w * tau) * G)), "corr")
# C3: Q = lim (C^T - C)/(2 tau)
Sig = np.array([[2.0, 0.3], [0.3, 1.0]])
a = np.array([[1.0, 0.2], [0.2, 0.5]])
Q = 0.8 * G
A = -(0.5 * a / 2 + Q) @ np.linalg.inv(Sig)
h = 1e-6
C = expm(A * h) @ Sig
ok(np.allclose((C.T - C) / (2 * h), Q, atol=1e-5), "C3")
# A2
A = np.array([[-1.0, 2], [0, -1]])
S = solve_continuous_lyapunov(A, -np.eye(2))
ok(np.allclose(S, [[1.5, 0.5], [0.5, 0.5]]), "A2 Sigma")
ok(np.allclose(np.linalg.inv(S), [[1, -1], [-1, 3]]), "A2 inverse")
v = A + 0.5 * np.linalg.inv(S)
ok(np.allclose(v, [[-0.5, 1.5], [-0.5, 0.5]]), "A2 v")
ok(np.allclose(v.T @ np.linalg.inv(S) + np.linalg.inv(S) @ v, 0), "A2 orth")


# --- 作用の直接の最小化 (準ポテンシャルを定義から) ---
def quasi(b, jac, start, end, T=12.0, N=160, ainv=None, guesses=None):
    """中点則の作用を折れ線で最小化する。b(X) -> (n,d)、jac(X) -> (n,d,d)。"""
    start, end = np.atleast_1d(np.array(start, float)), np.atleast_1d(np.array(end, float))
    d = start.size
    dt = T / N

    def f(z):
        P = np.vstack([start, z.reshape(N - 1, d), end])
        m = 0.5 * (P[1:] + P[:-1])
        W = (P[1:] - P[:-1]) / dt - b(m)
        AW = W if ainv is None else np.einsum("nij,nj->ni", ainv(m), W)
        val = 0.5 * dt * np.sum(W * AW)
        common = -0.5 * dt * np.einsum("nij,ni->nj", jac(m), AW)
        g = np.zeros_like(P)
        g[1:] += AW + common
        g[:-1] += -AW + common
        return val, g[1:-1].ravel()

    best = np.inf
    s = np.linspace(0, 1, N + 1)[1:-1, None]
    for shape in guesses or (s**4,):
        z0 = (start + shape * (end - start)).ravel()
        r = minimize(f, z0, jac=True, method="L-BFGS-B", options={"maxiter": 5000, "maxcor": 50, "ftol": 1e-12, "gtol": 1e-9})
        best = min(best, r.fun)
    return best


def b_dw(X):
    return X - X**3


def j_dw(X):
    return (1 - 3 * X**2)[:, :, None]


for end, val in ((0.5, 0.5), (2.0, 5.0), (-0.5, 0.28125)):
    got = quasi(b_dw, j_dw, [-1.0], [end], T=18.0, N=440)
    print(f"double well V({end}) = {got:.4f} (theory {val})")
    ok(abs(got - val) < 0.02, "double well action")

for w in (2.0,):
    A = -np.eye(2) + w * G
    got = quasi(lambda X: X @ A.T, lambda X: np.broadcast_to(A, (len(X), 2, 2)), [0, 0], [0.8, -0.3])
    print(f"rotating OU V = {got:.4f} (theory {0.73})")
    ok(abs(got - 0.73) < 0.01, "rot action")


def b_ex(X):
    return np.stack([-X[:, 0] - X[:, 0] * X[:, 1], -X[:, 1] + X[:, 0] ** 2], 1)


def j_ex(X):
    J = np.empty((len(X), 2, 2))
    J[:, 0, 0] = -1 - X[:, 1]
    J[:, 0, 1] = -X[:, 0]
    J[:, 1, 0] = 2 * X[:, 0]
    J[:, 1, 1] = -1
    return J


for end in ((0.6, 0.6), (0.9, -0.4), (0.0, 1.0)):
    got = quasi(b_ex, j_ex, [0, 0], end)
    print(f"nongradient V{end} = {got:.4f} (theory {np.dot(end, end):.4f})")
    ok(abs(got - np.dot(end, end)) < 0.01, "nongradient action")
# B4
got = quasi(lambda X: np.stack([-X[:, 0] ** 3 + X[:, 1], -X[:, 1] - X[:, 0] ** 3], 1),
            lambda X: np.stack([np.stack([-3 * X[:, 0] ** 2, np.ones(len(X))], 1),
                                np.stack([-3 * X[:, 0] ** 2, -np.ones(len(X))], 1)], 1),
            [0, 0], [1.0, 0.5], T=40.0, N=260)
print(f"B4 V = {got:.4f} (theory 0.75)")
ok(abs(got - 0.75) < 0.02, "B4 action")
# B1
a_b1 = lambda z: (1 + z**2) ** 2
ok(abs(quad(lambda z: 2 * z / a_b1(z), 0, 1.5)[0] - 1.5**2 / (1 + 1.5**2)) < 1e-10, "B1 V = -2 int b/a")

# C2: 鞍点の先 (2次元)
for end, val in (((0.5, 0.4), 0.66), ((1.4, 0.0), 0.5 + 0.96**2 / 2)):
    got = quasi(lambda X: np.stack([X[:, 0] - X[:, 0] ** 3, -X[:, 1]], 1),
                lambda X: np.stack([np.stack([1 - 3 * X[:, 0] ** 2, 0 * X[:, 0]], 1),
                                    np.stack([0 * X[:, 0], -np.ones(len(X))], 1)], 1),
                [-1, 0], end, T=20.0, N=220)
    print(f"C2 V{end} = {got:.4f} (theory {val:.4f})")
    ok(abs(got - val) < 0.02, "C2")

# --- 傾いた二重井戸 ---
def Ut(z):
    return z**4 / 4 - z**3 / 12 - z**2 / 2 + z / 4


ua, us, ub = [F(-5, 12), F(95, 3072), F(-1, 12)]
ok(all(abs(Ut(z) - float(v)) < 1e-14 for z, v in ((-1, ua), (0.25, us), (1, ub))), "U values")
dA, dB = 2 * (us - ua), 2 * (us - ub)
ok(dA == F(1375, 1536) and dB == F(117, 512) and dA - dB == F(2, 3), "Delta")


def mfpt(a_, b_, eps, lo):
    """dX = -U' dt + sqrt(eps) dW の a から b (a<b) への平均到達時刻 (二重積分公式、左は自然境界)。"""
    D = eps / 2

    def inner(z):
        return quad(lambda t: np.exp((Ut(z) - Ut(t)) / D), lo, z, points=[-1] if z > -1 else None, limit=200)[0]

    return quad(inner, a_, b_, limit=200)[0] / D


def mfpt_back(eps):
    D = eps / 2

    def inner(z):
        return quad(lambda t: np.exp((Ut(z) - Ut(t)) / D), z, 4.0, points=[1] if z < 1 else None, limit=200)[0]

    return quad(inner, -1, 1, limit=200)[0] / D


ratios = []
for eps in (0.08, 0.04, 0.02):
    TAB, TBA = mfpt(-1, 1, eps, -4.0), mfpt_back(eps)
    pred = np.sqrt(2.5 / 1.5) * np.exp(-float(dA - dB) / eps)
    ratios.append((TBA / TAB) / pred)
    print(f"eps={eps}: (k_AB/k_BA)/pred = {ratios[-1]:.4f}")
ok(abs(ratios[-1] - 1) < 0.05 and abs(ratios[-1] - 1) < abs(ratios[0] - 1), "rate ratio")
# B2
def U2(z):
    return F(z) ** 4 / 4 - F(z) ** 3 / 6 - F(z) ** 2 / 2 + F(z) / 2


ok(2 * (U2(F(1, 2)) - U2(-1)) == F(45, 32) and 2 * (U2(F(1, 2)) - U2(1)) == F(7, 96), "B2")
# 大域の地形 V = 2(U - min U) を、局所の V_A, V_B の式から総当たりで作る
zs = np.linspace(-1.8, 1.8, 3601)
DA, DB = float(dA), float(dB)
VA = np.where(zs <= 0.25, 2 * (Ut(zs) - float(ua)), np.where(zs <= 1, DA, DA + 2 * (Ut(zs) - float(ub))))
VB = np.where(zs >= 0.25, 2 * (Ut(zs) - float(ub)), np.where(zs >= -1, DB, DB + 2 * (Ut(zs) - float(ua))))
ok(np.allclose(np.minimum(DB + VA, DA + VB) - min(DA, DB), 2 * (Ut(zs) - float(ua))), "global")

# --- ガンマ分布の例: 峰を格子で数える ---
kappa, m = 1.0, 1.0
for eps in (0.5, 1.5, 3.0):
    al, be = 2 * kappa * m / eps, 2 * kappa / eps
    xs = np.linspace(1e-4, 12, 200001)
    px = xs ** (al - 1) * np.exp(-be * xs)
    ys = np.linspace(-8, 4, 200001)
    py = np.exp(al * ys - be * np.exp(ys))
    npk = lambda q: int(np.sum((q[1:-1] > q[:-2]) & (q[1:-1] > q[2:])))
    ok(npk(py) == 1 and abs(ys[py.argmax()] - np.log(m)) < 1e-3, "log mode")
    if al > 1:
        ok(npk(px) == 1 and abs(xs[px.argmax()] - (m - eps / (2 * kappa))) < 1e-3, "x mode")
    else:
        ok(npk(px) == 0, "x no mode")

# --- 座標の不変性: ランダムな道の作用を両方の座標で計算 ---
t = np.linspace(0, 2, 40001)
P = np.stack([np.sin(2 * t) + 0.3 * t, np.cos(3 * t)], 1)
Y = np.stack([np.exp(P[:, 0]), P[:, 1] + P[:, 0] ** 2], 1)
dt = t[1] - t[0]
mP, mY = 0.5 * (P[1:] + P[:-1]), 0.5 * (Y[1:] + Y[:-1])
W = np.diff(P, axis=0) / dt - b_ex(mP)
S1 = 0.5 * dt * np.sum(W**2)
u1 = np.log(mY[:, 0])
xm = np.stack([u1, mY[:, 1] - u1**2], 1)
Dg = np.zeros((len(xm), 2, 2))
Dg[:, 0, 0] = np.exp(xm[:, 0])
Dg[:, 1, 0] = 2 * xm[:, 0]
Dg[:, 1, 1] = 1
tb = np.einsum("nij,nj->ni", Dg, b_ex(xm))
ta = Dg @ Dg.transpose(0, 2, 1)
tw = np.diff(Y, axis=0) / dt - tb
S2 = 0.5 * dt * np.sum(tw * np.linalg.solve(ta, tw[:, :, None])[:, :, 0])
ok(abs(S1 / S2 - 1) < 1e-4, "invariance")

# --- 非勾配の例 ---
r = sy.sqrt(x**2 + y**2)
phi1 = sy.log(sy.cosh(c * r) - y / r * sy.sinh(c * r))
lx, ly = -c * x * y, c * x**2
res = (x + lx) * sy.diff(phi1, x) + (y + ly) * sy.diff(phi1, y) - (sy.diff(lx, x) + sy.diff(ly, y))
for _ in range(30):
    sub = {x: rng.uniform(-1, 1), y: rng.uniform(-1, 1), c: rng.uniform(0.2, 2)}
    ok(abs(float(res.evalf(30, subs=sub))) < 1e-12, "phi1 PDE")
V = x**2 + y**2
ok(Z((-x + lx) * 2 * x + (-y + ly) * 2 * y + (4 * x**2 + 4 * y**2) / 2), "HJ example")
p = sy.exp(-V / e)
ok(Z(div(flux(p, [-x + lx, -y + ly], I2)) / p + c * y), "not stationary")
# 同じ phi1 を特性曲線の積分でも
for pt in ((0.5, 0.7), (-0.8, 0.2), (0.3, -0.9)):
    z = np.array(pt)
    total, h = 0.0, 1e-3
    f = lambda z: -np.array([z[0] - z[0] * z[1], z[1] + z[0] ** 2])
    g = lambda z: -z[1]  # div l = -c x2 (c=1)
    for _ in range(14000):
        k1 = f(z)
        k2 = f(z + h / 2 * k1)
        k3 = f(z + h / 2 * k2)
        k4 = f(z + h * k3)
        zn = z + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        total += h * (g(z) + g(zn)) / 2
        z = zn
    rr = np.hypot(*pt)
    ok(abs(total - np.log(np.cosh(rr) - pt[1] / rr * np.sinh(rr))) < 1e-4, "phi1 characteristic")

# --- 解答の残り ---
# B1: 流れ0
a1 = (1 + x**2) ** 2
p = sy.exp(1 / (e * (1 + x**2))) / a1
ok(Z((-x * p - e / 2 * sy.diff(a1 * p, x)) / p), "B1 J")
# B3(2)
a22 = 1 + y**2
p = sy.exp(-(x**2) / e) * a22 ** (-(1 + e) / e)
ok(all(Z(j / p) for j in flux(p, [-x, -y], [[1, 0], [0, a22]])), "B3")
# B4
P0 = x**4 / 2 + y**2
p = sy.exp(-P0 / e)
ok(Z(div(flux(p, [-x**3 + y, -y - x**3], I2)) / p), "B4")
# C1: 具体的な a, R, V
a11, a12, a22 = 2 + sy.sin(y), x / 5, 2 + x**2
rr_ = x * y + 1
V = x**4 + y**2 + x * y
R = [[0, rr_], [-rr_, 0]]
am = [[a11, a12], [a12, a22]]
dV = [sy.diff(V, x), sy.diff(V, y)]
X = (x, y)
beps = [-sum((am[i][j] / 2 + R[i][j]) * dV[j] for j in range(2))
        + e / 2 * sum(sy.diff(am[i][j], X[j]) for j in range(2))
        + e * sum(sy.diff(R[i][j], X[j]) for j in range(2)) for i in range(2)]
p = sy.exp(-V / e)
ok(Z(div(flux(p, beps, am)) / p), "C1")
# A3: 峰
eps = 0.6
ys = np.linspace(0.05, 3, 300001)
q = np.exp(-np.log(ys) ** 2 / eps) / ys
ok(abs(ys[q.argmax()] - np.exp(-eps / 2)) < 1e-4, "A3")

# 1次元OU: 時間を固定した最小の作用
th, T, yy = 1.3, 0.9, 0.7
tt = np.linspace(0, T, 200001)
ph = yy * np.sinh(th * tt) / np.sinh(th * T)
ok(abs(0.5 * np.sum((np.diff(ph) / np.diff(tt) + th * (ph[1:] + ph[:-1]) / 2) ** 2 * np.diff(tt)) - th * yy**2 / (1 - np.exp(-2 * th * T))) < 1e-7, "OU finite T")
got = quasi(lambda X: -th * X, lambda X: -th * np.ones((len(X), 1, 1)), [0.0], [yy], T=T, N=300, guesses=(np.linspace(0, 1, 301)[1:-1, None],))
ok(abs(got - th * yy**2 / (1 - np.exp(-2 * th * T))) < 1e-4, "OU finite T min")
# 時間反転・登りの道
a = np.array([[1.0, 0.3], [0.3, 0.8]])
A = np.array([[-1.0, 1.5], [-0.2, -0.7]])
S1_ = solve_continuous_lyapunov(A, -a)
ok(np.allclose(A + a @ np.linalg.inv(S1_), -S1_ @ A.T @ np.linalg.inv(S1_)), "ascent matrix")
K = np.linalg.inv(S1_)
ok(np.allclose(K @ A + A.T @ K + K @ a @ K, 0), "Riccati")
for w in (-2.0, 0.5):
    A = -np.eye(2) + w * G
    Sg = 0.3 / 2 * np.eye(2)
    Cw = expm(A * 0.4) @ Sg
    ok(np.allclose(Cw.T, expm((-np.eye(2) - w * G) * 0.4) @ Sg), "reverse corr")
# 回路と選んだ雑音: 勾配場であること
u, v_, r_, s_ = sy.symbols("u v r s", positive=True)
for n in (1, 2, 3):
    hu, hv = (1 + u**n) ** 2 / u ** (n - 1), (1 + v_**n) ** 2 / v_ ** (n - 1)
    bu = r_ * u**n / (1 + u**n) + s_ / (1 + v_**n) - u
    bv = r_ * v_**n / (1 + v_**n) + s_ / (1 + u**n) - v_
    ok(Z(sy.diff(bu / hu, v_) - sy.diff(bv / hv, u)), "circuit closed")
    mixed = -s_ / (n * (1 + u**n) * (1 + v_**n))
    ok(Z(sy.diff(mixed, u) - s_ / (1 + v_**n) / hu), "circuit potential")
    ok(Z(sy.diff(bu, v_) - sy.diff(bv, u)) is False, "not gradient for a=I")
# CIR の3項と rho の峰
kp, mm = sy.symbols("kappa m", positive=True)
phi_c = 2 * kp * x - (2 * kp * mm - e) * sy.log(x)
ok(Z(-x * sy.diff(phi_c, x) / 2 + e / 2 - kp * (mm - x)), "CIR split")
al, be = 2 / 0.5, 2 / 0.5
xs = np.linspace(1e-4, 6, 200001)
ok(abs(xs[(xs ** (al - 0.5) * np.exp(-be * xs)).argmax()] - (1 - 0.5 / 4)) < 1e-3, "rho mode")

# 一方向の活性化の例題
A = np.array([[-1.0, 0], [2, -2]])
S1_ = solve_continuous_lyapunov(A, -np.eye(2))
ok(np.allclose(S1_, [[0.5, 1 / 3], [1 / 3, 7 / 12]]), "cascade Sigma")
ok(np.allclose(np.linalg.inv(S1_) * 13, [[42, -24], [-24, 36]]), "cascade inverse")
got = quasi(lambda X: X @ A.T, lambda X: np.broadcast_to(A, (len(X), 2, 2)), [0, 0], [4 / 7, 1.0], N=260)
ok(abs(got - 6 / 7) < 2e-3, "cascade action")
ok(abs(np.trace(A + 0.5 * np.linalg.inv(S1_))) < 1e-12, "div l = 0 for linear")
# 1次の補正: 1次元
ax = 1 + x**2
Vp = 2 * x / ax
ok(Z(ax * Vp / 2 * sy.diff(sy.log(ax), x) - sy.diff(ax, x) * Vp / 2), "phi1 = log a")
# 全単射でない写像
eps = 0.4
yy = 0.7
dens = 2 * np.exp(-yy / eps) / np.sqrt(np.pi * eps) / (2 * np.sqrt(yy))
ok(abs(dens - np.exp(-yy / eps) / np.sqrt(np.pi * eps * yy)) < 1e-12, "square density")

# こぶを足した二重井戸: 符号の型と頂上の曲率
h0 = 0.1
zz = np.linspace(-1.6, 1.6, 320001)
s0 = (zz - 0.25) / 0.5
eta_p = np.where(np.abs(s0) < 1, -10 * h0 * s0 * (1 - s0**2) ** 4 / 0.5, 0.0)
dU = (zz**2 - 1) * (zz - 0.25)
away = np.min(np.abs(zz[:, None] - np.array([-1, 0.25, 1])), axis=1) > 1e-3
ok(np.all(np.sign(dU + eta_p)[away] == np.sign(dU)[away]), "bump sign")
ok(abs(np.gradient(dU + eta_p, zz)[np.argmin(np.abs(zz - 0.25))] + 15 / 16 + 40 * h0) < 1e-4, "bump curvature")
ok(abs(np.sqrt((15 / 16 + 40 * h0) / (15 / 16)) - np.sqrt(79 / 15)) < 1e-12, "bump factor")
# 極座標の峰
eps = 0.3
rg = np.linspace(1e-4, 3, 300001)
ok(abs(rg[(rg * np.exp(-rg**2 / eps)).argmax()] - np.sqrt(eps / 2)) < 1e-4, "polar ring")

# reidai:04-noise  雑音の配分 a=diag(al, be)
A_n = np.array([[-1.0, 0.0], [2.0, -2.0]])
for al, be in [(1.0, 1.0), (4.0, 1.0), (1.0, 4.0)]:
    a_n = np.diag([al, be])
    K_n = np.kron(np.eye(2), A_n) + np.kron(A_n, np.eye(2))
    S_n = np.linalg.solve(K_n, -a_n.reshape(-1)).reshape(2, 2)
    Si = np.linalg.inv(S_n)
    x1 = -Si[0, 1] / Si[0, 0]
    z = np.array([x1, 1.0])
    ok(np.allclose(S_n, [[al / 2, al / 3], [al / 3, al / 3 + be / 4]]), "noise Sigma")
    ok(abs(x1 - 4 * al / (4 * al + 3 * be)) < 1e-12, "noise argmin")
    ok(abs(0.5 * z @ Si @ z - 6 / (4 * al + 3 * be)) < 1e-12, "noise value")

# 定常密度だが定常分布でない例 (b = 1 + x^2): q' = (2/eps)(b q - 1) と上界
eps_ = 0.5
Bf = lambda t: t + t**3 / 3
qf = lambda t: 2 / eps_ * quad(lambda s: np.exp(-2 / eps_ * (Bf(t + s) - Bf(t))), 0, np.inf)[0]
for t in (-6.0, -1.0, 0.0, 2.0, 5.0):
    h_ = 1e-4
    ok(abs((1 + t**2) * qf(t) - eps_ / 2 * (qf(t + h_) - qf(t - h_)) / (2 * h_) - 1) < 1e-5, "explode J=1")
    ok(0 < qf(t) <= 1 / (1 + t**2 / 4) + 1e-12, "explode bound")

# v と grad phi が直交しない: K=2I のあと 3 次の項は x.grad(psi3)=0 だけになる
c_ = sy.symbols("c_", positive=True)
q3 = sy.symbols("q0:4")
psi3 = q3[0] * x**3 + q3[1] * x**2 * y + q3[2] * x * y**2 + q3[3] * y**3
ph = x**2 + y**2 + psi3
bb = [-x - c_ * x * y, -y + c_ * x**2]
hj = sy.Poly(sy.expand(bb[0] * sy.diff(ph, x) + bb[1] * sy.diff(ph, y) + (sy.diff(ph, x) ** 2 + sy.diff(ph, y) ** 2) / 2), x, y)
cubic = sum(v_ * x**i * y**j for (i, j), v_ in hj.terms() if i + j == 3)
ok(Z(cubic - 3 * psi3), "nonorth cubic")

# 演習 D2: 同じ定常密度と C'(0+)、違うドリフト
p2 = sy.exp(-(x**2 + y**2) / 2) / (2 * sy.pi)
cv = [sy.exp(-(x**2 + y**2) / 2) * 2 * x * y, sy.exp(-(x**2 + y**2) / 2) * (1 - 2 * x**2)]
ok(Z((sy.diff(cv[0] * p2, x) + sy.diff(cv[1] * p2, y)) / p2), "D2 div")
for ci in cv:
    for xj in (x, y):
        ok(sy.integrate(sy.integrate(sy.expand(ci * p2 * xj), (x, -sy.oo, sy.oo)), (y, -sy.oo, sy.oo)) == 0, "D2 moment")

print(f"all {count} checks passed")
