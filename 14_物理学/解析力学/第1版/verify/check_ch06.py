"""PH4 第6章の本文・例題・解答の式と数値の検算。

本文の式を写して微分するのではなく、運動方程式の数値積分、行列の固有値の直接計算、
記号計算での代入など、別の方法で同じ値が出ることを確かめる。
"""
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.linalg import eigh
from scipy.optimize import brentq

rng = np.random.default_rng(6)  # 恒等式を試す行列を作るだけに使う


def ode(f, y0, T, **kw):
    sol = solve_ivp(f, (0, T), y0, method="DOP853", rtol=1e-12, atol=1e-14, **kw)
    assert sol.success
    return sol


def close(a, b, tol=1e-8):
    assert np.allclose(a, b, rtol=0, atol=tol), (a, b)


# ---- 線形化：G の符号と、誤差が初期値の2乗であること（非線形の式は sympy で作る） ----
t = sp.symbols("t")
x = sp.Function("x")(t)
y = sp.Function("y")(t)
vx, vy, ax, ay = sp.symbols("vx vy ax ay")
X, Y = sp.symbols("X Y")
M = sp.Matrix([[1 + X**2 + Y, X / 3], [X / 3, 2 + Y**2]])
A = sp.Matrix([Y + X * Y**2, -2 * X + X**3])
U = X**2 + X * Y + 2 * Y**2 + X**3 * Y + X**3
q = [x, y]
sub = {X: x, Y: y}
v = sp.Matrix([x.diff(t), y.diff(t)])
L = (v.T * M.subs(sub) * v)[0] / 2 + (A.subs(sub).T * v)[0] - U.subs(sub)
eqs = []
for qi in q:
    e = L.diff(qi.diff(t)).diff(t) - L.diff(qi)
    e = e.subs({x.diff(t, 2): ax, y.diff(t, 2): ay}).subs({x.diff(t): vx, y.diff(t): vy}).subs({x: X, y: Y})
    eqs.append(e)
acc = sp.solve(eqs, [ax, ay], dict=True)[0]
fa = sp.lambdify((X, Y, vx, vy), [acc[ax], acc[ay]])
M0 = np.array(M.subs({X: 0, Y: 0}), float)
K0 = np.array(sp.hessian(U, (X, Y)).subs({X: 0, Y: 0}), float)
Av = [X, Y]
G0 = np.array([[float((A[i].diff(Av[j]) - A[j].diff(Av[i])).subs({X: 0, Y: 0})) for j in range(2)] for i in range(2)])
close(G0, -G0.T)
Minv = np.linalg.inv(M0)
errs = []
for d in (0.02, 0.01, 0.005):
    z0 = d * np.array([1.0, -0.5, 0.3, 0.7])
    full = ode(lambda s, z: [z[2], z[3], *fa(*z)], z0, 3.0).y[:, -1]
    lin = ode(lambda s, z: np.r_[z[2:], -Minv @ (G0 @ z[2:] + K0 @ z[:2])], z0, 3.0).y[:, -1]
    errs.append(np.linalg.norm(full - lin))
ratios = [errs[0] / errs[1], errs[1] / errs[2]]
assert all(3.6 < r < 4.4 for r in ratios), ratios  # 誤差は delta^2

# ---- 反例：長い時間では2次の精度を失う ----
for d in (0.1, 0.05):
    T = 4 * np.pi / (3 * d**2)
    s = ode(lambda s_, z: [z[1], -z[0] - z[0] ** 3], [d, 0], T)
    err = np.hypot(s.y[0, -1] - d * np.cos(T), s.y[1, -1] + d * np.sin(T))
    assert 0.8 * d < err < 2 * d, (d, err)

# ---- ウィントナーの例：小さいエネルギーの解は閉じ込められる ----
Uw = lambda q_: np.where(q_ == 0, 0.0, np.exp(-1 / np.where(q_ == 0, 1, q_) ** 2) * np.cos(1 / np.where(q_ == 0, 1, q_)))
for j in (1, 2, 3):
    qj = 1 / (2 * np.pi * j)
    assert Uw(qj) > 0 and abs(Uw(qj) - np.exp(-1 / qj**2)) < 1e-15
assert Uw(1 / (3 * np.pi)) < 0

# ---- 共鳴による不安定の例：L から出る式と、離れる時刻 ----
xx, yy = sp.Function("xx")(t), sp.Function("yy")(t)
Lr = (xx.diff(t) ** 2 + yy.diff(t) ** 2) / 2 + sp.Rational(3, 2) * (xx * yy.diff(t) - yy * xx.diff(t)) + (xx**2 + yy**2) * (1 + xx)
z = xx + sp.I * yy
target = z.diff(t, 2) + 3 * sp.I * z.diff(t) - 2 * z - (2 * (xx**2 + yy**2) + z**2)
el = [Lr.diff(w.diff(t)).diff(t) - Lr.diff(w) for w in (xx, yy)]
assert sp.simplify(sp.expand(el[0] + sp.I * el[1] - target)) == 0


def res_rhs(s_, w):
    z_ = w[0] + 1j * w[1]
    dz = w[2] + 1j * w[3]
    a = -3j * dz + 2 * z_ + 2 * abs(z_) ** 2 + z_**2
    return [dz.real, dz.imag, a.real, a.imag]


def reach(s_, w):
    return np.hypot(w[0], w[1]) - 0.5


reach.terminal = True
times = []
for b0 in (0.01, 0.005, 0.0025):
    Am, Bm = np.sqrt(2) * b0, 1j * b0
    z0, dz0 = Am + Bm, -1j * Am - 2j * Bm
    s = ode(res_rhs, [z0.real, z0.imag, dz0.real, dz0.imag], 400, events=reach)
    times.append(s.t_events[0][0])
assert [round(float(s_)) for s_ in times] == [52, 102, 209], times
for b0, T in zip((0.01, 0.005, 0.0025), times):
    assert abs(T * 2 * b0 - 1) < 0.06  # 平均化の予測 1/(2 b0) に近い

# ---- M の内積と座標の取り替え ----
M1_, K1_ = np.diag([2.0, 1.0]), np.array([[3.0, -1], [-1, 1]])
w, V = eigh(K1_, M1_)
close(w, [0.5, 2])
close(V[1, 0] / V[0, 0], 2)
close(V[1, 1] / V[0, 1], -1)
# 座標を非線形に取り替え、平衡点での2階微分を数値差分で求めて固有値を比べる
chi = lambda r: np.array([r[0] + r[1] ** 2, r[0] + r[1] + r[0] * r[1]])
Uc = lambda r: 0.5 * chi(r) @ K1_ @ chi(r)
h = 1e-4
E = np.eye(2) * h
Kt = np.array([[(Uc(E[i] + E[j]) - Uc(E[i] - E[j]) - Uc(-E[i] + E[j]) + Uc(-E[i] - E[j])) / (4 * h * h) for j in range(2)] for i in range(2)])
Pm = np.array([(chi(E[i]) - chi(-E[i])) / (2 * h) for i in range(2)]).T
close(eigh(Kt, Pm.T @ M1_ @ Pm, eigvals_only=True), w, 1e-5)

# ---- 摂動の公式（乱数の行列で、重なりなしと重なりあり） ----
n = 5
R = rng.normal(size=(n, n))
Mm = R @ R.T + n * np.eye(n)
Phi = np.linalg.inv(np.linalg.cholesky(Mm)).T @ np.linalg.qr(rng.normal(size=(n, n)))[0]
lam = np.array([1.0, 2.0, 2.0, 2.0, 5.0])
Pi = np.linalg.inv(Phi)
Km = Pi.T @ np.diag(lam) @ Pi
sym = lambda B: (B + B.T) / 2
K1p, M1p = sym(rng.normal(size=(n, n))), sym(rng.normal(size=(n, n)))
eps = 1e-6
lp = eigh(Km + eps * K1p, Mm + eps * M1p, eigvals_only=True)
for idx, lam0 in (([0], 1.0), ([1, 2, 3], 2.0), ([4], 5.0)):
    P0 = Phi[:, idx]
    mu = np.linalg.eigvalsh(P0.T @ (K1p - lam0 * M1p) @ P0)
    close((lp[idx] - lam0) / eps, mu, 1e-3)

# 2つの振り子
g, k_m, ep = 9.8, 0.5, 0.02
Mp = np.diag([1, 1 + ep])
Kp = g * Mp + k_m * np.array([[1, -1], [-1, 1]])
w = eigh(Kp, Mp, eigvals_only=True)
close(w, [g, g + k_m * (2 + ep) / (1 + ep)])
assert round(g + 2 * k_m - ep * k_m, 3) == 10.790 and round(float(w[1]), 4) == 10.7902

# 交錯（1つと2つ）
for _ in range(200):
    R = rng.normal(size=(6, 6))
    Kr = sym(rng.normal(size=(6, 6)))
    Mr = R @ R.T + np.eye(6)
    lamr = eigh(Kr, Mr, eigvals_only=True)
    for m in (1, 2):
        C = rng.normal(size=(m, 6))
        W = np.linalg.svd(C)[2][m:].T
        mu = eigh(W.T @ Kr @ W, W.T @ Mr @ W, eigvals_only=True)
        assert np.all(lamr[: 6 - m] <= mu + 1e-9) and np.all(mu <= lamr[m:] + 1e-9)


# ---- 強制振動：減衰を加えた運動方程式を積分して定常の振幅を確かめる ----
def forced_amp(Mf, Cf, Kf, F, Om, T):
    n_ = len(F)
    Mi = np.linalg.inv(Mf)
    rhs = lambda s_, z_: np.r_[z_[n_:], Mi @ (F * np.cos(Om * s_) - Cf @ z_[n_:] - Kf @ z_[:n_])]
    tt = np.linspace(T - 2 * np.pi / Om, T, 400, endpoint=False)
    s_ = ode(rhs, np.zeros(2 * n_), T, t_eval=tt)
    return 2 * (s_.y[:n_] * np.exp(1j * Om * tt)).mean(axis=1)


Mf, Kf = np.diag([2.0, 1.0]), np.array([[3.0, -1], [-1, 1]])
Cf = np.array([[0.5, 0.1], [0.1, 0.4]])
F = np.array([1.0, 0.3])
close(forced_amp(Mf, Cf, Kf, F, 1.1, 150), np.linalg.solve(Kf - 1.1j * Cf - 1.21 * Mf, F), 1e-6)
wk, Vk = eigh(Kf, Mf)
modal = sum(Vk[:, i] * (Vk[:, i] @ F) / (wk[i] - 1.21) for i in range(2))
close(modal, np.linalg.solve(Kf - 1.21 * Mf, F))
F_orth = Mf @ Vk[:, 1]  # 第1の固有ベクトルに直交する力
close(Vk[:, 0] @ F_orth, 0)
A_r = Vk[:, 1] * (Vk[:, 1] @ F_orth) / (wk[1] - wk[0])
close((Kf - wk[0] * Mf) @ A_r, F_orth)

# 動吸振器（小さい摩擦を床との間と全体に入れ、摩擦を0へ近づける）
m1, m2, k1, k2, F0, Om = 100.0, 5.0, 3.6e5, 1.8e4, 45.0, 60.0
Ka = np.array([[k1 + k2, -k2], [-k2, k2]])
Ma = np.diag([m1, m2])
amp = forced_amp(Ma, 0.02 * Ma * 60, Ka, np.array([F0, 0]), Om, 25)
assert abs(amp[0]) < 0.02 * F0 / k1 * 20 and abs(abs(amp[1]) - 0.0025) < 1e-4
sol = np.linalg.solve(Ka - Om**2 * Ma, [F0, 0])
close(sol, [0, -0.0025], 1e-12)
fr = np.sqrt(eigh(Ka, Ma, eigvals_only=True))
close(fr, [60 * np.sqrt(0.8), 60 * np.sqrt(1.25)])
assert round(float(fr[0]), 1) == 53.7 and round(float(fr[1]), 1) == 67.1

# ---- 2種類の質点の鎖：周期の境界条件の有限の輪で分散関係を確かめる ----
m1c, m2c = 2.0, 1.0
P = 12
N = 2 * P
Kc = 2 * np.eye(N) - np.roll(np.eye(N), 1, 0) - np.roll(np.eye(N), -1, 0)
Mc = np.diag([m1c if i % 2 == 0 else m2c for i in range(N)])
w = eigh(Kc, Mc, eigvals_only=True)
s_ = 1 / m1c + 1 / m2c
pred = []
for j in range(P):
    th = np.pi * j / P
    r_ = np.sqrt(s_**2 - 4 * np.sin(th) ** 2 / (m1c * m2c))
    pred += [s_ - r_, s_ + r_]
close(w, np.sort(pred))
# 端を揺すったときの減り方：長い鎖の静的な解
xv = 1.5
Ns = 60
D = (2 - xv * np.array([m1c if n_ % 2 == 0 else m2c for n_ in range(1, Ns + 1)]))
T_ = np.diag(D) - np.eye(Ns, k=1) - np.eye(Ns, k=-1)
rhs = np.zeros(Ns)
rhs[0] = 1
u = np.linalg.solve(T_, rhs)
close(u[11] / u[1], (-0.5) ** 5, 1e-9)  # 2番から12番まで、2個ごとに -1/2
close(0.5**5, 1 / 32)


# ---- 回転による安定化 ----
def gyro_max(K, g_, T=300.0, y0=(1e-3, 7e-4, 0, 0), gam=0.0):
    J = np.array([[0.0, -1], [1, 0]])
    rhs_ = lambda s_, w_: np.r_[w_[2:], -(g_ * J + gam * np.eye(2)) @ w_[2:] - K @ w_[:2]]
    s = ode(rhs_, y0, T, t_eval=np.linspace(0, T, 3001))
    r_ = np.hypot(s.y[0], s.y[1])
    return r_[: 1500].max(), r_.max()


# 演習C2：条件の内と外を積分で試す
for k1_, k2_, g_, bounded in (
    (-1, -4, 3.3, True), (-1, -4, 2.7, False), (1, 4, 0.5, True),
    (1, -1, 5.0, False), (-1, -1, -2.3, True),
):
    half, full = gyro_max(np.diag([k1_, k2_]).astype(float), g_, 200.0)
    assert (full < 0.1) == bounded, (k1_, k2_, g_, full)
# 重根 |g| = sqrt|k1| + sqrt|k2| では時間に比例して増える
h1 = gyro_max(np.diag([-1.0, -4.0]), 3.0, 100.0)[1]
h2 = gyro_max(np.diag([-1.0, -4.0]), 3.0, 200.0)[1]
assert 1.8 < h2 / h1 < 2.2, h2 / h1
# 回る鞍：回る座標の式を、慣性系で回る力の式から積分して比べる
s_saddle = 1.0


def inertial(Om_):
    def f(s_, w_):
        c, sn = np.cos(Om_ * s_), np.sin(Om_ * s_)
        Rm = np.array([[c, -sn], [sn, c]])
        a = -Rm @ (s_saddle * np.diag([1.0, -1.0]) @ (Rm.T @ w_[:2]))
        return [w_[2], w_[3], a[0], a[1]]

    return f


for Om_, bounded in ((1.3, True), (0.8, False), (1.0, False)):
    s = ode(inertial(Om_), [1e-3, 5e-4, 0, 0], 200)
    mx = np.hypot(s.y[0], s.y[1]).max()
    assert (mx < 0.05) == bounded, (Om_, mx)
# 慣性系の山を回る座標で見ても安定にならない
for Om_ in (0.3, 3.0, 30.0):
    r_ = np.roots([1, 2j * Om_, -(1 + Om_**2)])
    assert max(r_.real) > 0.99

# 摩擦：小さい gamma の実部の近似
g_, kap, gam = 2.5, 1.0, 1e-4
r_ = np.roots([1, gam + 1j * g_, -kap])
wp, wm = (g_ + np.sqrt(g_**2 - 4 * kap)) / 2, (g_ - np.sqrt(g_**2 - 4 * kap)) / 2
close(sorted(r_.real), [-gam * wp / (wp - wm), gam * wm / (wp - wm)], 1e-7)
# 図の点
for g_, pts in zip((2.1, 2.3, 2.5, 2.8), (((0.1617, -0.6488), (-0.3617, -1.4512)), ((0.0943, -0.5582), (-0.2943, -1.7418)),
                                        ((0.0642, -0.4888), (-0.2642, -2.0112)), ((0.0421, -0.4150), (-0.2421, -2.3850)))):
    r_ = sorted(np.roots([1, 0.2 + 1j * g_, -1]), key=lambda c: -c.real)
    for c, p in zip(r_, pts):
        close([c.real, c.imag], p, 6e-5)
# 一般の KTC（演習C1）と det K<0：乱数の行列
for _ in range(300):
    n = int(rng.integers(2, 6))
    R = rng.normal(size=(n, n))
    Mk = R @ R.T + np.eye(n)
    S = rng.normal(size=(n, n))
    Gk = 5 * (S - S.T)
    Q = np.linalg.qr(rng.normal(size=(n, n)))[0]
    d = rng.uniform(0.5, 2, n)
    d[0] = -d[0]
    d[1:] *= rng.choice([-1, 1], n - 1)
    Kk = Q @ np.diag(d) @ Q.T
    Ck = R.T @ R / 10 + 0.1 * np.eye(n)
    Mi = np.linalg.inv(Mk)
    comp = lambda C_: np.block([[np.zeros((n, n)), np.eye(n)], [-Mi @ Kk, -Mi @ C_]])
    assert np.linalg.eigvals(comp(Ck + Gk)).real.max() > 1e-9
    if np.linalg.det(Kk) < 0:
        assert np.linalg.eigvals(comp(Gk)).real.max() > 1e-9

# ---- 演習の数値 ----
wa, Va = eigh(np.array([[3.0, -2], [-2, 12]]), np.diag([1.0, 4.0]))
close(wa, [2, 4])
close(Va[0] / Va[1], [2, -2])
Pq = np.array([[1.0, 0], [1, 1]])
close(Pq.T @ np.diag([1.0, 4]) @ Pq, [[5, 4], [4, 4]])
close(Pq.T @ np.array([[3.0, -2], [-2, 12]]) @ Pq, [[11, 10], [10, 12]])
close(np.linalg.solve(np.array([[18000 + 1800, -1800], [-1800, 1800]]) - 900 * np.diag([20, 2]), [18, 0]), [0, -0.01], 1e-12)
# B1
w = eigh(np.array([[2.0, -1], [-1, 2]]), np.diag([1 + 1e-6, 1]), eigvals_only=True)
close((w - [1, 3]) / 1e-6, [-0.5, -1.5], 1e-5)
# B2
K3 = np.array([[2.0, -1, 0], [-1, 2, -1], [0, -1, 2]])
close(np.linalg.eigvalsh(K3), [2 - np.sqrt(2), 2, 2 + np.sqrt(2)])
W = np.array([[1.0, 0], [1, 0], [0, 1]])
close(eigh(W.T @ K3 @ W, W.T @ W, eigvals_only=True), [(3 - np.sqrt(3)) / 2, (3 + np.sqrt(3)) / 2])
# B3
mp, qe, wz = 1.67e-27, 1.60e-19, 6.28e6
Bmin = brentq(lambda B: np.roots([1, 1j * qe * B / mp, -wz**2 / 2]).real.max() - 1e-3, 0.01, 0.0927)
assert abs(Bmin - 0.0927) < 1e-4
assert abs(np.sqrt(2) * mp * wz / qe - 0.0927) < 5e-5
r_ = np.roots([1, 1j * qe * 0.5 / mp, -wz**2 / 2])
fr = np.sort(-r_.imag)
assert abs(fr[1] / 4.75e7 - 1) < 2e-3 and abs(fr[0] / 4.15e5 - 1) < 2e-3, fr
assert round(qe * 0.5 / mp / 1e7, 3) == 4.790

# ---- 共鳴の反例の証明：消せない項の係数と、W と R^2 の時間微分 ----
u_, v_, ub, vb = sp.symbols("u v ub vb")
F_ = sp.expand(2 * (u_ - v_) * (ub - vb) - (u_ - v_) ** 2)
assert F_.coeff(ub, 1).coeff(v_, 1).subs({u_: 0, vb: 0}) == -2
assert F_.coeff(u_, 2) == -1
du, dub = -sp.I * u_ - 2 * ub * v_, sp.I * ub - 2 * u_ * vb
dv, dvb = -2 * sp.I * v_ - u_**2, 2 * sp.I * vb - ub**2
dt = lambda f: f.diff(u_) * du + f.diff(ub) * dub + f.diff(v_) * dv + f.diff(vb) * dvb
W_ = -(ub**2 * v_ + u_**2 * vb) / 2
assert sp.expand(dt(W_) - (u_**2 * ub**2 + 4 * u_ * ub * v_ * vb)) == 0
assert sp.expand(dt(u_ * ub + v_ * vb) - 6 * W_) == 0

# ---- 自由な端の有限の反例（N=2） ----
w = eigh(np.array([[1.0, -1], [-1, 2]]), np.diag([1.0, 2.0]), eigvals_only=True)
close(w, [1 - 1 / np.sqrt(2), 1 + 1 / np.sqrt(2)])

# ---- 追加した演習 ----
close([2 * 10 / 0.2, 2 * 10 / 0.1, 2 * 10 * (1 / 0.2 + 1 / 0.1)], [100, 200, 300])
m_, k_, F0_ = 1.3, 2.7, 0.9
K2 = k_ * np.array([[2.0, -1], [-1, 2]])
for Om2 in (0.0, 0.7, 2 * k_ / m_):
    got = np.linalg.solve(K2 - Om2 * m_ * np.eye(2), [F0_, 0])
    l1, l2 = k_ / m_ - Om2, 3 * k_ / m_ - Om2
    close(got, F0_ / (2 * m_) * np.array([1 / l1 + 1 / l2, 1 / l1 - 1 / l2]))
close(np.linalg.solve(K2 - 2 * k_ * np.eye(2), [F0_, 0]), [0, -F0_ / k_])
W3 = np.ones((3, 1))
close(eigh(W3.T @ K3 @ W3, W3.T @ W3, eigvals_only=True), [2 / 3])
for _ in range(100):  # 演習C3：反共振は、その成分を固定した系の固有値
    R = rng.normal(size=(5, 5))
    S = rng.normal(size=(5, 5))
    Mr, Kr = R @ R.T + np.eye(5), S @ S.T + np.eye(5)
    lamr, Vr = eigh(Kr, Mr)
    mu = eigh(Kr[1:, 1:], Mr[1:, 1:], eigvals_only=True)
    assert np.all(lamr[:-1] < mu) and np.all(mu < lamr[1:])
    for x_ in mu:
        assert abs(np.linalg.solve(Kr - x_ * Mr, np.eye(5)[0])[0]) < 1e-6


# ---- 演習D1：離調した式で、|P|^2=2|Q|^2 の上の初期値を境目の内と外に取る ----
def detuned(d, r0, T=1500.0):
    # phi = arg(Q Pbar^2) = -pi/2 * sign(d) は、境目の点と反対側の位相
    Pm, Qm = np.sqrt(2) * r0, r0 * np.exp(-0.5j * np.pi * np.sign(d))
    z0 = 1j * (Qm - Pm) / (1 + d)  # eta = -i(u-v)/(1+d)
    dz0 = Pm - (2 + d) * 1j * z0

    def f(s_, w_):
        z_ = w_[0] + 1j * w_[1]
        dz = w_[2] + 1j * w_[3]
        a = -(3 + d) * 1j * dz + (2 + d) * z_ + 2 * abs(z_) ** 2 + z_**2
        return [dz.real, dz.imag, a.real, a.imag]

    ev = lambda s_, w_: np.hypot(w_[0], w_[1]) - 0.5
    ev.terminal = True
    s = solve_ivp(f, (0, T), [z0.real, z0.imag, dz0.real, dz0.imag], method="DOP853", rtol=1e-10, atol=1e-13, events=ev)
    return np.hypot(s.y[0], s.y[1]).max()


for d in (0.05, 0.025):
    rstar = d * (1 + d) ** 2 / 6
    small, large = detuned(d, 0.2 * rstar), detuned(d, 5 * rstar)
    print("detuned", d, rstar, small, large)
    assert small < 5 * rstar and large > 0.4

print("check_ch06: all assertions passed")
