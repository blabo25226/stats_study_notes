"""第7章（共変微分・平行移動・測地線）の式と数値の検算。

本文の式を、記号計算への代入や常微分方程式の数値積分など、別の道筋で確かめる。
乱数は使わない。不一致があれば assert で非0終了する。
使うもの: NumPy, SciPy, SymPy
"""
import itertools

import numpy as np
import sympy as sp
from scipy.integrate import quad, solve_bvp, solve_ivp
from scipy.optimize import brentq

C = 3.00e8
GM = 3.986e14
TOL = dict(rtol=1e-11, atol=1e-13, method="DOP853")


def christoffel(g, x):
    gi = sp.simplify(g.inv())
    n = len(x)
    return [[[sp.simplify(sum(gi[l, s] * (sp.diff(g[s, j], x[i]) + sp.diff(g[s, i], x[j]) - sp.diff(g[i, j], x[s]))
                              for s in range(n)) / 2) for j in range(n)] for i in range(n)] for l in range(n)]


def geodesic_rhs(g, x):
    """アフィンな媒介変数の測地線 (x, xdot) の右辺を数値関数にする。"""
    n = len(x)
    G = christoffel(g, x)
    v = sp.symbols(f"v0:{n}")
    acc = [-sum(G[m][a][b] * v[a] * v[b] for a in range(n) for b in range(n)) for m in range(n)]
    f = sp.lambdify([*x, *v], [*v, *acc], "numpy")
    return lambda s, y: f(*y)


def covd_g(g, x, Con):
    n = len(x)
    return [sp.simplify(sp.diff(g[m, v], x[l]) - sum(Con[r][l][m] * g[r, v] + Con[r][l][v] * g[m, r] for r in range(n)))
            for l in range(n) for m in range(n) for v in range(n)]


# ---------- 1. 接続の一意性: 対称性と両立の条件を連立方程式として解く ----------
u, w = sp.symbols("u w")
g = sp.Matrix([[-(1 + u**2), u * w / 3], [u * w / 3, 2 + sp.sin(u) * sp.cos(w)]])
unk = {}
for l in range(2):
    for i, j in ((0, 0), (0, 1), (1, 1)):
        unk[(l, i, j)] = sp.Symbol(f"C{l}{i}{j}")
Con = [[[unk[(l, min(i, j), max(i, j))] for j in range(2)] for i in range(2)] for l in range(2)]
eqs = [sp.diff(g[m, v], [u, w][l]) - sum(Con[r][l][m] * g[r, v] + Con[r][l][v] * g[m, r] for r in range(2))
       for l in range(2) for m in range(2) for v in range(m, 2)]
sol = sp.solve(eqs, list(unk.values()), dict=True)
assert len(sol) == 1 and len(sol[0]) == 6
G = christoffel(g, [u, w])
for (l, i, j), s in unk.items():
    assert abs(float((sol[0][s] - G[l][i][j]).subs({u: 0.3, w: 0.7}))) < 1e-12

# 極座標: 東向きの定ベクトル場
r, th = sp.symbols("r th", positive=True)
polar = sp.Matrix([[1, 0], [0, r**2]])
Gp = christoffel(polar, [r, th])
V = [sp.cos(th), -sp.sin(th) / r]
for m, x in enumerate([r, th]):
    for n in range(2):
        assert sp.simplify(sp.diff(V[n], x) + sum(Gp[n][m][l] * V[l] for l in range(2))) == 0
assert sp.diff(V[0], th) != 0

# 捩れだけを外した例
X, Y = sp.symbols("X Y")
flat = sp.eye(2)
T = [[[0, 0], [0, 0]], [[0, 0], [0, 0]]]
T[0][1][1] = 1   # C^x_{yy}
T[1][1][0] = -1  # C^y_{yx}
assert all(e == 0 for e in covd_g(flat, [X, Y], T))
assert T[1][1][0] != T[1][0][1]
T0 = [[[0, 0], [0, 0]], [[0, 0], [0, 0]]]
assert any(e != 0 for e in covd_g(polar, [r, th], T0))

# ---------- 2. 球面の平行移動: 接平面への射影をくり返す方法と比べる ----------
def sph(t, p):
    return np.array([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)])


def transport(points, vec):
    for q in points[1:]:
        L = np.linalg.norm(vec)
        vec = vec - np.dot(vec, q) * q
        vec *= L / np.linalg.norm(vec)
    return vec


def e_th(t, p):
    return np.array([np.cos(t) * np.cos(p), np.cos(t) * np.sin(p), -np.sin(t)])


def e_ph(p):
    return np.array([-np.sin(p), np.cos(p), 0.0])


for th0 in (0.4, np.pi / 3, np.pi / 2, 2.2):
    for phi1 in (np.pi, 2 * np.pi):
        pts = [sph(th0, p) for p in np.linspace(0, phi1, 20001)]
        out = transport(pts, e_th(th0, 0.0))
        psi = -phi1 * np.cos(th0)
        exact = np.cos(psi) * e_th(th0, phi1) + np.sin(psi) * e_ph(phi1)
        assert np.linalg.norm(out - exact) < 1e-3, (th0, phi1, out, exact)
# 直角が3つの三角形: 90度ずれる
s = np.linspace(0, np.pi / 2, 4001)
path = [sph(t, 0) for t in s] + [sph(np.pi / 2, p) for p in s] + [sph(t, np.pi / 2) for t in s[::-1]]
v0 = np.array([1.0, 0, 0])
v1 = transport(path, v0.copy())
assert abs(np.dot(v0, v1)) < 1e-3 and np.linalg.norm(v1 - np.array([0, 1.0, 0])) < 1e-3

# 非アフィンな媒介変数の式（球面の大円を lambda=exp(sigma) で表す）
t_, p_ = sp.symbols("t p")
sphere = sp.Matrix([[1, 0], [0, sp.sin(t_)**2]])
rhs = geodesic_rhs(sphere, [t_, p_])
y0 = [1.0, 0.0, 0.3, 0.8]
A = solve_ivp(rhs, (1.0, float(np.e)), y0, **TOL).y[:, -1]


def rhs_sigma(sig, y):
    d = rhs(0, y)
    return [d[0], d[1], d[2] + y[2], d[3] + y[3]]  # phi''/phi' = 1


B = solve_ivp(rhs_sigma, (0.0, 1.0), y0, **TOL).y[:, -1]  # dx/dsigma = e^sigma dx/dlambda
assert np.allclose(A[:2], B[:2], atol=1e-8) and np.allclose(A[2:] * np.e, B[2:], atol=1e-7)

# ---------- 3. キリングの方程式 ----------
def killing(g, x, xi_up):
    n = len(x)
    G = christoffel(g, x)
    low = [sum(g[m, k] * xi_up[k] for k in range(n)) for m in range(n)]
    cd = [[sp.diff(low[v], x[m]) - sum(G[l][m][v] * low[l] for l in range(n)) for v in range(n)] for m in range(n)]
    return [sp.simplify(cd[m][v] + cd[v][m]) for m in range(n) for v in range(n)]


# 球面の3つの回転（n × X を (theta, phi) の成分にする）
for nvec in np.eye(3, dtype=int):
    Xv = sp.Matrix([sp.sin(t_) * sp.cos(p_), sp.sin(t_) * sp.sin(p_), sp.cos(t_)])
    vel = sp.Matrix(list(nvec)).cross(Xv)
    J = Xv.jacobian([t_, p_])
    comp = (J.T * J).inv() * J.T * vel
    assert all(e == 0 for e in killing(sphere, [t_, p_], [sp.simplify(c) for c in comp]))
# 数値積分した測地線で X × dX/dlambda が一定
sol = solve_ivp(rhs, (0, 6), y0, t_eval=np.linspace(0, 6, 30), **TOL)
Ls = []
for t, p, dt, dp in sol.y.T:
    Ls.append(np.cross(sph(t, p), e_th(t, p) * dt + np.sin(t) * e_ph(p) * dp))
assert np.ptp(np.array(Ls), axis=0).max() < 1e-7
# ミンコフスキーのブースト、リンドラーの時間の平行移動（慣性座標ではブースト）
ct, x = sp.symbols("ct x")
mink = sp.diag(-1, 1)
assert all(e == 0 for e in killing(mink, [ct, x], [x, ct]))
eta, Xr = sp.symbols("eta Xr", positive=True)
rind = sp.diag(-Xr**2, 1)
assert all(e == 0 for e in killing(rind, [eta, Xr], [1, 0]))
J = sp.Matrix([Xr * sp.sinh(eta), Xr * sp.cosh(eta)]).jacobian([eta, Xr])
assert sp.simplify(J * sp.Matrix([1, 0]) - sp.Matrix([Xr * sp.cosh(eta), Xr * sp.sinh(eta)])) == sp.zeros(2, 1)
assert any(e != 0 for e in killing(polar, [r, th], [1, 0]))  # partial_r はキリングでない

# ---------- 4. リンドラー座標の自由落下（単位 X_m=1, c=1） ----------
rr = geodesic_rhs(rind, [eta, Xr])
eta0 = 0.4
for tau in (0.3, 0.8, 0.97):
    y = solve_ivp(rr, (0, tau), [eta0, 1.0, 1.0, 0.0], **TOL).y[:, -1]
    e, Xv_, ed, Xd = y
    assert abs(Xv_ * np.cosh(e - eta0) - 1) < 1e-8
    assert abs(Xv_**2 - (1 - tau**2)) < 1e-8 and abs(np.tanh(e - eta0) - tau) < 1e-8
    assert abs(Xv_ * np.cosh(e) * np.cosh(eta0) - Xv_ * np.sinh(e) * np.sinh(eta0) - 1) < 1e-8
    assert abs(Xv_**2 * ed - 1) < 1e-8
fall = 3.00e8 / 9.80
assert abs(fall - 3.06e7) < 0.005e7 and round(fall / 86400) == 354

# ---------- 5. 静止した観測者の加速度（4元加速度を直接計算） ----------
def static_accel(g, x, point):
    G = christoffel(g, x)
    n = len(x)
    u0 = 1 / sp.sqrt(-g[0, 0])  # c=1
    a = [G[m][0][0] * u0**2 for m in range(n)]
    return float(sp.sqrt(sum(g[i, j] * a[i] * a[j] for i in range(n) for j in range(n))).subs(point))


assert abs(static_accel(rind, [eta, Xr], {Xr: 2.5}) - 1 / 2.5) < 1e-12
t0, rs, R = sp.symbols("t0 rs R", positive=True)
sch = sp.diag(-(1 - rs / R), 1 / (1 - rs / R))
pt = {rs: 0.1, R: 1.7}
assert abs(static_accel(sch, [t0, R], pt) - 0.1 / (2 * 1.7**2 * np.sqrt(1 - 0.1 / 1.7))) < 1e-12
rs_v, re = 2 * GM / C**2, 6.371e6
assert abs(rs_v - 8.86e-3) < 5e-6 and abs(GM / re**2 - 9.82) < 0.005
assert abs(rs_v / re - 1.39e-9) < 5e-12 and abs(rs_v / (2 * re) - 7.0e-10) < 5e-12

# ---------- 6. 直交する測地線の座標: g_{Ti}=0, g_{TT}=-1（c=1, 曲がった2次元時空） ----------
tq, xq = sp.symbols("tq xq")
curved = sp.diag(-(1 + xq**2 / 2), 1 + sp.sin(tq) / 4 + xq / 5)
rc = geodesic_rhs(curved, [tq, xq])
gf = sp.lambdify([tq, xq], curved, "numpy")


def X_map(T_, y_):
    g0 = gf(0.0, y_)
    # 面 t=0 の接ベクトル (0,1) に直交する単位の時間的ベクトル（計量は対角）
    ini = [0.0, y_, 1 / np.sqrt(-g0[0, 0]), 0.0]
    return solve_ivp(rc, (0, T_), ini, **TOL).y[:2, -1]


h = 1e-4
for T_, y_ in ((0.5, 0.2), (0.9, -0.3)):
    dT = (X_map(T_ + h, y_) - X_map(T_ - h, y_)) / (2 * h)
    dy = (X_map(T_, y_ + h) - X_map(T_, y_ - h)) / (2 * h)
    gm = gf(*X_map(T_, y_))
    assert abs(dT @ gm @ dT + 1) < 1e-6 and abs(dT @ gm @ dy) < 1e-6 and dy @ gm @ dy > 0
# 比べる世界線（y が動く）の固有時は T の差以下
for amp in (0.05, 0.15):
    lam = np.linspace(0, 1, 801)
    pts = np.array([X_map(0.8 * l + 1e-9, amp * np.sin(np.pi * l)) for l in lam])
    d = np.diff(pts, axis=0)
    mid = (pts[1:] + pts[:-1]) / 2
    tau = sum(np.sqrt(-(di @ gf(*mi) @ di)) for di, mi in zip(d, mid))
    assert tau < 0.8 - 1e-4
# T を折り返す例
assert abs(2 - 0) + abs(1 - 2) + abs(3 - 1) == 5 > 3 - 0

# ---------- 7. ニュートン極限（静的な計量の厳密な式を、アフィンな測地線と比べる; c=1） ----------
a1, a2 = sp.symbols("a1 a2")
Phi = -sp.Rational(1, 50) / sp.sqrt(1 + a1**2 + a2**2)
g3 = sp.diag(-(1 + 2 * Phi), 1 - 2 * Phi + a1 / 40, 1 - 2 * Phi)
G3 = christoffel(g3, [t0, a1, a2])
gi3 = g3.inv()
pos = {a1: 0.6, a2: -0.4}
vel = [1.0, 0.11, -0.07]
full = [-sum(G3[m][a][b] * vel[a] * vel[b] for a in range(3) for b in range(3)) for m in range(3)]
for i in (1, 2):
    # dt/dlambda=1 とおいた測地線から d2x/dt2 を組み立てる
    direct = full[i] - vel[i] * full[0]
    formula = (-sum(gi3[i, j] * sp.diff(Phi, [t0, a1, a2][j]) for j in (1, 2))
               - sum(G3[i][j][k] * vel[j] * vel[k] for j in (1, 2) for k in (1, 2))
               + 2 * sum(G3[0][0][j] * vel[j] for j in (1, 2)) * vel[i])
    assert abs(float((direct - formula).subs(pos))) < 1e-14
for j in (1, 2):
    assert abs(float((G3[0][0][j] - sp.diff(Phi, [t0, a1, a2][j]) / (1 + 2 * Phi)).subs(pos))) < 1e-14
# dtau/dt の展開の誤差が2次の大きさ
errs = []
for eps in (1e-2, 1e-3):
    phi, b2 = -eps, 0.8 * eps
    exact = np.sqrt(1 + 2 * phi - b2 * (1 - 2 * phi))
    errs.append(abs(exact - (1 + phi - b2 / 2)) / eps**2)
assert max(errs) < 5 and abs(errs[0] - errs[1]) < 0.1 * errs[1]
assert abs(GM / (6.371e6 * C**2) - 7e-10) < 5e-11 and abs((3.0e4 / C)**2 - 1e-8) < 1e-12

# 投げたボール: 静的な計量 -(1+gz/c^2)^2 c^2 dt^2+dx^2+dz^2 の測地線を 1 秒ぶん積分する
gE = 9.8
x0s, xh, z = sp.symbols("x0s xh z")
ball = geodesic_rhs(sp.diag(-(1 + gE * z / C**2)**2, 1, 1), [x0s, xh, z])
yb = solve_ivp(ball, (0, 1.0), [0, 0, 0, C, 10.0, 0.0], rtol=1e-12, atol=1e-12, method="DOP853").y[:, -1]
assert abs(yb[0] / C - 1.0) < 1e-9 and abs(yb[1] - 10.0) < 1e-9 and abs(-yb[2] - 4.9) < 1e-6
bend = 2 * abs(yb[2]) / yb[0]**2  # |d^2 z / d(ct)^2|
assert abs(1 / bend - 9.2e15) < 0.05e15 and abs(1 / bend / (C * 3.156e7) - 1) < 0.04

# ---------- 8. 演習 B2: 円軌道・静止・半径方向の測地線 ----------
r0 = 7.00e6
P = 2 * np.pi * np.sqrt(r0**3 / GM)
da = -quad(lambda t: (GM / r0 + 0.5 * GM / r0) / C**2, 0, P)[0]
db = -quad(lambda t: (GM / r0) / C**2, 0, P)[0]
assert abs(da + 5.53e-6) < 0.01e-6 and abs(db + 3.69e-6) < 0.01e-6
assert abs(np.sqrt(GM * r0) - 5.28e10) < 0.005e10 and abs(np.sqrt(GM * r0) / C**2 - 5.87e-7) < 0.005e-7
# 半径方向の測地線を境界値問題として解く（無次元: 長さ r0, 時間 sqrt(r0^3/GM)）
s = np.linspace(0, 2 * np.pi, 400)
guess = np.array([1 + 1.5 * np.sin(s / 2), 0.75 * np.cos(s / 2)])
bvp = solve_bvp(lambda t, y: [y[1], -1 / y[0]**2], lambda a, b: [a[0] - 1, b[0] - 1], s, guess,
                tol=1e-9, max_nodes=100000)
assert bvp.success and bvp.sol(np.pi)[0] > 1.5
dc = quad(lambda t: -1 / bvp.sol(t)[0] - 0.5 * bvp.sol(t)[1]**2, 0, 2 * np.pi, limit=200)[0]
dc *= np.sqrt(GM * r0) / C**2
assert da < db < dc < 0
print(f"B2: circle {da:.4e}  rest {db:.4e}  radial {dc:.4e}")

# ---------- 9. 演習 A1, B3, C1 ----------
b = sp.Function("b")(t0)
Ga = christoffel(sp.diag(-1, b**2), [t0, xq])
assert sp.simplify(Ga[0][1][1] - b * b.diff(t0)) == 0 and sp.simplify(Ga[1][0][1] - b.diff(t0) / b) == 0
# B3: リンドラーの光的測地線で振動数の比
y = solve_ivp(rr, (0, 0.5), [0.0, 1.0, 1.0, 1.0], **TOL).y[:, -1]
nu = lambda Xv_, ed: -(-Xv_**2 * ed * (1 / Xv_))
assert abs(y[1]**2 * y[2] - 1) < 1e-8
assert abs(nu(y[1], y[2]) / nu(1.0, 1.0) - 1.0 / y[1]) < 1e-8
# C1: Gamma と t についての式
xs, ys = sp.symbols("xs ys")
N = sp.Function("N")(xs)
F = sp.Function("F")(xs)
Gc = christoffel(sp.diag(-N**2, F**2, F**2), [t0, xs, ys])
vx, vy = sp.symbols("vx vy")
vv = [1, vx, vy]
full = [-sum(Gc[m][a][b_] * vv[a] * vv[b_] for a in range(3) for b_ in range(3)) for m in range(3)]
direct = full[1] - vx * full[0]
Np, Fp = N.diff(xs), F.diff(xs)
formula = -N * Np / F**2 - Fp / F * (vx**2 - vy**2) + 2 * Np / N * vx**2
assert sp.simplify(direct - formula) == 0
light = formula.subs({vx: 0, vy: N / F})
assert sp.simplify(light - (-N * Np / F**2 + N**2 * Fp / F**3)) == 0
e = sp.symbols("e")
for Fv, coeff in ((1 - e * xs, -2), (sp.Integer(1), -1)):
    val = light.subs({N: 1 + e * xs, F: Fv}).doit().subs(xs, 0)
    assert sp.diff(val, e).subs(e, 0) == coeff
# C1(2)(3): F=1, N=1+alpha x, c=1 の自由落下を数値積分
al, x0 = 0.7, 0.5
sol = solve_ivp(lambda t, y: [y[1], -(1 + al * y[0]) * al + 2 * al / (1 + al * y[0]) * y[1]**2],
                (0, 2.0), [x0, 0.0], t_eval=[0.5, 1.0, 2.0], **TOL)
for t, (xv, vv_) in zip(sol.t, sol.y.T):
    assert abs(xv + 1 / al - (x0 + 1 / al) / np.cosh(al * t)) < 1e-8
    N_, N0 = 1 + al * xv, 1 + al * x0
    assert abs(vv_**2 - (N_**2 - N_**4 / N0**2)) < 1e-8

# ---------- 裁定で足した記述の検算 ----------
# 球面の赤道を一定の速さでたどる曲線は測地線の式をみたす
tq, ph = sp.symbols("tq ph")
Gs = christoffel(sp.diag(1, sp.sin(tq)**2), [tq, ph])
assert all(sp.simplify(Gs[m][1][1].subs(tq, sp.pi / 2)) == 0 for m in range(2))
# 捩れのある例の平行移動: dV^x/dy=-V^y, dV^y/dy=V^x
Vx, Vy = sp.symbols("Vx Vy")
assert [-sum(T[m][1][a] * [Vx, Vy][a] for a in range(2)) for m in range(2)] == [-Vy, Vx]
# 往復する時計と静止した時計の固有時の差 (1/c^2 を除く)
tt, P, gE = sp.symbols("tt P gE", positive=True)
z = gE * tt * (P - tt) / 2
assert sp.simplify(sp.integrate(gE * z - z.diff(tt)**2 / 2, (tt, 0, P)) - gE**2 * P**3 / 24) == 0
# B2: 円軌道を軌道面の外へずらした道の固有時の増分 (1/c^2 を除く)
r0, GMs, ep = sp.symbols("r0 GMs ep", positive=True)
Po = 2 * sp.pi * sp.sqrt(r0**3 / GMs)
z = ep * sp.sin(sp.pi * tt / Po)
integrand = sp.series(-GMs / sp.sqrt(r0**2 + z**2) + GMs / r0, ep, 0, 3).removeO() - z.diff(tt)**2 / 2
assert sp.simplify(sp.integrate(sp.expand(integrand), (tt, 0, Po)) - 3 * sp.pi**2 * ep**2 / (4 * Po)) == 0

print("check_ch07: all assertions passed")
