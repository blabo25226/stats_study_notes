"""第6章「多様体・テンソル・計量」の式と数値の検算。

本文の式を写して微分するのではなく、元の定義（慣性座標の計量の引き戻し、
座標変換の代入、数値積分、固有値の計算）から同じ値が出ることを確かめる。
不一致があれば非0で終了する。乱数は反例でない一般の計量を作るためだけに使い、シードを固定する。
"""
import sys

import numpy as np
import sympy as sp
from scipy.integrate import dblquad, quad, solve_ivp

FAIL = []


def check(name, ok):
    print(("OK  " if ok else "NG  ") + name)
    if not ok:
        FAIL.append(name)


def pullback(g_old, old_of_new, new):
    """計量 g_old（古い座標の式）を、古い座標 = old_of_new(new) で引き戻す。"""
    J = sp.Matrix([[sp.diff(f, y) for y in new] for f in old_of_new])
    return sp.simplify(J.T * g_old * J)


def christoffel(g, x):
    gi = g.inv()
    n = len(x)
    return [[[sp.simplify(sum(gi[k, l] * (sp.diff(g[j, l], x[i]) + sp.diff(g[i, l], x[j])
                                          - sp.diff(g[i, j], x[l])) for l in range(n)) / 2)
              for j in range(n)] for i in range(n)] for k in range(n)]


eta4 = sp.diag(-1, 1, 1, 1)
c = sp.symbols("c", positive=True)

# --- 符号の組：一般の可逆な取り替えで固有値の符号の個数が変わらないこと ---
rng = np.random.default_rng(20270102)
g0 = np.diag([-1.0, 1, 1, 1])
signs_ok = True
for _ in range(2000):
    B = rng.normal(size=(4, 4))
    ev = np.linalg.eigvalsh(B.T @ g0 @ B)
    signs_ok &= (ev < 0).sum() == 1 and (ev > 0).sum() == 3
check("signature invariant under random linear changes (M4x4, 2000 trials)", signs_ok)

# --- リンドラー座標：慣性座標の計量を引き戻す ---
eta, X, y, z = sp.symbols("eta X y z", positive=True)
g_R = pullback(eta4, [X * sp.sinh(eta), X * sp.cosh(eta), y, z], [eta, X, y, z])
check("Rindler metric", sp.simplify(g_R - sp.diag(-X**2, 1, 1, 1)) == sp.zeros(4))
Jac = sp.Matrix([X * sp.sinh(eta), X * sp.cosh(eta), y, z]).jacobian([eta, X, y, z])
check("Rindler |det J| = sqrt|g| = X", sp.simplify(sp.Abs(Jac.det()) - X) == 0)

a0, xi, T = sp.symbols("alpha0 xi T", positive=True)
g_T = pullback(eta4, [(c**2 / a0 + xi) * sp.sinh(a0 * T / c), (c**2 / a0 + xi) * sp.cosh(a0 * T / c), y, z],
               [T, xi, y, z])
check("Rindler (T, xi) form", sp.simplify(g_T[0, 0] + (1 + a0 * xi / c**2) ** 2 * c**2) == 0
      and g_T[1, 1] == 1 and g_T[0, 1] == 0)

# 固有加速度 c^2/X：双曲線を固有時で2回微分した4元加速度の大きさ
tau = sp.symbols("tau", real=True)
wl = sp.Matrix([X * sp.sinh(c * tau / X), X * sp.cosh(c * tau / X)])
u = wl.diff(tau)
acc = u.diff(tau)
check("proper speed u.u = -c^2", sp.simplify(-u[0] ** 2 + u[1] ** 2 + c**2) == 0)
check("proper acceleration c^2/X", sp.simplify(-acc[0] ** 2 + acc[1] ** 2 - (c**2 / X) ** 2) == 0)

# 赤方偏移：慣性座標で光を追い、受信の固有時の間隔を数値で求める
X1, X2 = 1.3, 2.9


def arrival_eta(eta_e):
    # 慣性座標 (ct, x) で右向きの光 x - ct = X1 exp(-eta_e) と X2 の双曲線の交点を数値で探す
    from scipy.optimize import brentq
    k = X1 * np.cosh(eta_e) - X1 * np.sinh(eta_e)
    return brentq(lambda e: X2 * np.cosh(e) - X2 * np.sinh(e) - k, -20, 20)


d = 1e-5
ratio_T = X2 * (arrival_eta(0.2 + d) - arrival_eta(0.2)) / (X1 * d)
check("redshift nu_B/nu_A = X_A/X_B (ray tracing)", abs(1 / ratio_T - X1 / X2) < 1e-8)

# --- 膨張する例：g00 = -1 でも赤方偏移が起きる（光を数値積分） ---
b = lambda t: 1.0 + 0.3 * t  # c = 1
L = 2.0


def arrive(te):
    sol = solve_ivp(lambda t, x: [1 / b(t)], (te, 50), [0.0], rtol=1e-12, atol=1e-12,
                    events=lambda t, x: x[0] - L, dense_output=False)
    return sol.t_events[0][0]


te, dt = 0.5, 1e-4
ratio = (arrive(te + dt) - arrive(te)) / dt
check("expanding example dt_r/dt_e = b(t_r)/b(t_e) != 1",
      abs(ratio - b(arrive(te)) / b(te)) < 1e-3 and ratio > 1.1)

# --- phi' > 0 を外した例：5 s ---
val = quad(lambda s: abs(2.5 * np.pi * np.cos(2.5 * np.pi * s)), 0, 1, points=[0.2, 0.6])[0]
check("backtracking parameter gives 5", abs(val - 5) < 1e-9)

# --- 局所慣性座標：一般の計量（1次まで乱数）で、2次の取り替え後の値と微分を数値微分で ---
C = np.diag([-1.0, 1, 1, 1])
D = rng.normal(size=(4, 4, 4)) * 0.2
D = (D + D.transpose(1, 0, 2)) / 2  # D[m,n,l] = d_l g_mn


def g_num(zv):
    return C + np.einsum("mnl,l->mn", D, zv)


Ginv = np.linalg.inv(C)
Gam = np.zeros((4, 4, 4))
for m in range(4):
    for al in range(4):
        for be in range(4):
            Gam[m, al, be] = 0.5 * sum(Ginv[m, n] * (D[be, n, al] + D[al, n, be] - D[al, be, n]) for n in range(4))


def g_hat(yv):
    zv = yv - 0.5 * np.einsum("mab,a,b->m", Gam, yv, yv)
    J = np.eye(4) - np.einsum("mab,b->ma", Gam, yv)
    return J.T @ g_num(zv) @ J


h = 1e-5
deriv = max(np.abs((g_hat(h * e) - g_hat(-h * e)) / (2 * h)).max() for e in np.eye(4))
check("local inertial: g_hat(0)=eta", np.allclose(g_hat(np.zeros(4)), C))
check("local inertial: first derivatives vanish (numerical)", deriv < 1e-8 and np.abs(D).max() > 0.1)

# 数え上げ：2階微分の数と3次の係数の数
from itertools import combinations_with_replacement

n2 = len(list(combinations_with_replacement(range(4), 2)))
n3 = len(list(combinations_with_replacement(range(4), 3)))
check("counting 100 - 80 = 20", (n2 * n2, 4 * n3, n2 * n2 - 4 * n3) == (100, 80, 20))

# --- レヴィ・チヴィタ：上げた成分を総当たりの縮約で ---
from itertools import permutations


def sign(p):
    p = list(p)
    s = 1
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            if p[i] > p[j]:
                s = -s
    return s


B = rng.normal(size=(4, 4))
if np.linalg.det(B) < 0:
    B[:, 0] *= -1
g_b = B.T @ C @ B
gi = np.linalg.inv(g_b)
vol = np.sqrt(abs(np.linalg.det(g_b)))
up = sum(gi[0, p[0]] * gi[1, p[1]] * gi[2, p[2]] * gi[3, p[3]] * vol * sign(p) for p in permutations(range(4)))
check("E^{0123} = -1/sqrt|g|", abs(up + 1 / vol) < 1e-8 * max(1, 1 / vol))
low = sum(B[p[0], 0] * B[p[1], 1] * B[p[2], 2] * B[p[3], 3] * sign(p) for p in permutations(range(4)))
check("E_{0123} transforms as tensor when det B>0", abs(low - vol) < 1e-8 * vol)

# --- 球面の影の座標 ---
a, X1s, X2s = sp.symbols("a X1 X2", real=True)
Z = sp.sqrt(a**2 - X1s**2 - X2s**2)
g_cap = pullback(sp.eye(3), [X1s, X2s, Z], [X1s, X2s])
expect = sp.eye(2) + sp.Matrix([[X1s**2, X1s * X2s], [X1s * X2s, X2s**2]]) / (a**2 - X1s**2 - X2s**2)
check("sphere graph chart metric", sp.simplify(g_cap - expect) == sp.zeros(2))

# --- 動く座標 ---
t, chi, v = sp.symbols("t chi v", real=True)
g_w = pullback(sp.diag(-c**2, 1), [t, chi + v * t], [t, chi])
check("moving coordinates g_TT = v^2 - c^2", sp.simplify(g_w[0, 0] - (v**2 - c**2)) == 0 and g_w[0, 1] == v)

# --- 演習 A1 ---
uu, vv = sp.symbols("u v")
g_uv = pullback(eta4, [(uu + vv) / 2, (vv - uu) / 2, y, z], [uu, vv, y, z])
check("A1 metric", g_uv == sp.Matrix([[0, -sp.Rational(1, 2), 0, 0], [-sp.Rational(1, 2), 0, 0, 0],
                                      [0, 0, 1, 0], [0, 0, 0, 1]]) and g_uv.det() == -sp.Rational(1, 4)
      and g_uv.inv()[0, 1] == -2)

# --- 演習 A2：本文の式 alpha0 h / c^2 の数値を確かめる ---
al0, H, cc, year = 9.80, 1.0e3, 3.00e8, 3.16e7
eps = al0 * H / cc**2
check("A2 ratio 1.09e-13", abs(eps - 1.09e-13) < 0.005e-13)
check("A2 one year 3.44 microseconds", abs(eps * year - 3.44e-6) < 0.005e-6)
alpha_top = al0 / (1 + eps)
check("A2 acceleration smaller", alpha_top <= al0 and abs(alpha_top - al0) < 2e-12)

# --- 演習 A3 ---
gm = np.diag([-4.0, 1.0])
V, W, U = np.array([1.0, 1]), np.array([1.0, 2]), np.array([0.0, 1])
E = np.array([[0.5, 0], [0, 1.0]]).T
check("A3 types", V @ gm @ V == -3 and W @ gm @ W == 0 and U @ gm @ U == 1 and V @ gm @ W == -2)
check("A3 basis", np.allclose(E.T @ gm @ E, np.diag([-1, 1])) and np.allclose(np.linalg.solve(E, V), [2, 1]))

# --- 演習 B1：回転座標。慣性系の (ct, x, y) から引き戻す ---
r, ph, w = sp.symbols("r varphi omega", positive=True)
x0 = sp.symbols("x0", real=True)
g_rot = pullback(sp.diag(-1, 1, 1, 1), [x0, r * sp.cos(ph + w * x0 / c), r * sp.sin(ph + w * x0 / c), z],
                 [x0, r, ph, z])
check("B1 metric", sp.simplify(g_rot[0, 0] + 1 - w**2 * r**2 / c**2) == 0
      and sp.simplify(g_rot[0, 2] - w * r**2 / c) == 0 and sp.simplify(g_rot[2, 2] - r**2) == 0)
check("B1 det = -r^2", sp.simplify(g_rot.det() + r**2) == 0)
wr = 6.28e3 * 0.100
check("B1 number 2.19e-12", abs((wr / cc) ** 2 / 2 - 2.19e-12) < 0.005e-12)
# 光を慣性系で追い、受信の間隔を数値で求める（c = 1, omega = 0.5）
om, rA, rB = 0.5, 0.4, 1.2


def recv(te_):
    # 送り手 (rA cos om t, rA sin om t) から出た光が、半径 rB の観測者に届く時刻。
    # 受け手の初期の角は固定し、光が直線で進む条件を解く
    from scipy.optimize import brentq
    pa = np.array([rA * np.cos(om * te_), rA * np.sin(om * te_)])

    def f(tr):
        pb = np.array([rB * np.cos(om * tr + 0.7), rB * np.sin(om * tr + 0.7)])
        return tr - te_ - np.linalg.norm(pb - pa)

    return brentq(f, te_, te_ + 10)


dte = 1e-5
dtr = recv(1.0 + dte) - recv(1.0)
nu = (dte * np.sqrt(1 - (om * rA) ** 2)) / (dtr * np.sqrt(1 - (om * rB) ** 2))
check("B1 frequency ratio (light traced in inertial frame)",
      abs(nu - np.sqrt((1 - (om * rA) ** 2) / (1 - (om * rB) ** 2))) < 1e-6)

# --- 演習 B2 ---
th0, asp, y1, y2 = sp.symbols("theta0 a y1 y2", positive=True)
z1 = y1 + sp.cot(th0) / (2 * asp) * y2**2
z2 = y2 - sp.cot(th0) / asp * y1 * y2
sph = [asp * sp.sin(th0 + z1 / asp) * sp.cos(z2 / (asp * sp.sin(th0))),
       asp * sp.sin(th0 + z1 / asp) * sp.sin(z2 / (asp * sp.sin(th0))),
       asp * sp.cos(th0 + z1 / asp)]
Jm = sp.Matrix(sph).jacobian([y1, y2])
gh = Jm.T * Jm  # 3次元の中の球面から直接計算する
zero = {y1: 0, y2: 0}
vals = [sp.simplify(gh[i, j].subs(zero)) for i in range(2) for j in range(2)]
ders = [sp.simplify(sp.diff(gh[i, j], yk).subs(zero)) for i in range(2) for j in range(2) for yk in (y1, y2)]
check("B2 g=delta at P", vals == [1, 0, 0, 1])
check("B2 first derivatives vanish", all(dv == 0 for dv in ders))

# --- 演習 B3 ---
eta1, Xa, Xb, Lv = 0.7, 1.0, 2.5, 1.5
vol4 = eta1 * (Xb**2 - Xa**2) / 2 * Lv**2


def inside(ct_, x_):
    if x_ <= abs(ct_):
        return False
    Xv = np.sqrt(x_**2 - ct_**2)
    ev = np.arctanh(ct_ / x_)
    return Xa <= Xv <= Xb and 0 <= ev <= eta1


# 面積を慣性座標で（ct を固定して x の区間の長さを積分）
def width(ct_):
    lo = np.sqrt(ct_**2 + Xa**2)
    hi = np.sqrt(ct_**2 + Xb**2)
    lo = max(lo, ct_ / np.tanh(eta1))
    return max(hi - lo, 0.0)


area = quad(width, 0, Xb * np.sinh(eta1), points=[Xa * np.sinh(eta1)], limit=200)[0]
check("B3 volume vs inertial area", abs(area * Lv**2 - vol4) < 1e-7 and inside(0.1, 1.5))

# --- 演習 C1 ---
x, ct = sp.symbols("x ct", real=True)
N = sp.Function("N")(x)
G = christoffel(sp.diag(-N**2, 1), [ct, x])
N0, k = sp.symbols("N0 kappa", positive=True)
Y0, Y1 = sp.symbols("Y0 Y1")
z0 = Y0 - k * Y0 * Y1
zz1 = Y1 - k / 2 * Y0**2
Np = 1 + k * zz1 + sp.Rational(1, 3) * zz1**2  # 2次の項を任意に入れた N/N0
Jc = sp.Matrix([z0, zz1]).jacobian([Y0, Y1])
gC = Jc.T * sp.diag(-Np**2, 1) * Jc
z00 = {Y0: 0, Y1: 0}
check("C1 christoffel", sp.simplify(G[0][0][1] - N.diff(x) / N) == 0 and sp.simplify(G[1][0][0] - N * N.diff(x)) == 0)
check("C1 g_hat=eta, first derivatives 0",
      gC.subs(z00) == sp.diag(-1, 1)
      and all(sp.simplify(gC[i, j].diff(s).subs(z00)) == 0 for i in range(2) for j in range(2) for s in (Y0, Y1)))

# 加速度：静止した観測者の軌跡を、局所座標で数値的に解く
kv = 0.37
from scipy.optimize import fsolve

pts = []
for s0 in (-1e-3, 0.0, 1e-3):
    sol = fsolve(lambda p: [p[0] - kv * p[0] * p[1] - s0, p[1] - kv / 2 * p[0] ** 2], [s0, 0], xtol=1e-14)
    pts.append(sol)
d2 = (pts[2][1] - 2 * pts[1][1] + pts[0][1]) / 1e-6
check("C1 acceleration kappa (per (c tau)^2)", abs(d2 - kv) < 1e-5)

# 弱い場：正確な dτ/dt と1次の式の差が2次であること
for small in (1e-3, 1e-4):
    phi, beta2 = -small, small
    exact = np.sqrt(1 + 2 * phi - (1 - 2 * phi) * beta2)
    lin = 1 + phi - beta2 / 2
    check(f"weak field first order (eps={small})", abs(exact - lin) < 3 * small**2)

# --- 2階の微分が消せない時空の例：R^theta_{phi theta phi} = sin^2 theta ---
ts, zs, th, ph4 = sp.symbols("t z theta varphi")
asq = sp.symbols("a", positive=True)
x4 = [ts, zs, th, ph4]
g4 = sp.diag(-c**2, 1, asq**2, asq**2 * sp.sin(th) ** 2)
G4 = christoffel(g4, x4)


def riemann(G_, x_, i, j, k, l):
    n_ = len(x_)
    return sp.simplify(sp.diff(G_[i][l][j], x_[k]) - sp.diff(G_[i][k][j], x_[l])
                       + sum(G_[i][k][m] * G_[m][l][j] - G_[i][l][m] * G_[m][k][j] for m in range(n_)))


check("product spacetime R^th_{ph th ph} = sin^2 th (any radius)",
      sp.simplify(riemann(G4, x4, 2, 3, 2, 3) - sp.sin(th) ** 2) == 0)
check("product spacetime: Gamma with t,z index vanish",
      all(G4[i][j][k] == 0 for i in range(4) for j in range(4) for k in range(4) if min(i, j, k) < 2))

# --- 弱い場の g00 の1階・2階の微分の符号、3次の項で d_i d_j g00 が変わること ---
xs = sp.symbols("x1 x2 x3")
Phi = sp.Function("Phi")(*xs)
g00 = -(1 + 2 * Phi / c**2)
K = -Phi.diff(xs[0], xs[1])
check("weak field derivatives", sp.simplify(g00.diff(xs[0]) + 2 * Phi.diff(xs[0]) / c**2) == 0
      and sp.simplify(g00.diff(xs[0], xs[1]) - 2 * K / c**2) == 0)
q0, q1, Cq = sp.symbols("q0 q1 C")
g_cub = pullback(sp.diag(-1, 1), [q0 + Cq * q0 * q1**2 / 2, q1], [q0, q1])
check("cubic term shifts d1 d1 g00 by -2C", sp.simplify(g_cub[0, 0].diff(q1, 2).subs({q0: 0, q1: 0}) + 2 * Cq) == 0)

# --- A1(4): du dv = 2 c dt dx ---
ctv, xv = sp.symbols("ct x")
check("A1 jacobian |d(u,v)/d(ct,x)| = 2",
      abs(sp.Matrix([ctv - xv, ctv + xv]).jacobian([ctv, xv]).det()) == 2)

# --- 6.7: n^mu d_mu f = g(n,n)、球面波の位相と4元波数 ---
xx, yy, zz_, om_ = sp.symbols("x y z omega", positive=True)
rr = sp.sqrt(xx**2 + yy**2 + zz_**2)
X4 = [ctv, xx, yy, zz_]
for fname, f_, want in (("f=ct", ctv, -1), ("f=ct-r", ctv - rr, 0)):
    df = sp.Matrix([sp.diff(f_, s_) for s_ in X4])
    nv = eta4.inv() * df
    check(f"n.df ({fname})", sp.simplify((nv.T * df)[0] - want) == 0)
phase = om_ * (rr - ctv) / c
kup = eta4.inv() * sp.Matrix([sp.diff(phase, s_) for s_ in X4])
nv = eta4.inv() * sp.Matrix([sp.diff(ctv - rr, s_) for s_ in X4])
check("k = -(omega/c) n", sp.simplify(kup + om_ / c * nv) == sp.zeros(4, 1))

print("failures:", len(FAIL))
sys.exit(1 if FAIL else 0)
