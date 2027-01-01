"""第8章の本文・例題・解答の式と数値を、本文の導き方と別の方法で確かめる。不一致なら非0で終わる。"""
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp, quad
from scipy.optimize import brentq, minimize, minimize_scalar

x, y, z, mu, a, r = sp.symbols("x y z mu a r", positive=True)
X = [x, y, z]
R = sp.sqrt(x**2 + y**2 + z**2)
checks = []


def ok(name, cond):
    checks.append(name)
    assert cond, name


def near(a_, b_, rel=1e-6):
    return abs(a_ - b_) <= rel * max(abs(a_), abs(b_), 1e-300)


def lap(f):
    return sum(sp.diff(f, v, 2) for v in X)


def zero(e, pts=((0.7, -1.3, 0.9), (2.1, 0.4, -0.6)), subs=None):
    f = sp.lambdify((x, y, z), e.subs(subs or {}), "numpy")
    return all(abs(f(*p)) < 1e-10 for p in pts)


def stokes_eq(u, p, visc):
    mom = [-sp.diff(p, X[i]) + visc * lap(u[i]) for i in range(3)]
    div = sum(sp.diff(u[i], X[i]) for i in range(3))
    return mom + [div]


# ---- ストークスレット ----
F = [sp.Rational(3, 10), -sp.Rational(7, 10), 1]
Fx = sum(F[i] * X[i] for i in range(3))
us = [(F[i] / R + X[i] * Fx / R**3) / (8 * sp.pi) for i in range(3)]
ps = Fx / (4 * sp.pi * R**3)
ok("stokeslet_eq", all(zero(e) for e in stokes_eq(us, ps, 1)))


def sphere_quad(fun, rad, center=np.zeros(3), nt=48, nph=96):
    ct, wt = np.polynomial.legendre.leggauss(nt)
    ph = 2 * np.pi * np.arange(nph) / nph
    C, P = np.meshgrid(ct, ph, indexing="ij")
    S = np.sqrt(1 - C**2)
    n = np.stack([S * np.cos(P), S * np.sin(P), C])
    val = fun(center[:, None, None] + rad * n, n)
    return np.sum(val * (wt[:, None] * 2 * np.pi / nph) * rad**2, axis=(-2, -1))


def traction_fun(u, p, visc):
    G = [[sp.lambdify((x, y, z), sp.diff(u[i], X[j]), "numpy") for j in range(3)] for i in range(3)]
    P = sp.lambdify((x, y, z), p, "numpy")

    def t(pt, n):
        g = np.array([[G[i][j](*pt) * np.ones_like(pt[0]) for j in range(3)] for i in range(3)])
        s = visc * (g + g.swapaxes(0, 1)) - np.eye(3)[:, :, None, None] * P(*pt)
        return np.einsum("ij...,j...->i...", s, n)
    return t


tr = traction_fun(us, ps, 1.0)
for rad, c in ((0.5, np.zeros(3)), (3.0, np.zeros(3)), (2.0, np.array([0.5, -0.4, 0.3]))):
    ok("stokeslet_force", np.allclose(sphere_quad(tr, rad, c), -np.array(F, float), rtol=1e-8))

# ---- 力の対の遠方形（2つの点の力の和と比較） ----
G_ = lambda p_, f: (f / np.linalg.norm(p_) + p_ * (p_ @ f) / np.linalg.norm(p_)**3) / (8 * np.pi)
e = np.array([1.0, 0, 0])
d, F0 = 0.01, 1.0
for th in (0.2, 1.1, np.pi / 2):
    pt = 5 * np.array([np.cos(th), np.sin(th), 0])
    u2 = G_(pt - d / 2 * e, F0 * e) + G_(pt + d / 2 * e, -F0 * e)
    form = F0 * d / (8 * np.pi * 25) * (3 * np.cos(th)**2 - 1) * pt / 5
    ok("dipole", np.linalg.norm(u2 - form) < 1e-4 * F0 * d / (8 * np.pi * 25))

# ---- 球の解：方程式、境界、表面応力、力 ----
Uv = [1, sp.Rational(1, 3), -sp.Rational(1, 2)]
A = sp.Rational(13, 10)
Ux = sum(Uv[i] * X[i] for i in range(3))
ub = [3 * A / 4 * (Uv[i] / R + X[i] * Ux / R**3) + A**3 / 4 * (Uv[i] / R**3 - 3 * X[i] * Ux / R**5)
      for i in range(3)]
pb = 3 * A / 2 * Ux / R**3
ok("sphere_eq", all(zero(q) for q in stokes_eq(ub, pb, 1)))
tr = traction_fun(ub, pb, 1.0)
U0 = np.array(Uv, float)
rng_pts = np.array([[1, 0, 0], [0.48, 0.6, 0.64], [-0.36, 0.48, -0.8]])
uf = sp.lambdify((x, y, z), ub, "numpy")
for n in rng_pts:
    pt = float(A) * n
    ok("sphere_bc", np.allclose(uf(*pt), U0))
    t = tr(pt.reshape(3, 1, 1), n.reshape(3, 1, 1))[:, 0, 0]
    ok("sphere_traction", np.allclose(t, -3 * U0 / (2 * float(A))))
P = sp.lambdify((x, y, z), pb, "numpy")
fp = sphere_quad(lambda pt, n: -P(*pt) * n, float(A))
ok("pressure_third", np.allclose(fp, -2 * np.pi * float(A) * U0))
ok("drag", np.allclose(sphere_quad(tr, float(A)), -6 * np.pi * float(A) * U0))
# 散逸（体積積分）が -F.U に等しい。球面上の平均を数値でとり、半径方向に積分する
grad = [[sp.lambdify((x, y, z), sp.diff(ub[i], X[j]), "numpy") for j in range(3)] for i in range(3)]


def diss_density(pt, n):
    g = np.array([[grad[i][j](*pt) for j in range(3)] for i in range(3)])
    ee = (g + g.swapaxes(0, 1)) / 2
    return 2 * np.sum(ee * ee, axis=(0, 1))


# s = a/r とおくと dr = a ds / s^2
ss, ws = np.polynomial.legendre.leggauss(30)
D = sum(w / 2 * sphere_quad(diss_density, float(A) / s, nt=12, nph=24) * float(A) / s**2
        for s, w in zip((ss + 1) / 2, ws))
ok("dissipation", near(D, 6 * np.pi * float(A) * (U0 @ U0), 1e-8))

# 気泡：ストークスレットは球面で法線成分が一致し、接線応力が0
ubb = [A / (2 * R) * (Uv[i] + X[i] * Ux / R**2) for i in range(3)]
pbb = A * Ux / R**3
ok("bubble_eq", all(zero(q) for q in stokes_eq(ubb, pbb, 1)))
tr = traction_fun(ubb, pbb, 1.0)
uf = sp.lambdify((x, y, z), ubb, "numpy")
for n in rng_pts:
    pt = float(A) * n
    ok("bubble_normal", near(np.dot(uf(*pt), n), U0 @ n))
    t = tr(pt.reshape(3, 1, 1), n.reshape(3, 1, 1))[:, 0, 0]
    ok("bubble_shear", np.linalg.norm(t - (t @ n) * n) < 1e-10)
ok("bubble_drag", np.allclose(sphere_quad(tr, float(A)), -4 * np.pi * float(A) * U0))

# 流れの関数：球の式の速度の動径成分と一致し、球の系では球面で0
th = sp.symbols("th")
for psi, shift in ((sp.sin(th)**2 * (3 * a * r / 4 - a**3 / (4 * r)), 0),
                   (-r**2 * sp.sin(th)**2 / 2 * (1 - 3 * a / (2 * r) + a**3 / (2 * r**3)), 1)):
    ur = sp.diff(psi, th) / (r**2 * sp.sin(th))
    want = sp.cos(th) * (3 * a / (2 * r) - a**3 / (2 * r**3) - shift)
    ok("psi", sp.simplify(ur - want) == 0)

# ---- 回る球（演習） ----
W = [sp.Rational(1, 5), -1, sp.Rational(2, 3)]
cr = [W[1] * z - W[2] * y, W[2] * x - W[0] * z, W[0] * y - W[1] * x]
ur_ = [A**3 * c / R**3 for c in cr]
ok("rot_eq", all(zero(q) for q in stokes_eq(ur_, sp.Integer(0), 1)))
tr = traction_fun(ur_, sp.Integer(0) * x, 1.0)
M = sphere_quad(lambda pt, n: np.cross(pt, tr(pt, n), axis=0), float(A))
ok("rot_torque", np.allclose(M, -8 * np.pi * float(A)**3 * np.array(W, float)))

# ---- 相反定理：領域の外に置いた点の力で作った2つの解 ----
def shifted(c, f):
    sub = {x: x - c[0], y: y - c[1], z: z - c[2]}
    q = [R, sum(f[i] * X[i] for i in range(3))]
    u = [((f[i] / R + X[i] * q[1] / R**3) / (8 * sp.pi)).subs(sub, simultaneous=True) for i in range(3)]
    return u, (q[1] / (4 * sp.pi * R**3)).subs(sub, simultaneous=True)


u1, p1 = shifted((2, 0, 0), (0, 1, 0))
u2, p2 = shifted((0, -1.7, 1), (1, 0, 2))
f1, f2 = (sp.lambdify((x, y, z), u, "numpy") for u in (u1, u2))
t1, t2 = traction_fun(u1, p1, 1.0), traction_fun(u2, p2, 1.0)
lhs = sphere_quad(lambda pt, n: np.sum(np.array(f1(*pt)) * t2(pt, n), axis=0), 1.0)
rhs = sphere_quad(lambda pt, n: np.sum(np.array(f2(*pt)) * t1(pt, n), axis=0), 1.0)
ok("reciprocal", near(lhs, rhs, 1e-8) and abs(lhs) > 1e-5)

# ---- 最小散逸の例：離散化した速度分布の総当たりの最小化 ----
N, h, Uw = 40, 1.0, 1.0


def diss(v):
    prof = np.concatenate([[0], v, [Uw]])
    return np.sum(np.diff(prof)**2) / (h / N)


res = minimize(diss, np.random.default_rng(1).uniform(-1, 2, N - 1), method="BFGS", options={"gtol": 1e-9})
res2 = minimize(diss, np.zeros(N - 1), method="BFGS", options={"gtol": 1e-9})
ok("min_diss", near(res.fun, Uw**2 / h, 1e-6) and near(res2.fun, res.fun, 1e-6))
ok("quad_profile", near(quad(lambda s: (2 * s)**2, 0, 1)[0], 4 / 3))

# ---- 2次元：流れの関数 ----
f = sp.Function("f")
L = lambda g: sp.diff(g, r, 2) + sp.diff(g, r) / r - g / r**2
gen = sp.dsolve(sp.Eq(sp.expand(L(L(f(r)))), 0), f(r)).rhs
for basis in (r**3, r * sp.log(r), r, 1 / r):
    ok("euler_basis", sp.simplify(L(L(basis))) == 0)
ok("euler_dim", len(gen.free_symbols - {r}) == 4)
Bs, rr = sp.symbols("B rr", positive=True)
fl = Bs * (r * sp.log(r / a) - r / 2 + a**2 / (2 * r))
ok("log_family", sp.simplify(fl.subs(r, a)) == 0 and sp.simplify(sp.diff(fl, r).subs(r, a)) == 0
   and sp.simplify(L(L(fl))) == 0)

# 外の円筒がある場合：境界条件を数値で解き、Bの式と力（表面の応力の数値積分）を確かめる
Uo = 0.7
for Ro in (3.0, 10.0, 100.0):
    def row(s):
        return ([s**3, s * np.log(s), s, 1 / s], [3 * s**2, np.log(s) + 1, 1, -1 / s**2])
    Mx = np.array([*row(1.0), *row(Ro)])
    Ac, B, C, E = np.linalg.solve(Mx, [0, 0, Uo * Ro, Uo])
    ok("B_formula", near(B, Uo / (np.log(Ro) - (Ro**2 - 1) / (Ro**2 + 1)), 1e-8))
    fs = Ac * x**0
    fr = Ac * r**3 + B * r * sp.log(r) + C * r + E / r
    rad = sp.sqrt(x**2 + y**2)
    psi = fr.subs(r, rad) * y / rad
    uu = [sp.diff(psi, y), -sp.diff(psi, x)]
    pr = (8 * Ac * r - 2 * B / r).subs(r, rad) * x / rad
    for i, v in enumerate((x, y)):
        q = -sp.diff(pr, v) + sp.diff(uu[i], x, 2) + sp.diff(uu[i], y, 2)
        ok("2d_eq", abs(float(q.subs({x: 0.9, y: 1.4}))) < 1e-8)
    gg = [[sp.lambdify((x, y), sp.diff(uu[i], v), "numpy") for v in (x, y)] for i in range(2)]
    pf = sp.lambdify((x, y), pr, "numpy")
    for radius in (1.0, 2.0):
        t = 2 * np.pi * np.arange(200) / 200
        c, s_ = np.cos(t), np.sin(t)
        px, py = radius * c, radius * s_
        sxx = -pf(px, py) + 2 * gg[0][0](px, py)
        sxy = gg[0][1](px, py) + gg[1][0](px, py)
        Fx_ = np.sum(sxx * c + sxy * s_) * radius * 2 * np.pi / 200
        ok("2d_force", near(Fx_, 4 * np.pi * B, 1e-8))
    ok("2d_decay", abs(Ac * 2**3 + B * 2 * np.log(2) + C * 2 + E / 2) / 2 < Uo / np.log(Ro) * 2)
eps = 1e-2
ok("thin_gap", near(1 / (np.log1p(eps) - ((1 + eps)**2 - 1) / ((1 + eps)**2 + 1)), 3 / np.log1p(eps)**3, 1e-3))

# ---- 傾いた棒：抵抗テンソルを解いて角を求め、最大を探索 ----
def gam(beta, ratio=2.0):
    t = np.array([np.sin(beta), -np.cos(beta)])
    Z = ratio * np.eye(2) + (1 - ratio) * np.outer(t, t)
    V = np.linalg.solve(Z, [0, -1.0])
    return np.arctan2(abs(V[0]), -V[1])


for b in (0.3, 0.9, 1.4):
    ok("tan_gamma", near(np.tan(gam(b)), np.tan(b) / (2 + np.tan(b)**2)))
    ok("iso", abs(gam(b, 1.0)) < 1e-12)
opt = minimize_scalar(lambda b: -gam(b), bounds=(0, np.pi / 2), method="bounded")
ok("gamma_max", near(np.tan(-opt.fun), np.sqrt(2) / 4) and near(np.tan(opt.x), np.sqrt(2), 1e-4))
ok("gamma_deg", round(np.degrees(-opt.fun), 1) == 19.5)
# らせんの要素：力の軸方向成分
for beta in (0.4, 1.0):
    t = np.array([0, np.sin(beta), np.cos(beta)])
    V = np.array([0, 1.0, 0])
    Fz = -(1.0 * (V @ t) * t + 2.0 * (V - (V @ t) * t))[2]
    ok("helix", near(Fz, (2.0 - 1.0) * np.sin(beta) * np.cos(beta)))

# ---- 泳ぐ球（演習）：具体的な解が方程式・境界・力0を満たす ----
Bq = 1.0
rz = R
cost = z / rz
# u = (B a^3/(3 r^3)) (2 cos e_r + sin e_theta) は (a^3 B/3) grad(-z/r^3) の符号を変えた形
phi = -Bq * z / (3 * R**3)
uq = [sp.diff(phi, v) for v in X]
ok("squirm_eq", all(zero(q) for q in stokes_eq(uq, sp.Integer(0), 1)))
uf = sp.lambdify((x, y, z), uq, "numpy")
for n in rng_pts:
    ct = n[2]
    st = np.sqrt(1 - ct**2)
    if st < 1e-9:
        continue
    eth = np.array([ct * n[0] / st, ct * n[1] / st, -st])
    ok("squirm_bc", np.allclose(uf(*n), np.array([0, 0, 2 * Bq / 3]) + Bq * st * eth))
tr = traction_fun(uq, sp.Integer(0) * x, 1.0)
ok("squirm_force", np.linalg.norm(sphere_quad(tr, 1.0)) < 1e-9)

# ---- 数値 ----
rho, muw, g = 1000.0, 1.0e-3, 9.8
L_, v0 = 1e-6, 30e-6
m = rho * np.pi * L_**3 / 6
gm = 6 * np.pi * muw * L_ / 2


def stop(mass):
    tau = mass / gm
    sol = solve_ivp(lambda t, q: [q[1], -gm / mass * q[1]], (0, 40 * tau), [0, v0], rtol=1e-11, atol=1e-30)
    return sol.y[0, -1], tau


d1, tau1 = stop(m)
ok("bac_tau", round(tau1 / 1e-8, 1) == 5.6)
ok("bac_dist", round(d1 / 1e-12, 1) == 1.7)
ok("bac_added", round(stop(1.5 * m)[0] / 1e-12, 1) == 2.5)
ok("bac_atom", 55 < 1e-10 / d1 < 65)
ok("bac_over_L", near(d1 / L_, rho * v0 * L_ / muw / 18, 1e-6) and round(d1 / L_ / 1e-6, 1) == 1.7)
ok("bac_mass", round(m / 1e-16) == 5)
sol = solve_ivp(lambda t, q: [q[1], -0.5 * rho * 0.1 * q[1]**2 / 60.0], (0, 5.4), [0, 2.0], rtol=1e-11)
ok("human", near(sol.y[1, -1], 0.2, 1e-3) and round(sol.y[0, -1], 1) == 2.8)
ok("human_len", round(sol.y[0, -1] / 1.7, 1) == 1.6)
ok("timescale", near(1e-6**2 / 1e-6, 1e-6) and 10 < 1.0 / 1e-6 / 86400 < 12)


def terminal(rad, rs):
    return brentq(lambda U: 6 * np.pi * muw * rad * U - 4 * np.pi * rad**3 / 3 * (rs - rho) * g, 0, 10)


U1 = terminal(1e-5, 2650)
ok("sand", round(U1 / 1e-4, 1) == 3.6 and round(1e-5 * U1 / 1e-6 / 1e-3, 1) == 3.6)
ok("sand_big", round(terminal(1e-4, 2650) / 1e-2, 1) == 3.6 and round(1e-4 * terminal(1e-4, 2650) / 1e-6, 1) == 3.6)
tau_s = 2650 * 4 * np.pi * 1e-15 / 3 / (6 * np.pi * muw * 1e-5)
ok("stokes_number", round(tau_s / 1e-5, 1) == 5.9 and round(tau_s * 0.01 / 0.01 / 1e-5) == 6)
U2 = terminal(5e-6, 1050)
ok("A1", round(U2 / 1e-6, 2) == 2.72 and round(5e-6 * U2 / 1e-6 / 1e-5, 1) == 1.4 and round(0.01 / U2 / 100) == 37)
for th, coef in ((0.0, 1.5), (np.pi / 2, 0.75)):
    pt = 10 * np.array([np.cos(th), np.sin(th), 0])
    u_ = G_(pt, 6 * np.pi * np.array([1.0, 0, 0]))
    ok("A2", near(u_[0], coef / 10))
ok("A3", round(np.sqrt(2 * 1e-11 * 20) / 1e-6) == 20)
D1 = 1.381e-23 * 300 / (6 * np.pi * muw * 1e-6)
ok("D", round(D1 / 1e-12, 2) == 0.22)
# 細い棒の移動度の極限の固有値（間隔 2a、縦）: (1/6 - log2/4)/(pi mu a) < 0
k = np.arange(1, 200001)
sym = 1 / (6 * np.pi) + 2 * np.sum((-1.0)**k / k) / (8 * np.pi)
ok("rod_symbol", near(sym, (1 / 6 - np.log(2) / 4) / np.pi, 1e-2) and sym < 0)

print("check_ch08: %d assertions passed" % len(checks))
