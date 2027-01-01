"""第9章の本文と解答の数値・恒等式・有限の反例の検算。不一致なら非 0 で終わる。"""
import math
import sys

import numpy as np
import sympy as sp
from scipy.integrate import quad
from scipy.linalg import expm, solve_continuous_lyapunov
from scipy.optimize import minimize, minimize_scalar

FAIL = []


def check(name, cond):
    if not cond:
        FAIL.append(name)
        print("NG", name)


x = sp.symbols("x", real=True)
K = sp.symbols("K", nonnegative=True)
p = sp.exp(-x**2 / 2) / sp.sqrt(2 * sp.pi)
flux = lambda b, a, q: sp.simplify(b * q - sp.diff(a * q, x) / 2)
# 例: 同じドリフトと定常密度で拡散が違う
check("diffa", flux(-x, 2 + K * sp.exp(x**2 / 2), p) == 0)
# 反例: a = exp(x^2)
check("explode_flux", flux(x * sp.exp(x**2) / 2, sp.exp(x**2), p) == 0)
# 反例: 定数の流れ、L*p = 0 と h > 0
bt = -x + 3 * sp.exp(x**2 / 2)
J = flux(bt, 2, p)
check("const_flux", sp.simplify(J - 3 / sp.sqrt(2 * sp.pi)) == 0)
grid = np.linspace(-6, 6, 120001)
h = (-grid + 3 * np.exp(grid**2 / 2)) / (1 + grid**2) - 2 * grid / (1 + grid**2) ** 2
check("h_positive", h.min() > 0)
f = sp.atan(x)
Lf = sp.simplify(bt * sp.diff(f, x) + sp.diff(f, x, 2))
for v in (-2.0, 0.3, 1.7):
    check("Lf", abs(float(Lf.subs(x, v)) - float(((-v + 3 * math.exp(v * v / 2)) / (1 + v * v) - 2 * v / (1 + v * v) ** 2))) < 1e-9)
# 線形系の表示
rng = np.random.default_rng(1)
for d in (2, 3, 4):
    M = rng.standard_normal((d, d)); S = M @ M.T + np.eye(d)
    N = rng.standard_normal((d, d)); a = N @ N.T + np.eye(d)
    Q = rng.standard_normal((d, d)); Q = 5 * (Q - Q.T)
    A = (Q - a / 2) @ np.linalg.inv(S)
    check("linear_lyap", np.abs(A @ S + S @ A.T + a).max() < 1e-9)
    check("linear_stable", np.linalg.eigvals(A).real.max() < 0)
# 回転OU: 相互モーメントの符号
G = np.array([[0.0, -1], [1, 0]])
for nu, tau in ((2.0, 0.4), (-3.0, 1.1)):
    C = expm((-np.eye(2) + nu * G) * tau) * 0.5
    check("cross_sign", abs(C[1, 0] - 0.5 * math.exp(-tau) * math.sin(nu * tau)) < 1e-12)
# 過渡の回転OU: 共分散は v_t E
D, v0, nu = 0.7, 2.0, 3.0
A = -np.eye(2) + nu * G
for t in (0.3, 1.0):
    Sinf = solve_continuous_lyapunov(A, -2 * D * np.eye(2))
    St = Sinf + expm(A * t) @ (v0 * np.eye(2) - Sinf) @ expm(A.T * t)
    check("radial", np.abs(St - (D + (v0 - D) * math.exp(-2 * t)) * np.eye(2)).max() < 1e-12)
# 例題: 最尤推定
th = math.log(2); Dh = th * (1.75 - 0.25) / 0.75
check("mle_th", abs(th - 0.6931) < 1e-4)
check("mle_D", abs(Dh - 1.386) < 1e-3)


def nll(q):
    t, d = q
    if t <= 0 or d <= 0:
        return 1e10
    m = 4 * math.exp(-t); v = d / t + (1 - d / t) * math.exp(-2 * t)
    return math.log(v) + (1.75 + (2 - m) ** 2) / v


r = minimize(nll, [1.0, 1.0], method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-14, "maxiter": 5000})
check("mle_numeric", np.abs(r.x - [th, Dh]).max() < 1e-4)
# JKO の 1 回
def jko_obj(q, m, s, th_, D_, h_):
    mm, ss = q
    return ((mm - m) ** 2 + (ss - s) ** 2) / (2 * h_) + th_ / 2 * (mm**2 + ss**2) - D_ * math.log(ss)


r = minimize(jko_obj, [1.0, 1.0], args=(3, 2, 1, 1, 0.5), method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-14})
check("jko", abs(r.x[0] - 2) < 1e-6 and abs(r.x[1] - (2 + math.sqrt(7)) / 3) < 1e-6)
check("jko_num", abs((2 + math.sqrt(7)) / 3 - 1.549) < 5e-4 and abs(((2 + math.sqrt(7)) / 3) ** 2 - 2.398) < 5e-4)
check("jko_exact", abs(3 * math.exp(-0.5) - 1.820) < 5e-4 and abs(1 + 3 * math.exp(-1) - 2.104) < 5e-4)
# 増殖の例
rho = sp.exp(-x**2 / 2)
hh = x * sp.exp(-x**2)
g = sp.simplify(sp.diff(hh * rho, x) / rho)
check("growth_g", sp.simplify(g - sp.exp(-x**2) * (1 - 3 * x**2)) == 0)
check("growth_eq", sp.simplify(-sp.diff((-x + hh) * rho, x) + sp.diff(rho, x, 2) + g * rho) == 0)
g2 = x**2 - 1
check("enshu_A3", sp.simplify(-sp.diff(-2 * x * rho, x) + sp.diff(rho, x, 2) + g2 * rho) == 0)
# 乗法的な雑音
h_ = 1 + 3 * sp.exp(-x**2)
dphi = sp.diff(sp.log(h_), x) + x / h_
check("mult_deriv", sp.simplify(dphi - x * (1 - 6 * sp.exp(-x**2)) / h_) == 0)
phi = lambda y: math.log(1 + 3 * math.exp(-y * y)) + quad(lambda u: u / (1 + 3 * math.exp(-u * u)), 0, y)[0]
m = minimize_scalar(phi, bounds=(0.2, 3), method="bounded", options={"xatol": 1e-9})
check("mult_min", abs(m.x - math.sqrt(math.log(6))) < 1e-5 and abs(m.x - 1.339) < 5e-4)
check("log6", abs(math.log(6) - 1.7918) < 5e-5)
# 演習
y = sp.symbols("y", positive=True)
q = y * sp.exp(-y)
check("A1", sp.simplify(sp.diff(2 * y * q, y) / (2 * q) - (2 - y)) == 0)
A = np.array([[-1, -0.7 / 2], [0.7, -0.5]]); S = np.diag([1.0, 2.0])
check("A2", np.abs(A @ S + S @ A.T + 2 * np.eye(2)).max() < 1e-12)
S_, th_ = 1.0, math.log(2) / 2
v = lambda t: S_ + (5 - S_) * math.exp(-2 * th_ * t)
check("B1", abs(v(1) - 3) < 1e-12 and abs(v(2) - 2) < 1e-12 and abs(th_ - 0.347) < 5e-4)
dens = lambda t: 0.5 * (1 + t * t) ** -1.5
check("B2_norm", abs(quad(dens, -np.inf, np.inf)[0] - 1) < 1e-8)
check("B2_prob", abs(quad(dens, -1, 1)[0] - 1 / math.sqrt(2)) < 1e-10)
check("B2_flux", sp.simplify(-x * (1 + x**2) ** sp.Rational(-3, 2) - sp.diff((1 + x**2) * (1 + x**2) ** sp.Rational(-3, 2), x)) == 0)
for c, eps in ((1.0, 0.5), (0.3, 2.0)):
    F = lambda s: 2 * c * (0.5 - s) + 2 * eps * (s * math.log(s) + (0.5 - s) * math.log(0.5 - s))
    r = minimize_scalar(F, bounds=(1e-12, 0.5 - 1e-12), method="bounded", options={"xatol": 1e-12})
    check("B4", abs(r.x - math.exp(c / eps) / (2 * (1 + math.exp(c / eps)))) < 1e-6)
# OU の2時刻の比は θ について単調に減る
ratio = lambda t: (1 - math.exp(-2 * t * 2)) / (1 - math.exp(-2 * t * 1))
vals = [ratio(t) for t in np.linspace(0.01, 8, 800)]
check("ratio_monotone", all(a_ > b_ for a_, b_ in zip(vals, vals[1:])))

# 正規分布での射影、非等方の回転
for d in (2, 3):
    M0 = rng.standard_normal((d, d)); S = M0 @ M0.T + np.eye(d); B = rng.standard_normal((d, d))
    C = B @ S + S @ B.T
    Msym = solve_continuous_lyapunov(-S, -C)
    check("gauss_proj_sym", np.abs(Msym - Msym.T).max() < 1e-9 and np.abs(Msym @ S + S @ Msym - C).max() < 1e-9)
    Q = (B - Msym) @ S
    check("gauss_proj_antisym", np.abs(Q + Q.T).max() < 1e-9)
s1, s2, nu = 2.0, 0.5, 1.3
S = np.diag([s1, s2])
M = solve_continuous_lyapunov(-S, -(nu * G @ S + S @ (nu * G).T))
check("aniso", np.abs(M - nu * (s1 - s2) / (s1 + s2) * np.array([[0, 1], [1, 0]])).max() < 1e-12)
# 2時刻では nu が pi/Delta を法としてしか決まらない
D, dt, S0 = 0.5, 0.5, np.diag([2.0, 0.5])
Sig = lambda v: D * np.eye(2) + math.exp(-2 * dt) * expm(v * dt * G) @ (S0 - D * np.eye(2)) @ expm(v * dt * G).T
check("pi_alias", np.abs(Sig(1.3) - Sig(1.3 + math.pi / dt)).max() < 1e-12)
# 有限個の時刻の反例: v_t = 1 + sin(pi t)
from scipy.integrate import solve_ivp
al = lambda t: (math.pi * math.cos(math.pi * t) - 2) / (2 * (1 + math.sin(math.pi * t)))
sol = solve_ivp(lambda t, v: [2 * al(t) * v[0] + 2], (0, 1), [1.0], rtol=1e-11, atol=1e-13)
check("finite_times", abs(sol.y[0, -1] - 1) < 1e-8)
# logcosh の例: V の式
th_s, D_s = sp.symbols("theta D", positive=True)
Psi = th_s * sp.log(sp.cosh(x))
Vx = sp.diff(Psi, x, 2) / 2 - sp.diff(Psi, x) ** 2 / (4 * D_s)
check("logcosh_V", sp.simplify(Vx - (th_s / (2 * sp.cosh(x) ** 2) - th_s**2 * sp.tanh(x) ** 2 / (4 * D_s))) == 0)
# 増殖（時間依存）の例
r_ = sp.symbols("r"); t_ = sp.symbols("t")
rho_t = sp.exp(r_ * t_) * sp.exp(-x**2 / 2)
gt = r_ + sp.diff(hh, x) - x * hh
check("growth_time", sp.simplify(sp.diff(rho_t, t_) - (-sp.diff((-x + hh) * rho_t, x) + sp.diff(rho_t, x, 2) + gt * rho_t)) == 0)
# 密度の摂動
e_, k_ = sp.symbols("e k", positive=True)
check("illposed", sp.simplify(sp.diff(sp.log(1 + e_ * sp.sin(k_ * x)), x) - e_ * k_ * sp.cos(k_ * x) / (1 + e_ * sp.sin(k_ * x))) == 0)

# ストラトノビッチで読んだ場合
dphi_s = sp.diff(sp.log(h_), x) / 2 + x / h_
check("strat", sp.simplify(dphi_s - x * (1 - 3 * sp.exp(-x**2)) / h_) == 0)
x1, x2, c_ = sp.symbols("x1 x2 c")
U = (x1**2 - 1) ** 2 / 4 + x2**2 / 2
u1, u2 = -c_ * sp.diff(U, x2), c_ * sp.diff(U, x1)
check("stream", sp.simplify(sp.diff(u1 * sp.exp(-U), x1) + sp.diff(u2 * sp.exp(-U), x2)) == 0)

cir = 4 * y**2 * sp.exp(-2 * y)
check("cir_example", sp.simplify(sp.diff(y * cir, y) / (2 * cir) - (sp.Rational(3, 2) - y)) == 0)
check("cir_norm", sp.integrate(cir, (y, 0, sp.oo)) == 1)

dens9 = lambda y_: math.exp(y_**2) / (math.exp(y_**2) + 3) ** 1.5
check("mult_closed", sp.simplify(sp.diff(sp.log(h_ * sp.sqrt(sp.exp(x**2) + 3)), x) - dphi) == 0)
check("mult_ratio", abs(dens9(math.sqrt(math.log(6))) / dens9(0) - 16 / 9) < 1e-12)
ds = lambda y_: math.exp(y_**2 / 2) / (math.exp(y_**2) + 3)
check("strat_closed", sp.simplify(sp.diff(sp.log((sp.exp(x**2) + 3) * sp.exp(-x**2 / 2)), x) - dphi_s) == 0)
check("strat_ratio", abs(ds(math.sqrt(math.log(3))) / ds(0) - 2 / math.sqrt(3)) < 1e-12)
# 増殖がある場合の流れの式
bb = -x + hh
check("gflux", sp.simplify(sp.diff(bb * rho - sp.diff(rho, x), x) - g * rho) == 0)

# 有限次元の正規方程式（OU、D=θ=1、m2(0)=5）
m2 = lambda s_: 1 + 4 * math.exp(-2 * s_)
integ = sum(m2((k + 0.5) / 20000) for k in range(20000)) / 20000
check("normal_eq", abs((1 - (m2(1) - 5) / 2) / integ - 1) < 1e-6)
check("normal_trap", abs((1 - (m2(1) - 5) / 2) / ((5 + m2(1)) / 2) - 0.834) < 1e-3)

# 両端吸収のブラウン運動：生存者の密度と見かけのドリフト
pk = sp.pi / 2 * sp.sin(sp.pi * x)
check("killed_norm", sp.integrate(pk, (x, 0, 1)) == 1)
check("killed_drift", sp.simplify(sp.diff(pk, x) / (2 * pk) - sp.pi / 2 * sp.cot(sp.pi * x)) == 0)
check("killed_pde", sp.simplify(sp.diff(pk, x, 2) / 2 + sp.pi**2 / 2 * pk) == 0)
# 正規分布の射影の成分ごとの解
for d in (2, 4):
    M0 = rng.standard_normal((d, d)); S = M0 @ M0.T + np.eye(d); B = rng.standard_normal((d, d))
    C = B @ S + S @ B.T
    si, U_ = np.linalg.eigh(S)
    Me = U_ @ ((U_.T @ C @ U_) / (si[:, None] + si[None, :])) @ U_.T
    check("gauss_proj_diag", np.abs(Me @ S + S @ Me - C).max() < 1e-9)
# 非定常な初期分布の輸送：回転の量は平均の項だけ（正規分布をガウス・エルミートの格子で表す）
nodes, wts = np.polynomial.hermite_e.hermegauss(14)
wts = wts / wts.sum()
Z_ = np.array([(a_, b_) for a_ in nodes for b_ in nodes]); W_ = np.outer(wts, wts).ravel()
Dl, nu_ = 0.5, 2.0
m0_ = np.array([2.0, 0.0]); m1_ = math.exp(-Dl) * expm(nu_ * Dl * G) @ m0_
X_ = m0_ + math.sqrt(0.5) * Z_; Y_ = m1_ + math.sqrt(0.5) * Z_
for eps in (0.5, 2.0):
    Kc = np.exp(-((X_[:, None, :] - Y_[None, :, :]) ** 2).sum(-1) / eps)
    vv = np.ones(len(W_))
    for _ in range(3000):
        uu = W_ / (Kc @ vv); vv = W_ / (Kc.T @ uu)
    Pm = uu[:, None] * Kc * vv[None, :]
    rot = (Pm * (np.outer(X_[:, 0], Y_[:, 1]) - np.outer(X_[:, 1], Y_[:, 0]))).sum()
    check("ot_rot_mean", abs(rot - 4 * math.exp(-Dl) * math.sin(nu_ * Dl)) < 1e-6)
# 増殖率の取り違え
ph = lambda y_: math.exp(-y_**2 / 2) / math.sqrt(2 * math.pi)
for x0 in (-2.0, 0.5, 3.0):
    check("growth_shift", abs(quad(lambda y_: (y_**2 - 1) * ph(y_), -np.inf, x0)[0] / ph(x0) + x0) < 1e-6)

print("FAIL" if FAIL else "ALL PASS", FAIL)
sys.exit(1 if FAIL else 0)
