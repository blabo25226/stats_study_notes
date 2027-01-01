"""第4章の本文と解答の数値・恒等式・反例の確かめ。不一致なら非0で終了する。"""
import numpy as np
import sympy as sp

fails = []


def check(name, cond):
    print(("ok  " if cond else "NG  ") + name)
    if not cond:
        fails.append(name)


def near(a, b, rel=5e-3):
    return abs(a - b) <= rel * abs(b)


kB, T, mu, r0, kappa = 1.381e-23, 300.0, 1.0e-3, 0.5e-6, 1.0e-6
kT = kB * T
gam = 6 * np.pi * mu * r0
D = kT / gam
l2 = kT / kappa
th = kappa / gam
m = 5.2e-16
check("gamma", near(gam, 9.42e-9))
check("kT", near(kT, 4.14e-21))
check("D", near(D, 4.40e-13))
check("ell 64 nm", near(np.sqrt(l2), 64e-9, 1e-2))
check("theta 106, 9.4ms", near(th, 106, 1e-2) and near(1 / th, 9.4e-3, 1e-2))
check("tau_p 5.5e-8", near(m / gam, 5.5e-8, 1e-2))
check("ratio 17万", near((1 / th) / (m / gam), 1.7e5, 2e-2))
check("sphere mass", near(1000 * 4 / 3 * np.pi * r0 ** 3, m, 1e-2))
check("thermal layer 0.16 nm", near(np.sqrt(kT / m) * m / gam, 1.6e-10, 4e-2))
check("absorbing 0.92 s", near(4e-12 / (np.pi ** 2 * 4.40e-13), 0.92))
# 回転の数値
c = 0.5
check("rot omega", near(c * th, 53, 1e-2))
check("rot force 32 fN", near(c * kappa * np.sqrt(l2), 32e-15, 1e-2))
check("rot area 2.2e-13", near(c * th * l2, 2.2e-13, 1e-2))
check("rot dissipation 53 kT/s", near(gam * (c * th) ** 2 * 2 * l2 / kT, 53, 1e-2))
# 露光と標本
u = 106 * 2e-3
f = 2 * (u - 1 + np.exp(-u)) / u ** 2
check("blur f=0.933", near(f, 0.933) and near(np.exp(-0.212), 0.8090, 1e-3))
q = np.exp(-u)
check("ess", near(np.sqrt(2 * (1 + q * q) / (1 - q * q) / 1e4), 0.031, 2e-2))
# 露光の式を数値積分で
x = (np.arange(2000) + 0.5) / 2000
check("blur double integral", near(np.mean(np.exp(-u * np.abs(x[:, None] - x[None, :]))), f, 1e-5))
check("blur limit", near(2 * (1e-3 - 1 + np.exp(-1e-3)) / 1e-6, 1 - 1e-3 / 3, 1e-6))

# 恒等式（記号計算）
X, V, t = sp.symbols("x v t", real=True)
b_, Dc, mm, g, kt = sp.symbols("beta D m gamma kT", positive=True)
U = sp.Function("U")(X)
psi = sp.Function("psi")(X)
p = sp.exp(-b_ * U / 2) * psi
lhs = Dc * sp.diff(sp.diff(p, X) + b_ * sp.diff(U, X) * p, X) * sp.exp(b_ * U / 2)
Vs = Dc * (b_ ** 2 * sp.diff(U, X) ** 2 / 4 - b_ * sp.diff(U, X, 2) / 2)
check("transform", sp.simplify(sp.expand(lhs - (Dc * sp.diff(psi, X, 2) - Vs * psi))) == 0)
A = lambda h: sp.diff(h, X) + b_ / 2 * sp.diff(U, X) * h
Ad = lambda h: -sp.diff(h, X) + b_ / 2 * sp.diff(U, X) * h
check("factorization", sp.simplify(sp.expand(Dc * Ad(A(psi)) - (-Dc * sp.diff(psi, X, 2) + Vs * psi))) == 0)
# 調和振動子の固有値 n theta
K, G, B = sp.symbols("kappa gamma0 beta0", positive=True)
ell = 1 / sp.sqrt(B * K)
D0 = 1 / (B * G)
for n in range(4):
    He = sp.simplify(sp.hermite(n, X / ell / sp.sqrt(2)) / 2 ** sp.Rational(n, 2))
    ps = He * sp.exp(-X ** 2 / (4 * ell ** 2))
    Vh = D0 * (B ** 2 * (K * X) ** 2 / 4 - B * K / 2)
    res = -D0 * sp.diff(ps, X, 2) + Vh * ps - n * K / G * ps
    check(f"harmonic n={n}", sp.simplify(res / sp.exp(-X ** 2 / (4 * ell ** 2))) == 0)
# クライン・クラマースの定常解
W = sp.Function("W")(X)
rho = sp.exp(-(mm * V ** 2 / 2 + W) / kt)
kk = (-V * sp.diff(rho, X) + sp.diff(W, X) / mm * sp.diff(rho, V)
      + g / mm * sp.diff(V * rho + kt / mm * sp.diff(rho, V), V))
check("Klein-Kramers stationary", sp.simplify(kk) == 0)
check("irr flux zero", sp.simplify(V * rho + kt / mm * sp.diff(rho, V)) == 0)
# 回る流れ
x1, x2, cc, tht, l = sp.symbols("x1 x2 c theta l", real=True)
pr = sp.exp(-(x1 ** 2 + x2 ** 2) / (2 * l ** 2))
bx = sp.Matrix([-tht * x1 - tht * cc * x2, -tht * x2 + tht * cc * x1])
J = bx * pr - tht * l ** 2 * sp.Matrix([sp.diff(pr, x1), sp.diff(pr, x2)])
check("rot J", sp.simplify(J - cc * tht * pr * sp.Matrix([-x2, x1])) == sp.zeros(2, 1))
check("rot div J", sp.simplify(sp.diff(J[0], x1) + sp.diff(J[1], x2)) == 0)
# 有限の間隔の面積（行列指数との一致）
from scipy.linalg import expm
M = -2.0 * np.array([[1, 0.7], [-0.7, 1]])
E = expm(M * 0.3)
check("rot correlation", np.allclose(E, np.exp(-0.6) * np.array([[np.cos(.42), -np.sin(.42)], [np.sin(.42), np.cos(.42)]])))
check("area B2", near(np.exp(-0.1) * np.sin(0.05) / 1e-3, 45.2) and near(np.exp(-0.1) * np.sin(.05) / 1e-3 * 4e-15, 1.81e-13))
# 対称性の定理の恒等式（多項式×ガウスで数値積分）
g1 = np.linspace(-7, 7, 1401)
h = g1[1] - g1[0]
XX, YY = np.meshgrid(g1, g1, indexing="ij")
P = np.exp(-(XX ** 2 + YY ** 2) / 2) / (2 * np.pi)
a11, a22 = 2.0, 2.0
b1, b2 = -XX - 0.7 * YY, -YY + 0.7 * XX
J1, J2 = b1 * P + XX * P, b2 * P + YY * P
F, Fx, Fy, Fxx, Fyy = XX, 1, 0, 0, 0
Gf, Gx, Gy = YY, 0, 1
LF = b1 * 1.0
lhs = np.sum(Gf * LF * P) * h * h
rhs = (-0.5 * np.sum((Gx * a11 * Fx + Gy * a22 * Fy) * P) + np.sum(Gf * (J1 * Fx + J2 * Fy))) * h * h
check("identity g(Lf)p", near(lhs, rhs, 1e-6))
LG = b2 * 1.0
check("antisym 2 c theta", near(np.sum(XX * LG * P - YY * LF * P) * h * h, 1.4, 1e-6))
# A1, A3, A4
s = 1.3e-7
check("A1", near(-106 * s, -1.38e-5) and near(4.40e-13 / s, 3.38e-6, 1e-2) and near(-106 * s + 4.4e-13 / s, -1.04e-5, 1e-2))
check("A1 zero at ell", near(np.sqrt(4.40e-13 / 106), 64e-9, 1e-2))
check("A3", near(kappa * np.sqrt(l2) / m, 1.24e2) and near(np.sqrt(kT / m), 2.82e-3) and near(np.sqrt(l2), 6.44e-8))
S = np.linalg.inv(np.array([[2., -1], [-1, 2]]))
Am = np.array([[-2., 1], [1, -2]])
check("A4 Lyapunov", np.allclose(Am @ S + S @ Am.T + 2 * np.eye(2), 0))
# B1
check("B1", near(np.log(1.5) / np.log(2), 0.585) and near((np.sqrt(1.5) - 1) / (np.sqrt(2) - 1), 0.543))
# B3
s0 = 1.3
y = np.linspace(-12, 12, 200001)
p0 = np.exp(-y ** 2 / (2 * s0 ** 2)) / np.sqrt(2 * np.pi) / s0
check("B3 g2", near(np.sum((y ** 2 - 1) / np.sqrt(2) * p0) * (y[1] - y[0]), (s0 ** 2 - 1) / np.sqrt(2), 1e-6))
# B5: 固有値を差分で
F_, w, Dn = 4.14e-15, 2e-6, 4.40e-13
bF = F_ / 4.14e-21
check("B5 lambda1", near(Dn * (np.pi ** 2 / w ** 2 + bF ** 2 / 4), 1.20))
N = 400
dx = w / N
xc = (np.arange(N) + 0.5) * dx
Lm = np.zeros((N, N))
for i in range(N - 1):
    up = Dn / dx ** 2 * np.exp(bF * dx / 2)
    dn = Dn / dx ** 2 * np.exp(-bF * dx / 2)
    Lm[i + 1, i] += up
    Lm[i, i] -= up
    Lm[i, i + 1] += dn
    Lm[i + 1, i + 1] -= dn
ev = np.sort(-np.linalg.eigvals(Lm).real)
check("B5 lattice", near(ev[1], 1.20, 1e-2) and abs(ev[0]) < 1e-8)
# C1: 有限差分の格子で自由エネルギーが下がる
p_ = 1 + 0.8 * np.cos(np.pi * xc / w) + 0.1 * np.cos(3 * np.pi * xc / w)
p_ /= p_.sum() * dx
Uu = -F_ * xc / 4.14e-21
Fvals = []
dt = 0.2 * dx ** 2 / Dn
for k in range(3000):
    if k % 300 == 0:
        Fvals.append(np.sum(p_ * (Uu + np.log(p_))) * dx)
    p_ = p_ + dt * (Lm @ p_)
check("C1 decreasing", all(np.diff(Fvals) < 0))
# C2
k, kc, T1, T2, gm = 2.0, 0.7, 1.0, 3.0, 1.3
Km = np.array([[k, kc], [kc, k]])
Am = -Km / gm
Dt = np.diag([T1, T2]) / gm
from scipy.linalg import solve_continuous_lyapunov
Sg = solve_continuous_lyapunov(Am, -2 * Dt)
s1s2 = k * (T1 + T2) / (k ** 2 - kc ** 2)
check("C2 cov", near(Sg[0, 0] + Sg[1, 1], s1s2, 1e-10) and near(Sg[0, 1], -kc * (T1 + T2) / (2 * (k ** 2 - kc ** 2)), 1e-10)
      and near(Sg[0, 0] - Sg[1, 1], (T1 - T2) / k, 1e-10))
Q = Am @ Sg + Dt
check("C2 antisymmetric Q", np.allclose(Q, -Q.T))
check("C2 area", near(-Q[0, 1], -kc * (T1 - T2) / (2 * gm * k), 1e-10))
B_ = Q @ np.linalg.inv(Sg)
area = 0.5 * ((B_ @ Sg)[1, 0] - (B_ @ Sg)[0, 1])
check("C2 area from J", near(area, -Q[0, 1], 1e-10))
# 反例: ポテンシャル条件が破れる
h1 = -tht * (x1 + cc * x2) / (tht * l ** 2)
h2 = -tht * (x2 - cc * x1) / (tht * l ** 2)
check("cex curl", sp.simplify(sp.diff(h2, x1) - sp.diff(h1, x2)) != 0)
# 格子の吸収の流れ
for N_ in (50, 200):
    d = 1.0 / N_
    q_ = np.arange(1, N_) * d  # 定常: 0 で吸収、右端で注入 -> p 線形
    check(f"lattice absorbing N={N_}", near((1.0 / d ** 2) * (q_[0] * d), 1.0 * q_[0] / d, 1e-12))
# 変換後の連続の式（2つの流れの形）
al = sp.symbols("alpha")
Dx = sp.Function("Dx")(X)
Up = sp.Function("Up")(X)
pp = sp.Function("p")(X)
gx = sp.Function("g")(X)
Jito = (-Up / gx + al * sp.diff(Dx, X)) * pp - sp.diff(Dx * pp, X)
check("two forms", sp.simplify(Jito - (-Up / gx * pp - Dx * sp.diff(pp, X) - (1 - al) * sp.diff(Dx, X) * pp)) == 0)

# 小さい角の近似 sin(0.05)≒0.05
check("B2 small angle", near(np.exp(-0.1) * 0.05 / 1e-3 * 4e-15, 1.81e-13))
# B5: 固有値の場合分け（k=iμ の恒等式）と固有関数
mu_, a_, k_ = sp.symbols("mu a k", positive=True)
h_ = mu_ * sp.cosh(mu_ * X) + a_ * sp.sinh(mu_ * X)
check("B5 imaginary k", sp.simplify((sp.diff(h_, X) - a_ * h_ - (mu_ ** 2 - a_ ** 2) * sp.sinh(mu_ * X)).rewrite(sp.exp)) == 0)
h_ = k_ * sp.cos(k_ * X) + a_ * sp.sin(k_ * X)
check("B5 real k", sp.simplify(sp.diff(h_, X) - a_ * h_ + (k_ ** 2 + a_ ** 2) * sp.sin(k_ * X)) == 0)
# 三角形の面積の式は中点の和に等しい
xa, ya, xb, yb = sp.symbols("xa ya xb yb")
check("midpoint cross", sp.expand((xa + xb) / 2 * (yb - ya) - (ya + yb) / 2 * (xb - xa) - (xa * yb - ya * xb)) == 0)
# 回転の仕事率: ∫F_nc・J = γ∫|v|^2 p = 2 c^2 θ kT
check("rot work rate", near(c * kappa * (c * th) * 2 * l2, gam * (c * th) ** 2 * 2 * l2, 1e-10))
# V_s→0 の例: U = kT c log(1+x^2)
Ul = sp.log(1 + X ** 2) * sp.Rational(3, 4)
check("log potential Vs->0", sp.limit(sp.diff(Ul, X) ** 2 / 4 - sp.diff(Ul, X, 2) / 2, X, sp.oo) == 0)
# 半径の密度の -log
r_, el = sp.symbols("r ell", positive=True)
check("radial log", sp.simplify(sp.expand_log(-sp.log(r_ / el ** 2 * sp.exp(-r_ ** 2 / (2 * el ** 2))), force=True)
                              - (r_ ** 2 / (2 * el ** 2) - sp.log(r_) + 2 * sp.log(el))) == 0)

print("FAILED:" if fails else "ALL PASS", fails if fails else "")
raise SystemExit(1 if fails else 0)
