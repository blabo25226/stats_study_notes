"""第12章の本文と解答の数値・恒等式の検算。乱数は使わない。不一致なら非0で終わる。

別の方法でも同じ値が出ることを確かめる（明示式と数値積分・行列指数、記号計算と有限差分）。
"""
import numpy as np
import sympy as sp
from scipy.integrate import quad, solve_ivp
from scipy.linalg import expm, solve_banded, solve_continuous_lyapunov

n_ok = 0


def ok(cond, msg):
    global n_ok
    if not cond:
        raise SystemExit("NG: " + msg)
    n_ok += 1


# ---- 1. クラマース方程式：定常解と確率流（記号計算） ----
x, v = sp.symbols("x v", real=True)
m, g, th = sp.symbols("m gamma Theta", positive=True)
U = sp.Function("U")(x)
p = sp.exp(-(m * v**2 / 2 + U) / th)


def Lstar(q):
    return (-sp.diff(v * q, x) + sp.diff((g * v + U.diff(x)) / m * q, v)
            + g * th / m**2 * sp.diff(q, v, 2))


ok(sp.simplify(Lstar(p) / p) == 0, "L* pi = 0")
Jx = v * p
Jv = -(g * v + U.diff(x)) / m * p - g * th / m**2 * sp.diff(p, v)
ok(sp.simplify(Jv + U.diff(x) / m * p) == 0, "J_v = -U' pi/m")
ok(sp.simplify(sp.diff(Jx, x) + sp.diff(Jv, v)) == 0, "div J = 0")
# gamma(x), Theta 一定でも L* pi = 0
gx = sp.Function("g")(x)
ok(sp.simplify((-sp.diff(v * p, x) + sp.diff((gx * v + U.diff(x)) / m * p, v)
                + gx * th / m**2 * sp.diff(p, v, 2)) / p) == 0, "gamma(x) でも定常")


# ---- 2. 遷移密度の共分散 ----
def Sigma_quad(A, q, t):
    B = np.array([0.0, np.sqrt(q)])
    f = lambda s, i, j: (expm(s * A) @ B)[i] * (expm(s * A) @ B)[j]
    return np.array([[quad(f, 0, t, args=(i, j), epsabs=1e-13)[0] for j in range(2)] for i in range(2)])


def Sigma_free(gg, vth, t):
    u = np.exp(-gg * t)
    return np.array([[vth / gg**2 * (2 * gg * t - 3 + 4 * u - u * u), vth / gg * (1 - u)**2],
                     [vth / gg * (1 - u)**2, vth * (1 - u * u)]])


def cs(delta, t):
    if delta > 0:
        w = np.sqrt(delta)
        return np.cos(w * t), np.sin(w * t) / w
    if delta < 0:
        w = np.sqrt(-delta)
        return np.cosh(w * t), np.sinh(w * t) / w
    return 1.0, t


for gg, vth in [(0.7, 1.3), (3.0, 0.5)]:
    for t in [0.1, 1.0, 4.0]:
        A = np.array([[0, 1], [0, -gg]])
        ok(np.allclose(Sigma_free(gg, vth, t), Sigma_quad(A, 2 * gg * vth, t), rtol=1e-8), "自由粒子の共分散")
kap, mm, THETA = 2.0, 0.5, 1.5
for gam in [0.3, 2.0, 6.0]:          # 不足減衰・臨界(gam=2)・過減衰
    gg, w02, vth = gam / mm, kap / mm, THETA / mm
    A = np.array([[0, 1], [-w02, -gg]])
    delta = w02 - gg**2 / 4
    for t in [0.05, 0.7, 2.5]:
        c, s = cs(delta, t)
        E = np.exp(-gg * t / 2) * np.array([[c + gg * s / 2, s], [-w02 * s, c - gg * s / 2]])
        ok(np.allclose(E, expm(t * A), rtol=1e-9, atol=1e-12), "e^{tA} の明示式")
        e2 = np.exp(-gg * t)
        S = np.array([[THETA / kap * (1 - e2 * ((c + gg * s / 2)**2 + w02 * s * s)), vth * gg * e2 * s * s],
                      [vth * gg * e2 * s * s, vth * (1 - e2 * ((c - gg * s / 2)**2 + w02 * s * s))]])
        ok(np.allclose(S, Sigma_quad(A, 2 * gg * vth, t), rtol=1e-7, atol=1e-10), f"ばねの共分散 {gam} {t}")
    Sinf = solve_continuous_lyapunov(A, -np.diag([0, 2 * gg * vth]))
    ok(np.allclose(Sinf, np.diag([THETA / kap, THETA / mm])), "定常共分散")
ok(np.isclose(2.0 / 0.5, (2.0 / 0.5)) and np.isclose(kap / mm - (2.0 / mm)**2 / 4, 0), "gam=2 は臨界")

# 行列式の小時間：det = q^2 t^4/12 (1 - g t + O(t^2))
ts, gs, qs = sp.symbols("t g q", positive=True)
u = sp.exp(-gs * ts)
vth_s = qs / (2 * gs)
det = (vth_s / gs**2 * (2 * gs * ts - 3 + 4 * u - u * u)) * (vth_s * (1 - u * u)) - (vth_s / gs * (1 - u)**2)**2
ser = sp.series(det, ts, 0, 7).removeO()
ok(sp.simplify(ser.coeff(ts, 4) - qs**2 / 12) == 0, "t^4 の係数")
ok(sp.simplify(ser.coeff(ts, 5) + gs * qs**2 / 12) == 0, "t^5 の係数")
ok(all(sp.simplify(ser.coeff(ts, k)) == 0 for k in range(4)), "t^3 以下は0")
# 例題の数値 t=0.1, q=2, g=0：det=q^2 t^4/12、楕円型は det(a) t^2
ok(np.isclose(4 * 1e-4 / 12, 3.3333333e-5), "det の数値")
ok(np.isclose(np.sqrt(3) / (np.pi * 2 * 0.01), 27.566, atol=1e-3), "ピーク 27.6")
ok(np.isclose(1 / (2 * np.pi * np.sqrt(4 * 0.01)), 0.7958, atol=1e-4), "楕円型のピーク 0.80")
ok(np.isclose((1 / 2) / np.sqrt(1 / 3), np.sqrt(3) / 2), "相関 sqrt3/2")


# ---- 3. 括弧積 ----
def br(U_, V_, z):
    return (V_.jacobian(z) * U_ - U_.jacobian(z) * V_).applyfunc(sp.simplify)


y = sp.symbols("y", real=True)
sig = sp.symbols("sigma", positive=True)
z2 = sp.Matrix([x, v])
V0 = sp.Matrix([v, -(g * v + U.diff(x)) / m])
V1 = sp.Matrix([0, sig])
b1 = br(V1, V0, z2)
ok(sp.simplify(b1 - sp.Matrix([sig, -g * sig / m])) == sp.zeros(2, 1), "[V1,V0]")
ok(sp.simplify(sp.Matrix.hstack(V1, b1).det() + sig**2) == 0, "det = -sigma^2")
# 雑音を位置に入れた系
W0 = sp.Matrix([v, -(g * v + U.diff(x)) / m])
W1 = sp.Matrix([sig, 0])
ok(sp.simplify(br(W1, W0, z2) - sp.Matrix([0, -sig * U.diff(x, 2) / m])) == sp.zeros(2, 1), "位置の雑音の括弧積")
# 演習 B1: U=x^4/4, m=gamma=1
W0 = sp.Matrix([v, -v - x**3])
W1 = sp.Matrix([sig, 0])
c1 = br(W1, W0, z2)
c2 = br(c1, W1, z2)
c3 = br(c2, W1, z2)
ok(c1 == sp.Matrix([0, -3 * sig * x**2]), "B1 c1")
ok(c2 == sp.Matrix([0, 6 * sig**2 * x]), "B1 c2")
ok(c3 == sp.Matrix([0, -6 * sig**3]), "B1 c3")
# 演習 A3
z3 = sp.Matrix([x, v, y])
A0 = sp.Matrix([v, y - v, -y])
A1 = sp.Matrix([0, 0, 1])
d1 = br(A1, A0, z3)
d2 = br(d1, A0, z3)
ok(d1 == sp.Matrix([0, 1, -1]) and d2 == sp.Matrix([1, -2, 1]), "A3 の括弧積")
ok(sp.Matrix.hstack(A1, d1, d2).det() != 0, "A3 は3方向")

# ---- 4. マリアヴァン微分の下からの評価 y'' + g y' + k y = 0 ----
for gg, kk in [(2.0, 5.0), (0.5, 1.0), (0.0, 3.0)]:
    s0 = min(1 / (6 * gg) if gg else 10, np.sqrt(1 / (3 * kk)))
    ok(gg * s0 + kk * s0**2 / 2 <= 1 / 3 + 1e-12, "s0 の条件")
    for k_of_s in [lambda s: kk, lambda s: -kk, lambda s: kk * np.cos(40 * s)]:
        sol = solve_ivp(lambda s, z: [z[1], -gg * z[1] - k_of_s(s) * z[0]], (0, s0), [0, 1],
                        t_eval=np.linspace(0, s0, 50), rtol=1e-10, atol=1e-12)
        ok(np.all(sol.y[0] >= sol.t / 2 - 1e-12) and np.all(sol.y[1] <= 1.5), "y >= s/2")

# ---- 5. OU の最大値の定数 ----
ok((np.sqrt(2) + 4)**2 <= 30, "30")
ok(np.isclose((1 - np.exp(-2)) / (2 * (1 + np.exp(-1))**2), 0.231, atol=1e-3), "下界 0.231")
ok(np.isclose(quad(lambda s: s / 2 * np.exp(s * s / 4) * 2 * np.exp(-s * s / 2), 0, 30)[0] + 1, 3), "E e^{S^2/4} <= 3")
X = sp.symbols("X", positive=True)
phi = sp.exp(-X**2 / 2) / sp.sqrt(2 * sp.pi)
ok(sp.simplify(sp.diff(-phi * X / (1 + X**2), X) - phi + 2 * phi / (1 + X**2)**2) == 0, "ミルズの下界の微分")
# zeta の分散
ok(np.isclose(quad(lambda s: np.exp(-2 * (1.0 - s) / 0.3), 0, 1)[0], 0.15 * (1 - np.exp(-2 / 0.3))), "Var zeta")
# tau log(6T/tau) は (0,T] で増加、T での値 T log 6、30 log 6 <= 54
ok(30 * np.log(6) <= 54, "54")

# ---- 6. 位置に依存する摩擦：分解の恒等式（係数の照合） ----
e, Th, gam = sp.symbols("e Theta gam", positive=True)
k = sp.symbols("k", integer=True, positive=True)
drift = k * e**(k - 1) * (-(2 * gam / m) * (e - Th)) + sp.Rational(1, 2) * k * (k - 1) * e**(k - 2) * 8 * gam * Th * e / m
target = k / m * (-2 * gam * e**k + 2 * (2 * k - 1) * gam * Th * e**(k - 1))
ok(sp.simplify(sp.powsimp((drift - target) / e**(k - 2), force=True).expand()) == 0, "d e^k のドリフト")
# 極限の FP 方程式と流れ
G = sp.Function("G")(x)
T = sp.Function("T")(x)
P = sp.Function("P")(x)
bY = -U.diff(x) / G - T * G.diff(x) / G**2
aY = 2 * T / G
J = bY * P - sp.diff(aY * P, x) / 2
ok(sp.simplify(J + (U.diff(x) * P + sp.diff(T * P, x)) / G) == 0, "J = -(U'p+(Theta p)')/gamma")
D = th / G
ok(sp.simplify(bY.subs(T, th).doit() - (-U.diff(x) / G + D.diff(x))) == 0, "Theta 一定なら D'")
# ホットビーの公式の1次元
s2 = 2 * G * T
ok(sp.simplify(sp.diff(1 / G, x) * (s2 / (2 * G)) + T * G.diff(x) / G**2) == 0, "雑音誘起ドリフト")
# 多重尺度
n = sp.Function("n")(x)
w = sp.symbols("w", real=True)
gw = sp.exp(-w**2 / (2 * th))
L0 = lambda r: G * sp.diff(w * r + th * sp.diff(r, w), w)
L1 = lambda r: -w * sp.diff(r, x) + U.diff(x) * sp.diff(r, w)
rho1 = -(w * gw / G) * (n.diff(x) + U.diff(x) * n / th)
ok(sp.simplify(L0(rho1) + L1(n * gw)) == 0, "rho1")
# L1* rho1 の w 積分
integrand = sp.expand(sp.simplify(L1(rho1) / gw))
poly = sp.Poly(integrand, w)
moments = {0: 1, 1: 0, 2: th, 3: 0, 4: 3 * th**2}
mean = sum(c * moments[d[0]] for d, c in zip(poly.monoms(), poly.coeffs()))
want = sp.diff(th / G * (n.diff(x) + U.diff(x) * n / th), x)
ok(sp.simplify(mean - want) == 0, "可解条件")


# ---- 7. 反例の数値：D = 1 + tanh x / 2 ----
def mean_Y(N, L=12.0, dt=None, T=1.0):
    h = 2 * L / N
    xc = -L + h * (np.arange(N) + 0.5)
    Df = 1 + np.tanh(-L + h * np.arange(N + 1)) / 2
    Df[0] = Df[-1] = 0
    nt = int(round(T / (dt or h / 4)))
    dt = T / nt
    lower, upper = Df[1:-1] / h**2, Df[1:-1] / h**2
    main = -(Df[:-1] + Df[1:]) / h**2
    p = np.zeros(N)
    p[N // 2 - 1] = p[N // 2] = 0.5 / h

    def step(p, th_, d):
        rhs = p + (1 - th_) * d * main * p
        rhs[:-1] += (1 - th_) * d * upper * p[1:]
        rhs[1:] += (1 - th_) * d * lower * p[:-1]
        ab = np.zeros((3, N))
        ab[0, 1:] = -th_ * d * upper
        ab[1] = 1 - th_ * d * main
        ab[2, :-1] = -th_ * d * lower
        return solve_banded((1, 1), ab, rhs)

    for _ in range(4):
        p = step(p, 1.0, dt / 4)
    integral = dt * 0.5 * 1.0 * 1.0
    Dp = 0.5 / np.cosh(xc)**2
    prev = np.sum(Dp * p) * h
    for _ in range(nt - 1):
        p = step(p, 0.5, dt)
        cur = np.sum(Dp * p) * h
        integral += dt * (cur + prev) / 2
        prev = cur
    ok(abs(np.sum(p) * h - 1) < 1e-10, "質量")
    return np.sum(xc * p) * h, integral


e1, i1 = mean_Y(960)
e2, i2 = mean_Y(1920)
print(f"E Y_1 = {e2:.5f} (粗い格子 {e1:.5f}), int E D' = {i2:.5f}")
ok(abs(e1 - e2) < 2e-4, "格子の収束")
ok(abs(e2 - i2) < 2e-3, "E Y = int E D'(Y)")
ok(abs(e2 - 0.3220) < 5e-4, "本文の値 E Y_1")

w_B = lambda x_: np.exp(-np.sqrt(1 + x_**2))
gam_f = lambda x_: 1 / (1 + np.tanh(x_) / 2)
Z1 = quad(w_B, -60, 60)[0]
Zn = quad(lambda s: gam_f(s) * w_B(s), -60, 60)[0]
mn = quad(lambda s: s * gam_f(s) * w_B(s), -60, 60)[0] / Zn
pos = quad(lambda s: gam_f(s) * w_B(s), 0, 60)[0] / Zn
print(f"naive: mean={mn:.4f}, P(x>0)={pos:.4f}")
ok(abs(mn - (-0.5814)) < 5e-4, "naive の平均")
ok(abs(pos - 0.3302) < 5e-4, "naive の P(x>0)")

# ---- 8. 演習の式 ----
# B3: gamma = g0 (1+x^2)/(2+x^2) で素朴な式の定常密度の対数の2階微分
b = sp.symbols("beta", positive=True)
lg = -b * sp.sqrt(1 + x**2) + sp.log(1 + x**2) - sp.log(2 + x**2)
ok(sp.simplify(sp.diff(lg, x, 2).subs(x, 0) - (1 - b)) == 0, "B3 の2階微分")
D3 = th * (2 + x**2) / (1 + x**2)
ok(sp.simplify(D3.diff(x) + 2 * th * x / (1 + x**2)**2) == 0, "B3 の D'")
ok(np.isclose(quad(lambda s: 1 / (2 + np.cos(s)), 0, 2 * np.pi)[0], 2 * np.pi / np.sqrt(3)), "B4 の定数")
# C3: ばねの過減衰極限 Sigma_xx
for mm_ in [1e-3, 1e-4]:
    gam_, kap_, Th_, t = 2.0, 3.0, 1.0, 0.8
    A = np.array([[0, 1], [-kap_ / mm_, -gam_ / mm_]])
    Et = expm(t * A)
    Sinf = np.diag([Th_ / kap_, Th_ / mm_])
    Sxx = (Sinf - Et @ Sinf @ Et.T)[0, 0]
    ok(abs(Sxx - Th_ / kap_ * (1 - np.exp(-2 * kap_ * t / gam_))) < 20 * mm_, "C3 の極限")


# ---- 9. 追加の本文の値 ----
for r_, val in [(0.1, 0.048), (1, 0.368), (10, 0.900), (100, 0.990)]:
    ok(abs(1 - (1 - np.exp(-r_)) / r_ - val) < 6e-4, "見かけの拡散係数")
# 自由な粒子の平均二乗変位：分散の和が 2D(t-tau(1-e^{-t/tau}))
for gg_, vth_, t_ in [(2.0, 1.5, 0.3), (0.5, 1.0, 4.0)]:
    u_ = np.exp(-gg_ * t_)
    lhs = (1 - u_)**2 / gg_**2 * vth_ + Sigma_free(gg_, vth_, t_)[0, 0]
    ok(np.isclose(lhs, 2 * (vth_ / gg_) * (t_ - (1 - u_) / gg_)), "MSD")
ok(np.isclose(np.sqrt(2 * 2.2e-13 * 2.3e-7), 3.2e-10, rtol=0.02), "球の各時刻の誤差")
ok(np.isclose(np.sqrt(2 * 2.2e-13 * 2.3e-7 * np.log(1 / 2.3e-7)), 1.24e-9, rtol=0.01), "球の区間の目安（本文は有効2桁で1.2e-9）")
# ばねの定常状態の相関（例）：phi'(t) を常微分方程式の数値解と比べる
sol = solve_ivp(lambda s_, z: [z[1], -z[1] - z[0]], (0, 3.6), [1, 0], t_eval=np.linspace(0.1, 3.6, 30), rtol=1e-11, atol=1e-13)
ok(np.allclose(sol.y[1], -(2 / np.sqrt(3)) * np.exp(-sol.t / 2) * np.sin(np.sqrt(3) * sol.t / 2), atol=1e-8), "phi'")
s0 = np.sqrt(5 / 3) - 1
ok(np.isclose(s0, 0.291, atol=1e-3) and np.isclose(2 * s0**3 / 12, 0.0041, atol=1e-4), "s0 と下限")
ok(np.isclose(Sigma_free(1.0, 1.0, s0)[0, 0], 0.013, atol=1e-3), "s0 での分散")
ok(np.isclose(quad(w_B, -60, 60)[0], 1.2038, atol=1e-4), "図の規格化定数")
for eps_, val in [(0.01, 1.010), (0.1, 1.127), (0.25, 2.0)]:
    ok(abs((1 - np.sqrt(max(1 - 4 * eps_, 0))) / (2 * eps_) - val) < 6e-4, "固有値の比")
    root_ = max(np.roots([eps_, 1, 1]).real)
    ok(abs(-root_ - val) < 6e-4, "固有値の比（根の数値計算）")
# 3つの読み方の定常密度 p_alpha = D^(alpha-1) exp(-beta U) は確率流 0
x_, a_, be_ = sp.symbols("x a beta")
D_, U_ = sp.Function("D")(x_), sp.Function("U")(x_)
p_ = D_**(a_ - 1) * sp.exp(-be_ * U_)
J_ = (-be_ * D_ * U_.diff(x_) + a_ * D_.diff(x_)) * p_ - (D_ * p_).diff(x_)
ok(sp.simplify(J_ / p_) == 0, "p_alpha の確率流")
# B3：beta=1 では原点の 2 階微分が 0、x^4 の係数 beta/8-3/8 で極大
xb_, bb_ = sp.symbols("xb bb")
ell_ = -bb_ * sp.sqrt(1 + xb_**2) + sp.log(1 + xb_**2) - sp.log(2 + xb_**2)
ser_ = sp.expand(sp.series(ell_, xb_, 0, 6).removeO())
ok(sp.simplify(ser_.coeff(xb_, 2) - (1 - bb_) / 2) == 0, "B3 の 2 次の係数")
ok(sp.simplify(ser_.coeff(xb_, 4) - (bb_ / 8 - sp.Rational(3, 8))) == 0, "B3 の 4 次の係数")
# 各時刻の2乗平均の上界（式 eq:12-ptwise）：F=-kx で (X,V,Y) の2次モーメントを解く
for mm_, gam_, Th_, k_, v0_, xi_ in [(0.1, 1.0, 1.0, 2.0, 3.0, 0.0), (0.01, 2.0, 0.5, 1.0, 1.0, 0.7), (0.001, 1.0, 1.0, 2.0, 5.0, 0.0)]:
    T_, tau_, D_c = 1.0, mm_ / gam_, Th_ / gam_
    A = np.array([[0, 1, 0], [-k_ / mm_, -gam_ / mm_, 0], [0, 0, -k_ / gam_]])
    b = np.array([0, np.sqrt(2 * gam_ * Th_) / mm_, np.sqrt(2 * D_c)])
    z0 = np.array([xi_, v0_, xi_])
    sol = solve_ivp(lambda s_, p_: (A @ p_.reshape(3, 3) + p_.reshape(3, 3) @ A.T + np.outer(b, b)).ravel(),
                    (0, T_), np.outer(z0, z0).ravel(), method="Radau", t_eval=np.linspace(0, T_, 201), rtol=1e-9, atol=1e-12)
    P = sol.y.reshape(3, 3, -1)
    err = P[0, 0] - 2 * P[0, 2] + P[2, 2]
    MT = np.exp(2 * k_ * T_ / gam_) * (abs(xi_) + 9.4 * np.sqrt(2 * D_c * T_) + tau_ * abs(v0_))
    bound = 3 * np.exp(2 * k_ * T_ / gam_) * (tau_**2 * v0_**2 + (tau_ * k_ * MT / gam_)**2 + D_c * tau_)
    ok(sol.success and err.max() <= bound, "各時刻の上界")
# 自由な粒子で V0=c：E(X-Y)^2 = tau^2 c^2 (1-u)^2 + D tau (1-u^2), u=e^{-t/tau}
for tau_, c_, t_ in [(0.1, 3.0, 0.5), (0.01, 2.0, 0.02)]:
    u_, D_c = np.exp(-t_ / tau_), 0.8
    var_ = 2 * D_c * quad(lambda s_: np.exp(-2 * (t_ - s_) / tau_), 0, t_)[0]
    lhs = (tau_ * c_ * (1 - u_))**2 + var_
    ok(np.isclose(lhs, (tau_ * c_ * (1 - u_))**2 + D_c * tau_ * (1 - u_**2)) and lhs <= tau_**2 * c_**2 + 2 * D_c * tau_, "固定した初速の各時刻")
print(f"check_ch12: すべて一致（{n_ok} 項目）")
