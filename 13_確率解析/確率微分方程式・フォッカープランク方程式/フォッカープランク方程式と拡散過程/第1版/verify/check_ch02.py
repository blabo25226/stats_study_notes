"""第2章の数値・反例・恒等式の検算（乱数は固定シード）。不一致があれば assert で非0終了する。

本文の式をそのまま写して微分するのではなく、差分、数値積分、差分法の解など別の方法で同じ値を確かめる。
許容誤差は本文の表示桁に合わせる。
"""
import numpy as np
import scipy.sparse as sp
import sympy as sy
from scipy.integrate import quad
from scipy.sparse.linalg import splu, spsolve
from scipy.stats import norm

rng = np.random.default_rng(20261226)


def ok(cond, name):
    assert cond, name
    print("ok", name)


# ---- 非発散形 (eq:02-nondiv) と演習 A2: 部分積分の恒等式 ∫(Lf)p = ∫f L*p を数値積分で ----
a = lambda x: 2 + np.sin(x)
b = np.cos
p = lambda x: np.exp(-(x - 0.3) ** 2)
dp = lambda x: -2 * (x - 0.3) * p(x)
d2p = lambda x: (4 * (x - 0.3) ** 2 - 2) * p(x)
f = lambda x: np.exp(-(x + 0.5) ** 2 / 0.8)
df = lambda x: -2 * (x + 0.5) / 0.8 * f(x)
d2f = lambda x: ((2 * (x + 0.5) / 0.8) ** 2 - 2 / 0.8) * f(x)
lhs = quad(lambda x: (b(x) * df(x) + 0.5 * a(x) * d2f(x)) * p(x), -12, 12)[0]
rhs = quad(lambda x: f(x) * (0.5 * a(x) * d2p(x) + 0.5 * np.sin(x) * p(x)), -12, 12)[0]
ok(abs(lhs - rhs) < 1e-8, "A2: L*p = a p''/2 + sin(x) p/2")

# ---- cex:02-neg ----
h = 1e-4
u = lambda t, x: np.exp(t) * np.cos(x) - 1
for t, x in rng.uniform([0.2, -3], [2, 3], (20, 2)):
    ut = (u(t + h, x) - u(t - h, x)) / (2 * h)
    uxx = (u(t, x + h) - 2 * u(t, x) + u(t, x - h)) / h**2
    assert abs(ut + uxx) < 1e-5
ok(u(1, 0) > 0 and np.all(u(0, np.linspace(-9, 9, 99)) <= 0), "cex neg: u_t=-u_xx, u(0)<=0, u(1,0)>0")

# ---- cex:02-transport ----
def ut_(t, x):
    s = t - 1 / (2 * x**2)
    return np.exp(-1 / s) if s > 0 else 0.0


for t, x in rng.uniform([0.5, 0.6], [3, 3], (50, 2)):
    for xx in (x, -x):
        dt = (ut_(t + h, xx) - ut_(t - h, xx)) / (2 * h)
        dx = (ut_(t, xx + h) - ut_(t, xx - h)) / (2 * h)
        assert abs(dt - xx**3 * dx) < 1e-5
ok(ut_(2.0, 1.0) > 0, "cex transport: u_t = x^3 u_x, nonzero")

# ---- thm:02-gauss と C2: 比較関数 Psi の不等式を差分で ----
def check_barrier(growth, trials=300, d=3):
    worst = np.inf
    for _ in range(trials):
        Lam, B, k = rng.uniform(0.2, 2), rng.uniform(0.0, 2), rng.uniform(0.1, 1.5)
        gamma = 2 * k * Lam + 1 + (2 * B if growth else 0)
        mu = k * B**2 + 2 * k * d * Lam
        t = rng.uniform(0.01, 0.99) / (2 * gamma)
        x = rng.normal(0, 1.0, d)
        Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
        A = Q @ np.diag(rng.uniform(0, Lam, d)) @ Q.T
        bv = rng.normal(size=d)
        bv *= B * (1 + (np.linalg.norm(x) if growth else 0)) / np.linalg.norm(bv)
        # 一番きつい向き: b が x と同じ向き
        if rng.random() < 0.5:
            bv = x / np.linalg.norm(x) * np.linalg.norm(bv)
        logP = lambda tt, y: mu * tt + k * y @ y / (1 - gamma * tt)
        e = 1e-4
        dt = (logP(t + e * t, x) - logP(t - e * t, x)) / (2 * e * t)
        I = np.eye(d) * e
        g = np.array([(logP(t, x + I[i]) - logP(t, x - I[i])) / (2 * e) for i in range(d)])
        H = np.array([[(logP(t, x + I[i] + I[j]) - logP(t, x + I[i] - I[j]) - logP(t, x - I[i] + I[j])
                        + logP(t, x - I[i] - I[j])) / (4 * e * e) for j in range(d)] for i in range(d)])
        LPsi = bv @ g + 0.5 * np.trace(A @ (H + np.outer(g, g)))
        worst = min(worst, (dt - LPsi) / (1 + abs(dt)))
    return worst


ok(check_barrier(False) > -1e-4, "Gaussian barrier: dPsi/dt >= L Psi (bounded b)")
ok(check_barrier(True) > -1e-4, "Gaussian barrier: dPsi/dt >= L Psi (linear growth b)")

# ---- cex:02-cubic: 弱形式を数値積分で ----
def bump(x, c=0.7, r=0.6):
    z = (x - c) / r
    return np.exp(-1 / (1 - z * z)) if abs(z) < 1 else 0.0


def dbump(x, c=0.7, r=0.6):
    z = (x - c) / r
    return bump(x, c, r) * (-2 * z / (1 - z * z) ** 2) / r if abs(z) < 1 else 0.0


for t in (0.4, 1.0, 3.0):
    xs = lambda s: 1 / np.sqrt(2 * s)
    s1, s2 = 1 / (2 * 1.3**2), 1 / (2 * 0.1**2)  # bump の台を通る時刻
    val = quad(lambda s: -xs(s) ** 3 * dbump(xs(s)), min(s1, t), min(s2, t), limit=200)[0]
    assert abs(val - bump(xs(t))) < 1e-7
ok(True, "cex cubic: delta_{1/sqrt(2t)} solves weak form with zero initial measure")

# ---- reidai:02-kramers の交換子 ----
q, v, t_, g_, be = sy.symbols("q v t gamma beta", positive=True)
U = sy.Function("U")
F = sy.Function("F")(t_, q, v)
X1 = lambda G: sy.sqrt(g_ / be) * sy.diff(G, v)
X0 = lambda G: -sy.diff(G, t_) - v * sy.diff(G, q) + (sy.diff(U(q), q) + g_ * v) * sy.diff(G, v)
comm = sy.expand(X1(X0(F)) - X0(X1(F)))
ok(sy.simplify(comm - sy.sqrt(g_ / be) * (-sy.diff(F, q) + g_ * sy.diff(F, v))) == 0, "Kramers commutator")
P = sy.Function("p")(t_, q, v)
Lstar = -sy.diff(v * P, q) + sy.diff((sy.diff(U(q), q) + g_ * v) * P, v) + g_ / be * sy.diff(P, v, 2)
ok(sy.simplify(Lstar - sy.diff(P, t_) - (X1(X1(P)) + X0(P) + g_ * P)) == 0, "Kramers L* - d_t = X1^2 + X0 + gamma")

# ---- hodai:02-param と演習 B3 ----
a_ = lambda x: 1.5 + 0.4 * np.sin(x)
lam, K = 1.1, 0.4
for t in (1e-3, 0.05, 1.0, 4.0):
    for y in (0.0, 1.2, 3.0, -2.0):
        va = a_(y) * t
        R = lambda x: 0.5 * (a_(x) - a_(y)) * ((x - y) ** 2 / va**2 - 1 / va) * norm.pdf(x, y, np.sqrt(va))
        I = quad(lambda x: abs(R(x)), y - 12 * np.sqrt(va), y + 12 * np.sqrt(va), limit=400,
                 points=[y - np.sqrt(va), y, y + np.sqrt(va)])[0]
        assert I <= 1.5 * K * np.sqrt(2 / (np.pi * lam * t)) * (1 + 1e-9), (t, y, I)
        # R を Z の差分で作り直す
        Z = lambda s, x: norm.pdf(x, y, np.sqrt(a_(y) * s))
        x = y + 0.7 * np.sqrt(va)
        e, et = 1e-3 * np.sqrt(va), 1e-5 * t
        R2 = 0.5 * a_(x) * (Z(t, x + e) - 2 * Z(t, x) + Z(t, x - e)) / e**2 - (Z(t + et, x) - Z(t - et, x)) / (2 * et)
        assert abs(R2 - R(x)) <= 1e-4 * (abs(R(x)) + 1 / va**0.5), (t, y)
ok(True, "parametrix remainder formula and bound")

# ---- OU: p(t,x,x)->0、定数ドリフトの上からの評価 ----
vt = (1 - np.exp(-2.0)) / 2
ok(norm.pdf(10, 10 * np.exp(-1), np.sqrt(vt)) < 1e-10, "OU p(1,10,10) tiny")
z = np.linspace(-30, 30, 2001)
for t in (0.1, 1.0, 3.0):
    for bb in (-2.0, 0.5):
        assert np.all(norm.logpdf(z, bb * t, np.sqrt(t)) <= bb**2 * t / 2 - z**2 / (4 * t) - 0.5 * np.log(2 * np.pi * t) + 1e-9)
ok(True, "constant drift Gaussian upper bound")

# ---- x^3: 爆発時刻の平均（2通り）と上限 ----
r = lambda y: quad(lambda z: np.exp((y**4 - z**4) / 2), y, np.inf, epsabs=1e-13)[0]
E1 = 2 * (quad(r, 0, 6, limit=200)[0] + quad(lambda y: 1 / (2 * y**3), 6, np.inf)[0])


def mean_exit(R, n):
    dx = 2 * R / n
    x = -R + dx * np.arange(1, n)
    A = sp.diags([(0.5 / dx**2 - x**3 / (2 * dx))[1:], -np.ones(n - 1) / dx**2,
                  (0.5 / dx**2 + x**3 / (2 * dx))[:-1]], [-1, 0, 1], format="csc")
    return float(np.interp(0, x, spsolve(A, -np.ones(n - 1))))


E2 = mean_exit(6.0, 48000) + 1 / (2 * 6.0**2)  # R から先の時間の主要項 1/(2R^2)
print("E0 zeta: formula", E1, "BVP", E2)
ok(abs(E1 - E2) < 2e-3, "E0 zeta two methods")
ok(1.64 <= E1 < 1.65, "E0 zeta = 1.64...")
c0 = quad(lambda y: np.exp(-y**4 / 2), 0, np.inf)[0]
ok(c0 <= 1.3033 and quad(lambda y: np.exp(y**4 / 2), 0, 1)[0] <= 1.6487, "hand bounds c0, int")
ok(abs(2 * (1.3033 * 1.6487 + 0.25) - 4.80) < 0.005 and E1 <= 4.80, "upper bound 4.80")
ok(all(r(y) <= 1 / (2 * y**3) for y in (1, 1.5, 2, 3)), "r(y) <= 1/(2y^3)")


def survival(R, T=4.0, dx=0.01, dt=0.002, b3=lambda x: x**3, m=None):
    n = int(round(2 * R / dx)) - 1
    x = -R + dx * np.arange(1, n + 1)
    A = sp.diags([(0.5 / dx**2 - b3(x) / (2 * dx))[1:], -np.ones(n) / dx**2,
                  (0.5 / dx**2 + b3(x) / (2 * dx))[:-1]], [-1, 0, 1], format="csc")
    I = sp.identity(n, format="csc")
    lu = splu((I - 0.5 * dt * A).tocsc())
    B = (I + 0.5 * dt * A).tocsr()
    w = np.ones(n) if m is None else (np.abs(x) < m).astype(float)
    i0 = int(np.argmin(np.abs(x)))
    out = {}
    for k in range(1, int(round(T / dt)) + 1):
        w = lu.solve(B @ w)
        for tt in (0.5, 1.0, 2.0, 4.0):
            if k == int(round(tt / dt)):
                out[tt] = w[i0]
    return out


S3, S4, S5 = survival(3.0), survival(4.0), survival(5.0)
ok(all(S3[t] < S4[t] < S5[t] for t in S3), "u_n increasing in n")
for t, val in zip((0.5, 1, 2, 4), (0.9700, 0.6781, 0.2609, 0.0377)):
    assert abs(S5[t] - val) < 1e-3, (t, S5[t])
    assert S5[t] <= E1 / t
ok(True, "S(t) table reference and S<=E/t")

# ---- thm:02-nonexp の下からの評価 (b = x - x^3, V=1+x^2, lambda=2) ----
for n, m in ((5.0, 3.0), (6.0, 4.0)):
    s = survival(n, T=0.5, b3=lambda x: x - x**3, m=m, dx=0.01, dt=0.001)
    assert s[0.5] >= 1 - np.exp(1.0) * 1 * (1 / (1 + m**2) + 1 / (1 + n**2)) - 1e-6
ok(True, "nonexplosion lower bound")
x = np.linspace(-20, 20, 4001)
ok(np.all((x - x**3) * 2 * x + 1 <= 2 * (1 + x**2)), "A1: LV <= 2V")
ok(np.all(2 * x * np.sin(x) + (2 + np.cos(x)) ** 2 <= 10 * (1 + x**2)), "reidai which (2)")

# ---- prop:02-bc ----
def pN(t, x, M=4000):
    m = np.arange(1, M + 1)[:, None]
    return 1 - 2 * np.sum(np.exp(-2 * m**2 * np.pi**2 * t) / (4 * m**2 - 1) * np.cos(2 * m * np.pi * x), axis=0)


def neumann_fd(T=0.1, n=400, dt=1e-4):
    dx = 1 / n
    x = dx * (np.arange(n) + 0.5)
    main = -2 * np.ones(n)
    main[0] = main[-1] = -1
    A = 0.5 / dx**2 * sp.diags([np.ones(n - 1), main, np.ones(n - 1)], [-1, 0, 1], format="csc")
    I = sp.identity(n, format="csc")
    lu = splu((I - 0.5 * dt * A).tocsc())
    B = (I + 0.5 * dt * A).tocsr()
    w = np.pi / 2 * np.sin(np.pi * x)
    for _ in range(int(round(T / dt))):
        w = lu.solve(B @ w)
    return x, w


xg, w = neumann_fd()
ok(np.max(np.abs(w - pN(0.1, xg))) < 1e-3, "p_N series = Neumann finite difference")
ok(abs(pN(0.1, xg).mean() - 1) < 1e-4, "p_N mass 1")
ok(abs(np.pi / 2 * np.exp(-np.pi**2 * 0.05) - 0.9590) < 5e-5, "fig amplitude p_D")
ok(abs(2 / 3 * np.exp(-2 * np.pi**2 * 0.1) - 0.09261) < 5e-6, "fig amplitude p_N m=1")
ok(abs(2 / 15 * np.exp(-8 * np.pi**2 * 0.1) - 0.00005) < 5e-6, "fig amplitude p_N m=2")
ok(np.max(np.abs(pN(0.0, xg, M=20000) - np.pi / 2 * np.sin(np.pi * xg))) < 1e-4, "p_N(0) = p0")

# ---- 演習 B1, B2 ----
q_ = lambda y: np.exp(-y * y) / np.sqrt(np.pi)
ok(abs(quad(lambda y: (-y * df(y) + 0.5 * d2f(y)) * q_(y), -12, 12)[0]) < 1e-9, "B1: int Lf dpi = 0")
pt = lambda z: np.exp(-z * z / 2) / np.sqrt(2 * np.pi)
mD = quad(lambda y: pt(y - 1) - pt(y + 1), 0, np.inf)[0]
mN = quad(lambda y: pt(y - 1) + pt(y + 1), 0, np.inf)[0]
ok(abs(mD - 0.6826) < 1e-4 and abs(mN - 1) < 1e-9, "B2 masses")

# ---- 演習 C1 ----
for dlt in (0.5, 1.0, 2.0):
    c = 2 / (dlt + 2)
    rr = lambda y: quad(lambda z: np.exp(-c * (z ** (dlt + 2) - y ** (dlt + 2))), y, np.inf)[0]
    assert all(rr(y) <= 0.5 * y ** (-(dlt + 1)) * (1 + 1e-9) for y in (1, 1.5, 2, 4))
ok(True, "C1: r(y) <= y^-(delta+1)/2")
# ---- reidai:02-uniform ----
for y, val in ((0.0, 0.500), (0.5, 0.988), (1.2, 0.159)):
    q = quad(lambda x: norm.pdf(y - x, 0, 0.2), 0, 1, points=[min(max(y, 0), 1)])[0]
    ok(abs(q - val) < 6e-4, f"uniform smoothing y={y}")
# ---- S(t) = P(t<zeta) と P(t<tau_5) の差: 端を R=7, 10 に広げ、差が 1/R^2 に比例するとして外挿 ----
S7 = survival(7.0, dx=0.004, dt=0.001)
S10 = survival(10.0, dx=0.002, dt=0.001)
for t, val, tol in zip((0.5, 1, 2, 4), (0.976, 0.690, 0.266, 0.038), (6e-4,) * 4):
    ext = S10[t] + (S10[t] - S7[t]) * (1 / 100) / (1 / 49 - 1 / 100)
    print("S(t) extrapolated", t, round(float(ext), 4))
    assert S5[t] < S7[t] < S10[t] < ext and abs(ext - val) < tol, (t, ext)
ok(True, "S(t) row of table (R-extrapolation)")

# ---- 95% 信頼区間の半幅 (M = 100000) ----
for s_, hw in ((0.9724, 0.0010), (0.6891, 0.0029), (0.2663, 0.0027), (0.0394, 0.0012),
               (0.9705, 0.0010), (0.6792, 0.0029), (0.2630, 0.0027)):
    assert abs(1.96 * np.sqrt(s_ * (1 - s_) / 1e5) - hw) < 6e-5, s_
ok(1.96 * np.sqrt(0.25 / 1e5) <= 0.0031, "95% CI half widths")

# ---- cex:02-cubic-noise: X^x_t <= 3 M_t + 2/sqrt(t)、x について単調（後退オイラー法） ----
n_t, dt_ = 2000, 1e-3
x0 = np.array([1.0, 10.0, 100.0, 1e3, 1e4])
for _ in range(20):
    Wp = np.concatenate([[0], np.cumsum(np.sqrt(dt_) * rng.standard_normal(n_t))])
    X = x0.copy()
    Mt = 0.0
    for k in range(1, n_t + 1):
        rhs_ = X + Wp[k] - Wp[k - 1]
        Z_ = rhs_.copy()
        for _it in range(60):  # z + dt z^3 = rhs をニュートン法で解く
            Z_ -= (Z_ + dt_ * Z_**3 - rhs_) / (1 + 3 * dt_ * Z_**2)
        X = Z_
        Mt = max(Mt, abs(Wp[k]))
        assert np.all(np.diff(X) >= -1e-12)
        if k % 100 == 0:
            assert np.all(X <= 3 * Mt + 2 / np.sqrt(k * dt_)), (k, X)
ok(True, "cubic with noise: monotone in x and uniformly bounded")

# ---- cex:02-tych: |g^(k)(s)| <= k! (10/s)^k と円周上の Re z^-2 >= 1/(2 s^2) ----
zs = 1 + 0.1 * np.exp(1j * np.linspace(0, 2 * np.pi, 2001))
ok(np.all((zs**-2).real >= 0.5) and 0.21 / 0.81 < 0.5, "Tychonoff: circle estimate")
ss_ = sy.symbols("s", positive=True)
gk = sy.exp(-1 / ss_**2)
for k in range(9):
    for sv in (0.2, 0.5, 1, 3, 20):
        assert abs(float(gk.subs(ss_, sy.Rational(str(sv))).evalf(30))) <= float(sy.factorial(k)) * (10 / sv) ** k
    gk = sy.diff(gk, ss_)
ok(True, "Tychonoff: derivative bound (k<=8)")
print("ALL PASS")
