"""第4章の本文・例題・解答の式と数値を、本文とは別の方法で確かめる。乱数は固定の種だけ。

方法：差分の固有値分解や分割法で方程式を解いて式と比べる、求積で比べる、記号計算で代入する。
数値計算では hbar = m = 1 とする（物理量の例だけ SI）。
"""
import sys

import numpy as np
import sympy as sp
from scipy.integrate import quad, solve_ivp
from scipy.linalg import eigh_tridiagonal, expm
from scipy.optimize import brentq

HBAR, ME = 1.0546e-34, 9.109e-31
count = 0


def ok(cond, name):
    global count
    assert cond, name
    count += 1


def close(a, b, tol, name):
    ok(np.max(np.abs(np.asarray(a) - np.asarray(b))) <= tol, f"{name}: {a} vs {b}")


# ---------- 格子 ----------
X = np.linspace(-150, 150, 2 ** 14, endpoint=False)
DX = X[1] - X[0]
K = 2 * np.pi * np.fft.fftfreq(X.size, DX)


def free(psi, t):
    return np.fft.ifft(np.exp(-0.5j * K ** 2 * t) * np.fft.fft(psi))


def split(psi, V, t, n):
    dt = t / n
    h, kin = np.exp(-0.5j * V * dt), np.exp(-0.5j * K ** 2 * dt)
    for _ in range(n):
        psi = h * np.fft.ifft(kin * np.fft.fft(h * psi))
    return psi


def P(psi):
    return np.fft.ifft(K * np.fft.fft(psi))


def ev(psi, op_psi):
    return np.vdot(psi, op_psi) * DX


def stats(psi):
    r = np.abs(psi) ** 2 * DX
    m = (X * r).sum()
    return m, ((X - m) ** 2 * r).sum()


def gauss(s, k0=0.0, x0=0.0, beta=0.0):
    return (2 * np.pi * s ** 2) ** -0.25 * np.exp(-(X - x0) ** 2 / (4 * s ** 2) + 1j * k0 * X + 0.5j * beta * X ** 2)


# ---------- 箱：差分の固有値分解で解く（例題4.1、壁の力、演習A1） ----------
N = 1500
h = 1.0 / N
xb = h * np.arange(1, N)
w, v = eigh_tridiagonal(np.full(N - 1, 1 / h ** 2), np.full(N - 2, -0.5 / h ** 2), select="i", select_range=(0, 2))
v = v / np.sqrt(h)
for i in range(3):
    v[:, i] *= np.sign(v[0, i])


def box_state(a, b, t):
    return (v[:, a] * np.exp(-1j * w[a] * t) + v[:, b] * np.exp(-1j * w[b] * t)) / np.sqrt(2)


def box_x(a, b, t):
    return (xb * np.abs(box_state(a, b, t)) ** 2).sum() * h


om = 3 * np.pi ** 2 / 2
for t in (0.0, 0.07, 0.2, 0.41):
    close(box_x(0, 1, t), 0.5 - 16 / (9 * np.pi ** 2) * np.cos(om * t), 2e-5, "box <x>")
    d = 1e-3
    acc = (box_x(0, 1, t + d) - 2 * box_x(0, 1, t) + box_x(0, 1, t - d)) / d ** 2
    psi = box_state(0, 1, t)
    d0 = (4 * psi[0] - psi[1]) / (2 * h)
    dL = (4 * psi[-1] - psi[-2]) / (2 * h)
    force = -0.5 * (abs(dL) ** 2 - abs(d0) ** 2)
    close(force, 4 * np.pi ** 2 * np.cos(om * t), 2e-2, "wall force")
    close(acc, 4 * np.pi ** 2 * np.cos(om * t), 2e-2, "box acceleration")
    close(box_x(0, 2, t), 0.5, 1e-9, "A1 <x>")
# 周期と数値
we = 3 * np.pi ** 2 * HBAR / (2 * ME * 1e-18)
close(we, 1.71e15, 0.01e15, "omega")
close(2 * np.pi / we, 3.7e-15, 0.05e-15, "period")
close(16 / (9 * np.pi ** 2), 0.18, 0.001, "amplitude")
E1 = np.pi ** 2 * HBAR ** 2 / (2 * ME * 0.5e-9 ** 2)
close(E1, 2.41e-19, 0.005e-19, "A1 E1")
TA = 2 * np.pi * HBAR / (8 * E1)
close(TA, 3.4e-16, 0.05e-16, "A1 period")
E13 = w[[0, 2]]
close([E13.mean() / w[0], E13.std() / w[0]], [5, 4], 1e-3, "A1 mean sd")
dens0 = np.abs(box_state(0, 2, 0)) ** 2
close(np.abs(box_state(0, 2, 2 * np.pi / (w[2] - w[0]))) ** 2, dens0, 1e-8, "A1 periodicity")
ok(np.max(np.abs(np.abs(box_state(0, 2, np.pi / (w[2] - w[0]))) ** 2 - dens0)) > 1, "A1 moves")

# ---------- 連続の式：解いた波で区間の確率の増減と端の流れを比べる ----------
V = 0.5 * np.exp(-(X - 3) ** 2)
psi0 = gauss(1.0, k0=2.0)
ia, ib = np.searchsorted(X, [0.5, 4.0])


def interval(psi):
    r = np.abs(psi) ** 2
    return (r[ia:ib].sum() + 0.5 * (r[ib] - r[ia])) * DX


def flux(psi):
    return np.imag(np.conj(psi) * 1j * P(psi))


for W in (0.0, 0.3):
    Vc = V - 1j * W
    d = 1e-3
    s0 = split(psi0, Vc, 1.0, 1000)
    sp_ = split(s0, Vc, d, 4)
    sm = split(s0, Vc, -d, 4)
    lhs = (interval(sp_) - interval(sm)) / (2 * d)
    j = flux(s0)
    rhs = j[ia] - j[ib] - 2 * W * interval(s0)
    close(lhs, rhs, 2e-4, f"continuity W={W}")
    ok(abs(lhs) > 1e-2, "continuity nontrivial")
close(ev(split(psi0, V - 0.3j, 1.0, 400), split(psi0, V - 0.3j, 1.0, 400)).real, np.exp(-0.6), 1e-8, "constant W decay")
s0 = free(psi0, 1.3)
close(flux(s0).sum() * DX, ev(s0, P(s0)).real, 1e-9, "total current = <p>")
half = [(np.abs(free(psi0, t)) ** 2)[X > 0].sum() * DX for t in (0.0, 2.0)]
ok(half[1] - half[0] > 0.3, "half line probability changes")

# 平面波の重ね合わせ（演習A2）
x_, t_ = sp.symbols("x t", real=True)
k_ = sp.symbols("k", positive=True)
a1, a2, b1, b2 = sp.symbols("a1 a2 b1 b2", real=True)
A, B = a1 + sp.I * a2, b1 + sp.I * b2
ps = (A * sp.exp(sp.I * k_ * x_) + B * sp.exp(-sp.I * k_ * x_)) * sp.exp(-sp.I * k_ ** 2 * t_ / 2)
ok(sp.simplify(sp.I * sp.diff(ps, t_) + sp.diff(ps, x_, 2) / 2) == 0, "A2 solves")
jj = (sp.conjugate(ps) * sp.diff(ps, x_) - ps * sp.diff(sp.conjugate(ps), x_)) / (2 * sp.I)
ok(sp.simplify(sp.expand(jj - k_ * (a1 ** 2 + a2 ** 2 - b1 ** 2 - b2 ** 2))) == 0, "A2 current")

# ---------- 反例4.7：mu_2 と力の差を求積で ----------
for s, d, b in ((1.0, 0.5, 0.3), (0.4, 2.0, 0.2), (1.0, 3.0, -1.0)):
    phi2 = lambda u: (np.exp(-(u - d) ** 2 / (4 * s * s)) + np.exp(-(u + d) ** 2 / (4 * s * s))) ** 2
    Z = quad(phi2, -40, 40)[0]
    mu2 = quad(lambda u: u * u * phi2(u), -40, 40)[0] / Z
    close(mu2, s * s + d * d / (1 + np.exp(-d * d / (2 * s * s))), 1e-9, "mu2")
    x3 = quad(lambda x: x ** 3 * phi2(x - b), -40, 40)[0] / Z
    close(4 * x3 - 4 * b ** 3, 12 * b * mu2, 1e-9, "force difference")
close(1 + 3 * (1 / 0.1) ** 2, 301, 1e-9, "about 300")

# ---------- 有限次元のハイゼンベルク ----------
rng = np.random.default_rng(1)
M1, M2 = (rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4)) for _ in range(2))
H, Aop = M1 + M1.conj().T, M2 + M2.conj().T
AH = lambda t: expm(1j * H * t) @ Aop @ expm(-1j * H * t)
d = 1e-5
close((AH(0.3 + d) - AH(0.3 - d)) / (2 * d), 1j * (H @ AH(0.3) - AH(0.3) @ H), 1e-4, "Heisenberg")
sx = np.array([[0, 1], [1, 0]])
sy = np.array([[0, -1j], [1j, 0]])
sz = np.diag([1, -1])
U = expm(-0.5j * 1.7 * 0.9 * sz)
close(U.conj().T @ sx @ U, sx * np.cos(1.7 * 0.9) - sy * np.sin(1.7 * 0.9), 1e-12, "sigma_x(t)")

# ---------- 幅の公式（ガウスでない状態を時間発展させる） ----------
psi = gauss(1.0, x0=-2, k0=1.0) + 0.7 * gauss(0.6, x0=1.5, k0=-0.5) + 0.3 * gauss(1.5, beta=-0.2)
psi = psi / np.sqrt(ev(psi, psi).real)
m0, var0 = stats(psi)
p0 = ev(psi, P(psi)).real
vp = ev(P(psi), P(psi)).real - p0 ** 2
C = 2 * ev(X * psi, P(psi)).real - 2 * m0 * p0
for t in (-3.0, 0.5, 4.0, 9.0):
    m, var = stats(free(psi, t))
    close(m, m0 + p0 * t, 1e-8, "free mean")
    close(var, var0 + t * C + vp * t * t, 1e-7, "width formula")

# 演習B2
s, beta = 0.8, -0.9
psi = gauss(s, beta=beta)
ts = -4 * beta * s ** 4 / (1 + 4 * beta ** 2 * s ** 4)
for t in (0.3, ts, 2.0):
    close(stats(free(psi, t))[1], s ** 2 * (1 + beta * t) ** 2 + t ** 2 / (4 * s * s), 1e-8, "B2 width")
close(stats(free(psi, ts))[1], s ** 2 / (1 + 4 * beta ** 2 * s ** 4), 1e-8, "B2 min")
ok(all(stats(free(psi, ts + e))[1] > stats(free(psi, ts))[1] for e in (-0.05, 0.05)), "B2 is min")
close(2 * ev(X * psi, P(psi)).real, 2 * beta * s * s, 1e-8, "B2 C")

# ---------- ガウス波束と伝播関数 ----------
s0_, k0 = 0.7, 1.3
D = 0.5


def closed(x, t):
    z = s0_ ** 2 + 1j * D * t
    return (s0_ ** 2 / (2 * np.pi)) ** 0.25 / np.sqrt(z) * np.exp(1j * k0 * (x - k0 * t / 2) - (x - k0 * t) ** 2 / (4 * z))


for t in (0.4, 2.0, 5.0):
    num = free(gauss(s0_, k0=k0), t)
    close(num, closed(X, t), 1e-9, "eq 4.5 vs FFT")
    m, var = stats(num)
    close([m, var], [k0 * t, s0_ ** 2 + (t / (2 * s0_)) ** 2], 1e-8, "eq 4.6")
    # 核の積分を求積で
    y = np.linspace(-9, 9, 40001)
    y0 = (2 * np.pi * s0_ ** 2) ** -0.25 * np.exp(-y ** 2 / (4 * s0_ ** 2) + 1j * k0 * y)
    for x in (-1.0, 0.5, 3.0):
        Kt = np.sqrt(1 / (2j * np.pi * t)) * np.exp(1j * (x - y) ** 2 / (2 * t))
        val = np.sum(Kt * y0) * (y[1] - y[0])
        close(val, closed(x, t), 1e-8, "propagator")
        ok(abs(val) <= np.sqrt(1 / (2 * np.pi * t)) * np.sum(np.abs(y0)) * (y[1] - y[0]), "L1 bound")
close(np.sqrt(1 / 1j), np.exp(-1j * np.pi / 4), 1e-14, "branch")

# 虚時間：差分のハミルトニアンの指数と熱核
n, L = 600, 15.0
g = np.linspace(-L, L, n)
dg = g[1] - g[0]
w2, v2 = eigh_tridiagonal(np.full(n, 1 / dg ** 2), np.full(n - 1, -0.5 / dg ** 2))
f = np.exp(-g ** 2)
tau = 1.2
heat = v2 @ (np.exp(-tau * w2) * (v2.T @ f))
kern = np.exp(-(g[:, None] - g[None, :]) ** 2 / (4 * D * tau)) / np.sqrt(4 * np.pi * D * tau)
close(heat, kern @ f * dg, 1e-3, "imaginary time")

# ---------- 長い時間（箱の基底状態を放す。演習B3も） ----------
y = np.linspace(0, 1, 4001)
wy = np.full(y.size, y[1] - y[0])
wy[[0, -1]] *= 0.5
g0 = np.sqrt(2) * np.sin(np.pi * y)
Fk = lambda k: 4 * np.pi * np.cos(k / 2) ** 2 / (np.pi ** 2 - k ** 2) ** 2
for k in (0.0, 1.7, 6.0, 11.0):
    direct = np.sum(wy * g0 * np.exp(-1j * k * y)) / np.sqrt(2 * np.pi)
    close(abs(direct) ** 2, Fk(k), 1e-7, "box momentum")
kk = np.linspace(-30, 30, 1201)
errs = []
for t in (2.0, 20.0, 200.0):
    xs = kk * t
    psi_t = np.array([np.sum(wy * g0 * np.exp(1j * (x - y) ** 2 / (2 * t))) for x in xs]) * np.sqrt(1 / (2j * np.pi * t))
    errs.append(np.sum(np.abs(t * np.abs(psi_t) ** 2 - Fk(kk))) * (kk[1] - kk[0]))
ok(errs[0] > errs[1] > errs[2] and errs[2] < 2e-3, f"long time {errs}")
zero = brentq(lambda k: np.cos(k / 2), 2 * np.pi, 4 * np.pi)
close(zero, 3 * np.pi, 1e-12, "first zero")
close(Fk(np.pi + 1e-5), 1 / (4 * np.pi), 1e-5, "finite at pi")
xz = 3 * np.pi * HBAR * 1e-6 / (ME * 1e-9)
close(xz, 1.1, 0.05, "B3 position")
close(ME * 1e-18 / (2 * HBAR * 1e-6), 4e-9, 0.5e-9, "B3 condition")

# ---------- 一様な力（演習B1）：分割法で解く。力のかかる線形ポテンシャル ----------
F, t = 0.6, 3.0
psi = gauss(1.0, k0=0.4, x0=-3.0)
num = split(psi, -F * X, t, 3000)
chi = free(psi, t)
shift = F * t * t / 2
chi_shift = np.fft.ifft(np.exp(-1j * K * shift) * np.fft.fft(chi))
ans = np.exp(1j * (F * t * X - F ** 2 * t ** 3 / 6)) * chi_shift
close(num, ans, 1e-5, "B1 solution")
close(stats(num)[0], -3.0 + 0.4 * t + F * t * t / 2, 1e-5, "B1 <x>")
close(ev(num, P(num)).real, 0.4 + F * t, 1e-5, "B1 <p>")
close(stats(num)[1], stats(chi)[1], 1e-5, "B1 width")

# ---------- 調和振動子（演習C1）：分割法と常微分方程式 ----------
om_, sig = 0.8, 1.4
psi = gauss(sig)
for t in (0.7, 2.0, 3.9):
    num = split(psi, 0.5 * om_ ** 2 * X ** 2, t, 4000)
    close(stats(num)[1], sig ** 2 * np.cos(om_ * t) ** 2 + (np.sin(om_ * t) / (2 * om_ * sig)) ** 2, 1e-5, "C1 width")
sol = solve_ivp(lambda t, u: [u[1], 2 * u[2] - 2 * om_ ** 2 * u[0], -om_ ** 2 * u[1]], (0, 3.9),
                [sig ** 2, 0, 1 / (4 * sig ** 2)], rtol=1e-11, atol=1e-12)
close(sol.y[0, -1], stats(num)[1], 1e-5, "C1 ODE")
eq = np.sqrt(1 / (2 * om_))
num = split(gauss(eq), 0.5 * om_ ** 2 * X ** 2, 2.3, 4000)
close(stats(num)[1], eq ** 2, 1e-5, "C1 constant width")
close(1 / (8 * eq ** 2) + om_ ** 2 * eq ** 2 / 2, om_ / 2, 1e-12, "C1 energy")

# ---------- 図4.phase の式：フーリエ変換で解いた波の実部と比べる ----------
for u in (0.0, 0.4):
    num = free(gauss(1.0, k0=5.0), 2 * u)  # D = 1/2 なので u = t/2
    fig = (2 * np.pi) ** -0.25 * (1 + u * u) ** -0.25 * np.exp(-(X - 10 * u) ** 2 / (4 * (1 + u * u))) * np.cos(
        5 * (X - 5 * u) + u * (X - 10 * u) ** 2 / (4 * (1 + u * u)) - np.arctan(u) / 2)
    close(num.real, fig, 1e-8, "phase figure")

# ---------- 演習A4 ----------
kA4 = ME * 1e-3 / (HBAR * 1e-6)
close(kA4, 8.6e6, 0.05e6, "A4 k")
close(2 * np.pi / kA4, 7.3e-7, 0.05e-7, "A4 wavelength")

# ---------- 演習B4 ----------
a, s = 2.5, 0.6
g = lambda c: (2 * np.pi * s * s) ** -0.25 * np.exp(-(X - c) ** 2 / (4 * s * s))
N2 = 1 / (2 * (1 + np.exp(-a * a / (2 * s * s))))
p2 = np.sqrt(N2) * (g(a) + g(-a))
close(ev(p2, p2).real, 1.0, 1e-9, "B4 norm")
for k in (0.0, 0.4, 1.3):
    direct = abs((p2 * np.exp(-1j * k * X)).sum() * DX) ** 2 / (2 * np.pi)
    close(direct, 4 * N2 * np.sqrt(2 * s * s / np.pi) * np.exp(-2 * s * s * k * k) * np.cos(k * a) ** 2, 1e-9, "B4 momentum")
close(np.pi * HBAR * 1e-6 / (ME * 1e-6), 3.6e-4, 0.05e-4, "B4 spacing")
close(ME * 1.3e-6 ** 2 / (2 * HBAR * 1e-6), 7e-3, 0.5e-3, "B4 condition")

# ---------- 演習B5：差分の指数と比べる ----------
g5 = np.linspace(-15, 15, 600)
d5 = g5[1] - g5[0]
w5, v5 = eigh_tridiagonal(np.full(600, 1 / d5 ** 2), np.full(599, -0.5 / d5 ** 2))
s5, tau5 = 0.9, 1.7
f5 = (2 * np.pi * s5 ** 2) ** -0.25 * np.exp(-g5 ** 2 / (4 * s5 ** 2))
u5 = v5 @ (np.exp(-tau5 * w5) * (v5.T @ f5))
S2 = s5 ** 2 + 0.5 * tau5
close(u5, (2 * np.pi * s5 ** 2) ** -0.25 * s5 / np.sqrt(S2) * np.exp(-g5 ** 2 / (4 * S2)), 1e-3, "B5 u")
close((u5 ** 2).sum() * d5, s5 / np.sqrt(S2), 1e-3, "B5 norm")
close((g5 ** 2 * u5 ** 2).sum() / (u5 ** 2).sum(), S2, 1e-3, "B5 variance")

# ---------- 演習C2 ----------
R = np.exp(-(X - 1) ** 2 / 4) * (1 + 0.5 * np.exp(-(X + 1) ** 2))
R = R / np.sqrt((R ** 2).sum() * DX)
Sp = 0.3 * X + np.sin(X)
Sf = 0.15 * X ** 2 - np.cos(X)
pc = R * np.exp(1j * Sf)
Rp = (1j * P(R)).real
p1 = ev(pc, P(pc)).real
close(p1, (R ** 2 * Sp).sum() * DX, 1e-8, "C2 <p>")
close(ev(P(pc), P(pc)).real, ((Rp ** 2) + R ** 2 * Sp ** 2).sum() * DX, 1e-8, "C2 <p^2>")
close(ev(P(pc), P(pc)).real - p1 ** 2, (Rp ** 2 + R ** 2 * (Sp - p1) ** 2).sum() * DX, 1e-8, "C2 variance")

# ---------- 演習C3：V = a x^4 の固有状態（差分） ----------
g6 = np.linspace(-8, 8, 3001)
d6 = g6[1] - g6[0]
for a6 in (0.25, 2.0):
    w6, v6 = eigh_tridiagonal(1 / d6 ** 2 + a6 * g6 ** 4, np.full(g6.size - 1, -0.5 / d6 ** 2), select="i", select_range=(0, 3))
    for n6 in range(4):
        pot = (a6 * g6 ** 4 * v6[:, n6] ** 2).sum()
        close(pot, w6[n6] / 3, 1e-4 * w6[n6], "C3 <V> = E/3")
    ok(w6[0] >= 3 * a6 * (1 / (16 * a6)) ** (2 / 3), "C3 lower bound")

# ---------- 物理の数値 ----------
for mass, s, val in ((ME, 1e-10, 1.7e-16), (1e-9, 1e-6, 1.9e13)):
    width = lambda u: np.hypot(s, HBAR * u / (2 * mass * s)) / s - np.sqrt(2)
    t2 = brentq(width, val / 10, val * 10, xtol=val * 1e-6)
    close(t2 / val, 1, 0.03, "doubling time")
close(1.9e13 / 3.156e7 / 1e4, 60, 1, "60 man-nen")
t = 0.50 / 1.0e6
eta = HBAR * t / (2 * ME * 1e-6)
st = np.hypot(1e-6, eta)
close(eta, 2.89e-5, 1e-7, "A3 eta")
close(st, 29e-6, 0.1e-6, "A3 width")
close(1 - eta / st, 0.0006, 0.0001, "A3 neglect sigma0")
close(HBAR / (2 * ME * 1e-6), 57.9, 0.05, "A3 sigma_p/m")

print(f"{count} checks passed")
sys.exit(0)
