"""第7章の数値・恒等式・反例の確認（乱数は使わない）。不一致なら非0で終わる。"""
import os
import sys

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import norm

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ratchet_ch07 import (deff_corrector, deff_hitting, flash_input, flash_mean_step,  # noqa: E402
                          flux_formula, m_once, m_twice, periodic_force, three_phase,
                          two_state, two_temp)

N_OK = 0


def check(cond, label):
    global N_OK
    if not cond:
        raise AssertionError(label)
    N_OK += 1


def near(a, b, tol, label):
    check(abs(a - b) <= tol, f"{label}: {a} vs {b}")


rat = lambda x: 2 * (np.sin(x) + 0.25 * np.sin(2 * x))
drat = lambda x: 2 * (np.cos(x) + 0.5 * np.cos(2 * x))
cosU = lambda x: 2 * np.cos(x)
dcos = lambda x: -2 * np.sin(x)
TWO_PI = 2 * np.pi

# 定理7.1：公式（求積）とフーリエ解法の一致、符号、|v|<=|F|
for U, dU in [(cosU, dcos), (rat, drat)]:
    for F in [-3, -1, -0.2, 0.2, 1, 3]:
        J, x, p = flux_formula(U, F, 1.0)
        v = J * TWO_PI
        v2, D2 = deff_corrector(U, dU, F, 1.0)
        near(v, v2, 2e-4, "flux two methods")
        check(np.sign(v) == np.sign(F) and abs(v) <= abs(F), "sign and bound")
        near(F * TWO_PI, J * np.sum(1 / p) * TWO_PI / len(x), 1e-4 * abs(F), "FL identity")
# 有効拡散：補正関数の方法と初到達時刻の方法の一致
for F in [1, 2, 3, 4]:
    v, D = deff_corrector(cosU, dcos, F, 1.0)
    vh, Dh = deff_hitting(cosU, F, 1.0)
    near(v, vh, 1e-4, "v hitting")
    near(D, Dh, 1e-4, "Deff hitting")
near(deff_corrector(cosU, dcos, 0.0, 1.0)[1], 1 / np.i0(2) ** 2, 1e-8, "Lifson-Jackson cos")
near(deff_corrector(cosU, dcos, 0.0, 1.0)[1], 0.19, 0.005, "text 0.19")
near(deff_corrector(cosU, dcos, 2.0, 1.0)[1], 1.59, 0.005, "text 1.59")
# 系7.2：弱い力
for U, dU in [(cosU, dcos), (rat, drat)]:
    D0 = deff_corrector(U, dU, 0.0, 1.0)[1]
    near(deff_corrector(U, dU, 1e-4, 1.0)[0] / 1e-4, D0, 2e-5, "Einstein")
# 三角形の波（例題7.1、演習7.6）
for alpha in [0.2, 0.5, 0.8]:
    tri = lambda x, s: np.exp(s * 4 * (x / alpha if x < alpha else (1 - x) / (1 - alpha)))
    prod = (quad(tri, 0, 1, args=(1,), points=[alpha])[0] * quad(tri, 0, 1, args=(-1,), points=[alpha])[0])
    near(1 / prod, 16 / (4 * np.sinh(2) ** 2), 1e-10, "triangle")
near(16 / (4 * np.sinh(2) ** 2), 0.30, 0.005, "0.30")
near(64 / (4 * np.sinh(4) ** 2), 0.0215, 2e-4, "b=8")
# 傾き F_c の物理単位
kT, L = 1.381e-23 * 300, 2e-6
near(4 * np.pi * kT / L, 2.6e-14, 1e-15, "Fc")
g = 6 * np.pi * 1.0e-3 * 0.5e-6
near(g, 9.42e-9, 1e-11, "gamma")
near(kT / g * 1e12, 0.44, 0.005, "D")

# 命題7.6：温度が場所で違う（差分で直接解いて符号を確かめる）
n = 800
x = np.arange(n) * TWO_PI / n
h = TWO_PI / n
th = 1 + 0.5 * np.sin(x)
U1 = -2 * np.sin(x)          # U = 2 cos x の U' = -2 sin x
xm = x + h / 2
A = np.zeros((n, n + 1))
for i in range(n):          # gamma J = -U' p - (T p)' を半点で
    j = (i + 1) % n
    dUm = -2 * np.sin(xm[i])
    A[i, i] += -dUm / 2 + th[i] / h
    A[i, j] += -dUm / 2 - th[j] / h
    A[i, n] = -1
row = np.zeros(n + 1)
row[:n] = h
sol = np.linalg.solve(np.vstack([A, row]), np.r_[np.zeros(n), 1])
Phi = quad(lambda y: -2 * np.sin(y) / (1 + 0.5 * np.sin(y)), 0, TWO_PI)[0]
check(Phi > 0 and sol[n] < -1e-3 and sol[:n].min() > 0, "Buttiker-Landauer sign")

# 2つの温度（表7.2）
for kap in [1.0, 4.0]:
    v, Q1, Q2, _ = two_temp(2.0, kap, 1.0, 1.0)
    check(abs(v) < 1e-12 and abs(Q1) < 1e-10 and abs(Q2) < 1e-10, "equal T")
v, Q1, Q2, _ = two_temp(0.0, 1.5, 1.0, 3.0)
near(Q1, 1.5 * (1 - 3) / 2, 1e-10, "heat leak")
near(Q2, -1.5 * (1 - 3) / 2, 1e-10, "heat leak 2")
for (T1, T2), v_t, Q_t, fs_t, eta_t in [((1, 3), -0.0073, 0.718, -0.027, 7e-5), ((3, 1), 0.0021, 0.858, 0.0053, 3e-6)]:
    v, Q1, Q2, _ = two_temp(2.0, 1.0, T1, T2)
    near(v, v_t, 5e-5, "2T v")
    near(max(Q1, Q2), Q_t, 5e-4, "2T Q")
    near(two_temp(2.0, 1.0, T1, T2, K=28, H=36)[0], v, 1e-9, "2T convergence")
    fs = brentq(lambda f: two_temp(2.0, 1.0, T1, T2, f=f)[0], -0.1, 0.1, xtol=1e-9)
    near(fs, fs_t, 5e-4, "2T stall")
    v, Q1, Q2, _ = two_temp(2.0, 1.0, T1, T2, f=fs)
    near(max(Q1, Q2), {(1, 3): 0.716, (3, 1): 0.858}[(T1, T2)], 5e-4, "2T Q at stall")
    f = fs / 2
    v, Q1, Q2, _ = two_temp(2.0, 1.0, T1, T2, f=f)
    near(Q1 + Q2, f * v, 1e-9, "energy balance")
    check(-Q1 / T1 - Q2 / T2 > 0, "second law")
    near(f * v / max(Q1, Q2), eta_t, 0.5 * eta_t, "2T eta")

# 反例7.9、7.11
near(three_phase(3, 1, 1.0), 0.394, 0.005, "three phase")
near(three_phase(3, 1, 0.0, 1.0), -0.394, 0.005, "three phase reverse")
near(three_phase(3, 1, 0.5, 0.5), 0.0, 1e-10, "three phase symmetric")
j0 = periodic_force(2.0, 1.0, 2.0, 2.0, 0.0, 1.0)
near(j0, 0.225, 5e-4, "mix")
near(periodic_force(2.0, 1.0, 2.0, 2.0, 0.0, 1.0, K=26, M=36), j0, 1e-8, "mix convergence")
near(periodic_force(2.0, 1.0, 2.0, 2.0, np.pi / 2, 1.0), 0.0, 1e-10, "mix phi=pi/2")
near(periodic_force(2.0, 1.0, 2.0, 0.0, 0.7, 1.0), 0.0, 1e-10, "single frequency")

# 点滅型
for alpha in [0.2, 0.5, 0.7]:
    for s in [0.1, 0.3, 1.0]:
        series = sum(norm.sf((k - 1 + alpha) / s) - norm.sf((k - alpha) / s) for k in range(1, 60))
        near(flash_mean_step(alpha, s), series, 1e-12, "series")
        check(np.sign(round(series, 12)) == np.sign(round(0.5 - alpha, 12)) or abs(series) < 1e-12, "sign")
near(flash_mean_step(0.2, 1.0), 0.300, 5e-4, "large s")
near(flash_mean_step(0.2, 0.2), 0.159, 5e-4, "ideal s=0.2")
near(m_once(0.2, 0.2, 20), 0.130, 5e-4, "m_once")
near(m_twice(0.2, 0.2, 20), 0.105, 5e-4, "m_twice")
s = 0.3
near(m_twice(0.2, s, 20), 0.190, 5e-4, "reidai m")
fs = brentq(lambda ph: m_twice(0.2, s, 20, load=ph), 0, 10)
near(fs, 4.855, 0.005, "reidai stall")
near(fs * kT / L, 1.0e-14, 1e-16, "stall force N")
half = 2.43
near(fs / 2, half, 0.005, "reidai half load")
m = m_twice(0.2, s, 20, load=half)
near(m, 0.0867, 1e-4, "reidai half")
W = flash_input(0.2, s, 20, load=half)
near(W, 7.7, 0.05, "reidai input")
near(half * m / W, 0.027, 5e-4, "reidai eta")
near(flash_mean_step(0.2, s), 0.249, 5e-4, "ideal s=0.3")
near(flash_mean_step(0.2, s) / m_twice(0.2, s, 20), 1.31, 0.01, "over s=0.3")
near(flash_mean_step(0.2, 0.2) / m_twice(0.2, 0.2, 20), 1.51, 0.01, "over s=0.2")
D, tau = 0.44, (0.3 * 2) ** 2 / (2 * 0.44)
near(tau, 0.41, 0.005, "tau")
near(0.190 * 2 / (tau + 0.3), 0.53, 0.006, "reidai v")

# 2状態（表7.3）と命題7.14
for k, v_t, fs_t, P_t, eta_t in [(1, 0.051, 0.093, 0.56, 0.0021), (3, 0.039, 0.082, 0.82, 0.00098),
                                 (10, 0.018, 0.044, 1.02, 0.00020)]:
    v, P, pmin = two_state(3.0, 1.0, k, k, 0.0)
    near(v, v_t, 5e-4, "2s v")
    check(pmin > 0 and P > 0, "positive")
    fs = brentq(lambda f: two_state(3.0, 1.0, k, k, f)[0], 0, 0.5)
    near(fs, fs_t, 5e-4, "2s stall")
    v, P, _ = two_state(3.0, 1.0, k, k, fs / 2)
    near(P, P_t, 6e-3, "2s P")
    near(fs / 2 * v / P, eta_t, 0.05 * eta_t, "2s eta")
    check(P >= fs / 2 * v, "P>=fv")
near(two_state(0.0, 1.0, 1, 2, 0.3)[0], -0.3, 1e-12, "flat: v=-f")

# 率が位置による場合（定理7.13の後の例）：U=3 cos x は対称でも、率が非対称なら流れる
def two_state_rates(kon, koff, K=40):
    n = np.arange(-K, K + 1)
    N = len(n)
    M = 8 * K
    x = TWO_PI * np.arange(M) / M
    conv = lambda f: (np.fft.fft(f) / M)[(n[:, None] - n[None, :]) % M]
    gen = lambda b: -(1j * n)[:, None] * conv(b) - np.diag(n.astype(float) ** 2)
    b1 = 3 * np.sin(x)
    A = np.block([[gen(0 * x) - conv(kon(x)), conv(koff(x))],
                  [conv(kon(x)), gen(b1) - conv(koff(x))]]).astype(complex)
    rhs = np.zeros(2 * N, complex)
    A[K] = 0
    A[K, K] = A[K, N + K] = TWO_PI
    rhs[K] = 1
    ph = np.linalg.solve(A, rhs)
    E = np.exp(1j * np.outer(x, n))
    p0, p1 = (E @ ph[:N]).real, (E @ ph[N:]).real
    check(min(p0.min(), p1.min()) > 0, "positive density (x-dependent rates)")
    return float(np.sum(b1 * p1) * TWO_PI / M)


one = lambda x: np.ones_like(x)
near(two_state_rates(lambda x: 1 + 0.9 * np.sin(x), one), 0.139, 5e-4, "x-dependent rates")
near(two_state_rates(one, one), 0.0, 1e-10, "constant rates, symmetric U")

# 演習 B2：k=1、半分の負荷の収支と、U が定数の場合
f_half = brentq(lambda f: two_state(3.0, 1.0, 1, 1, f)[0], 0, 0.5) / 2
v, P, _ = two_state(3.0, 1.0, 1, 1, f_half)
near(f_half, 0.0465, 5e-4, "B2 f")
near(v, 0.0254, 1e-4, "B2 v")
near(P - f_half * v, 0.557, 1e-3, "B2 dissipation")
v, P, _ = two_state(0.0, 1.0, 1, 2, 0.3)
near(P - 0.3 * v, 0.09, 1e-12, "B2 flat")

# 演習
near((1 + 4) / 2 * (1 + 0.25) / 2, 25 / 16, 1e-12, "A1")
ek = sum(k * (norm.cdf((k + 0.25) / 0.25) - norm.cdf((k - 0.75) / 0.25)) for k in range(-20, 21))
near(ek, 0.157, 5e-4, "A2")
near(ek * 2 / 0.5, 0.63, 0.005, "A2 v")
near(np.sqrt(3) * 5.2e-14 / 9.42e-9, 9.6e-6, 5e-8, "A3")
F, Fc = 2.0, 1.0
near(quad(lambda t: 1 / (F + Fc * np.sin(t)), 0, TWO_PI)[0], TWO_PI / np.sqrt(F * F - Fc * Fc), 1e-10, "A3 int")
# B4：2次元の線形系のリャプノフ方程式から
from scipy.linalg import solve_continuous_lyapunov  # noqa: E402

g1, g2, kap, T1, T2 = 1.3, 0.7, 2.1, 1.9, 0.4
u2 = (T1 / g1 + T2 / g2) / (kap * (1 / g1 + 1 / g2))
cov = solve_continuous_lyapunov(np.array([[-kap * (1 / g1 + 1 / g2)]]), np.array([[-2 * (T1 / g1 + T2 / g2)]]))
near(cov[0, 0], u2, 1e-12, "B4 var")
near(-kap ** 2 * u2 / g1 + kap * T1 / g1, kap * (T1 - T2) / (g1 + g2), 1e-12, "B4 heat")
# C1：位置で変わる摩擦。D_eff の式を、時間の目盛り替えなしの直接の補正関数で確かめる
n = 600
x = np.arange(n) * TWO_PI / n
h = TWO_PI / n
Dx = lambda y: 1 + 0.5 * np.cos(y)
U = cosU(x)
a = Dx(x + h / 2) * np.exp(-cosU(x + h / 2))   # D e^{-U}（半点）
Lm = np.zeros((n, n))
for i in range(n):
    Lm[i, (i + 1) % n] += a[i] / h ** 2
    Lm[i, i] -= (a[i] + a[i - 1]) / h ** 2
    Lm[i, (i - 1) % n] += a[i - 1] / h ** 2
rhs = (a - np.roll(a, 1)) / h                   # e^{-U} b = (D e^{-U})'
M = np.vstack([Lm, np.ones(n)])
chi = np.linalg.lstsq(M, np.r_[rhs, 0], rcond=None)[0]
w = 1 - (np.roll(chi, -1) - chi) / h
Z = np.sum(np.exp(-U)) * h
deff = np.sum(a * w ** 2) * h / Z
formula = TWO_PI ** 2 / (quad(lambda y: np.exp(cosU(y)) / Dx(y), 0, TWO_PI)[0]
                         * quad(lambda y: np.exp(-cosU(y)), 0, TWO_PI)[0])
near(deff, formula, 1e-4 * formula, "C1")
# C2
vp = flux_formula(rat, 2.0, 1.0)[0] * TWO_PI
vm = flux_formula(rat, -2.0, 1.0)[0] * TWO_PI
near(vp, 0.98, 5e-3, "C2 v+")
near(vm, -1.34, 5e-3, "C2 v-")
near((vp + vm) / 2, -0.18, 5e-3, "C2 mean")
near(flux_formula(cosU, 2.0, 1.0)[0] + flux_formula(cosU, -2.0, 1.0)[0], 0, 1e-10, "C2 symmetric")

print(f"all {N_OK} checks passed")
