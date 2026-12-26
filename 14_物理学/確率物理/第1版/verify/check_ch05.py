"""第5章の本文と解答の数値・恒等式・反例の検算。

式を写して微分するだけにせず、数値積分、常微分方程式、行列指数関数、
リアプノフ方程式、有限状態の近似、フーリエ基底の行列など、別の方法で
同じ値が出ることを確かめる。一つでも合わなければ非0で終わる。乱数は使わない。
"""
import numpy as np
from scipy import integrate, linalg

from ring_ch05 import Ring

N_OK = 0


def ok(cond, name):
    global N_OK
    assert cond, name
    N_OK += 1


def close(a, b, rtol=1e-6, atol=0.0, name=""):
    ok(abs(a - b) <= rtol * abs(b) + atol, f"{name}: {a} != {b}")


kB, T = 1.381e-23, 300.0
kT = kB * T
g = 6 * np.pi * 1.0e-3 * 0.5e-6
kap = 1.0e-6
m = 5.2e-16
th = kap / g
D = kT / g
fc = th / (2 * np.pi)
ell2 = kT / kap
close(g, 9.42e-9, 1e-3, name="gamma")
close(fc, 16.9, 2e-3, name="fc")
close(np.sqrt(ell2), 64.4e-9, 2e-3, name="ell")

# ---- 単位を1にした量で、片側スペクトルと積分 ----
k_, g_, KT_ = 2.3, 0.7, 1.3


def S1(f, m_=0.0, k=k_, gm=g_, kt=KT_):
    w = 2 * np.pi * f
    return 4 * kt * gm / ((k - m_ * w**2) ** 2 + (gm * w) ** 2)


for f in (0.0, 0.3, 1.1):
    w = 2 * np.pi * f
    num = 4 * integrate.quad(lambda t: (KT_ / k_) * np.exp(-k_ / g_ * t), 0, np.inf,
                             weight=None)[0] if f == 0 else \
        4 * integrate.quad(lambda t: (KT_ / k_) * np.exp(-k_ / g_ * t), 0, 60,
                           weight="cos", wvar=w)[0]
    close(num, S1(f), 1e-7, name=f"od spectrum {f}")
    fc_ = k_ / (2 * np.pi * g_)
    close(S1(f), KT_ / (np.pi**2 * g_ * (fc_**2 + f**2)), 1e-12, name="lorentz form")
close(integrate.quad(S1, 0, np.inf)[0], KT_ / k_, 1e-8, name="od area")
fc_ = k_ / (2 * np.pi * g_)
close(integrate.quad(S1, 0, fc_)[0], 0.5 * KT_ / k_, 1e-8, name="half area")
close(integrate.quad(S1, 0, fc_ * (1 + np.sqrt(2)))[0], 0.75 * KT_ / k_, 1e-8, name="3/4 area")

# ---- 慣性あり：相関 φ を行列指数関数で作り、数値積分で比べる ----
for m_ in (0.05, 0.4, 3.0):
    A = np.array([[0, 1], [-k_ / m_, -g_ / m_]])
    lam, V = np.linalg.eig(A)
    c0 = np.linalg.solve(V, np.array([1, 0]))
    phi = lambda t: float(np.real(V[0] @ (c0 * np.exp(lam * t))))
    tmax = 40 / min(-lam.real)
    for f in (0.1, 0.45):
        num = 4 * KT_ / k_ * integrate.quad(phi, 0, tmax, weight="cos",
                                            wvar=2 * np.pi * f, limit=400)[0]
        close(num, S1(f, m_), 1e-6, name=f"inertial spectrum {m_} {f}")
    close(integrate.quad(S1, 0, np.inf, args=(m_,), limit=500)[0], KT_ / k_, 1e-6, name="area m")
    vel = integrate.quad(lambda f: (2 * np.pi * f) ** 2 * S1(f, m_), 0, np.inf, limit=500)[0]
    close(vel, KT_ / m_, 1e-5, name="velocity area")
    # 応答 G = -(1/kT) dC/du
    for u in (0.2, 1.7):
        G = linalg.expm(A * u)[0, 1] / m_
        dC = KT_ / k_ * (A @ linalg.expm(A * u))[0, 0]
        close(G, -dC / KT_, 1e-10, name="G = -beta C'")
    # 一定の力の応答を常微分方程式で
    sol = integrate.solve_ivp(lambda t, y: [y[1], (0.2 - g_ * y[1] - k_ * y[0]) / m_],
                              (0, 1.7), [0, 0], rtol=1e-11, atol=1e-13)
    close(sol.y[0, -1], 0.2 * (1 - phi(1.7)) / k_, 1e-7, name="step response")

# 過減衰の式の誤差の上界 max(2ε, (ω τ_p)^2)
rng_grid_e = np.logspace(-6, 2, 41)
rng_grid_u = np.logspace(-4, 4, 201)
for eps in rng_grid_e:
    u = rng_grid_u
    ratio = ((1 - eps * u**2) ** 2 + u**2) / (1 + u**2)   # S_od / S_inertial
    bound = np.maximum(2 * eps, (eps * u) ** 2)
    ok(np.all(np.abs(ratio - 1) <= bound * (1 + 1e-12) + 1e-12), f"bound {eps}")
eps = m * kap / g**2
tau_p = m / g
close(eps, 5.9e-6, 2e-2, name="eps")
close(tau_p, 5.52e-8, 2e-3, name="tau_p")
close(0.1 / (2 * np.pi * tau_p), 2.88e5, 1e-2, name="f limit")
# 反例 ε=100 の u=0.1（f=f_c/10）
close(((1 - 100 * 0.01) ** 2 + 0.01) / 1.01, 0.0099, 2e-3, name="ratio eps100")

# ---- 有限の記録：期待値の式と、行列で作った厳密な分散 ----
th_, s2 = 3.0, 0.8


def EP(f, Tl):
    w = 2 * np.pi * f
    return 4 * integrate.quad(lambda t: (1 - t / Tl) * s2 * np.exp(-th_ * t) * np.cos(w * t), 0, Tl)[0]


S_ou = lambda f: 4 * s2 * th_ / (th_**2 + (2 * np.pi * f) ** 2)
n = 1500
for Tl in (5.0,):
    t = (np.arange(n) + 0.5) * Tl / n
    C = s2 * np.exp(-th_ * np.abs(t[:, None] - t[None, :]))
    e = np.exp(2j * np.pi * 0.7 * t)
    num = 2 / Tl * np.real(np.conj(e) @ C @ e) * (Tl / n) ** 2
    close(EP(0.7, Tl), num, 1e-4, name="finite record")
ok(abs(EP(0.7, 400) - S_ou(0.7)) < 0.01 * S_ou(0.7), "limit")
# 反例：C = cos(w0 t)（直線のスペクトル）では記録の長さに比例して増える
w0 = 4.0
vals = []
for Tl in (50.0, 100.0):
    t = np.linspace(0, Tl, 200001)
    vals.append(4 * integrate.simpson((1 - t / Tl) * np.cos(w0 * t) ** 2, x=t))
close(vals[1] / vals[0], 2.0, 2e-2, name="line spectrum grows")

# ---- 一般の位置エネルギー：有限状態の近似で、直接の応答と相関を比べる ----
x = np.linspace(-3.2, 3.2, 321)
dx = x[1] - x[0]
U = x**4 / 4 - x**2 / 2
beta, gam = 1.0, 1.0
Dn = 1 / (beta * gam)


def gen(h):
    V = U - h * x
    n_ = len(x)
    Q = np.zeros((n_, n_))
    for i in range(n_ - 1):
        Q[i, i + 1] = Dn / dx**2 * np.exp(-beta * (V[i + 1] - V[i]) / 2)
        Q[i + 1, i] = Dn / dx**2 * np.exp(-beta * (V[i] - V[i + 1]) / 2)
    Q -= np.diag(Q.sum(1))
    return Q


pi = np.exp(-beta * U)
pi /= pi.sum()
B = x**3
t0 = 0.8
P0 = linalg.expm(gen(0) * t0)
dB = B - pi @ B
C0 = np.sum(pi * (x - pi @ x) * dB)
Ct = np.sum(pi * (x - pi @ x) * (P0 @ dB))
h = 1e-4
up = (pi @ linalg.expm(gen(h) * t0) @ B - pi @ linalg.expm(gen(-h) * t0) @ B) / (2 * h)
close(up, beta * (C0 - Ct), 1e-3, name="double well FDT")

# ---- 初めの分布だけを外した反例（調和の罠） ----
k, gm, KT = 1.0, 1.0, 1.0
v0 = 3.0
cov = lambda t, s: KT / k * (np.exp(-k / gm * (t - s)) - np.exp(-k / gm * (t + s))) + v0 * np.exp(-k / gm * (t + s))
t, s, d = 1.4, 0.5, 1e-5
lhs = np.exp(-(t - s)) / gm
rhs = (cov(t, s + d) - cov(t, s - d)) / (2 * d) / KT
close(rhs - lhs, (1 - k * v0 / KT) * np.exp(-(t + s)) / gm, 1e-6, name="nonstationary")
# 共分散そのものを差分の漸化式で
h = 1e-4
var, n_s, n_t = v0, int(s / h), int(t / h)
for _ in range(n_s):
    var += h * (-2 * var + 2)
close(var * np.exp(-(t - s)), cov(t, s), 2e-4, name="cov by ode")

# ---- 色のついた揺れ：2次元のリアプノフ方程式と積分 ----
k, gm, KT, sa2, ta = 1.3, 0.8, 1.0, 2.0, 0.5
A = np.array([[-k / gm, 1 / gm], [0, -1 / ta]])
Q = np.diag([2 * KT / gm, 2 * sa2 / ta])
P = linalg.solve_continuous_lyapunov(A, -Q)
close(P[0, 0], KT / k + sa2 * ta / (k * (gm + k * ta)), 1e-10, name="active var")
close(P[1, 1], sa2, 1e-10, name="eta var")
S_a = lambda f: (4 * KT * gm + 4 * sa2 * ta / (1 + (2 * np.pi * f * ta) ** 2)) / (k**2 + (2 * np.pi * f * gm) ** 2)
close(integrate.quad(S_a, 0, np.inf)[0], P[0, 0], 1e-8, name="active area")

# ---- 仕事と吸収：常微分方程式で1周期の平均 ----
for m_ in (0.0, 0.6):
    k, gm, F0, w = 2.0, 0.5, 0.3, 1.9
    chi = 1 / (k - m_ * w**2 - 1j * gm * w)
    per = 2 * np.pi / w
    tt = np.linspace(0, per, 4001)
    xp = np.real(chi * F0 * np.exp(-1j * w * tt))
    vp = np.real(-1j * w * chi * F0 * np.exp(-1j * w * tt))
    Pw = integrate.simpson(F0 * np.cos(w * tt) * vp, x=tt) / per
    close(Pw, 0.5 * w * F0**2 * chi.imag, 1e-8, name="work = chi''")
    close(Pw, gm * integrate.simpson(vp**2, x=tt) / per, 1e-8, name="work = friction")
    Sv = (w**2) * S1(w / (2 * np.pi), m_, k, gm, 1.0)
    close(Pw, F0**2 * Sv / 8, 1e-10, name="P = F0^2 Sv/8kT")
    if m_:
        rhs = lambda t, y: [y[1], (F0 * np.cos(w * t) - gm * y[1] - k * y[0]) / m_]
        sol = integrate.solve_ivp(rhs, (0, 60 * per), [0, 0], rtol=1e-10, atol=1e-12,
                                  t_eval=60 * per - per + tt)
        close(integrate.simpson(F0 * np.cos(w * sol.t) * sol.y[1], x=sol.t) / per, Pw, 1e-5,
              name="ode power")
        tot = integrate.quad(lambda f: 0.5 * (2 * np.pi * f) * F0**2 *
                             (1 / (k - m_ * (2 * np.pi * f) ** 2 - 2j * np.pi * f * gm)).imag,
                             0, np.inf, limit=500)[0]
        close(tot, F0**2 / (8 * m_), 1e-6, name="sum rule")

# ---- 抵抗と容量 ----
R, Cc = 1.0e4, 1.0e-9
close(4 * kT * R, 1.66e-16, 2e-3, name="4kTR")
for f in (0.0, 1e4):
    close(4 * kT * R / (1 + (2 * np.pi * f * R * Cc) ** 2),
          4 * kT * R / Cc**2 / (1 / Cc**2 + (2 * np.pi * f * R) ** 2), 1e-12, name="rc map")
close(integrate.quad(lambda u: 4 * kT / Cc / (2 * np.pi) / (1 + u**2), 0, np.inf)[0],
      kT / Cc, 1e-8, name="rc area")
close(np.sqrt(kT / 1e-9), 2.035e-6, 2e-3, name="rms 1nF")
close(1 / (2 * np.pi * R * Cc), 1.59e4, 2e-3, name="rc corner")
close(kB * T / 6.626e-34, 6.25e12, 2e-3, name="kT/h")
# 2本の抵抗
R1, T1, R2, T2, Cc = 1e6, 300.0, 3e6, 100.0, 1e-10
Rt = R1 + R2
Teff = (R1 * T1 + R2 * T2) / Rt
close(Teff, 150.0, 1e-12, name="Teff")
var_q = linalg.solve_continuous_lyapunov(np.array([[-1 / (Rt * Cc)]]),
                                         -np.array([[2 * kB * (T1 * R1 + T2 * R2) / Rt**2]]))[0, 0]
close(var_q, Cc * kB * Teff, 1e-10, name="two resistors")
close(np.sqrt(var_q) / Cc, 4.55e-6, 2e-3, name="two resistor rms")
close(4 * kB * Teff * Rt, 3.31e-14, 2e-3, name="two resistor S0")

# ---- 折り返し ----
th_, s2, Dt = 3.0, 0.8, 0.4
a = np.exp(-th_ * Dt)
SD = lambda f: 2 * Dt * s2 * (1 - a**2) / (1 - 2 * a * np.cos(2 * np.pi * f * Dt) + a**2)
for f in (0.0, 0.5, 1.0, 1.25):
    N = 200000
    nn = np.arange(-N, N + 1)
    g_ = np.abs(f + nn / Dt)
    tail = 4 * s2 * th_ / (2 * np.pi) ** 2 * 2 * Dt / (N + 0.5)
    close(np.sum(S_ou(g_)) + tail, SD(f), 5e-6, name=f"alias {f}")
    k_ = np.arange(1, 200)
    close(2 * Dt * s2 * (1 + 2 * np.sum(a**k_ * np.cos(2 * np.pi * f * k_ * Dt))), SD(f), 1e-10, name="series")
close(integrate.quad(SD, 0, 1 / (2 * Dt))[0], s2, 1e-10, name="alias area")
r = lambda dt: (2 * dt * s2 * (1 - np.exp(-th_ * dt)) / (1 + np.exp(-th_ * dt))) / S_ou(1 / (2 * dt))
close(r(1e-4), np.pi**2 / 4, 1e-4, name="pi^2/4")
# 露光：共分散の2重積分
w_ = 0.3
var_blur = integrate.dblquad(lambda u, v: s2 * np.exp(-th_ * abs(u - v)), 0, w_, 0, lambda v: v)[0] * 2 / w_**2
close(var_blur, s2 * 2 * (th_ * w_ - 1 + np.exp(-th_ * w_)) / (th_ * w_) ** 2, 1e-8, name="blur var")
blur_area = integrate.quad(lambda f: S_ou(f) * np.sinc(f * w_) ** 2, 0, 400, limit=2000)[0]
close(blur_area, var_blur, 1e-4, name="blur spectrum")
close(2 * (th * 0.002 - 1 + np.exp(-th * 0.002)) / (th * 0.002) ** 2, 0.932, 2e-3, name="blur num")

# ---- 環の模型：原田・佐々 ----
for F, U0 in [(1.5, 2.0), (0.0, 2.0), (1.5, 0.0), (4.0, 2.0)]:
    r_ = Ring(F, U0)

    def dev(w):
        C, R_ = r_.spectra(w)
        return C - R_

    W = 300.0
    I = integrate.quad(dev, 1e-6, W, limit=800)[0] + dev(W) * W   # 尾は ω^-2
    heat = r_.vs**2 + I / np.pi
    close(heat, r_.heat_rate(), 2e-5, 1e-7, name=f"Harada-Sasa {F} {U0}")
    r32 = Ring(F, U0, N=48)
    close(r32.vs, r_.vs, 1e-10, 1e-12, name="ring truncation")
    h = 1e-5
    dv = (Ring(F + h, U0).vs - Ring(F - h, U0).vs) / (2 * h)
    ch, rh = r_.cr_hat(0)
    close(1 + rh.real, dv, 1e-6, name="R(0) = dv/dF")
    if F == 0:
        for w in (0.3, 2.0, 9.0):
            C, R_ = r_.spectra(w)
            close(C, R_, 1e-10, name="FDT on ring")
r_ = Ring(1.5, 2.0)
ch, rh = r_.cr_hat(0)
close(r_.vs, 0.7435, 1e-4, name="vs")
close(1 + ch.real, 1.3415, 1e-4, name="Deff")
close(1 + rh.real, 0.9247, 1e-4, name="mobility")
close(r_.heat_rate() - r_.vs**2, 0.5625, 1e-3, name="violation part")

# ---- 2次元の回る線形系 ----
th_, w0, Dn = 1.7, 0.9, 0.6
Am = np.array([[-th_, -w0], [w0, -th_]])
c0 = -(Dn / th_) * Am @ Am
r0 = Am
close(np.trace(c0) - Dn * np.trace(r0), 2 * Dn * w0**2 / th_, 1e-12, name="2d violation")
Sig = linalg.solve_continuous_lyapunov(Am, -2 * Dn * np.eye(2))
close(np.trace(np.array([[0, -w0], [w0, 0]]) @ Sig @ Am.T), 2 * Dn * w0**2 / th_, 1e-12, name="2d work")
# 周波数の積分でも
dv = lambda w: 0.0
def dev2(w):
    M = np.linalg.inv(-1j * w * np.eye(2) - Am)          # ∫0^∞ e^{iωt} e^{At} dt
    ch = -(Dn / th_) * np.trace(Am @ Am @ M)
    rh = np.trace(Am @ M)
    return float(np.real(2 * ch - 2 * Dn * rh))
I = integrate.quad(dev2, 0, 2000, limit=1000)[0] + dev2(2000.0) * 2000
close(I / np.pi, 2 * Dn * w0**2 / th_, 1e-4, name="2d spectral")

# ---- 演習の数値 ----
g2 = 6 * np.pi * 1e-3 * 1e-6
close(g2, 1.885e-8, 1e-3, name="A1 gamma")
close(2e-6 / (2 * np.pi * g2), 16.89, 1e-3, name="A1 fc")
close(4 * kT * g2 / 4e-12, 7.81e-17, 1e-3, name="A1 S0")
close(np.sqrt(kT / 2e-6), 45.5e-9, 1e-3, name="A1 rms")
close(4 * kT * 1e6, 1.66e-14, 2e-3, name="A3 S0")
close(1 / (2 * np.pi * 1e6 * 1e-10), 1592, 1e-3, name="A3 fc")
close(np.sqrt(kT / 1e-10), 6.44e-6, 1e-3, name="A3 rms")
close(1e-13 / 1e-6 * (1 - np.exp(-1)), 63.2e-9, 1e-3, name="A4")
Dt, rho, s2 = 0.005, 0.60, 4.0e-15
thb = -np.log(rho) / Dt
close(thb, 102.2, 1e-3, name="B2 theta")
close(kT / s2, 1.036e-6, 1e-3, name="B2 kappa")
close(s2 * thb, 4.09e-13, 1e-3, name="B2 D")
close(kT / (s2 * thb), 1.013e-8, 2e-3, name="B2 gamma")
SDn = 2 * Dt * s2 * (1 - rho) / (1 + rho)
Sx = s2 * thb / (np.pi**2 * ((thb / (2 * np.pi)) ** 2 + 100.0**2))
close(SDn, 1.0e-17, 1e-6, name="B2 SD")
close(Sx, 4.04e-18, 2e-3, name="B2 Sx")
close(SDn / Sx, 2.48, 3e-3, name="B2 ratio")

# B4: 抵抗1の両端の電圧の高周波の値、C1: 山の位置と高さ
R1, T1, R2, T2 = 1e6, 300.0, 3e6, 100.0
w = 1e9
q1 = 1 / (1 / 1e-10 - 1j * w * (R1 + R2))
h1, h2 = -1j * w * R1 * q1 - 1, -1j * w * R1 * q1
S_V1 = abs(h1) ** 2 * 4 * kB * T1 * R1 + abs(h2) ** 2 * 4 * kB * T2 * R2
close(S_V1, 4 * kB * R1 * R2 * (T1 * R2 + T2 * R1) / (R1 + R2) ** 2, 1e-5, name="B4 V1")
m_, g_, k_, kt = 2.0, 0.7, 1.5, 1.1
yy = np.linspace(0, 3, 3000001)
Q = (k_ - m_ * yy) ** 2 + g_**2 * yy
close(yy[np.argmin(Q)], k_ / m_ - g_**2 / (2 * m_**2), 1e-5, name="C1 peak")
close(4 * kt * g_ / Q.min(), 4 * kt * m_ / (g_ * (k_ - g_**2 / (4 * m_))), 1e-8, name="C1 height")

# ---- 例題5.1の数値、破れの周波数の分布 ----
S0 = 4 * kT * g / kap**2
close(S0, 1.56e-16, 3e-3, name="Ex1 S0")
close(D, 4.40e-13, 2e-3, name="Ex1 D")
S1k = D / (np.pi**2 * (fc**2 + 1000.0**2))
close(S1k, 4.46e-20, 3e-3, name="Ex1 S(1kHz)")
close(S0 / S1k, 3500, 1e-2, name="Ex1 ratio")
close(1 / (2 * (th * 0.002 - 1 + np.exp(-th * 0.002)) / (th * 0.002) ** 2) - 1, 0.073, 2e-2, name="blur kappa 7%")


def _dev(w):
    C, R_ = r_.spectra(w)
    return C - R_


tot = np.pi * (r_.heat_rate() - r_.vs**2)
frac = lambda W: integrate.quad(_dev, 1e-6, W, limit=800)[0] / tot
close(frac(3.0), 0.91, 1e-2, name="violation below 3")
close(frac(r_.vs), 0.35, 2e-2, name="violation below vs")

# ---- 演習B5・C3：ガウス求積で直接 ----
zz, ww = np.polynomial.hermite_e.hermegauss(80)
ww = ww / ww.sum()
th_, Dn, gm, x0, t = 1.3, 0.9, 0.7, 0.8, 0.6
kap_, mu_t = th_ * gm, x0 * np.exp(-th_ * t)
var_t = Dn / th_ * (1 - np.exp(-2 * th_ * t))
m2 = lambda eps: ww @ (mu_t + eps * (1 - np.exp(-th_ * t)) / kap_ + np.sqrt(var_t) * zz) ** 2
# (X_t, W_t) の共分散から E[X_t^2 W_t]/(γ√(2D))
cov_xw = np.sqrt(2 * Dn) * (1 - np.exp(-th_ * t)) / th_
B5 = 2 * mu_t * cov_xw / (gm * np.sqrt(2 * Dn))
close((m2(1e-5) - m2(-1e-5)) / 2e-5, B5, 1e-6, name="B5 direct")
close(B5, 2 * x0 * np.exp(-th_ * t) * (1 - np.exp(-th_ * t)) / kap_, 1e-12, name="B5 form")
k, s2, v0, s = 1.7, Dn / th_, 2.0, 0.4
beta_ = 1 / (gm * Dn)
vt = lambda u: s2 + (v0 - s2) * np.exp(-2 * th_ * u)


def Ecorr(t_, s_):
    """E[sin(k X_t) X_s] を2次元の求積で。"""
    cov = np.array([[vt(t_), vt(s_) * np.exp(-th_ * (t_ - s_))], [vt(s_) * np.exp(-th_ * (t_ - s_)), vt(s_)]])
    Lc = np.linalg.cholesky(cov)
    a_, b_ = np.meshgrid(zz, zz, indexing="ij")
    xt = Lc[0, 0] * a_
    xs = Lc[1, 0] * a_ + Lc[1, 1] * b_
    return np.sum(np.outer(ww, ww) * np.sin(k * xt) * xs)


d = 1e-5
phi_ = k / gm * np.exp(-k**2 * vt(t) / 2) * np.exp(-th_ * (t - s))
diff = beta_ * (Ecorr(t, s + d) - Ecorr(t, s - d)) / (2 * d) - phi_
close(diff, k / gm * np.exp(-k**2 * vt(t) / 2) * (1 - v0 / s2) * np.exp(-th_ * (t + s)), 1e-6, name="C3 (4)")
# 定常な場合の応答を相関の微分で
Est = lambda u: np.sum(np.outer(ww, ww) * np.sin(k * np.sqrt(s2) * (np.exp(-th_ * u) * np.meshgrid(zz, zz, indexing="ij")[0]
                       + np.sqrt(1 - np.exp(-2 * th_ * u)) * np.meshgrid(zz, zz, indexing="ij")[1]))
                       * np.sqrt(s2) * np.meshgrid(zz, zz, indexing="ij")[0])
close(-beta_ * (Est(0.5 + d) - Est(0.5 - d)) / (2 * d), k / gm * np.exp(-k**2 * s2 / 2) * np.exp(-th_ * 0.5), 1e-6, name="C3 (2)")

print(f"check_ch05: {N_OK} 件すべて一致")
