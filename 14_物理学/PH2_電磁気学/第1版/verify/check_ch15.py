"""第15章の数値・恒等式・反例の検算。本文の式とは別の方法（差分法、数値積分、時間積分）でも確かめる。"""
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.linalg import solve_banded
from scipy.optimize import brentq

e = 1.602176634e-19
kB = 1.380649e-23
NA = 6.02214076e23
eps0 = 8.8541878188e-12


def close(a, b, rel=1e-3, abs_=0.0):
    assert abs(a - b) <= rel * abs(b) + abs_, (a, b)


# 水の比誘電率（Malmberg と Maryott の当てはめ式、t は摂氏）
def eps_w(t):
    return 87.740 - 0.40008 * t + 9.398e-4 * t**2 - 1.410e-6 * t**3


close(eps_w(25), 78.30, 1e-4)
close(eps_w(37), 74.15, 2e-4)

T = 298.15
eps = eps_w(25) * eps0
kT = kB * T
VT = kT / e
close(VT * 1e3, 25.69, 1e-3)
lamB = e**2 / (4 * np.pi * eps * kT)
close(lamB * 1e9, 0.716, 1e-3)


def lam_D(I, eps_=eps, T_=T):
    return np.sqrt(eps_ * kB * T_ / (2 * e**2 * NA * 1000 * I))


for I, v in [(0.001, 9.61), (0.01, 3.04), (0.1, 0.961), (0.15, 0.784), (1.0, 0.304)]:
    close(lam_D(I) * 1e9, v, 2e-3)
# kappa^2 = 4 pi lamB * sum z^2 n
n015 = 0.15 * 1000 * NA
close(4 * np.pi * lamB * 2 * n015, lam_D(0.15) ** -2, 1e-9)
# デバイ球の中のイオンの数
N_D = 4 * np.pi / 3 * lam_D(0.15) ** 3 * 2 * n015
close(N_D, 0.37, 2e-2)
close(lamB / lam_D(0.15), 0.91, 1e-2)

# 37度の熱電圧とネルンスト
VT37 = kB * 310.15 / e
close(VT37 * 1e3, 26.73, 1e-3)


def nernst(z, cin, cout):
    return VT37 / z * np.log(cout / cin) * 1e3


EK, ENa, ECl = nernst(1, 140, 5), nernst(1, 12, 145), nernst(-1, 10, 110)
close(EK, -89.1, 2e-3)
close(ENa, 66.6, 2e-3)
close(ECl, -64.1, 2e-3)
ECa = nernst(2, 1e-4, 2.0)
close(ECa, 132.3, 2e-3)


# ---- 遮蔽された球の外の解を、差分法で独立に解く（無次元：kappa=1, a=1, q/(4 pi eps)=1）
def sphere_exact(r, a=1.0, k=1.0):
    return np.exp(-k * (r - a)) / ((1 + k * a) * r)


a, k, R = 1.0, 1.0, 40.0
N = 40000
h = (R - a) / N
r = a + h * np.arange(N + 1)
# u=r*phi は u''=k^2 u。r=a で phi'(a)=-1/a^2 ⇔ u'(a) - u(a)/a = -1/a
n = N  # 未知数 u_0..u_{N-1}, u_N=0
ab = np.zeros((3, n))
rhs = np.zeros(n)
ab[1, :] = -2 / h**2 - k**2
ab[0, 1:] = 1 / h**2
ab[2, :-1] = 1 / h**2
# ghost: u_{-1}=u_1-2h(u_0/a-1/a)
ab[1, 0] = -2 / h**2 - k**2 - 2 / (h * a)
ab[0, 1] = 2 / h**2
rhs[0] = -2 / (h * a)
u = solve_banded((1, 1), ab, rhs)
close(np.max(np.abs(u / r[:-1] - sphere_exact(r[:-1]))), 0.0, abs_=1e-6)
# 遮蔽する雲の全電荷は -q（q=4 pi eps の単位で 4 pi、rho=-eps k^2 phi）
Qc = -k**2 * quad(lambda s: sphere_exact(s) * 4 * np.pi * s**2, a, np.inf)[0]
close(Qc, -4 * np.pi, 1e-8)
# (H2) を外した解：微分が a で 0
w = lambda s: np.exp(k * (s - a)) * (k * a + 1) / s + np.exp(-k * (s - a)) * (k * a - 1) / s
close((w(a + 1e-5) - w(a - 1e-5)) / 2e-5, 0.0, abs_=1e-6)
assert w(20.0) > 1e6

# ---- グイ・チャップマン：ODE を遠方から逆向きに積分して確かめる
for psi0 in [1.0, 3.0]:
    X = 12.0
    u0 = np.tanh(psi0 / 4)
    pX = 4 * np.arctanh(u0 * np.exp(-X))
    sol = solve_ivp(lambda x, y: [y[1], np.sinh(y[0])], (X, 0), [pX, -2 * np.sinh(pX / 2)],
                    rtol=1e-11, atol=1e-14)
    close(sol.y[0, -1], psi0, 1e-5)
    close(-sol.y[1, -1], 2 * np.sinh(psi0 / 2), 1e-5)
    # 全体の中性：拡散層の電荷（-kappa^2 eps kT/e sinh psi の積分）= -sigma
    q = quad(lambda x: -np.sinh(4 * np.arctanh(u0 * np.exp(-x))), 0, np.inf)[0]
    close(q, -2 * np.sinh(psi0 / 2), 1e-7)
# 非対称ではない 2:2 電解質の解（演習B1）: tanh(z psi/4)=tanh(z psi0/4) e^{-kappa x}
z, psi0 = 2, 1.5
p = lambda x: 4 / z * np.arctanh(np.tanh(z * psi0 / 4) * np.exp(-x))
x0, hh = 0.7, 1e-4
close((p(x0 + hh) - 2 * p(x0) + p(x0 - hh)) / hh**2, np.sinh(z * p(x0)) / z, 1e-5)
# ψ0 の発散解：(H2)を外すと [0,∞) 全体には延びない（psi'(0)>-2 sinh(psi0/2)）
ev = lambda x, y: y[0] - 50
ev.terminal = True
s = solve_ivp(lambda x, y: [y[1], np.sinh(y[0])], (0, 100), [1.0, -0.9 * 2 * np.sinh(0.5)], events=ev, rtol=1e-9)
assert len(s.t_events[0]) == 1 and s.t_events[0][0] < 20

# グラハムの式の例：sigma=-0.1 C/m^2, c=0.1 mol/L
n01 = 0.1 * 1000 * NA
g = np.sqrt(8 * eps * kT * n01)
sig = 0.1
psi = 2 * np.arcsinh(sig / g)
close(g, 0.03708, 2e-3)
close(psi, 3.436, 2e-3)
close(psi * VT * 1e3, 88.3, 3e-3)
close(2 * sig / g * VT * 1e3, 138.6, 3e-3)
close(0.1 * np.exp(psi), 3.1, 2e-2)
psi5 = 2 * np.arcsinh(0.5 / g)
c_surface = 0.1 * np.exp(psi5)
assert c_surface > 55.5, c_surface
close(c_surface, 73, 2e-2)
close(1000 / 18.015, 55.5, 2e-3)


# ---- 流束の式（GHK）を、膜の中の NP 方程式の差分解と比べる
def B(u):
    return 1.0 if abs(u) < 1e-12 else u / np.expm1(u)


def flux(U, z, nin, nout, P=1.0):
    u = z * U
    return P * (nin * B(-u) - nout * B(u))


def flux_general(z, nin, nout, psi_of_x, D=1.0, d=1.0):
    den = quad(lambda x: np.exp(z * psi_of_x(x)), 0, d, limit=200)[0]
    return D * (nin * np.exp(z * psi_of_x(0)) - nout * np.exp(z * psi_of_x(d))) / den


def flux_fd(z, nin, nout, psi_of_x, M=4000):
    # -(e^{-z psi}(n e^{z psi})')' = 0 を差分で解き、流束を返す（D=d=1）
    x = np.linspace(0, 1, M + 1)
    h = 1 / M
    w = np.exp(-z * psi_of_x((x[:-1] + x[1:]) / 2))  # 区間の中点
    G0, G1 = np.exp(z * psi_of_x(0.0)), np.exp(z * psi_of_x(1.0))
    m = M - 1
    ab = np.zeros((3, m))
    ab[1] = -(w[:-1] + w[1:])
    ab[0, 1:] = w[1:-1]
    ab[2, :-1] = w[1:-1]
    rhs = np.zeros(m)
    rhs[0] -= w[0] * nin * G0
    rhs[-1] -= w[-1] * nout * G1
    y = solve_banded((1, 1), ab, rhs)
    Y = np.concatenate([[nin * G0], y, [nout * G1]])
    return -w[0] * (Y[1] - Y[0]) / h


U = -2.0
lin = lambda x: U * (1 - np.asarray(x))  # psi(0)=U, psi(d)=0
for z, ni, no in [(1, 140, 5), (-1, 10, 110), (2, 1e-4, 2)]:
    close(flux_general(z, ni, no, lin), flux(U, z, ni, no), 1e-7)
    close(flux_fd(z, ni, no, lin), flux(U, z, ni, no), 1e-5)

PK, PNa, PCl = 1.0, 0.05, 0.45
ions = [(1, 140, 5, PK), (1, 12, 145, PNa), (-1, 10, 110, PCl)]


def total(U, ions_):
    return sum(z * flux(U, z, ni, no, P) for z, ni, no, P in ions_)


V_root = brentq(total, -20, 20, args=(ions,))
num = PK * 5 + PNa * 145 + PCl * 10
den = PK * 140 + PNa * 12 + PCl * 110
close(num, 16.75, 1e-9)
close(den, 190.1, 1e-9)
close(V_root, np.log(num / den), 1e-9)
V_ghk = VT37 * 1e3 * V_root
close(V_ghk, -64.9, 2e-3)
V_par = (PK * EK + PNa * ENa + PCl * ECl) / (PK + PNa + PCl)
close(V_par, -76.3, 3e-3)
# 個々の流束は0でない
js = [flux(V_root, z, ni, no, P) for z, ni, no, P in ions]
assert all(abs(j) > 1e-3 for j in js)
assert js[0] > 0 and js[1] < 0  # K は外へ、Na は中へ

# 同じ価数だけなら、電場の形が違っても零電流の電位は同じ。違う価数では違う
def shape(U, kind):
    if kind == "lin":
        return lambda x: U * (1 - x)
    return lambda x: U * (1 - x**3)


def zero_V(ions_, kind):
    f = lambda U: sum(z * P * flux_general(z, ni, no, shape(U, kind)) for z, ni, no, P in ions_)
    return brentq(f, -8, 8, xtol=1e-12)


cat = [(1, 140, 5, 1.0), (1, 12, 145, 0.05)]
close(zero_V(cat, "lin"), zero_V(cat, "cubic"), 1e-7)
mix = [(1, 140, 5, 1.0), (-1, 10, 110, 2.0)]
a_, b_ = zero_V(mix, "lin"), zero_V(mix, "cubic")
print("zero-current U: uniform", a_, "nonuniform", b_, "mV", a_ * VT37 * 1e3, b_ * VT37 * 1e3)
assert abs(a_ - b_) * VT37 * 1e3 > 3

# 1価と2価：y=exp(-U) の2次方程式（演習C2）
P1, P2 = 1.0, 0.3
mono = (1, 140, 5)
di = (2, 1e-4, 2.0)
A1, B1 = P1 * mono[1], P1 * mono[2]
A2, B2 = 4 * P2 * di[1], 4 * P2 * di[2]
# (A1 - B1 y)(1+y) + A2 - B2 y^2 = 0
coef = [-(B1 + B2), A1 - B1, A1 + A2]
ys = [r.real for r in np.roots(coef) if r.real > 0]
assert len(ys) == 1
Uq = -np.log(ys[0])
close(Uq, brentq(total, -20, 20, args=([(1, 140, 5, P1), (2, 1e-4, 2.0, P2)],)), 1e-9)

# ---- 自由エネルギーが減ること（膜の充電と濃度の変化を時間積分）
Om, A = 1.0, 1.0
Cm = 0.2  # 無次元
nout = np.array([5.0, 145.0, 110.0])
zs = np.array([1, 1, -1])
Ps = np.array([PK, PNa, PCl]) * 1e-2
nin0 = np.array([140.0, 12.0, 10.0])
Nfix = np.sum(zs * nin0) * Om


def Vm(N):
    return (np.sum(zs * N) - Nfix) / Cm


def rhs(t, N):
    nin = N / Om
    V = Vm(N)
    return [-A * flux(V, z, ni, no, P) for z, ni, no, P in zip(zs, nin, nout, Ps)]


def G(N):
    return np.sum(N * (np.log(N / (Om * nout)) - 1)) + 0.5 * Cm * Vm(N) ** 2


sol = solve_ivp(rhs, (0, 2000), nin0 * Om, method="Radau", rtol=1e-10, atol=1e-12,
                t_eval=np.concatenate([[0], np.logspace(-4, 3.3, 60)]))
Gs = np.array([G(sol.y[:, i]) for i in range(sol.y.shape[1])])
assert np.all(np.diff(Gs) <= 1e-7), np.max(np.diff(Gs))
assert Gs[-1] < Gs[0] - 1
# dG/dt の恒等式
N = nin0 * Om
dN = np.array(rhs(0, N))
dGdt = (G(N + 1e-7 * dN) - G(N - 1e-7 * dN)) / 2e-7
formula = -A * sum(zz * flux(Vm(N), zz, ni, no, P) * (Vm(N) - np.log(no / ni) / zz)
                   for zz, ni, no, P in zip(zs, N / Om, nout, Ps))
close(dGdt, formula, 1e-5)

# ---- 電荷の緩和時間
D = 1e-9
tauD = lam_D(0.15) ** 2 / D
close(tauD, 6.1e-10, 2e-2)

# ---- 膜の容量とイオンの数
Cm_ = 3 * eps0 / 3e-9
close(Cm_ * 100, 0.885, 2e-3)  # μF/cm^2
a_cell = 10e-6
A_ = 4 * np.pi * a_cell**2
C_ = Cm_ * A_
Nq = C_ * 0.070 / e
close(Nq, 4.86e6, 3e-3)
NK = 140 * NA * 4 * np.pi * a_cell**3 / 3
close(NK, 3.53e11, 3e-3)
close(Nq / NK, 1.38e-5, 1e-2)
close(Nq / NK, 3 * Cm_ * 0.070 / (e * a_cell * 140 * NA), 1e-9)
close(np.sqrt(A_ / Nq) * 1e9, 16.1, 1e-2)
# 拡散層の電圧の割合
sig_m = Cm_ * 0.070
phiD = sig_m * lam_D(0.15) / eps
close(phiD * 1e3, 0.70, 2e-2)
close(Cm_ * lam_D(0.15) / eps, 0.01, 2e-2)

# ---- ケーブル
acab, Rm, rho = 1e-6, 2.0, 1.0
lam = np.sqrt(acab * Rm / (2 * rho))
tau = Rm * Cm_
ri = rho / (np.pi * acab**2)
close(lam, 1e-3, 1e-9)
close(tau * 1e3, 17.7, 2e-3)
close(ri * lam, 3.18e8, 2e-3)
close(1 / np.sqrt(ri * 2 * np.pi * acab / Rm), lam, 1e-9)
# 時間の頂点の式（lambda=tau=1の単位）を数値で
for X in [0.5, 2.0, 5.0]:
    f = lambda t: -0.5 * np.log(t) - X**2 / (4 * t) - t
    ts = np.linspace(1e-3, 10, 2000000)
    close(ts[np.argmax(f(ts))], (np.sqrt(1 + 4 * X**2) - 1) / 4, 1e-4)


# ケーブルの時間発展を差分で解き、熱核の式と比べる
def cable_num(tend=0.5, L=12.0, h=0.02, dt=2e-4):
    x = np.arange(-L, L + h / 2, h)
    t0 = 0.05
    ker = lambda t: np.exp(-x**2 / (4 * t) - t) / np.sqrt(4 * np.pi * t)
    V = ker(t0)
    m = len(x) - 2
    r_ = dt / (2 * h**2)
    ab = np.zeros((3, m))
    ab[1] = 1 + 2 * r_ + dt / 2
    ab[0, 1:] = -r_
    ab[2, :-1] = -r_
    for _ in range(int(round((tend - t0) / dt))):
        b = (1 - 2 * r_ - dt / 2) * V[1:-1] + r_ * (V[:-2] + V[2:])
        V[1:-1] = solve_banded((1, 1), ab, b)
    return np.max(np.abs(V - ker(tend)))


assert cable_num() < 1e-4

# 端を封じた長さLのケーブルの入力抵抗（無次元 coth）
Lc = 1.5
x = np.linspace(0, Lc, 3001)
Vx = np.cosh(Lc - x) / np.cosh(Lc)
I0 = -(-3 * Vx[0] + 4 * Vx[1] - Vx[2]) / (2 * (x[1] - x[0]))
close(Vx[0] / I0, 1 / np.tanh(Lc), 1e-5)

# ---- 拡散電位（演習B4）
Dp, Dm = 1.33e-9, 2.03e-9
beta = (Dp - Dm) / (Dp + Dm)
close(beta, -0.208, 2e-3)
Vdiff = -beta * VT * np.log(0.1 / 0.01) * 1e3
close(Vdiff, 12.3, 5e-3)
close(2 * Dp * Dm / (Dp + Dm), 1.607e-9, 2e-3)

# 伝導率（0.15 mol/L）と、B3の割合を数値積分で
sig_e = e**2 / kT * 0.15 * 1000 * NA * (Dp + Dm)
close(sig_e, 1.9, 1e-2)
for ka in [0.1, 1.0, 5.0]:
    f = lambda s_: (ka + s_) * np.exp(-s_)
    frac = quad(f, 0, 2)[0] / quad(f, 0, np.inf)[0]
    close(frac, (ka * (1 - np.exp(-2)) + 1 - 3 * np.exp(-2)) / (1 + ka), 1e-9)

# ---- 1次元の境界層の例（delta^2 psi''=psi）
for d_ in [0.3, 0.1, 0.05]:
    xx = np.linspace(0, 1, 20001)
    ex = np.sinh((1 - xx) / d_) / np.sinh(1 / d_)
    close(np.max(np.abs(ex - np.exp(-xx / d_))), np.exp(-1 / d_), 1e-9)

# ---- ポンプの仕事（演習C3）
VT37meV = VT37 * 1e3
W = 3 * (ENa - (-70)) + 2 * (-70 - EK)
close(W, 448, 3e-3)
close(W / VT37meV, 16.8, 3e-3)

# ---- 演習の数値
close(lamB * 1e9 / 0.17, 4.2, 1e-2)
close(VT37 / 2 * np.log(2e4) * 1e3, 132.3, 2e-3)
lamc = np.sqrt(0.5e-6 * 1.0 / (2 * 2.0))
close(lamc, 3.536e-4, 1e-3)
Rin = 2.0 / (np.pi * 0.5e-6**2) * lamc
close(Rin, 9.0e8, 2e-3)
close(1.0 * Cm_ * 1e3, 8.85, 2e-3)
ratio_axon = 2 * Cm_ * 0.070 / (e * 0.5e-6 * 140 * NA)
close(ratio_axon, 1.8e-4, 3e-2)
close(2 * np.pi * 0.5e-6 * 100e-6 * Cm_ * 0.07 / e, 1.2e6, 3e-2)

# 球の外の解（演習B3）：雲の電荷の半径方向の分布 r e^{-r} の最大は 1/kappa
rr = np.linspace(0.01, 10, 100001)
close(rr[np.argmax(rr * np.exp(-rr))], 1.0, 1e-3)

print("eps37", eps_w(37), "V_ghk", V_ghk, "V_par", V_par, "quad U", Uq * VT37 * 1e3, "ratio", ratio_axon, "Rin", Rin)
print("OK check_ch15")

# 再開後に足した確認：価数の大きさがすべて2なら、k_BT/(2e) の対数の形になる
two = [(2, 1.0, 4.0, 1.0), (-2, 3.0, 9.0, 0.5)]
V2 = brentq(total, -20, 20, args=(two,))
close(V2, 0.5 * np.log((1.0 * 4.0 + 0.5 * 3.0) / (1.0 * 1.0 + 0.5 * 9.0)), 1e-9)
# 膜電位を1個のイオンが変える量、付表の値
close(e / C_, 1.44e-8, 1e-2)
close(np.log(5.58), 1.72, 1e-3)
print("OK check_ch15 (追加分)")

# ---- 独立検証の指摘を受けて足した数値の確認
close(0.1 * np.exp(-3.44), 3.2e-3, 1e-2)  # 同符号のイオンの面での濃度
close(lamB / 0.17e-9, 4.2, 1e-2)  # 演習A1の lambda_B/b
close(2 * 4 * 1.0, 8.0)  # r=lambda_D/e での線電荷の |psi| の程度
close((-89.1 + 0.05 * 66.6 + 0.45 * (-64.1)) / 1.5, -76.4, 2e-3)  # 並列の伝導の式
print("OK check_ch15 (査読対応分)")

# ---- 3:2 のポンプで Na と K の両方を保つ定常状態（15.6節の例）
ratio = -flux(V_root, 1, 12, 145, 0.05) / flux(V_root, 1, 140, 5, 1.0)
close(ratio, 0.98, 1e-2)  # ポンプを無視した V では受動的な流れはほぼ 1:1
U32 = brentq(lambda U: 1.5 * flux(U, 1, 140, 5, 1.0) + flux(U, 1, 12, 145, 0.05), -5, -1)
close(U32, np.log(14.75 / 210.6), 1e-9)
close(VT37 * 1e3 * U32, -71.1, 2e-3)
print("OK check_ch15 (3:2 pump)")
