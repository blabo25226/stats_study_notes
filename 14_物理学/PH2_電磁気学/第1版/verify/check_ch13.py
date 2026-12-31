"""第13章の検算。本文と解答の数値・恒等式・反例・図の点を、別の方法でも確かめる。不一致なら非0で終わる。"""
import pathlib
import numpy as np
import sympy as sp

from fig_ch13 import e_eq_amp, N_TH, N_R, LAM, OMEGA, P0

C0 = 2.99792458e8
EPS0 = 8.8541878188e-12
MU0 = 1.0 / (EPS0 * C0 ** 2)
E_CHARGE = 1.602176634e-19
ME = 9.1093837e-31
A0 = 5.29177210903e-11  # 説明用（本文と同じ桁の計算に使う）


def close(a, b, tol=1e-6, what="", absolute=False):
    """相対誤差で判定する。absolute=True か b=0 のときだけ絶対誤差。"""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    err = np.max(np.abs(a - b))
    scale = np.max(np.abs(b))
    if absolute or scale == 0.0:
        scale = 1.0
    assert err <= tol * scale, (what, a, b, err)


# 角度積分 ∫ sin^2θ dΩ = 8π/3
th = np.linspace(0, np.pi, 20001)
integ = np.trapz(np.sin(th) ** 3, th) * 2 * np.pi
close(integ, 8 * np.pi / 3, 1e-6, "sin2 integral")

# 双極子の平均電力とラーモア（調和振動）
# 放射場 eq:13-far の流束を球面と1周期で数値積分した値、点電荷の加速度を数値微分して
# ラーモアの公式に入れた値を、本文の式 μ0 p0^2 ω^4/(12πc) と比べる
# 合格の基準（実行前に固定）：どちらも相対 1e-6 以内。
p0, w = 1.3e-30, 3.5e15
z0 = 1.0e-11
q = p0 / z0
P_dip = MU0 * p0 ** 2 * w ** 4 / (12 * np.pi * C0)
T0 = 2 * np.pi / w
tt = np.arange(64) * T0 / 64  # 1周期の等間隔の点
h_t = T0 / 20000


def ddz(t):
    zf = lambda s_: z0 * np.cos(w * s_)
    return (zf(t + h_t) - 2 * zf(t) + zf(t - h_t)) / h_t ** 2


acc = ddz(tt)
close(q ** 2 * np.mean(acc ** 2) / (6 * np.pi * EPS0 * C0 ** 3), P_dip, 1e-6, "larmor vs dipole")
r_s = 3.0
th_s = np.linspace(0, np.pi, 4001)
nhat = np.stack([np.sin(th_s), np.zeros_like(th_s), np.cos(th_s)], axis=1)
flux = 0.0
for a_t in acc:
    Bv = MU0 / (4 * np.pi * C0 * r_s) * np.cross(np.array([0.0, 0.0, q * a_t]), nhat)
    Ev = C0 * np.cross(Bv, nhat)
    Sr = np.sum(np.cross(Ev, Bv) * nhat, axis=1) / MU0
    flux += np.trapz(Sr * np.sin(th_s), th_s) * 2 * np.pi * r_s ** 2
close(flux / len(acc), P_dip, 1e-6, "far-field flux vs dipole")

# 定理13.7 の場を、ポテンシャル eq:10-diplorenz の記号微分から作り直して比べる
# 合格の基準（実行前に固定）：差が記号の上で 0。
rs, ts, cs, ths = sp.symbols("r t c theta", positive=True)
e0, m0 = sp.symbols("e0 m0", positive=True)
pf = sp.Function("p")
s_ = sp.Symbol("s")
pr = pf(ts - rs / cs)
d1 = sp.diff(pf(s_), s_).subs(s_, ts - rs / cs).doit()
d2 = sp.diff(pf(s_), s_, 2).subs(s_, ts - rs / cs).doit()
dp = sp.diff(pr, ts)
phi = sp.cos(ths) / (4 * sp.pi * e0) * (pr / rs ** 2 + dp / (cs * rs))
Az = m0 * dp / (4 * sp.pi * rs)
Ar, Ath = Az * sp.cos(ths), -Az * sp.sin(ths)
Er = -sp.diff(phi, rs) - sp.diff(Ar, ts)
Eth = -sp.diff(phi, ths) / rs - sp.diff(Ath, ts)
Bph = (sp.diff(rs * Ath, rs) - sp.diff(Ar, ths)) / rs
ddp = sp.diff(pr, ts, 2)
for got, want in [
    (Er, 2 * sp.cos(ths) / (4 * sp.pi * e0) * (pr / rs ** 3 + dp / (cs * rs ** 2))),
    (Eth, sp.sin(ths) / (4 * sp.pi * e0) * (pr / rs ** 3 + dp / (cs * rs ** 2) + ddp / (cs ** 2 * rs))),
    (Bph, m0 * sp.sin(ths) / (4 * sp.pi) * (dp / rs ** 2 + ddp / (cs * rs))),
]:
    diff = (got - want).subs(m0, 1 / (e0 * cs ** 2))
    assert sp.simplify(diff.doit()) == 0, sp.simplify(diff.doit())

# 静電双極子：2つの点電荷の電位を数値微分して、軸と赤道の場を比べる
# 合格の基準（実行前に固定）：E_軸=2p/(4πε0 r^3)、E_赤道=-p/(4πε0 r^3) に相対 1e-4 以内（c=ε0 の単位は 4πε0=1）。
def phi2(x, z, d=1e-3):
    return (1 / np.hypot(x, z - d / 2) - 1 / np.hypot(x, z + d / 2)) / d  # p=1


h_ = 1e-4
rn = 0.5
E_axis = -(phi2(0.0, rn + h_) - phi2(0.0, rn - h_)) / (2 * h_)
E_eq = -(phi2(rn, h_) - phi2(rn, -h_)) / (2 * h_)
close(E_axis * rn ** 3 / 2, 1.0, 1e-4, "static axis")
close(E_eq * rn ** 3, -1.0, 1e-4, "static equator")

# トムソン断面積 (8π/3) r_e^2
re = E_CHARGE ** 2 / (4 * np.pi * EPS0 * ME * C0 ** 2)
sig_T = 8 * np.pi / 3 * re ** 2
close(re, 2.8179403262e-15, 1e-8, "classical radius")
close(sig_T, 6.6524587321e-29, 1e-8, "thomson")

# 電子の τ = e^2/(6π ε0 m c^3)
# 本文に書いた値で計算する
tau = (1.602e-19) ** 2 / (6 * np.pi * 8.854e-12 * 9.109e-31 * (2.998e8) ** 3)
assert 6.25e-24 < tau < 6.35e-24, tau  # 2桁で 6.3e-24

# 古典原子の潰れ時間 a0^3/(4 re^2 c)
t_col = A0 ** 3 / (4 * re ** 2 * C0)
assert 1.5e-11 < t_col < 1.7e-11, t_col

# 暴走解：a - τ da/dt = 0 を RK4 で解き、a0 exp(t/τ) と比べる
# 合格の基準（実行前に固定）：相対 1e-8 以内。
tau_s, a0s, T_, n_ = 0.2, 1.5, 0.4, 2000
a_, h_ = a0s, T_ / n_
for _ in range(n_):
    k1 = a_ / tau_s
    k2 = (a_ + h_ * k1 / 2) / tau_s
    k3 = (a_ + h_ * k2 / 2) / tau_s
    k4 = (a_ + h_ * k3) / tau_s
    a_ += h_ * (k1 + 2 * k2 + 2 * k3 + k4) / 6
close(a_ / (a0s * np.exp(T_ / tau_s)), 1.0, 1e-8, "runaway")

# 前加速：有界な解 a(t)=(1/τ)∫_t^∞ exp((t-s)/τ) F(s)/m ds を数値積分し（F/m は t>0 で 1）、
# 本文の t<0 の (f/m)exp(t/τ) と t>0 の f/m に比べる
# 合格の基準（実行前に固定）：絶対誤差 1e-6 以内。
for t_ in [-0.6, -0.2, 0.3]:
    s0 = max(t_, 0.0)
    ss = np.linspace(s0, s0 + 40 * tau_s, 400001)
    got = np.trapz(np.exp((t_ - ss) / tau_s), ss) / tau_s
    close(got, np.exp(min(t_, 0.0) / tau_s), 1e-6, f"preacc {t_}", absolute=True)

# 球対称な電荷の外の場：半径 b の一様な球面電荷を角度で数値積分し、点電荷の場と比べる
# 合格の基準（実行前に固定）：b=0.3, 0.8 の両方で、r=1.5 の場が Q/r^2（4πε0=1）に相対 1e-6 以内。
mu_ = np.linspace(-1, 1, 200001)
for b_ in [0.3, 0.8]:
    r_ = 1.5
    d2_ = r_ ** 2 + b_ ** 2 - 2 * r_ * b_ * mu_
    Er_ = np.trapz((r_ - b_ * mu_) / d2_ ** 1.5, mu_) / 2
    close(Er_ * r_ ** 2, 1.0, 1e-6, f"shell field b={b_}")

# 散乱断面積の極限
# 基準の変更：以前の close は |b|<1 で絶対誤差になっていたので相対誤差に直した。
# レイリー極限の先頭の補正は約 2(ω/ω0)^2 なので、ω/ω0 を 0.05 から 0.02 に、許容を相対 1e-3 にした
# （実行前に固定）。
def sigma(ww, w0, gam, re):
    return (8 * np.pi / 3) * re ** 2 * ww ** 4 / ((w0 ** 2 - ww ** 2) ** 2 + gam ** 2 * ww ** 2)

re_u = 1.0
close(sigma(50.0, 1.0, 0.1, re_u), 8 * np.pi / 3 * re_u ** 2, 2e-3, "thomson limit")
# ω≪ω0：σ ≈ (8π/3) re^2 (ω/ω0)^4
wsmall = 0.02
ray = (8 * np.pi / 3) * re_u ** 2 * (wsmall / 1.0) ** 4
close(sigma(wsmall, 1.0, 0.01, re_u), ray, 1e-3, "rayleigh limit")
# 青と赤：振動数は波長に反比例。固有振動数を青の100倍、γ=0 とした断面積の比を本文の (13/9)^4≈4.35 と比べる
# 合格の基準（実行前に固定）：相対 2e-4 以内。
w_blue, w_red = 1 / 450, 1 / 650
ratio = sigma(w_blue, 100 * w_blue, 0.0, re_u) / sigma(w_red, 100 * w_blue, 0.0, re_u)
close(ratio, (13 / 9) ** 4, 2e-4, "blue red")
assert 4.35 < ratio < 4.36

# 定理13.13：振動子の運動方程式を時間積分して定常応答を作り、散乱電力/入射の強さを eq:13-sigma と比べる
# 単位は q=m=c=ε0=1（μ0=1）。合格の基準（実行前に固定）：相対 1e-6 以内。
w0, gam, ww, E0 = 2.0, 0.3, 1.7, 1.0
dt = 2 * np.pi / ww / 2000
y = np.array([0.0, 0.0])


def rhs(t, y):
    return np.array([y[1], E0 * np.cos(ww * t) - gam * y[1] - w0 ** 2 * y[0]])


acc2 = []
nper = 100  # 過渡項 exp(-γt/2) は 100 周期後に 1e-23 以下
for i in range(2000 * (nper + 1)):
    t_ = i * dt
    k1 = rhs(t_, y)
    k2 = rhs(t_ + dt / 2, y + dt * k1 / 2)
    k3 = rhs(t_ + dt / 2, y + dt * k2 / 2)
    k4 = rhs(t_ + dt, y + dt * k3)
    if i >= 2000 * nper:
        acc2.append(k1[1] ** 2)
    y = y + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
P_sc = np.mean(acc2) / (6 * np.pi)  # ラーモア q^2 a^2/(6π ε0 c^3)
I_in = E0 ** 2 / 2
re1 = 1 / (4 * np.pi)
close(P_sc / I_in / sigma(ww, w0, gam, re1) , 1.0, 1e-6, "sigma from ode")
# 散乱の偏光：無偏光の入射（z 向き）を偏光角 ψ の平均で表し、放射場の向き (p×n)×n を
# ベクトル積で計算する。合格の基準（実行前に固定）：直角（θ=90°）の偏光度が 1、θ=60° で
# sin^2θ/(1+cos^2θ)=0.6 に、どちらも絶対 1e-12 以内。
def pol_degree(theta):
    nvec = np.array([np.sin(theta), 0.0, np.cos(theta)])
    e1 = np.array([0.0, 1.0, 0.0])          # 散乱面に垂直
    e2 = np.cross(nvec, e1)                 # 散乱面内で n に垂直
    I1 = I2 = 0.0
    for psi in np.arange(360) * np.pi / 180:
        pvec = np.array([np.cos(psi), np.sin(psi), 0.0])
        Ev = np.cross(np.cross(pvec, nvec), nvec)
        I1 += np.dot(Ev, e1) ** 2
        I2 += np.dot(Ev, e2) ** 2
    return (I1 - I2) / (I1 + I2)


close(pol_degree(np.pi / 2), 1.0, 1e-12, "pol90", absolute=True)
close(pol_degree(np.pi / 3), 0.6, 1e-12, "pol60", absolute=True)

# 減衰：dI/dx=-nσI を RK4 で解き、eq:13-att の I0 exp(-nσx) と比べる
# 合格の基準（実行前に固定）：相対 1e-8 以内。
n, sig, x, I0 = 1.0e5, 1.0e-6, 3.0, 2.0
I, hx = I0, x / 100
for _ in range(100):
    k1 = -n * sig * I
    k2 = -n * sig * (I + hx * k1 / 2)
    k3 = -n * sig * (I + hx * k2 / 2)
    k4 = -n * sig * (I + hx * k3)
    I += hx * (k1 + 2 * k2 + 2 * k3 + k4) / 6
close(I, I0 * np.exp(-n * sig * x), 1e-8, "attenuation ode")

# 図の点数。角度分布は、放射場の向き (p×n)×n の大きさの2乗（p は z 向き）が sin^2θ になることを
# ベクトル積で確かめる。合格の基準（実行前に固定）：絶対 1e-12 以内。
assert N_TH == 361 and N_R == 400
th_f = np.linspace(0, np.pi, N_TH)
n_f = np.stack([np.sin(th_f), np.zeros(N_TH), np.cos(th_f)], axis=1)
E_f = np.cross(np.cross(np.array([0.0, 0.0, 1.0]), n_f), n_f)
close(np.sum(E_f ** 2, axis=1), np.sin(th_f) ** 2, 1e-12, "pattern", absolute=True)
r_test = np.array([0.05, 1.0, 10.0])
vals = e_eq_amp(r_test)
assert np.all(np.isfinite(vals))
# 遠い所では k^2/r が主
k = 2 * np.pi / LAM
far = P0 * k ** 2 / 10.0
close(e_eq_amp(np.array([10.0]))[0], far, 0.05, "far field")
# 近い所では 1/r^3 が主
near = P0 / 0.05 ** 3
close(e_eq_amp(np.array([0.05]))[0], near, 0.15, "near field")

# グリーン関数：原点以外で動径の球面波 f(t-r/c)/r は波動方程式をみたす（差分）
c = 1.0
def fwave(r, t):
    s = t - r / c
    return np.exp(-((s - 1.0) ** 2) / 0.05) / r

r0, t0, h = 1.7, 2.4, 1e-4
# 動径ラプラシアン (1/r) ∂_r^2 (r u)
def ru(r, t):
    return r * fwave(r, t)

lap = (ru(r0 + h, t0) - 2 * ru(r0, t0) + ru(r0 - h, t0)) / h ** 2 / r0
utt = (fwave(r0, t0 + h) - 2 * fwave(r0, t0) + fwave(r0, t0 - h)) / h ** 2
close(lap, utt / c ** 2, 2e-4, "wave outside origin")

# 1次元：通り過ぎた後も残る（M6 命題4.24(c)）。u_tt=c^2 u_xx、u(x,0)=0、u_t(x,0)=exp(-x^2) を
# 蛙跳びの差分で解き、原点の値を ∫h/(2c)=√π/(2c) と比べる
# 合格の基準（実行前に固定）：c=2、時刻6で、相対 1e-3 以内。
c2, dx, dt1, T1d = 2.0, 0.01, 0.0025, 6.0
xg = np.arange(-3000, 3001) * dx
hv = np.exp(-xg ** 2)
lam2 = (c2 * dt1 / dx) ** 2
prev = np.zeros_like(xg)
cur = dt1 * hv
cur[1:-1] += dt1 * (c2 * dt1) ** 2 / 6 * (hv[2:] - 2 * hv[1:-1] + hv[:-2]) / dx ** 2
for _ in range(int(round(T1d / dt1)) - 1):
    nxt = np.zeros_like(cur)
    nxt[1:-1] = 2 * cur[1:-1] - prev[1:-1] + lam2 * (cur[2:] - 2 * cur[1:-1] + cur[:-2])
    prev, cur = cur, nxt
close(cur[3000] / (np.sqrt(np.pi) / (2 * c2)), 1.0, 1e-3, "1d after")

# 数値実験の表の値（sim の出力と一致すること。再計算は sim 側）
# ここでは双極子電力の式だけ再確認
d = 0.05
I0 = 1.0
p0n = I0 * d / (1j * OMEGA)
Pd = (np.abs(p0n) ** 2) * OMEGA ** 4 / (12.0 * np.pi)
close(Pd, 2.61799387799e-3, 1e-8, "Pdip 0.05")

# 逆向きの2つの双極子（間隔 d、観測の向き n）：遅れの差を入れた和が 1 個の 2 sin(ω n・d/2c) 倍で、
# ω d/c 倍以下（演習13.6の解答）
# 合格の基準（実行前に固定）：振幅の比が 2|sin(k d cosθ/2)| に絶対 1e-12 以内で、k d 以下。
kd = 2 * np.pi * 0.05
for th_ in np.linspace(0, np.pi, 13):
    ph_ = kd * np.cos(th_) / 2
    amp = np.abs(np.exp(1j * ph_) - np.exp(-1j * ph_))
    close(amp, 2 * np.abs(np.sin(ph_)), 1e-12, "antiparallel")
    assert amp <= kd + 1e-15

# 例題・演習の電力
P_rei = MU0 * (1.0e-10) ** 2 * (2.0e8) ** 4 / (12 * np.pi * C0)
close(P_rei, 1.8e-3, 0.05, "reidai power")
P_a1 = MU0 * (2.0e-11) ** 2 * (3.0e8) ** 4 / (12 * np.pi * C0)
close(P_a1, 3.6e-4, 0.05, "A1 power")

# 有限の半径の流束 eq:13-flux を、場の式から数値で作った値と比べる（c=μ0=ε0=1）
def flux_num(R, u, p0=1.0, w=2 * np.pi):
    p, d1, d2 = p0 * np.cos(w * u), -p0 * w * np.sin(w * u), -p0 * w ** 2 * np.cos(w * u)
    thv = np.linspace(0, np.pi, 4001)
    Et = np.sin(thv) / (4 * np.pi) * (p / R ** 3 + d1 / R ** 2 + d2 / R)
    Bp = np.sin(thv) / (4 * np.pi) * (d1 / R ** 2 + d2 / R)
    return np.trapz(Et * Bp * 2 * np.pi * R ** 2 * np.sin(thv), thv)


Pm = (2 * np.pi) ** 4 / (12 * np.pi)
us = np.arange(4000) / 4000.0
for R in [0.01, 0.05, 0.16, 1.0, 10.0]:
    vals = np.array([flux_num(R, u) for u in us[::10]])
    close(vals.mean() / Pm, 1.0, 1e-6, f"mean flux R={R}")
    x = 2 * np.pi * R
    form = 1 + (1 - 2 / x ** 2) * np.cos(4 * np.pi * us[::10]) + (2 / x - 1 / x ** 3) * np.sin(4 * np.pi * us[::10])
    close(vals / Pm, form, 1e-6, f"flux formula R={R}")
    if R == 0.01:
        assert 3900 < vals.max() / Pm < 4100 and vals.min() < 0

# |E_θ| = sqrt(1-(kr)^2+(kr)^4)/r^3
rr_ = np.array([0.05, 0.1, 0.16, 1.0, 5.0])
x_ = 2 * np.pi * rr_
close(e_eq_amp(rr_), np.sqrt(1 - x_ ** 2 + x_ ** 4) / rr_ ** 3, 1e-12, "Etheta amp")

# 定理13-A の反例の型：輪の定常電流は ∫J=0 だが A は 0 でない
ph_ = np.linspace(0, 2 * np.pi, 2000, endpoint=False)
src_ = np.stack([np.cos(ph_), np.sin(ph_), np.zeros_like(ph_)], 1) * 0.5
J_ = np.stack([-np.sin(ph_), np.cos(ph_), np.zeros_like(ph_)], 1) * (2 * np.pi * 0.5 / len(ph_))
assert np.abs(J_.sum(0)).max() < 1e-12
obs_ = np.array([3.0, 0.0, 0.0])
R_ = np.linalg.norm(obs_ - src_, axis=1)
A_ = (J_ / R_[:, None]).sum(0)
assert np.linalg.norm(A_) > 0.05
K0_ = np.linalg.norm(J_, axis=1).sum()
assert np.linalg.norm(A_) <= (2 * 0.5 / 3.0) * K0_ / 3.0  # eq:13-Alead の上界（定常なので K1=0）

# 古典原子：dr/dt = -(4/3) re^2 c / r^2 と、1周で失う割合
re_, c_, a_ = 2.8e-15, 3.0e8, 5.3e-11
T1 = 2 * np.pi * np.sqrt(a_ ** 3 / (re_ * c_ ** 2))
assert 1.45e-16 < T1 < 1.6e-16
assert 2.5e-6 < 4 / 3 * re_ ** 2 * c_ * T1 / a_ ** 3 < 3.5e-6

# 夕方の例
assert abs(np.exp(-0.5) - 0.61) < 0.005 and abs(np.exp(-4.35 * 0.5) - 0.11) < 0.005

print("check_ch13: all asserts passed")
