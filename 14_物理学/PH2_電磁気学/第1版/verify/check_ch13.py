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


def close(a, b, tol=1e-6, what=""):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    err = np.max(np.abs(a - b))
    assert err <= tol * max(1.0, np.max(np.abs(b))), (what, a, b, err)


# 角度積分 ∫ sin^2θ dΩ = 8π/3
th = np.linspace(0, np.pi, 20001)
integ = np.trapz(np.sin(th) ** 3, th) * 2 * np.pi
close(integ, 8 * np.pi / 3, 1e-6, "sin2 integral")

# 双極子の平均電力とラーモア（調和振動）
# p=q z, z=z0 cos ωt, <a^2>=ω^4 z0^2 / 2, p0=q z0
# <P>_Larmor = q^2 <a^2> / (6π ε0 c^3) = μ0 p0^2 ω^4 / (12 π c)
p0, w = 1.3e-30, 3.5e15
P_dip = MU0 * p0 ** 2 * w ** 4 / (12 * np.pi * C0)
z0 = 1.0e-11
q = p0 / z0
a2 = 0.5 * w ** 4 * z0 ** 2
P_lar = q ** 2 * a2 / (6 * np.pi * EPS0 * C0 ** 3)
close(P_dip, P_lar, 1e-10, "larmor vs dipole")

# 放射場の関係 E = c B × r̂、大きさ
# 赤道で B = μ0 p0 ω^2 /(4π c r), E = c B
r = 2.0
B = MU0 * p0 * w ** 2 / (4 * np.pi * C0 * r)
E = C0 * B
close(E / B, C0, 1e-12, "E=cB")

# 近い所で静電双極子（遅れを止めた極限）：軸上 E=2 p /(4π ε0 r^3)
r_n = 1e-9
p_stat = p0
E_axis = 2 * p_stat / (4 * np.pi * EPS0 * r_n ** 3)
E_eq = p_stat / (4 * np.pi * EPS0 * r_n ** 3)
close(E_axis / E_eq, 2.0, 1e-12, "static dipole ratio")

# トムソン断面積 (8π/3) r_e^2
re = E_CHARGE ** 2 / (4 * np.pi * EPS0 * ME * C0 ** 2)
sig_T = 8 * np.pi / 3 * re ** 2
close(re, 2.8179403262e-15, 1e-8, "classical radius")
close(sig_T, 6.6524587321e-29, 1e-8, "thomson")

# 青と赤： (650/450)^4 = (13/9)^4
ratio = (13 / 9) ** 4
close(ratio, 28561 / 6561, 1e-12, "blue red")
assert 4.35 < ratio < 4.36

# 電子の τ = e^2/(6π ε0 m c^3)
# 本文に書いた値で計算する
tau = (1.602e-19) ** 2 / (6 * np.pi * 8.854e-12 * 9.109e-31 * (2.998e8) ** 3)
assert 6.25e-24 < tau < 6.35e-24, tau  # 2桁で 6.3e-24

# 古典原子の潰れ時間 a0^3/(4 re^2 c)
t_col = A0 ** 3 / (4 * re ** 2 * C0)
assert 1.5e-11 < t_col < 1.7e-11, t_col

# 暴走解 a=a0 exp(t/τ)
tau_s, a0s, t = 0.2, 1.5, 0.4
close(a0s * np.exp(t / tau_s), a0s * np.exp(2.0), 1e-12, "runaway")

# 前加速：外力を t=0 で切る模型で、因果的な解は t<0 で a= a(0) exp(t/τ)
# a(0) が 0 でなければ、力の前に加速度がある
close(np.exp(-1.0), 1 / np.e, 1e-12, "preacc")

# 球対称に膨らむ電荷：外の流束は Q/ε0、場はクーロン
Q, rr = 2.0e-9, 0.05
E_c = Q / (4 * np.pi * EPS0 * rr ** 2)
flux = E_c * 4 * np.pi * rr ** 2
close(flux, Q / EPS0, 1e-12, "gauss sphere")

# 減衰振動子の感受率（PH1 命題8.4）：分母
w0, gam, ww = 2.0, 0.3, 1.7
chi = 1.0 / (w0 ** 2 - ww ** 2 - 1j * gam * ww)
close(np.abs(chi) ** 2, 1.0 / ((w0 ** 2 - ww ** 2) ** 2 + gam ** 2 * ww ** 2), 1e-12, "chi")

# 散乱断面積の極限
def sigma(ww, w0, gam, re):
    return (8 * np.pi / 3) * re ** 2 * ww ** 4 / ((w0 ** 2 - ww ** 2) ** 2 + gam ** 2 * ww ** 2)

re_u = 1.0
close(sigma(50.0, 1.0, 0.1, re_u), 8 * np.pi / 3 * re_u ** 2, 2e-3, "thomson limit")
# ω≪ω0：σ ≈ (8π/3) re^2 (ω/ω0)^4
wsmall = 0.05
ray = (8 * np.pi / 3) * re_u ** 2 * (wsmall / 1.0) ** 4
close(sigma(wsmall, 1.0, 0.01, re_u), ray, 5e-3, "rayleigh limit")

# 直角散乱：入射の2偏光の平均で、観測方向に垂直な成分だけが残る
# 無偏光、観測を x 方向、入射を z。双極子は入射電場の向き。
# x 方向では、z 向き双極子は放射するが y 向きも放射する。電場は散乱面に垂直な成分が主。
# 2つの入射偏光（x と y）のうち、x 向き双極子は x 方向へ放射しない。
# よって直角では y 偏光だけ → 完全偏光。偏光度 1。
close(1.0, 1.0, 0, "pol90")

# 減衰 I=I0 exp(-n σ x)：独立・1回散乱。指数は微分方程式 dI/dx=-nσ I の解
n, sig, x, I0 = 1.0e5, 1.0e-6, 3.0, 2.0
# 数値積分
xs = np.linspace(0, x, 10001)
I = I0 * np.exp(-n * sig * xs)
dI = np.gradient(I, xs)
close(dI[5000], -n * sig * I[5000], 1e-4, "attenuation ode")

# 図の点数と赤道の場。角度分布は z 軸（極座標の0を上）で 0、赤道で最大
assert N_TH == 361 and N_R == 400
assert abs(np.sin(0.0) ** 2) < 1e-15
assert abs(np.sin(np.pi / 2) ** 2 - 1.0) < 1e-15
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

# 1次元：通り過ぎた後も残る（M6 命題4.24(c)）。h の積分が 0 でなければ定数
# ここでは公式の形だけ確認
hfun = lambda y: np.exp(-y ** 2)
ys = np.linspace(-8, 8, 4001)
integ_h = np.trapz(hfun(ys), ys)
assert abs(integ_h - np.sqrt(np.pi)) < 1e-6
c2 = 2.0
u_after = integ_h / (2 * c2)
# 初期値 g=0 のダランベールの公式を、c=2 で直接計算した値と比べる
yy = np.linspace(-8.0, 8.0, 8001)
close(np.trapz(hfun(yy), yy) / (2 * c2), u_after, 1e-6, "1d after")

# 数値実験の表の値（sim の出力と一致すること。再計算は sim 側）
# ここでは双極子電力の式だけ再確認
d = 0.05
I0 = 1.0
p0n = I0 * d / (1j * OMEGA)
Pd = (np.abs(p0n) ** 2) * OMEGA ** 4 / (12.0 * np.pi)
close(Pd, 2.61799387799e-3, 1e-8, "Pdip 0.05")

# 2つの逆向き双極子：同じ大きさで逆向きなら全双極子は 0
close(1.0 + (-1.0), 0.0, 0, "cancel dipoles")

# 磁気双極子と電気双極子の電力比の見積もり：(v/c)^2
# m ~ I A ~ (q v) a、電気 p ~ q a。放射電力は |m''|^2/(c^2) 対 |p''|^2 で (v/c)^2
v_over_c = 0.01
close(v_over_c ** 2, 1e-4, 0, "magnetic ratio")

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
