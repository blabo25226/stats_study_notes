"""第5章の検算。本文と解答の数値、恒等式、反例を、差分・数値積分・方程式の数値解で確かめる。乱数は使わない。

使い方: python verify/check_ch05.py   （不一致があれば AssertionError で非0終了）

定数の出典: k_B, N_A は SI の定義値。ファンデルワールスの定数は OpenStax Chemistry 2e の 9.6 節の表
（L^2 atm/mol^2 と L/mol を SI に直す）。水の α, κ_T は第1章（Jones–Harris の式）。
ゴム、磁性体、演習の気体の値は、本文の説明用の値または仮の値。
"""
import math

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

R = 1.380649e-23 * 6.02214076e23
log, sqrt = math.log, math.sqrt
count = 0


def near(x, y, rel, what):
    global count
    assert abs(x - y) <= rel * abs(y), f"{what}: {x} != {y}"
    count += 1


def ok(c, what):
    global count
    assert c, what
    count += 1


def d(f, x, h=None):
    h = h or 1e-5 * max(abs(x), 1e-3)
    return (-f(x + 2 * h) + 8 * f(x + h) - 8 * f(x - h) + f(x - 2 * h)) / (12 * h)


# ---------- ファンデルワールス気体（CO2）を、直接の差分で調べる ----------
atm = 101325.0
gas = {n: (a * atm * 1e-6, b * 1e-3) for n, a, b in (("He", 0.0342, 0.0237), ("N2", 1.39, 0.0391), ("CO2", 3.59, 0.0427))}
a, b = gas["CO2"]
near(a, 0.364, 1e-3, "a_CO2")
CV = 28.8
p = lambda T, v: R * T / (v - b) - a / v**2
U = lambda T, v: CV * T - a / v
S = lambda T, v: CV * log(T) + R * log(v - b)
T0, v0 = 320.0, 8e-4
# dS = (dU + p dV)/T
near(d(lambda T: S(T, v0), T0), d(lambda T: U(T, v0), T0) / T0, 1e-7, "S_T")
near(d(lambda v: S(T0, v), v0), (d(lambda v: U(T0, v), v0) + p(T0, v0)) / T0, 1e-6, "S_V")
# (F) とその帰結
near(d(lambda v: S(T0, v), v0), d(lambda T: p(T, v0), T0), 1e-6, "(F)")
near(d(lambda v: U(T0, v), v0), T0 * d(lambda T: p(T, v0), T0) - p(T0, v0), 1e-5, "(a)")
vof = lambda T, pp: brentq(lambda v: p(T, v) - pp, v0 * 0.7, v0 * 1.5, xtol=1e-16)
p0 = p(T0, v0)
H_Tp = lambda T, pp: U(T, vof(T, pp)) + pp * vof(T, pp)
Cp = d(lambda T: H_Tp(T, p0), T0, 0.05)
alpha = d(lambda T: vof(T, p0), T0, 0.05) / v0
kT = -d(lambda pp: vof(T0, pp), p0, 100.0) / v0
near(Cp - CV, T0 * v0 * alpha**2 / kT, 1e-5, "(b)")
h = lambda v: 2 * a * (v - b) ** 2 / (R * v**3)
near(Cp - CV, R / (1 - h(v0) / T0), 1e-5, "vdW Cp-CV")
# (c): S 一定の v(p)
def v_S(pp, S0):
    T_of_v = lambda v: math.exp((S0 - R * log(v - b)) / CV)
    return brentq(lambda v: p(T_of_v(v), v) - pp, v0 * 0.7, v0 * 1.5, xtol=1e-16)


S0 = S(T0, v0)
kS = -d(lambda pp: v_S(pp, S0), p0, 100.0) / v0
near(kT / kS, Cp / CV, 1e-5, "(c)")
# 断熱の dT/dp と JT 係数（H 一定を直接解く）
T_of_S = lambda pp: math.exp((S0 - R * log(v_S(pp, S0) - b)) / CV)
near(d(T_of_S, p0, 100.0), T0 * v0 * alpha / Cp, 1e-5, "(dT/dp)_S")
H0 = H_Tp(T0, p0)
T_H = lambda pp: brentq(lambda T: H_Tp(T, pp) - H0, T0 - 20, T0 + 20, xtol=1e-12)
mu = d(T_H, p0, 2000.0)
near(mu, v0 * (T0 * alpha - 1) / Cp, 1e-4, "JT")
D = R * T0 * v0**3 - 2 * a * (v0 - b) ** 2
near(mu, v0 / Cp * (2 * a * (v0 - b) ** 2 - R * T0 * b * v0**2) / D, 1e-4, "JT vdW の式")
# 臨界温度、h の最大
Tc = 8 * a / (27 * R * b)
near(Tc, 304, 2e-3, "T_c")
near(h(3 * b), Tc, 1e-12, "h(3b)")
near(h(1e-3), 80.2, 2e-3, "h(1 L)")
near(1 / (1 - h(1e-3) / 300), 1.365, 1e-3, "1.365R")
# 反転曲線 (p/pc, T/Tc) 上で alpha*T=1
pc = a / (27 * b**2)
for x in (1.6, 2.0, 3.0, 6.0, 20.0):
    v = x * b
    T = 27 / 4 * (1 - 1 / x) ** 2 * Tc
    near(p(T, v) / pc, 27 * (2 * x - 3) / x**2, 1e-10, "反転曲線の p")
    ok(abs(2 * a * (v - b) ** 2 - R * T * b * v**2) < 1e-9 * a * b**2 * x**2, "反転曲線で分子が0")
xs = np.linspace(1.5, 60, 200001)
near((27 * (2 * xs - 3) / xs**2).max(), 9, 1e-8, "反転の圧力の上限")
# 表
for n, Ti, mu300, Cpm in (("He", 35, -0.10, 20.8), ("N2", 870, 0.25, 29.1), ("CO2", 2050, 0.67, 37.1)):
    aa, bb = gas[n]
    near(2 * aa / (R * bb), Ti, 0.01, n + " T_inv")
    near((2 * aa / (R * 300) - bb) / Cpm * 1e5, mu300, 0.025, n + " mu300")

# ---------- ヤコビアン、マクスウェル関係式の反例 ----------
def u(s, v, t0=1.0, p0_=1.0):
    r2 = s * s + v * v
    return t0 * s - p0_ * v + 2 * r2 + (s * v * (s * s - v * v) / r2 if r2 > 0 else 0.0)


eps = 1e-6
t = lambda s, v: (u(s + eps * 1e-2, v) - u(s - eps * 1e-2, v)) / (2 * eps * 1e-2)
pr = lambda s, v: -(u(s, v + eps * 1e-2) - u(s, v - eps * 1e-2)) / (2 * eps * 1e-2)
k = 1e-3
near((t(0, k) - t(0, -k)) / (2 * k), -1, 1e-3, "反例の (dT/dV)_S")
near(-(pr(k, 0) - pr(-k, 0)) / (2 * k), 1, 1e-3, "反例の -(dp/dS)_V")
rng_theta = np.linspace(0, 2 * np.pi, 4001)
mins = []
for th in rng_theta:
    s_, c_ = math.sin(4 * th), math.cos(4 * th)
    mins.append(np.linalg.eigvalsh(np.array([[s_ / 2, c_], [c_, -7 * s_ / 2]]))[0])
near(min(mins), -3.5, 1e-6, "ヘッセ行列の固有値の下限")
# 上の行列が、実際の2階差分と合うことを1点で
s1, v1 = 0.7, 0.3
g = lambda s, v: s * v * (s * s - v * v) / (s * s + v * v)
e = 1e-4
Hs = np.array([[(g(s1 + e, v1) - 2 * g(s1, v1) + g(s1 - e, v1)) / e**2,
                (g(s1 + e, v1 + e) - g(s1 + e, v1 - e) - g(s1 - e, v1 + e) + g(s1 - e, v1 - e)) / (4 * e * e)],
               [0, (g(s1, v1 + e) - 2 * g(s1, v1) + g(s1, v1 - e)) / e**2]])
th = math.atan2(v1, s1)
near(np.linalg.eigvalsh(np.array([[Hs[0, 0], Hs[0, 1]], [Hs[0, 1], Hs[1, 1]]]))[0],
     np.linalg.eigvalsh(np.array([[math.sin(4 * th) / 2, math.cos(4 * th)], [math.cos(4 * th), -3.5 * math.sin(4 * th)]]))[0],
     1e-4, "極座標のヘッセ行列")

# ---------- 水 ----------
v_w, al, kw = 1.81e-5, 2.07e-4, 4.6e-10
near(293 * v_w * al**2 / kw, 0.50, 0.02, "水 Cp-Cv")
near(293 * al / kw - 1e5, 1.3e8, 0.02, "水 (dU/dV)_T")
near(293 * v_w * al**2 / kw / 75.3, 0.007, 0.07, "0.7%")
rho = lambda t: ((999.83952 + 16.945176 * t - 7.9870401e-3 * t**2 - 46.170461e-6 * t**3 + 105.56302e-9 * t**4
                  - 280.54253e-12 * t**5) / (1 + 16.879850e-3 * t))
near(-d(rho, 20.0, 1e-3) / rho(20.0), al, 0.005, "alpha 20C")
near(-d(rho, 1.0, 1e-3) / rho(1.0), -5.0e-5, 0.01, "alpha 1C")
# 演習 A2, A4
p1, p2 = 1e5, 1e8
Q = 293 * quad(lambda pp: -v_w * al, p1, p2)[0]
W = quad(lambda pp: pp * v_w * kw, p1, p2)[0]
near(Q, -110, 0.01, "A2 Q")
near(W, 42, 0.02, "A2 W")
near(Q + W, -68, 0.01, "A2 dU")
near(293 * v_w * al / 75.3 * 9.9e6, 0.14, 0.04, "A4(1)")
near(274 * 1.80e-5 * -5.0e-5 / 76 * 9.9e6, -0.032, 0.02, "A4(2)")
# A3
near(sqrt(5 / 3 * 8.314 * 293 / 4.0e-3), 1.01e3, 0.005, "A3")
# B4
cpm = 293 * al**2 / (998 * kw)
near(cpm, 27, 0.02, "B4 cp-cv")
kSw = kw * (4180 - cpm) / 4180
near(kSw, 4.57e-10, 0.001, "B4 kS")
near(1 / sqrt(998 * kSw), 1481, 0.001, "B4 c_s")
near(1 / sqrt(998 * kw), 1476, 0.001, "B4 c_T")
near(1 / sqrt(998 * kSw) / (1 / sqrt(998 * kw)) - 1, 0.0033, 0.05, "B4 差")

# ---------- 空気の見積もり ----------
near(atm * 1e-3 / (R * 300), 0.0406, 0.01, "空気の mol")
near(atm * 1e-3 / (R * 300) * 20.8, 0.85, 0.01, "空気の C_V")

# ---------- 定理 5.6: 測定から S, U（ベルテロー型の気体、演習 B2） ----------
ab, bb_ = 0.4, 4e-5
pB = lambda T, v: R * T / (v - bb_) - ab / (T * v * v)
Cinf = lambda T: 20 + 0.01 * T
CVB = lambda T, v: Cinf(T) + 2 * ab / (T * T * v)
UB = lambda T, v: 20 * T + 0.005 * T * T - 2 * ab / (T * v)
SB = lambda T, v: 20 * log(T) + 0.01 * T + R * log(v - bb_) - ab / (T * T * v)
Ta, va, Tb, vb = 280.0, 1e-3, 350.0, 2.5e-3
pT = lambda T, v: d(lambda t: pB(t, v), T, 1e-2)
dS = quad(lambda t: CVB(t, va) / t, Ta, Tb)[0] + quad(lambda v: pT(Tb, v), va, vb)[0]
dU = quad(lambda t: CVB(t, va), Ta, Tb)[0] + quad(lambda v: Tb * pT(Tb, v) - pB(Tb, v), va, vb)[0]
near(dS, SB(Tb, vb) - SB(Ta, va), 1e-7, "復元 S")
near(dU, UB(Tb, vb) - UB(Ta, va), 1e-7, "復元 U")
pTT = lambda T, v: (pB(T + 0.5, v) - 2 * pB(T, v) + pB(T - 0.5, v)) / 0.25
near(CVB(Tb, va) + Tb * quad(lambda v: pTT(Tb, v), va, vb)[0], CVB(Tb, vb), 1e-4, "復元 C_V")
near(d(lambda t: UB(t, vb), Tb), CVB(Tb, vb), 1e-7, "B2 U_T")
near(d(lambda v: SB(Tb, v), vb), pT(Tb, vb), 1e-6, "B2 S_V")

# ---------- 演習 B1 ----------
a1, b1 = 0.364, 4.27e-5
data = [8.314 * T / (1e-3 - b1) - a1 / 1e-6 for T in (290, 300, 310)]
for x, y in zip(data, (2.1546e6, 2.2415e6, 2.3283e6)):
    near(x, y, 5e-5, "B1 データ")
dat = (2.1546e6, 2.2415e6, 2.3283e6)
slope = (dat[2] - dat[0]) / 20
near(slope, 8685, 1e-4, "B1 傾き")
val = 300 * slope - dat[1]
near(val, 3.64e5, 2e-3, "B1 値")
sd = sqrt((300 / 20 * 0.001 * dat[2]) ** 2 + (300 / 20 * 0.001 * dat[0]) ** 2 + (0.001 * dat[1]) ** 2)
near(sd, 4.8e4, 0.01, "B1 標準偏差")
near(sd / val, 0.13, 0.02, "B1 割合")

# ---------- 演習 B3 ----------
b3, c3 = 3.9e-5, 2.0
vv = lambda T, pp: R * T / pp + b3 - c3 / T**2
mu_num = lambda T: (T * d(lambda t: vv(t, 1e5), T, 0.01) - vv(T, 1e5)) / 29.1
near(sqrt(3 * c3 / b3), 392, 0.002, "B3 反転")
ok(mu_num(391) > 0 > mu_num(394), "B3 符号")
near(mu_num(300) * -1.0e6, -0.95, 0.005, "B3 dT")

# ---------- ゴム ----------
A0, l0 = 4.0e-3, 0.10
logr = quad(lambda lam: A0 * l0 * (lam - lam**-2) / 0.6, 1, 4)[0]
near(logr, 4.5e-3, 0.001, "断熱伸長 log")
near(300 * (math.exp(logr) - 1), 1.4, 0.04, "断熱伸長 dT")
kk = 0.20
fB = lambda T, l: A0 * T * (l / l0 - (l0 / l) ** 2) + kk * (l / l0 - 1)
l2 = 2 * l0
near(fB(300, l2) - 300 * d(lambda T: fB(T, l2), 300.0), kk, 1e-7, "B5 dU/dl")
near(quad(lambda l: kk * (l / l0 - 1), l0, l2)[0], kk * l0 / 2, 1e-9, "B5 U")
near(kk / fB(300, l2), 0.087, 0.005, "B5 割合")
near(300 * d(lambda T: fB(T, l2), 300.0) / 0.6, 3.5, 1e-6, "B5 dT/dl")

# ---------- 磁性体 ----------
Cc, Bi = 1.0, 0.01
Sm = lambda T, B: -Cc * (B * B + Bi * Bi) / (2 * T * T)
T2 = brentq(lambda T: Sm(T, 0.0) - Sm(4.0, 0.5), 1e-3, 4.0, xtol=1e-14)
near(T2, 0.08, 1e-3, "断熱消磁の温度")
near(9.3e-24 * 0.5 / (1.380649e-23 * 4), 0.084, 0.01, "mB/kT")
Mm = lambda T, B: Cc * B / T
near(d(lambda B: Sm(2.0, B), 0.3), d(lambda T: Mm(T, 0.3), 2.0), 1e-7, "磁性のマクスウェル")
# B6: C_M を M 一定の差分で
T6, B6 = 2.0, 0.3
M6 = Mm(T6, B6)
CB = T6 * d(lambda T: Sm(T, B6), T6)
CM = T6 * d(lambda T: Sm(T, M6 * T / Cc), T6)
near(CB - CM, Cc * B6**2 / T6**2, 1e-6, "B6")
# 図の曲線: 断熱の矢印の終点が B=0 の曲線に乗る
near(1 - 0.02266 / 0.8**2, 1 - 0.5664 / 4**2, 1e-3, "図の矢印")

# ---------- 演習 C1(4) ----------
ps, N_k = 2e5, R
p4 = lambda T, V: N_k * T / (V - N_k * T / ps)
V4, T4 = 0.05, 300.0
near(T4 * d(lambda T: p4(T, V4), T4) - p4(T4, V4), p4(T4, V4) ** 2 / ps, 1e-6, "C1 dU/dV")
Vp = lambda T, pp: T * (N_k / pp + N_k / ps)
near(Vp(T4, p4(T4, V4)), V4, 1e-12, "C1 V(T,p)")

# ---------- 演習 C2 ----------
c = 28.8 / R
a2, b2 = 0.364, 4.27e-5
u2 = lambda s, v: c * R * 300 * math.exp(s / (c * R)) * ((1e-3 - b2) / (v - b2)) ** (1 / c) - a2 / v
s_, v_ = 3.0, 1.5e-3
T_ = (u2(s_, v_) + a2 / v_) / (c * R)
near(d(lambda s: u2(s, v_), s_, 1e-3), T_, 1e-8, "C2 T")
near(-d(lambda v: u2(s_, v), v_), R * T_ / (v_ - b2) - a2 / v_**2, 1e-6, "C2 p")
v1, v2 = 1e-3, 2e-3
Tf = brentq(lambda T: (28.8 * T - a2 / v2) - (28.8 * 300 - a2 / v1), 200, 400)
near(Tf, 293.7, 2e-4, "C2(4)")
Hh = lambda T, v: 28.8 * T - a2 / v + v * (8.314 * T / (v - b2) - a2 / v**2)
near(Hh(300, v1), 10517, 1e-4, "C2(5) 始め")
Th = brentq(lambda T: Hh(T, v2) - Hh(300, v1), 200, 400)
near(Th, 291.8, 2e-4, "C2(5)")
near(2 * a2 * (v2 - b2) ** 2 / (8.314 * v2**3), 42, 0.01, "h(v2)")

# ---------- 指摘の修正で加えた内容 ----------
# 反転曲線を u=b/v で描く式
for u_ in (0.05, 1 / 3, 0.6, 2 / 3):
    x = 1 / u_
    near(27 * u_ * (2 - 3 * u_), 27 * (2 * x - 3) / x**2, 1e-12, "反転曲線 u の p") if u_ < 0.66 else ok(abs(27 * u_ * (2 - 3 * u_)) < 1e-12, "下の端の p")
    near(27 / 4 * (1 - u_) ** 2, 27 / 4 * (1 - 1 / x) ** 2, 1e-12, "反転曲線 u の T")
near(27 / 4 * (1 - 2 / 3) ** 2, 0.75, 1e-12, "下の端の T")
# 低い密度の H の展開（差は圧力の2次）
def H_err(pp):
    T = 300.0
    v = brentq(lambda v_: R * T / (v_ - b) - a / v_**2 - pp, 0.5 * R * T / pp, 1.5 * R * T / pp, xtol=1e-18)
    return (-a / v + pp * v) - (R * T + (b - 2 * a / (R * T)) * pp)


near(H_err(2e4) / H_err(1e4), 4, 0.02, "H の展開")
# C2(5): 共存の範囲の気体側の端（等面積の規則、第7章）
def binodal(T):
    pf = lambda v: 8.314 * T / (v - b2) - a2 / v**2
    dp = lambda v: -8.314 * T / (v - b2) ** 2 + 2 * a2 / v**3
    s1_ = brentq(dp, 1.05 * b2, 3 * b2)
    s2_ = brentq(dp, 3 * b2, 1e-2)

    def area(ps_):
        vl = brentq(lambda v: pf(v) - ps_, b2 * 1.01, s1_)
        vg = brentq(lambda v: pf(v) - ps_, s2_, 1.0)
        return quad(pf, vl, vg)[0] - ps_ * (vg - vl), vl, vg

    ps_ = brentq(lambda q: area(q)[0], max(pf(s1_), 1e3) * 1.001, pf(s2_) * 0.999999)
    return area(ps_)[1:]


vl_, vg_ = binodal(Th)
near(vg_, 2.1e-4, 0.03, "気体側の端")
ok(vg_ < v1 < v2, "始めと終わりは気体の側")
ok(binodal(300.0)[1] < 1e-3, "300 K, 1 L/mol は気体の側")
near(R * Th / (v2 - b2) - a2 / v2**2, 1.15e6, 0.02, "C2(5) の圧力")

print(f"check_ch05: {count} 件の確認がすべて通った")
