"""第6章の本文・解答の数値と恒等式の検査。別の方法（数値微分、数値積分、連立方程式の
数値解、常微分方程式の直接の積分、総当たり）でも同じ値になることを確かめる。
不一致があれば非0で終わる。"""
import pathlib
import re
import sys

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq

PARTS = pathlib.Path(__file__).resolve().parent.parent / "parts"
TEX = (PARTS / "ch06.tex").read_text(encoding="utf-8")

kB, e, NA, eps0 = 1.380649e-23, 1.602176634e-19, 6.02214076e23, 8.8541878128e-12
F, R, T = e * NA, kB * NA, 310.15
VT = kB * T / e
mV = 1e3
N = 0


def ok(cond, msg):
    global N
    N += 1
    if not cond:
        print("NG:", msg)
        sys.exit(1)


def close(a, b, tol, msg):
    ok(abs(a - b) <= tol, f"{msg}: {a} vs {b}")


# --- 換算とネルンスト電位 ---
close(VT * mV, 26.73, 0.005, "VT")
close(VT * np.log(10) * mV, 61.5, 0.05, "decade")
close(kB * 298.15 / e * np.log(10) * mV, 59.2, 0.05, "decade25")


def nernst(z, co, ci):
    return VT / z * np.log(co / ci)


E = {"K": nernst(1, 5, 140), "Na": nernst(1, 145, 12), "Cl": nernst(-1, 150, 8), "Ca": nernst(2, 2, 1e-4)}
for k, v in [("K", -89.1), ("Na", 66.6), ("Cl", -78.3), ("Ca", 132.3)]:
    close(E[k] * mV, v, 0.06, "E_" + k)
for arg, v in [(28, 3.332), (145 / 12, 2.492), (150 / 8, 2.931), (2e4, 9.903)]:
    close(np.log(arg), v, 5e-4, "log")
# エネルギーの図
V70 = -0.070
dG = {"K": (V70 - E["K"]), "Na": (V70 - E["Na"]), "Cl": -(V70 - E["Cl"]), "Ca": 2 * (V70 - E["Ca"])}
for k, v in [("K", 19), ("Na", -137), ("Cl", -8), ("Ca", -405)]:
    close(dG[k] * mV, v, 0.6, "dG " + k)
fig = TEX.split(r"\label{fig:06-levels}")[0]
m = re.search(r"\\foreach \\x/\\y/\\name/\\val in \{(.*?)\}\{\n", fig, re.S).group(1)
ys = [float(a) for a in re.findall(r"\d\.\d/(-?\d+\.\d+)/", m)]
for y, k in zip(ys, ["K", "Na", "Cl", "Ca"]):
    close(y, dG[k] * 10, 0.01, "level figure " + k)
close(dG["Na"] / VT, -5.1, 0.05, "Na kT")
close(dG["Ca"] / VT, -15, 0.2, "Ca kT")

# --- 容量と割合 ---
close(eps0 * 2 / 3e-9 * 1e3, 5.9, 0.02, "Cm2")
close(eps0 * 3 / 3e-9 * 1e3, 8.9, 0.1, "Cm3")
Cm = 1e-2


def frac(dV, z, c, ell):
    return Cm * dV / (z * F * c * ell)


close(frac(.07, 1, 140, 10e-6 / 3), 1.6e-5, 5e-7, "f a")
close(frac(.1, 1, 12, 5e-8), 1.7e-2, 5e-4, "f b")
close(frac(.1, 2, 1e-4, 10e-6 / 3), 16, 0.5, "f c")
# 総当たり：球の個数を直接数える
r0 = 10e-6
n_move = Cm * .07 * 4 * np.pi * r0**2 / e
n_in = 140 * NA * 4 / 3 * np.pi * r0**3
close(n_move / n_in, frac(.07, 1, 140, r0 / 3), 1e-12, "f count")

# --- 傾きの定理（数値微分）---


def I_ghk(V, z, ci, co, P):
    u = z * V / VT
    if abs(u) < 1e-9:
        return z * F * P * (ci - co)
    return z * F * P * u * (ci - co * np.exp(-u)) / (-np.expm1(-u))


rng = np.random.default_rng(1)
for _ in range(300):
    z = int(rng.choice([-2, -1, 1, 2]))
    ci, co = np.exp(rng.uniform(np.log(.1), np.log(500), 2))
    P = 1e-8
    Ei = nernst(z, co, ci)
    cstar = ci * co * np.log(co / ci) / (co - ci)
    g = z * z * F * P * cstar / VT
    h = 1e-6
    close(I_ghk(Ei + h, z, ci, co, P) - I_ghk(Ei - h, z, ci, co, P), 2 * h * g, 1e-5 * 2 * h * g, "slope")
    uE = z * Ei / VT
    a = 1 / uE - 0.5 / np.tanh(uE / 2)
    ok(abs(a) < 0.5, "h bound")
    w = 1e-3
    V = Ei + w * VT / z
    ratio = I_ghk(V, z, ci, co, P) / (g * (V - Ei))
    close(ratio, 1 + a * w, 2e-6, "linear coefficient")
    for sgn, cc in [(1, ci), (-1, co)]:
        V = sgn * 60 * VT / z
        slope = (I_ghk(V + h, z, ci, co, P) - I_ghk(V - h, z, ci, co, P)) / (2 * h)
        close(slope / (z * z * F * P * cc / VT), 1, 1e-3, "asymptotic slope")
cstar = 140 * 5 * np.log(5 / 140) / (5 - 140)
close(cstar, 17.3, 0.03, "cstar")
close(F * 1.6e-8 * cstar / VT, 1.0, 0.01, "g example")
for name, Ei, ci, co, rv, wv in [("K", E["K"], 140, 5, 1.19, .71), ("Na", E["Na"], 12, 145, 2.4, -5.1)]:
    cs = ci * co * np.log(co / ci) / (co - ci)
    g = F * 1e-8 * cs / VT
    close(I_ghk(V70, 1, ci, co, 1e-8) / (g * (V70 - Ei)), rv, 0.05, "ratio " + name)
    close((V70 - Ei) / VT, wv, 0.05, "w " + name)

# 図 fig:06-iv の座標を原稿から読んで照合
ivfig = TEX.split(r"\label{fig:06-iv}")[0].split(r"\begin{axis}")[-1]
blocks = re.findall(r"\\addplot\[(bk\w+),(\w+)\] coordinates \{(.*?)\};", ivfig, re.S)
ok(len(blocks) == 4, "iv blocks")
npts = 0
for color, style, body in blocks:
    ion = "K" if color == "bkred" else "Na"
    ci, co = (140, 5) if ion == "K" else (12, 145)
    cs = ci * co * np.log(co / ci) / (co - ci)
    g = F * 1e-8 * cs / VT
    for x, y in re.findall(r"\((-?\d+),(-?\d+\.\d)\)", body):
        V = float(x) / mV
        val = I_ghk(V, 1, ci, co, 1e-8) / g if style == "thick" else V - E[ion]
        close(val * mV, float(y), 0.06, f"iv {ion} {style} {x}")
        npts += 1
ok(npts == 2 + 2 + 21 + 23, f"iv point count {npts}")

# --- 静止膜電位、反例 ---
close((1 * E["K"] + .1 * E["Na"]) / 1.1 * mV, -74.9, 0.05, "rest")
close(Cm / 1.1 * 1e3, 9.1, 0.05, "tauV2")
close((1 * E["K"] + 5 * E["Na"]) / 6 * mV, 40.7, 0.05, "bistable")
gNa = lambda V: 0.1 if V < -0.040 else 5.0
fun = lambda V: (V - E["K"]) + gNa(V) * (V - E["Na"])
Vs_ = np.linspace(-0.15, 0.1, 250001)
vals = np.array([fun(v) for v in Vs_])
cross = Vs_[:-1][(vals[:-1] < 0) & (vals[1:] >= 0)]
ok(len(cross) == 2, "two stable states")
# 解 V(t) を直接積分
s = solve_ivp(lambda t, V: -(1 * (V - E["K"]) + .1 * (V - E["Na"]) + 3e-3) / Cm, (0, .02), [0.0], rtol=1e-11, atol=1e-13)
Vst = (E["K"] + .1 * E["Na"] - 3e-3) / 1.1
close(s.y[0, -1], Vst + (0 - Vst) * np.exp(-0.02 * 1.1 / Cm), 1e-9, "rest ODE")

# --- ドナン ---


def donnan(co, z, X):
    f = lambda p: sum(zi * c * np.exp(-zi * p) for c, zi in zip(co, z)) + X
    return brentq(f, -40, 40, xtol=1e-14)


p = donnan([150, 150], [1, -1], -150)
close(p, np.arcsinh(-0.5), 1e-10, "donnan asinh")
close(p, -0.481, 5e-4, "donnan psi")
close(p * VT * mV, -12.9, 0.05, "donnan V")
close(150 * np.exp(-p), 242.7, 0.05, "c+")
close(150 * np.exp(p), 92.7, 0.05, "c-")
for _ in range(500):
    m = rng.integers(1, 4)
    co = list(rng.uniform(1, 300, m)) + list(rng.uniform(1, 300, m))
    z = [int(a) for a in rng.integers(1, 4, m)] + [-int(a) for a in rng.integers(1, 4, m)]
    # 外を中性にする
    pos = sum(zi * c for c, zi in zip(co, z) if zi > 0)
    neg = -sum(zi * c for c, zi in zip(co, z) if zi < 0)
    co = [c if zi > 0 else c * pos / neg for c, zi in zip(co, z)]
    X = rng.uniform(-300, 300)
    ps = donnan(co, z, X)
    ok(np.sign(ps) == np.sign(X), "sign")
    excess = sum(c * np.expm1(-zi * ps) for c, zi in zip(co, z))
    ok(excess >= -1e-8, "osmotic excess")
RT = R * T

# --- ポンプと漏れ：連立方程式の数値解 ---
gK, gN = 1.0, 0.1


def pump_solve(gK, gN, EK, EN, m, n):
    A = np.array([[gN, m], [gK, -n]], float)  # 未知数 V, Jp
    b = np.array([gN * EN, gK * EK])
    return np.linalg.solve(A, b)


V, Jp = pump_solve(gK, gN, E["K"], E["Na"], 3, 2)
close(V, (2 * gN * E["Na"] + 3 * gK * E["K"]) / (2 * gN + 3 * gK), 1e-12, "pump V")
close(V * mV, -79.3, 0.05, "pump V num")
close(Jp, 4.86e-3, 1e-5, "Jp")
V0 = (gK * E["K"] + gN * E["Na"]) / (gK + gN)
close((V0 - V) * mV, 4.4, 0.05, "contribution")
close(V0 - V, Jp / (gK + gN), 1e-12, "contribution identity")
bound = (np.sqrt(3) - np.sqrt(2)) / (np.sqrt(3) + np.sqrt(2))
close(bound, 5 - 2 * np.sqrt(6), 1e-12, "bound id")
close(bound, 0.101, 5e-4, "bound")
close(bound * (E["Na"] - E["K"]) * mV, 15.7, 0.05, "bound mV")
xs = np.logspace(-4, 4, 200001)
for m, n in [(3, 2), (5, 1), (2, 2), (7, 3)]:
    best = np.max((m - n) * xs / ((1 + xs) * (m + n * xs)))
    close(best, (np.sqrt(m) - np.sqrt(n)) / (np.sqrt(m) + np.sqrt(n)), 1e-7, "bound scan")
W = 3 * (E["Na"] - V) + 2 * (V - E["K"])
close(3 * (E["Na"] - V) * 0 + (E["Na"] - V) * mV, 145.9, 0.05, "dNa")
close((V - E["K"]) * mV, 9.7, 0.05, "dK")
close(W * mV, 457, 0.6, "W")
close(W / VT, 17.1, 0.05, "W kT")

# --- ポンプ停止：直接の積分 ---
co = np.array([145.0, 5.0, 150.0])
z = np.array([1, 1, -1])
g = np.array([0.1, 1.0, 0.3])
ell = 10e-6 / 3
n0 = np.array([12.0, 140.0, 150 * np.exp(V / VT)])
X = Cm * V / (F * ell) - np.sum(z * n0)
close(n0[2], 7.7, 0.05, "Cl0")
close(X, -144.3, 0.05, "X")


def rhs(t, y, Ip=0.0):
    n, U = y[:3], y[3]
    Ei = VT / z * np.log(co / n)
    I = g * (U - Ei)
    Ipv = np.array([3, -2, 0]) * Ip
    return np.r_[-(I + Ipv) / (z * F * ell), -(I.sum() + Ipv.sum()) / Cm]


# ポンプが回っている間は定常（定常状態の一意性の命題の数値確認も兼ねる）
ok(np.max(np.abs(rhs(0, np.r_[n0, V], Jp))) < 1e-9, "pump steady")


def Fpump(U):
    cc = co * np.exp(-z * (U + np.array([3, -2, 0]) * Jp / g) / VT)
    return F * ell * (np.sum(z * cc) + X) - Cm * U


U1 = brentq(Fpump, -0.3, 0.3, xtol=1e-15)
close(U1, V, 1e-10, "unique steady V")

ts = np.logspace(-4, 5.5, 800)
sol = solve_ivp(rhs, (0, ts[-1]), np.r_[n0, V], method="Radau", t_eval=ts, rtol=1e-10, atol=1e-13)
ok(sol.success, "ode")
n, U = sol.y[:3], sol.y[3]
resid = Cm * U - F * ell * (z @ n + X)
ok(np.max(np.abs(resid)) < 1e-7 * Cm * abs(V), f"conservation {np.max(np.abs(resid))}")
G = F * ell * VT * np.sum(n * (np.log(n / co[:, None]) - 1), axis=0) + Cm * U**2 / 2
ok(np.all(np.diff(G) <= 1e-9 * np.abs(G[0])), "G monotone")
# dG/dt の式（差分で確認）
for t in [1e-3, 10, 1000]:
    s = solve_ivp(rhs, (0, t * 1.0001), np.r_[n0, V], method="Radau", t_eval=[t * .9999, t * 1.0001], rtol=1e-12, atol=1e-14)
    Gs = F * ell * VT * np.sum(s.y[:3] * (np.log(s.y[:3] / co[:, None]) - 1), axis=0) + Cm * s.y[3]**2 / 2
    mid = s.y[:, 0]
    pred = -np.sum(g * (mid[3] - VT / z * np.log(co / mid[:3]))**2)
    close((Gs[1] - Gs[0]) / (t * 2e-4), pred, 2e-2 * abs(pred), f"dGdt {t}")
Vinf = brentq(lambda U: F * ell * (np.sum(z * co * np.exp(-z * U / VT)) + X) - Cm * U, -0.3, 0.3, xtol=1e-15)
close(U[-1], Vinf, 1e-9, "ODE end = algebra")
close(Vinf * mV, -12.4, 0.05, "Vinf")
nend = co * np.exp(-z * Vinf / VT)
for a, b in zip(nend, [230.6, 7.95, 94.3]):
    close(a, b, 0.05, "n end")
close(nend.sum() - co.sum(), 33, 0.5, "excess ions")
close(RT * (nend.sum() - co.sum()) / 101325, 0.84, 0.005, "atm")
# ゴールドマン・ホジキン・カッツの式（本文の数値と、電流0の数値解）
cs_ = {k: a * b * np.log(b / a) / (b - a) for k, a, b in [("K", 140, 5), ("Na", 12, 145)]}
PK, PNa = 1.0 * VT / (F * cs_["K"]), 0.1 * VT / (F * cs_["Na"])
close(PK, 1.6e-8, 5e-10, "PK")
close(PNa, 8.5e-10, 5e-12, "PNa")
close(PNa / PK, 0.053, 5e-4, "alpha GHK")
Vg = VT * np.log((5 * PK + 145 * PNa) / (140 * PK + 12 * PNa))
close(Vg * mV, -64.3, 0.05, "GHK V")
close(brentq(lambda U: I_ghk(U, 1, 140, 5, PK) + I_ghk(U, 1, 12, 145, PNa), -0.12, 0.05, xtol=1e-14), Vg, 1e-10, "GHK root")
# 1価の陰イオンも入れた式
for _ in range(100):
    P_ = rng.uniform(1e-10, 1e-8, 3)
    ci_r, co_r = rng.uniform(1, 300, 3), rng.uniform(1, 300, 3)
    zz = [1, 1, -1]
    num_ = P_[0] * co_r[0] + P_[1] * co_r[1] + P_[2] * ci_r[2]
    den_ = P_[0] * ci_r[0] + P_[1] * ci_r[1] + P_[2] * co_r[2]
    Vf = VT * np.log(num_ / den_)
    Vr = brentq(lambda U: sum(I_ghk(U, z_, a, b, q) for z_, a, b, q in zip(zz, ci_r, co_r, P_)), -0.4, 0.4, xtol=1e-14)
    close(Vf, Vr, 1e-10, "GHK general")
# 速い尺度・遅い尺度
close(Cm / g.sum() * 1e3, 7, 0.2, "tauV")
close(Jp / g.sum() * mV, 3.5, 0.03, "jump")
s = solve_ivp(rhs, (0, 0.1), np.r_[n0, V], method="Radau", rtol=1e-11, atol=1e-14)
close((s.y[3, -1] - V) * mV, 3.5, 0.05, "jump ode")
rate = (rhs(0, s.y[:, -1]))[0]
close(rate, 0.044, 6e-4, "Na rate")
t22 = np.interp(22, n[0], ts)
close(t22 / 60, 4, 0.5, "4 min")
geff = gK * gN / (gK + gN)
close(geff, 0.091, 5e-4, "geff")
close(F * ell * 100, 32, 0.3, "F l dc")
close(F * ell * 100 / (geff * (E["Na"] - E["K"])), 2.3e3, 1e2, "tau_c")

# 図 fig:06-off の座標
off = TEX.split(r"\label{fig:06-off}")[0].split(r"\begin{figure}")[-1]
blocks = re.findall(r"\\addplot\[([^\]]*)\] coordinates \{(.*?)\};", off, re.S)
ok(len(blocks) == 4, "off blocks")
rows = [U * mV, n[0], n[1], n[2]]
sol_pts = solve_ivp(rhs, (0, 1e5), np.r_[n0, V], method="Radau", dense_output=True, rtol=1e-10, atol=1e-13).sol
for (style, body), k in zip(blocks, [3, 0, 1, 2]):
    for x, y in re.findall(r"\((-?\d+\.\d\d),(-?\d+\.\d)\)", body):
        val = sol_pts(10.0**float(x))[k] * (mV if k == 3 else 1)
        close(val, float(y), 0.11, f"off {k} {x}")

# --- 平均場 ---
er = 74.0
lB = e**2 / (4 * np.pi * eps0 * er * kB * T)
n_salt = 150 * NA
lD = np.sqrt(eps0 * er * kB * T / (2 * e**2 * n_salt))
close(lB * 1e9, 0.73, 0.005, "lB")
close(lD * 1e9, 0.78, 0.005, "lD")
close(lB / lD, 0.94, 0.01, "lB/lD")
close(4 * np.pi / 3 * lD**3 * 2 * n_salt, lD / (3 * lB), 1e-12, "ND identity")
close(lD / (3 * lB), 0.36, 0.005, "ND")
close(0.6 / (lD * 1e9), 0.8, 0.05, "aion")

# --- 液間電位差、細胞の抵抗 ---
Dp, Dm, c1, c2 = 1.33, 2.03, 150, 15
vj = VT * (Dp - Dm) / (Dp + Dm) * np.log(c2 / c1)
close(vj * mV, 13, 0.3, "junction")
# 直接の数値積分（中性、電流0）: dphi/dx = -VT*(Dp-Dm)/(Dp+Dm) * c'/c
num = quad(lambda c: VT * (Dp - Dm) / (Dp + Dm) / c, c1, c2)[0]
close(num, vj, 1e-9, "junction integral")
A = 4 * np.pi * (10e-6)**2
close(A, 1.26e-9, 5e-12, "area")
close(1 / (1.4 * A) / 1e9, 0.57, 0.005, "Rcell")

# --- 一方向の流れの比（任意の psi で、差分の定常解）---
M = 400
x = np.linspace(0, 1, M + 1)
psi = -2.6 * (1 - x**3) + 0.8 * np.sin(3 * x)
Dx = 1 + x


def flux(n0_, n1_):
    # 面ごとの指数型の差分（Scharfetter-Gummel）で定常の流れを解く
    res = sum(np.exp((psi[i] + psi[i + 1]) / 2) / ((Dx[i] + Dx[i + 1]) / 2) for i in range(M)) / M
    return (n0_ * np.exp(psi[0]) - n1_ * np.exp(psi[-1])) / res


ci_, co_ = 140.0, 5.0
ratio = flux(ci_, 0) / -flux(0, co_)
close(ratio, ci_ / co_ * np.exp(psi[0] - psi[-1]), 1e-9 * ratio, "flux ratio")

# --- 識別の命題 ---
al, B = 0.05, 140 + 0.05 * 12
y = lambda a, b: (a + al * b) / B
M2 = np.array([[y(5, 145), -145], [y(50, 100), -100]])
sol2 = np.linalg.solve(M2, [5, 50])
close(sol2[0], B, 1e-9, "ident B")
close(sol2[1], al, 1e-12, "ident alpha")

# --- 演習と解答 ---
close(nernst(1, 5, 150) * mV, -90.9, 0.05, "A1 K")
close(nernst(2, 2, 1e-4) * mV, 132.3, 0.05, "A1 Ca")
close(nernst(1, 50, 150) * mV, -29.4, 0.05, "A1 (3)")
close(frac(.1, 1, 10, 2.5e-7), 4.1e-3, 5e-5, "A2")
close((2 * -90 + .5 * 60) / 2.5, -60, 1e-9, "A3")
pA = donnan([150, 150], [1, -1], -150)
ex = 150 * np.exp(-pA) + 150 * np.exp(pA) + 10 - 300
close(ex, 45.4, 0.05, "A4 excess")
close(8.314 * 310.15 * ex / 1e5, 1.17, 0.005, "A4 Pa")
V2, J2 = pump_solve(1.0, 0.2, -0.0891, 0.0666, 3, 2)
close(V2 * mV, -70.8, 0.05, "B2 V")
close((-89.1 + 0.2 * 66.6) / 1.2, -63.2, 0.06, "B2 V0")
close(J2, 9.2e-3, 5e-5, "B2 J")
close(J2 / 1.2 * mV, 7.6, 0.05, "B2 diff")
M3 = np.array([[0.0871, -145], [0.391, -100]])
s3 = np.linalg.solve(M3, [5, 50])
close(s3[1], 0.050, 5e-4, "B3 alpha")
close(s3[0], 140.7, 0.05, "B3 B")
V0b = (-89.1 + .1 * 66.6) / 1.1
close(V0b, -74.9, 0.05, "B4 V0")
I_Na = .1 * (V0b - 66.6)
close(I_Na, -14.15, 0.02, "B4 I")
for l_, rt, tt in [(10e-6 / 3, 0.0440, 114), (2.5e-7, 0.59, 8.5)]:
    rr = -I_Na * 1e-3 / (F * l_)
    close(rr, rt, rt * 0.01, "B4 rate")
    close(5 / rr, tt, tt * 0.01, "B4 time")
for z_, c_, ratio_, ND in [(1, .1, .745, .45), (2, .1, 5.96, .056)]:
    I_s = z_**2 * c_
    lD_ = 0.304 / np.sqrt(I_s)
    close(z_**2 * .716 / lD_, ratio_, 0.01, "B5 ratio")
    close(lD_ / (3 * z_**2 * .716), ND, 0.005, "B5 N")
close((0.304 / 7.16)**2 * 1e3, 1.8, 0.01, "B5 conc")
f1 = lambda x: 4 * x**2 + 150 * x - 154 / x - 150
close(f1(1.58), -0.48, 0.01, "C1 a")
close(f1(1.59), 1.75, 0.01, "C1 b")
x1 = brentq(f1, 1, 3)
close(x1, 1.582, 5e-4, "C1 x")
close(2 * x1**2, 5.0, 0.02, "C1 Ca")
for z_ in [1, 2, 3, 7]:
    s_ = lambda u: 5 * u + 150 / u + (5 * u - 150 / u) / z_ - 300
    u_ = np.linspace(np.sqrt(30), 100, 200001)
    ok(np.all(np.diff(s_(u_)) > 0) and s_(u_[0]) < 0 < s_(u_[-1]), "C2 monotone")
close(-VT * np.log(30) * mV, -90.9, 0.05, "C2 V")
close(3 * (66.6 + 79.3) + 2 * (-79.3 + 89.1), 457.3, 0.05, "C3 W")
close(457.3 / 26.73, 17.1, 0.05, "C3 kT")
close(4.86e-3 * A / 1.602e-19, 3.8e7, 5e5, "C3 ATP")

# D1 の既知の部分
pd_ = np.arcsinh(-144.3 / 300)
close(pd_ * VT * mV, -12.4, 0.05, "D1 V")
close(np.log(np.sqrt(1 + 0.481**2) - 0.481), -0.464, 5e-4, "D1 log")
close(np.exp(-pd_), 1.591, 5e-4, "D1 x")

# D1 の「最初の一手」の形式的な見積もり: Pi*Theta/(RT N_M) -> 1/(1+lambda)
from scipy.integrate import solve_ivp as _ivp

_F, _R, _T = 9.649e4, 8.314, 310.15
_VT, _RT = _R * _T / _F, _R * _T
_z, _co, _g = np.array([1, 1, -1.0]), np.array([145, 5, 150.0]), np.array([0.1, 1.0, 0.3])
_l0 = 10e-6 / 3
_NM, _N0 = 20 * _l0, np.array([12, 140, 7.7]) * _l0
_QX = 0.01 * (-0.0793) / _F - np.sum(_z * _N0)
_Lp = 1e-12
_lam = _RT * _Lp * _F / _VT * np.sum((_z * _co) ** 2 / _g)


def _rhs(t, y):
    N, Th = y[:3], y[3]
    V = _F * (np.dot(_z, N) + _QX) / 0.01
    E = _VT / _z * np.log(_co * Th / N)
    Pi = _RT * ((N.sum() + _NM) / Th - _co.sum())
    return np.r_[-_g * (V - E) / (_F * _z), _Lp * Pi]


_s = _ivp(_rhs, (0, 1e11), np.r_[_N0, _l0], method="Radau", rtol=1e-9, atol=1e-14)
_y = _s.y[:, -1]
_Pi = _RT * ((_y[:3].sum() + _NM) / _y[3] - _co.sum())
close(_Pi * _y[3] / (_RT * _NM) * (1 + _lam), 1, 5e-3, "D1 lag")

print(f"check_ch06: {N} checks passed")
