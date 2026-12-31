"""PH5 第6章の検算（乱数なし）。実行: PYTHONIOENCODING=utf-8 python check_ch06.py

本文と解答の数値・恒等式・有限の反例を assert で確かめる。図 figs/ch06_b2.pdf も作る。
アルゴンの値は NIST Chemistry WebBook の等温の表（0.01〜0.11 MPa）から求めた第2ビリアル係数。
"""
import itertools
import pathlib
from math import exp, factorial, log, pi, sqrt

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import dblquad, quad
from scipy.optimize import brentq, least_squares

NA, kB = 6.02214076e23, 1.380649e-23
R = NA * kB
T_AR = np.array([150, 200, 250, 300, 400, 420, 500, 600.0])
B_AR = np.array([-86.3, -48.0, -27.6, -15.2, -0.85, 1.08, 7.01, 11.88])  # cm^3/mol


def close(a, b, tol=0.01):
    assert abs(a - b) <= tol * max(abs(b), 1e-300), (a, b)


def b0(s):
    return 2 * pi * s**3 / 3


def b2_num(u, rmax, beta, core=1.0):
    """B2 = -(1/2)∫(e^{-βu}-1)d^3r を芯とその外に分けて数値積分する。"""
    I = -4 * pi * core**3 / 3
    I += quad(lambda r: 4 * pi * r * r * np.expm1(-beta * u(r)), core, rmax, limit=200)[0]
    return -I / 2


# 井戸型と r^-6 の式を数値積分と比べる
for x in (0.3, 1.0, 2.0):
    well = lambda r: -1.0 if r < 1.5 else 0.0
    close(b2_num(well, 1.5, x), b0(1) * (1 - (1.5**3 - 1) * np.expm1(x)), 1e-8)
    S = sum(x**k / (factorial(k) * (2 * k - 1)) for k in range(1, 40))
    close(b2_num(lambda r: -r**-6, np.inf, x), b0(1) * (1 - S), 1e-7)
S = lambda x: sum(x**k / (factorial(k) * (2 * k - 1)) for k in range(1, 40))
xB = brentq(lambda x: S(x) - 1, 0.1, 2)
close(xB, 0.854, 1e-3); close(1 / xB, 1.17, 1e-2)
close(1 - S(1.0), -0.21, 2e-2)
TB = 1 / log(1.5**3 / (1.5**3 - 1))
close(TB, 2.85, 2e-3); close(3.2958 - 2.9444, 0.3514, 1e-6)
xi = brentq(lambda x: (1 + x) * exp(x) - 27 / 19, 1e-4, 2)
close(1 / xi, 5.46, 2e-3); close((1 / xi) / TB, 1.9, 2e-2)

# 剛体球 B3 = -(1/3)∫∫ f12 f13 f23 を、2つの球の重なりの体積で数値積分する
overlap = lambda r: pi / 12 * (4 + r) * (2 - r) ** 2
B3 = quad(lambda r: overlap(r) * 4 * pi * r * r, 0, 1)[0] / 3
close(B3, 5 / 8 * b0(1) ** 2, 1e-10)


def lj(T):
    f = lambda r: np.expm1(-4 * (r**-12 - r**-6) / T) * r * r
    return -3 * (quad(f, 1e-9, 1, limit=200)[0] + quad(f, 1, 5, limit=200)[0]
                 + quad(f, 5, np.inf, limit=200)[0])  # b0 を単位にする


Ts = np.linspace(10, 60, 501)
vals = [lj(t) for t in Ts]
Tmax = Ts[int(np.argmax(vals))]
assert 24 < Tmax < 27 and vals[-1] < max(vals)

# アルゴン：2点で b - a/(RT)、8点で LJ
ak = (B_AR[4] - B_AR[0]) / (1 / 150 - 1 / 400)
bb = B_AR[4] + ak / 400
close(bb, 50.4, 2e-3); close(ak, 2.05e4, 3e-3)
pred = bb - ak / T_AR
for got, want in zip(pred, [-86.3, -52.1, -31.6, -17.9, -0.85, 1.59, 9.40, 16.24]):
    assert abs(got - want) < 0.06, (got, want)
for got, want in zip(B_AR - pred, [0, 4.1, 4.0, 2.8, 0, -0.5, -2.4, -4.4]):
    assert abs(got - want) < 0.07, (got, want)
close((bb * 1e-6 / NA / (2 * pi / 3)) ** (1 / 3), 0.34e-9, 1e-2)
close(8 * ak / (27 * bb), 120, 1e-2)
fits = []
for p0 in ([50, 120], [30, 80], [80, 200]):  # 出発点を変える
    res = least_squares(lambda p: [p[0] * lj(t / p[1]) - B for t, B in zip(T_AR, B_AR)], p0)
    fits.append(res.x)
    assert np.max(np.abs(res.fun)) < 0.7
for f in fits[1:]:
    np.testing.assert_allclose(f, fits[0], rtol=1e-4)
b0fit, eps = fits[0]
sig = (b0fit * 1e-6 / NA / (2 * pi / 3)) ** (1 / 3)
close(sig, 0.342e-9, 3e-3); close(eps, 120, 5e-3)
close(400 + 20 * 0.85 / (0.85 + 1.08), 409, 1e-3)

# 例題：300 K, 100 atm
Vm = R * 300 / 1.013e7 * 1e6
close(Vm, 246, 2e-3); close(-15.2 / Vm, -0.062, 1e-2)
# 第3ビリアル係数：同じ表の 300 K、0.01〜0.11 MPa の密度（mol/L）から (Z-1)V を 1/V の1次で当てはめる
p_lo = np.array([0.01, 0.03, 0.05, 0.07, 0.09, 0.11]) * 1e6  # Pa
d_lo = np.array([0.0040092996, 0.012029362, 0.020051373, 0.028075332, 0.036101236, 0.044129084]) * 1e3
R_T = 8.314510
B3_ar, B2_ar = np.polyfit(d_lo * 1e-6, (p_lo / (d_lo * R_T * 300) - 1) / (d_lo * 1e-6), 1)  # cm^3, mol
close(B2_ar, -15.18, 2e-3); close(B3_ar, 1.0e3, 0.08)
V_data = 235.21  # cm^3/mol（10.13 MPa、同じ表）
close(B3_ar / V_data**2, 0.02, 0.08)
close(1 - 10.13e6 * V_data * 1e-6 / (R_T * 300), 0.045, 1e-2)
close(1 - (Vm - 15.2) / V_data, 0.018, 0.05)
close(-15.2 / (R * 300 / 1.013e5 * 1e6), -6e-4, 0.04)

# ジュール・トムソン
dB = (-13.25 - (-17.27)) / 20
mu = (300 * dB + 15.18) * 1e-6 / 20.79
close(mu, 3.63e-6, 3e-3); close(mu * 1e6, 3.62, 5e-3)

# ファンデルワールス：凸性の境目、展開、共通接線
for t in (0.85, 0.99, 1.0, 1.01):
    n = np.linspace(1e-3, 1 - 1e-3, 20001)  # nb
    f2 = t * 8 / 27 / (n * (1 - n) ** 2) - 2  # kT と a=b=1
    assert (f2.min() >= -1e-6) == (t >= 1)
ff = lambda x: 0.85 * (x * np.log(x / (1 - x)) - x) - 27 / 8 * x * x
x1, x2, m, c = 0.1066, 0.6024, -2.42526, -0.06306
for x in (x1, x2):
    assert abs(ff(x) - m * x - c) < 2e-4
    d = (ff(x + 1e-6) - ff(x - 1e-6)) / 2e-6
    assert abs(d - m) < 5e-3
g = np.linspace(0.001, 0.75, 2000)
assert np.min(ff(g) - m * g - c) > -2e-4
for x in (0.01, 0.02):
    a_, b_, beta = 0.7, 1.0, 1.3
    close(x / (1 - x * b_) - beta * a_ * x * x, x + (b_ - beta * a_) * x**2 + b_**2 * x**3, 1e-5)

# 臨界温度の式（CO2 の定数）と換算
a1, b1 = 0.364 / NA**2, 4.27e-5 / NA
close(a1, 1.00e-48, 5e-3); close(b1, 7.09e-29, 2e-3)
close((3 * b1 / (2 * pi)) ** (1 / 3), 3.24e-10, 3e-3)

# 1次元の硬い棒：Q_N の厳密値を、N=2,3 の数値積分と比べる
a, L = 1.0, 5.0


def Q2():
    return dblquad(lambda y, x: 1.0 if abs(x - y) >= a else 0.0, a / 2, L - a / 2,
                   a / 2, L - a / 2, epsabs=1e-7)[0]


close(Q2(), (L - 2 * a) ** 2, 1e-3)
# N=3 は格子で数える（中点の格子）
M = 200
pts = a / 2 + (np.arange(M) + 0.5) * (L - a) / M
D = np.abs(pts[:, None] - pts[None, :]) >= a
cnt = sum(float((D[i, :, None] & D[i, None, :] & D).sum()) for i in range(M))
close(cnt * ((L - a) / M) ** 3, (L - 3 * a) ** 3, 0.05)
# f_L の微分と圧力
fl = lambda n: n * (log(n / (1 - n)) - 1)
for n in (0.2, 0.7):
    h = 1e-5
    close(n * (fl(n + h) - fl(n - h)) / (2 * h) - fl(n), n / (1 - n), 1e-7)
    close((fl(n + h) - 2 * fl(n) + fl(n - h)) / h**2, 1 / (n * (1 - n) ** 2), 1e-4)
# c2(ell)
for ell in (1.0, 2.5, 10.0):
    area = dblquad(lambda y, x: 1.0, 0, ell, lambda x: max(0, x - a), lambda x: min(ell, x + a))[0]
    close(-area / (2 * ell), -a + a * a / (2 * ell), 1e-6)

# 立方体の重なりの向き平均 1-1.5s+(2/pi)s^2-s^3/(4pi) を球面の積分と比べる
for s in (0.2, 0.7, 1.0):
    val = dblquad(lambda ph, mu_: np.prod([1 - s * abs(v) for v in (
        sqrt(1 - mu_**2) * np.cos(ph), sqrt(1 - mu_**2) * np.sin(ph), mu_)]),
        0, 1, 0, pi / 2, epsabs=1e-10)[0] * 8 / (4 * pi)
    close(val, 1 - 1.5 * s + 2 / pi * s * s - s**3 / (4 * pi), 1e-7)

# 反例 (H4)
logterm = 30 * log(0.01) - sum(log(k) for k in range(1, 31)) + 30 * 29 / 2
assert logterm / log(10) > 96

# 大分配関数の展開を、小さい格子気体の総当たりで確かめる（c2 の形と B2 = -c2）
sites, J = 6, 0.7  # 環の上の格子、隣どうしのエネルギー -J、同じ点には入れない
nb = lambda i, j: (i - j) % sites in (1, sites - 1)


def Xi(z):
    tot = 0.0
    for occ in itertools.product((0, 1), repeat=sites):
        idx = [i for i in range(sites) if occ[i]]
        E = -J * sum(nb(i, j) for i, j in itertools.combinations(idx, 2))
        tot += z ** len(idx) * exp(-E)
    return tot


f_lat = lambda i, j: -1.0 if i == j else (exp(J) - 1 if nb(i, j) else 0.0)
c2 = sum(f_lat(i, j) for i in range(sites) for j in range(sites)) / (2 * sites)
z = 1e-4
close((log(Xi(z)) / sites - z) / z**2, c2, 2e-3)
n = lambda z: z * (log(Xi(z * (1 + 1e-6))) - log(Xi(z * (1 - 1e-6)))) / (2e-6 * z) / sites
z = 1e-3
close((log(Xi(z)) / sites - n(z)) / n(z) ** 2, -c2, 2e-2)

# 2成分の混合の凸性（剛体球）
for sA, sB in ((1.0, 2.0), (0.5, 3.0), (1.0, 1.0)):
    assert b0(sA) + b0(sB) - 2 * b0((sA + sB) / 2) >= -1e-12

# C2: 定圧の集団の低圧の展開
u_int = lambda s, x_, rw: exp(x_) * (exp(-s) - exp(-s * rw)) / s + exp(-s * rw) / s
for x_, rw in ((0.5, 1.6), (1.5, 1.3)):
    s = 1e-4
    h = 1e-8
    v = -(log(u_int(s + h, x_, rw)) - log(u_int(s - h, x_, rw))) / (2 * h)
    B = 1.0 - (rw - 1.0) * np.expm1(x_)
    assert abs(v - 1 / s - B) < 2e-3, (v - 1 / s, B)

# 浸透圧の例と演習
close(2 * pi / 3 * 4**3, 134, 1e-3); close(134 * 9e-4, 0.12, 1e-2)
close(9e-4 * 1e27 / NA / 1e3 * 1e3, 1.5, 1e-2)
kT = 4.142e-21
y1, y2 = 845 / (2e23 * kT), 2650 / (6e23 * kT)
close(y1, 1.0200, 1e-3); close(y2, 1.0663, 1e-3)
B = (y2 - y1) / 4e23
close(B, 1.16e-25, 5e-3); close((3 * B / (2 * pi)) ** (1 / 3), 3.8e-9, 1e-2)
close(y1 - B * 2e23, 0.997, 1e-3)

# 演習 A1, A2, A4, B1, B3, B4
B = b0(3e-10)
close(B, 5.65e-29, 3e-3); close(1e26 * 1.380649e-23 * 300 * (1 + B * 1e26), 4.17e5, 3e-3)
close(1 / log(8 / 7), 7.49, 1e-3); close(2.0794 - 1.9459, 0.1335, 1e-6)
Vm = R * 150 / 1.013e5 * 1e6
close(Vm, 1.231e4, 1e-3); close(2 * -86.3 / Vm, -0.0140, 3e-3); close(2 * -86.3 / Vm * R * 150, -17.5, 1e-2)
close(S(0.5) - 0.5, 0.046, 1e-2)
x = (-2 + sqrt(4 + 6 / 7)) / 3
close(x, 0.068, 2e-3); close(1 / x, 15, 0.03)
close(1 / brentq(lambda x: (1 + x) * exp(x) - 8 / 7, 1e-4, 1), 14.7, 3e-3)
lam, K, beta = 0.8, 1.7, 0.9
for R0 in (0.5, 1.0, 2.0):  # 遮蔽した平均の上界（演習 B4 (2)）
    val = quad(lambda r: (np.cosh(beta * K * exp(-r / lam) / r) - 1) * 4 * pi * r * r, R0, 60)[0]
    bound = pi * (beta * K) ** 2 * lam * exp(-2 * R0 / lam) * np.cosh(beta * K / R0)
    assert 0 < val <= bound, (val, bound)
# 演習 C3：T_B < T_inv < 2 T_B（井戸型と r^-6、b0 を単位にする）
models = [(lambda x, l=l: 1 - (l**3 - 1) * np.expm1(x), lambda x, l=l: -(l**3 - 1) * exp(x))
          for l in (1.05, 1.5, 2.0, 4.0)]
models.append((lambda x: 1 - sum(x**k / (factorial(k) * (2 * k - 1)) for k in range(1, 60)),
               lambda x: -sum(x**(k - 1) / (factorial(k - 1) * (2 * k - 1)) for k in range(1, 60))))
for g_, dg_ in models:
    bB = brentq(g_, 1e-9, 8)
    bi = brentq(lambda x: -x * dg_(x) - g_(x), 1e-9, bB)
    assert bB / 2 < bi < bB, (bi, bB)
I = lambda Rr: quad(lambda r: (np.cosh(beta * K / r) - 1) * 4 * pi * r * r, 1, Rr, limit=500)[0]
close((I(2000) - I(1000)) / 1000, 2 * pi * (beta * K) ** 2, 1e-4)

# 図
plt.rcParams.update({"font.family": "Yu Gothic", "mathtext.fontset": "cm", "font.size": 10})
tt = np.linspace(140, 620, 200)
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.plot(T_AR, B_AR, "ko", label="データベースの値")
ax.plot(tt, bb - ak / tt, "r--", label=r"$b_{\mathrm{m}}-a_{\mathrm{m}}/(RT)$（2点で合わせた）")
ax.plot(tt, [b0fit * lj(t / eps) for t in tt], "b-", label="レナード・ジョーンズの模型（8点で合わせた）")
ax.axhline(0, color="0.6", lw=0.8)
ax.set_xlabel("T [K]")
ax.set_ylabel(r"$B_2$ [cm$^3$/mol]")
ax.legend(frameon=False)
fig.tight_layout()
out = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch06_b2.pdf"
fig.savefig(out, metadata={"CreationDate": None})
print("sigma=%.4g eps=%.4g Tmax=%.1f" % (sig, eps, Tmax))
print("OK")
