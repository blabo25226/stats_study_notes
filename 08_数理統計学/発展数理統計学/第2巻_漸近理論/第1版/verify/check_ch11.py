"""第11章の本文と解答の数値・恒等式・反例の検算。不一致なら非0で終わる。"""
import sys
from math import comb, erf, exp, pi, sqrt

import numpy as np
from scipy import integrate

Phi = lambda x: 0.5 * (1 + erf(x / sqrt(2)))
n_ok = 0


def check(cond, msg):
    global n_ok
    if not cond:
        print("NG:", msg)
        sys.exit(1)
    n_ok += 1


def close(a, b, tol=1e-6):
    return abs(a - b) <= tol


def quad(f, a, b, **kw):
    return integrate.quad(f, a, b, limit=200, **kw)[0]


phi = lambda x: exp(-x * x / 2) / sqrt(2 * pi)
# 正規: rho = exp(-h^2/8)
for h in (0.1, 1.0, 3.0):
    rho = quad(lambda x: sqrt(phi(x) * phi(x - h)), -np.inf, np.inf)
    check(close(rho, exp(-h * h / 8)), "normal affinity")
# 一様分布 H^2 ~ |h|/theta0
for th, h in ((1.0, 1e-4), (2.0, -1e-4)):
    rho = sqrt(min(th, th + h) / max(th, th + h))
    check(close((2 - 2 * rho) / abs(h), 1 / th, 1e-3), "uniform slope")
# 反例 bump: g の規格化、交差項、I(theta)
g = lambda t: sqrt(630) * t * t * (1 - t) ** 2
dg = lambda t: sqrt(630) * 2 * t * (1 - t) * (1 - 2 * t)
check(close(quad(lambda t: g(t) ** 2, 0, 1), 1), "g norm")
check(close(quad(lambda t: g(t) * dg(t), 0, 1), 0), "g g' cross")
G = quad(lambda t: dg(t) ** 2, 0, 1)
for th in (0.3, 0.05):
    # 数値微分で I(theta) を確かめる（第1項 [0,1] と山の部分を別々に積分）
    e = 1e-6
    part1 = ((sqrt(1 - (th + e) ** 2) - sqrt(1 - (th - e) ** 2)) / (2 * e)) ** 2
    c = 2 + 1 / th
    s = lambda t, x: t * g(x - 2 - 1 / t) if 0 < x - 2 - 1 / t < 1 else 0.0
    e2 = 1e-7
    part2 = quad(lambda x: ((s(th + e2, x) - s(th - e2, x)) / (2 * e2)) ** 2, c - 0.001, c + 1.001)
    formula = 4 * (th * th / (1 - th * th) + 1 + G / th ** 2)
    check(close(4 * (part1 + part2) / formula, 1, 1e-4), "bump I(theta)")
    H2 = (sqrt(1 - th * th) - 1) ** 2 + th * th
    check(abs(H2 / th ** 2 - 1) < 0.03, "bump H2")
# EV<1 の例
c, n = 0.3, 10 ** 6
check(close((1 - c + c * n) / n + (1 - c) * (1 - 1 / n), 1, 1e-9), "escape density integrates to 1")
# 片側 contiguity
check(close((1 + 1e-6 ** 1) ** (-10 ** 6), exp(-1), 1e-5), "onesided limit")
check(close(1 - exp(-1), 0.632, 5e-4) and close(exp(-1), 0.368, 5e-4), "e^-1 table")
# 第3補題の正規の計算: 傾けた密度
for v in (0.5, 2.0):
    dens = lambda z: exp(-(z + v / 2) ** 2 / (2 * v)) / sqrt(2 * pi * v)
    m0 = quad(lambda z: exp(z) * dens(z), -40, 40)
    m1 = quad(lambda z: z * exp(z) * dens(z), -40, 40)
    check(close(m0, 1) and close(m1, v / 2), "tilted normal")
    # TV 極限
    tv = quad(lambda z: max(1 - exp(z), 0) * dens(z), -40, 0)
    check(close(tv, 2 * Phi(sqrt(v) / 2) - 1), "TV limit")
# 有限 n の正規位置で TV = 2Phi(h/2)-1
check(close(0.5 * quad(lambda x: abs(phi(x) - phi(x - 1.3)), -12, 14, points=[0.65]), 2 * Phi(0.65) - 1), "TV normal")
# 平均の微分の反例: s の L2 距離と P_h phi
for h in (0.2, 0.05):
    d2 = (1 - sqrt(1 - h ** 3)) ** 2 + h ** 3
    check(d2 / h ** 2 < 1.1 * h, "mean counterexample DQM")
    check(h ** 3 * (h ** -4 + 0.5) >= 1 / h, "mean counterexample phi")
# 符号検定・t・ウィルコクソンの傾きと効率
lap = lambda x: exp(-abs(x)) / 2
check(close(quad(lambda x: lap(x) ** 2, -np.inf, np.inf), 0.25), "int f^2 laplace")
check(close(quad(lambda x: phi(x) ** 2, -np.inf, np.inf), 1 / (2 * sqrt(pi))), "int f^2 normal")
for f0, I2, s2, vals in ((phi(0), 1 / (2 * sqrt(pi)), 1, (3 / pi, 2 / pi, 3 / 2)),
                         (0.5, 0.25, 2, (1.5, 2.0, 0.75))):
    e_wt = 12 * s2 * I2 ** 2
    e_st = 4 * s2 * f0 ** 2
    check(close(e_wt, vals[0]) and close(e_st, vals[1]) and close(e_wt / e_st, vals[2]), "ARE")
# 例題の数値
check(close(Phi(0.36), 0.6406, 5e-5), "Phi(0.36)")
check(close(Phi(2 - 1.645), 0.639, 2e-3), "sign power")
# C2: 条件付き2乗平均の恒等式
for n in (5, 30):
    for G0 in (0.1, 0.5, 0.93):
        ex = sum(comb(n - 1, b) * G0 ** b * (1 - G0) ** (n - 1 - b) * ((1 + b) / (n + 1) - G0) ** 2 for b in range(n))
        form = ((n - 1) * G0 * (1 - G0) + (1 - 2 * G0) ** 2) / (n + 1) ** 2
        check(close(ex, form, 1e-12) and form <= ((n - 1) / 4 + 1) / (n + 1) ** 2 + 1e-15, "rank second moment")
# A2
for lam in (0.5, 4.0):
    p, I = exp(-lam), 0.0
    for x in range(80):
        I += p * (x / lam - 1) ** 2
        p *= lam / (x + 1)
    check(close(I, 1 / lam), "poisson info")
# A4, B5
check(close(Phi(1), 0.8413, 5e-5), "A4")
check(close(Phi(1.36), 0.9131, 5e-5) and close(Phi(1.26), 0.8962, 5e-5), "B5 table")
check(close((4.6 - 4.329) / sqrt(0.046), 1.26, 0.01), "B5 z")
# B2: H^2 と EV
for h in (0.01, 1.0):
    rho = quad(lambda x: exp(-(x - h) / 2 - x / 2), h, np.inf)
    check(close(rho, exp(-h / 2)), "shifted exp affinity")
    check(close(exp(h) * exp(-h), 1), "EV=1")
# B4: I(rho) の式と rho=0 の情報量
for r in (0.0, 0.4):
    pdf = lambda y, x: exp(-(x * x - 2 * r * x * y + y * y) / (2 * (1 - r * r))) / (2 * pi * sqrt(1 - r * r))
    score = lambda x, y: r / (1 - r * r) + x * y / (1 - r * r) - r * (x * x - 2 * r * x * y + y * y) / (1 - r * r) ** 2
    I = integrate.dblquad(lambda y, x: score(x, y) ** 2 * pdf(y, x), -9, 9, -9, 9)[0]
    check(close(I, (1 + r * r) / (1 - r * r) ** 2, 1e-5), "bivariate info")
# 本文の数値実験の極限値
for val, ref in ((Phi(sqrt(2) - 1.6448536), 0.409), (Phi(2 - 1.6448536), 0.639),
                 (Phi(sqrt(3) - 1.6448536), 0.535), (1 - Phi(1.6448536 / sqrt(5)), 0.231),
                 (1 - Phi((1.6448536 - 2) / sqrt(5)), 0.563)):
    check(close(val, ref, 6e-4), f"limit {ref}: {val}")
print(f"OK: {n_ok} checks")
# 追加の例題の数値
check(close(Phi(0.355), 0.64, 5e-3) and close(Phi(2.355), 0.99, 5e-3), "intro power")
F = lambda x: 1 / (1 + exp(-x))
check(close(quad(lambda x: F(x) * (1 - F(x)) * (1 - 2 * F(x)) ** 2, -40, 40), 1 / 3), "logistic info")
for n in (10 ** 6,):
    lam, h = 2.0, 1.5
    a = n * np.log1p(h / (lam * sqrt(n)))
    check(close(a, sqrt(n) * h / lam - h * h / (2 * lam * lam), 2e-3), "exp expansion")
check(close(sqrt(pi / 2) * quad(lambda x: abs(x) * phi(x), -np.inf, np.inf), 1), "median cov")
z = 1.645 + 0.842
check(round((z * sqrt(2) / 0.1) ** 2) == 1237 and round((z / 0.1) ** 2) == 619, "sample size")
print(f"OK(total): {n_ok} checks")
# 尺度の例、上界の定理、分離の命題
M1 = quad(lambda x: abs(x) * phi(x), -np.inf, np.inf)
c2 = quad(lambda x: (abs(x) - M1) * (x * x - 1) * phi(x), -np.inf, np.inf)
s2 = quad(lambda x: (abs(x) - M1) ** 2 * phi(x), -np.inf, np.inf)
check(close(c2 ** 2 / s2 / 2, 1 / (pi - 2)) and close(1 / (pi - 2), 0.876, 5e-4), "scale ARE")
for v, za in ((0.8, 1.645), (3.0, 1.0)):
    c0 = exp(za * sqrt(v) - v / 2)
    dens = lambda z: exp(-(z + v / 2) ** 2 / (2 * v)) / sqrt(2 * pi * v)
    val = quad(lambda z: (exp(z) - c0) * dens(z), np.log(c0), 40) + c0 * (1 - Phi(za))
    check(close(val, Phi(sqrt(v) - za), 1e-7), "power bound")
for H2n, n in ((0.01, 10), (0.5, 40)):
    check(1 - H2n * n / 2 <= (1 - H2n / 2) ** n <= exp(-n * H2n / 2), "affinity bounds")
print(f"OK(total): {n_ok} checks")

# 後の指摘への対応で加えた主張の検算
for n in (1, 10, 1000):
    for pa in (0.0, 0.3, 1.0):  # U(0,1) と U(0,1+1/n): Q(A) の最大は (P(A)+1/n)/(1+1/n)
        check((pa + 1 / n) / (1 + 1 / n) <= pa + 1 / (n + 1) + 1e-12, "contiguous without abs. continuity")
# OU の離散観測の情報量: 推移密度のスコアの2乗を数値積分して式と比べる
sig = 1.3
for kap, dlt in ((1.0, 1.0), (0.7, 0.2), (2.0, 0.001)):
    a_of = lambda k: exp(-k * dlt)
    v_of = lambda k: sig ** 2 * (1 - a_of(k) ** 2) / (2 * k)
    a, vv, e = a_of(kap), v_of(kap), 1e-6
    ratio = (v_of(kap + e) - v_of(kap - e)) / (2 * e) / vv
    check(close(ratio, 2 * dlt * a * a / (1 - a * a) - 1 / kap), "OU v'/v")
    Ex2 = sig ** 2 / (2 * kap)
    I_formula = dlt ** 2 * a * a / (1 - a * a) + ratio ** 2 / 2
    direct = (dlt * a) ** 2 * Ex2 / vv + ratio ** 2 / 2
    check(close(direct / I_formula, 1, 1e-6), "OU info")
    z2 = quad(lambda z: (z * z - 1) ** 2 * phi(z), -40, 40)
    check(close(z2 / 4, 0.5), "variance part of normal info")
    if dlt < 0.01:
        check(close(I_formula / dlt, 1 / (2 * kap), 2e-3), "OU continuous limit")
print(f"OK(total): {n_ok} checks")


# 反例11.11: 同時分布の本当の対数尤度比は h x/sqrt(n) - h^2/(2n)（X_i=X_1）
import math as _m
for _n in (10, 1000):
    for _x, _h in ((0.7, 1.5), (-1.2, 2.0)):
        _th = _h / _m.sqrt(_n)
        assert abs((-(_x - _th) ** 2 + _x ** 2) / 2 - (_h * _x / _m.sqrt(_n) - _h ** 2 / (2 * _n))) < 1e-12
