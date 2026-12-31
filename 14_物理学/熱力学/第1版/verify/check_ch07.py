"""第7章（相平衡と相転移）の数値・反例・恒等式の確認。乱数は使わない。

臨界点の展開の確認は、実行前に決めた基準で行う：等面積則を別の方法
（mpmath の多次元求根）で解き、展開との差が、主張の次数
（v: tau^(3/2)、p*: tau^3）で小さくなること。tau を 1/4 にしたとき、
差の比が 4^(次数) の 0.8〜1.25 倍に入れば合格。
失敗すると AssertionError で非0終了する。
"""
import math

import mpmath as mp
import numpy as np
from scipy.optimize import brentq, minimize

mp.mp.dps = 40
R = 8.31446
kB = 1.380649e-23


def close(a, b, tol):
    assert abs(a - b) <= tol, (a, b, tol)


# ---- IAPWS-IF97 領域4（飽和線）。本文の近似とは独立な値 ----
n = [1167.0521452767, -724213.16703206, -17.073846940092, 12020.82470247,
     -3232555.0322333, 14.91510861353, -4823.2657361591, 405113.40542057,
     -0.23855557567849, 650.17534844798]


def psat(T):  # Pa
    th = T + n[8] / (T - n[9])
    A = th * th + n[0] * th + n[1]
    B = n[2] * th * th + n[3] * th + n[4]
    C = n[5] * th * th + n[6] * th + n[7]
    return 1e6 * (2 * C / (-B + math.sqrt(B * B - 4 * A * C))) ** 4


def tsat(p):
    return brentq(lambda T: psat(T) - p, 273.2, 646)


close(psat(273.16), 611.657, 0.05)
close(tsat(101325), 373.124, 0.01)
for T, lg in [(273.16, 2.786), (300, 3.548), (325, 4.131), (350, 4.620), (373.124, 5.006), (400, 5.390),
              (450, 5.970), (500, 6.422), (550, 6.786), (600, 7.092), (647.096, 7.344)]:
    close(math.log10(psat(T)), lg, 0.002)

# ---- 富士山の沸点 ----
T0, p0, L0, p = 373.1, 101.3, 40700, 63.8
T = 1 / (1 / T0 + 8.314 * 0.462 / L0)
close(math.log(p / p0), -0.462, 0.001)
close(T, 360.4, 0.05)
close(T - 273.15, 87.3, 0.05)
close(tsat(63820) - 273.15, 87.5, 0.05)

# NIST の飽和の表の値（本文の出典）
for TK, pk, vl, vg, hl, hv, kap in [(360.666, 63.82, 0.001034, 2.57873, 366.59, 2655.47, 1.026),
                                    (373.123, 101.325, 0.001043, 1.67337, 419.05, 2675.53, 1.016)]:
    M = 0.018015268
    Z = pk * 1e3 * vg * M / (R * TK)
    L = (hv - hl) / 2256.5
    close(L / (Z * (1 - vl / vg)), kap, 0.0015)
close((2655.47 - 366.59) / (2675.53 - 419.05), 1.014, 0.001)
x = 0.0000944 / 1.02
close(x, 0.0000926, 3e-7)
T2 = 1 / (0.0026802 + 0.0000926)
close(T2, 360.65, 0.03)

# 傾き：Clapeyron と IF97 の数値微分
slope_if97 = (psat(373.224) - psat(373.024)) / 0.2
L_J = 2256.5e3
dv = 1.673373 - 0.001043
close(L_J / (373.124 * dv), slope_if97, 0.003 * slope_if97)

# ---- 融解の線、スケート ----
dv_m = 1 / 999.8 - 1 / 916.7
close(dv_m, -9.07e-5, 1e-7)
sl = 333.6e3 / (273.15 * dv_m)
close(sl / 1e6, -13.5, 0.05)
press = 70 * 9.81 / 30e-6
close(press / 1e6, 23, 0.2)
close(press / abs(sl), 1.7, 0.05)
close(10 * abs(sl) / 1e6, 135, 1)
close(70 * 9.81 / (10 * abs(sl)) * 1e6, 5, 0.2)  # mm^2
close(1 / 916.7 / (1 / 999.8), 1.09, 0.005)

# ---- 三重点 ----
Lv, Lf = 45050, 6010
Ls = Lv + Lf
Tt, pt = 273.16, 611.7
close(Lv * pt / (8.314 * Tt ** 2), 44.4, 0.1)
close(Ls * pt / (8.314 * Tt ** 2), 50.3, 0.1)
close(2500.92 * 18.015 / 1000, 45.05, 0.01)
p_ice = pt * math.exp(Ls / 8.314 * (1 / Tt - 1 / 263.15))
close(p_ice, 260, 1)

# ---- 共存の条件：2相のエントロピーの和を直接最大化 ----


C = [(1.5, 0.2, -2.0), (1.5, 1.0, 0.0)]  # (c, d, u0): S = N(c log(u-u0) + d log v + s0)
Teq, peq = 1.2, 0.7


def state(k, s0):
    c, d, u0 = C[k]
    u, v = c * Teq + u0, d * Teq / peq
    s = c * math.log(u - u0) + d * math.log(v) + s0
    return u, v, u - Teq * s + peq * v


S0 = [0.0, (state(1, 0.0)[2] - state(0, 0.0)[2]) / Teq]  # mu をそろえる定数


def S(k, U, V, N):
    c, d, u0 = C[k]
    return N * (c * math.log((U - N * u0) / N) + d * math.log(V / N) + S0[k])


u1, v1, m1 = state(0, S0[0])
u2, v2, m2 = state(1, S0[1])
close(m1, m2, 1e-12)
tot = np.array([u1 + 2 * u2, v1 + 2 * v2, 3.0])


def neg(z):
    U, V, N = z
    Ub, Vb, Nb = tot - z
    if not (N > 0 and Nb > 0 and V > 0 and Vb > 0 and U - N * C[0][2] > 0 and Ub - Nb * C[1][2] > 0):
        return 1e9
    return -(S(0, U, V, N) + S(1, Ub, Vb, Nb))


best = min((minimize(neg, z0, method="Nelder-Mead", options={"xatol": 1e-11, "fatol": 1e-14, "maxiter": 40000})
            for z0 in ([0.0, 0.5, 1.2], [-0.5, 1.0, 1.5], [0.5, 0.3, 0.8])), key=lambda r: r.fun)


def intensive(k, z, h=1e-6):
    g = [(S(k, *(z + h * e)) - S(k, *(z - h * e))) / (2 * h) for e in np.eye(3)]
    T = 1 / g[0]
    return np.array([T, g[1] * T, -g[2] * T])


assert 0 < best.x[2] < 3
assert np.allclose(intensive(0, best.x), intensive(1, tot - best.x), atol=1e-4)

# ---- 反例 Δv=0 ----
s0, c = 1.0, 2.0
assert all(c * d * d + 1.0 * s0 > 0 for d in np.linspace(-1, 1, 11))  # T<T0 では解なし
close(math.sqrt(s0 * 0.5 / c), 0.5, 1e-12)  # T>T0 では p0±0.5

# ---- 臨界点（差分）と Z_c ----
a, b = 0.364, 4.27e-5
P = lambda v, T: mp.mpf(8.314) * T / (v - b) - a / v ** 2
vc, Tc, pc = 3 * b, 8 * a / (27 * 8.314 * b), a / (27 * b * b)
h = mp.mpf(1e-8)
vcm = mp.mpf(vc)
d1 = (P(vcm + h, Tc) - P(vcm - h, Tc)) / (2 * h)
d2 = (P(vcm + h, Tc) - 2 * P(vcm, Tc) + P(vcm - h, Tc)) / h ** 2
assert abs(d1 * vc / pc) < 1e-5 and abs(d2 * vc ** 2 / pc) < 1e-4
close(Tc, 303.8, 0.1)
close(pc / 1e6, 7.39, 0.005)
close(vc, 1.281e-4, 1e-7)
close(7.38e6 / (8.314 * 304.18 * 10600), 0.275, 0.001)


# ---- 展開 ----
def pr(v, T):
    return 8 * T / (3 * v - 1) - 3 / v ** 2


def poly(f, t):
    return 1 + 4 * t - 6 * t * f + 9 * t * f ** 2 - 1.5 * f ** 3 + mp.mpf(21) / 4 * f ** 4 - mp.mpf(27) / 2 * t * f ** 3


res = []
for e in [mp.mpf("0.02"), mp.mpf("0.01")]:
    res.append(abs(pr(1 + e, 1 - e * e) - poly(e, -e * e)))
assert 0.8 * 32 < res[0] / res[1] < 1.25 * 32  # 残りは O(eps^5)


# ---- 等面積則の数値解 ----
def coexist(tau):
    T = 1 - mp.mpf(tau)
    e = mp.sqrt(tau)
    F = lambda v: -8 * T / 3 * mp.log(3 * v - 1) - 3 / v

    def eqs(vl, vg):
        return [pr(vl, T) - pr(vg, T), F(vg) - F(vl) + pr(vl, T) * (vg - vl)]

    if tau <= 0.011:
        start = (1 - 2 * e + 3.6 * e * e, 1 + 2 * e + 3.6 * e * e)
    else:  # 大きい tau は既知の値の近くから
        start = min([(0.5534, 3.128), (0.6034, 2.349), (0.6842, 1.7271), (0.8309, 1.243)],
                    key=lambda q: abs(1 - mp.mpf(tau) - {0.5534: 0.85, 0.6034: 0.9, 0.6842: 0.95, 0.8309: 0.99}[q[0]]))
    vl, vg = mp.findroot(eqs, start)
    assert vl < 1 < vg
    return vl, vg, pr(vl, T), T


errs = []
for tau in [mp.mpf("0.0004"), mp.mpf("0.0001")]:
    vl, vg, ps, T = coexist(tau)
    e = mp.sqrt(tau)
    errs.append((abs(vg - 1 - 2 * e - 3.6 * tau), abs(vl - 1 + 2 * e - 3.6 * tau),
                 abs(ps - (1 - 4 * tau + mp.mpf(24) / 5 * tau ** 2)), abs(vg - vl - 4 * e)))
for i, order in [(0, 1.5), (1, 1.5), (2, 3), (3, 1.5)]:
    ratio = errs[0][i] / errs[1][i]
    print("order", order, float(ratio))
    assert 0.8 * 4 ** order < ratio < 1.25 * 4 ** order

vl, vg, ps, T = coexist(mp.mpf("0.01"))
close(float(vg - 1), 0.2430, 5e-5)
close(float(vl - 1), -0.1691, 5e-5)
close(float(ps), 0.96048, 5e-6)
close(0.2 + 0.036, 0.2360, 1e-9)
close(1 - 0.04 + 4.8e-4, 0.96048, 1e-9)
vl, vg, ps, T = coexist(mp.mpf("0.1"))
close(float(vg), 2.349, 0.001)
close(float(vl), 0.6034, 0.0002)
close(1 + 2 * math.sqrt(0.1) + 0.36, 1.99, 0.005)

# 図の共存曲線の座標
for Tr, a1, b1 in [(0.85, 0.5534, 3.128), (0.95, 0.6842, 1.7271), (0.99, 0.8309, 1.2430)]:
    vl, vg, ps, _ = coexist(1 - mp.mpf(str(Tr)))
    close(float(vl), a1, 0.001)
    close(float(vg), b1, 0.002)

# κ_T
for tau in [mp.mpf("1e-4")]:
    vl, vg, ps, T = coexist(tau)
    for v in (vl, vg):
        k = -1 / (v * mp.diff(lambda w: pr(w, T), v))
        close(float(k * 12 * tau), 1, 0.05)
close(float(-mp.diff(lambda w: pr(w, mp.mpf("1.02")), 1)), 0.12, 1e-12)
close(float((pr(mp.mpf("1.001"), 1) - 1) / mp.mpf("0.001") ** 3), -1.5, 0.01)

# 凸包（格子）でも同じ共存体積
vs = np.linspace(0.5, 2.0, 30001)
fv = -8 * 0.95 / 3 * np.log(3 * vs - 1) - 3 / vs
hull = []
for X, Y in zip(vs, fv):
    while len(hull) >= 2 and ((hull[-1][0] - hull[-2][0]) * (Y - hull[-2][1])
                              - (hull[-1][1] - hull[-2][1]) * (X - hull[-2][0])) <= 0:
        hull.pop()
    hull.append((X, Y))
xs = [q[0] for q in hull]
i = int(np.argmax(np.diff(xs)))
close(xs[i], 0.6842, 0.002)
close(xs[i + 1], 1.7271, 0.002)

# 反例 phi^6
for tau in [0.1, 0.01]:
    r = minimize(lambda z: -tau * z[0] ** 2 + z[0] ** 6, [0.5], method="Nelder-Mead", options={"xatol": 1e-12, "fatol": 1e-16})
    close(abs(r.x[0]), (tau / 3) ** 0.25, 1e-5)

# ---- 核生成 ----
sig, v, T = 0.073, 3.0e-29, 300
kT = kB * T
for ratio, rs_, G_ in [(4, 7.6e-10, 43), (1.01, 1.06e-7, 8.3e5)]:
    dmu = kT * math.log(ratio)
    dG = lambda r: -4 * math.pi * r ** 3 / (3 * v) * dmu + 4 * math.pi * r * r * sig
    rs = 2 * sig * v / dmu
    num = brentq(lambda r: (dG(r * 1.0001) - dG(r * 0.9999)) / kT, rs / 3, rs * 1.4, xtol=1e-18)
    close(num / rs, 1, 1e-5)
    Gs = 16 * math.pi * sig ** 3 * v ** 2 / (3 * dmu ** 2)
    close(dG(rs) / Gs, 1, 1e-10)
    close(rs / rs_, 1, 0.02)
    close(Gs / kT / G_, 1, 0.03)
    if ratio == 4:
        close(4 * math.pi * rs ** 3 / (3 * v), 62, 0.5)
        close(Gs, 1.8e-19, 0.03e-19)
close(math.log(4) / math.log(1.01), 139, 0.5)
for r, val in [(1e-8, 1.11), (1e-9, 2.88)]:
    close(math.exp(2 * sig * v / (r * kT)), val, 0.01)
psup, sg = 143.4e3 - 101.325e3, 0.057
rs = 2 * sg / psup
close(rs, 2.7e-6, 0.05e-6)
Gs = 16 * math.pi * sg ** 3 / (3 * psup ** 2)
close(Gs, 1.8e-12, 0.1e-12)
assert 2.5e8 < Gs / (kB * 383.15) < 3.5e8

# ---- 凝固点降下、沸点上昇 ----
K = 8.314 * 273.15 ** 2 / 6010
close(K, 103, 0.5)
xx = 1 / (55.5 + 1)
close(xx, 0.018, 0.0005)
close(K * xx, 1.8, 0.05)
close(333.6 * 18.015, 6010, 1)
# 厳密（L一定のモデル）と線形の比較
L = 6010
exact = 1 / (1 / 273.15 - 8.314 * math.log(1 - xx) / L)
close((273.15 - exact) / (K * xx), 1, 0.03)
Kb = 8.314 * 373.15 ** 2 / 40650
close(Kb * xx, 0.50, 0.01)

# ---- 演習の数値 ----
LA = 8.314 * math.log(101.3 / 70.1) / (1 / 363.15 - 1 / 373.15)
close(LA / 1000, 41.5, 0.05)
L0, T0, dc, T = 40650, 373.12, -42, 360.67
lnp = (L0 - dc * T0) / 8.314 * (1 / T0 - 1 / T) + dc / 8.314 * math.log(T / T0)
num = mp.quad(lambda s: (L0 + dc * (s - T0)) / (8.314 * s * s), [T0, T])
close(lnp, float(num), 1e-10)
close(101.3 * math.exp(lnp), 64.3, 0.1)

# 潜熱 16 sqrt(tau)
for tau in [mp.mpf("1e-4")]:
    vl, vg, ps, T = coexist(tau)
    d = mp.mpf("1e-6")
    slope = (coexist(tau - d)[2] - coexist(tau + d)[2]) / (2 * d)
    close(float(T * (vg - vl) * slope / (16 * mp.sqrt(tau))), 1, 0.01)

# ラウール：共存を数値で確かめる
pA, pB, x, z = 2.0, 1.0, 0.3, 0.35
ptot = x * pA + (1 - x) * pB
y = x * pA / ptot
assert y >= x
close(math.log(x), math.log(y * ptot / pA), 1e-12)
close(math.log(1 - x), math.log((1 - y) * ptot / pB), 1e-12)
ng = (z - x) / (y - x)
close((1 - ng) * x + ng * y, z, 1e-12)

# ラプラスとケルビン：閉じた容器の F を直接停留させる
sig_, vl_, ps_ = 0.05, 1e-3, 1.0  # 無次元の試験値（kT=1）
Vtot, Ntot = 2000.0, 3000.0
r_eq = []


def eqs(u):
    r, ng_ = u
    Vl = 4 * math.pi * r ** 3 / 3
    pg = ng_ / (Vtot - Vl)
    pl = pg + 2 * sig_ * 100 / r
    mu_g = math.log(pg / ps_)
    mu_l = vl_ * (pl - ps_)
    Nl = Vl / vl_
    return [mu_g - mu_l, (Nl + ng_ - Ntot) / Ntot]


from scipy.optimize import fsolve
sol = fsolve(eqs, [0.8, 0.9 * Ntot], xtol=1e-12)
assert max(map(abs, eqs(sol))) < 1e-8
r, ng_ = sol
pg = ng_ / (Vtot - 4 * math.pi * r ** 3 / 3)
close(math.log(pg / ps_) / (2 * sig_ * 100 * vl_ / r), 1, 0.01)

# ---- 図7.2の融解の線：0℃の傾きを一定とした座標 ----
for TK, lg in [(272.57, 6.9), (270.82, 7.5), (263.83, 8.1)]:
    close(273.16 - (10 ** lg - 611.657) / 1.35e7, TK, 0.01)


# ---- IAPWS R14-08 の氷Ihの融解圧 ----
def pmelt(T):
    th = T / 273.16
    return 611.657 * (1 + 0.119539337e7 * (1 - th ** 3) + 0.808183159e5 * (1 - th ** 25.75)
                      + 0.333826860e4 * (1 - th ** 103.75))


close(pmelt(260.0) / 1e6, 138.268, 0.001)
close(pmelt(263.15) / 1e6, 110, 0.5)
close(70 * 9.81 / pmelt(263.15) * 1e6, 6.2, 0.1)  # mm^2

# ---- 混合物の2相：エントロピーの和を直接最大化（第3の成分は相2にだけある） ----
cv = 1.5


def Smix(U, V, Ns, s0):
    N = sum(Ns)
    return N * (cv * math.log(U / N) + math.log(V / N)) + sum(k * (a - math.log(k / N)) for k, a in zip(Ns, s0))


s1_0, s2_0 = [0.3, -0.2], [-0.4, 0.5, 0.1]
Um, Vm, NA_, NB_, NC_ = 10.0, 8.0, 3.0, 2.0, 1.0


def neg_mix(z):
    U, V, a, b = z
    if not (0 < U < Um and 0 < V < Vm and 0 < a < NA_ and 0 < b < NB_):
        return 1e9
    return -(Smix(U, V, [a, b], s1_0) + Smix(Um - U, Vm - V, [NA_ - a, NB_ - b, NC_], s2_0))


zm = minimize(neg_mix, [5, 4, 1.5, 1], method="Nelder-Mead",
              options={"xatol": 1e-11, "fatol": 1e-14, "maxiter": 40000}).x


def inten(U, V, Ns, s0, h=1e-6):
    T_ = 2 * h / (Smix(U + h, V, Ns, s0) - Smix(U - h, V, Ns, s0))
    p_ = T_ * (Smix(U, V + h, Ns, s0) - Smix(U, V - h, Ns, s0)) / (2 * h)
    mu = []
    for i in range(len(Ns)):
        up, dn = list(Ns), list(Ns)
        up[i] += h
        dn[i] -= h
        mu.append(-T_ * (Smix(U, V, up, s0) - Smix(U, V, dn, s0)) / (2 * h))
    return T_, p_, mu


i1 = inten(zm[0], zm[1], [zm[2], zm[3]], s1_0)
i2 = inten(Um - zm[0], Vm - zm[1], [NA_ - zm[2], NB_ - zm[3], NC_], s2_0)
for a_, b_ in [(i1[0], i2[0]), (i1[1], i2[1]), (i1[2][0], i2[2][0]), (i1[2][1], i2[2][1])]:
    close(a_, b_, 1e-4)

# ---- 非圧縮の液滴（閉じた容器）：N_l だけの F の微分（kT=1、p_s=1、mu_g(p)=log p） ----
vl2, sg2, Vt2, Nt2 = 1e-3, 5.0, 2000.0, 3000.0
f_l = -vl2 * 1.0  # mu_l(p) = f_l + p v_l、mu_l(1) = 0


def F2(Nl):
    rr = (3 * Nl * vl2 / (4 * math.pi)) ** (1 / 3)
    Ng, Vg = Nt2 - Nl, Vt2 - Nl * vl2
    return Nl * f_l + Ng * (math.log(Ng / Vg) - 1) + 4 * math.pi * rr ** 2 * sg2


for Nl in [200.0, 800.0]:
    rr = (3 * Nl * vl2 / (4 * math.pi)) ** (1 / 3)
    pg = (Nt2 - Nl) / (Vt2 - Nl * vl2)
    lhs = f_l - math.log(pg) + vl2 * (pg + 2 * sg2 / rr)
    close((F2(Nl + 1e-3) - F2(Nl - 1e-3)) / 2e-3, lhs, 1e-6)

print("OK ch07")
