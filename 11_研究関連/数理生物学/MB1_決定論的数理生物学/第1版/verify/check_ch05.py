"""MB1 第5章の本文と解答の数値・恒等式・反例を assert で確かめる（乱数は使わない）。"""
import math
import sys

import numpy as np
import scipy
import sympy as sp
from scipy.integrate import solve_ivp

print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__)


def close(a, b, tol):
    assert abs(a - b) <= tol, (a, b)


def solve(k1, km1, k2, E0, S0, t_end, C0=0.0, n=4000):
    def f(_, y):
        S, C = y
        v = k1 * (E0 - C) * S
        return [-v + km1 * C, v - (km1 + k2) * C]
    t = np.concatenate([[0.0], np.geomspace(t_end * 1e-7, t_end, n)])
    sol = solve_ivp(f, (0, t_end), [S0, C0], method="LSODA", t_eval=t, rtol=1e-11, atol=1e-13)
    assert sol.success
    return t, sol.y[0], sol.y[1]


def c_minus(Sb, E0, KM):
    b = E0 + KM + Sb
    return 2 * E0 * Sb / (b + np.sqrt(b * b - 4 * E0 * Sb))


# ---- 恒等式 ----
s, c, sig, rho, eps = sp.symbols("s c sigma rho varepsilon", positive=True)
h = (1 + sig) * s / (1 + sig * s)
a = (1 + sig * s) / (1 + sig)
fs = -eps * (s - c * (sig * s + 1 - rho) / (1 + sig))
fc = s - c * a
assert sp.simplify(a * h - s) == 0
assert sp.simplify(a * sp.diff(h, s) - 1 / (1 + sig * s)) == 0
y = c - h
assert sp.simplify(fc - sp.diff(h, s) * fs
                   - (-a * (1 + eps * sp.diff(h, s)) * y + eps * rho * sp.diff(h, s) * c / (1 + sig))) == 0
# enshu C1: 外部解の1次の項
s1, so = sp.symbols("s1 s_o")
ho = h.subs(s, so)
hp = sp.diff(ho, so)
dc0 = -hp * ho
c1 = ((1 + sig - sig * ho) * s1 - rho * dc0) / (1 + sig * so)
assert sp.simplify(c1 - (hp * s1 + rho * hp * ho / (1 + sig * so))) == 0
ds1 = -c1 - dc0
assert sp.simplify(ds1 - (-hp * s1 + hp * ho * (1 - rho / (1 + sig * so)))) == 0
# 根の微分
Sb, E0s, KMs = sp.symbols("Sb E0 KM", positive=True)
bb = E0s + KMs + Sb
Cm = (bb - sp.sqrt(bb**2 - 4 * E0s * Sb)) / 2
assert sp.simplify(sp.diff(Cm, Sb) - (E0s - Cm) / sp.sqrt(bb**2 - 4 * E0s * Sb)) == 0
assert sp.expand((E0s + KMs + Sb)**2 - 4 * E0s * Sb - ((E0s - Sb)**2 + KMs**2 + 2 * KMs * (E0s + Sb))) == 0

# ---- 例題 ----
assert (40 + 10) / 10 == 5 and 40 / 10 == 4 and 10 / 50 == 0.2
close(0.05 / (5 + 5), 0.005, 1e-15)
close(1 / (10 * 10), 0.01, 1e-15)
close(10 / (10 * 0.05), 20, 1e-12)
close(0.01 / 20, 0.2 * 0.005 * 5 / 10, 1e-15)
close((5 * math.log(2) + 2.5) / 0.5, 11.93, 0.005)
close(0.3010 / 0.4343, 0.693, 0.0005)
close(math.exp(-5), 0.0067, 5e-5)
close(0.005 * 0.2 * 2, 0.002, 1e-15)
close(0.025 * (0.0067 + 0.002), 2.2e-4, 5e-6)
close(c_minus(6, 10, 1), 5, 1e-12)
close(10 * 6 / 7, 8.57, 0.003)

# E0≈S0 の例（S0=E0=1, K_M=100）
eps_ = 1 / 101
bound = eps_ * (1 + 0.5 + 0.5 * 1.01**2)
close(bound / eps_, 2.01, 0.001)
close(bound, 0.020, 0.0002)
t, S, C = solve(1, 50, 50, 1, 1, 2000.0)
T = 50 * t / 101
sig_ = 0.01
so_ = solve_ivp(lambda _, u: -(1 + sig_) * u / (1 + sig_ * u), (0, T[-1]), [1.0], t_eval=T,
                rtol=1e-11, atol=1e-13).y[0]
err = np.max(np.abs(S + C - so_))
print("E0=S0=1, K_M=100: max total error", err)
close(err, 0.0049, 0.00005)

# 全準定常の例（E0=S0=100, K=0.5, K_M=1）
Cs = c_minus(100, 100, 1)
close(Cs, 90.49, 0.005)
lam = 101 - Cs
dlt = 0.5 * 100 / (101 * lam)
m0 = (100 - Cs) / math.sqrt(201**2 - 40000)
close(lam, 10.51, 0.005)
close(dlt, 0.047, 0.0005)
close(m0, 0.475, 0.0005)
rhs = Cs * (0.5 / lam + dlt / m0)
close(rhs, 13.3, 0.05)


def tq_total_error(k1, km1, k2, E0, S0, t_end):
    t, S, C = solve(k1, km1, k2, E0, S0, t_end)
    KM = (km1 + k2) / k1
    u = solve_ivp(lambda _, x: -k2 * c_minus(x, E0, KM), (0, t_end), [S0], t_eval=t,
                  method="LSODA", rtol=1e-11, atol=1e-13).y[0]
    return np.max(np.abs(S + C - u))


act = tq_total_error(1, 0.5, 0.5, 100, 100, 20.0)
print("tq example actual error", act, "bound", rhs)
assert act <= rhs
assert act / 100 < 0.133
n = 1e4
Cn = c_minus(n, n, 1)
dn = 0.5 * n / ((n + 1) * (n + 1 - Cn))
m0n = (n - Cn) / math.sqrt((2 * n + 1)**2 - 4 * n * n)
bn = Cn * (0.5 / (n + 1 - Cn) + dn / m0n) / n
print("n=1e4: delta", dn, "bound/S0", bn)
assert dn < 0.006 and bn < 0.02

# 反例 (b): k1=1, k_{-1}=1, k2=0.01, S0=1, E0=10
rho_b = 0.01 / 1.01
close(rho_b, 0.0099, 5e-5)
close(10 / 2.01, 4.98, 0.005)
grid = np.linspace(0, 1, 1001)
dif = np.max(np.abs(c_minus(grid, 10, 1.0) - c_minus(grid, 10, 1.01)))
print("K_d vs K_M difference", dif)
assert dif <= 0.001
Cs_b = c_minus(1, 10, 1.01)
lam_b = 11.01 - Cs_b
d_b = 0.01 * 10 / (11.01 * lam_b)
m_b = (10 - Cs_b) / math.sqrt(12.01**2 - 40)
assert Cs_b * (0.01 / lam_b + d_b / m_b) < 0.002
# (b) の迅速平衡の式 (定数 K_d=1) と K_M=1.01 の解の差
assert c_minus(1, 10, 1.0) <= 0.91 and math.sqrt(12**2 - 40) >= 10 and m_b >= 0.89
assert 0.001 / m_b <= 0.0012
tt = np.linspace(0, 2000, 2001)
sb = [solve_ivp(lambda _, u: -0.01 * c_minus(u, 10, q), (0, 2000), [1.0], t_eval=tt,
                rtol=1e-10, atol=1e-13).y[0] for q in (1.0, 1.01)]
assert np.max(np.abs(sb[0] - sb[1])) <= 0.0012
_, S_b, C_b = solve(1, 1, 0.01, 10, 1, 2000.0)
t_b = np.concatenate([[0.0], np.geomspace(2000 * 1e-7, 2000, 4000)])
assert np.max(np.abs(S_b + C_b - np.interp(t_b, tt, sb[0]))) <= 0.0032

# §5.5 初めから C(0)=C_q(S0) の場合: 0<=s,c<=1 と 0<=y<=eps*rho*(1+sigma)
for sg in (0.1, 1.0, 10.0):
    for rh in (0.05, 0.5, 1.0):
        for ep in (0.01, 1.0, 20.0):
            def fz(_, v, sg=sg, rh=rh, ep=ep):
                s_, c_ = v
                return [-ep * (s_ - c_ * (sg * s_ + 1 - rh) / (1 + sg)), s_ - c_ * (1 + sg * s_) / (1 + sg)]
            sol = solve_ivp(fz, (0, 200), [1.0, 1.0], method="LSODA", rtol=1e-10, atol=1e-12)
            s_, c_ = sol.y
            yy = c_ - (1 + sg) * s_ / (1 + sg * s_)
            assert s_.min() >= -1e-8 and s_.max() <= 1 + 1e-8 and c_.min() >= -1e-8 and c_.max() <= 1 + 1e-8
            assert yy.min() >= -1e-7 and yy.max() <= ep * rh * (1 + sg) + 1e-7

# ---- 定理の不等式を母数の格子で点検（証明の代わりではない） ----
worst = [0.0, 0.0, 0.0, 0.0]
for k1, km1, k2 in [(1, 0, 1), (1, 0.5, 0.5), (1, 5, 0.1), (2, 1, 4)]:
    KM = (km1 + k2) / k1
    K = k2 / k1
    r = k2 / (km1 + k2)
    for S0 in (0.1, 1.0, 10.0):
        for E0 in (0.01, 1.0, 30.0):
            sg = S0 / KM
            ep = E0 / (S0 + KM)
            t_end = 8 * max((S0 + KM) / (k2 * E0), 1 / (k1 * KM)) + 10 / k2
            t, S, C = solve(k1, km1, k2, E0, S0, t_end)
            # thm qss
            yv = C / (ep * S0) - (1 + sg) * (S / S0) / (1 + sg * S / S0)
            mu = 1 / (1 + sg)
            tau = k1 * (S0 + KM) * t
            lo = -np.exp(-mu * tau)
            up = ep * r * (1 + sg) * (1 - np.exp(-mu * tau))
            worst[0] = max(worst[0], np.max(lo - yv), np.max(yv - up))
            # thm uniform
            T = k2 * E0 * t / (S0 + KM)
            so_ = solve_ivp(lambda _, u: -(1 + sg) * u / (1 + sg * u), (0, T[-1]), [1.0], t_eval=T,
                            method="LSODA", rtol=1e-11, atol=1e-13).y[0]
            Ms = 2 + r + r * (1 + sg)**2
            Mc = (1 + sg) * Ms + (1 + sg) + (1 + sg)**2 + r * (1 + sg)
            sv, cv = S / S0, C / (ep * S0)
            hv = (1 + sg) * so_ / (1 + sg * so_)
            worst[1] = max(worst[1], np.max(np.abs(sv - so_)) - Ms * ep)
            worst[2] = max(worst[2], np.max(np.abs(cv - hv + np.exp(-tau))) - Mc * ep)
            # thm tq
            Cst = c_minus(S0, E0, KM)
            lT = k1 * (E0 + KM - Cst)
            dT = K * E0 / ((E0 + KM) * (E0 + KM - Cst))
            mz = (E0 - Cst) / math.sqrt((E0 + KM + S0)**2 - 4 * E0 * S0)
            yT = C - c_minus(S + C, E0, KM)
            assert dT <= r + 1e-12
            worst[3] = max(worst[3], np.max(-Cst * np.exp(-lT * t) - yT) / S0, np.max(yT - Cst * dT) / S0,
                           (tq_total_error(k1, km1, k2, E0, S0, t_end) - Cst * (k2 / lT + dT / mz)) / S0)
print("worst violation", worst)
assert max(worst) <= 1e-7

# ---- 反例 ----
# thm basic: S(0)=-1
assert 1 * (1 - 0) * (-1) < 0
# prop: k2=0, k_{-1}=1, E0=1, S0=1 では S は 0 に行かない
t, S, C = solve(1, 1, 0, 1, 1, 50.0)
assert S[-1] > 0.3
# thm uniform / qss: C(0)=E0 とした場合
sg, r = 0.1, 0.1
assert (1 + sg) / sg > 1 + r + r * (1 + sg)**2
close((1 + sg) / sg, 11, 1e-12)
close(1 + r + r * (1 + sg)**2, 1.221, 1e-12)
# thm tq: C(0)=C*, S(0)=S0
assert 0.5 / lam + dlt / m0 < 1
# チホノフの (H3) だけを外す例: z' = (-(1-T) + i) z / eps
for ep in (0.2, 0.1):
    sol = solve_ivp(lambda T, x: [(-(1 - T) * x[0] - x[1]) / ep, (x[0] - (1 - T) * x[1]) / ep],
                    (0, 3), [1.0, 0.0], rtol=1e-11, atol=1e-14)
    close(math.log(np.hypot(*sol.y[:, -1])), 1.5 / ep, 1e-4)

# ---- 演習 ----
# A1
assert (18 + 2) / 2 == 10 and 18 / 2 == 9
close(1 / 19, 0.053, 0.0005)
close(1 / 38, 0.026, 0.0005)
close(19 / 2, 9.5, 0)
close((1 / 38) / 9.5, 1 / 361, 1e-12)
sg, r = 0.9, 0.1
close((1 + r + r * (1 + sg)**2) / 19, 0.0769, 0.00005)
# A2
close(2 * math.log(10) + 3.6, 8.21, 0.005)
close(1 / 0.4343, 2.303, 0.0005)
# A3
assert sorted(np.roots([1, -8, 12]).round(12).tolist()) == [2, 6]
# B1
assert 10 * 2 / (2 + 2) == 5 and 10 * 6 / (2 + 6) == 7.5
assert (7.5 / 5)**4 == 81 / 16
# B2
assert 1 + 0.2 + 0.2 * 4 == 2.0
close(0.005 * 10, 0.05, 1e-15)
# B3
close((1 + 0.0067 + 0.01) / 2, 0.5084, 0.00005)
# B4
for E0, KM, Sv in [(4, 1, 3), (1, 10, 0.1), (100, 0.01, 100)]:
    cm = c_minus(Sv, E0, KM)
    b = E0 + KM + Sv
    close(b * cm - E0 * Sv, cm**2, 1e-6)
    assert cm / b < 0.5
# C1: s_o + eps*s1 の誤差は O(eps^2)
km1, k2 = 0.5, 0.5
KM, r, sg = 1.0, 0.5, 1.0
errs = []
for ep in (0.02, 0.01, 0.005):
    E0 = ep * 2
    Tg = np.linspace(0.3, 3, 200)
    t = Tg * 2 / (k2 * E0)

    def f(_, v):
        S, C = v
        q = (E0 - C) * S
        return [-q + km1 * C, q - (km1 + k2) * C]

    S = solve_ivp(f, (0, t[-1]), [1.0, 0.0], method="LSODA", t_eval=t, rtol=1e-12, atol=1e-14).y[0]

    def g(_, v):
        so_, s1_ = v
        ho = (1 + sg) * so_ / (1 + sg * so_)
        hp = (1 + sg) / (1 + sg * so_)**2
        return [-ho, -hp * s1_ + hp * ho * (1 - r / (1 + sg * so_))]

    o = solve_ivp(g, (0, 3), [1.0, -(1 - r / (1 + sg))], t_eval=Tg, rtol=1e-12, atol=1e-14).y
    errs.append(np.max(np.abs(S - o[0] - ep * o[1])))
print("C1 errors", errs)
assert 3.5 < errs[0] / errs[1] < 4.5 and 3.5 < errs[1] / errs[2] < 4.5
# 例題 reidai:05-composite
close(10 * 10 * 0.02, 2, 1e-12)
close(math.exp(-2), 0.1353, 5e-5)
close(2 * 0.999 / 1.999 - 0.1353, 0.864, 0.0005)
t, S, C = solve(10, 40, 10, 0.05, 5, 0.02)
print("composite example: true C", C[-1])
assert abs(C[-1] - 0.0216) <= 12.4 * 0.005 * 0.025
close(C[-1], 0.0216, 0.0002)
# 迅速平衡と準定常の相対差
Ks, Kd_, Kv = sp.symbols("S K_d K", positive=True)
assert sp.simplify(1 - (Kd_ + Ks) / (Kd_ + Kv + Ks) - Kv / (Kd_ + Kv + Ks)) == 0
# 例題 reidai:05-lineweaver
x = 1 / np.array([0.5, 2, 8])
for vals, Vt, Kt in (([2.5, 5, 8], 8.57, 1.22), ([2, 5, 8.5], 10.5, 2.13)):
    slope, icpt = np.polyfit(x, 1 / np.array(vals), 1)
    close(1 / icpt, Vt, 0.02)
    close(slope / icpt, Kt, 0.005)
print("PASS")
