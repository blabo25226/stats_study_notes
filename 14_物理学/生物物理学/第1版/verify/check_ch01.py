"""PH12 第1章の検算（決定的）。本文と解答の数値を、式の写しだけでなく別の方法でも確かめる。
不一致があれば AssertionError で非0終了する。"""
import math
import sys

import numpy as np
from scipy.integrate import dblquad, solve_ivp

kB, NA, qe = 1.380649e-23, 6.02214076e23, 1.602176634e-19


def close(a, b, rel=5e-3):
    assert abs(a - b) <= rel * abs(b), (a, b)


# ---- 単位換算 ----
kT = kB * 300
close(kT / 1e-21, 4.14, 1e-3)
close(kT / qe, 0.02585, 1e-3)
close(kT * NA / 1000, 2.494, 1e-3)
close(kB * 310 / 1e-21, 4.28, 1e-3)
close(kB * 310 / qe * 1000, 26.7, 2e-3)
close(kB * 310 * NA / 1000, 2.58, 2e-3)
close(40e-21 / (kB * 310), 9.3, 1e-2)

# ---- 濃度と数 ----
close(1e-9 * 1e-15 * NA, 0.60, 1e-2)
close(3e6 / (1e-15 * NA), 5e-3, 1e-2)
close(20 / (1e-15 * NA), 33e-9, 1e-2)
close(1e-6 * (4 / 3 * math.pi * 10**3) * 1e-15 * NA, 2.5e6, 1e-2)
close(math.exp(-0.60), 0.549, 1e-3)
close(1 / math.sqrt(0.60), 1.29, 1e-2)
close(1 / math.sqrt(602), 0.041, 1e-2)

# 二量体の反例: K~Po(lam/2), N=2K の平均と分散を分布の総和で
lam = 3.7
pm = [math.exp(-lam / 2) * (lam / 2) ** k / math.factorial(k) for k in range(80)]
m = sum(2 * k * p for k, p in enumerate(pm))
v = sum((2 * k) ** 2 * p for k, p in enumerate(pm)) - m * m
close(m, lam, 1e-10)
close(v, 2 * lam, 1e-10)


# 演習B3: 複合ポアソン（固まりの大きさ 1 か 4）を畳み込みで総当たり
def compound(nu, pmf, nmax=400):
    out = np.zeros(nmax)
    term = np.zeros(nmax)
    term[0] = 1.0
    w = math.exp(-nu)
    for k in range(1, 80):
        out += w * term
        term = np.convolve(term, pmf)[:nmax]
        w *= nu / k
    n = np.arange(nmax)
    mean = (n * out).sum()
    return mean, (n * n * out).sum() - mean**2


for pmf, nu in (([0, 0, 0, 1.0], 2.0), ([0, 2 / 3, 0, 0, 1 / 3], 3.0)):
    mean, var = compound(nu, np.array(pmf))
    close(mean, 6.0, 1e-8)
    close(var / mean, 3.0, 1e-8)


# ---- 平均脱出時間: 球対称の後退方程式を差分で解く ----
def exit_time_fd(d, R=1.0, D=1.0, n=800):
    h = R / n
    A = np.zeros((n, n))
    b = -np.ones(n)
    r = np.arange(n) * h
    A[0, 0], A[0, 1] = -2 * d * D / h**2, 2 * d * D / h**2  # 中心: Δf = d f''
    for i in range(1, n):
        A[i, i] = -2 * D / h**2
        A[i, i - 1] = D / h**2 - D * (d - 1) / (2 * h * r[i])
        if i + 1 < n:
            A[i, i + 1] = D / h**2 + D * (d - 1) / (2 * h * r[i])
    return r, np.linalg.solve(A, b)


for d in (1, 2, 3, 5):
    r, f = exit_time_fd(d)
    close(f[0], 1 / (2 * d), 1e-3)
    close(f[400], (1 - r[400] ** 2) / (2 * d), 1e-3)
    # 一様な出発点の平均（体積の重み）
    w = d * r ** (d - 1)
    y = w * f
    avg = (y[:-1] + y[1:]).sum() / 2 * (r[1] - r[0]) + y[-1] * (r[1] - r[0]) / 2
    close(avg, 1 / (d * (d + 2)), 3e-3)

# 表の時間
D, v0 = 10.0, 1.0
for L, td, tt in ((1, 0.05, 1), (10, 5, 10), (100, 500, 100), (1e4, 5e6, 1e4), (1e6, 5e10, 1e6)):
    close(L**2 / (2 * D), td, 1e-9)
    close(L / v0, tt, 1e-9)
close(5e10 / 3.156e7, 1600, 2e-2)
close(1 / 60, 0.0167, 1e-2)

# ---- 無次元数 ----
rho, mu = 1e3, 1e-3
close(rho * 30e-6 * 1e-6 / mu, 3e-5)
close(rho * 1e-12 * 2 * math.pi * 100 / mu, 6.3e-4)
close(rho * 1 * 2 / mu, 2e6)
taup = 2 * rho * 1e-12 / (9 * mu)
close(taup, 2.2e-7, 2e-2)
close(30e-6 * taup, 6.7e-12, 1e-2)
# 惰走: m dv/dt = -6 pi mu r0 v を数値積分
mass = rho * 4 / 3 * math.pi * 1e-18
sol = solve_ivp(lambda t, y: [y[1], -6 * math.pi * mu * 1e-6 / mass * y[1]], (0, 20 * taup), [0, 30e-6],
                rtol=1e-10, atol=1e-22)
close(sol.y[0, -1], 30e-6 * taup, 1e-6)
close(rho * 5e-5 * 5e-5 / mu, 2.5e-3)
close(rho * 2.5e-9 * 2 * math.pi * 30 / mu, 0.47, 1e-2)

# ---- ATP ----
RT = 2.479
dg = -32.5 + RT * math.log(1e-3)
close(dg, -49.6, 2e-3)
close(dg / RT, -20.0, 2e-3)
dg2 = -32 + RT * math.log(2e-3)
close(dg2, -47.4, 2e-3)
close(dg2 / RT, -19.1, 2e-3)
close(RT * math.log(2), 1.72, 2e-3)
close(math.exp(32 / RT), 4.0e5, 2e-2)


# ---- ホタテ貝の定理: 壁がある（A が位置に依存する）例を時間で積分 ----
def A_wall(x, th):
    return math.cos(th) / (1 + x * x) + 0.3 * math.sin(2 * th + x)


theta = lambda t: math.sin(2 * math.pi * t**3)  # 行きと帰りで速さが違う
dtheta = lambda t: math.cos(2 * math.pi * t**3) * 6 * math.pi * t**2
sol = solve_ivp(lambda t, x: [A_wall(x[0], theta(t)) * dtheta(t)], (0, 1), [0.4], rtol=1e-11, atol=1e-13,
                dense_output=True)
assert abs(sol.y[0, -1] - 0.4) < 1e-8
assert np.ptp(sol.sol(np.linspace(0, 1, 400))[0]) > 0.3  # 途中では動いている


# ---- 3球の泳ぎ手 ----
def velocities(L1, L2, dL1, dL2, r0=1.0, mu_=1.0):
    """オセーン相互作用の 3x3 を解く（r0/L の展開をしない）。返り値は中心の速度と力。"""
    x = np.array([0.0, L1, L1 + L2])
    H = np.empty((3, 3))
    for i in range(3):
        for j in range(3):
            H[i, j] = 1 / (6 * math.pi * mu_ * r0) if i == j else 1 / (4 * math.pi * mu_ * abs(x[i] - x[j]))
    u = np.array([-(2 * dL1 + dL2) / 3, (dL1 - dL2) / 3, (dL1 + 2 * dL2) / 3])
    # H F - V = u,  sum F = 0
    M = np.zeros((4, 4))
    M[:3, :3] = H
    M[:3, 3] = -1
    M[3, :3] = 1
    s = np.linalg.solve(M, np.r_[u, 0.0])
    return s[3], s[:3]


def A_first(L1, L2, r0=1.0):
    return (r0 / 6 * (-1 / L1 + 2 / L2 - 1 / (L1 + L2)), r0 / 6 * (-2 / L1 + 1 / L2 + 1 / (L1 + L2)))


# 1次の式は、r0 が小さい極限で数値解に一致する（相対誤差が r0 に比例）
errs = []
for r0 in (0.1, 0.01):
    V, _ = velocities(7.0, 9.0, 1.0, -0.4, r0=r0)
    a1, a2 = A_first(7.0, 9.0, r0)
    errs.append(abs(V / (a1 * 1.0 + a2 * (-0.4)) - 1))
assert errs[1] < 5e-3 and 7 < errs[0] / errs[1] < 13, errs


def loop_square(lo=6.0, hi=10.0, full=True, n=400):
    """(10,10)→(6,10)→(6,6)→(10,6)→(10,10) の線積分（中点則）。"""
    pts = [(hi, hi), (lo, hi), (lo, lo), (hi, lo), (hi, hi)]
    tot = 0.0
    for (a, b), (c, d) in zip(pts[:-1], pts[1:]):
        for k in range(n):
            s = (k + 0.5) / n
            L1, L2 = a + s * (c - a), b + s * (d - b)
            dL1, dL2 = (c - a) / n, (d - b) / n
            if full:
                tot += velocities(L1, L2, dL1, dL2)[0]
            else:
                a1, a2 = A_first(L1, L2)
                tot += a1 * dL1 + a2 * dL2
    return tot


area, _ = dblquad(lambda y, x: (1 / x**2 + 1 / y**2 - 1 / (x + y) ** 2) / 3, 6, 10, 6, 10)
line1 = loop_square(full=False)
linef = loop_square(full=True)
close(line1, area, 1e-5)
close(area, 0.156, 3e-3)
close((8 / 15 - math.log(16 / 15)) / 3, area, 1e-8)
close(1.75 / 64 / 3 * 16, 0.146, 2e-3)
assert 0.13 < linef < 0.19, linef
print("three-sphere: first order", round(area, 4), " full Oseen", round(linef, 4))


# 演習C1: 正弦の形の変化
def ellipse(b1, b2, p1, p2, L=10.0, n=2000):
    tot = 0.0
    for k in range(n):
        u = 2 * math.pi * (k + 0.5) / n
        L1, L2 = L + b1 * math.sin(u + p1), L + b2 * math.sin(u + p2)
        a1, a2 = A_first(L1, L2)
        tot += (a1 * b1 * math.cos(u + p1) + a2 * b2 * math.cos(u + p2)) * 2 * math.pi / n
    return tot


pred = lambda b1, b2, dp: 7 * math.pi * b1 * b2 * math.sin(dp) / (12 * 100)
e1 = abs(ellipse(0.4, 0.3, 1.1, 0.2) - pred(0.4, 0.3, 0.9))
e2 = abs(ellipse(0.2, 0.15, 1.1, 0.2) - pred(0.2, 0.15, 0.9))
assert e2 < 1e-6 and 12 < e1 / e2 < 20, (e1, e2)  # 誤差は b^4
assert abs(ellipse(2.0, 1.0, 0.7, 0.7)) < 1e-12
assert ellipse(1, 1, math.pi / 2, 0) > 0


# ---- 慣性のある往復（演習C2） ----
def mean_v(M, m, g0, al, b, w):
    P = 2 * math.pi / w

    def f(t, y):
        v, x = y
        g = g0 * (1 + al * math.sin(w * t))
        return [(m * b * w * w * math.sin(w * t) - g * v) / (M + m), v]

    # 周期解: v(P) は v(0) の1次式
    a = solve_ivp(f, (0, P), [0.0, 0.0], rtol=1e-11, atol=1e-13).y[:, -1][0]
    b1 = solve_ivp(f, (0, P), [1.0, 0.0], rtol=1e-11, atol=1e-13).y[:, -1][0]
    v_start = a / (1 - (b1 - a))
    s = solve_ivp(f, (0, P), [v_start, 0.0], rtol=1e-11, atol=1e-13)
    assert abs(s.y[0, -1] - v_start) < 1e-8
    return s.y[1, -1] / P


M_, m_, g0, b_, w = 2.0, 1.0, 1.5, 0.7, 1.3
tau = (M_ + m_) / g0
for al in (0.05, 0.01):
    th = -al * m_ * b_ * w * w / (2 * g0 * (1 + w * w * tau * tau))
    assert abs(mean_v(M_, m_, g0, al, b_, w) - th) < 0.2 * al * al, al
assert abs(mean_v(M_, m_, g0, 0.0, b_, w)) < 1e-9
assert abs(mean_v(2e-4, 1e-4, g0, 0.3, b_, w)) < 1e-4
# ---- 例題の4段ごとの移動（図） ----
from scipy.integrate import quad

steps = [quad(lambda s: A_first(s, 10)[0], 10, 6)[0], quad(lambda s: A_first(6, s)[1], 10, 6)[0],
         quad(lambda s: A_first(s, 6)[0], 6, 10)[0], quad(lambda s: A_first(10, s)[1], 6, 10)[0]]
for got, want in zip(steps, (-0.011, 0.089, 0.089, -0.011)):
    assert abs(got - want) < 5e-4, steps
close(sum(steps), area, 1e-8)

# ---- 演習A4, B5 ----
close(20 * 4.14 / 8, 10.35, 1e-3)
close(40 / 82.8, 0.48, 1e-2)
close(rho * 1e-12 / (mu * taup), 4.5, 1e-9)

# ---- 演習C3: 到達時刻の2次モーメントを後退方程式の差分で解く ----
n_, R_, D_ = 1000, 1.3, 0.7
h_ = 2 * R_ / n_
xs = -R_ + h_ * np.arange(1, n_)
Lap = (np.diag(-2 * np.ones(n_ - 1)) + np.diag(np.ones(n_ - 2), 1) + np.diag(np.ones(n_ - 2), -1)) * D_ / h_**2
m1 = np.linalg.solve(Lap, -np.ones(n_ - 1))
m2 = np.linalg.solve(Lap, -2 * m1)
assert np.max(np.abs(m2 - (xs**4 - 6 * R_**2 * xs**2 + 5 * R_**4) / (12 * D_**2))) < 1e-4


# ---- 演習D1: 計量と、同じ長さの正方形と楕円 ----
def metric(L1, L2):
    g = np.empty((2, 2))
    for a, ea in enumerate(((1, 0), (0, 1))):
        F_a = velocities(L1, L2, *ea)[1]
        for b_, eb in enumerate(((1, 0), (0, 1))):
            V_b = velocities(L1, L2, *eb)[0]
            u_b = np.array([-(2 * eb[0] + eb[1]) / 3, (eb[0] - eb[1]) / 3, (eb[0] + 2 * eb[1]) / 3])
            g[a, b_] = F_a @ (V_b + u_b)
    return g


G0 = metric(10, 10)
close(G0[0, 0], 14.00, 1e-3)
close(G0[0, 1], 6.38, 1e-3)
# 中心での回転 dA2/dL1 - dA1/dL2 を、展開しない 3x3 の中心差分で求める
e_ = 1e-4
om0 = (velocities(10 + e_, 10, 0, 1)[0] - velocities(10 - e_, 10, 0, 1)[0]
       - velocities(10, 10 + e_, 1, 0)[0] + velocities(10, 10 - e_, 1, 0)[0]) / (2 * e_)
close(om0, 6.30e-3, 1e-3)
close(om0 / (7 / 1200), 1.08, 2e-3)
close(om0 / (4 * math.pi * math.sqrt(np.linalg.det(G0))), 4.03e-5, 2e-3)
close(om0 / (16 * G0[0, 0]), 2.81e-5, 3e-3)
ev, Q_ = np.linalg.eigh(G0)
Gmh = Q_ @ np.diag(ev**-0.5) @ Q_.T


def loop(path, n):
    """path(s), s in [0,1) -> (L, dL/ds)。長さ、変位、振れ幅、min L。"""
    length = X = amp = 0.0
    lo = 1e9
    for k in range(n):
        L, dL = path((k + 0.5) / n)
        length += math.sqrt(dL @ metric(*L) @ dL) / n
        X += velocities(*L, *dL)[0] / n
        amp = max(amp, np.abs(L - 10).max())
        lo = min(lo, L.min())
    return length, X, amp, lo


def square(h):
    P_ = np.array([(10 + h, 10 + h), (10 - h, 10 + h), (10 - h, 10 - h), (10 + h, 10 - h), (10 + h, 10 + h)], float)

    def path(s):
        i = int(4 * s)
        return P_[i] + (4 * s - i) * (P_[i + 1] - P_[i]), 4 * (P_[i + 1] - P_[i])

    return path


def oval(R):
    def path(s):
        u = 2 * math.pi * s
        return (10 + R * Gmh @ np.array([math.cos(u), math.sin(u)]),
                2 * math.pi * R * Gmh @ np.array([-math.sin(u), math.cos(u)]))

    return path


from scipy.optimize import brentq

# 小さい道の dX/l^2 が、上の小振幅の値と一致する
for path_, lim in ((square(0.05), om0 / (16 * G0[0, 0])),
                   (oval(0.3), om0 / (4 * math.pi * math.sqrt(np.linalg.det(G0))))):
    l_, x_, _, _ = loop(path_, 400)
    close(x_ / l_**2, lim, 2e-3)

for h, ell, Xs, Xe, amp_, ratio in ((1, 29.9, 0.0255, 0.0366, 1.43, 0.12), (2, 59.9, 0.105, 0.154, 2.86, 0.14)):
    ls, xs_, _, _ = loop(square(h), 400)
    R = brentq(lambda R: loop(oval(R), 100)[0] - ls, 0.7 * ls / (2 * math.pi), 1.2 * ls / (2 * math.pi))
    le, xe, a_, lo = loop(oval(R), 400)
    le2, xe2, _, _ = loop(oval(R), 800)
    close(ls, ell, 2e-3)
    close(xs_, Xs, 5e-3)
    close(xe, Xe, 5e-3)
    close(xe2, xe, 1e-4)
    close(a_, amp_, 5e-3)
    assert abs(1 / lo - ratio) < 5e-3, 1 / lo
ls4, xs4, _, _ = loop(square(4), 400)
close(ls4, 119.8, 1e-3)
close(xs4, 0.483, 2e-3)
R = brentq(lambda R: loop(oval(R), 100)[0] - ls4, 0.7 * ls4 / (2 * math.pi), 1.2 * ls4 / (2 * math.pi))
close(loop(oval(R), 400)[2], 5.71, 3e-3)

print("all checks passed", sys.version.split()[0], np.__version__)
