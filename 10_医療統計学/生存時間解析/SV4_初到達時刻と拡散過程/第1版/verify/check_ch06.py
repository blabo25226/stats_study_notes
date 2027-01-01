"""SV4 第6章の検算（決定論的な計算。図の座標は固定シードの乱数）。python check_ch06.py [--coords]
不一致なら AssertionError で非0終了する。"""
import sys
from math import cosh, exp, log, sinh, sqrt, tanh, erf, pi

import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.linalg import eigh_tridiagonal, solve_banded

N = 0


def close(a, b, tol=1e-6, msg=""):
    global N
    N += 1
    assert abs(a - b) <= tol * max(1.0, abs(b)), (msg, a, b)


def ok(c, msg=""):
    global N
    N += 1
    assert c, msg


def moments(t, b0, b1, sig, kap, m0, g0):
    def f(_, y):
        m, g, L = y
        return [b0 + b1 * m - kap * g * m, 2 * b1 * g + sig**2 - kap * g**2, kap * (m * m + g) / 2]
    s = solve_ivp(f, (0, t), [m0, g0, 0.0], rtol=1e-11, atol=1e-13)
    return s.y[:, -1]


# ---- 定理: 二次のハザード。c, beta, a の方程式と正規分布の平均 ----
def char_via_u(t, eta, b0, b1, sig, kap, m0, g0):
    def f(_, y):
        c, br, bi, ar, ai = y
        beta = br + 1j * bi
        dc = 2 * b1 * c - sig**2 * c**2 + kap
        db = b1 * beta + b0 * c - sig**2 * c * beta
        da = b0 * beta - sig**2 * beta**2 / 2 + sig**2 * c / 2
        return [dc, db.real, db.imag, da.real, da.imag]
    y = solve_ivp(f, (0, t), [0, 0, -eta, 0, 0], rtol=1e-11, atol=1e-13).y[:, -1]
    c, beta, a = y[0], y[1] + 1j * y[2], y[3] + 1j * y[4]
    d = 1 + c * g0
    return np.exp(-a) / sqrt(d) * np.exp(-(c * m0**2 + 2 * beta * m0 - g0 * beta**2) / (2 * d))


for (b0, b1, sig, kap, m0, g0) in [(0.5, -1, 1, 2, 1.5, 0.25), (-0.3, 0.4, 0.7, 1.5, -1, 0), (1, 0, 1.2, 0.5, 0, 2)]:
    for t in (0.3, 1.5):
        m, g, Lam = moments(t, b0, b1, sig, kap, m0, g0)
        for eta in (0.0, 0.7, -2.0):
            v = char_via_u(t, eta, b0, b1, sig, kap, m0, g0)
            w = exp(-Lam) * np.exp(1j * eta * m - eta**2 * g / 2)
            close(v.real, w.real, 1e-7, "char re")
            close(v.imag, w.imag, 1e-7, "char im")

# 閉じた式 (b0=0, X0=x0 固定)
for th, sig, kap, x0 in [(1, 1, 2, 0), (1, 1, 2, 1.5), (-0.5, 0.8, 1.2, 1), (0, 1, 1, 0.5)]:
    g = sqrt(th**2 + kap * sig**2)
    for t in (0.2, 1, 3):
        D = g * cosh(g * t) + th * sinh(g * t)
        m, gam, Lam = moments(t, 0, -th, sig, kap, x0, 0)
        close(m, x0 * g / D, 1e-7, "m closed")
        close(gam, sig**2 * sinh(g * t) / D, 1e-7, "gamma closed")
        close(exp(-Lam), sqrt(g / D) * exp(th * t / 2) * exp(-kap * x0**2 * sinh(g * t) / (2 * D)), 1e-7, "S closed")
# gamma の指数型の閉じた式 (一般の g0)
for b1, sig, kap, g0 in [(-1, 1, 2, 3.0), (0.5, 1, 1, 0.1)]:
    g = sqrt(b1**2 + kap * sig**2)
    ginf = (g + b1) / kap
    d0 = g0 - ginf
    for t in (0.4, 2):
        val = ginf + d0 * exp(-2 * g * t) / (1 + kap * d0 * (1 - exp(-2 * g * t)) / (2 * g))
        close(moments(t, 0, b1, sig, kap, 0, g0)[1], val, 1e-7, "gamma exp")

# 極限: b0 != 0 と b1 の符号
for b0, b1, sig, kap in [(0.5, -1, 1, 2), (0, 0, 1.3, 0.7), (0, 0.6, 1, 2), (0.4, 0.3, 1, 1)]:
    g = sqrt(b1**2 + kap * sig**2)
    m, gam, _ = moments(30, b0, b1, sig, kap, 1.0, 0.5)
    close(gam, (g + b1) / kap, 1e-7)
    close(m, b0 / g, 1e-7)
    close(kap * (m * m + gam) / 2, (g + b1) / 2 + kap * b0**2 / (2 * g**2), 1e-7, "lambda inf")


# 固有値: -(L-k) を重み rho で対称化した差分行列の最小固有値
def smallest_eig(b1, sig, kap, X=9.0, n=3000):
    x = np.linspace(-X, X, n)
    h = x[1] - x[0]
    th = -b1
    lr = lambda y: -th * y**2 / sig**2
    mid = lr(x[:-1] + h / 2)
    up = sig**2 / 2 / h**2
    diag = kap * x**2 / 2
    d = diag.copy()
    d[:-1] += up * np.exp(mid - lr(x[:-1]))
    d[1:] += up * np.exp(mid - lr(x[1:]))
    off = -up * np.exp(mid - (lr(x[:-1]) + lr(x[1:])) / 2)
    return eigh_tridiagonal(d, off, select="i", select_range=(0, 0))[0][0]


for b1, sig, kap in [(-1, 1, 2), (0, 1, 1), (0.5, 1, 2)]:
    close(smallest_eig(b1, sig, kap), (sqrt(b1**2 + kap * sig**2) + b1) / 2, 1e-4, "eig")
# 演習 B1: b0 != 0 の固有関数 exp(p x + q x^2/2)
b0, b1, sig, kap = 1.0, -3.0, 2.0, 4.0
g = sqrt(b1**2 + kap * sig**2)
q = -(b1 + g) / sig**2 * 1.0
q = (-b1 - g) / sig**2
p = -b0 * q / (b1 + sig**2 * q)
for x in (-1.3, 0.0, 0.8):
    Lphi = (b0 + b1 * x) * (p + q * x) + sig**2 / 2 * ((p + q * x)**2 + q)
    nu = (g + b1) / 2 + kap * b0**2 / (2 * g**2)
    close(-(Lphi - kap * x * x / 2), nu, 1e-9, "B1 eigen")
ok(abs(g - 5) < 1e-12 and abs(q + 0.5) < 1e-12 and abs(p + 0.1) < 1e-12)
close((g + b1) / 2 + kap * b0**2 / (2 * g**2), 1.08, 1e-12, "B1 value")

# 演習 A1
g = sqrt(3**2 + 4 * 2**2)
close((g - 3) / 2, 1.0); close((g - 3) / 4, 0.5); close(4 / 6, 2 / 3)


# ---- CIR ----
def cir_B(t, th, sig):
    G = sqrt(th**2 + 2 * sig**2)
    return 2 * (exp(G * t) - 1) / ((G + th) * (exp(G * t) - 1) + 2 * G)


for th, mm, sig in [(1, 2, 2), (0.5, 1, 0.3)]:
    G = sqrt(th**2 + 2 * sig**2)
    for t in (0.3, 1, 4):
        y = solve_ivp(lambda _, y: [1 - th * y[0] - sig**2 * y[0]**2 / 2, th * mm * y[0]], (0, t), [0, 0],
                      rtol=1e-11, atol=1e-13).y[:, -1]
        close(y[0], cir_B(t, th, sig), 1e-8, "B")
    close(cir_B(60, th, sig), 2 / (G + th))
    ok(2 * th * mm / (G + th) < mm)
# 演習 A2
close(sqrt(1 + 8), 3); close(2 * 1 * 2 / (3 + 1), 1.0)
e3 = 2.7183 * 7.3891
close(cir_B(1, 1, 2), 2 * (e3 - 1) / (4 * (e3 - 1) + 6), 1e-4)
print("A2 B(1) =", 2 * (e3 - 1) / (4 * (e3 - 1) + 6), "lambda(1)=", end=" ")
B1v = cir_B(1, 1, 2)
lam1 = 2 * B1v + (1 - B1v - 2 * B1v**2) * 0.5
print(lam1)
y = lambda t: -(-2 * solve_ivp(lambda _, y: [cir_B(_, 1, 2)], (0, t), [0], rtol=1e-12).y[0, -1] - cir_B(t, 1, 2) * 0.5)
close((y(1 + 1e-5) - y(1 - 1e-5)) / 2e-5, lam1, 1e-5)
# 演習 B4: theta=1, sigma=2, m=2, x=0 では lambda=2B が 0 から 1 へ増える
prev = -1
for t in np.linspace(0, 8, 81):
    v = 2 * cir_B(t, 1, 2)
    ok(v >= prev - 1e-12 and v <= 1); prev = v

# ---- 二重確率ポアソン: 同じ時刻は非負相関、異なる時刻は負になりうる ----
L1 = np.array([1.0, 0.0]); L2 = np.array([1.0, 2.0])
cov = lambda a, b: np.mean(np.exp(-a) * np.exp(-b)) - np.mean(np.exp(-a)) * np.mean(np.exp(-b))
ok(cov(L1, L1) >= 0 and cov(L2, L2) >= 0 and cov(L1, L2) < 0)
close(cov(L1, L2), -(1 - exp(-1)) * (exp(-1) - exp(-2)) / 4, 1e-12)
# 演習 A3: Z ~ Ga(2, 率 2)
S = lambda t: (1 + t / 2)**-2
close(S(2), 0.25); close(S(4), 1 / 9); close(S(4) - S(2)**2, 7 / 144)
for t in (2.0,):
    close(quad(lambda z: 4 * z * exp(-2 * z) * exp(-z * t), 0, 60)[0], S(t), 1e-8)
# 演習 A4
for x0, sig, kap, th in [(2, 2, 3, 0.5)]:
    for a in (0.5,):
        for t in (0.5, 2):
            S1 = exp(-moments(t, 0, -th, sig, kap, x0, 0)[2])
            S2 = exp(-moments(t, 0, -th, a * sig, kap / a**2, a * x0, 0)[2])
            close(S1, S2, 1e-8)
ok(abs(sqrt(0.25 + 12) - 3.5) < 1e-12)
# 演習 B3: 復元
th, kap, sig, x0 = 0.7, 1.3, 0.9, 1.4
g = sqrt(th**2 + kap * sig**2)
lam = lambda t: kap / 2 * (x0**2 * g**2 / (g * cosh(g * t) + th * sinh(g * t))**2 + sig**2 * sinh(g * t) / (g * cosh(g * t) + th * sinh(g * t)))
l0, li, d0 = lam(0), (g - th) / 2, (lam(1e-5) - lam(0)) / 1e-5
close(d0, kap * sig**2 / 2 - kap * x0**2 * th, 1e-4)
A = 2 * l0
d = kap * sig**2 / 2 - A * th
thh = (d - 2 * li**2) / (2 * li - A)
close(thh, th, 1e-8); close(4 * li**2 + 4 * li * thh, kap * sig**2, 1e-8)
# 演習 B2: 静的な場合
for m0, g0, kap, t in [(0.8, 0.5, 2, 1.3)]:
    m, gam, Lam = moments(t, 0, 0, 0, kap, m0, g0)
    close(gam, g0 / (1 + kap * g0 * t), 1e-8); close(m, m0 / (1 + kap * g0 * t), 1e-8)
    close(exp(-Lam), (1 + kap * g0 * t)**-0.5 * exp(-kap * m0**2 * t / (2 * (1 + kap * g0 * t))), 1e-8)


# ---- 壁の極限 (定理) : 差分で K を大きくする ----
def wall(K, x0=1.0, t=1.0, dx=0.005, dt=0.001, X=8.0):
    x = np.arange(-4.0, X + dx / 2, dx)
    n = x.size
    k = K * (x < -1e-9) + K / 2 * (np.abs(x) <= 1e-9)
    ab = np.zeros((3, n))
    r = dt / dx**2 / 2  # 後退オイラー
    ab[0, 1:] = -r
    ab[2, :-1] = -r
    ab[1, :] = 1 + 2 * r + dt * k
    ab[1, 0] -= r; ab[1, -1] -= r
    u = np.ones(n)
    for _ in range(int(round(t / dt))):
        u = solve_banded((1, 1), ab, u)
    return float(np.interp(x0, x, u))


lim = erf(1 / sqrt(2))
vals = [wall(K) for K in (10, 100, 1000, 10000)]
print("wall", [round(v, 4) for v in vals], "limit", round(lim, 4))
ok(all(vals[i] > vals[i + 1] for i in range(3)) and vals[-1] > lim - 0.005 and vals[-1] - lim < 0.02)


# ---- 正規に閉じない例 ----
def forward(kfun, t=1.5, b1=-1.0, sig=1.0, m0=1.5, g0=0.25, X=8.0, dx=0.01, dt=0.001):
    x = np.arange(-X, X + dx / 2, dx)
    n = x.size
    k = kfun(x)
    D = sig**2 / 2
    xm = x[:-1] + dx / 2
    # 保存形の流束 J = b q - D q_x
    a_left = b1 * xm / 2 + D / dx   # q_i の係数
    a_right = b1 * xm / 2 - D / dx  # q_{i+1} の係数
    di = -k.copy()
    di[:-1] -= a_left / dx
    di[1:] += a_right / dx
    up = -a_right / dx
    lo = a_left / dx
    ab = np.zeros((3, n))
    ab[0, 1:] = -dt / 2 * up
    ab[1, :] = 1 - dt / 2 * di
    ab[2, :-1] = -dt / 2 * lo
    q = np.exp(-(x - m0)**2 / (2 * g0)) / sqrt(2 * pi * g0)
    for _ in range(int(round(t / dt))):
        r = (1 + dt / 2 * di) * q
        r[1:] += dt / 2 * lo * q[:-1]
        r[:-1] += dt / 2 * up * q[1:]
        q = solve_banded((1, 1), ab, r)
    Z = q.sum() * dx
    p = q / Z
    m = (x * p).sum() * dx
    c2, c3, c4 = (((x - m)**j * p).sum() * dx for j in (2, 3, 4))
    return dict(S=Z, m=m, v=c2, skew=c3 / c2**1.5, kurt=c4 / c2**2, lam=(k * p).sum() * dx)


def closure(kfun, t=1.5, b1=-1.0, sig=1.0, m0=1.5, g0=0.25):
    z, w = np.polynomial.hermite_e.hermegauss(80)
    w = w / w.sum()

    def f(_, y):
        m, g = y
        x = m + sqrt(g) * z
        k = kfun(x)
        Ek = (w * k).sum()
        c1 = (w * k * (x - m)).sum()
        c2 = (w * (k - Ek) * (x - m)**2).sum()
        return [b1 * m - c1, 2 * b1 * g + sig**2 - c2]
    m, g = solve_ivp(f, (0, t), [m0, g0], rtol=1e-10, atol=1e-12).y[:, -1]
    return dict(m=m, v=g, lam=(w * kfun(m + sqrt(g) * z)).sum())


quad_k = lambda x: x**2
r = forward(quad_k)
m, gam, Lam = moments(1.5, 0, -1, 1, 2, 1.5, 0.25)
close(r["S"], exp(-Lam), 1e-4); close(r["m"], m, 1e-4); close(r["v"], gam, 1e-4)
ok(abs(r["skew"]) < 1e-3 and abs(r["kurt"] - 3) < 1e-3, ("gauss", r))
for name, kf in [("2x^2/(1+x^2)", lambda x: 2 * x**2 / (1 + x**2)), ("x^4", lambda x: x**4)]:
    r = forward(kf)
    r2 = forward(kf, dx=0.005, dt=0.0005)
    close(r["kurt"], r2["kurt"], 2e-3); close(r["skew"], r2["skew"], 2e-3); close(r["lam"], r2["lam"], 2e-3)
    c = closure(kf)
    print("nongauss", name, {k: round(float(v), 4) for k, v in r2.items()}, "closure", {k: round(float(v), 4) for k, v in c.items()})
    ok(abs(r2["skew"]) > 0.05 or abs(r2["kurt"] - 3) > 0.05)

# 後退方程式と間引き法の値（sim_ch06 の理論値）
# ---- 演習 D: 測定がある尤度の再帰（格子で直接計算した値と比べる） ----
def grid_like(t1, y1, T, r, b1=-1.0, sig=1.0, kap=2.0, m0=0.5, g0=0.5, dx=0.01, dt=0.0005, X=7.0):
    x = np.arange(-X, X + dx / 2, dx)
    n = x.size
    k = kap * x**2 / 2
    D = sig**2 / 2
    xm = x[:-1] + dx / 2
    al = b1 * xm / 2 + D / dx
    ar = b1 * xm / 2 - D / dx
    di = -k.copy(); di[:-1] -= al / dx; di[1:] += ar / dx
    up = -ar / dx; lo = al / dx

    def run(q, dur):
        steps = int(round(dur / dt))
        ab = np.zeros((3, n))
        ab[0, 1:] = -dt / 2 * up
        ab[1, :] = 1 - dt / 2 * di
        ab[2, :-1] = -dt / 2 * lo
        for _ in range(steps):
            rr = (1 + dt / 2 * di) * q
            rr[1:] += dt / 2 * lo * q[:-1]
            rr[:-1] += dt / 2 * up * q[1:]
            q = solve_banded((1, 1), ab, rr)
        return q
    q = np.exp(-(x - m0)**2 / (2 * g0)) / sqrt(2 * pi * g0)
    q = run(q, t1)
    q = q * np.exp(-(y1 - x)**2 / (2 * r)) / sqrt(2 * pi * r)
    q = run(q, T - t1)
    return float((k * q).sum() * dx)


def recursion_like(t1, y1, T, r, b1=-1.0, sig=1.0, kap=2.0, m0=0.5, g0=0.5):
    m, g, L1 = moments(t1, 0, b1, sig, kap, m0, g0)
    dens = exp(-(y1 - m)**2 / (2 * (g + r))) / sqrt(2 * pi * (g + r))
    gain = g / (g + r)
    m, g = m + gain * (y1 - m), (1 - gain) * g
    m, g, L2 = moments(T - t1, 0, b1, sig, kap, m, g)
    return exp(-L1 - L2) * dens * kap * (m * m + g) / 2


close(grid_like(0.5, 1.2, 1.3, 0.3), recursion_like(0.5, 1.2, 1.3, 0.3), 1e-4, "joint")

# ---- 図の座標と開始例 ----
g = sqrt(3.0)
lam_o = lambda t: sinh(g * t) * 1.0 / (g * cosh(g * t) + sinh(g * t))  # theta=1, sigma=1, kappa=2, x0=0
close(lam_o(0.7), moments(0.7, 0, -1, 1, 2, 0, 0)[1], 1e-8)
close(lam_o(20), (g - 1) / 2)
print("opening lambda", [round(lam_o(t), 4) for t in (0, 0.5, 1, 2, 3, 6)], "limit", round((g - 1) / 2, 4))
if "--coords" in sys.argv:
    rng = np.random.default_rng(20270105)
    d = 0.05
    dec = exp(-d)
    sd = sqrt((1 - dec**2) / 2)
    xs = np.zeros((2, 121))
    for j in range(1, 121):
        xs[:, j] = xs[:, j - 1] * dec + sd * rng.standard_normal(2)
    for i in range(2):
        print("X%d" % i, "".join("(%.2f,%.3f)" % (j * d, xs[i, j]) for j in range(121)))
        print("K%d" % i, "".join("(%.2f,%.3f)" % (j * d, xs[i, j]**2) for j in range(121)))
    print("L", "".join("(%.2f,%.4f)" % (t, lam_o(t)) for t in np.linspace(0, 6, 61)))

# 演習 A4 の値
close(12 * 1.0**2 / 2, 6); close((sqrt(0.25 + 12) - 0.5) / 2, 1.5)
# 特性関数の式の gamma（逆向き時間の積分）: gamma = sig^2 int Phi^2 + g0 Phi^2/(1+c g0)
for b1, sig, kap, g0, t in [(-1, 1, 2, 0.3, 1.2), (0.5, 0.8, 1, 0, 0.7)]:
    y = solve_ivp(lambda _, y: [2 * b1 * y[0] - sig**2 * y[0]**2 + kap, (b1 - sig**2 * y[0]) * y[1], sig**2 * y[1]**2],
                  (0, t), [0, 1, 0], rtol=1e-11, atol=1e-13).y[:, -1]
    close(y[2] + g0 * y[1]**2 / (1 + y[0] * g0), moments(t, 0, b1, sig, kap, 0, g0)[1], 1e-8, "gamma rep")
# 演習 C2: 2種類の道。lambda - E k の符号は t=3 で変わる
def A2path(t, a):
    return (t if t <= 1 else 1 + (t - 1) - (t - 1)**2 / 2 if t <= 2 else 1.5) if a == 1 else \
        (0 if t <= 1 else (t - 1)**2 / 2 if t <= 2 else 0.5 + (t - 2))
for t, sgn in [(2.0, 1), (2.9, 1), (3.0, 0), (4.0, -1)]:
    w10, w01 = exp(-A2path(t, 1)), exp(-A2path(t, 0))
    diff = w01 / (w10 + w01) - 0.5
    ok((abs(diff) < 1e-12) if sgn == 0 else diff * sgn > 0)
# 本文の例題の値
close((0.3679 + 3 * 0.0498) / (0.3679 + 0.0498), 1.238, 1e-3)
close((exp(-1) + 3 * exp(-3)) / (exp(-1) + exp(-3)), 1.238, 1e-3)
m, gam, _ = moments(0.2, 0, -3, 2, 4, 1.0, 0.0)
close(m, 0.4448, 1e-4); close(gam, 0.4182, 1e-4); close(2 * (m * m + gam), 1.232, 1e-3)
for t, v in [(1, 0.370), (3, 0.366)]:
    close(moments(t, 0, -1, 1, 2, 0, 0.5)[1], v, 2e-3, "static/dynamic")
    close(moments(t, 0, 0, 0, 2, 0, 0.5)[1], 0.5 / (1 + t), 1e-7)
close(moments(1, 0, -1, 1, 2, 0, 0.5)[1], 0.3660254 + 0.1339746 * exp(-3.4641016) / (1 + 0.1339746 * (1 - exp(-3.4641016)) / 1.7320508), 1e-6, "fig3")
for th, mm, sig, t in [(1, 2, 2, 0.7), (0.5, 1, 0.3, 3)]:
    G = sqrt(th**2 + 2 * sig**2); rp, rm = (-th + G) / 2, (-th - G) / 2
    w = (rp * exp(rm * t) - rm * exp(rp * t)) / G
    C = solve_ivp(lambda s, y: [th * mm * cir_B(s, th, sig)], (0, t), [0], rtol=1e-11, atol=1e-13).y[0, -1]
    close(C, 2 * th * mm / sig**2 * log(w), 1e-8, "C = log w")
close(moments(2, 0, 0, 0, 2, 0, 0.5)[1], 1 / 6, 1e-7)
# CIR のハザードの形: x<=theta m/G は増加、x>=m は減少、間は山型
for th, mm, sig in [(1, 2, 2), (0.5, 1, 0.8)]:
    G = sqrt(th**2 + 2 * sig**2)
    for x, kind in [(th * mm / G * 0.9, "up"), (mm * 1.1, "down"), ((th * mm / G + mm) / 2, "hump")]:
        lam = [th * mm * cir_B(t, th, sig) + x * (1 - th * cir_B(t, th, sig) - sig**2 * cir_B(t, th, sig)**2 / 2) for t in np.linspace(0, 6, 601)]
        d = np.diff(lam)
        if kind == "up":
            ok((d > 0).all())
        elif kind == "down":
            ok((d < 0).all())
        else:
            ok(d[0] > 0 and d[-1] < 0 and (np.diff((d > 0).astype(int)) != 0).sum() == 1)
# 例題: 共有する体調
j = (exp(-2) + exp(-6)) / 2; s1 = (exp(-1) + exp(-3)) / 2
close(j, 0.0689, 2e-3); close(s1, 0.2089, 1e-3); close(j / s1, 0.330, 2e-3)
# 例題: 生き残った人の危険の分位点
from scipy.stats import chi2
close(round(chi2.ppf(0.1, 1), 2), 0.02, 1e-12); close(round(chi2.ppf(0.9, 1), 2), 2.71, 1e-12)
close((sqrt(3) - 1) / 2 * 2.71, 0.99, 3e-3); close((sqrt(3) - 1) / 2 * 0.016, 0.0059, 2e-2); close(chi2.ppf(0.1, 1), 0.126 ** 2, 1e-2)
print("check_ch06: %d assertions passed" % N)
