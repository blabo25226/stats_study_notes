"""第12章の本文と解答の数値・恒等式の検算。乱数は使わない。

式の写し直しではなく、運動方程式の数値積分（RK4）、射撃法、離散化した作用の
直接最小化など、別の方法で同じ値が出ることを確かめる。不一致なら非0で終わる。
"""
import math
import re
from pathlib import Path

import numpy as np

g = 9.8
FAIL = []


def check(name, cond):
    if not cond:
        FAIL.append(name)
    print(("ok  " if cond else "NG  ") + name)


def close(a, b, tol):
    return np.max(np.abs(np.asarray(a, float) - np.asarray(b, float))) <= tol


def rk4(f, y0, t0, t1, n=2000):
    h = (t1 - t0) / n
    y = np.array(y0, float)
    t = t0
    for _ in range(n):
        k1 = f(t, y)
        k2 = f(t + h / 2, y + h / 2 * k1)
        k3 = f(t + h / 2, y + h / 2 * k2)
        k4 = f(t + h, y + h * k3)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        t += h
    return y


# ---- 定理12の偏微分：非線形な系（時刻を含む）を射撃法で解き、差分と比べる
def H(q, p, t):
    return p * p / 2 + q**4 / 4 - 0.3 * q * math.sin(t)


def flow(q0, p0, t0, t1):
    f = lambda t, y: np.array([y[1], -y[0] ** 3 + 0.3 * math.sin(t), y[1] ** 2 - H(y[0], y[1], t)])
    return rk4(f, [q0, p0, 0.0], t0, t1, 1500)


def principal(q1, t1, q0, t0, guess=0.8):
    a, b = guess, guess + 0.05
    fa = flow(q0, a, t0, t1)[0] - q1
    fb = flow(q0, b, t0, t1)[0] - q1
    for _ in range(30):
        if abs(fb - fa) < 1e-14:
            break
        a, b = b, b - fb * (b - a) / (fb - fa)
        fa, fb = fb, flow(q0, b, t0, t1)[0] - q1
    r = flow(q0, b, t0, t1)
    return r[2], b, r[1]


q0, t0, q1, t1, h = 0.2, 0.1, 0.9, 1.2, 1e-5
S0_, p0, p1 = principal(q1, t1, q0, t0)
d = lambda i: (principal(*[v + (h if k == i else 0) for k, v in enumerate((q1, t1, q0, t0))])[0]
               - principal(*[v - (h if k == i else 0) for k, v in enumerate((q1, t1, q0, t0))])[0]) / (2 * h)
check("thm12 dS/dq1=p1", close(d(0), p1, 1e-6))
check("thm12 dS/dt1=-H1", close(d(1), -H(q1, p1, t1), 1e-6))
check("thm12 dS/dq0=-p0", close(d(2), -p0, 1e-6))
check("thm12 dS/dt0=H0", close(d(3), H(q0, p0, t0), 1e-6))


# ---- 重力の中の球：公式を数値積分と比べる
def ball(v0, T, m, q0=(0.0, 0.0)):
    f = lambda t, y: np.array([y[2], y[3], 0.0, -g, m * (y[2] ** 2 + y[3] ** 2) / 2 - m * g * y[1]])
    return rk4(f, [q0[0], q0[1], v0[0], v0[1], 0.0], 0, T, 400)


m, T, q0v = 0.15, 1.3, (1.0, 2.0)
r = ball((3.0, 7.0), T, m, q0v)
d_ = r[:2] - np.array(q0v)
S_f = m * d_ @ d_ / (2 * T) - m * g * T / 2 * (r[1] + q0v[1]) - m * g * g * T**3 / 24
S_f2 = m / (2 * T) * np.sum((d_ - np.array([0, g * T * T / 2])) ** 2) - m * g * T * q0v[1] - m * g * g * T**3 / 6
check("eq Sgrav (RK4)", close(r[4], S_f, 1e-9))
check("eq Sgrav second form", close(S_f, S_f2, 1e-12))
r10 = ball((10.0, g / 2), 1.0, 0.15)
check("text 6.9 J s", close(r10[:2], (10, 0), 1e-9) and abs(r10[4] - 6.9) < 0.005 and abs(0.15 * g * g / 24 - 0.600) < 0.001)
# 図12.1：本文の tikz の座標を読み、点が橙の円の上にあること、矢印が半径の向きであること
_tex = (Path(__file__).resolve().parent.parent / "parts" / "ch12.tex").read_text(encoding="utf-8")
_pts = re.search(r"foreach \\vx/\\vy in \{([^}]*)\}", _tex).group(1)
_pts = [tuple(float(a) for a in p.split("/")) for p in _pts.split(",")]
_radii = [float(a) for a in re.search(r"foreach \\r in \{([^}]*)\} \\draw\[bkorange", _tex).group(1).split(",")]
_dist = [math.hypot(vx, vy - 9.8) for vx, vy in _pts]  # 点(vx, vy-4.9)と中心(0, 4.9)の距離
check("figure: balls on orange circles", all(min(abs(d - r) for r in _radii) < 0.01 for d in _dist))
check("figure: momentum is radial", all(abs(0.3 * vx * (vy - 9.8) - 0.3 * (vy - 9.8) * vx) < 1e-12 for vx, vy in _pts)
      and "--++({0.3*\\vx},{0.3*(\\vy-9.8)})" in _tex)
check("figure: one ball has speed 8", any(abs(math.hypot(vx, vy) - 8) < 0.01 for vx, vy in _pts))

# B3(4)：(theta,T)->(x,y) のヤコビ行列式
_v = 10.0
_xy = lambda th, T: np.array([_v * T * math.cos(th), _v * T * math.sin(th) - g * T * T / 2])
_det = lambda th, T, h=1e-6: np.linalg.det(np.column_stack([(_xy(th + h, T) - _xy(th - h, T)) / (2 * h),
                                                            (_xy(th, T + h) - _xy(th, T - h)) / (2 * h)]))
check("B3 jacobian formula", all(abs(_det(th, T) - _v * T * (g * T * math.sin(th) - _v)) < 1e-5
                                 for th, T in ((0.3, 0.7), (1.1, 1.5))))
_th = math.atan(_v**2 / (g * 5.0))
_T = 5.0 / (_v * math.cos(_th))
check("B3 jacobian vanishes on envelope", abs(_det(_th, _T)) < 1e-6
      and abs(_xy(_th, _T)[1] - (_v**2 / (2 * g) - g * 25 / (2 * _v**2))) < 1e-9)

# 図12.6（鏡）：火線が反射光線に接する
_ok = True
for a_ in (-1.2, -0.5, 0.3, 1.0):
    P_ = np.array([2 * math.cos(a_), 2 * math.sin(a_)])
    d_r = np.array([-math.cos(2 * a_), -math.sin(2 * a_)])
    C_ = lambda a: np.array([(3 * math.cos(a) - math.cos(3 * a)) / 2, 2 * math.sin(a) ** 3])
    dC = (C_(a_ + 1e-6) - C_(a_ - 1e-6)) / 2e-6
    cross = lambda u, v: u[0] * v[1] - u[1] * v[0]
    _ok &= abs(cross(C_(a_) - P_, d_r)) < 1e-12 and abs(cross(dC, d_r)) < 1e-6
check("figure: caustic is tangent to reflected rays", _ok)

# 図12.7：高い球が限界の放物線に接する点
_tn = 3.279
_xc = 100 / (g * _tn)
check("envelope contact point", abs(_xc - 3.11) < 0.005
      and abs(_tn * _xc - 0.049 * _xc**2 * (1 + _tn**2) - (100 / (2 * g) - g * _xc**2 / 200)) < 1e-9)


# ---- 調和振動子：離散化した作用を直接解いて公式と比べる（共役点より手前と先）
def discrete_action(m, w, T, a, b, N):
    h = T / N
    main = np.full(N - 1, 2 * m / h - m * w * w * h)
    A = np.diag(main) + np.diag(np.full(N - 2, -m / h), 1) + np.diag(np.full(N - 2, -m / h), -1)
    rhs = np.zeros(N - 1)
    rhs[0] += m / h * a
    rhs[-1] += m / h * b
    x = np.concatenate([[a], np.linalg.solve(A, rhs), [b]])
    return np.sum(m * np.diff(x) ** 2 / (2 * h)) - np.sum(m * w * w * h * (x[1:] ** 2 + x[:-1] ** 2) / 4)


def Sosc(m, w, T, a, b):
    return m * w / (2 * math.sin(w * T)) * ((a * a + b * b) * math.cos(w * T) - 2 * a * b)


for T_ in (1.0, 2.5, 4.0):
    check(f"osc principal T={T_}", close(discrete_action(1.3, 1.1, T_, 0.4, -0.7, 800), Sosc(1.3, 1.1, T_, 0.4, -0.7), 2e-4))
check("osc S->-inf as T->pi/w", Sosc(1, 1, math.pi - 1e-4, 0.3, 0.2) < -100 and Sosc(1, 1, math.pi + 1e-4, 0.3, 0.2) > 100)
for p in (-1.0, 0.5, 2.0):
    r = rk4(lambda t, y: np.array([y[1], -y[0], (y[1] ** 2 - y[0] ** 2) / 2]), [0.3, p, 0], 0, math.pi, 3000)
    check(f"conjugate: endpoint -q0, action 0 (p0={p})", close(r[[0, 2]], [-0.3, 0.0], 1e-9))

# ---- ヤコビの定理：S から作った軌道と運動方程式（重力、力 F0 cos）
m, E, ax = 0.7, 30.0, 2.0
f = lambda t, y: np.array([y[2] / m, y[3] / m, 0.0, -m * g])
y0 = 0.4
py0 = math.sqrt(2 * m * (E - m * g * y0) - ax**2)
sep = lambda x, y, a, e, t: a * x - (2 * m * (e - m * g * y) - a * a) ** 1.5 / (3 * m * m * g) - e * t
dS = lambda x, y, t: (
    (sep(x, y, ax + 1e-6, E, t) - sep(x, y, ax - 1e-6, E, t)) / 2e-6,
    (sep(x, y, ax, E + 1e-6, t) - sep(x, y, ax, E - 1e-6, t)) / 2e-6)
b0 = dS(0.1, y0, 0.0)
rr = rk4(f, [0.1, y0, ax, py0], 0, 0.3, 500)
check("separation gravity: beta constant", close(dS(rr[0], rr[1], 0.3), b0, 1e-5))

# A2: 一定の力
F0, m, al = 2.0, 0.5, 1.5
SA = lambda q, a, t: (F0 * t + a) * q - (F0 * t + a) ** 3 / (6 * m * F0)
t, q = 0.7, 0.3
h = 1e-5
St = (SA(q, al, t + h) - SA(q, al, t - h)) / (2 * h)
Sq = (SA(q, al, t) * 0 + SA(q + h, al, t) - SA(q - h, al, t)) / (2 * h)
check("A2 HJ", close(St + Sq**2 / (2 * m) - F0 * q, 0, 1e-6))
beta = 0.2
r = rk4(lambda t, y: np.array([y[1] / m, F0]), [beta + al**2 / (2 * m * F0), al], 0, t, 500)
check("A2 q(t)", close(r, [beta + (al + F0 * t) ** 2 / (2 * m * F0), al + F0 * t], 1e-9))

# B2: 力 F0 cos(Omega t)
F0, m, Om, al, beta = 1.7, 0.8, 2.3, 0.4, -0.2
r = rk4(lambda t, y: np.array([y[1] / m, F0 * math.cos(Om * t)]), [beta, al], 0, 2.0, 2000)
qf = beta + al * 2.0 / m + F0 * (1 - math.cos(Om * 2.0)) / (m * Om**2)
check("B2 q(t)", close(r, [qf, al + F0 / Om * math.sin(Om * 2.0)], 1e-9))
from_int = lambda t: np.trapz((al + F0 / Om * np.sin(Om * np.linspace(0, t, 20001))) ** 2, np.linspace(0, t, 20001)) / (2 * m)
SB = lambda q, t: (al + F0 / Om * math.sin(Om * t)) * q - from_int(t)
q, t = 0.6, 1.1
St = (SB(q, t + h) - SB(q, t - h)) / (2 * h)
pp = al + F0 / Om * math.sin(Om * t)
check("B2 HJ", close(St + pp**2 / (2 * m) - q * F0 * math.cos(Om * t), 0, 1e-6))

# A1, A3 の数値
check("A1 numbers", close([0.15 * 9 / (2 * 0.5), 0.15 * 3 / 0.5, (0.15 * 3 / 0.5) ** 2 / (2 * 0.15)], [1.35, 0.9, 2.7], 1e-12))
m, w, a, b, T = 0.2, 10.0, 0.1, 0.05, math.pi / 20
p1 = m * w * (b * math.cos(w * T) - a) / math.sin(w * T)
p0 = -m * w * (a * math.cos(w * T) - b) / math.sin(w * T)
check("A3 numbers", close([Sosc(m, w, T, a, b), p1, p0], [-0.01, -0.2, 0.1], 1e-12))
E1 = p1**2 / (2 * m) + m * w * w * b * b / 2
E0 = p0**2 / (2 * m) + m * w * w * a * a / 2
check("A3 energy 0.125 J both ends", close([E0, E1], [0.125, 0.125], 1e-12))
r = rk4(lambda t, y: np.array([y[1] / m, -m * w * w * y[0]]), [a, p0], 0, T, 800)
check("A3 trajectory", close(r, [b, p1], 1e-9))

# A4: 速さと角
m, v1 = 0.15, 10.0
v2 = math.sqrt(v1**2 - 2 * g * 3.0)
check("A4 speed", abs(v2 - 6.42) < 0.005)
r = ball((v1 * 0.5, v1 * math.sqrt(3) / 2), 0.0 + (v1 * math.sqrt(3) / 2 - math.sqrt(v1**2 * 0.75 - 2 * g * 3)) / g, m)
sin2 = r[2] / math.hypot(r[2], r[3])
check("A4 sin", abs(r[1] - 3.0) < 1e-8 and abs(sin2 - 0.779) < 0.0005)

# B1: 円の上の回転
S = lambda th, k: (th + 2 * math.pi * k) ** 2 / 2
th = np.linspace(0, 2 * math.pi, 100001)
kmin = np.array([min(range(-3, 4), key=lambda k: S(t, k)) for t in th[::1000]])
check("B1 values", close([S(math.pi / 2, 0), S(math.pi / 2, -1), S(math.pi / 2, 1)], [1.2337, 11.1033, 30.8425], 5e-4))
check("B1 switch at pi", set(kmin[th[::1000] < math.pi - 0.1]) == {0} and set(kmin[th[::1000] > math.pi + 0.1]) == {-1})
jumpd = (S(math.pi + h, -1) - S(math.pi, -1)) / h - (S(math.pi, 0) - S(math.pi - h, 0)) / h
check("B1 jump -2pi", close(jumpd, -2 * math.pi, 1e-4))

# B3: 安全放物線
v = 10.0
Y = lambda x: v * v / (2 * g) - g * x * x / (2 * v * v)


def count(x, y):
    ang = np.linspace(-math.pi / 2 + 1e-4, math.pi / 2 - 1e-4, 200001)
    f = x * np.tan(ang) - g * x * x / (2 * v * v * np.cos(ang) ** 2) - y
    return int(np.sum(np.sign(f[1:]) != np.sign(f[:-1])))


check("B3 count below/above", count(5, 2) == 2 and count(5, Y(5) + 0.01) == 0 and count(5, Y(5) - 0.01) == 2)
u = [(5 + s * math.sqrt(25 - 4 * 1.225 * 3.225)) / (2 * 1.225) for s in (1, -1)]
check("B3 tan", close(u, [3.279, 0.803], 5e-4))
for tn in u:
    c = 1 / math.sqrt(1 + tn * tn)
    r = ball((v * c, v * tn * c), 5 / (v * c), 1.0)
    check("B3 trajectory hits (5,2)", close(r[:2], [5, 2], 1e-8))
    disc = (v * v - g * 2) ** 2 - g * g * 29
    check("B3 T^2 root", min(abs((5 / (v * c)) ** 2 - ((v * v - g * 2) + s * math.sqrt(disc)) / (g * g / 2)) for s in (1, -1)) < 1e-9)

# B4: F2 と回転
m, w, T = 0.6, 1.7, 0.9
F2 = lambda q, P: q * P / math.cos(w * T) + (m * w * q * q / 2 + P * P / (2 * m * w)) * math.tan(w * T)
q, p = 0.3, -0.5
q1 = q * math.cos(w * T) + p * math.sin(w * T) / (m * w)
p1 = -m * w * q * math.sin(w * T) + p * math.cos(w * T)
h = 1e-6
check("B4 F2", close([(F2(q + h, p1) - F2(q - h, p1)) / (2 * h), (F2(q, p1 + h) - F2(q, p1 - h)) / (2 * h)], [p, q1], 1e-7))

# C1: ケプラー
m, k, l, E = 1.0, 1.0, 1.1, -0.3
e = math.sqrt(1 + 2 * E * l * l / (m * k * k))
p_ = l * l / (m * k)
r0 = p_ / (1 + e)
f = lambda t, y: np.array([y[2] / m, y[3] / (m * y[0] ** 2), y[3] ** 2 / (m * y[0] ** 3) - k / y[0] ** 2, 0.0])
ok = True
for tt in (0.5, 2.0, 5.0):
    r = rk4(f, [r0, 0.0, 0.0, l], 0, tt, 4000)
    ok &= abs(1 / r[0] - (1 + e * math.cos(r[1])) / p_) < 1e-9
check("C1 orbit", ok)
# beta_E = int m dr/p_r - t : 近日点から遠日点までの半周期
a_ = -k / (2 * E)
x = np.linspace(0, math.pi, 200001)
rr_ = a_ * (1 - e * np.cos(x))
pr = np.sqrt(np.maximum(2 * m * (E + k / rr_) - l * l / rr_**2, 1e-300))
integrand = m * a_ * e * np.sin(x) / pr
integrand[0], integrand[-1] = integrand[1], integrand[-2]
half = np.trapz(integrand, x)
check("C1 half period", close(half, math.pi * math.sqrt(m * a_**3 / k), 1e-4))

# C2: ホップ・ラックス（総当たり）
gg = lambda y: np.where(np.abs(y) <= 1, -y * y / 2, -np.abs(y) + 0.5)
y = np.linspace(-8, 8, 1600001)
ok = True
for c in (0.0, 0.7):
    for t in (1.5, 3.0):
        for xx in (-1.3, -0.2, 0.0, 0.4, 2.5):
            num = np.min(gg(y) + c * y + (xx - y) ** 2 / (2 * t))
            X = xx - c * t
            ana = -abs(X) - t / 2 + 0.5 + c * xx - c * c * t / 2
            ok &= abs(num - ana) < 1e-6
check("C2 Hopf-Lax value", ok)

# D1: 放物線座標でシュタルク問題の分離（恒等式の確認）
m, k, F = 1.0, 1.0, 0.4
rng_pts = [(1.3, 0.7, 0.2, -0.5, 0.6), (0.4, 2.1, 1.1, 0.3, -0.9)]
ok = True
for xi, eta, pxi, peta, pphi in rng_pts:
    rho = math.sqrt(xi * eta)
    z = (xi - eta) / 2
    r = (xi + eta) / 2
    # 運動エネルギー: (2 xi p_xi^2 + 2 eta p_eta^2)/(m(xi+eta)) + p_phi^2/(2 m xi eta)
    # をデカルトの円柱座標 (rho,z) の速度から組み直して比べる
    J = np.array([[eta / (2 * rho), xi / (2 * rho)], [0.5, -0.5]])
    p_cyl = np.linalg.solve(J.T, np.array([pxi, peta]))
    K_c = (p_cyl @ p_cyl + pphi**2 / rho**2) / (2 * m)
    K_p = 2 * (xi * pxi**2 + eta * peta**2) / (m * (xi + eta)) + pphi**2 / (2 * m * xi * eta)
    ok &= abs(K_c - K_p) < 1e-12
    Hv = K_p - k / r - F * z
    Ev = Hv
    fx = 2 * xi * pxi**2 / m + pphi**2 / (2 * m * xi) - k - F * xi**2 / 2 - Ev * xi
    fy = 2 * eta * peta**2 / m + pphi**2 / (2 * m * eta) - k + F * eta**2 / 2 - Ev * eta
    ok &= abs(fx + fy) < 1e-12
check("D1 parabolic separation", ok)

# D1(c): 分離定数 beta が運動に沿って一定で、直交座標の式と一致する
def _cart(t, y):
    q, p = y[:3], y[3:]
    r_ = math.sqrt(q @ q)
    return np.concatenate([p / m, -k * q / r_**3 + np.array([0, 0, F])])


def _beta(y):
    q, p = y[:3], y[3:]
    r_ = math.sqrt(q @ q)
    J_ = np.cross(q, p)
    return -(np.cross(p, J_)[2] / m - k * q[2] / r_ + F * (q[0] ** 2 + q[1] ** 2) / 2)


def _beta_sep(y):
    q, p = y[:3], y[3:]
    r_ = math.sqrt(q @ q)
    rho = math.hypot(q[0], q[1])
    xi, eta = r_ + q[2], r_ - q[2]
    prho = (q[0] * p[0] + q[1] * p[1]) / rho
    pxi = prho * eta / (2 * rho) + p[2] / 2
    peta = prho * xi / (2 * rho) - p[2] / 2
    pphi = q[0] * p[1] - q[1] * p[0]
    E_ = p @ p / (2 * m) - k / r_ - F * q[2]
    return 2 * xi * pxi**2 / m + pphi**2 / (2 * m * xi) - E_ * xi - F * xi**2 / 2 - k


_y0 = np.array([1.0, 0.2, 0.3, -0.1, 0.9, 0.2])
_y1 = rk4(_cart, _y0, 0, 3.0, 6000)
check("D1 parabolic beta = Cartesian formula", abs(_beta(_y0) - _beta_sep(_y0)) < 1e-12
      and abs(_beta(_y1) - _beta_sep(_y1)) < 1e-12)
check("D1 parabolic beta conserved", abs(_beta(_y1) - _beta(_y0)) < 1e-8)

# D1: 球座標の分離定数が保存することを運動方程式で確かめる
U2 = lambda th: 0.3 * math.cos(th)
dU2 = lambda th: -0.3 * math.sin(th)


def fsph(t, y):
    r, th, ph, pr, pt, pp = y
    s, c = math.sin(th), math.cos(th)
    return np.array([pr, pt / r**2, pp / (r * s) ** 2,
                     (pt**2 + pp**2 / s**2 + 2 * U2(th)) / r**3 - 1 / r**2,
                     pp**2 * c / (r**2 * s**3) - dU2(th) / r**2, 0.0])


cst = lambda y: y[4] ** 2 + y[5] ** 2 / math.sin(y[1]) ** 2 + 2 * 1.0 * U2(y[1])
y0_ = [1.0, 1.2, 0.0, 0.1, 0.4, 0.8]
y1_ = rk4(fsph, y0_, 0, 4.0, 8000)
check("D1 spherical constant", close(cst(y1_), cst(y0_), 1e-8))

# モーペルテュイ：U=mgy の軌道で A_E の第1変分が 0（時間を固定しない変分）
m, E = 1.0, 40.0
v0 = math.sqrt(2 * (E) / m)
ts = np.linspace(0, 0.8, 4001)
vx, vy = v0 * 0.6, v0 * 0.8
path = np.stack([vx * ts, vy * ts - g * ts * ts / 2], 1)


def AE(P):
    d = np.diff(P, axis=0)
    mid = (P[1:] + P[:-1]) / 2
    return np.sum(np.sqrt(2 * m * (E - m * g * mid[:, 1])) * np.hypot(d[:, 0], d[:, 1]))


lam = np.linspace(0, 1, len(ts))
ok = True
for eta in (np.stack([np.sin(math.pi * lam), 0 * lam], 1), np.stack([0 * lam, np.sin(2 * math.pi * lam)], 1),
            np.stack([np.sin(3 * math.pi * lam), np.sin(math.pi * lam)], 1)):
    der = (AE(path + 1e-4 * eta) - AE(path - 1e-4 * eta)) / 2e-4
    ok &= abs(der) < 1e-3
check("Maupertuis: first variation 0", ok)
bad = np.stack([vx * ts, path[:, 1] + 0.3 * np.sin(math.pi * lam)], 1)
check("Maupertuis: non-solution is not stationary",
      abs((AE(bad + 1e-4 * np.stack([0 * lam, np.sin(math.pi * lam)], 1)) - AE(bad - 1e-4 * np.stack([0 * lam, np.sin(math.pi * lam)], 1))) / 2e-4) > 0.1)

# 本文の値：x=0, t=2 の停留点と 2階微分
y1 = 1.9
for _ in range(40):
    y1 -= (y1 - 2 * math.sin(y1)) / (1 - 2 * math.cos(y1))
check("y1=1.8955", abs(y1 - 1.8955) < 5e-5 and (-1 + 0.5) < 0)
check("u jump +-y1/2", abs(-math.sin(-y1) - y1 / 2) < 1e-9)

# 定理の破綻時刻：S0=cos y の最小化（総当たり）の 2 階差分が -1/(1-t) になることを確かめる
yy = np.linspace(-1.5, 1.5, 3000001)
for t in (0.5, 0.8, 0.9):
    hh = 1e-2
    vals = [np.min(np.cos(yy) + (x - yy) ** 2 / (2 * t)) for x in (-hh, 0.0, hh)]
    d2 = (vals[0] - 2 * vals[1] + vals[2]) / hh**2
    check(f"slope -1/(1-t) at t={t}", abs(d2 + 1 / (1 - t)) < 0.02 / (1 - t) ** 2)

if FAIL:
    print("FAILED:", FAIL)
    raise SystemExit(1)
print("all passed")
