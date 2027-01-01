"""第5章（等価原理）の式と数値を、本文とは別の方法（数値積分、求根、有限差分）で確かめる。

不一致なら AssertionError で非0終了する。
"""
import numpy as np
from mpmath import mp, mpf, sqrt, sinh, cosh, log, findroot
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

mp.dps = 50
OPT = dict(method="DOP853", rtol=1e-13, atol=1e-13)


def close(a, b, rel, what):
    assert abs(a - b) <= rel * abs(b), (what, a, b)


# ---------- 弱い等価原理と一様な重力 ----------
def gfield(t):
    return np.array([np.sin(t), -9.8 + 0.5 * t, np.cos(2 * t)])


def pair_rhs(with_g, kappa=(1.0, 1.0)):
    m = np.array([1.0, 3.0])

    def f(t, s):
        x, v = s[:6].reshape(2, 3), s[6:].reshape(2, 3)
        d = x[0] - x[1]
        F = -4.0 * d * (1 - 1.0 / np.linalg.norm(d))  # 自然長1のばね
        acc = np.array([F / m[0], -F / m[1]])
        if with_g:
            acc = acc + np.array([kappa[0] * gfield(t), kappa[1] * gfield(t)])
        return np.concatenate([v.ravel(), acc.ravel()])

    return f


s0 = np.array([0, 0, 0, 1.4, 0.2, 0.1, 0, 0.3, 0, -0.1, 0, 0.2], float)
T = 3.0
grav = solve_ivp(pair_rhs(True), (0, T), s0, **OPT).y[:, -1]
free = solve_ivp(pair_rhs(False), (0, T), s0, **OPT).y[:, -1]
# X'' = g を別に数値積分して引く
X = solve_ivp(lambda t, z: np.concatenate([z[3:], gfield(t)]), (0, T), np.zeros(6), **OPT).y[:3, -1]
assert np.allclose(grav[:6].reshape(2, 3) - X, free[:6].reshape(2, 3), atol=1e-9)
# 比が違うと差（相対座標）に重力が残る
bad = solve_ivp(pair_rhs(True, (1.0, 1.01)), (0, T), s0, **OPT).y[:, -1]
assert np.linalg.norm((bad[:3] - bad[3:6]) - (free[:3] - free[3:6])) > 1e-2


# ---------- 潮汐：点質量のまわりの2本の軌道の差 ----------
GM = 3.99e14


def kepler(t, s):
    r = s[:3]
    return np.concatenate([s[3:], -GM * r / np.linalg.norm(r) ** 3])


def separation_change(r0, offset, tau):
    """円軌道の速度を共通にもつ2粒の差の変化（静かに置く＝初めの相対速度0）。"""
    x = np.array([r0, 0, 0.0])
    v = np.array([0, np.sqrt(GM / r0), 0.0])
    a = solve_ivp(kepler, (0, tau), np.concatenate([x - offset / 2, v]), **OPT).y[:3, -1]
    b = solve_ivp(kepler, (0, tau), np.concatenate([x + offset / 2, v]), **OPT).y[:3, -1]
    return (b - a) - offset


def tidal_numeric(r0, offset_len=1000.0):
    """ポテンシャルを使わず、引力の差から行列を作る。"""
    K = np.zeros((3, 3))
    x = np.array([r0, 0, 0.0])
    for j in range(3):
        d = np.zeros(3)
        d[j] = offset_len / 2
        g = lambda p: -GM * p / np.linalg.norm(p) ** 3
        K[:, j] = (g(x + d) - g(x - d)) / offset_len
    return K


r0 = 6.77e6
K = tidal_numeric(r0)
w2 = GM / r0**3
close(w2, 1.29e-6, 4e-3, "GM/r^3")  # 1.28e-6 と区別できる幅
assert np.allclose(K, w2 * np.diag([2, -1, -1]), atol=1e-6 * w2)
assert abs(np.trace(K)) < 1e-6 * w2
close(GM / r0**2, 8.7, 5e-3, "g at 400 km")
close((GM / r0**2) / (GM / 6.37e6**2), 0.89, 6e-3, "ratio")

# 演習A1：10 s の軌道を積分して差の変化を測る
r1 = 6.37e6 + 8.0e5
close(GM / r1**2, 7.76, 1e-3, "A1 g")
close(2 * GM / r1**3, 2.17e-6, 3e-3, "A1 radial acc")
radial = separation_change(r1, np.array([1.0, 0, 0]), 10.0)[0]
trans = separation_change(r1, np.array([0, 0, 1.0]), 10.0)[2]
close(radial, 1.08e-4, 1e-2, "A1 radial")
close(trans, -5.4e-5, 1e-2, "A1 transverse")

# 局所慣性系の見積もり（軌道面に垂直な向きと動径の向き。短い時間）
for tau, val in [(1.0, 1.3e-6), (100.0, 1.3e-2)]:
    close(GM / r0**3 * tau**2, val, 2e-2, "local estimate")
    for e in (np.array([1.0, 0, 0]), np.array([0, 0, 1.0])):
        # 非回転の箱では K の向きが回るので、上界だけを調べる
        assert np.linalg.norm(separation_change(r0, e, tau)) <= GM / r0**3 * tau**2 * 1.02 + 1e-8


# ---------- 回転座標（角速度が時間で変わる場合） ----------
rng = np.random.default_rng(5)
A = rng.normal(size=(3, 3))
Kg = (A + A.T) / 2
Kg -= np.trace(Kg) / 3 * np.eye(3)  # 真空（トレース0）


def rot(t):
    def Rz(a):
        return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])

    def Rx(a):
        return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])

    return Rz(0.7 * t + 0.2 * t * t) @ Rx(0.4 * np.sin(t))


def omega(t, h=1e-5):
    W = rot(t).T @ (rot(t + h) - rot(t - h)) / (2 * h)
    return np.array([W[2, 1], W[0, 2], W[1, 0]])


def skew(a):
    return np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])


xi0 = np.array([0.3, -0.5, 0.2, 0.1, 0.4, -0.2])
sol = solve_ivp(lambda t, s: np.concatenate([s[3:], Kg @ s[:3]]), (0, 1.2), xi0, dense_output=True, **OPT).sol
eta = lambda t: rot(t).T @ sol(t)[:3]
t, h = 0.8, 1e-3
d1 = (eta(t + h) - eta(t - h)) / (2 * h)
d2 = (eta(t + h) - 2 * eta(t) + eta(t - h)) / h**2
W = omega(t)
dW = (omega(t + h) - omega(t - h)) / (2 * h)
Kp = rot(t).T @ Kg @ rot(t) + W @ W * np.eye(3) - np.outer(W, W) - skew(dW)
assert np.allclose(d2, Kp @ eta(t) - 2 * np.cross(W, d1), atol=1e-4)
close(np.trace(Kp), 2 * W @ W, 1e-6, "trace K'")

# 円柱の内部：回転で位置の行列が0になる（静止の粒の加速度を直接調べる）
Grho = 2 * np.pi
Kc = -Grho * np.diag([1.0, 1.0, 0])
Om = np.array([0, 0, np.sqrt(Grho)])
assert np.allclose(Kc + Om @ Om * np.eye(3) - np.outer(Om, Om), 0, atol=1e-12)


# ---------- 赤方偏移：光の到着を求根で解く ----------
def arrive(x_e, t_e, world, t_max):
    """事象 (x_e, ct_e) から右へ出た光が world(ct) に届く ct を求める。"""
    return findroot(lambda s: world(s) - x_e - (s - t_e), t_max)


X1, X2 = mpf(1), mpf("2.7")


def reception_tau(tau_e):
    lam = tau_e / X1  # c=1
    xe, te = X1 * cosh(lam), X1 * sinh(lam)
    s = arrive(xe, te, lambda s: sqrt(X2**2 + s**2), te + (X2 - X1))
    return X2 * mp.asinh(s / X2)


ratio = (reception_tau(mpf("0.5")) - reception_tau(mpf("0.1"))) / mpf("0.4")
assert abs(ratio - X2 / X1) < mpf(10) ** -30

# 固有加速度が同じで距離 h だけずらした観測者：遅い信号は届かない
h_, X = 0.5, 1.0
def gap(s, lam):  # 受け手の位置 - 光の位置（常に正なら届かない）
    return (np.sqrt(X**2 + s**2) + h_) - (X * np.cosh(lam) + s - X * np.sinh(lam))


late = np.log(X / h_) + 0.05
assert min(gap(s, late) for s in np.linspace(X * np.sinh(late), 1e6, 200001)) > 0
early = np.log(X / h_) - 0.05
assert gap(X * np.sinh(early), early) > 0 > gap(1e6, early)

# ロケットの1次式：双曲線の床と天井で解いた比と比較
for a_h in (mpf("1e-3"), mpf("1e-5")):
    Xa, Xb = mpf(1), 1 + a_h
    t0, t1 = mpf(0), mpf("1e-7")
    rec = []
    for te in (t0, t1):
        lam = te / Xa
        s = arrive(Xa * cosh(lam), Xa * sinh(lam), lambda s: sqrt(Xb**2 + s**2), a_h)
        rec.append(Xb * mp.asinh(s / Xb))
    nu = (t1 - t0) / (rec[1] - rec[0])
    assert abs(nu - (1 - a_h)) < 2 * a_h**2


# 静的な場を小区間で合成する（比の積と指数の一致）
def alpha(x):
    return 1 / x  # c=1


edges = np.linspace(1.0, 1.5, 200001)
prod = np.prod(1 - alpha((edges[1:] + edges[:-1]) / 2) * np.diff(edges))
close(prod, 1.0 / 1.5, 1e-5, "composition")

# ---------- 実験と例題の数値 ----------
c = 2.998e8
close(9.8 * 22.5 / c**2, 2.45e-15, 3e-3, "Pound one way")
close(2 * 9.8 * 22.5 / c**2, 4.9e-15, 3e-3, "Pound both")
GMp, RE, a = 3.986e14, 6.378e6, 2.656e7
# ポテンシャル差を引力の数値積分で求める
from scipy.integrate import quad

dphi = quad(lambda r: GMp / r**2, RE, a, epsrel=1e-12)[0]
grav_us = dphi / c**2 * 86400 * 1e6
close(dphi / c**2, 5.28e-10, 2e-3, "GPS fraction")
close(grav_us, 45.7, 2e-3, "GPS gravity")
v = np.sqrt(GMp / a)
vel_us = (1 - np.sqrt(1 - (v / c) ** 2)) * 86400 * 1e6
close(vel_us, 7.2, 1e-2, "GPS speed")
assert 38.0 < grav_us - vel_us < 38.6

# ---------- 演習A2 ----------
frac = quad(lambda z: 9.80, 0, 450)[0] / (3.0e8) ** 2
close(frac, 4.9e-14, 1e-3, "A2 fraction")
close(frac * 86400, 4.23e-9, 2e-3, "A2 seconds")

# ---------- 演習B1（桁落ちを避けて50桁で解く） ----------
cc = mpf("3e8")
alpha1, hh = mpf("9.80"), mpf(100)
Xa = cc**2 / alpha1
Xb = Xa + hh


def rec_b1(tau_e):
    lam = cc * tau_e / Xa
    te = Xa * sinh(lam)
    s = arrive(Xa * cosh(lam), te, lambda s: sqrt(Xb**2 + s**2), te + hh)
    return Xb / cc * mp.asinh(s / Xb)


excess = (rec_b1(mpf(2)) - rec_b1(mpf(1))) - 1
close(float(excess), 1.09e-14, 2e-3, "B1 excess")
close(float(Xa), 9.18e15, 1e-3, "B1 X1")
close(float(alpha1 - cc**2 / Xb), 1.07e-13, 1e-2, "B1 alpha diff")
# 3人の合成
X3 = mpf("3.3")
assert abs((X3 / X2) * (X2 / X1) - X3 / X1) < mpf(10) ** -40

# ---------- 演習B2：一様な球の中を数値積分して周期を測る ----------
G, rho = 6.67e-11, 5.5e3
rhs = lambda t, s: np.concatenate([s[3:], -4 * np.pi * G * rho / 3 * s[:3]])
ev = lambda t, s: s[3]
ev.direction = -1  # 速度が正から負：静かに離した位置 x<0 から半周期後
start = np.array([-1.0, 0, 0, 0, 0, 0])
r = solve_ivp(rhs, (1e-9, 8000), start, events=ev, **OPT)
times = [x for x in r.t_events[0] if x > 1]
half = times[0]
close(2 * half, 5.07e3, 2e-3, "B2 period")
close(4 * np.pi * G * rho / 3, 1.54e-6, 3e-3, "B2 omega^2")
for Om2 in (0.0, 4 * np.pi * G * rho / 3, 1e-3):
    Kp = -4 * np.pi * G * rho / 3 * np.eye(3) + Om2 * np.diag([1, 1, 0])
    assert abs(Kp[2, 2]) > 1e-6

# ---------- 演習C1：時計の割合を直接計算（1次近似と厳密な積の比較） ----------
GMe, R, cl = 3.99e14, 6.37e6, mpf("3e8")


def offset(r):
    r = mpf(r)
    phi_s, phi_g = -mpf(GMe) / r, -mpf(GMe) / mpf(R)
    v2 = mpf(GMe) / r
    return (1 + phi_s / cl**2) * sqrt(1 - v2 / cl**2) / (1 + phi_g / cl**2) - 1


zero = brentq(lambda r: float(offset(r)), R, 3 * R, xtol=1e-3)
close(zero, 1.5 * R, 1e-6, "C1 zero")
close(float(offset(6.77e6)) * 86400 * 1e6, -24.7, 3e-3, "C1 per day")
close(float(offset(mpf(10) ** 20)), 7.0e-10, 7e-3, "C1 infinity")
assert abs(float(offset(6.77e6)) - GMe / 9e16 * (1 / R - 1.5 / 6.77e6)) < 1e-18

print("check_ch05: OK")
