"""第6章の本文・例題・解答の式と数値の検算。失敗すると非0で終わる。

本文の式を写して比べるのではなく、実数の速度ポテンシャルの差分、表面の圧力の面積分、
流線の数値積分など、別の計算で同じ値が出ることを確かめる。
"""
import sys

import numpy as np
from scipy.integrate import quad, dblquad, solve_ivp

sys.dont_write_bytecode = True
from sim_ch06 import (blasius_circle, f_plate, kutta_gamma, panel_lift, zeta_of_z,
                      W_plate, transit_theory)

RHO = 1.0
H = 1e-6
count = 0


def close(a, b, tol=1e-7, msg=""):
    global count
    count += 1
    assert abs(a - b) <= tol * max(1.0, abs(b)), f"{msg}: {a} != {b}"


def grad(phi, x, y, h=H):
    return ((phi(x + h, y) - phi(x - h, y)) / (2 * h),
            (phi(x, y + h) - phi(x, y - h)) / (2 * h))


def pint(g, a=0.0, b=2 * np.pi, **kw):
    return quad(g, a, b, limit=400, **kw)[0]


# ---- 命題6.1, 6.3: 円柱の流れを実数のポテンシャルから作る ----
U, a, gam = 1.7, 0.8, -3.1


def phi_cyl(x, y):
    r, th = np.hypot(x, y), np.arctan2(y, x)
    return U * (r + a**2 / r) * np.cos(th) + gam * th / (2 * np.pi)


def f_exact(z):
    return U * (1 - a**2 / z**2) - 1j * gam / (2 * np.pi * z)


for x, y in [(1.3, 0.4), (0.2, -1.1), (-2.0, 0.7), (0.9, 0.9)]:
    ux, uy = grad(phi_cyl, x, y)
    f = f_exact(x + 1j * y)
    close(ux, f.real, 1e-6, "ux")
    close(uy, -f.imag, 1e-6, "uy")
for th in np.linspace(0.1, 6.0, 7):
    ux, uy = grad(phi_cyl, a * np.cos(th), a * np.sin(th))
    close(ux * np.cos(th) + uy * np.sin(th), 0, 1e-6, "u_r")
    close(-ux * np.sin(th) + uy * np.cos(th), -2 * U * np.sin(th) + gam / (2 * np.pi * a), 1e-6, "u_theta")

# 循環と流量（湧き出し＋渦を実数の速度で周回積分）
Q, G = 2.5, -1.3


def flux_circ(cx, cy, R):
    def vel(t):
        x, y = cx + R * np.cos(t), cy + R * np.sin(t)
        r2 = x * x + y * y
        return (Q * x - G * y) / (2 * np.pi * r2), (Q * y + G * x) / (2 * np.pi * r2)

    c = pint(lambda t: vel(t)[0] * (-R * np.sin(t)) + vel(t)[1] * R * np.cos(t))
    q = pint(lambda t: vel(t)[0] * R * np.cos(t) + vel(t)[1] * R * np.sin(t))
    return c, q


c, q = flux_circ(0.3, -0.2, 1.5)
close(c, G, 1e-9, "Gamma")
close(q, Q, 1e-9, "Q")

# よどみ点: 多項式の根を直接求めて場合分けを確かめる
for kap in [-1.6, -1.0, -0.5, 0.3, 1.0, 2.2]:
    g = 4 * np.pi * U * a * kap
    roots = np.roots([U, -1j * g / (2 * np.pi), -U * a**2])
    fluid = [r for r in roots if abs(r) >= a * (1 - 1e-6)]
    if abs(kap) < 1:
        assert len(fluid) == 2 and all(abs(abs(r) - a) < 1e-9 and abs(r.imag / a - kap) < 1e-9 for r in fluid)
    elif abs(kap) == 1:
        assert all(abs(r - 1j * kap * a) < 1e-6 for r in roots)
    else:
        assert len(fluid) == 1
        close(fluid[0].imag, a * np.sign(kap) * (abs(kap) + np.sqrt(kap**2 - 1)), 1e-9, "stag")
    count += 1


# ---- 圧力の面積分（円柱）: 抗力0、揚力 -ρUΓ ----
def cyl_force(U, a, g, rho):
    def p(t):
        x, y = a * np.cos(t), a * np.sin(t)
        f = U * (1 - a**2 / (x + 1j * y) ** 2) - 1j * g / (2 * np.pi * (x + 1j * y))
        return 0.5 * rho * (U**2 - abs(f) ** 2)

    return (-pint(lambda t: p(t) * np.cos(t) * a), -pint(lambda t: p(t) * np.sin(t) * a))


Fx, Fy = cyl_force(U, a, gam, RHO)
close(Fx, 0, 1e-9, "drag")
close(Fy, -RHO * U * gam, 1e-9, "lift")

# ---- 演習A1 ----
g1 = -2 * np.pi
Fx, Fy = cyl_force(10, 0.10, g1, 1.2)
close(Fy, 24 * np.pi, 1e-9, "A1 lift")
assert round(Fy) == 75
top = abs(10 * (1 - 0.01 / (0.1j) ** 2) - 1j * g1 / (2 * np.pi * 0.1j))
bot = abs(10 * (1 - 0.01 / (-0.1j) ** 2) - 1j * g1 / (2 * np.pi * (-0.1j)))
close(top, 30, 1e-9)
close(bot, 10, 1e-9)
close(0.5 * 1.2 * (top**2 - bot**2), 480, 1e-9)
close(g1 / (4 * np.pi * 10 * 0.1), -0.5)


# ---- 演習A2: よどみ点から出る流線を数値積分 ----
def half_body(s, r):
    x, y = r
    r2 = x * x + y * y
    return [1.0 + 2.0 * x / (2 * np.pi * r2), 2.0 * y / (2 * np.pi * r2)]


def reach(s, r):
    return r[0] - 200.0


reach.terminal = True
sol = solve_ivp(half_body, (0, 1000), [-1 / np.pi, 1e-9], rtol=1e-11, atol=1e-13, events=reach)
close(2 * sol.y_events[0][0][1], 2.0, 3e-3, "half body width")

# ---- 平板: クッタ条件と表面の速さ ----
b, al, Up = 0.7, 0.35, 1.9
gk = kutta_gamma(Up, b, al)
eps = 1e-7
near = abs(f_plate(2 * b + eps + 0j, Up, b, al, gk))
close(near, Up * np.cos(al), 1e-2, "trailing edge finite")
assert abs(f_plate(2 * b + eps + 0j, Up, b, al, 0.5 * gk)) > 100 * Up
count += 1
for xi in [-0.8, -0.3, 0.1, 0.6, 0.95]:
    for s in (+1, -1):
        v = f_plate(2 * b * xi + s * 1e-10j, Up, b, al, gk)
        close(v.real, Up * (np.cos(al) + s * np.sin(al) * np.sqrt((1 - xi) / (1 + xi))), 1e-6, "updown")
        close(v.imag, 0, 1e-6)
L = RHO * Up * abs(gk)
close(L / (RHO * Up**2 * 4 * b / 2), 2 * np.pi * np.sin(al), 1e-12, "C_L")


def dp(t):  # x = 2b cos t（t は上の面の角）、下の圧力 - 上の圧力
    x = 2 * b * np.cos(t)
    up = f_plate(x + 1e-11j, Up, b, al, gk)
    lo = f_plate(x - 1e-11j, Up, b, al, gk)
    return 0.5 * RHO * (abs(up) ** 2 - abs(lo) ** 2)


N_force = pint(lambda t: dp(t) * 2 * b * np.sin(t), 1e-4, np.pi - 1e-4)
close(N_force, L * np.cos(al), 2e-3, "normal force")
Mp = pint(lambda t: dp(t) * 2 * b * np.cos(t) * 2 * b * np.sin(t), 1e-4, np.pi - 1e-4)
close(Mp, -4 * np.pi * RHO * Up**2 * b**2 * np.sin(al) * np.cos(al), 2e-3, "moment by pressure")

# 遠くの円のモーメント（演習C1）
t = 2 * np.pi * np.arange(4000) / 4000
z = 5 * np.exp(1j * t)
Mz = -0.5 * RHO * np.real(np.sum(z * f_plate(z, Up, b, al, gk) ** 2 * 1j * z) * 2 * np.pi / 4000)
close(Mz, -4 * np.pi * RHO * Up**2 * b**2 * np.sin(al) * np.cos(al), 1e-9, "moment by contour")


# 前縁の吸引力: 小さい円（枝の切れ目 θ=0 が板の上）
def tip_force(r):
    n, w = np.polynomial.legendre.leggauss(200)
    th = np.pi * (n + 1)
    z = -2 * b + r * np.exp(1j * th)
    X = 0.5j * RHO * np.sum(w * np.pi * f_plate(z, Up, b, al, gk) ** 2 * 1j * r * np.exp(1j * th))
    return np.conj(X)


F = tip_force(1e-7)
close(F.real, -L * np.sin(al), 1e-2, "suction")
close(F.imag, 0, 1e-2)
total = blasius_circle(lambda z: f_plate(z, Up, b, al, gk), 0, 5.0)
close(total.real, -L * np.sin(al), 1e-9)
close(total.imag, L * np.cos(al), 1e-9)

# 平板の流線: 板の上で Im W が一定
vals = [W_plate(b * np.exp(1j * s), Up, b, al, gk).imag for s in np.linspace(0.1, 6.1, 9)]
close(np.ptp(vals), 0, 1e-12)

# ---- 例題 ----
L_ex = np.pi * 1.2 * 50**2 * 1.0 * 0.10
close(L_ex, 300 * np.pi, 1e-12)
assert round(L_ex) == 942 and 9.3e3 < 10 * L_ex < 9.5e3 and round(10 * L_ex / 10, -1) == 940
close(1.2 * 50 * abs(kutta_gamma(50, 0.25, np.arcsin(0.10))), L_ex, 1e-12, "lift via Gamma")

# ---- 通過時間の主値 ----
for al_t in [0.1, np.radians(10), 0.6, 1.2]:
    ts = al_t + np.pi / 2
    g = lambda s: np.sin(s) * np.cos(s) ** 2 / np.cos(s - al_t)
    d = 1e-5
    pv = quad(g, 0, ts - d, limit=400)[0] + quad(g, ts + d, np.pi, limit=400)[0]
    close(8 * pv, -np.pi * 4 * np.sin(al_t) * np.cos(2 * al_t), 1e-4, "PV")
close(transit_theory(), -2.05053, 1e-5)


# ---- 付加質量: 運動エネルギーの面積分と、非定常ベルヌーイの圧力積分 ----
def U_t(t):
    return 1.0 + np.sin(2 * t)


def X_t(t):
    return t + (1 - np.cos(2 * t)) / 2


ac = 0.6


def phi_m(x, y, t):
    dx = x - X_t(t)
    return -U_t(t) * ac**2 * dx / (dx**2 + y**2)


t0 = 0.4


def dens(r, th):
    x, y = X_t(t0) + r * np.cos(th), r * np.sin(th)
    ux, uy = grad(lambda p, q: phi_m(p, q, t0), x, y, 1e-5)
    return 0.5 * RHO * (ux**2 + uy**2) * r


R = 60.0
T = dblquad(dens, 0, 2 * np.pi, ac, R, epsabs=1e-9)[0]
close(T, 0.5 * RHO * np.pi * ac**2 * U_t(t0) ** 2 * (1 - ac**2 / R**2), 1e-6, "energy")


def p_m(th):
    x, y = X_t(t0) + ac * np.cos(th), ac * np.sin(th)
    dt = 1e-6
    phit = (phi_m(x, y, t0 + dt) - phi_m(x, y, t0 - dt)) / (2 * dt)
    ux, uy = grad(lambda p, q: phi_m(p, q, t0), x, y)
    return -RHO * (phit + 0.5 * (ux**2 + uy**2))


Fx = -pint(lambda th: p_m(th) * np.cos(th) * ac)
dU = (U_t(t0 + 1e-6) - U_t(t0 - 1e-6)) / 2e-6
close(Fx, -RHO * np.pi * ac**2 * dU, 1e-5, "added mass force")
# 演習A3
for rs in [3.0, 1e-12]:
    m, ma = rs * np.pi * ac**2, 2 * (T / (1 - ac**2 / R**2)) / U_t(t0) ** 2
    acc = (m - RHO * np.pi * ac**2) * 10 / (m + ma)
    close(acc, 5.0 if rs == 3.0 else -10.0, 1e-5, "A3")


# ---- 演習B1: 湧き出しと円柱（鏡像の速度を実数で足して圧力を積分） ----
def b1_force(Q, a, d, rho):
    e = a * a / d

    def p(th):
        x, y = a * np.cos(th), a * np.sin(th)
        ux = uy = 0.0
        for src, s in ((d, 1), (e, 1), (0.0, -1)):
            r2 = (x - src) ** 2 + y**2
            ux += s * Q * (x - src) / (2 * np.pi * r2)
            uy += s * Q * y / (2 * np.pi * r2)
        assert abs(ux * np.cos(th) + uy * np.sin(th)) < 1e-9
        return -0.5 * rho * (ux**2 + uy**2)

    return (-pint(lambda th: p(th) * np.cos(th) * a), -pint(lambda th: p(th) * np.sin(th) * a))


for Qs, aa, d in [(2.0, 1.0, 1.5), (-3.0, 0.5, 2.0), (1.0, 1.0, 10.0)]:
    Fx, Fy = b1_force(Qs, aa, d, 1.3)
    close(Fx, 1.3 * Qs**2 * aa**2 / (2 * np.pi * d * (d**2 - aa**2)), 1e-9, "B1")
    close(Fy, 0, 1e-9)

# ---- 6.7節: 湧き出しと円柱に一様流を重ねると抗力が出る（表面の圧力の積分） ----
for Qs, aa, d, Us in [(2.0, 1.0, 1.5, 0.7), (-3.0, 0.5, 2.0, 1.4)]:
    e = aa * aa / d

    def p_mix(th):
        z = aa * np.exp(1j * th)
        f = Us * (1 - aa**2 / z**2) + Qs / (2 * np.pi) * (1 / (z - d) + 1 / (z - e) - 1 / z)
        close((f * z).real, 0, 1e-9, "mix: 不透過")
        return -0.5 * RHO * abs(f) ** 2

    Fx = -pint(lambda th: p_mix(th) * np.cos(th) * aa)
    close(Fx, RHO * Qs**2 * aa**2 / (2 * np.pi * d * (d**2 - aa**2)) - RHO * Us * Qs * aa**2 / d**2, 1e-9, "mix drag")
    # 表面の速さ（演習B1の解答）
    for th in [0.4, 2.0, 4.5]:
        z = aa * np.exp(1j * th)
        f = Qs / (2 * np.pi) * (1 / (z - d) + 1 / (z - e) - 1 / z)
        close(abs(f), abs(Qs) * d * abs(np.sin(th)) / (np.pi * abs(z - d) ** 2), 1e-9, "B1 speed")

# ---- 演習B2: 楕円（パネル法は別の方法） ----
for ratio in [0.2, 0.5]:
    al_e = 0.1
    close(panel_lift(400, ratio=ratio, alpha=al_e), 2 * np.pi * (1 + ratio) * np.sin(al_e), 2e-4, "B2")
close(panel_lift(400, ratio=1.0, alpha=0.1), 4 * np.pi * np.sin(0.1), 2e-4, "B2 circle")

# ---- 演習B3: 角の流れ ----
for beta in [np.pi / 2, np.pi, 1.5 * np.pi, 2 * np.pi]:
    n = np.pi / beta
    psi = lambda x, y: np.hypot(x, y) ** n * np.sin(n * (np.arctan2(y, x) % (2 * np.pi)))
    close(psi(1.0, 1e-13), 0, 1e-9)
    close((1.3) ** n * np.sin(n * beta), 0, 1e-12)
    sp = []
    for r in [1e-2, 1e-4]:
        x, y = r * np.cos(beta / 3), r * np.sin(beta / 3)
        gx, gy = grad(psi, x, y, r * 1e-5)
        sp.append(np.hypot(gx, gy))
    close(np.log(sp[1] / sp[0]) / np.log(1e-2), n - 1, 1e-5, "wedge exponent")

# ---- ジューコフスキー変換の単射性（格子点の像を逆に解く） ----
rng_r = np.linspace(1.001, 4, 40)
for r in rng_r:
    zz = r * np.exp(1j * np.linspace(0, 2 * np.pi, 97))
    back = zeta_of_z(zz + 1.0 / zz, 1.0)
    assert np.max(np.abs(back - zz)) < 1e-8, "Joukowski inverse"
    count += 1

print(f"check_ch06: すべて合格（比較 {count} 件）")
