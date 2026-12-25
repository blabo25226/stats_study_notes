"""第5章「中心力とケプラー問題」の本文と解答の数値・恒等式・有限の反例を assert で確かめる。

使い方: python verify/check_ch05.py   （不一致があれば AssertionError で非0終了）

乱数は使わない。数値解との一致は有限個のパラメータで確かめるだけなので、証明の代わりにはならない。
数値積分法の比較と図は sim_ch05.py に分けた。
"""
import math
import platform

import numpy as np
import scipy
import sympy as sp
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq

pi = math.pi
G = 6.674e-11
GM = 1.327e20
ME, RE = 5.97e24, 6.37e6


def near(value, printed, rel=5e-3):
    assert math.isclose(value, printed, rel_tol=rel), (value, printed)


def ivp(f, t1, y0, **kw):
    kw = {"rtol": 1e-11, "atol": 1e-13, "method": "DOP853", **kw}
    s = solve_ivp(f, (0, t1), y0, **kw)
    assert s.status >= 0
    return s


# ---- 5.1 大砲と月 ----
near(math.sqrt(9.8 * RE), 7.9e3)
near(4 * pi**2 * 3.84e8 / (27.3 * 86400) ** 2, 2.72e-3, 3e-3)
near(9.8 / 60.3**2, 2.70e-3, 3e-3)
near(3.84e8 / RE, 60.3)

# ---- 球殻の定理と2点の反例 ----
for r, R in [(2.0, 1.0), (0.3, 1.0), (1.7, 0.4)]:
    val = quad(lambda a: math.sin(a) / (2 * math.sqrt(r * r + R * R - 2 * r * R * math.cos(a))), 0, pi)[0]
    near(val, 1 / max(r, R), 1e-10)
r, R = 100.0, 1.0
ratio = ((r - R) ** -2 + (r + R) ** -2) / 2 * r * r
near(ratio - 1, 3 * (R / r) ** 2, 2e-3)

# ---- 極座標の加速度、ビネの式（恒等式） ----
t = sp.symbols("t")
rr, ph = sp.Function("r")(t), sp.Function("p")(t)
x, y = rr * sp.cos(ph), rr * sp.sin(ph)
ar = x.diff(t, 2) * sp.cos(ph) + y.diff(t, 2) * sp.sin(ph)
at = -x.diff(t, 2) * sp.sin(ph) + y.diff(t, 2) * sp.cos(ph)
assert sp.simplify(ar - (rr.diff(t, 2) - rr * ph.diff(t) ** 2)) == 0
assert sp.simplify(at - (rr**2 * ph.diff(t)).diff(t) / rr) == 0

# ---- 軌道の式とエネルギー（引力と斥力） ----
q, e, p, k, m = sp.symbols("q e p k m")
for sig in (1, -1):
    u = (sig + e * sp.cos(q)) / p
    L2 = m * k * p
    E = L2 / (2 * m) * (u.diff(q) ** 2 + u**2) - sig * k * u
    assert sp.simplify(E - k / (2 * p) * (e**2 - 1)) == 0


# ---- 数値解と軌道の式、LRL、周期 ----
def kepler(t_, z, k_=1.0):
    r3 = (z[0] ** 2 + z[1] ** 2) ** 1.5
    return [z[2], z[3], -k_ * z[0] / r3, -k_ * z[1] / r3]


def lrl(z, k_=1.0):
    x_, y_, u_, v_ = z
    L = x_ * v_ - y_ * u_
    rn = math.hypot(x_, y_)
    return np.array([v_ * L - k_ * x_ / rn, -u_ * L - k_ * y_ / rn]), L, 0.5 * (u_**2 + v_**2) - k_ / rn


# 演習 A4
z0 = [1, 0, 0.5, 1]
A, L, E = lrl(z0)
assert np.allclose(A, [0, -0.5]) and L == 1 and math.isclose(E, -0.375)
a = 1 / (2 * -E)
near(a, 4 / 3, 1e-12)
s = ivp(kepler, 2 * pi * a**1.5, z0)
assert np.allclose(s.y[:, -1], z0, atol=1e-7)  # 周期 2π a^{3/2}
for z in s.y.T:
    Az, Lz, _ = lrl(z)
    assert np.allclose(Az, A, atol=1e-7)
    assert math.isclose(z[0] * A[0] + z[1] * A[1], Lz**2 - math.hypot(z[0], z[1]), abs_tol=1e-7)
# 斥力でも保存
s = ivp(lambda t_, z: kepler(t_, z, -1.0), 8, z0)
A0 = lrl(z0, -1.0)[0]
for z in s.y.T:
    assert np.allclose(lrl(z, -1.0)[0], A0, atol=1e-7)

# ---- 図・表の数値 ----
planets = [(57.9, 88.0, 1.001), (108.2, 224.7, 1.000), (149.6, 365.2, 1.000),
           (228.0, 687.0, 0.999), (778.5, 4331, 0.998), (1432.0, 10747, 0.987)]
for dist, days, val in planets:
    q_ = (days / 365.25) ** 2 / (dist / 149.6) ** 3
    assert round(q_, 3) == val, (dist, q_)
    assert abs(q_ - 1) <= 0.013 + 5e-4

# ---- 例題：探査機 ----
r0, v0 = 1.496e11, 33.0e3
E = v0**2 / 2 - GM / r0
near(E, -3.43e8, 2e-3)
a = GM / (2 * -E)
near(a, 1.937e11, 1e-3)
ecc = 1 - r0 / a
near(ecc, 0.228, 3e-3)
near(a * (1 + ecc), 2.38e11, 3e-3)
near(2 * pi * math.sqrt(a**3 / GM) / 86400, 538, 2e-3)
near(math.sqrt(GM / r0), 29.8e3, 2e-3)

# ---- 逆2乗のずれ（反例と演習 B3） ----
beta = 0.02


def pert(t_, z):
    r_ = math.hypot(z[0], z[1])
    c = -1 / r_**3 + 2 * beta / r_**4
    return [z[2], z[3], c * z[0], c * z[1]]


def radial_dot(t_, z):
    return z[0] * z[2] + z[1] * z[3]


radial_dot.direction = 1  # 近点
z0 = [1.0, 0.0, 0.0, 1.2]
s = ivp(pert, 60, z0, events=radial_dot)
L = 1.2
kappa = math.sqrt(1 + 2 * beta / L**2)
peri = [z for tt, z in zip(s.t_events[0], s.y_events[0]) if tt > 1e-6]
ang = math.atan2(peri[0][1], peri[0][0])
near(ang, 2 * pi / kappa - 2 * pi, 1e-6)
near(2 * pi / kappa - 2 * pi, -2 * pi * beta / L**2, 0.03)
# 1次の積分
phi, el, pp = sp.symbols("phi el pp", positive=True)
dA = [sp.integrate((1 + el * sp.cos(phi)) / pp * sp.sin(phi), (phi, 0, 2 * sp.pi)),
      sp.integrate(-(1 + el * sp.cos(phi)) / pp * sp.cos(phi), (phi, 0, 2 * sp.pi))]
assert sp.simplify(dA[0]) == 0 and abs(float((dA[1] * pp / el).evalf()) + pi) < 1e-12


# ---- 円軌道の安定性：U_eff'' = c r^{n-1}(n+3) ----
r_, n_, c_, r0_ = sp.symbols("r n c r0", positive=True)
d1 = c_ * r_**n_ - (c_ * r0_ ** (n_ + 3)) / r_**3
assert sp.simplify(d1.diff(r_).subs(r_, r0_) - c_ * r0_ ** (n_ - 1) * (n_ + 3)) == 0


# ---- 近点間の角 Θ ----
def theta_apsidal(n, amp):
    """f=-r^n, m=1, L=1。内側の折り返し点 r=1-amp から出る。(Θ, 半振幅) を返す。"""
    def U(r):
        return (math.log(r) if n == -1 else r ** (n + 1) / (n + 1)) + 1 / (2 * r * r)

    r1 = 1 - amp
    E = U(r1)
    r2 = brentq(lambda r: U(r) - E, 1 + 1e-9, 50)
    mid, half = (r1 + r2) / 2, (r2 - r1) / 2

    def integrand(s_):
        r = mid - half * math.cos(s_)
        return half * math.sin(s_) / (r * r * math.sqrt(2 * (E - U(r))))

    N = 200  # s について滑らかで周期的な関数なので、中点則が速く収束する
    return 2 * pi / N * sum(integrand((j + 0.5) * pi / N) for j in range(N)), half


for n in (-2.0, 1.0):
    for amp in (0.05, 0.3):
        near(theta_apsidal(n, amp)[0], 2 * pi / math.sqrt(n + 3), 1e-7)
for n in (-1.0, 0.0, 6.0):
    near(theta_apsidal(n, 0.002)[0], 2 * pi / math.sqrt(n + 3), 2e-4)
# 本文：n=6 は振れ幅が大きいと 2π/3 から外れる
th6 = theta_apsidal(6.0, 0.3)[0]
print("n=6, r_min=0.7: Theta/(2pi) =", th6 / (2 * pi))
assert abs(th6 / (2 * pi) - 1 / 3) > 1e-3
# 演習 D1 の解答：振れ幅の2次の係数（数値で (n+2)(n-1)/24 と比べる）
for n in (-1.0, 0.0, 3.0, 6.0):
    th, h = theta_apsidal(n, 0.01)
    coef = (th * math.sqrt(n + 3) / (2 * pi) - 1) / h**2
    target = (n + 2) * (n - 1) / 24
    print(f"n={n}: coef={coef:.5f}  (n+2)(n-1)/24={target:.5f}")
    assert abs(coef - target) < 0.03 * abs(target) + 1e-3

# ---- 散乱 ----
for kk in (1.0, -1.0):
    for b, v in ((0.5, 1.0), (2.0, 1.3)):
        E = v * v / 2
        z0 = [-4000.0, b, v, 0.0]
        s = ivp(lambda t_, z: kepler(t_, z, kk), 8000 / v, z0, rtol=1e-12)
        zf = s.y[:, -1]
        th = abs(math.atan2(zf[3], zf[2]))
        near(math.tan(th / 2), abs(kk) / (2 * E * b), 3e-3)
th = sp.symbols("theta")
bb = k / (2 * p) * sp.cot(th / 2)  # p を E の代わりに使う
ds = bb / sp.sin(th) * (-bb.diff(th))
target = (k / (4 * p)) ** 2 / sp.sin(th / 2) ** 4
for val in (0.3, 1.4, 2.9):
    near(float((ds - target).subs({th: val, k: 1.7, p: 0.6}).evalf()) + 1, 1.0, 1e-12)

kk = 158 * 2.31e-28
near(2 * 79 * 2.307e-28, 3.6e-26, 2e-2)
EJ = 5 * 1.60e-13
near(kk / EJ, 4.6e-14, 1e-2)
near(1.4e-10 / (kk / EJ), 3000, 5e-2)
b90 = kk / (2 * EJ)
near(b90, 2.28e-14, 1e-2)
sig = pi * b90**2
near(sig, 1.63e-27, 1e-2)
nd = 1.93e4 / 0.197 * 6.02e23
near(nd, 5.90e28)
near(nd * sig * 4.0e-7, 3.8e-5, 2e-2)
near(kk / (1.4e-10 * EJ), 3.3e-4, 2e-2)
# 固い球
R = 1.3
for val in (0.4, 2.0):
    b = R * math.cos(val / 2)
    db = R / 2 * math.sin(val / 2)
    near(b / math.sin(val) * db, R * R / 4, 1e-12)

# ---- 演習 A1, A3 ----
mu = G * ME
r = (mu * 86164**2 / (4 * pi**2)) ** (1 / 3)
near(r, 4.22e7, 2e-3)
near(r - RE, 3.58e7, 2e-3)
near(2 * pi * r / 86164, 3.07e3, 2e-3)
r = RE + 4.0e5
v = math.sqrt(mu / r)
near(v, 7.67e3, 2e-3)
near(2 * pi * r / v / 60, 92.4, 2e-3)
ra = r * 1.21 / 0.79
near(ra, 1.037e7, 2e-3)
near(ra - RE, 4.0e6, 3e-3)

# ---- 演習 B2 ----
r1, r2 = 1.496e11, 2.28e11
a = (r1 + r2) / 2
vE, vM = math.sqrt(GM / r1), math.sqrt(GM / r2)
vp, va = (math.sqrt(GM * (2 / r_x - 1 / a)) for r_x in (r1, r2))
near(vE, 29.78e3, 1e-3); near(vp, 32.73e3, 1e-3); near(va, 21.47e3, 1e-3); near(vM, 24.13e3, 1e-3)
near((vp - vE) + (vM - va), 5.60e3, 2e-3)
tt = pi * math.sqrt(a**3 / GM) / 86400
near(tt, 259, 2e-3)
TM = 2 * pi * math.sqrt(r2**3 / GM) / 86400
near(TM, 687, 2e-3)
near(180 - 360 * tt / TM, 44.4, 5e-3)

# ---- 演習 C1, C2 ----
e_ = 0.6
near(0.5 - e_ / pi, 0.309, 2e-3)
z0 = [1 - e_, 0, 0, math.sqrt((1 + e_) / (1 - e_))]  # a=1
for xi in (0.5, 2.0, 4.0):
    s = ivp(kepler, xi - e_ * math.sin(xi), z0)
    near(math.hypot(*s.y[:2, -1]), 1 - e_ * math.cos(xi), 1e-7)
# 落下時間（r = sin^2 s）
val = quad(lambda s_: 2 * math.sin(s_) ** 2 / math.sqrt(2), 0, pi / 2)[0]
near(val, pi / 2 * math.sqrt(1 / 2), 1e-12)
near(pi * math.sqrt(0.5**3), val, 1e-12)
# c=2, L=1, m=1: alpha=1
s = ivp(lambda t_, z: [z[1], -1 / z[0] ** 3, 1 / z[0] ** 2], 0.4999, [1.0, -1.0, 0.0])
near(s.y[0, -1], math.sqrt(1 - 2 * 0.4999), 1e-5)
near(s.y[2, -1], math.log(1 / s.y[0, -1]), 1e-5)

# ---- 図の座標 ----
# 大砲の図：落ちる2本が地面（半径1）に着く角。楕円の図：角 φ の弧の終点
for q1, c0, c1 in ((32.2, 0.49, 0.51), (63.2, 0.7744, 0.2256)):
    near(1.16 * c0 / (1 - c1 * math.cos(math.radians(q1))), 1.0, 2e-3)
near(math.degrees(math.atan2(2.4 * math.sin(math.radians(65)), -1.8 + 3 * math.cos(math.radians(65)))), 103.8, 1e-3)
# 引力と斥力の双曲線の図：θ=70°、|k|/(2E)=1
th = math.radians(70)
ec, bb = 1 / math.sin(th / 2), 1 / math.tan(th / 2)
for sg, al, out in ((1, 55, -th), (-1, 125, th)):
    psi = math.acos(-sg / ec)  # 漸近線
    near(math.degrees(math.radians(al) + psi), 180, 1e-12)  # 入る向きは左
    near(math.radians(al) - psi, out, 1e-12)  # 出る向き
    for q in (psi - 1e-6, -psi + 1e-6):  # 漸近線は (e cos al, b) を通る
        r = bb**2 / (sg + ec * math.cos(q))
        x_, y_ = r * math.cos(math.radians(al) + q), r * math.sin(math.radians(al) + q)
        d = 0.0 if q > 0 else out
        cx = ec * math.cos(math.radians(al))
        assert abs((x_ - cx) * math.sin(d) - (y_ - bb) * math.cos(d)) < 1e-4


# ---- 本文の後から調べた点：シンプレクティック・オイラー法の A の角 ----
def se_angles(n):
    h = 2 * pi / n
    x, y, u, v = 0.4, 0.0, 0.0, 2.0
    first, last = [], []
    for i in range(1, 100 * n + 1):
        r3 = (x * x + y * y) ** 1.5
        u -= h * x / r3
        v -= h * y / r3
        x += h * u
        y += h * v
        L = x * v - y * u
        rn = math.hypot(x, y)
        ang = math.degrees(math.atan2(-u * L - y / rn, v * L - x / rn))
        if i <= n:
            first.append(ang)
        if i > 99 * n:
            last.append(ang)
    return min(first), max(first), min(last), max(last)


for n, vals in ((200, (0, 8, -36, -27)), (400, (0, 4, -9, -5))):
    got = se_angles(n)
    assert all(abs(g - w) < 0.5 for g, w in zip(got, vals)), (n, got)

print("check_ch05: OK", platform.python_version(), np.__version__, scipy.__version__, sp.__version__)
