"""第7章の本文と解答の数値・恒等式・反例を、式の写しではない方法（数値積分、差分、総当たり）で確かめる。

不一致なら非0で終わる。乱数は、恒等式を確かめる点を選ぶためだけに使う（seed 固定）。
"""
import math
import pathlib
import sys

import numpy as np
from scipy.integrate import dblquad, quad
from scipy.special import ellipe, ellipk

MU0 = 4e-7 * math.pi
EPS0 = 1 / (MU0 * 299792458.0**2)
rng = np.random.default_rng(7)
failed = []


def check(name, value, target, tol, absolute=False):
    err = np.max(np.abs(np.asarray(value) - np.asarray(target)))
    if not absolute:
        err /= np.max(np.abs(np.asarray(target)))
    if not err <= tol:
        failed.append(name)
    print(("ok " if err <= tol else "NG ") + f"{name}: err={err:.2e}")


# 1) 定理7.x（動く曲面の磁束）：発散0の時間変化する場と、ねじれて動く曲面
def B(p, t):
    x, y, z = p
    return np.array([math.sin(y) * (1 + t) + z * t, x * z + math.cos(z + t), x * y + t * x])


def surf(a, b, t):  # D = 単位正方形
    return np.array([a * (1 + 0.3 * t) + 0.2 * t * b, b + 0.1 * t * a * a, 0.4 * a * b + t * (0.5 + a)])


h = 1e-5


def d(f, i, args):
    ap, am = list(args), list(args)
    ap[i] += h
    am[i] -= h
    return (f(*ap) - f(*am)) / (2 * h)


g, gw = np.polynomial.legendre.leggauss(24)
g, gw = (g + 1) / 2, gw / 2


def Phi(t):
    return sum(wa * wb * B(surf(a, b, t), t) @ np.cross(d(surf, 0, (a, b, t)), d(surf, 1, (a, b, t)))
               for a, wa in zip(g, gw) for b, wb in zip(g, gw))


t0 = 0.3
lhs = (Phi(t0 + 1e-4) - Phi(t0 - 1e-4)) / 2e-4
dBt = sum(wa * wb * ((B(surf(a, b, t0), t0 + h) - B(surf(a, b, t0), t0 - h)) / (2 * h))
          @ np.cross(d(surf, 0, (a, b, t0)), d(surf, 1, (a, b, t0))) for a, wa in zip(g, gw) for b, wb in zip(g, gw))
line = 0.0
# 反時計回り: (s,0), (1,s), (1-s,1), (0,1-s)
edges = [(lambda s: (s, 0), 0, 1), (lambda s: (1, s), 1, 1), (lambda s: (1 - s, 1), 0, -1), (lambda s: (0, 1 - s), 1, -1)]
for path, axis, sign in edges:
    for s, ws in zip(g, gw):
        a, b = path(s)
        w = d(surf, 2, (a, b, t0))
        dr = sign * d(surf, axis, (a, b, t0))
        line += ws * np.cross(w, B(surf(a, b, t0), t0)) @ dr
check("thm flux: dPhi/dt = int dB/dt - loop (w x B)", lhs, dBt - line, 1e-6)
check("thm flux: both terms are nonzero", float(abs(dBt) > 0.1 and abs(line) > 0.1), 1.0, 0)

# 反例 div B != 0
check("counterexample div B=1: dPhi/dt = pi a^2 u", (math.pi * 0.5**2 * 2 * 1.001 - math.pi * 0.5**2 * 2 * 0.999) / 0.002,
      math.pi * 0.25 * 2, 1e-9)

# 2) 例題 棒、ソレノイド、円板
check("rod numbers", [0.5 * 0.2 * 2, 0.5 * 0.2 * 2 / 0.1, 0.5 * 2 * 0.2, 0.5 * 2 * 0.2 * 2], [0.2, 2, 0.2, 0.4], 1e-12)
check("solenoid emf 13 mV", math.pi * 0.02**2 * 10 * 1e3, 13, 0.04)
disk = quad(lambda s: 2 * math.pi * 50 * s * 0.5, 0, 0.1)[0]
check("Faraday disk 0.79 V", disk, 0.79, 0.01)

# 3) ノイマンの公式（同軸の2円）を2重の総当たり、1次元積分、楕円積分で
a, b, dd = 0.10, 0.05, 0.10
n = 400
th = 2 * math.pi * np.arange(n) / n
p1 = np.c_[a * np.cos(th), a * np.sin(th), 0 * th]
p2 = np.c_[b * np.cos(th), b * np.sin(th), 0 * th + dd]
t1 = np.c_[-a * np.sin(th), a * np.cos(th), 0 * th]
t2 = np.c_[-b * np.sin(th), b * np.cos(th), 0 * th]
r = np.linalg.norm(p1[:, None] - p2[None], axis=2)
M_sum = MU0 / (4 * math.pi) * np.sum((t1 @ t2.T) / r) * (2 * math.pi / n) ** 2
M_1d = MU0 * a * b / 2 * quad(lambda x: math.cos(x) / math.sqrt(a * a + b * b + dd * dd - 2 * a * b * math.cos(x)), 0, 2 * math.pi)[0]
k2 = 4 * a * b / ((a + b) ** 2 + dd**2)
k = math.sqrt(k2)
M_el = MU0 * math.sqrt(a * b) * ((2 / k - k) * ellipk(k2) - 2 / k * ellipe(k2))  # scipy の引数は m=k^2
check("Neumann double sum = elliptic", M_sum, M_el, 1e-10)
check("1d integral = elliptic", M_1d, M_el, 1e-10)
check("M = 1.6e-8 H", M_el, 1.6e-8, 0.02)
check("far formula at d=a is about 3 times", MU0 * math.pi * a * a * b * b / (2 * dd**3) / M_el, 3.0, 0.02)
far = 5.0
check("dipole limit", MU0 * a * b / 2 * quad(lambda x: math.cos(x) / math.sqrt(a * a + b * b + far**2 - 2 * a * b * math.cos(x)), 0, 2 * math.pi, epsabs=1e-15)[0],
      MU0 * math.pi * a * a * b * b / (2 * far**3), 2e-3)
for eps in (0.1, 0.01, 0.001):
    num = MU0 / 2 * quad(lambda x: math.cos(x) / (2 * math.sin(x / 2)), eps, 2 * math.pi - eps, limit=200)[0]
    check(f"thin loop cutoff eps={eps}", num, MU0 * (math.log(1 / math.tan(eps / 4)) - 2 * math.cos(eps / 2)), 1e-8)

# 4) 同軸線のエネルギーと 1 T のエネルギー密度
I, ra, rb = 3.0, 1.0, 4.0
W = quad(lambda s: (MU0 * I / (2 * math.pi * s)) ** 2 / (2 * MU0) * 2 * math.pi * s, ra, rb)[0]
check("coax energy = L'I^2/2", W, 0.5 * MU0 / (2 * math.pi) * math.log(rb / ra) * I**2, 1e-10)
check("B=1T density 4e5", 1 / (2 * MU0), 4e5, 0.01)

# 4b) インダクタンスの行列：長いソレノイド（解答 B3）
a1, a2, n1, n2, ell = 0.01, 0.02, 1000, 500, 1.0
dens = lambda i1, i2: quad(lambda s: (MU0 * (n1 * i1 * (s < a1) + n2 * i2)) ** 2 / (2 * MU0) * 2 * math.pi * s, 0, a2, points=[a1])[0] * ell
L1, L2 = 2 * dens(1, 0), 2 * dens(0, 1)
M = dens(1, 1) - dens(1, 0) - dens(0, 1)
check("solenoid L1,L2,M", [L1, L2, M], [MU0 * math.pi * a1**2 * n1**2, MU0 * math.pi * a2**2 * n2**2, MU0 * math.pi * a1**2 * n1 * n2], 1e-10)
check("coupling k=a1/a2", M / math.sqrt(L1 * L2), a1 / a2, 1e-10)

# 5) 銅の値、表皮、拡散時間
sig = 1 / 1.678e-8
ms = MU0 * sig
check("mu0 sigma = 74.9", ms, 74.9, 2e-3)
check("D = 0.0134", 1 / ms, 0.0134, 5e-3)
check("delta 50 Hz 9.2 mm", math.sqrt(2 / (ms * 2 * math.pi * 50)) * 1e3, 9.2, 0.01)
check("delta 1 MHz 65 um", math.sqrt(2 / (ms * 2 * math.pi * 1e6)) * 1e6, 65, 0.01)
check("omega eps0/sigma order 1e-12", round(math.log10(2 * math.pi * 1e6 * EPS0 / sig)), -12, 0, absolute=True)
check("tau 0.1 m, 1 m", [ms * 0.01 / math.pi**2, ms / math.pi**2], [0.076, 7.6], 0.01)
check("A3 delta 10 kHz, tau 1 cm", [math.sqrt(2 / (75 * 2 * math.pi * 1e4)), 75e-4 / math.pi**2], [6.5e-4, 7.6e-4], 0.01)
check("A1 31 V", 100 * 0.1 * 0.01 * 2 * math.pi * 50, 31.4, 2e-3)

# 6) 反例と演習の解が熱方程式をみたすか（差分）
D, om = 0.7, 3.0
delta = math.sqrt(2 * D / om)
kk = (1 + 1j) / delta


def heat_res(f, z, t, e=1e-4):
    return (f(z, t + e) - f(z, t - e)) / (2 * e) - D * (f(z + e, t) - 2 * f(z, t) + f(z - e, t)) / e**2


skin = lambda z, t: math.exp(-z / delta) * math.cos(z / delta - om * t)
grow = lambda z, t: ((np.exp(1j * kk * z) - np.exp(-1j * kk * z)) * np.exp(-1j * om * t)).real
decay = lambda z, t: z * (t + 1) ** -1.5 * math.exp(-z * z / (4 * D * (t + 1)))
d_half = 0.9
slab = lambda z, t: (np.cos(kk * z) / np.cos(kk * d_half) * np.exp(-1j * om * t)).real
for nm, f in [("skin", skin), ("counter H3", grow), ("counter H2", decay), ("slab C1", slab)]:
    pts = [(rng.uniform(0.1, 0.8), rng.uniform(0, 2)) for _ in range(5)]
    check(f"heat eq residual {nm}", max(abs(heat_res(f, z, t)) for z, t in pts), 0, 2e-4, absolute=True)
check("counter values vanish at z=0", [grow(0, 0.4), decay(0, 0.4)], [0, 0], 1e-12, absolute=True)
check("slab boundary", [slab(d_half, 0.7), slab(-d_half, 0.7)], [math.cos(om * 0.7)] * 2, 1e-12)
for x in (0.01, 0.5, 2.0, 6.0):
    check(f"slab center amplitude x={x}", 1 / abs(np.cos((1 + 1j) * x)), math.sqrt(2 / (math.cosh(2 * x) + math.cos(2 * x))), 1e-12)


# ジュール熱（B4、C1(3)）：時間平均を数値で
def heat_int(f, zlo, zhi, sig_):
    ts = 2 * math.pi / om * np.arange(64) / 64
    J = lambda z: np.array([(f(z + 1e-6, t) - f(z - 1e-6, t)) / 2e-6 for t in ts]) / MU0
    return quad(lambda z: np.mean(J(z) ** 2) / sig_, zlo, zhi, limit=200)[0]


sg = 1 / (MU0 * D)
check("B4 half-space heat", heat_int(skin, 0, 30 * delta, sg), 1 / (2 * MU0**2 * sg * delta), 1e-6)
d_half = 0.05 * delta
check("C1 thin slab heat", heat_int(slab, -d_half, d_half, sg), sg * om**2 * d_half**3 / 3, 1e-4)

# 7) 管の磁石：輪の磁束、積分、抵抗力（力の総和と熱の2通り）、厚い管
m, mass, aa, hh, s_cu, gg = 0.5, 0.005, 0.008, 0.001, 5.96e7, 9.8


def field(s, u):  # 点双極子 m z の (B_s, B_z)
    r2 = s * s + u * u
    c = MU0 * m / (4 * math.pi) / r2**2.5
    return 3 * s * u * c, (3 * u * u - r2) * c


for u in (0.0, 0.004, -0.02):
    flux_disc = quad(lambda s: field(s, u)[1] * 2 * math.pi * s, 0, aa)[0] if u != 0 else -quad(
        lambda s: field(s, u)[1] * 2 * math.pi * s, aa, np.inf)[0]
    check(f"ring flux u={u}", flux_disc, MU0 * m * aa**2 / (2 * (aa**2 + u**2) ** 1.5), 1e-8)
check("integral 5 pi/128", quad(lambda x: x * x / (1 + x * x) ** 5, -np.inf, np.inf)[0], 5 * math.pi / 128, 1e-10)


def k_of(radius):  # 単位の厚さあたり、力の総和
    return s_cu * 2 * math.pi * radius * quad(lambda x: (field(radius, radius * x)[0]) ** 2 * radius, -np.inf, np.inf, epsabs=0)[0]


kf = k_of(aa) * hh
kth = 45 * MU0**2 * m**2 * s_cu * hh / (1024 * aa**4)
check("drag: force sum = formula", kf, kth, 1e-8)
vinf = mass * gg / kth
check("numbers k, v, tau, mu0 sigma h v", [kth, vinf, mass / kth * 1e3, MU0 * s_cu * hh * vinf], [0.25, 0.19, 20, 0.014], 0.04)
check("fall time about 5 s and free fall 0.45 s", [1 / vinf, math.sqrt(2 / gg)], [5.2, 0.45], 0.03)
thick = quad(k_of, aa, aa + hh, epsrel=1e-10)[0]
check("D1 thick tube", thick, 15 * MU0**2 * m**2 * s_cu / 1024 * (aa**-3 - (aa + hh) ** -3), 1e-7)
check("D1 about 2 tenths smaller", 1 - thick / kth, 0.2, 0.1)

# 8) B2 の起電力（磁束の差分と一致）
L_, A_, u_, x0 = 0.3, 0.1, 2.0, 0.2
cur = lambda t: 5 * math.sin(3 * t) + 1
flux = lambda t: quad(lambda x: MU0 * cur(t) / (2 * math.pi * x), x0 + u_ * t, x0 + u_ * t + A_)[0] * L_
e_num = -(flux(1e-5) - flux(-1e-5)) / 2e-5
e_th = -MU0 * L_ / (2 * math.pi) * 15 * math.log(1 + A_ / x0) + MU0 * L_ / (2 * math.pi) * cur(0) * A_ * u_ / (x0 * (x0 + A_))
check("B2 emf", e_num, e_th, 1e-6)

# 9) 図の点
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import fig_ch07  # noqa: E402

check("figure grid step 0.02, 301 points, 0..6", [len(fig_ch07.Z), fig_ch07.Z[1], fig_ch07.Z[-1]], [301, 0.02, 6], 1e-12)
check("figure profile is eq:07-skin", fig_ch07.profile(fig_ch07.Z, math.pi / 4),
      [skin(z * delta, math.pi / 4 / om) for z in fig_ch07.Z], 1e-12)

# 10) ソレノイドの外の2つの道の電圧（本文）と、解答 B5 の phi
a_, Bdot, r_ = 0.02, 10.0, 0.05


def E_cart(x, y):  # eq:07-solenoid の s>a
    s2 = x * x + y * y
    e = -a_**2 * Bdot / (2 * s2)
    return np.array([-y * e, x * e])


def arc(p0, p1):
    pos = lambda p: r_ * np.array([math.cos(p), math.sin(p)])
    return quad(lambda p: E_cart(*pos(p)) @ (r_ * np.array([-math.sin(p), math.cos(p)])), p0, p1)[0]


check("two paths P(0) to Q(pi)", [arc(0, math.pi), arc(0, -math.pi)], [-math.pi * a_**2 * Bdot / 2, math.pi * a_**2 * Bdot / 2], 1e-10)
check("two paths numbers -6.3, +6.3 mV", [arc(0, math.pi) * 1e3, arc(0, -math.pi) * 1e3], [-6.3, 6.3], 0.01)
phi = lambda x, y: a_**2 * Bdot / 2 * math.atan2(y, x)
for x_, y_ in [(0.03, 0.01), (-0.04, 0.02), (-0.01, -0.05)]:
    grad = np.array([(phi(x_ + 1e-7, y_) - phi(x_ - 1e-7, y_)) / 2e-7, (phi(x_, y_ + 1e-7) - phi(x_, y_ - 1e-7)) / 2e-7])
    check(f"B5 E = -grad phi at ({x_},{y_})", -grad, E_cart(x_, y_), 1e-6)
through0, throughpi = arc(math.pi / 2, -math.pi / 2), arc(math.pi / 2, 3 * math.pi / 2)
check("B5 path through 0 = phi(P)-phi(Q)", through0, phi(0, r_) - phi(0, -r_), 1e-10)
check("B5 difference = pi a^2 Bdot", through0 - throughpi, math.pi * a_**2 * Bdot, 1e-10)

# 11) 長いソレノイドの L（磁束×巻き数とエネルギー）、RL の解、解答 A2 の輪の力の向き
n_, l_, I_ = 1000, 0.5, 2.0
L_flux = n_ * l_ * (MU0 * n_ * I_ * math.pi * a_**2) / I_
L_energy = 2 * (MU0 * n_ * I_) ** 2 / (2 * MU0) * math.pi * a_**2 * l_ / I_**2
check("solenoid L: flux linkage = energy = mu0 n^2 pi a^2 l", [L_flux, L_energy], [MU0 * n_**2 * math.pi * a_**2 * l_] * 2, 1e-12)
cur_rl = lambda t: 3.0 / 5.0 * (1 - math.exp(-5.0 * t / 0.2))
check("RL: L I' + R I = V", 0.2 * (cur_rl(0.03 + 1e-6) - cur_rl(0.03 - 1e-6)) / 2e-6 + 5.0 * cur_rl(0.03), 3.0, 1e-8)
h_, ar = 0.03, 0.02
Bs = field(ar, -h_)[0]
check("A2 B_s on ring", Bs, -3 * MU0 * m * ar * h_ / (4 * math.pi * (ar**2 + h_**2) ** 2.5), 1e-12)
check("A2 force on ring is downward (I<0)", float(-2 * math.pi * ar * (-1.0) * Bs < 0), 1.0, 0)

print("FAILED:" if failed else "ALL PASS", failed if failed else "")
sys.exit(1 if failed else 0)
