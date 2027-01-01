"""PH2 第4章の検算。本文と解答の式・数値を、数値積分・総当たり・差分など別の方法で確かめる。

不一致があれば assert で止まり、非0で終わる。乱数はシード固定。
"""
import numpy as np
from scipy.integrate import quad, dblquad
from scipy.optimize import brentq
from scipy.special import erfc

PI = np.pi
EPS0 = 8.8541878128e-12
KB = 1.380649e-23
QE = 1.602176634e-19
NA = 6.02214076e23
n_checks = 0


def close(a, b, tol=1e-8, label=""):
    global n_checks
    n_checks += 1
    assert abs(a - b) <= tol * max(abs(b), 1e-300), (label, a, b)


def near(a, b, tol, label=""):
    global n_checks
    n_checks += 1
    assert abs(a - b) <= tol, (label, a, b)


# ---- 4.1 球殻の内壁の面電荷（q=1, R=1） ----
R = 1.0
for a in (0.2, 0.5, 0.8):
    sig = lambda th: -(R**2 - a**2) / (4 * PI * R * (R**2 + a**2 - 2 * a * R * np.cos(th)) ** 1.5)
    close(quad(lambda th: sig(th) * 2 * PI * R**2 * np.sin(th), 0, PI)[0], -1.0, 1e-9, "inner total")
    # 鏡像（中心から R^2/a、電荷 -R/a）の電位を差分して面電荷（導体の内向き法線は -r）
    qi, b = -R / a, R**2 / a
    for th in (0.0, 1.0, PI):
        phi = lambda r: (1 / np.sqrt(r * r + a * a - 2 * a * r * np.cos(th))
                         + qi / np.sqrt(r * r + b * b - 2 * b * r * np.cos(th))) / (4 * PI)
        near(phi(R), 0, 1e-12, "grounded")
        h = 1e-6
        dphi = (phi(R) - phi(R - h)) / h
        close((phi(R - 2 * h) - 4 * phi(R - h) + 3 * phi(R)) / (2 * h), sig(th), 1e-4, "sigma image")
    if a == 0.5:
        close(sig(0) / sig(PI), 27.0, 1e-12, "ratio27")
# 図：帯の厚さ 0.42*0.125/(1.25-cos t)^1.5 は式に比例し、t=0 で 0.42
for t in np.linspace(0, 2 * PI, 9):
    band = 0.42 * 0.125 / (1.25 - np.cos(t)) ** 1.5
    close(band / 0.42, (R - 0.5) ** 3 / (R**2 + 0.25 - R * np.cos(t)) ** 1.5, 1e-12, "fig band")

# ---- 4.2 束縛電荷：双極子の積分と、電荷の積分を半径1の球で比べる ----
xu, wu = np.polynomial.legendre.leggauss(40)
ph = 2 * PI * np.arange(80) / 80
U = np.array([[np.sqrt(1 - u * u) * np.cos(p), np.sqrt(1 - u * u) * np.sin(p), u] for u in xu for p in ph])
W = np.array([w * 2 * PI / 80 for w in wu for p in ph])
xs, ws = np.polynomial.legendre.leggauss(40)


def P(x):  # C^1 級の分極
    X, Y, Z = x[..., 0], x[..., 1], x[..., 2]
    return np.stack([X * Y + Z, Y**2 - 0.5 * X, 1 + X * Z], axis=-1)


def divP(x):
    X, Y = x[..., 0], x[..., 1]
    return Y + 2 * Y + X


def ball_nodes(center):
    """center を中心とする球座標で半径1の球（中心0）を覆う点と重み（重みは ds dOmega）"""
    cu = U @ center
    smax = -cu + np.sqrt(cu**2 + 1 - center @ center)
    s = 0.5 * (xs[None, :] + 1) * smax[:, None]
    w = W[:, None] * 0.5 * smax[:, None] * ws[None, :]
    return s, w, center + s[..., None] * U[:, None, :]


surf = U  # 半径1の球面
for r in (np.array([0.2, -0.3, 0.4]), np.array([0.0, 0.5, 0.0])):  # 内部の点
    s, w, x = ball_nodes(r)
    lhs = np.sum(w * np.sum(P(x) * (-U[:, None, :]), axis=-1))  # (1/s^2) s^2
    vol = np.sum(w * (-divP(x)) * s)
    sur = np.sum(W * np.sum(P(surf) * surf, axis=-1) / np.linalg.norm(r - surf, axis=-1))
    close(lhs, vol + sur, 1e-6, "bound inside")
s, w, x = ball_nodes(np.zeros(3))
vw = w * s**2
for r in (np.array([0.0, 0.0, 2.0]), np.array([1.5, -1.0, 0.5])):  # 外の点
    d = r - x
    dist = np.linalg.norm(d, axis=-1)
    lhs = np.sum(vw * np.sum(P(x) * d, axis=-1) / dist**3)
    rhs = np.sum(vw * (-divP(x)) / dist) + np.sum(W * np.sum(P(surf) * surf, axis=-1) / np.linalg.norm(r - surf, axis=-1))
    close(lhs, rhs, 1e-6, "bound outside")
    # 一様な分極の球
    p0 = np.array([0.3, -0.2, 1.0])
    lhs = np.sum(vw * (d @ p0) / dist**3) / (4 * PI)
    rn = np.linalg.norm(r)
    close(lhs, (p0 @ r) / (3 * rn**3), 1e-6, "uniform ball outside")
# 内部の点の一様な球
r = np.array([0.2, -0.3, 0.4])
p0 = np.array([0.3, -0.2, 1.0])
s, w, x = ball_nodes(r)
close(np.sum(w * (-(U @ p0))[:, None]) / (4 * PI), p0 @ r / 3, 1e-6, "uniform ball inside")
# 全量と双極子モーメント
s, w, x = ball_nodes(np.zeros(3))
vw = w * s**2
sb = np.sum(P(surf) * surf, axis=-1)
near(np.sum(vw * (-divP(x))) + np.sum(W * sb), 0.0, 1e-9, "total bound")
for i in range(3):
    near(np.sum(vw * x[..., i] * (-divP(x))) + np.sum(W * surf[:, i] * sb), np.sum(vw * P(x)[..., i]), 1e-9, "moment")

# ---- 4.3 分極した球と棒の D ----
th = 0.7
inside_Dt = -(2 / 3) * np.sin(th)
close(1 / 3 * np.sin(th) - inside_Dt, np.sin(th), 1e-12, "tangent jump = P sin")
for L, Rr in ((10.0, 1.0), (1.0, 1.0), (0.05, 1.0)):
    z = L / 2
    Edisk = quad(lambda s: z / (s * s + z * z) ** 1.5 * s / 2, 0, Rr, epsabs=1e-13)[0]  # 円板 sigma=1, eps0=1
    close(Edisk, 0.5 * (1 - z / np.hypot(z, Rr)), 1e-8, "disk")
    close(-2 * Edisk + 1, z / np.hypot(z, Rr), 1e-8, "rod D")

# ---- 4.4 一意性の反例と、2つの半空間の点電荷 ----
psi_in = lambda r: 0.5 * (1 - 1 / r)
psi_out = lambda r: 1 / r - 0.25
near(psi_in(1), 0, 1e-15), near(psi_out(4), 0, 1e-15)
close(psi_in(2), psi_out(2), 1e-12)
h = 1e-6
close((psi_in(2) - psi_in(2 - h)) / h * 1.0, (psi_out(2 + h) - psi_out(2)) / h * (-0.5), 1e-4, "flux cont")
e1, e2 = 78.3, 2.0
E = 1 / (2 * PI * (e1 + e2) * 1.3**2)
close(2 * PI * 1.3**2 * (e1 + e2) * E, 1.0, 1e-12, "half space flux")
close(1 - 1 / 78.3, 0.987, 1e-3, "99 percent")

# 誘電体球：境界条件を差分で、分極との整合
er, E0, Rs = 78.30, 1.0, 1.0
A = 3 * E0 / (er + 2)
B = E0 * Rs**3 * (er - 1) / (er + 2)
fin = lambda r: -A * r
fout = lambda r: -E0 * r + B / r**2
close(fin(Rs), fout(Rs), 1e-12)
close(er * (fin(Rs) - fin(Rs - h)) / h, (fout(Rs + h) - fout(Rs)) / h, 1e-4, "Dn")
Pz = (er - 1) * A
close(E0 - Pz / 3, A, 1e-12, "self consistent")
close(3 / (er + 2), 0.0374, 2e-3, "0.037")

# 屈折：図の角度
close(np.degrees(np.arctan(3 * np.tan(np.radians(30)))), 60.0, 1e-12, "fig refraction")

# ---- 4.5 エネルギーと力 ----
# 1次元の層（点電荷を球殻にした場合）: 1/2∫rho phi と 1/2∫DE、ゆっくり足す仕事が一致
a_, b_, c_ = 1.0, 2.0, 3.0  # 半径 a の球面電荷、b まで eps_r=4、外は真空
eps_r = lambda r: 4.0 if r < b_ else 1.0
Er = lambda r: 1 / (4 * PI * eps_r(r) * r * r)
phi_a = quad(Er, a_, b_)[0] + quad(Er, b_, np.inf)[0]
W1 = 0.5 * phi_a
W2 = sum(quad(lambda r: 0.5 * eps_r((lo + hi) / 2 if np.isfinite(hi) else 10) * (1 / (4 * PI * eps_r((lo + hi) / 2 if np.isfinite(hi) else 10) * r * r))**2 * 4 * PI * r * r, lo, hi)[0]
         for lo, hi in ((a_, b_), (b_, np.inf)))
close(W1, W2, 1e-8, "W = 1/2 int DE")
# 仮想仕事：乱数で作った 3 電極の対称正定値の容量行列
rng = np.random.default_rng(4)
M0 = rng.normal(size=(3, 3))
M1 = rng.normal(size=(3, 3))
M0 = M0 @ M0.T + 3 * np.eye(3)
M1 = 0.2 * (M1 + M1.T)
Cx = lambda x: M0 + x * M1
V = np.array([1.0, -2.0, 0.5])
Q = Cx(0) @ V
h = 1e-5
FQ = -(0.5 * Q @ np.linalg.solve(Cx(h), Q) - 0.5 * Q @ np.linalg.solve(Cx(-h), Q)) / (2 * h)
FV = (0.5 * V @ Cx(h) @ V - 0.5 * V @ Cx(-h) @ V) / (2 * h)
close(FQ, FV, 1e-6, "force equal")
close(FQ, 0.5 * V @ M1 @ V, 1e-6, "force formula")
battery = V @ ((Cx(h) - Cx(-h)) @ V) / (2 * h)
close(battery, 2 * FV, 1e-6, "battery twice")
F_slab = 100.0**2 / 2 * EPS0 * 2 * 0.1 / 1e-3
close(F_slab, 8.9e-6, 0.01, "slab force")
close(F_slab / 9.8 * 1e6, 0.9, 0.01, "mg")

# 温度：Malmberg--Maryott の当てはめ
eps_w = lambda t: 87.740 - 0.40008 * t + 9.398e-4 * t**2 - 1.410e-6 * t**3
close(eps_w(25), 78.30, 1e-4, "eps25")
dln = (np.log(eps_w(25.001)) - np.log(eps_w(24.999))) / 0.002 * 298.15
close(dln, -1.35, 0.01, "dln eps")

# ---- 4.6 格子和と極性液体 ----


def lattice(cz, Rc):
    n = int(Rc) + 1
    nz = int(Rc / cz) + 1
    i = np.arange(-n, n + 1)
    k = np.arange(-nz, nz + 1) * cz
    X, Y, Z = np.meshgrid(i, i, k, indexing="ij")
    r2 = X**2 + Y**2 + Z**2
    m = (r2 > 0) & (r2 <= Rc**2)
    return np.sum((3 * Z[m]**2 - r2[m]) / r2[m]**2.5)


for Rc in (10.5, 25.3, 60.7):
    near(lattice(1.0, Rc), 0.0, 1e-9, "cubic sum")
vals = [lattice(2.0, Rc) for Rc in (30.3, 45.7, 60.1, 80.9)]
print("tetragonal lattice sums:", np.round(vals, 3))
for v in vals:
    near(v, -4.84, 0.02, "tetragonal")
# ランジュバン関数
x = 0.01
num = quad(lambda u: u * np.exp(x * u), -1, 1)[0] / quad(lambda u: np.exp(x * u), -1, 1)[0]
close(num, 1 / np.tanh(x) - 1 / x, 1e-7, "langevin")
close(num, x / 3, 1e-4, "x/3")
p0 = 1.855 * 1e-21 / 2.99792458e8
close(p0, 6.19e-30, 1e-3, "debye")
n_w = 997.0 / 18.015e-3 * NA
close(n_w, 3.34e28, 0.005, "density")
x_cm = 3.34e28 * p0**2 / (3 * KB * 298.15) / (3 * EPS0)
close(x_cm, 3.9, 0.01, "n alpha/3eps0")
assert (1 + 2 * x_cm) / (1 - x_cm) < 0

# ---- 4.7 ボルンとビエルム長 ----
T = 298.15
lB0 = QE**2 / (4 * PI * EPS0 * KB * T)
close(lB0, 56.0e-9, 2e-3, "vacuum bjerrum")
close(lB0 / 78.30, 0.716e-9, 1e-3, "bjerrum water")
close(KB * T, 4.1e-21, 0.01, "kT")
ab = 0.1e-9
born = lambda er: -(lB0 / (2 * ab)) * (1 - 1 / er)
near(born(78.3), -277, 0.5, "born water")
near(born(2), -140, 0.5, "born oil")
near(born(78.3) - born(2), -137, 0.5, "oil->water")
# 場のエネルギーの数値積分
W_int = quad(lambda u: 0.5 * EPS0 * (QE / (4 * PI * EPS0))**2 * 4 * PI * u**0, 0, 1 / ab)[0]  # u = 1/r
close(W_int, QE**2 / (8 * PI * EPS0 * ab), 1e-9, "born integral")
for er_, val in ((1, 200), (2, 100), (78.3, 2.56)):
    close(lB0 / er_ / 0.28e-9, val, 0.01, "NaCl contact")
E03 = QE / (4 * PI * EPS0 * 78.3 * (0.3e-9) ** 2)
close(E03, 2e8, 0.03, "field 0.3nm")
close(KB * T / p0, 7e8, 0.06, "kT/p0")

# ---- 演習 ----
e_, eps_, k_, T_ = 1.6e-19, 8.85e-12, 1.38e-23, 300.0
a1 = -(e_**2 / (8 * PI * eps_ * 1e-10)) * (1 - 1 / 78) / (k_ * T_)
near(a1, -274.4, 0.1, "A1")
close(e_**2 / (8 * PI * eps_ * 1e-10), 1.15e-18, 0.01)
close(3 * eps_ * 1e5, 2.66e-6, 0.01, "A2 D"), close(2 * eps_ * 1e5, 1.77e-6, 0.01, "A2 P")
close(3 * eps_ * 1e-2 / 1e-3, 2.66e-10, 0.01, "A2 C")
# B2
d1, d2, k1, k2, Vv = 1.0, 2.0, 3.0, 7.0, 5.0
D = Vv / (d1 / k1 + d2 / k2)
close(D / k1 * d1 + D / k2 * d2, Vv, 1e-12)
close((D - D / k1) - (D - D / k2), D * (1 / k2 - 1 / k1), 1e-12, "B2 sigma_b")
sf = 2.0
D1 = -sf * (d2 / k2) / (d1 / k1 + d2 / k2)
D2 = sf * (d1 / k1) / (d1 / k1 + d2 / k2)
close(D2 - D1, sf, 1e-12), near(D1 / k1 * d1 + D2 / k2 * d2, 0, 1e-12)
# B3
er = 5.0
Ac = 3 * er * E0 / (2 * er + 1)
Bc = E0 * (1 - er) / (1 + 2 * er)
close(-Ac, -E0 + Bc, 1e-12, "B3 cont"), close(-Ac, er * (-E0 - 2 * Bc), 1e-12, "B3 Dn")
# B4
hh = 8.85e-12 * 2 * 5000.0**2 / (2 * 960 * 9.8 * 0.002**2)
close(hh, 5.9e-3, 0.01, "B4")
close(5000 / 0.002, 2.5e6, 1e-12)

# C1：境界条件、力（束縛電荷が q の位置に作る場の積分）、総量、仕事
e1, e2, hq, q = 78.3, 2.0, 1.0, 1.0  # eps0 = 1
qp = q * (e1 - e2) / (e1 + e2)
qpp = 2 * e2 * q / (e1 + e2)
for s in (0.3, 1.0, 4.0):
    phi1 = lambda z: (q / np.hypot(s, z - hq) + qp / np.hypot(s, z + hq)) / (4 * PI * e1)
    phi2 = lambda z: qpp / np.hypot(s, z - hq) / (4 * PI * e2)
    close(phi1(0), phi2(0), 1e-12, "C1 cont")
    d = 1e-6
    close(e1 * (phi1(d) - phi1(-d)) / (2 * d), e2 * (phi2(d) - phi2(-d)) / (2 * d), 1e-6, "C1 Dn")
sigb = lambda s: q * hq * (e1 - e2) / (2 * PI * e1 * (e1 + e2) * (s * s + hq * hq) ** 1.5)
for s in (0.3, 2.0):
    d = 1e-6
    E1z = -((q / np.hypot(s, d - hq) + qp / np.hypot(s, d + hq)) - (q / np.hypot(s, -d - hq) + qp / np.hypot(s, -d + hq))) / (2 * d) / (4 * PI * e1)
    E2z = -(qpp / np.hypot(s, d - hq) - qpp / np.hypot(s, -d - hq)) / (2 * d) / (4 * PI * e2)
    close(E1z - E2z, sigb(s), 1e-5, "C1 sigma_b")  # sigma_b = (P2 - P1).n = eps0 (E1 - E2).n
tot = quad(lambda s: sigb(s) * 2 * PI * s, 0, np.inf)[0]
close(tot, q * (e1 - e2) / (e1 * (e1 + e2)), 1e-8, "C1 total")
# 束縛電荷が q の位置に作る真空の場（境界の寄与）に、q のすぐそばの束縛電荷は対称で寄与しない
Fz = q * quad(lambda s: sigb(s) * hq / (4 * PI * (s * s + hq * hq) ** 1.5) * 2 * PI * s, 0, np.inf)[0]
close(Fz, q * qp / (16 * PI * e1 * hq**2), 1e-8, "C1 force from bound charge")
close(0.716 / (4 * 1.0) * (78.3 - 2) / (78.3 + 2), 0.170, 2e-3, "C1 work")

# C2：1次元の層で、D' を変えるとエネルギーが増え、eps を上げると下がる
d_ = np.array([0.3, 0.5, 0.2])
eps_a = np.array([1.0, 2.0, 1.5])
eps_b = eps_a + np.array([0.0, 3.0, 0.1])
r = np.linspace(1.0, 4.0, 30001)
def energy(eps_fun, Dp):
    return np.trapz(Dp**2 / (2 * eps_fun) * 4 * PI * r**2, r)
ea = np.where(r < 2, 1.0, np.where(r < 3, 4.0, 1.0))
eb = np.where(r < 2, 2.0, np.where(r < 3, 5.0, 1.0))
D0 = 1 / (4 * PI * r**2)
assert energy(ea, D0) >= energy(eb, D0)

# D1：向きが飽和する模型（ランジュバン型）でのエネルギー
er = 78.3
Ps = 3.34e28 * p0


def L_(x):
    return x / 3 - x**3 / 45 if x < 1e-3 else 1 / np.tanh(x) - 1 / x


def D_of_E(E):
    return EPS0 * E + Ps * L_(3 * EPS0 * (er - 1) * E / Ps)


def E_of_D(D):
    return brentq(lambda E: D_of_E(E) - D, 0, D / EPS0 + 1, xtol=1e-6)


def dW(a, D_of_E=D_of_E, E_of_D=E_of_D):
    """飽和模型と真空のエネルギーの差（kT）。u=1/r で積分する"""
    def w(u):
        if u == 0:
            return 0.0
        D = QE * u**2 / (4 * PI)
        Ev = E_of_D(D)
        # ∫0^D E dD = E D - ∫0^E D(E) dE
        integ = quad(D_of_E, 0, Ev, limit=200)[0]
        return (Ev * D - integ - D**2 / (2 * EPS0)) * 4 * PI / u**4
    return quad(w, 0, 1 / a, limit=200)[0] / (KB * T)


res = []
for a in (0.1e-9, 0.2e-9, 0.3e-9):
    sat, lin = dW(a), -(lB0 / (2 * a)) * (1 - 1 / er)
    res.append((a * 1e9, round(sat, 1), round(lin, 1)))
    assert abs(sat) < abs(lin)
print("D1 (a[nm], saturating, Born):", res)


# D1 の感度：n p0 の倍率と、電子のずれ（比誘電率 ni 分）を変える
def dW_var(a, fac=1.0, ni=1.0):
    Pv = fac * Ps
    DE = lambda E: EPS0 * ni * E + Pv * L_(3 * EPS0 * (er - ni) * E / Pv)
    ED = lambda D: brentq(lambda E: DE(E) - D, 0, D / EPS0 + 1, xtol=1e-6)
    return dW(a, DE, ED)


near(dW_var(1e-10, 0.5), -166, 0.6, "D1 half")
near(dW_var(1e-10, 2.0), -249, 0.6, "D1 double")
near(dW_var(1e-10, 1.0, 1.78), -239, 0.6, "D1 electronic")
for a, val in ((0.1e-9, 39), (0.2e-9, 15), (0.3e-9, 8)):
    b2 = a + 0.28e-9
    two = -(lB0 / 2) * ((1 / a - 1 / b2) * (1 - 1 / 5) + (1 / b2) * (1 - 1 / er))
    near(two - born(er) * 0.1e-9 / a, val, 0.6, "D1 two layers")

# 4.1 の反例：誘電体の殻の空洞の場。式を使わない差分（r=60 で一様場）と比べる
from scipy.linalg import solve_banded

h_, a_s, b_s, es = 0.01, 1.0, 2.0, 5.0
M_ = 6000
faces = h_ * (np.arange(M_) + 0.5)
ef = np.where((faces > a_s) & (faces < b_s), es, 1.0)
kk = ef * faces**2 / h_
ab_ = np.zeros((3, M_ - 1))
ab_[0, 1:] = kk[1:-1]
ab_[1] = -(kk[:-1] + kk[1:]) - (ef[:-1] + ef[1:]) * h_
ab_[2, :-1] = kk[1:-1]
rhs_ = np.zeros(M_ - 1)
rhs_[-1] = -kk[-1] * (-h_ * M_)
f_ = solve_banded((1, 1), ab_, rhs_)
Acav = 9 * es / ((2 * es + 1) * (es + 2) - 2 * (es - 1) ** 2 * a_s**3 / b_s**3)
close(-f_[0] / h_, Acav, 1e-3, "dielectric shell cavity")

# 4.5 の反例：分極が飽和する物質の仕事と DE/2（eps0=1）
chi_, Es_, Eb = 3.0, 2.0, 5.0
D_s = lambda E: E + chi_ * min(E, Es_)
work = Eb * D_s(Eb) - quad(D_s, 0, Eb, points=[Es_])[0]
close(work, 0.5 * Eb**2 + 0.5 * chi_ * Es_**2, 1e-9, "saturation work")
close(0.5 * D_s(Eb) * Eb - work, 0.5 * chi_ * Es_ * (Eb - Es_), 1e-9, "saturation diff")
print("checks:", n_checks, "OK")
