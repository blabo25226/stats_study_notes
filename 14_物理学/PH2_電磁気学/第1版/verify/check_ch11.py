"""第11章の検算。本文と解答の恒等式・数値・反例を、記号計算と別の方法（数値積分、差分、線形方程式）で確かめる。不一致なら非0で終わる。"""
import numpy as np
import sympy as sp
from scipy.integrate import quad
from scipy.special import ellipk

from fig_ch11 import R as CR, HL, MU0, cylinder_B, loop_B, eps_debye, eps_lorentz

PI = np.pi
rng = np.random.default_rng(11)


def close(a, b, tol=1e-6, what=""):
    a, b = np.asarray(a, float), np.asarray(b, float)
    err = np.max(np.abs(a - b))
    assert err <= tol * max(1.0, np.max(np.abs(b))), (what, a, b, err)


# ---------- 球の体積・表面の求積（半径1） ----------
def ball_quad(nr=24, nt=24, nph=48):
    t, w = np.polynomial.legendre.leggauss(nr)
    r, wr = (t + 1) / 2, w / 2
    c, wc = np.polynomial.legendre.leggauss(nt)
    ph = 2 * PI * np.arange(nph) / nph
    Rr, C, Ph = np.meshgrid(r, c, ph, indexing="ij")
    S = np.sqrt(1 - C ** 2)
    pts = np.stack([Rr * S * np.cos(Ph), Rr * S * np.sin(Ph), Rr * C], -1).reshape(-1, 3)
    vw = (wr[:, None, None] * r[:, None, None] ** 2 * wc[None, :, None] * np.ones((1, 1, nph)) * 2 * PI / nph).ravel()
    C2, Ph2 = np.meshgrid(c, ph, indexing="ij")
    S2 = np.sqrt(1 - C2 ** 2)
    n = np.stack([S2 * np.cos(Ph2), S2 * np.sin(Ph2), C2], -1).reshape(-1, 3)
    sw = (wc[:, None] * np.ones((1, nph)) * 2 * PI / nph).ravel()
    return pts, vw, n, sw


pts, vw, ns, sw = ball_quad()
Mf = lambda p: np.stack([p[:, 1] * p[:, 2], p[:, 0] ** 2, p[:, 2] * p[:, 0] + 1], -1)
curlM = lambda p: np.stack([0 * p[:, 0], p[:, 1] - p[:, 2], 2 * p[:, 0] - p[:, 2]], -1)
x, y, z = sp.symbols("x y z")
Ms_ = [y * z, x ** 2, z * x + 1]
cur = [sp.diff(Ms_[2], y) - sp.diff(Ms_[1], z), sp.diff(Ms_[0], z) - sp.diff(Ms_[2], x), sp.diff(Ms_[1], x) - sp.diff(Ms_[0], y)]
assert [sp.expand(c) for c in cur] == [0, y - z, 2 * x - z]

# 定理11(a)：双極子の積分 = 束縛電流の積分（外の点）
for r0 in ([1.8, 0.3, -0.5], [-0.2, 2.1, 1.0]):
    d = np.array(r0) - pts
    lhs = (np.cross(Mf(pts), d) / np.linalg.norm(d, axis=1)[:, None] ** 3 * vw[:, None]).sum(0)
    dsurf = np.array(r0) - ns
    rhs = (curlM(pts) / np.linalg.norm(d, axis=1)[:, None] * vw[:, None]).sum(0) + (
        np.cross(Mf(ns), ns) / np.linalg.norm(dsurf, axis=1)[:, None] * sw[:, None]).sum(0)
    close(lhs, rhs, 1e-7, "bound current A")
# (c) 磁気モーメント
mom = 0.5 * (np.cross(pts, curlM(pts)) * vw[:, None]).sum(0) + 0.5 * (np.cross(ns, np.cross(Mf(ns), ns)) * sw[:, None]).sum(0)
close(mom, (Mf(pts) * vw[:, None]).sum(0), 1e-10, "moment")
# (b) 断面 z=0.3 を通る全量
z0 = 0.3
a = np.sqrt(1 - z0 ** 2)
t, w = np.polynomial.legendre.leggauss(40)
rr, wr = a * (t + 1) / 2, a * w / 2
ph = 2 * PI * np.arange(64) / 64
RR, PH = np.meshgrid(rr, ph, indexing="ij")
disk = np.stack([RR * np.cos(PH), RR * np.sin(PH), np.full_like(RR, z0)], -1).reshape(-1, 3)
vol_part = (curlM(disk)[:, 2] * (wr[:, None] * rr[:, None] * np.ones((1, 64)) * 2 * PI / 64).ravel()).sum()
circ = np.stack([a * np.cos(ph), a * np.sin(ph), np.full_like(ph, z0)], -1)
tang = np.stack([-np.sin(ph), np.cos(ph), 0 * ph], -1)
nout = circ / 1.0
nu = np.cross(nout, tang)
assert np.all(nu[:, 2] > 0)
surf_part = (np.einsum("ij,ij->i", np.cross(Mf(circ), nout), nu)).sum() * a * 2 * PI / 64
close(vol_part + surf_part, 0, 1e-10, "cross section")
assert abs(vol_part) > 0.1          # 打ち消しが自明でないこと

# 定理11.split：B = mu0(H + M)。外の点と中の点（非一様な M）。
# B は束縛電流（定理11(a) の形）のビオ・サバール、H は磁荷 -div M = -x と M.n の積分。
# 中の点では、その点を原点にした球座標で体積積分し、特異性を消す。
assert sp.expand(sum(sp.diff(Ms_[i], v) for i, v in enumerate((x, y, z)))) == x
gc, gw = np.polynomial.legendre.leggauss(60)
gph = 2 * PI * np.arange(120) / 120
CC, PP = np.meshgrid(gc, gph, indexing="ij")
om_ = np.stack([np.sqrt(1 - CC ** 2) * np.cos(PP), np.sqrt(1 - CC ** 2) * np.sin(PP), CC], -1).reshape(-1, 3)
om_w = (gw[:, None] * np.ones((1, 120)) * 2 * PI / 120).ravel()
sn, sww = np.polynomial.legendre.leggauss(30)
for r0 in ([1.8, 0.3, -0.5], [0.4, 0.2, -0.3], [-0.1, 0.5, 0.2]):
    r0 = np.array(r0)
    n_ = om_                                   # 単位球面の点と重み
    d = r0 - n_
    s3 = np.linalg.norm(d, axis=1)[:, None] ** 3
    Bs = (np.cross(np.cross(Mf(n_), n_), d) / s3 * om_w[:, None]).sum(0)
    Hs = ((Mf(n_) * n_).sum(1)[:, None] * d / s3 * om_w[:, None]).sum(0)
    if np.linalg.norm(r0) < 1:
        b_ = om_ @ r0
        L_ = -b_ + np.sqrt(b_ ** 2 + 1 - r0 @ r0)          # 方向ごとの球面までの距離
        S_ = L_[:, None] * (sn + 1) / 2
        WW = om_w[:, None] * L_[:, None] * sww / 2            # d^3r' = s^2 ds dOmega、d/s^3 = -om/s^2
        P = (r0 + S_[..., None] * om_[:, None, :]).reshape(-1, 3)
        dirw = (-om_[:, None, :] * WW[..., None]).reshape(-1, 3)
    else:
        dd = r0 - pts
        P = pts
        dirw = dd / np.linalg.norm(dd, axis=1)[:, None] ** 3 * vw[:, None]
    Bv = np.cross(curlM(P), dirw).sum(0)
    Hv = ((-P[:, 0])[:, None] * dirw).sum(0)
    B_ = (Bs + Bv) / (4 * PI)
    H_ = (Hs + Hv) / (4 * PI)
    Min = Mf(r0[None, :])[0] if np.linalg.norm(r0) < 1 else 0 * r0
    close(B_, H_ + Min, 1e-6, f"B=H+M {r0}")

# 一様に磁化した球：面電流のビオ・サバール積分 = 2/3 M、磁荷の H = -M/3
M0 = np.array([0, 0, 1.0])
for r0 in ([0.1, 0.2, -0.3], [0.0, 0.0, 0.0]):
    d = np.array(r0) - ns
    s = np.linalg.norm(d, axis=1)
    K = np.cross(M0, ns)
    B = (np.cross(K, d) / s[:, None] ** 3 * sw[:, None]).sum(0) / (4 * PI)
    H = ((ns @ M0) / s ** 3 * sw) @ d / (4 * PI)
    close(B, 2 / 3 * M0, 1e-6, "ball B")
    close(H, -M0 / 3, 1e-6, "ball H")
# 外は双極子
r0 = np.array([0.5, -0.7, 2.0])
d = r0 - ns
s = np.linalg.norm(d, axis=1)
B = (np.cross(np.cross(M0, ns), d) / s[:, None] ** 3 * sw[:, None]).sum(0) / (4 * PI)
m = 4 * PI / 3 * M0
rh = r0 / np.linalg.norm(r0)
close(B, (3 * (m @ rh) * rh - m) / (4 * PI * np.linalg.norm(r0) ** 3), 1e-8, "ball dipole")


# 有限の円柱：円電流の B と、円板の磁荷の H + M が一致（別の方法）
def disc_H(zz, rho, zd, sig, n=200):
    t, w = np.polynomial.legendre.leggauss(n)
    r, wr = CR * (t + 1) / 2, CR * w / 2
    ph = 2 * PI * np.arange(400) / 400
    RR, PH = np.meshgrid(r, ph, indexing="ij")
    dx = rho - RR * np.cos(PH)
    dy = -RR * np.sin(PH)
    dz = zz - zd
    s3 = (dx ** 2 + dy ** 2 + dz ** 2) ** 1.5
    W = (wr * r)[:, None] * 2 * PI / 400
    return sig * np.array([(dz / s3 * W).sum(), (dx / s3 * W).sum()]) / (4 * PI)


for zz, rho in [(0.3, 0.4), (2.8, 0.5), (0.5, 1.8), (-1.0, 0.2)]:
    Bz, Br = cylinder_B(zz, rho, 400)
    H = disc_H(zz, rho, HL, 1.0) + disc_H(zz, rho, -HL, -1.0)
    inside = abs(zz) < HL and rho < CR
    close([float(Bz), float(Br)], [H[0] + (1.0 if inside else 0.0), H[1]], 1e-6, f"cylinder {zz},{rho}")
close(float(cylinder_B(0.0, 0.0, 400)[0]), HL / np.hypot(HL, CR), 1e-8, "center")

# 球の殻と円筒の殻の遮蔽：境界条件の連立方程式を数値で解く
for mu, q in [(1000, 0.9), (5.0, 0.5), (0.3, 0.7), (1.0, 0.4)]:
    a_, b_, H0 = q, 1.0, 1.0
    # 未知数 A,B,C,F
    Mat = np.array([[a_, -a_, -a_ ** -2, 0], [1, -mu, 2 * mu * a_ ** -3, 0],
                    [0, b_, b_ ** -2, -b_ ** -2], [0, mu, -2 * mu * b_ ** -3, 2 * b_ ** -3]])
    A, Bc, C, F = np.linalg.solve(Mat, [0, 0, -H0 * b_, -H0])
    f = 9 * mu / ((2 * mu + 1) * (mu + 2) - 2 * q ** 3 * (mu - 1) ** 2)
    close(-A, f, 1e-9, "shell")
    Mat2 = np.array([[a_, -a_, -1 / a_, 0], [1, -mu, mu / a_ ** 2, 0],
                     [0, b_, 1 / b_, -1 / b_], [0, mu, -mu / b_ ** 2, 1 / b_ ** 2]])
    A2 = np.linalg.solve(Mat2, [0, 0, -H0 * b_, -H0])[0]
    close(-A2, 4 * mu / ((mu + 1) ** 2 - q ** 2 * (mu - 1) ** 2), 1e-9, "cylinder shell")
shell = 9000 / (2001 * 1002 - 2 * 0.729 * 999 ** 2)
assert abs(shell - 0.0164) < 5e-5 and abs(1 / shell - 61) < 0.5
close(4000 / (1001 ** 2 - 0.81 * 999 ** 2), 0.0207, 1e-4, "cyl number")

# 小さな球への力：面の束縛電流にかかる力の和と、3V/(2 mu0) alpha grad|B|^2（線形な場の中の一様磁化球）
m0 = np.array([0.2, -0.1, 0.5])
G = np.array([[0.3, 0.2, -0.1], [0.2, -0.5, 0.4], [-0.1, 0.4, 0.2]])   # 対称・トレース0：div=0, curl=0
B0 = np.array([0.1, 0.3, 1.0])
eps = 1e-3
Be = B0 + (eps * ns) @ G.T
K = np.cross(m0, ns)
force = (np.cross(K, Be) * sw[:, None]).sum(0) * eps ** 2
mvec = m0 * 4 * PI / 3 * eps ** 3
close(force / eps ** 3, (G @ mvec) / eps ** 3, 1e-9, "force")     # grad(m.B) = G^T m
# |B|^2 の劣調和性
Bx, By, Bz_ = [sum(sp.Float(G[i, j]) * v for j, v in enumerate((x, y, z))) + sp.Float(B0[i]) for i in range(3)]
lap = sum(sp.diff(Bx ** 2 + By ** 2 + Bz_ ** 2, v, 2) for v in (x, y, z))
close(float(lap), 2 * (G ** 2).sum(), 1e-10, "laplacian")

# 物質中のポインティングの恒等式
t = sp.symbols("t")
X = (x, y, z)
curl = lambda F: [sp.diff(F[2], y) - sp.diff(F[1], z), sp.diff(F[0], z) - sp.diff(F[2], x), sp.diff(F[1], x) - sp.diff(F[0], y)]
E = [sp.sin(x * y + t), z * t, sp.cos(z - x)]
Hh = [x * z, sp.sin(y - t), y * x * t]
cross = [E[1] * Hh[2] - E[2] * Hh[1], E[2] * Hh[0] - E[0] * Hh[2], E[0] * Hh[1] - E[1] * Hh[0]]
lhs = sum(sp.diff(cross[i], X[i]) for i in range(3))
rhs = sum(Hh[i] * curl(E)[i] - E[i] * curl(Hh)[i] for i in range(3))
assert sp.simplify(lhs - rhs) == 0

# 履歴の模型の面積 = 4 mu0 Ms Hc
Msat, Hc, hh = 1.0e6, 100.0, 100.0
area = quad(lambda H: loop_B(H, Hc, Msat, hh, False) - loop_B(H, Hc, Msat, hh, True), -5000, 5000, limit=200, points=[-100, 100])[0]
close(area, 4 * MU0 * Msat * Hc, 1e-8, "loop area")
assert abs(area - 503) < 2 and abs(area * 50 - 2.5e4) < 3e2
assert np.all(loop_B(np.array([0.0]), Hc, Msat, hh, True) < 0) and np.all(loop_B(np.array([0.0]), Hc, Msat, hh, False) > 0)

# キュリー：ランジュバン関数
for xx in (0.01, 0.1):
    num = quad(lambda u: u * np.exp(xx * u), -1, 1)[0] / quad(lambda u: np.exp(xx * u), -1, 1)[0]
    close(num, 1 / np.tanh(xx) - 1 / xx, 1e-10)
    close(num, xx / 3, xx ** 2)

# ゆっくり変わる電場の近似：デバイの核で誤差の上界
Delta, tau, w0 = 3.0, 0.2, 1.0
c0, c1, c2 = Delta, Delta * tau, 2 * Delta * tau ** 2
for tt in (0.3, 1.7, 4.0):
    P = quad(lambda s: Delta / tau * np.exp(-s / tau) * np.sin(w0 * (tt - s)), 0, 40 * tau, limit=200)[0]
    assert abs(P - c0 * np.sin(w0 * tt) + c1 * w0 * np.cos(w0 * tt)) <= w0 ** 2 * c2 / 2 + 1e-10

# 模型の核の変換を数値積分で
def ft(kernel, om, T):
    re = quad(lambda s: kernel(s) * np.cos(om * s), 0, T, limit=2000)[0]
    im = quad(lambda s: kernel(s) * np.sin(om * s), 0, T, limit=2000)[0]
    return complex(re, im)


wj, gj = 2.0, 0.3
wd = np.sqrt(wj ** 2 - gj ** 2 / 4)
for om in (0.5, 2.0, 3.3):
    v = ft(lambda s: np.exp(-gj * s / 2) * np.sin(wd * s) / wd, om, 250)
    close([v.real, v.imag], [(1 / (wj ** 2 - om ** 2 - 1j * gj * om)).real, (1 / (wj ** 2 - om ** 2 - 1j * gj * om)).imag], 1e-8, "lorentz")
    v = ft(lambda s: Delta / tau * np.exp(-s / tau), om, 10)
    close([v.real, v.imag], [(Delta / (1 - 1j * om * tau)).real, (Delta / (1 - 1j * om * tau)).imag], 1e-8, "debye")
# ドルーデ：chi_r の変換と eps の式（eps0=1, ne^2/m = wp2）
wp2, g = 4.0, 0.7
sig0 = wp2 / g
for om in (0.3, 1.0, 5.0):
    chir = ft(lambda s: -wp2 * np.exp(-g * s) / g, om, 80)
    eps_full = 1 + 1j * sig0 / om + chir
    target = 1 - wp2 / (om ** 2 + 1j * g * om)
    close([eps_full.real, eps_full.imag], [target.real, target.imag], 1e-8, "drude")
    assert target.imag > 0
# 第2の関係式（余分な項）を主値積分で
def pv_h(f, om):
    # PV int_R f(u)/(u-om) du  (f 偶関数) = 2 om int_0^inf (f(u)-f(om))/(u^2-om^2) du
    return 2 * om * quad(lambda u: (f(u) - f(om)) / (u * u - om * om) if abs(u - om) > 1e-9 else 0.0, 0, np.inf, limit=500)[0]


for om in (0.4, 1.3):
    U = lambda u: -wp2 / (u * u + g * g)
    Im = sig0 / om - pv_h(U, om) / PI
    close(Im, wp2 * g / (om * (om ** 2 + g ** 2)), 1e-6, "conductor KK")
# 総和則
for gg in (0.3, 2.0):
    close(quad(lambda u: wp2 * gg / (u * u + gg * gg), 0, np.inf)[0], PI * wp2 / 2, 1e-8, "sum rule")
assert abs(quad(lambda u: u * u * 0.2 / (1 + (u * 0.2) ** 2), 0, 1e4, limit=500)[0]) > 4e4   # デバイは発散する
# 能動的な反例：chi''(Omega)<0、主値の関係は保つ
a_, ga, Om = 1.0, 0.3, 2.0
kern = lambda s: -a_ * np.exp(-ga * s) * np.sin(Om * s)
assert ft(kern, Om, 80).imag < 0
chiact = lambda u: -a_ * Om / ((ga - 1j * u) ** 2 + Om ** 2)
v = ft(kern, 1.3, 80)
close([v.real, v.imag], [chiact(1.3).real, chiact(1.3).imag], 1e-8, "active")
# 吸収の平均
om, E0, chi = 1.7, 0.8, 0.4 + 0.9j
tt = np.linspace(0, 2 * PI / om, 4001)[:-1]
Et = E0 * np.cos(om * tt)
dPdt = np.real(-1j * om * chi * E0 * np.exp(-1j * om * tt))
close(np.mean(Et * dPdt), om / 2 * chi.imag * E0 ** 2, 1e-10, "absorption")

# 解答の数値
eps0, e, me = 8.854e-12, 1.602e-19, 9.109e-31
wp = np.sqrt(8.5e28 * e ** 2 / (eps0 * me))
assert abs(wp - 1.64e16) < 1e14
assert abs(8.5e28 * e ** 2 / (me * 5.96e7) - 4.0e13) < 5e11
assert abs(1 / (2 * PI * 8.0e-12) - 2.0e10) < 2e8
w_ = 2 * PI * 2.45e9
e_ = eps_debye(2.45e9)
assert abs(w_ * 8e-12 - 0.12) < 0.005 and abs(e_.imag - 8.9) < 0.2
assert abs(0.5 * w_ * eps0 * e_.imag * 1e6 / 6e5 - 1) < 0.05
close(eps_debye(1 / (2 * PI * 8e-12)).real, 41.5, 1e-9)
close(eps_debye(1 / (2 * PI * 8e-12)).imag, 36.5, 1e-9)
el = eps_lorentz(np.array([0.95, 1.05]))
assert el.real[0] > 1 and el.real[1] < 1 and el.imag.min() > 0
V = 1e-3 / 7870
assert abs(3 * V / (2 * 4e-7 * PI) * 2 - 0.30) < 0.01
assert abs(V * 2.2e-5 / (4e-7 * PI) - 2.2e-6) < 1e-7 and 5e-4 < V * 2.2e-5 / (4e-7 * PI) / (2700 * V * 9.8) < 2e-3
close(1.26e-6 * 1e6 / np.sqrt(2), 0.89, 2e-3, "A1")
close(1.26e-6 * 501 * 2000, 1.26, 3e-3, "A2")
Bg = 1.26e-6 * 500 / (1e-3 + 0.299 / 2000)
close(Bg, 0.55, 5e-3, "B2")
assert abs(Bg / (1.26e-6 * 500 / 0.30) - 260) < 5 and abs(Bg / 1.26e-6 / 1e5 - 4.3) < 0.1 and abs(Bg / 1.26e-6 / 2000 - 218) < 5
assert abs(np.degrees(np.arctan(57.3 / 1000)) - 3.3) < 0.05
close(np.tan(np.radians(89)), 57.29, 1e-3)
# C2 の球の値：内と外のエネルギー
R_, M_ = 1.3, 2.0
Vb = 4 * PI * R_ ** 3 / 3
inner = 0.5 * (M_ / 3) ** 2 * Vb
mm = M_ * Vb
outer = 0.5 * quad(lambda r: (mm / (4 * PI)) ** 2 * 8 * PI / r ** 4, R_, np.inf)[0]   # int |H|^2 dOmega r^2 = 8 pi m^2/(4pi)^2 r^-4
close(inner + outer, M_ ** 2 * Vb / 6, 1e-8, "C2")
close(outer, M_ ** 2 * Vb / 9, 1e-8)

# 線形な小球のエネルギー：W-W0 = mu0 V(-M He + M^2/6 + M^2/(2 chi)) の最小化（11.3 節の収支）
M_s, He_s, chi_s, V_s, mu0_s = sp.symbols("M He chi V mu0", positive=True)
W_ = mu0_s * V_s * (-M_s * He_s + M_s ** 2 / 6 + M_s ** 2 / (2 * chi_s))
Mstar = sp.solve(sp.diff(W_, M_s), M_s)[0]
assert sp.simplify(Mstar - 3 * chi_s * He_s / (chi_s + 3)) == 0
assert sp.simplify(W_.subs(M_s, Mstar) + mu0_s * V_s * Mstar * He_s / 2) == 0
assert sp.simplify(W_.subs(M_s, Mstar) + sp.Rational(3, 2) * V_s * chi_s / (chi_s + 3) * mu0_s * He_s ** 2) == 0

# -dH/dB = q/2 r x v（A = B x r/2）
Bv_ = sp.Matrix(sp.symbols("b1:4"))
pv_ = sp.Matrix(sp.symbols("p1:4"))
rv_ = sp.Matrix([x, y, z])
q_, m_ = sp.symbols("q m", positive=True)
vv_ = (pv_ - q_ * Bv_.cross(rv_) / 2) / m_
Hb = m_ * vv_.dot(vv_) / 2
assert sp.simplify(sp.Matrix([-sp.diff(Hb, b) for b in Bv_]) - q_ / 2 * rv_.cross(vv_)) == sp.zeros(3, 1)

# 数値実験(B)の行列：本文の式と同じ。等方なばねでは温度が違っても <L>=0
from scipy.linalg import solve_continuous_lyapunov
for kx_, ky_, Tx_, Ty_, val in [(1, 2, 1, 3, -0.47), (1, 2, 1, 1, 0.0), (1.5, 1.5, 1, 3, 0.0)]:
    Am = np.array([[0, 0, 1, 0], [0, 0, 0, 1], [-kx_, 0, -0.5, 1], [0, -ky_, -1, -0.5]], float)
    Sg = solve_continuous_lyapunov(Am, -np.diag([0, 0, Tx_, Ty_]))
    assert abs(Sg[0, 3] - Sg[1, 2] - val) < 5e-3, (kx_, ky_, Tx_, Ty_, Sg[0, 3] - Sg[1, 2])

# プライザッハの面積：素子1個は 2(a-b)、一様な密度 p0 で 8 p0 Hm^3/3
h_ = 0.7
close(2 * quad(lambda d_: (2 * h_ - d_) * d_, 0, 2 * h_)[0], 8 * h_ ** 3 / 3, 1e-10, "preisach")
assert abs(2700 * V * 9.8 - 3.4e-3) < 1e-4          # 同じ体積のアルミニウムの重さ
assert abs(1001 ** 2 - 0.81 * 999 ** 2 - 193620) < 0.5 and abs(6e5 / 4.2e6 - 0.14) < 0.005

print("check_ch11: all assertions passed")
