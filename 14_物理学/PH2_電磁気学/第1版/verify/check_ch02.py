"""PH2 第2章の検算。本文と解答の式を、直接の数値積分・差分・総当たりなど別の方法で確かめる。

単位は特に断らない限り k_e = 1/(4 pi eps0) = 1（このとき eps0 = 1/(4 pi)）。不一致は assert で非0終了。
"""
import numpy as np
from scipy.integrate import quad, dblquad, solve_ivp

PI = np.pi
n_checks = 0


def close(a, b, tol=1e-7, rel=True, label=""):
    global n_checks
    n_checks += 1
    scale = max(abs(b), 1e-300) if rel else 1.0
    assert abs(a - b) <= tol * scale, (label, a, b)


def gl(n, a, b):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (b - a) * x + 0.5 * (b + a), 0.5 * (b - a) * w


# 1. 電荷の中でも収束し E = -grad phi（定理 conv）。一様な球 a=1, rho0=1 を、場の点を中心とする球座標で積分
def ball_field(x, n=200):
    """点 x=(0,0,z) の phi と E_z。u=cos(theta) は場の点まわり、s は球の境界まで。"""
    u, wu = gl(n, -1, 1)
    smax = -x * u + np.sqrt(1 - x * x * (1 - u * u))
    # int rho/s s^2 ds = smax^2/2, int rho (-s_hat)/s^2 s^2 ds = -smax s_hat
    phi = 2 * PI * np.sum(wu * smax**2 / 2)
    Ez = 2 * PI * np.sum(wu * (-u) * smax)
    return phi, Ez


for z in (0.0, 0.3, 0.8):
    phi, Ez = ball_field(z)
    Q = 4 * PI / 3
    close(phi, Q * (3 - z * z) / 2, 1e-9, label="ball phi inside")
    close(Ez, Q * z, 1e-9, rel=False, label="ball E inside")
    h = 1e-4
    if z > 0:
        close(-(ball_field(z + h)[0] - ball_field(z - h)[0]) / (2 * h), Ez, 1e-6, label="E=-grad phi")
# 外側は表面の形で積分（半径方向に積分）
def shell_avg_inv(a, d):
    return quad(lambda u: 0.5 / np.sqrt(a * a + d * d - 2 * a * d * u), -1, 1, limit=200)[0]


for a, d in ((1.0, 2.5), (1.0, 0.4)):
    close(shell_avg_inv(a, d), 1 / max(a, d), 1e-8, label="sphere average (C2)")
# 球対称で密度が変わる場合の定理: E = Q(r)/r^2
rho = lambda s: (1 - s * s) ** 2


def radial_E_direct(d):
    # phi(d) = int_0^1 4 pi s^2 rho(s) / max(d,s) ds  （球面平均の式）
    f = lambda x: quad(lambda s: 4 * PI * s * s * rho(s) / max(x, s), 0, 1, points=[x] if x < 1 else None)[0]
    h = 1e-4
    return -(f(d + h) - f(d - h)) / (2 * h)


Qr = lambda r: quad(lambda s: 4 * PI * s * s * rho(s), 0, min(r, 1))[0]
for d in (0.4, 0.9, 1.7):
    close(radial_E_direct(d), Qr(d) / d**2, 1e-6, label="spherical")


# 2. 流束（点電荷）。立方体 [-1,1]^3 を dblquad で
def flux_cube(r0):
    tot = 0.0
    for ax in range(3):
        for sg in (-1, 1):
            def f(v, u, ax=ax, sg=sg):
                p = np.zeros(3)
                p[ax] = sg
                p[(ax + 1) % 3] = u
                p[(ax + 2) % 3] = v
                d = p - r0
                return d[ax] * sg / np.dot(d, d) ** 1.5
            tot += dblquad(f, -1, 1, -1, 1, epsabs=1e-10, epsrel=1e-10)[0]
    return tot


close(flux_cube(np.array([0.3, 0.2, 0.1])), 4 * PI, 1e-7, label="inside")
close(flux_cube(np.array([1.5, 0.2, 0.1])), 0.0, 1e-7, rel=False, label="outside")
# 面の中央に電荷: 他の5面の和は 2 pi、その面は 0
def face(ax, sg, r0):
    def f(v, u):
        p = np.zeros(3)
        p[ax] = sg
        p[(ax + 1) % 3] = u
        p[(ax + 2) % 3] = v
        d = p - r0
        return d[ax] * sg / np.dot(d, d) ** 1.5
    return dblquad(f, -1, 1, -1, 1, epsabs=1e-10, epsrel=1e-10)[0]


r0 = np.array([1.0, 0.0, 0.0])
others = sum(face(a, s, r0) for a in range(3) for s in (-1, 1) if not (a == 0 and s == 1))
close(others, 2 * PI, 1e-7, label="charge on face")
# 中心の電荷の1面 = 4pi/6
close(face(2, 1, np.zeros(3)), 4 * PI / 6, 1e-8, label="one face")

# 3. 有限の棒
L = 1.3
lam = 1.0


def rod_E(s, z):
    Es = quad(lambda zp: lam * s / (s * s + (z - zp) ** 2) ** 1.5, -L, L, epsabs=1e-13)[0]
    Ez = quad(lambda zp: lam * (z - zp) / (s * s + (z - zp) ** 2) ** 1.5, -L, L, epsabs=1e-13)[0]
    return Es, Ez


for s, z in ((0.4, 0.0), (0.7, 0.9), (2.0, 1.8)):
    um, up = L - z, L + z
    Es = lam / s * (um / np.hypot(s, um) + up / np.hypot(s, up))
    Ez = lam * (1 / np.hypot(s, um) - 1 / np.hypot(s, up))
    a, b = rod_E(s, z)
    close(a, Es, 1e-9, label="Es")
    close(b, Ez, 1e-9, rel=False, label="Ez")
    close(rod_E(s, 0.0)[0], 2 * lam / s * L / np.hypot(s, L), 1e-9, label="rod mid")
for s, h in ((0.5, 0.6), (2.0, 1.0)):
    side = 2 * PI * s * quad(lambda z: rod_E(s, z)[0], -h, h, epsabs=1e-12)[0]
    cap = quad(lambda sp: 2 * PI * sp * rod_E(sp, h)[1], 0, s, epsabs=1e-12)[0]
    cap2 = quad(lambda sp: -2 * PI * sp * rod_E(sp, -h)[1], 0, s, epsabs=1e-12)[0]
    close(side + cap + cap2, 4 * PI * lam * 2 * h, 1e-8, label="rod Gauss")
    close(side, 4 * PI * lam * (np.hypot(s, L + h) - np.hypot(s, L - h)), 1e-8, label="side formula")

# 4. 円板: 中心を足元に取ると sigma/(2 eps0) (=2 pi sigma)、ずれた中心では水平成分が残る
sig = 1.0


def disk_field(R, cx, d, n=600):
    """円板（中心(cx,0)、半径R）の点(0,0,d)の場。足元まわりの極座標で解析的に s 積分。"""
    th = (np.arange(n) + 0.5) * 2 * PI / n
    smax = cx * np.cos(th) + np.sqrt(R * R - (cx * np.sin(th)) ** 2)
    q = np.sqrt(smax**2 + d * d)
    Ez = sig * d * np.sum(1 / d - 1 / q) * 2 * PI / n
    # int s^2/(s^2+d^2)^{3/2} ds = asinh(s/d) - s/sqrt(s^2+d^2)
    I = np.arcsinh(smax / d) - smax / q
    Ex = -sig * np.sum(np.cos(th) * I) * 2 * PI / n
    return Ex, Ez


for R, d in ((5.0, 0.3), (50.0, 0.3)):
    Ex, Ez = disk_field(R, 0.0, d)
    close(Ez, 2 * PI * sig * (1 - d / np.hypot(R, d)), 1e-9, label="disk Ez")
    close(Ex, 0.0, 1e-9, rel=False, label="disk Ex")
vals = [disk_field(R, R / 2, 1.0)[0] for R in (1e2, 1e3, 1e4)]
eps0 = 1 / (4 * PI)
print("off-centre disk Ex*eps0/sigma:", [round(v * eps0 / sig, 4) for v in vals])
close(vals[-1], vals[-2], 1e-3, label="offset disk limit")
close(vals[-1] * eps0 / sig, -0.14, 0.02, label="offset disk about -0.14")
fixed = [disk_field(R, 0.7, 1.0)[0] for R in (1e2, 1e4)]
assert abs(fixed[1]) < 1e-3 * abs(vals[-1]) + abs(fixed[0]) / 50
n_checks += 1


# 5. Delta(1/r) : 台が原点を含む試験関数。球座標で int (1/r) Lap psi = -4 pi psi(0)
def bump_lap(r2):
    """psi = exp(-1/(1-|x-c|^2)), r2=|x-c|^2 の Laplacian（動径の式）"""
    t = 1 - r2
    if t <= 1e-12:
        return 0.0
    f = np.exp(-1 / t)
    # g(u)=exp(-1/(1-u)), u=r^2: Lap = 6 g'(u) + 4 u g''(u)
    g1 = -f / t**2
    g2 = f * (1 / t**4 - 2 / t**3)
    return 6 * g1 + 4 * r2 * g2


c = 0.35


def inner(r):
    return quad(lambda u: bump_lap(r * r - 2 * r * c * u + c * c), -1, 1, epsabs=1e-13, limit=200)[0]


val = quad(lambda r: 2 * PI * r * inner(r), 0, 1 + c, limit=400, epsabs=1e-12)[0]
close(val, -4 * PI * np.exp(-1 / (1 - c * c)), 1e-6, label="delta")

# 6. エネルギー。一般の球対称密度で (1/2) int rho phi = (eps0/2) int E^2
phi_r = lambda x: quad(lambda s: 4 * PI * s * s * rho(s) / max(x, s), 0, 1, points=[x] if 0 < x < 1 else None)[0]
W1 = 0.5 * quad(lambda r: 4 * PI * r * r * rho(r) * phi_r(r), 0, 1)[0]
W2 = eps0 / 2 * (quad(lambda r: 4 * PI * r * r * (Qr(r) / r**2) ** 2, 1e-9, 1)[0] + 4 * PI * Qr(1) ** 2 / 1)
close(W1, W2, 1e-6, label="energy")
# 一様な球 3 Q^2/(5R)
Q, R = 2.0, 1.7
Wa = 0.5 * quad(lambda r: 4 * PI * r * r * (3 * Q / (4 * PI * R**3)) * Q * (3 * R * R - r * r) / (2 * R**3), 0, R)[0]
Wb = eps0 / 2 * 4 * PI * (quad(lambda r: r * r * (Q * r / R**3) ** 2, 0, R)[0] + Q * Q / R)
close(Wa, 0.6 * Q * Q / R, label="self a")
close(Wb, 0.6 * Q * Q / R, label="self b")


# 2つの球の交差項: eps0 int E1.E2 を軸対称の2次元積分で
def ball_E(px, pz, cz, a, q):
    dx, dz = px, pz - cz
    r = np.hypot(dx, dz)
    f = q * np.where(r >= a, 1 / np.maximum(r, 1e-300) ** 3, 1 / a**3)
    return f * dx, f * dz


def cross(a, d=1.0, q1=1.0, q2=-0.5, n=140):
    # 中点まわりの極座標。内外の境界で区切って Gauss 積分
    tot = 0.0
    for center, other in ((0.0, d), (d, 0.0)):
        for lo, hi in ((0, a), (a, d / 2)):
            r, wr = gl(n, lo, hi)
            u, wu = gl(n, -1, 1)
            Rm, U = np.meshgrid(r, u, indexing="ij")
            W = np.outer(wr, wu) * 2 * PI * Rm**2
            px = Rm * np.sqrt(1 - U * U)
            pz = center + Rm * U
            e1 = ball_E(px, pz, 0.0, a, q1)
            e2 = ball_E(px, pz, d, a, q2)
            tot += np.sum(W * (e1[0] * e2[0] + e1[1] * e2[1]))
    # 2つの小球 (半径 d/2) の外側: 中点を中心とする球座標。小球の中を除く指示関数は角度の区間で分ける
    mid = d / 2

    def rad(r):
        # |p - c_i| >= d/2 の u=cos の範囲は |u| <= r/d（r<d のとき）
        lim = 1.0 if r >= d else r / d
        u, wu = gl(200, -lim, lim)
        px = r * np.sqrt(1 - u * u)
        pz = mid + r * u
        e1 = ball_E(px, pz, 0.0, a, q1)
        e2 = ball_E(px, pz, d, a, q2)
        return 2 * PI * r * r * np.sum(wu * (e1[0] * e2[0] + e1[1] * e2[1]))

    tot += quad(rad, 0, d, epsabs=1e-12, limit=200)[0]
    tot += quad(lambda t: rad(d / t) * d / t**2, 1e-9, 1, epsabs=1e-12, limit=200)[0]
    return eps0 * tot


for a in (0.3, 0.1, 0.02):
    close(cross(a), 1.0 * (-0.5) / 1.0, 2e-4, label=f"cross a={a}")

# 7. 双極子: 有限の d の力と (p.grad)E
def Eext(x):
    c = np.array([2.0, -1.0, 0.5])
    d = x - c
    return 3.0 * d / np.linalg.norm(d) ** 3


x0 = np.array([0.1, 0.2, -0.3])
p = np.array([0.4, -0.2, 0.9])


def fdJ(E, x, h=1e-5):
    J = np.zeros((3, 3))
    for j in range(3):
        e = np.zeros(3)
        e[j] = h
        J[:, j] = (E(x + e) - E(x - e)) / (2 * h)
    return J


J = fdJ(Eext, x0)
F1 = J @ p
for d in (1e-3, 1e-4):
    u = p / np.linalg.norm(p)
    q = np.linalg.norm(p) / d
    F = q * (Eext(x0 + u * d / 2) - Eext(x0 - u * d / 2))
    assert np.linalg.norm(F - F1) < 1e-4 * np.linalg.norm(F1) + 1e-9
    n_checks += 1
close(np.linalg.norm(J.T @ p - F1), 0.0, 1e-6, rel=False, label="curl free: grad(p.E)=(p.grad)E")
Er = lambda x: 2.0 * np.array([-x[1], x[0], 0])
ph = np.array([1.0, 0, 0])
Jr = fdJ(Er, x0)
close((Jr @ ph)[1], 2.0, 1e-8, label="(p.grad)E curl")
close((Jr.T @ ph)[1], -2.0, 1e-8, label="grad(pE) curl")
# 分極 p=alpha E の係数2
al = 0.7
F_dip = al * (J @ Eext(x0))
G = fdJ(Eext, x0).T @ Eext(x0) * al * 2  # alpha grad|E|^2
close(np.linalg.norm(G - 2 * F_dip), 0.0, 1e-6, rel=False, label="factor 2")
# 双極子の場: 差分
q, d = 1.0, 1e-4
pv = np.array([0.0, 0, q * d])
r = np.array([0.7, 0.4, 0.5])


def two_phi(x):
    return q / np.linalg.norm(x - pv / (2 * q)) - q / np.linalg.norm(x + pv / (2 * q))


rn = np.linalg.norm(r)
close(two_phi(r), pv @ r / rn**3, 1e-7, label="dipole phi")
Ed = -np.array([(two_phi(r + e) - two_phi(r - e)) / 2e-5 for e in np.eye(3) * 1e-5])
Eform = (3 * (pv @ r) * r / rn**2 - pv) / rn**3
close(np.linalg.norm(Ed - Eform) / np.linalg.norm(Eform), 0.0, 1e-5, rel=False, label="dipole E")
# B4: 作用反作用と角運動量
Qc = 1.3
pv = np.array([0.3, -0.5, 0.2])
r = np.array([1.1, 0.4, -0.7])
rn = np.linalg.norm(r)
rh = r / rn
Fp = fdJ(lambda x: Qc * x / np.linalg.norm(x) ** 3, r) @ pv
close(np.linalg.norm(Fp - Qc * (pv - 3 * (pv @ rh) * rh) / rn**3), 0.0, 1e-6, rel=False, label="B4 Fp")
FQ = Qc * (3 * (pv @ rh) * rh - pv) / rn**3
close(np.linalg.norm(FQ + Fp), 0.0, 1e-6, rel=False, label="B4 N3")
Np = np.cross(pv, Qc * r / rn**3)
close(np.linalg.norm(Np + np.cross(r, Fp)), 0.0, 1e-6, rel=False, label="B4 torque")

# 8. 薄い層: ランダムな非対称の電荷分布
rng = np.random.default_rng(1)
cs = rng.uniform(-1, 2, 5)
h = 0.3
rl = lambda z: np.polyval(cs, z / h)
e0 = eps0
E1 = 0.8
Ez = lambda z: E1 + quad(rl, 0, z)[0] / e0
f = quad(lambda z: rl(z) * Ez(z), 0, h)[0]
sg = quad(rl, 0, h)[0]
close(f, sg * (E1 + Ez(h)) / 2, 1e-8, label="layer")
close(sg, e0 * (Ez(h) - E1), 1e-8, label="layer sigma")

# 9. 一様な帯電雲の中の試験電荷は極小（U = |rho0| r^2/(6 eps0)）
rho0 = -1.0
for d in (0.1, 0.2):
    x = np.zeros(3)
    close(ball_field(d)[0] * rho0 - ball_field(0)[0] * rho0, abs(rho0) * d * d / (6 * eps0), 1e-6, label="cloud")

# 10. D1: 8面体の配置
src = np.vstack([np.eye(3), -np.eye(3)])


def phi8(x):
    return np.sum(1 / np.linalg.norm(src - x, axis=1))


for n in (np.array([1.0, 0, 0]), np.ones(3) / np.sqrt(3), np.array([1.0, 2, 3]) / np.sqrt(14)):
    r = 0.05
    close((phi8(r * n) - 6) / r**4, (35 * np.sum(n**4) - 21) / 4, 2e-2, label="quartic")


def escape(s0):
    def rhs(t, y):
        s, v = y
        x = s * np.ones(3) / np.sqrt(3)
        d = x - src
        F = np.sum(d / np.linalg.norm(d, axis=1)[:, None] ** 3, axis=0)
        return [v, F.sum() / np.sqrt(3)]

    ev = lambda t, y: y[0] - 0.3
    ev.terminal = True
    sol = solve_ivp(rhs, (0, 1e5), [s0, 0], events=ev, rtol=1e-10, atol=1e-12)
    return sol.t_events[0][0]


t1, t2 = escape(0.02), escape(0.01)
print("escape times", round(t1, 2), round(t2, 2), "ratio", round(t2 / t1, 3))
close(t2 / t1, 2.0, 0.05, label="time scaling")

# 11. 本文と解答の数値
ke, e, me, cl = 8.99e9, 1.602e-19, 9.109e-31, 2.998e8
close(ke * e * e / 5.29e-11**2, 8.2e-8, 1e-2, label="F hydrogen")
close(2 * ke * 1e-9 / 0.1, 180, 2e-3, label="rod line 0.1")
close(2 * ke * 1e-9 / 0.01, 1.80e3, 2e-3, label="rod line 0.01")
close(180 / np.sqrt(2), 127, 3e-3, label="rod real")
close(1798 * 0.1 / np.hypot(0.01, 0.1), 1.79e3, 3e-3, label="rod real2")
eps_SI = 8.854e-12
close(eps_SI * (3e6) ** 2 / 2, 40, 1e-2, label="40 Pa")
k9 = 9.0e9
C = 0.5 / k9
Qb = C * 3000
close(C, 5.6e-11, 1e-2, label="B5 C")
close(Qb, 1.7e-7, 3e-2, label="B5 Q")
close(Qb / 1.6e-19, 1.0e12, 5e-2, label="B5 N")
close(3000 / 0.5, 6.0e3, label="B5 E")
close(C * 9e6 / 2, 2.5e-4, 1e-2, label="B5 W")
close(k9 * 1.6e-19**2 / (9.1e-31 * 9e16), 2.8e-15, 1e-2, label="B3")
# A1, A2, A3
ys = np.linspace(1e-3, 5, 500001)
Ey = 2 * ys / (1 + ys**2) ** 1.5
close(ys[np.argmax(Ey)], 1 / np.sqrt(2), 1e-4, label="A1 y")
close(Ey.max(), 4 / (3 * np.sqrt(3)), 1e-8, label="A1 max")
Ex2 = lambda x: 4 * x / abs(x) ** 3 - (x - 1) / abs(x - 1) ** 3
Ph2 = lambda x: 4 / abs(x) - 1 / abs(x - 1)
close(Ex2(2), 0, 1e-12, rel=False)
close(Ph2(2), 1.0, label="A2 phi")
close(Ph2(0.8), 0, 1e-12, rel=False)
close(Ph2(4 / 3), 0, 1e-12, rel=False)
close(Ex2(0.8), 125 / 4, label="A2 E1")
close(Ex2(4 / 3), -27 / 4, label="A2 E2")
a_, b_ = 0.6, 1.4
Eshell = lambda r: 0 if r < a_ else 4 * PI * (min(r, b_) ** 3 - a_**3) / 3 / r**2
for r in (0.3, 0.9, 2.0):
    direct = quad(Eshell, r, 50, points=[a_, b_] if r < a_ else ([b_] if r < b_ else None), limit=200)[0] + 4 * PI * (b_**3 - a_**3) / 3 / 50
    if r >= b_:
        form = 4 * PI * (b_**3 - a_**3) / 3 / r
    elif r >= a_:
        form = (4 * PI / 6) * (3 * b_**2 - r * r - 2 * a_**3 / r)
    else:
        form = 2 * PI * (b_**2 - a_**2)
    close(direct, form, 1e-7, label="A3")
# B1: 円板の軸上の電位を直接積分
for z in (0.1, 3.0):
    v = quad(lambda s: 2 * PI * s / np.hypot(s, z), 0, 1)[0]
    close(v, 2 * PI * (np.hypot(z, 1) - z), label="B1")
# B6: 半球の力（面の積分）
F6 = quad(lambda th: 1.0 * np.cos(th) * 2 * PI * np.sin(th), 0, PI / 2)[0]
close(F6, PI, label="B6 area")

# 12. 球面に一様な面電荷（k_e=1, Q=1）: 電位は 1/max(r,R)、場の積分のエネルギーは 1/(2R)
Rs = 1.7
for r_ in (0.3, 1.2, 2.5, 6.0):
    v = quad(lambda u: 0.5 / np.sqrt(Rs * Rs + r_ * r_ - 2 * Rs * r_ * u), -1, 1, limit=200)[0]
    close(v, 1 / max(r_, Rs), 1e-8, label="shell potential")
close(eps0 / 2 * 4 * PI * quad(lambda r_: r_**2 / r_**4, Rs, np.inf)[0], 1 / (2 * Rs), label="shell energy")

# 13. 演習 B2: 板を面の重ね合わせで作り、場、電位、上半分の力を確かめる（rho0=1.3, h=0.4, eps0 は上と同じ）
r0_, hs = 1.3, 0.4


def slab_E(z):
    return quad(lambda zp: r0_ * np.sign(z - zp) / (2 * eps0), -hs, hs, points=[z] if abs(z) < hs else None)[0]


for z in (-1.0, -0.2, 0.3, 0.9):
    close(slab_E(z), r0_ * np.clip(z, -hs, hs) / eps0, 1e-8, label="slab E")
    ph = -quad(slab_E, 0, z, points=[np.sign(z) * hs] if abs(z) > hs else None)[0]
    form = -r0_ * z * z / (2 * eps0) if abs(z) < hs else -r0_ * hs * (2 * abs(z) - hs) / (2 * eps0)
    close(ph, form, 1e-7, label="slab phi")
close(quad(lambda z: r0_ * slab_E(z), 0, hs)[0], (2 * r0_ * hs) ** 2 / (8 * eps0), 1e-8, label="slab force")
# B1 の電位の両極限（R=1, k_e=1, sigma=1）
disk_phi = lambda z: 2 * PI * (np.hypot(z, 1) - z)
close(disk_phi(1e-3), 2 * PI * (1 - 1e-3), 1e-5, label="B1 near")
close(disk_phi(50.0), PI / 50.0, 1e-3, label="B1 far")


# 14. D1: 面の対角線と座標軸
def release(n, s0):
    def rhs(t, y):
        d = y[0] * n - src
        return [y[1], np.sum(d / np.linalg.norm(d, axis=1)[:, None] ** 3, axis=0) @ n]

    ev = lambda t, y: y[0] - 0.3
    ev.terminal = True
    return solve_ivp(rhs, (0, 100 / s0), [s0, 0], events=ev, rtol=1e-10, atol=1e-13)


for n, lo, hi in ((np.ones(3) / np.sqrt(3), 0.59, 0.61), (np.array([1.0, 1, 0]) / np.sqrt(2), 0.96, 0.99)):
    Ts = release(n, 0.005).t_events[0][0] * 0.005
    print("T*s0", n.round(3), round(Ts, 3))
    assert lo < Ts < hi
    n_checks += 1
sol = release(np.array([1.0, 0, 0]), 0.02)
assert len(sol.t_events[0]) == 0 and np.abs(sol.y[0]).max() < 0.0201 and sol.y[0].min() < -0.0199
n_checks += 1

# 軸の近くの向き: 軸から 0.01 rad 傾けて静かに置くと半径 0.3 まで離れる（xy 面内の運動）
def rhs2(t, u):
    d = np.array([u[0], u[1], 0.0]) - src
    F = np.sum(d / np.linalg.norm(d, axis=1)[:, None] ** 3, axis=0)
    return [u[2], u[3], F[0], F[1]]


out = lambda t, u: np.hypot(u[0], u[1]) - 0.3
out.terminal = True
tilt = solve_ivp(rhs2, (0, 1e5), [0.02 * np.cos(0.01), 0.02 * np.sin(0.01), 0, 0], events=out, rtol=1e-10, atol=1e-13)
assert len(tilt.t_events[0]) == 1
print("near-axis escape T*s0", round(tilt.t_events[0][0] * 0.02, 2))
n_checks += 1
# 軸の点の横向きの2階微分 -21 s^2
s, h = 0.05, 1e-3
d2 = (phi8(np.array([s, h, 0])) - 2 * phi8(np.array([s, 0, 0])) + phi8(np.array([s, -h, 0]))) / h**2
assert abs(d2 / (-21 * s**2) - 1) < 0.05, d2
n_checks += 1

print("PH2 ch02 checks:", n_checks, "all passed")
