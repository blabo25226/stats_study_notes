"""PH2 第3章の検算。本文の式を、数値積分・差分法・鏡像の総和など別の方法で確かめる。

単位は特に断らない限り eps0 = 1（または 4 pi eps0 = 1 と明記）。乱数はシード固定。
不一致があれば assert で止まり、非0で終わる。
"""
import numpy as np
from scipy.integrate import quad, dblquad
from scipy.special import eval_legendre, erfc
import scipy.sparse as sp
import scipy.sparse.linalg as spl

rng = np.random.default_rng(20261226)
PI = np.pi
n_checks = 0


def close(a, b, tol=1e-8, rel=True, label=""):
    global n_checks
    n_checks += 1
    scale = max(abs(b), 1e-300) if rel else 1.0
    assert abs(a - b) <= tol * scale, (label, a, b)


def lap3(f, x, h=1e-3):
    s = -6 * f(x)
    for i in range(3):
        e = np.zeros(3)
        e[i] = h
        s += f(x + e) + f(x - e)
    return s / h**2


# ---- 平面の鏡像（q=1, d, eps0=1） ----
q, d = 1.0, 0.7


def sig(s):
    return -q * d / (2 * PI * (s * s + d * d) ** 1.5)


close(quad(lambda s: sig(s) * 2 * PI * s, 0, np.inf)[0], -q, label="total induced")
close(quad(lambda s: sig(s) * 2 * PI * s, 0, np.sqrt(3) * d)[0], -q / 2, label="half")
close(sig(d) / sig(0), 2 ** -1.5, label="ratio")
# 誘導電荷の輪が軸上の電荷の位置に作る場を足す
Fz = q * quad(lambda s: sig(s) * 2 * PI * s * d / (4 * PI * (s * s + d * d) ** 1.5), 0, np.inf)[0]
close(Fz, -q * q / (16 * PI * d * d), label="force from induced charge")
close(quad(lambda s: sig(s) ** 2 / 2 * 2 * PI * s, 0, np.inf)[0], q * q / (16 * PI * d * d), label="plate force")
close(-quad(lambda z: -q * q / (16 * PI * z * z), np.inf, d)[0] * 1, -(q * q / (16 * PI * d)), label="work sign")
close(quad(lambda z: q * q / (16 * PI * z * z), np.inf, d)[0], -q * q / (16 * PI * d), label="work")


# 交差項 eps0 E1.E2 を z>0 で積分（電荷のまわりの球座標。方位角は 2 pi）
def cross(r, th):
    x, z = r * np.sin(th), d + r * np.cos(th)
    e1 = q / (4 * PI) * np.array([x, z - d]) / r**3
    r2 = np.hypot(x, z + d)
    e2 = -q / (4 * PI) * np.array([x, z + d]) / r2**3
    return float(e1 @ e2) * 2 * PI * r * r * np.sin(th)


def rmax(th):
    c = np.cos(th)
    return d / (-c) if c < 0 else np.inf


val = 0.0
for lo, hi in [(0, PI / 2), (PI / 2, PI)]:
    val += dblquad(lambda r, th: cross(r, th), lo, hi, lambda th: 1e-12, rmax, epsabs=1e-10, epsrel=1e-10)[0]
close(val, -q * q / (16 * PI * d), tol=1e-5, label="half-space cross energy")

# ---- 球の鏡像（4 pi eps0 = 1） ----
R, a = 1.0, 2.3
qq, b, qp = 1.0, R * R / a, -R / a


def phi_s(x):
    return qq / np.linalg.norm(x - [0, 0, a]) + qp / np.linalg.norm(x - [0, 0, b])


for _ in range(50):
    v = rng.normal(size=3)
    v *= R / np.linalg.norm(v)
    close(phi_s(v), 0.0, tol=1e-12, rel=False, label="sphere grounded")


def sig_s(th):  # sigma = -eps0 dphi/dr, eps0 = 1/(4 pi)
    return -qq * (a * a - R * R) / (4 * PI * R * (R * R + a * a - 2 * a * R * np.cos(th)) ** 1.5)


for th in (0.1, 1.3, 2.9):
    n = np.array([np.sin(th), 0, np.cos(th)])
    num = -(phi_s((R + 1e-6) * n) - phi_s((R - 1e-6) * n)) / 2e-6 / (4 * PI)
    close(sig_s(th), num, tol=1e-6, label="sigma sphere")
close(quad(lambda t: sig_s(t) * 2 * PI * R * R * np.sin(t), 0, PI)[0], qp, label="total on sphere")
Fz = qq * quad(lambda t: sig_s(t) * 2 * PI * R * R * np.sin(t) * (a - R * np.cos(t))
               / (R * R + a * a - 2 * a * R * np.cos(t)) ** 1.5, 0, PI)[0]


def F_g(s):
    return -s * R / (s * s - R * R) ** 2


close(Fz, F_g(a), label="sphere force from surface charge")
close(-quad(F_g, np.inf, a)[0], -R / (2 * (a * a - R * R)), label="sphere work")
close(qq * qp / (a - b), -R / (a * a - R * R), label="image pair is twice")
close(F_g(1.0001) / (-1 / (4 * 0.0001**2)), 1.0, tol=1e-3, label="near limit = plane")


def F_iso(s, Qs):
    bb, qpp = R * R / s, -R / s
    return qpp / (s - bb) ** 2 + (Qs + R / s) / s**2


close(F_iso(30.0, 0.0), -2 * R**3 / 30.0**5, tol=1e-2, label="isolated far")
assert F_iso(1.01, 0.5) < 0 and F_iso(5.0, 0.5) > 0
close(F_iso(1.00001, 0.0) * 4 * (0.00001) ** 2, -1.0, tol=1e-2, label="isolated near")
close(-quad(lambda s: F_iso(s, 0.0), np.inf, a)[0], -R**3 / (2 * a * a * (a * a - R * R)), label="isolated work")

# ---- 一様な電場の中の導体球 ----
E0 = 1.7


def phi_u(x):
    r = np.linalg.norm(x)
    return -E0 * x[2] + E0 * R**3 * x[2] / r**3


for _ in range(10):
    x = rng.normal(size=3)
    x *= rng.uniform(1.2, 2.5) / np.linalg.norm(x)
    close(lap3(phi_u, x), 0.0, tol=1e-4, rel=False, label="uniform harmonic")
th = 0.8
n = np.array([np.sin(th), 0, np.cos(th)])
close((phi_u(1.000001 * n) - phi_u(n)) / 1e-6 * -1, 3 * E0 * np.cos(th), tol=1e-4, label="surface field")


def psi_u(r, th):
    return E0 * np.sin(th) ** 2 * (r * r / 2 + R**3 / r)


for r, th in [(1.5, 0.4), (2.0, 2.0)]:
    h = 1e-6
    Er = (psi_u(r, th + h) - psi_u(r, th - h)) / (2 * h) / (r * r * np.sin(th))
    close(Er, E0 * (1 + 2 * R**3 / r**3) * np.cos(th), tol=1e-6, label="stream function")

# ---- 正方形（級数と差分の直接法） ----


def series(x, y):
    s = 0.0
    for m in range(1, 200, 2):
        k = m * PI
        ratio = np.exp(k * (y - 1)) * (1 - np.exp(-2 * k * y)) / (1 - np.exp(-2 * k))
        s += 32 / k**3 * np.sin(k * x) * ratio
    return s


N = 256
I = sp.identity(N - 1)
T = sp.diags([-1, 2, -1], [-1, 0, 1], shape=(N - 1, N - 1))
A = sp.kron(I, T) + sp.kron(T, I)
rhs = np.zeros((N - 1, N - 1))
xs = np.arange(1, N) / N
rhs[-1, :] = 4 * xs * (1 - xs)
u = spl.spsolve(A.tocsc(), rhs.ravel()).reshape(N - 1, N - 1)
close(u[N // 2 - 1, N // 2 - 1], series(0.5, 0.5), tol=1e-3, label="square centre")
close(series(0.5, 0.5), 0.205, tol=5e-4, rel=False, label="centre value in text")
print("square centre =", series(0.5, 0.5))

# ---- 最大値原理の反例（球のポアソン核の形） ----


def w(x):
    return (R * R - x @ x) / np.linalg.norm(x - [0, 0, R]) ** 3


for _ in range(10):
    x = rng.uniform(-0.45, 0.45, 3)
    close(lap3(w, x, 2e-4), 0.0, tol=1e-3, rel=False, label="w harmonic")

# ---- 球の内部のグリーン関数 ----


def G(x, y):
    ny = np.linalg.norm(y)
    ys = y * R * R / ny**2
    return (1 / np.linalg.norm(x - y) - (R / ny) / np.linalg.norm(x - ys)) / (4 * PI)


for _ in range(20):
    x, y = rng.uniform(-0.55, 0.55, 3), rng.uniform(-0.55, 0.55, 3)
    close(G(x, y), G(y, x), tol=1e-10, label="G symmetric")
    assert G(x, y) >= 0
y = np.array([0.2, -0.1, 0.5])
for _ in range(5):
    s = rng.normal(size=3)
    s /= np.linalg.norm(s)
    h = 1e-5
    dn = (G((R + h) * s, y) - G((R - h) * s, y)) / (2 * h)
    close(-dn, (R * R - y @ y) / (4 * PI * R * np.linalg.norm(y - s) ** 3), tol=1e-6, label="poisson kernel")
r0 = 0.6
P = lambda t: (R * R - r0 * r0) / (4 * PI * R * (R * R + r0 * r0 - 2 * R * r0 * np.cos(t)) ** 1.5)
close(quad(lambda t: P(t) * 2 * PI * R * R * np.sin(t), 0, PI)[0], 1.0, label="kernel mass")

# ---- ルジャンドル、多重極 ----
c = [1.0]
for m in range(1, 31):
    c.append(c[-1] * (2 * m - 1) / (2 * m))
for l in range(21):
    for x in (-1.0, -0.3, 0.7, 1.0):
        g = np.arccos(x)
        Pl = sum(c[m] * c[l - m] * np.cos((2 * m - l) * g) for m in range(l + 1))
        close(Pl, eval_legendre(l, x), tol=1e-10, rel=False, label="legendre")
        assert abs(Pl) <= 1 + 1e-12
    close(sum(c[m] * c[l - m] for m in range(l + 1)), 1.0, label="sum cc")
pts = rng.normal(size=(40, 3))
pts *= (rng.uniform(0, 1, 40) / np.linalg.norm(pts, axis=1))[:, None]
ch = rng.normal(size=40)
for _ in range(30):
    x = rng.normal(size=3)
    x *= rng.uniform(1.2, 4) / np.linalg.norm(x)
    r = np.linalg.norm(x)
    exact = np.sum(ch / np.linalg.norm(x - pts, axis=1))
    rp = np.linalg.norm(pts, axis=1)
    cg = pts @ x / (rp * r)
    for L in range(4):
        approx = sum(np.sum(ch * rp**l * eval_legendre(l, cg)) / r ** (l + 1) for l in range(L + 1))
        assert abs(exact - approx) <= np.abs(ch).sum() / r * (1 / r) ** (L + 1) / (1 - 1 / r) + 1e-12
    n_checks += 1


def moments(p, qs):
    Q = qs.sum()
    dip = qs @ p
    Qij = sum(k * (3 * np.outer(v, v) - (v @ v) * np.eye(3)) for k, v in zip(qs, p))
    return Q, dip, Qij


Q, dp, Qij = moments(pts, ch)
x = np.array([1.0, 2.0, -0.5])
r = np.linalg.norm(x)
quadr = np.sum(ch * np.linalg.norm(pts, axis=1) ** 2 * eval_legendre(2, pts @ x / (np.linalg.norm(pts, axis=1) * r)))
close(quadr, 0.5 * x @ Qij @ x / r**2, label="quadrupole form")
cc = np.array([0.3, -0.7, 0.2])
Q2, dp2, Qij2 = moments(pts - cc, ch)
assert np.allclose(dp2, dp - Q * cc)
pred = Qij - 3 * (np.outer(dp, cc) + np.outer(cc, dp)) + 2 * (cc @ dp) * np.eye(3) + Q * (3 * np.outer(cc, cc) - (cc @ cc) * np.eye(3))
assert np.allclose(Qij2, pred)
# 演習 A3
p3 = np.array([[0, 0, 1.0], [0, 0, -1.0], [0, 0, 0.0]])
Q, dp, Qij = moments(p3, np.array([1.0, 1.0, -2.0]))
assert Q == 0 and np.allclose(dp, 0) and np.allclose(np.diag(Qij), [-2, -2, 4])

# ---- 脱出時間・到達確率（半径方向の差分） ----


def radial(dim, ra, rb, src, left, right, n=4000):
    """D=1: u'' + (dim-1)/r u' = -src。left/right は ('d', 値) か ('n',)。"""
    h = (rb - ra) / n
    r = ra + h * np.arange(n + 1)
    M = sp.lil_matrix((n + 1, n + 1))
    f = np.zeros(n + 1)
    for i in range(1, n):
        M[i, i - 1] = 1 / h**2 - (dim - 1) / (2 * h * r[i])
        M[i, i] = -2 / h**2
        M[i, i + 1] = 1 / h**2 + (dim - 1) / (2 * h * r[i])
        f[i] = -src
    for i, bc, j in ((0, left, 1), (n, right, n - 1)):
        if bc[0] == "d":
            M[i, i] = 1
            f[i] = bc[1]
        else:  # 傾き0（対称な点または反射）
            fac = 2 * dim if (i == 0 and r[0] == 0) else 2
            M[i, i] = -fac / h**2
            M[i, j] = fac / h**2
            f[i] = -src
    return r, spl.spsolve(M.tocsc(), f)


for dim in (1, 2, 3):
    r, t = radial(dim, 0.0, 1.0, 1.0, ("n",), ("d", 0.0))
    close(t[0], 1 / (2 * dim), tol=1e-4, label=f"exit time d={dim}")
r, t = radial(3, 1.0, 50.0, 0.0, ("d", 1.0), ("d", 0.0), 20000)
i = np.argmin(abs(r - 2.0))
close(t[i], (1 / r[i] - 1 / 50) / (1 - 1 / 50), tol=1e-4, label="hit prob")
M_ = 5.0
r, t = radial(3, 1.0, M_, 1.0, ("d", 0.0), ("n",), 4000)
exact = M_**3 / 3 * (1 - 1 / r) - (r * r - 1) / 6
assert np.max(abs(t - exact)) < 1e-2 * exact.max()
n_checks += 1
close((200.0**3 / 3 * (1 - 1 / 100.0) - 100.0**2 / 6) / (200.0**3 / 3), 1.0, tol=2e-2, label="B6 limit")

# ---- 拡散律速の反応 ----


def c_t(r, t, D=1.0):
    return 1 - (1 / r) * erfc((r - 1) / np.sqrt(4 * D * t))


for r, t in [(1.3, 0.2), (2.5, 1.0)]:
    h = 1e-4
    ut = (c_t(r, t + h) - c_t(r, t - h)) / (2 * h)
    lap = (c_t(r + h, t) - 2 * c_t(r, t) + c_t(r - h, t)) / h**2 + 2 / r * (c_t(r + h, t) - c_t(r - h, t)) / (2 * h)
    close(ut, lap, tol=1e-4, label="diffusion eq")
h = 1e-7
close((c_t(1 + h, 0.3) - c_t(1, 0.3)) / h, 1 + 1 / np.sqrt(PI * 0.3), tol=1e-5, label="flux")
D, Rm, NA = 1.0e-10, 2.0e-9, 6.02e23
k = 4 * PI * D * Rm
close(k, 2.5e-18, tol=1e-2)
close(k * NA * 1000, 1.5e9, tol=1e-2)
close(Rm**2 / D, 4e-8, tol=1e-12)
# B5
k5 = 4 * PI * 5e-10 * 5e-6
close(k5 * 10e-9 * 1000 * 6.0e23, 1.9e5, tol=2e-2, label="B5")
# C5
D_, ks, Rr = 1.3, 0.8, 1.1
Ac = ks * Rr**2 / (D_ + ks * Rr)
close(D_ * Ac / Rr**2, ks * (1 - Ac / Rr), label="robin bc")
close(1 / (4 * PI * D_ * Ac), 1 / (4 * PI * D_ * Rr) + 1 / (4 * PI * Rr**2 * ks), label="series resistance")

# ---- 容量係数：2つの球（鏡像を次々に作る。4 pi eps0 = 1） ----


def two_spheres(R1, R2, dist, n=60):
    """球1の電位1、球2の電位0。戻り値 (C11, C12)。"""
    c1, c2 = 0.0, dist
    q, pos, on = R1, c1, 1
    tot = {1: R1, 2: 0.0}
    for _ in range(n):
        other = 2 if on == 1 else 1
        cen, rad = (c2, R2) if other == 2 else (c1, R1)
        dd_ = pos - cen
        q, pos = -q * rad / abs(dd_), cen + rad**2 / dd_
        on = other
        tot[on] += q
    return tot[1], tot[2]


R1, R2, dist = 1.0, 0.5, 20.0
C11, C12 = two_spheres(R1, R2, dist)
C22, C21 = two_spheres(R2, R1, dist)
close(C12, C21, tol=1e-12, label="symmetry")
close(C11 - R1, R1 * R1 * R2 / dist**2, tol=1e-2, label="C11 correction")
close(C12, -R1 * R2 / dist * (1 + R1 * R2 / dist**2), tol=1e-4, label="C12")
assert C12 < 0 < C11

# ---- 容量の数値例 ----
k_e = 8.99e9
close(0.010 / k_e, 1.1e-12, tol=2e-2)
close(6.4e6 / k_e, 7.1e-4, tol=1e-2)
# 円板の容量 8 eps0 s：表面電荷 Q/(2 pi s sqrt(s^2-rho^2)) の電位が円板上で Q/(8 s)
s_ = 1.0
for x0 in (0.0, 0.5):
    # rho = sin(u) とおいて端の特異性を消す
    val = dblquad(lambda ang, uu: np.sin(uu) / np.sqrt(np.sin(uu) ** 2 + x0 * x0 - 2 * x0 * np.sin(uu) * np.cos(ang) + 1e-30),
                  0, PI / 2, 0, 2 * PI, epsabs=1e-9, epsrel=1e-9)[0] / (2 * PI) / (4 * PI)
    close(val, 1 / 8, tol=1e-4, label="disk capacitance")

# ---- 角の近く、正則写像 ----
for al in (PI / 2, 1.5 * PI, 2 * PI):
    def uw(p, al=al):
        r, t = np.hypot(p[0], p[1]), np.arctan2(p[1], p[0]) % (2 * PI)
        return r ** (PI / al) * np.sin(PI * t / al)
    p = np.array([0.3 * np.cos(al / 3), 0.3 * np.sin(al / 3), 0.0])
    close(lap3(uw, p, 1e-4), 0.0, tol=1e-4, rel=False, label="wedge")
close(lap3(lambda p: 4 * p[0] ** 2 - p[1] ** 2, np.array([0.1, 0.2, 0.0])), 6.0, tol=1e-6, label="non-conformal")

# ---- 演習の数値 ----
q_, d_ = 3.0e-9, 2.0e-3
close(k_e * q_**2 / (4 * d_**2), 5.1e-3, tol=1e-2, label="A1 F")
close(-q_ / (2 * PI * d_**2), -1.19e-4, tol=1e-2, label="A1 sigma")
close(-k_e * q_**2 / (4 * d_), -1.01e-5, tol=1e-2, label="A1 W")
close(0.10 / 9e9, 1.1e-11, tol=2e-2)
V = 1e-6 / (0.10 / 9e9)
close(V, 9e4, tol=1e-9)
close(1e-6 * V / 2, 4.5e-2, tol=1e-9)
e, Fel = 1.60e-19, k_e * 1.60e-19**2 / 4e-18
close(Fel, 5.8e-11, tol=1e-2, label="electron F")
close(Fel * 1e-9, 5.8e-20, tol=1e-2)

# 演習 B2：内部の値を球面の積分（ポアソン核）で別に出す
V0, r1, t1 = 1.0, 0.6, 0.9
x1 = r1 * np.array([np.sin(t1), 0, np.cos(t1)])


def integrand(ph, th):
    s = np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
    return V0 * np.cos(th) ** 2 * (1 - r1 * r1) / (4 * PI * np.linalg.norm(x1 - s) ** 3) * np.sin(th)


val = dblquad(integrand, 0, PI, 0, 2 * PI)[0]
close(val, V0 * (1 / 3 + 2 / 3 * r1**2 * eval_legendre(2, np.cos(t1))), tol=1e-7, label="B2 inside")
close(quad(lambda t: (1 + 10 * eval_legendre(2, np.cos(t))) / 3 * 2 * PI * np.sin(t), 0, PI)[0], 4 * PI / 3, label="B2 charge")

# ---- 反復行列のスペクトル半径（N=8） ----
N = 8
m = N - 1
idx = [(i, j) for i in range(m) for j in range(m)]
idx.sort(key=lambda p: (p[0] + p[1]) % 2)  # 市松の順
pos = {p: k for k, p in enumerate(idx)}
A = np.zeros((m * m, m * m))
for (i, j), k in pos.items():
    A[k, k] = 4
    for nb in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
        if nb in pos:
            A[k, pos[nb]] = -1
Dg, Lw, Up = np.diag(np.diag(A)), np.tril(A, -1), np.triu(A, 1)
rad = lambda M: max(abs(np.linalg.eigvals(M)))
close(rad(np.linalg.solve(Dg, -(Lw + Up))), np.cos(PI / N), label="rho J")
close(rad(np.linalg.solve(Dg + Lw, -Up)), np.cos(PI / N) ** 2, label="rho GS")
om = 2 / (1 + np.sin(PI / N))
Msor = np.linalg.solve(Dg + om * Lw, (1 - om) * Dg - om * Up)
close(rad(Msor), om - 1, tol=1e-5, label="rho SOR")
om = 1.9
Msor = np.linalg.solve(Dg + om * Lw, (1 - om) * Dg - om * Up)
close(np.linalg.det(Msor), (1 - om) ** (m * m), tol=1e-6, label="det SOR")

# ---- 検証の指摘を受けて足した式 ----
from scipy.special import j0, jn_zeros
# 遠方の条件を外すと全電荷が変わる（psi_alpha）。動径成分だけなので面積を掛ける
for al_ in (0.0, 0.4, 2.0):
    psi_a = lambda r: 1.3 / r + al_ * (1 - 1.3 / r)
    dpsi = (psi_a(1.3 + 1e-6) - psi_a(1.3 - 1e-6)) / 2e-6
    close(-dpsi * 4 * PI * 1.3**2, 4 * PI * 1.3 * (1 - al_), tol=1e-6, label="psi_alpha charge")
# 円筒の解：J0 の零点、ラプラシアン、上面の値
a1 = jn_zeros(0, 1)[0]
close(a1, 2.405, tol=1e-3, label="J0 zero")
ac, Hc = 0.8, 1.1
cyl = lambda p: j0(a1 * np.hypot(p[0], p[1]) / ac) * np.sinh(a1 * p[2] / ac) / np.sinh(a1 * Hc / ac)
close(lap3(cyl, np.array([0.21, 0.13, 0.5]), 1e-4), 0.0, tol=1e-5, rel=False, label="cylinder harmonic")
close(cyl(np.array([0.3, 0.0, Hc])), j0(a1 * 0.3 / ac), label="cylinder top")
# 球の外のポアソン核は、反転した点の内側の核の b/r 倍（演習 D2 の戻し方）
b_, r_ = 0.9, 2.1
x_out = np.array([0.0, 0.0, r_])
x_in = x_out * b_**2 / r_**2
for th in (0.2, 1.3, 2.9):
    y_ = b_ * np.array([np.sin(th), 0.0, np.cos(th)])
    k_out = (r_**2 - b_**2) / (4 * PI * b_ * np.linalg.norm(x_out - y_) ** 3)
    k_in = (b_**2 - np.dot(x_in, x_in)) / (4 * PI * b_ * np.linalg.norm(x_in - y_) ** 3)
    close(k_out, k_in * b_ / r_, label="exterior kernel")

print(f"check_ch03: {n_checks} checks passed")
