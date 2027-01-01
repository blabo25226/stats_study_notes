"""第12章の検算。本文と解答の恒等式・数値・反例・図を、記号計算と別の方法（数値微分、総当たり、直接の行列計算）で確かめる。不一致なら非0で終わる。"""
import pathlib
import re
import numpy as np
import sympy as sp

from fig_ch12 import reflectance, plasma, N_WATER

PI = np.pi
rng = np.random.default_rng(12)
C0, EPS0, E, ME = 2.998e8, 8.854e-12, 1.602e-19, 9.109e-31
MU0 = 1 / (EPS0 * C0 ** 2)
Z0 = MU0 * C0


def close(a, b, tol=1e-6, what=""):
    a, b = np.asarray(a), np.asarray(b)
    err = np.max(np.abs(a - b))
    assert err <= tol * max(1.0, np.max(np.abs(b))), (what, a, b, err)


# ---------- マクスウェル方程式の平面波（差分で確かめる） ----------
def curl(F, p, h=1e-5):
    J = np.empty((3, 3), complex)
    for j in range(3):
        d = np.zeros(4)
        d[j] = h
        J[:, j] = (F(p + d) - F(p - d)) / (2 * h)
    return np.array([J[2, 1] - J[1, 2], J[0, 2] - J[2, 0], J[1, 0] - J[0, 1]]), np.trace(J)


def dt(F, p, h=1e-5):
    d = np.array([0, 0, 0, h])
    return (F(p + d) - F(p - d)) / (2 * h)


for trial in range(5):
    eps = 1.7 + (0.4j if trial % 2 else 0)
    mu, w = 1.3, 2.1
    kx, ky = rng.normal(size=2) * 0.7
    kz = np.sqrt(complex(w * w * mu * eps - kx * kx - ky * ky))
    k = np.array([kx, ky, kz])
    E0 = np.cross(k, rng.normal(size=3) + 1j * rng.normal(size=3))
    B0 = np.cross(k, E0) / w
    Ef = lambda p: E0 * np.exp(1j * (k @ p[:3] - w * p[3]))
    Bf = lambda p: B0 * np.exp(1j * (k @ p[:3] - w * p[3]))
    p = rng.normal(size=4) * 0.3
    cE, dE = curl(Ef, p)
    cB, dB = curl(Bf, p)
    close(dE, 0, 1e-6, "divE")
    close(dB, 0, 1e-6, "divB")
    close(cE, -dt(Bf, p), 1e-6, "faraday")
    close(cB, -1j * w * mu * eps * Ef(p), 1e-6, "ampere")

# 反例12.3：縦波と、符号違いのB
x, t, k, c, E0 = sp.symbols("x t k c E0", real=True)
Ex = E0 * sp.cos(k * x - c * k * t)
assert sp.simplify(sp.diff(Ex, t, 2) - c ** 2 * sp.diff(Ex, x, 2)) == 0 and sp.diff(Ex, x) != 0
Ey, Bz = Ex, -Ex / c
assert sp.simplify(sp.diff(Ey, x) + sp.diff(Bz, t)) != 0 and sp.simplify(sp.diff(Ey, x) + sp.diff(-Bz, t)) == 0

# ---------- 時間平均 ----------
w = 2.0
ts = np.linspace(0, 2 * PI / w, 2000, endpoint=False)
for _ in range(5):
    F = rng.normal(size=3) + 1j * rng.normal(size=3)
    G = rng.normal(size=3) + 1j * rng.normal(size=3)
    Ft = np.real(np.outer(np.exp(-1j * w * ts), F))
    Gt = np.real(np.outer(np.exp(-1j * w * ts), G))
    close(np.cross(Ft, Gt).mean(0), 0.5 * np.real(np.cross(F, G.conj())), 1e-9, "avg")
assert np.real(1j * 1j) == -1 and np.real(1j) * np.real(1j) == 0

# ---------- 太陽の光 ----------
S = 1361.0
E_sun = np.sqrt(2 * Z0 * S)
assert abs(Z0 - 376.73) < 0.02
close(E_sun, 1.01e3, 5e-3)
close(E_sun / C0, 3.38e-6, 1e-2)
close([S / C0 * 1e6, 2 * S / C0 * 1e6], [4.54, 9.08], 2e-3)

# 反射する鏡の前の平均エネルギー密度（時間平均を直接）
E0n, kk = 1.0, 1.0
for xx in (-0.3, -1.1, -2.0):
    tt = np.linspace(0, 2 * PI, 4000, endpoint=False)
    Ey = E0n * (np.cos(kk * xx - tt) - np.cos(-kk * xx - tt))
    cB = E0n * (np.cos(kk * xx - tt) + np.cos(-kk * xx - tt))
    close((0.5 * (Ey ** 2 + cB ** 2)).mean(), E0n ** 2, 1e-9, "mirror u")

# ---------- 偏光の楕円 ----------
for _ in range(20):
    e = rng.normal(size=2) + 1j * rng.normal(size=2)
    d = np.angle(e @ e) / 2
    f = e * np.exp(-1j * d)
    a, b = f.real, f.imag
    close(a @ b, 0, 1e-10)
    assert np.linalg.norm(a) >= np.linalg.norm(b)
    ts = np.linspace(0, 2 * PI, 50)
    close(np.real(np.outer(np.exp(-1j * ts), e)), np.outer(np.cos(ts - d), a) + np.outer(np.sin(ts - d), b), 1e-10)
    # 半軸は、時間を細かく刻んだ |E| の最大・最小と一致
    r = np.linalg.norm(np.real(np.outer(np.exp(-1j * np.linspace(0, 2 * PI, 200001)), e)), axis=1)
    close([r.max(), r.min()], [np.linalg.norm(a), np.linalg.norm(b)], 1e-6)
ts = np.linspace(0, 7, 100)
close(np.cos(2 * ts), 2 * np.cos(ts) ** 2 - 1, 1e-12)
# 演習12.2
e = np.array([1, np.exp(1j * PI / 3)])
close(abs(e @ e), 1)
r = np.linalg.norm(np.real(np.outer(np.exp(-1j * np.linspace(0, 2 * PI, 200001)), e)), axis=1)
close([r.max(), r.min()], [np.sqrt(1.5), np.sqrt(0.5)], 1e-6)
close(abs(e[0]) ** 2 / np.vdot(e, e).real, 0.5)


# ---------- フレネル：境界条件の連立方程式を直接解く ----------
def solve_boundary(n1, n2, th, pol, mu1=1.0, mu2=1.0):
    """w=c=1、mu0=1。入射E（またはH）の振幅1。反射と透過を、E_t と H_t の連続から解く。"""
    w = 1.0
    eps1, eps2 = n1 ** 2 / mu1, n2 ** 2 / mu2
    kx = n1 * np.sin(th)
    k1 = n1 * np.cos(th)
    k2 = np.sqrt(complex(n2 ** 2 - kx ** 2))
    if k2.imag < 0:
        k2 = -k2
    ks = [np.array([kx, 0, k1]), np.array([kx, 0, -k1]), np.array([kx, 0, k2])]
    mus, epss = [mu1, mu1, mu2], [eps1, eps1, eps2]
    cols = []
    for i in range(3):
        if pol == "s":
            Ev = np.array([0, 1, 0], complex)
            Hv = np.cross(ks[i], Ev) / (w * mus[i])
        else:
            Hv = np.array([0, 1, 0], complex)
            Ev = -np.cross(ks[i], Hv) / (w * epss[i])
        cols.append(np.array([Ev[0], Ev[1], Hv[0], Hv[1]]))
    A = np.array([cols[1], -cols[2]]).T
    sol = np.linalg.lstsq(A, -cols[0], rcond=None)[0]
    close(A @ sol, -cols[0], 1e-10, "boundary")
    return sol[0], sol[1], (k1, k2, eps1, eps2, mu1, mu2)


for n1, n2, mu2 in [(1.0, 1.333, 1.0), (1.5, 1.0, 1.0), (1.0, 2.0, 4.0)]:
    for th in (0.0, 0.3, 0.9, 1.3):
        for pol in ("s", "p"):
            r, tc, (k1, k2, e1, e2, m1, m2) = solve_boundary(n1, n2, th, pol, 1.0, mu2)
            a1, a2 = (k1 / m1, k2 / m2) if pol == "s" else (k1 / e1, k2 / e2)
            close(r, (a1 - a2) / (a1 + a2), 1e-10, "r")
            close(tc, 2 * a1 / (a1 + a2), 1e-10, "t")
            close(1 - abs(r) ** 2, abs(tc) ** 2 * a2.real / a1, 1e-10, "R+T")
        if mu2 == 1.0:
            Rs, Rp = reflectance(np.array([th]), n1, n2)
            close(Rs[0], abs(solve_boundary(n1, n2, th, "s")[0]) ** 2, 1e-10)
            close(Rp[0], abs(solve_boundary(n1, n2, th, "p")[0]) ** 2, 1e-10)
            th2 = np.arcsin(complex(n1 / n2 * np.sin(th)))
            if th > 0 and abs(th2.imag) == 0:
                th2 = th2.real
                close(solve_boundary(n1, n2, th, "s")[0], -np.sin(th - th2) / np.sin(th + th2), 1e-10)
                close(solve_boundary(n1, n2, th, "p")[0], np.tan(th - th2) / np.tan(th + th2), 1e-10)

# 本文の数値
th = np.radians([0, 30, 45, 70])
Rs, Rp = reflectance(th, 1, N_WATER)
close(Rs, [0.0204, 0.031, 0.053, 0.220], 1e-3)
close(Rp, [0.0204, 0.012, 0.0028, 0.047], 1e-3)
close((Rs[2] + Rp[2]) / 2, 0.028, 1e-2)
close((Rs[3] + Rp[3]) / 2, 0.134, 1e-2)
close(np.degrees(np.arctan(N_WATER)), 53.1, 1e-3)
close(np.degrees(np.arcsin(1 / N_WATER)), 48.6, 1e-3)
close(np.degrees(np.arcsin(np.sin(PI / 4) / N_WATER)), 32.0, 2e-3)
# ブリュースター角は1つ（総当たり）
th = np.linspace(0, PI / 2, 200001)[:-1]
for n1, n2 in [(1, N_WATER), (1.5, 1)]:
    ok = th[th < (np.arcsin(n2 / n1) if n2 < n1 else PI / 2)]
    rs = (n1 * np.cos(ok) - n2 * np.sqrt(1 - (n1 / n2 * np.sin(ok)) ** 2)) / 1
    rp = n2 * np.cos(ok) - n1 * np.sqrt(1 - (n1 / n2 * np.sin(ok)) ** 2)
    zc = np.where(np.diff(np.sign(rp)))[0]
    assert len(zc) == 1 and len(np.where(np.diff(np.sign(rs)))[0]) == 0
    close(ok[zc[0]], np.arctan(n2 / n1), 1e-4)
# 反例（磁性）
r = solve_boundary(1.0, 2.0, np.arctan(2), "s", 1.0, 4.0)[0]
assert abs(r) < 1e-10 and abs(solve_boundary(1.0, 2.0, np.arctan(2), "p", 1.0, 4.0)[0]) > 0.05
# 全反射：|r|=1、深さ、位相
for th1 in (0.8, 1.0, 1.4):
    for pol in ("s", "p"):
        r, tc, _ = solve_boundary(1.5, 1.0, th1, pol)
        close(abs(r), 1)
close(600 / (2 * PI * np.sqrt(1.125 - 1)), 270, 2e-3)
n = 1 / 1.5
for th1 in (0.8, 1.2):
    rs, rp = solve_boundary(1.5, 1.0, th1, "s")[0], solve_boundary(1.5, 1.0, th1, "p")[0]
    ps, pp = -np.angle(rs) / 2, -np.angle(rp) / 2
    close(np.tan(ps), np.sqrt(np.sin(th1) ** 2 - n * n) / np.cos(th1))
    close(np.tan(pp), np.tan(ps) / n ** 2)
    close(np.tan(pp - ps), np.cos(th1) * np.sqrt(np.sin(th1) ** 2 - n * n) / np.sin(th1) ** 2)
    close(abs(1 + rs) ** 2, 4 * np.cos(th1) ** 2 / (1 - n * n))
# 演習12.10(3)：総当たりで2解
th = np.linspace(np.arcsin(n) + 1e-9, PI / 2 - 1e-9, 400001)
d = np.arctan(np.cos(th) * np.sqrt(np.sin(th) ** 2 - n * n) / np.sin(th) ** 2)
z = th[:-1][np.diff(np.sign(d - PI / 8)) != 0]
assert len(z) == 2
close(np.degrees(z), [50.2, 53.3], 2e-3)
close(np.degrees(np.arcsin(n)), 41.8, 2e-3)
close(np.tan(d.max()), (1 - n * n) / (2 * n), 1e-6)
T = (np.sqrt(2) - 1) ** 2
close(sorted(np.roots([1 + T, -(1 + n * n), n * n])), [0.591, 0.642], 1e-3)
# 演習12.3、12.6、12.11
close([(0.5 / 2.5) ** 2, 0.96 ** 2, 0.96 / 1.04], [0.04, 0.9216, 0.923], 1e-3)
th1 = np.arctan(1.5)
Rs = reflectance(np.array([th1]), 1, 1.5)[0][0]
close(Rs, 25 / 169)
close(reflectance(np.array([PI / 2 - th1]), 1.5, 1)[0][0], Rs)
close((1 - Rs) ** 16, 0.077, 1e-2)
close((1 - 0.077) / 1.077, 0.857, 1e-3)


def film(n1, n2, n3, delta):
    """3層の垂直入射を、面の条件の連立方程式で解く。"""
    ep, em = np.exp(1j * delta), np.exp(-1j * delta)
    # 未知: r, A, B, t
    M = np.array([[-1, 1, 1, 0], [n1, n2, -n2, 0], [0, ep, em, -1], [0, n2 * ep, -n2 * em, -n3]], complex)
    return np.linalg.solve(M, np.array([1, n1, 0, 0], complex))[0]


for _ in range(5):
    n1, n2, n3, d = rng.uniform(1, 2.5, 4)
    r12, r23 = (n1 - n2) / (n1 + n2), (n2 - n3) / (n2 + n3)
    close(film(n1, n2, n3, d), (r12 + r23 * np.exp(2j * d)) / (1 + r12 * r23 * np.exp(2j * d)))
assert abs(film(1.0, np.sqrt(1.52), 1.52, PI / 2)) < 1e-12 and abs(film(1.0, np.sqrt(1.52), 1.52, 1.5 * PI)) < 1e-12

# ---------- 導体 ----------
for p in (1e-3, 1.0, 1e3):
    w, mu, eps = 2.0, 1.5, 0.7
    k = np.sqrt(w * w * mu * eps * (1 + 1j * p))
    b = w * np.sqrt(mu * eps / 2) * np.sqrt(np.sqrt(1 + p * p) + 1)
    a = w * np.sqrt(mu * eps / 2) * np.sqrt(np.sqrt(1 + p * p) - 1)
    close([k.real, k.imag], [b, a], 1e-8)
sig = 5.96e7
delta = lambda f, s: np.sqrt(2 / (MU0 * s * 2 * PI * f))
close([delta(50, sig) * 1e3, delta(1e6, sig) * 1e6], [9.2, 65], 1e-2)
close(4 / (2 * PI * 1e6 * 80 * EPS0), 900, 5e-2)
close(delta(1e6, 4), 0.25, 1e-2)
# Hagen-Rubens
w = 2 * PI * 1e10
nt = np.sqrt(1 + 1j * 6.0e7 / (8.85e-12 * w))
R = abs((1 - nt) / (1 + nt)) ** 2
close((1 - R) * 1e4, 2 * np.sqrt(2 * 8.85e-12 * w / 6.0e7) * 1e4, 1e-3)
close((1 - R) * 1e4, 2.7, 1e-2)

# ---------- プラズマ ----------
wp = np.sqrt(1e12 * E ** 2 / (EPS0 * ME))
close(wp / (2 * PI) / 1e6, 9.0, 1e-2)
close(3e8 / np.sqrt(wp ** 2 - (2 * PI * 1e6) ** 2), 5.4, 1e-2)
fr = wp / (2 * PI) / 1e8
r = (1 - np.sqrt(1 - fr ** 2)) / (1 + np.sqrt(1 - fr ** 2))
close(r * 1e3, 2.0, 2e-2)
k = np.linspace(0.1, 3, 31)
w, vp, vg = plasma(k)
close(vg, np.gradient(np.sqrt(1 + np.linspace(0.1, 3, 30001) ** 2), np.linspace(0.1, 3, 30001))[::1000], 1e-4)
close(vp * vg, 1)
# エネルギーの速さ
for W, WP in [(2.0, 1.0), (1.1, 1.0)]:
    ck = np.sqrt(W * W - WP * WP)
    u = 1 / 4 + ck ** 2 / (4 * W * W) + WP ** 2 / (4 * W * W)
    close(u, 0.5)
    close((ck / (2 * W)) / u, ck / W)
# 演習12.8
f_p2 = 3.0e4 * (1.60e-19) ** 2 / (8.85e-12 * 9.11e-31) / (4 * PI ** 2)
L, f1, f2 = 3.0e19, 4e8, 1.4e9
tt = lambda f: L / 3.0e8 / np.sqrt(1 - f_p2 / f ** 2)
close(L / (2 * 3.0e8) * f_p2 * (f1 ** -2 - f2 ** -2), 0.69, 1e-2)
# 厳密な速度の式（差は相殺の丸めが大きいので 1-… を展開して）
exact = L / 3.0e8 * (np.expm1(-0.5 * np.log1p(-f_p2 / f1 ** 2)) - np.expm1(-0.5 * np.log1p(-f_p2 / f2 ** 2)))
close(exact, 0.69, 1e-2)


# 群速度の反例（ローレンツ模型）
def nre(x):
    return np.sqrt(1 + 0.5 / (1 - x * x - 0.1j * x)).real


for x0, v in [(0.5, 0.69), (1.0, -0.062)]:
    h = 1e-6
    close(1 / (nre(x0) + x0 * (nre(x0 + h) - nre(x0 - h)) / (2 * h)), v, 1e-2)

# ---------- 導波管 ----------
a, b = 2.0, 1.0
for m, nn in [(1, 0), (2, 1), (0, 1)]:
    kc2 = (m * PI / a) ** 2 + (nn * PI / b) ** 2
    w, c = 9.0, 1.0
    beta = np.sqrt(w * w - kc2)
    psi = lambda x, y: np.cos(m * PI * x / a) * np.cos(nn * PI * y / b)
    px = lambda x, y: -m * PI / a * np.sin(m * PI * x / a) * np.cos(nn * PI * y / b)
    py = lambda x, y: -nn * PI / b * np.cos(m * PI * x / a) * np.sin(nn * PI * y / b)
    ph = lambda p: np.exp(1j * (beta * p[2] - w * p[3]))
    Ef = lambda p: 1j * w / kc2 * np.array([py(p[0], p[1]), -px(p[0], p[1]), 0]) * ph(p)
    Bf = lambda p: np.array([1j * beta / kc2 * px(p[0], p[1]), 1j * beta / kc2 * py(p[0], p[1]), psi(p[0], p[1])]) * ph(p)
    p = np.array([0.37, 0.21, 0.5, 0.2])
    cE, dE = curl(Ef, p)
    cB, dB = curl(Bf, p)
    close(dE, 0, 1e-6)
    close(dB, 0, 1e-6)
    close(cE, -dt(Bf, p), 1e-6)
    close(cB, dt(Ef, p), 1e-6)
    for wall in ([0, 0.3], [a, 0.3]):
        q = np.array([wall[0], wall[1], 0, 0])
        close([Ef(q)[1], Ef(q)[2], Bf(q)[0]], 0, 1e-12)
    for yw in (0, b):
        q = np.array([0.3, yw, 0, 0])
        close([Ef(q)[0], Bf(q)[1]], 0, 1e-12)
# 同軸線（差分）
a0, w = 1.0, 3.0
s_ = lambda p: np.hypot(p[0], p[1])
Ef = lambda p: a0 / s_(p) ** 2 * np.array([p[0], p[1], 0]) * np.exp(1j * w * (p[2] - p[3]))
Bf = lambda p: a0 / s_(p) ** 2 * np.array([-p[1], p[0], 0]) * np.exp(1j * w * (p[2] - p[3]))
p = np.array([1.1, 0.7, 0.2, 0.1])
cE, dE = curl(Ef, p)
cB, dB = curl(Bf, p)
close([dE, dB], 0, 1e-6)
close(cE, -dt(Bf, p), 1e-6)
close(cB, dt(Ef, p), 1e-6)
close((2 * PI * EPS0 / np.log(2)) * (MU0 * np.log(2) / (2 * PI)), 1 / C0 ** 2, 1e-10)
# 演習12.9, 12.12
a, b = 0.023, 0.010
f = lambda m, nn: 3e8 / 2 * np.hypot(m / a, nn / b)
modes = sorted((f(m, nn), m, nn) for m in range(5) for nn in range(5) if m or nn)
assert [(m, nn) for _, m, nn in modes[:4]] == [(1, 0), (2, 0), (0, 1), (1, 1)]
close(np.array([v for v, _, _ in modes[:4]]) / 1e9, [6.5, 13.0, 15.0, 16.4], 5e-3)
s = np.sqrt(1 - (f(1, 0) / 1e10) ** 2)
close([s, 3e8 / s / 1e8, 3e8 * s / 1e8, 3.0 / s], [0.758, 3.96, 2.27, 3.96], 3e-3)
close(3e8 / (2 * PI * np.sqrt(f(1, 0) ** 2 - 25e18)) * 1e3, 11.4, 1e-2)
# TE10 の電力とエネルギーの求積（c=1, mu0=eps0=1）
a, b, w = 2.0, 1.0, 3.0
beta = np.sqrt(w * w - (PI / a) ** 2)
xg, wg = np.polynomial.legendre.leggauss(40)
x = a * (xg + 1) / 2
wx = a / 2 * wg * b
Ey = np.sin(PI * x / a)
Bx = -beta * Ey / w
Bz = -1j * PI / a * np.cos(PI * x / a) / w
P = np.sum(wx * (-0.5 * np.real(Ey * Bx)))
U = np.sum(wx * (abs(Ey) ** 2 + abs(Bx) ** 2 + abs(Bz) ** 2) / 4)
close(P / U, beta / w)
close(U, a * b / 4)
close(np.sum(wx * np.real(Ey * np.conj(Bz))), 0, 1e-12)
# 空洞：壁の条件と数え方（小さい格子で、独立な振幅の数を行列の階数で）
for l, m, nn in [(1, 2, 3), (0, 2, 3), (2, 0, 1), (1, 0, 0), (0, 0, 2)]:
    nz = [(m and nn) > 0, (l and nn) > 0, (l and m) > 0]   # 恒等的に0でない成分
    idx = [i for i in range(3) if nz[i]]
    kv = np.array([l, m, nn])[idx]
    dim = len(idx) - (1 if len(idx) and np.any(kv) else 0)
    cnt = sum(v > 0 for v in (l, m, nn))
    assert dim == {3: 2, 2: 1}.get(cnt, 0), (l, m, nn, dim)
# 個数の式：格子点を数える
K = 60
g = np.arange(0, K + 1)
L_, M_, N_ = np.meshgrid(g, g, g, indexing="ij")
inside = L_ ** 2 + M_ ** 2 + N_ ** 2 <= K ** 2
cnt = (L_ > 0).astype(int) + (M_ > 0) + (N_ > 0)
N_count = np.sum(inside & (cnt == 3)) * 2 + np.sum(inside & (cnt == 2))
close(N_count / (PI * K ** 3 / 3), 1, 0.05)

# ---------- イー格子 ----------
for eps, C in [(1.0, 0.7), (4.0, 1.5), (1.0, 1.05), (1.0, 1.0), (4.0, 2.0)]:
    th = np.linspace(0, PI, 2001)
    s = 2 * C * np.sin(th / 2)
    M = np.stack([np.stack([1 - s ** 2 / eps, -1j * s / eps], -1), np.stack([-1j * s, np.ones_like(s)], -1)], -2)
    lam = np.abs(np.linalg.eigvals(M)).max()
    assert (lam > 1 + 1e-6) == (C > np.sqrt(eps) + 1e-12), (eps, C, lam)
    if abs(C - np.sqrt(eps)) < 1e-12:
        n1 = np.linalg.norm(np.linalg.matrix_power(M[-1], 100))
        n2 = np.linalg.norm(np.linalg.matrix_power(M[-1], 200))
        close(n2 / n1, 2, 0.02)
# 解答12.13：境界が格子点から xi*h 右のとき、面積の割合で平均した eps0 の r は2次
e1, e2, W, xi = 1.0, 4.0, 6.0, 0.3
errs = []
for h in (0.02, 0.01, 0.005):
    Cn = 0.5
    S = np.sin(W * Cn * h / 2)
    t1, t2 = (np.arccos(1 - 2 * S ** 2 * e / Cn ** 2) for e in (e1, e2))
    em = (0.5 + xi) * e1 + (0.5 - xi) * e2
    D = np.cos(t1) + np.cos(t2) - 2 + 4 * S ** 2 * em / Cn ** 2
    r = 2j * np.sin(t1) / (D + 1j * (np.sin(t1) + np.sin(t2))) - 1
    errs.append(abs(r - (-1 / 3) * np.exp(2j * W * xi * h)))
o = np.log2(np.array(errs[:-1]) / errs[1:])
assert np.all((o > 1.8) & (o < 2.2)), (errs, o)

# ---------- 本文の図（TikZ）と数の一致 ----------
tex = (pathlib.Path(__file__).resolve().parent.parent / "parts" / "ch12.tex").read_text(encoding="utf-8")
assert "{1.1*cos(\\x*90)}" in tex and "0.75*sin(\\x*45)" in tex
assert len(re.findall(r"plot\[domain=0:300", tex)) == 2 and "(-1.1,-1.1)--(1.1,1.1)" in tex  # 直線偏光は両向きの線分

# 演習12.1と12.5(1)の数値
lam = 3.0e8 / 100e6
close(lam, 3.0, 1e-12, "A1 lambda")
close(3.0 / 3.0e8, 1.0e-8, 1e-12, "A1 B")
close(3.0 ** 2 / (2 * 377), 1.2e-2, 1e-2, "A1 I")
F = 2 * 1.4e3 * 100 / 3.0e8
close(F / 9.3e-4, 1, 1e-2, "B1 F")
close((F / 1.0) / 6e-3 / 0.16, 1, 3e-2, "B1 ratio")
# 太陽光：2乗平均の平方根
close(np.sqrt(376.73 * 1361) / 7.2e2, 1, 1e-2, "rms")


# 群速度が c を超える点（ローレンツ模型）
def _n(xv):
    return np.real(np.sqrt(1 + 0.5 / (1 - xv * xv - 0.1j * xv)))


vg097 = 1 / (_n(0.97) + 0.97 * (_n(0.97 + 1e-6) - _n(0.97 - 1e-6)) / 2e-6)
close(vg097, 2.7, 1e-2, "vg>c")

# TE の横成分の解き出しと TM 波の場（c=1）
_x, _y, _z, _w, _b = sp.symbols("x y z w b")
_Ex, _Ey, _Bx, _By = sp.symbols("Ex Ey Bx By")
_dx, _dy = sp.symbols("dxBz dyBz")
_sol = sp.solve([-sp.I * _b * _Ey - sp.I * _w * _Bx, sp.I * _b * _Ex - sp.I * _w * _By,
                 _dy - sp.I * _b * _By + sp.I * _w * _Ex, sp.I * _b * _Bx - _dx + sp.I * _w * _Ey],
                [_Ex, _Ey, _Bx, _By])
_kc2 = _w ** 2 - _b ** 2
for var, val in [(_Ex, sp.I * _w * _dy / _kc2), (_Ey, -sp.I * _w * _dx / _kc2),
                 (_Bx, sp.I * _b * _dx / _kc2), (_By, sp.I * _b * _dy / _kc2)]:
    assert sp.simplify(_sol[var] - val) == 0
_p, _q = sp.symbols("p q", positive=True)
_psi = sp.sin(_p * _x) * sp.sin(_q * _y)
_bt = sp.sqrt(_w ** 2 - _p ** 2 - _q ** 2)
_ph = sp.exp(sp.I * _bt * _z)
_k2 = _p ** 2 + _q ** 2
_E = sp.Matrix([sp.I * _bt / _k2 * sp.diff(_psi, _x), sp.I * _bt / _k2 * sp.diff(_psi, _y), _psi]) * _ph
_B = sp.Matrix([-sp.I * _w / _k2 * sp.diff(_psi, _y), sp.I * _w / _k2 * sp.diff(_psi, _x), 0]) * _ph


def _curl(V):
    return sp.Matrix([sp.diff(V[2], _y) - sp.diff(V[1], _z), sp.diff(V[0], _z) - sp.diff(V[2], _x),
                      sp.diff(V[1], _x) - sp.diff(V[0], _y)])


assert sp.simplify(_curl(_E) - sp.I * _w * _B) == sp.zeros(3, 1)
assert sp.simplify(_curl(_B) + sp.I * _w * _E) == sp.zeros(3, 1)
assert sp.simplify(sum(sp.diff(_E[i], v) for i, v in enumerate((_x, _y, _z)))) == 0

print("check_ch12: すべて合格")
