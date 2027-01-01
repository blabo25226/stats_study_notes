"""PH2 第1章の本文・解答の数値、反例、恒等式を、本文の式とは別の方法も使って確かめる。不一致なら非0で終わる。"""
import itertools

import numpy as np
from scipy import integrate

rng = np.random.default_rng(20261226)  # 恒等式を調べる点の選び方にだけ使う
e, me, mp = 1.602176634e-19, 9.1093837139e-31, 1.67262192595e-27
eps0, mu0, G = 8.8541878188e-12, 1.25663706127e-6, 6.67430e-11
c = 299792458.0


def close(a, b, rel):
    assert abs(a - b) <= rel * abs(b), (a, b)


def num_jac(f, x, h=1e-5):
    return np.array([(f(x + h * d) - f(x - h * d)) / (2 * h) for d in np.eye(len(x))]).T  # J[i,j]=df_i/dx_j


def div(f, x):
    return np.trace(num_jac(f, x))


def curl(f, x):
    J = num_jac(f, x)
    return np.array([J[2, 1] - J[1, 2], J[0, 2] - J[2, 0], J[1, 0] - J[0, 1]])


# 定数
close(mu0, 4e-7 * np.pi, 1e-9)
assert mu0 != 4e-7 * np.pi
close(1 / (mu0 * c**2), eps0, 1e-9)

# 例題: 円運動（軌道を数値積分して向きと半径を確かめる）
B, u = 5.0e-5, 1.0e6
w = e * B / me
close(w, 8.8e6, 0.01)
close(u / w, 0.11, 0.05)
close(w / 2 / np.pi, 1.4e6, 0.01)


def rhs(t, y):
    x, v = y[:3], y[3:]
    return np.r_[v, (-e / me) * np.cross(v, [0, 0, B])]


T = 2 * np.pi / w
sol = integrate.solve_ivp(rhs, (0, T), [0, 0, 0, u, 0, 0], rtol=1e-10, atol=1e-12, dense_output=True)
assert sol.sol(T / 8)[1] > 0  # 電子は +z から見て左回り
close(np.ptp(sol.sol(np.linspace(0, T, 400))[0]) / 2, u / w, 1e-3)

# 命題1.2: 2つの平行でない速度の行列は階数3
def cross_mat(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])  # v x B = M B


v1, v2 = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
assert np.allclose(cross_mat(v1) @ [2, 3, 5], np.cross(v1, [2, 3, 5]))
assert np.linalg.matrix_rank(np.vstack([cross_mat(v1), cross_mat(v2)])) == 3
assert np.linalg.matrix_rank(np.vstack([cross_mat(v1), cross_mat(3 * v1)])) == 2

# 点電荷の場の流束（原点を含む球面）。発散は原点の外で0
Ep = lambda x: x / np.linalg.norm(x) ** 3 / (4 * np.pi)
for R in (0.3, 2.0):
    flux = integrate.dblquad(lambda th, ph: Ep(R * np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)]))
                             @ np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)]) * R**2 * np.sin(th),
                             0, 2 * np.pi, 0, np.pi)[0]
    close(flux, 1.0, 1e-8)
for _ in range(5):
    x = rng.uniform(0.5, 1.5, 3)
    assert abs(div(Ep, x)) < 1e-7

# 反例: 二重層（面の上下の電位の跳び tau(x)/eps0 から接線の電場が跳ぶ）: 有限の d の円板積分ではなく2次元の帯電で確認
def phi_dl(x, z, d, L=400.0):
    tau = lambda s: np.exp(-s**2)
    k = lambda s: tau(s) / d * (-np.log((x - s) ** 2 + (z - d / 2) ** 2) + np.log((x - s) ** 2 + (z + d / 2) ** 2)) / (4 * np.pi)
    return integrate.quad(k, -8, 8, points=[x], limit=500)[0]


d, z, x0, h = 1e-3, 2e-2, 0.7, 1e-4
jump_Ex = -(((phi_dl(x0 + h, z, d) - phi_dl(x0 - h, z, d)) - (phi_dl(x0 + h, -z, d) - phi_dl(x0 - h, -z, d))) / (2 * h))
dtau = -2 * x0 * np.exp(-x0**2)
close(jump_Ex, -dtau, 0.1)  # eps0=1。0 でないことと大きさ

# 例1.6 と定理1.5・1.7の反例（差分で発散と回転を計算）
a, al, rho0 = 0.7, 1.3, 2.0
for _ in range(5):
    x = rng.uniform(-1, 1, 3); t = rng.uniform(0.1, 1)
    E = lambda y: (rho0 - al * t) * y / 3
    J = lambda y: al * y / 3
    close(div(E, x), rho0 - al * t, 1e-6)
    close(div(J, x), al, 1e-6)
    dEdt = -al * x / 3
    assert np.allclose(J(x) + dEdt, 0) and np.allclose(curl(E, x), 0, atol=1e-8)
    E1 = lambda y: np.array([a * y[0], 0, 0])
    assert np.allclose(curl(E1, x), 0) and abs(div(E1, x) - a) < 1e-8
    E2 = lambda y: np.array([-a * y[0] * t, 0, 0])
    assert np.allclose(curl(E2, x), 0) and abs(div(E2, x) + a * t) < 1e-8
    H = lambda y: np.array([y[0], -y[1], 0])
    assert abs(div(H, x)) < 1e-8 and np.allclose(curl(H, x), 0, atol=1e-8)

# リウヴィルの証明の積分: int |y_i| K = 2 sqrt(t/pi)
for t in (0.2, 3.0):
    val = integrate.quad(lambda y: abs(y) * np.exp(-y**2 / (4 * t)) / np.sqrt(4 * np.pi * t), -np.inf, np.inf)[0]
    close(val, 2 * np.sqrt(t / np.pi), 1e-7)

# 静電場: rho=rho0(1-r^2)^4 の電位を2通り（ガウスの法則の積分と、遠方の 1/r）で、差分で -lap phi = rho
rho = lambda r: (1 - r * r) ** 4 if r < 1 else 0.0
Q = lambda r: integrate.quad(lambda s: 4 * np.pi * s * s * rho(s), 0, min(r, 1))[0]
Er = lambda r: Q(r) / (4 * np.pi * r * r)
for r in (0.4, 0.8, 1.7):
    hh = 1e-4
    lapE = ((r + hh) ** 2 * Er(r + hh) - (r - hh) ** 2 * Er(r - hh)) / (2 * hh * r * r)
    assert abs(lapE - rho(r)) < 1e-6
    # ニュートン・ポテンシャル（球殻の重ね合わせ）と E の積分の一致
    newton = integrate.quad(lambda s: rho(s) * s * s / max(r, s), 0, 1, points=[min(r, 0.999)])[0]
    close(newton, integrate.quad(Er, r, np.inf)[0], 1e-7)

# 例題: 力の比
ratio = 8.988e9 * 1.602e-19**2 / (6.674e-11 * 9.109e-31 * 1.673e-27)
close(ratio, 2.27e39, 0.003)
close(e**2 / (4 * np.pi * eps0) / (G * me * mp), ratio, 0.003)

# 定在波の例: 4本の式（差分）と誤差の展開
k, E0, ell = 2.0, 1.0, 1.0
om = k  # c=1
Ey = lambda x, t: E0 * np.sin(k * x) / np.sin(k * ell) * np.cos(om * t)
Bz = lambda x, t: -E0 * np.cos(k * x) / np.sin(k * ell) * np.sin(om * t)
h = 1e-5
for x, t in itertools.product((0.2, 0.7), (0.3, 1.1)):
    close((Ey(x + h, t) - Ey(x - h, t)) / (2 * h), -(Bz(x, t + h) - Bz(x, t - h)) / (2 * h), 1e-7)
    close(-(Bz(x + h, t) - Bz(x - h, t)) / (2 * h), (Ey(x, t + h) - Ey(x, t - h)) / (2 * h), 1e-7)
for kl in (0.2, 0.05):
    ratio_mid = np.sin(kl / 2) / np.sin(kl) / 0.5
    close(ratio_mid - 1, kl**2 / 8, 0.01)
    close(kl / np.sin(kl) - 1, kl**2 / 6, 0.01)

# 身近な大きさ
C = 3.00e8
close(2 * np.pi * 50 * 10 / C, 1.0e-5, 0.06)
close(2 * np.pi * 2e9 * 0.1 / C, 4.2, 0.01)
close(2 * np.pi * 1e3 * 1 / C, 2.1e-5, 0.01)
close(2 * np.pi * 1e3 * 80 * 8.85e-12 / 1, 4e-6, 0.15)
close(4e-7 * np.pi * 6e7 * 1e-4 * 2 * np.pi * 50, 2.4, 0.05)

# 演習
q, vu = 2.0e-9, 1.0e5
E = np.array([0, 0, 2.0e3]); Bv = np.array([0, 1.0e-2, 0])
assert np.allclose(q * E, [0, 0, 4e-6])
assert np.allclose(q * (E + np.cross([vu, 0, 0], Bv)), [0, 0, 6e-6])
assert np.allclose(q * (E + np.cross([0, vu, 0], Bv)), [0, 0, 4e-6])
E3 = 1e-6 / (2 * 8.9e-12); q3 = 6e-7 * 10 / E3
close(q3, 1e-10, 0.1); close(q3 / 1.6e-19, 7e8, 0.05)
close(4e-7 * np.pi * 1.0 / (2 * np.pi * 0.05), 4.0e-6, 1e-9)
om = 2 * np.pi * 2.45e9
close(om * 0.1 * 8.9 / 3e8, 46, 0.01); close(om * 80 * 8.9e-12, 11, 0.01)

# 一様帯電球の電位
a, r0, ep = 1.3, 0.8, 1.0
Ein = lambda r: r0 * r / (3 * ep) if r <= a else r0 * a**3 / (3 * ep * r * r)
for r in (0.5, 1.0):
    close(integrate.quad(Ein, r, a)[0] + integrate.quad(Ein, a, np.inf)[0], r0 * (3 * a * a - r * r) / (6 * ep), 1e-8)

# ポインティングの恒等式（任意の滑らかな場を式に入れて J を定め、差分で確かめる）。eps0=mu0=1
Ef = lambda x, t: np.array([np.sin(x[1] + t), np.cos(x[2] * t), x[0] * x[1] + t])
Bf = lambda x, t: np.array([x[2] ** 2 - t, np.sin(x[0]) * t, np.cos(x[1])])
for _ in range(3):
    x = rng.uniform(-1, 1, 3); t = 0.4; h = 1e-5
    dE = (Ef(x, t + h) - Ef(x, t - h)) / (2 * h)
    # ファラデーをみたす B を使うため dB は curl E から定める
    dB = -curl(lambda y: Ef(y, t), x)
    J = curl(lambda y: Bf(y, t), x) - dE
    du = Ef(x, t) @ dE + Bf(x, t) @ dB
    dS = div(lambda y: np.cross(Ef(y, t), Bf(y, t)), x)
    assert abs(du + dS + J @ Ef(x, t)) < 1e-6

# 演習1.9の反例の平面波
f = lambda s: s**2 if s < 0 else 0.0
x, t, h = 0.2, 0.5, 1e-5
close((f(x + h - t) - f(x - h - t)) / (2 * h), -(f(x - t - h) - f(x - t + h)) / (2 * h), 1e-8)
assert f(0.5) == 0 and f(x - t) != 0

# 反例(H3): 面の上下で一様な接線電場。長方形の周回積分は0でなく、円柱の流束は0
a_, L_ = 0.7, 1.3
assert np.isclose(abs(-a_ * L_ - a_ * L_), 2 * a_ * L_)
assert np.allclose(np.cross([0, 0, 1], np.array([-a_, 0, 0]) - np.array([a_, 0, 0])), [0, -2 * a_, 0])
assert abs(integrate.quad(lambda th: -a_ * np.cos(th), 0, 2 * np.pi)[0]) < 1e-12


# 演習1.10: 導体を入れた板の間。厳密解、差分法、1%の境界
def err_exact(a, b):
    Kl = a * np.sqrt(1 + 1j / b)
    xi = np.linspace(0, 1, 2001)
    return np.max(np.abs(np.sin(Kl * xi) / np.sin(Kl) - xi))


def fd_solution(a, b, n):
    h = 1.0 / n
    K2 = a * a * (1 + 1j / b)
    M = np.diag(np.full(n - 1, -2 / h**2 + K2)) + np.diag(np.full(n - 2, 1 / h**2), 1) + np.diag(np.full(n - 2, 1 / h**2), -1)
    rhs_ = np.zeros(n - 1, complex)
    rhs_[-1] = -1 / h**2
    return np.arange(1, n) * h, np.linalg.solve(M, rhs_)


for a, b in ((0.39, 100), (0.33, 1), (0.04, 0.01), (1.0, 0.1)):
    Kl = a * np.sqrt(1 + 1j / b)
    es = []
    for n in (50, 100):
        xi, F = fd_solution(a, b, n)
        es.append(np.max(np.abs(F - np.sin(Kl * xi) / np.sin(Kl))))
    assert es[1] < 1e-3 and 1.8 < np.log2(es[0] / es[1]) < 2.2, (a, b, es)
for b in (1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0):
    lo, hi = 1e-5, 1.5
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if err_exact(mid, b) < 0.01 else (lo, mid)
    approx = np.sqrt(0.09 * np.sqrt(3)) * (1 + 1 / b**2) ** -0.25
    close(lo, approx, 0.02)
    # 境界の外側（大きい a）に誤差1%以下の離れた領域がないことを格子で確かめる
    assert all(err_exact(a, b) > 0.01 for a in np.linspace(1.02 * lo, 10, 400))
assert all(err_exact(a, 1e8) > 0.01 for a in np.linspace(0.41, 10, 400))
close(np.sqrt(0.09 * np.sqrt(3)), 0.39, 0.02)
close(np.sqrt(0.06), 0.245, 0.01)

# 身近な大きさ（神経）と例の直線の解
close(4e-7 * np.pi * 1 * 2 * np.pi * 1e3 * 1, 8e-3, 0.02)

print("check_ch01: all passed")
