"""第3章の本文と解答の数値・恒等式・反例を、本文の式を写すのとは別の方法で確かめる。

不一致があれば assert で非0終了する。
"""
import math

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import minimize_scalar

PI = math.pi
HBAR = 6.62607015e-34 / (2 * PI)
ME = 9.1093837015e-31
EV = 1.602176634e-19


def close(a, b, rel=1e-6, ab=1e-9):
    assert np.allclose(a, b, rtol=rel, atol=ab), (a, b)


def cquad(f, a, b, **kw):
    kw.setdefault("limit", 400)
    return (quad(lambda x: np.real(f(x)), a, b, **kw)[0]
            + 1j * quad(lambda x: np.imag(f(x)), a, b, **kw)[0])


def ip(f, g, a, b):
    return cquad(lambda x: np.conj(f(x)) * g(x), a, b)


def D(f, h=1e-5):
    return lambda x: (f(x + h) - f(x - h)) / (2 * h)


# (1) 非有界：ノルム
for n in (1, 10, 100):
    v = quad(lambda x: x * x, n, n + 1)[0]
    assert v >= n * n
# 近似固有関数 ||(x-lam)psi_n||^2 = 1/(3 n^2)
for n in (3, 50):
    lam = 0.7
    close(quad(lambda x: (x - lam) ** 2 * n, lam, lam + 1 / n)[0], 1 / (3 * n * n))
# ヴィーラント：交換子の恒等式を、多項式の空間の行列（微分 i d/dx と掛け算 x）で確かめる
N = 30
Dm = np.diag(np.arange(1, N, dtype=float), 1)       # x^k の係数に対する微分
Xm = np.diag(np.ones(N - 1), -1)                    # x を掛ける
A = 1j * Dm
for n in range(1, 6):
    lhs = A @ np.linalg.matrix_power(Xm, n) - np.linalg.matrix_power(Xm, n) @ A
    rhs = 1j * n * np.linalg.matrix_power(Xm, n - 1)
    close(lhs[:, : N - n - 1], rhs[:, : N - n - 1])
rng = np.random.default_rng(7)
Ar, Br = rng.normal(size=(5, 5)), rng.normal(size=(5, 5))
C = Ar @ Br - Br @ Ar
for n in (1, 2, 4):
    close(Ar @ np.linalg.matrix_power(Br, n) - np.linalg.matrix_power(Br, n) @ Ar,
          sum(np.linalg.matrix_power(Br, j) @ C @ np.linalg.matrix_power(Br, n - 1 - j) for j in range(n)))
    assert np.linalg.norm(np.linalg.matrix_power(Br, n), 2) <= np.linalg.norm(Br, 2) ** n * (1 + 1e-12)


# (4) 交換関係、不確定性の等号条件、平面波に近い波束
def gauss(s, x0, p0):
    return lambda x: (2 * PI * s * s) ** -0.25 * np.exp(-(x - x0) ** 2 / (4 * s * s) + 1j * p0 * x)


psi = lambda x: (1 + x + 1j * x * x) * np.exp(-x * x / 2)
xp = lambda x: x * (-1j) * D(psi)(x)
px = lambda x: -1j * D(lambda y: y * psi(y))(x)
for x in (-1.3, 0.2, 2.1):
    close(xp(x) - px(x), 1j * psi(x), rel=1e-6, ab=1e-7)


def sigmas(f, a=-40, b=40):
    n = ip(f, f, a, b).real
    ex = ip(f, lambda x: x * f(x), a, b).real / n
    sx = math.sqrt(ip(f, lambda x: (x - ex) ** 2 * f(x), a, b).real / n)
    pf = lambda x: -1j * D(f)(x)
    ep = ip(f, pf, a, b).real / n
    sp = math.sqrt(ip(pf, pf, a, b).real / n - ep ** 2)
    return sx, sp


for s, x0, p0 in ((0.7, 0.4, 1.5), (1.6, -1.0, 0.0)):
    sx, sp = sigmas(gauss(s, x0, p0))
    close([sx, sp], [s, 1 / (2 * s)], rel=1e-6)
    # 等号条件 (p - p0)psi = i mu (x - x0)psi, mu = 1/(2 s^2)
    g = gauss(s, x0, p0)
    for x in (-0.5, 1.1):
        close(-1j * D(g)(x) - p0 * g(x), 1j / (2 * s * s) * (x - x0) * g(x), ab=1e-7)
sx, sp = sigmas(lambda x: 1 / np.cosh(x))
close(sx * sp, PI / 6, rel=1e-6)
g0 = lambda x: PI ** -0.25 * np.exp(-x * x / 2)
k = 2.0
for n in (1, 5, 20):
    chi = lambda x, n=n: n ** -0.5 * g0(x / n) * np.exp(1j * k * x)
    r = lambda x, n=n, chi=chi: -1j * D(chi)(x) - k * chi(x)
    close(math.sqrt(ip(r, r, -12 * n, 12 * n).real), math.sqrt(0.5) / n, rel=1e-5)

# (5) 境界項、不足指数、固有値
f = lambda x: 1 + 2j * x - x ** 3
g = lambda x: np.exp(1j * x) + x * x
lhs = ip(f, lambda x: -1j * D(g)(x), 0, 1) - ip(lambda x: -1j * D(f)(x), g, 0, 1)
close(lhs, -1j * (np.conj(f(1)) * g(1) - np.conj(f(0)) * g(0)), ab=1e-7)
for sign, expo in ((+1, -1), (-1, +1)):  # -i psi' = sign*i psi
    sol = solve_ivp(lambda x, y: [1j * (sign * 1j) * y[0]], (0, 1), [1 + 0j], rtol=1e-11, atol=1e-13)
    close(sol.y[0, -1], math.exp(expo), rel=1e-8)
# 半直線の L^2：打ち切り積分が収束するのは e^{-x} だけ
I_minus = [quad(lambda x: math.exp(-2 * x), 0, R)[0] for R in (10, 20)]
I_plus = [quad(lambda x: math.exp(2 * x), 0, R)[0] for R in (10, 20)]
assert abs(I_minus[1] - I_minus[0]) < 1e-8 and I_plus[1] > 1e6 * I_plus[0]
# 固有値：境界条件の関数 e^{i lam} - e^{i theta} の零点を、区間ごとに |.| を最小化して探す
for theta in (0.0, PI, 2.2):
    found = []
    for lo in np.arange(-14, 14, 1.0):
        r = minimize_scalar(lambda lam: abs(np.exp(1j * lam) - np.exp(1j * theta)) ** 2,
                            bounds=(lo, lo + 1), method="bounded", options={"xatol": 1e-11})
        if r.fun < 1e-12 and not any(abs(r.x - v) < 1e-5 for v in found):
            found.append(r.x)
    exact = [theta + 2 * PI * n for n in range(-5, 6) if -14 <= theta + 2 * PI * n <= 14]
    close(sorted(found), sorted(exact), ab=1e-5)

# (6) 角と角運動量
n_phi = lambda x: 1 / (2 * PI)
mean = quad(lambda x: x * n_phi(x), 0, 2 * PI)[0]
sd = math.sqrt(quad(lambda x: (x - mean) ** 2 * n_phi(x), 0, 2 * PI)[0])
close([sd, mean], [PI / math.sqrt(3), PI])
close(sd, 1.81, rel=0, ab=0.005)          # 本文の表示値の丸めの確認（絶対誤差）
u = lambda x: (1 + np.exp(1j * x) * (0.5 - 0.3j) + 0.2 * np.exp(-2j * x)) / math.sqrt(2 * PI * (1 + 0.34 + 0.04))
close(ip(u, u, 0, 2 * PI), 1)
lhs = (ip(lambda x: x * u(x), lambda x: -1j * D(u)(x), 0, 2 * PI)
       - ip(lambda x: -1j * D(u)(x), lambda x: x * u(x), 0, 2 * PI))
close(lhs, 1j * (1 - 2 * PI * abs(u(0)) ** 2), ab=1e-6)
# 周期でない psi の反例
h = lambda x: math.sqrt(3 / (8 * PI ** 3)) * x
close(quad(lambda x: h(x) ** 2, 0, 2 * PI)[0], 1)
m1 = quad(lambda x: x * h(x) ** 2, 0, 2 * PI)[0]
s_phi = math.sqrt(quad(lambda x: (x - m1) ** 2 * h(x) ** 2, 0, 2 * PI)[0])
r = minimize_scalar(lambda c: quad(lambda x: abs(-1j * math.sqrt(3 / (8 * PI ** 3)) - c * h(x)) ** 2, 0, 2 * PI)[0])
s_L = math.sqrt(r.fun)
close([s_phi, s_L], [math.sqrt(3 / 20) * PI, math.sqrt(3) / (2 * PI)], rel=1e-6)
close(s_phi * s_L, 3 / math.sqrt(80), rel=1e-6)
assert s_phi * s_L < 0.5 and abs(s_phi * s_L - 0.34) < 0.005

# (7) 平行移動の生成作用素の符号：FFT で exp(-i a k) が右へずらすこと
L, NX = 40.0, 4096
X = np.linspace(-L, L, NX, endpoint=False)
K = 2 * PI * np.fft.fftfreq(NX, X[1] - X[0])
f0 = lambda x: np.exp(-(x - 1) ** 2) * np.exp(0.5j * x)
a = 0.8
shifted = np.fft.ifft(np.exp(-1j * a * K) * np.fft.fft(f0(X)))
close(shifted, f0(X - a), ab=1e-9)
a = 1e-4
gen = (np.fft.ifft(np.exp(-1j * a * K) * np.fft.fft(f0(X))) - f0(X)) / a
close(gen, -D(f0)(X), rel=1e-2, ab=1e-3)
# ワイルの関係 U(s)V(t)=e^{ist}V(t)U(s)、U(s)psi(x)=psi(x+s)
s, t = 0.6, 1.3
U = lambda f: (lambda x: f(x + s))
V = lambda f: (lambda x: np.exp(1j * t * x) * f(x))
close(U(V(f0))(X), np.exp(1j * s * t) * V(U(f0))(X))

# (8) -d^2/dx^2 の固有値（有限差分）
n = 2000
h_ = 1 / n
d = 2 * np.ones(n - 1) / h_ ** 2
e = -np.ones(n - 2) / h_ ** 2
ev = eigh_tridiagonal(d, e, select="i", select_range=(0, 3))[0]
close(ev, [PI ** 2 * m * m for m in (1, 2, 3, 4)], rel=1e-4)
# ノイマン（中点格子）
d = 2 * np.ones(n) / h_ ** 2
d[0] = d[-1] = 1 / h_ ** 2
ev = eigh_tridiagonal(d, -np.ones(n - 1) / h_ ** 2, select="i", select_range=(0, 3))[0]
close(ev, [PI ** 2 * m * m for m in (0, 1, 2, 3)], rel=1e-4, ab=1e-4)
# 周期
m = 600
P = (2 * np.eye(m) - np.eye(m, k=1) - np.eye(m, k=-1)) * m * m
P[0, -1] = P[-1, 0] = -m * m
ev = np.linalg.eigvalsh(P)[:5]
close(ev, [0, 4 * PI ** 2, 4 * PI ** 2, 16 * PI ** 2, 16 * PI ** 2], rel=1e-3, ab=1e-6)

# 本文の数値
sp = HBAR / (2 * 1e-10)
close(sp, 5.3e-25, rel=1e-2)
close(sp / ME, 5.8e5, rel=1e-2)
close(HBAR / (2 * 1e-6) / 1e-15, 5e-14, rel=6e-2)
E1 = HBAR ** 2 * PI ** 2 / (2 * ME * 1e-18)
close([E1, E1 / EV, 4 * E1 / EV], [6.0e-20, 0.38, 1.5], rel=1.2e-2)

# 演習
# A1
kap = 1.7
close(quad(lambda x: 2 * kap * math.exp(-2 * kap * x), 0, 1 / kap)[0], 1 - math.exp(-2))
assert round(1 - math.exp(-2), 4) == 0.8647
ft = lambda k: cquad(lambda x: math.sqrt(2 * kap) * np.exp(-kap * x - 1j * k * x), 0, 40) / math.sqrt(2 * PI)
for k in (0.0, 1.0, -2.5):
    close(abs(ft(k)) ** 2, kap / (PI * (kap ** 2 + k ** 2)), rel=1e-6)
close(quad(lambda k: abs(ft(k)) ** 2, -kap, kap)[0], 0.5)
# A2
for nn in (-3, 0, 2):
    c = ip(lambda x: np.exp(1j * (2 * nn + 1) * PI * x), lambda x: 1.0, 0, 1)
    close(abs(c) ** 2, 4 / (PI * (2 * nn + 1)) ** 2)
M_ = 200000
close(2 * sum(4 / (PI * (2 * j + 1)) ** 2 for j in range(M_)), 1, ab=1e-5)
close(4 / PI ** 2, 0.405, rel=2e-3)
# A3（問題文の丸めた定数）
E1q = (1.055e-34) ** 2 * PI ** 2 / (2 * 9.11e-31 * (5.0e-10) ** 2)
close([E1q, E1q / 1.602e-19], [2.41e-19, 1.505], rel=2e-3)
dE = 3 * E1q / 1.602e-19                  # 丸める前の値から波長を出す
close([4 * E1q / 1.602e-19, dE], [6.02, 4.516], rel=0, ab=0.005)
close(1240 / dE, 275, rel=0, ab=0.5)
# B1
s, beta = 0.8, 0.9
f = lambda x: (2 * PI * s * s) ** -0.25 * np.exp(-x * x / (4 * s * s) + 0.5j * beta * x * x)
sx, spp = sigmas(f)
cov = ip(lambda x: x * f(x), lambda x: -1j * D(f)(x), -20, 20)
close([sx, spp ** 2], [s, s * s * (beta ** 2 + 1 / (4 * s ** 4))], rel=1e-5)
close([cov.real, cov.imag], [beta * s * s, 0.5], rel=1e-5)
close(sx * spp, 0.5 * math.sqrt(1 + 4 * beta ** 2 * s ** 4), rel=1e-5)
close((sx * spp) ** 2, cov.real ** 2 + 0.25, rel=1e-5)
# B2：V(a)* が左へのずらしであること
va = lambda fn, a: (lambda x: fn(x - a) if x > a else 0.0)
u1 = lambda x: x * math.exp(-x)
u2 = lambda x: math.exp(-(x - 2) ** 2)
a = 0.7
close(quad(lambda x: u1(x) * va(u2, a)(x), 0, 40, points=[a])[0],
      quad(lambda x: u1(x + a) * u2(x), 0, 40)[0])
# B3
close(1 / math.sqrt(2 * PI), 0.399, rel=1e-3)
close((0.399 / 0.80) * (0.399 / 0.40), 0.4975, rel=1e-3)
# C1
for alpha in (2 + 1j, np.exp(0.4j), 0.3):
    for nn in (0, 1, -2):
        lam = np.angle(alpha) - 1j * math.log(abs(alpha)) + 2 * PI * nn
        close(np.exp(1j * lam), alpha)
    phi1 = 1.0 + 0.5j
    phi0 = np.conj(alpha) * phi1
    for p0 in (1.0, 0.3 - 1j):
        close(np.conj(phi1) * alpha * p0 - np.conj(phi0) * p0, 0, ab=1e-12)
# C2
u = lambda x: (1 + np.cos(x)) / math.sqrt(3 * PI)
m_ = lambda g_: quad(lambda x: g_(x) * u(x) ** 2, 0, 2 * PI)[0]
close(m_(lambda x: 1), 1)
s_sin = math.sqrt(m_(lambda x: math.sin(x) ** 2) - m_(math.sin) ** 2)
du = lambda x: -math.sin(x) / math.sqrt(3 * PI)
s_L = math.sqrt(quad(lambda x: du(x) ** 2, 0, 2 * PI)[0])
close([s_sin ** 2, s_L ** 2, m_(math.cos)], [5 / 12, 1 / 3, 2 / 3])
close(s_sin * s_L, math.sqrt(5) / 6)
assert s_sin * s_L >= 0.5 * abs(m_(math.cos))

# D1：有限の井戸の偶の基底状態。k tan(ka/2)=kappa（a=1、hbar^2/2m=1）で端の値が 0 に近づく
from scipy.optimize import brentq
edge = []
for V0 in (1e4, 1e8):
    k = brentq(lambda k: k * math.tan(k / 2) - math.sqrt(V0 - k * k), 1e-6, PI - 1e-9)
    norm = 0.5 + math.sin(k) / (2 * k) + math.cos(k / 2) ** 2 / math.sqrt(V0 - k * k)
    edge.append(math.cos(k / 2) / math.sqrt(norm))
    assert abs(k - PI) < 10 / math.sqrt(V0)
close(edge[0] / edge[1], 100, rel=3e-2)

# 中点差分の固有値は (2/h) tan(kh/2)、k = theta + 2 pi n（N は奇数）
for theta in (0.0, 1.0, 2.5):
    N_ = 9
    h_ = 1 / N_
    S = np.diag(np.ones(N_ - 1, complex), 1)
    S[-1, 0] = np.exp(1j * theta)
    M = (2 / h_) * (-1j) * (S - np.eye(N_)) @ np.linalg.inv(S + np.eye(N_))
    ks = theta + 2 * PI * np.arange(-(N_ // 2), N_ // 2 + 1)
    close(np.sort(np.linalg.eigvals(M).real), np.sort((2 / h_) * np.tan(ks * h_ / 2)), rel=1e-8, ab=1e-8)

# 例題：箱の基底状態の運動量の分布
Lb = 1.7
box = lambda x: math.sqrt(2 / Lb) * math.sin(PI * x / Lb)
dens = lambda k: 4 * PI * Lb * math.cos(k * Lb / 2) ** 2 / (PI ** 2 - (k * Lb) ** 2) ** 2
for k in (0.0, 0.8, -3.0, 7.5):
    ft = cquad(lambda x: box(x) * np.exp(-1j * k * x), 0, Lb) / math.sqrt(2 * PI)
    close(abs(ft) ** 2, dens(k))
close(dens(PI / Lb * (1 + 1e-5)), Lb / (4 * PI), rel=1e-4)
close(dens(0), 4 * Lb / PI ** 3)
close(4 / PI ** 3, 0.129, rel=0, ab=0.0005)
# 全確率（|k|>R の裾は (L k)^{-4} で評価できる）と <k^2>=(pi/L)^2
R = 2000.0
total = 2 * sum(quad(dens, a_, a_ + 20, limit=200)[0] for a_ in np.arange(0, R, 20))
close(total, 1, rel=0, ab=1e-6)
close(quad(lambda x: (math.sqrt(2 / Lb) * PI / Lb * math.cos(PI * x / Lb)) ** 2, 0, Lb)[0], (PI / Lb) ** 2)

# A1：x^2 の期待値
close(quad(lambda x: x * x * 2 * 1.7 * math.exp(-2 * 1.7 * x), 0, np.inf)[0], 1 / (2 * 1.7 ** 2))

# C1：psi=1+(alpha-1)x が A_alpha^* の定義域に入るのは |alpha|=1 のときだけ
for alpha, ok in ((np.exp(0.9j), True), (0.0, False), (0.5, False), (2j, False)):
    psi0, psi1 = 1.0, alpha
    assert np.isclose(psi0, np.conj(alpha) * psi1) == ok

# D1：偶の基底状態と端の値、ディリクレへの近づき方（z = ka/2、cos z = z/z0）
for z0, ratio in ((5, 0.692), (50, 0.961), (500, 0.996)):
    z = brentq(lambda z: z + math.asin(z / z0) - PI / 2, 0, min(z0, PI / 2))
    close((2 * z / PI) ** 2, ratio, rel=0, ab=0.0005)


def robin_well(gam, q0):
    """a=1, hbar^2/2m=1。偶の最低の k^2（負なら k は虚数）。V0=q0^2。"""
    def F(E):
        q = math.sqrt(q0 ** 2 - E)
        if E > 0:
            k = math.sqrt(E)
            return k * math.tan(k / 2) - (gam + q - q0)
        m = math.sqrt(-E)
        return -m * math.tanh(m / 2) - (gam + q - q0)
    return brentq(F, 1e-9, PI ** 2 - 1e-6) if gam > 0 else brentq(F, -100, -1e-9)


for gam, vals, lim in ((2, (2.805, 2.945, 2.959, 2.961), 2.961), (-2, (-4.839, -5.645, -5.745, -5.756), -5.757)):
    got = [robin_well(gam, q0) for q0 in (10, 1e2, 1e3, 1e4)]
    close(got, vals, rel=0, ab=0.0006)
    close(robin_well(gam, 1e7), lim, rel=0, ab=0.0006)
# D1：壁の内側の層。u=sin k(a/2-x) の傾き／値に跳び (gamma-1/d) を引くと -gamma に近づく
for d in (1e-2, 1e-3, 1e-4):
    k, gam = 2.3, 1.4
    inner = -k / math.tan(k * d) - (gam - 1 / d)
    assert abs(inner + gam) < 2 * k * k * d

print("check_ch03: ALL PASS")
