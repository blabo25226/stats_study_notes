"""第3章の本文と解答の数値、有限の反例、恒等式を確かめる。不一致なら非0で終わる。"""
import numpy as np

kB = 1.381e-23
kT = kB * 300


def close(a, b, rel=1e-2, abs_=0.0):
    assert abs(a - b) <= max(rel * abs(b), abs_), (a, b)


def generator(rates_right, rates_left):
    n = len(rates_right)
    Q = np.zeros((n, n))
    for i in range(n):
        Q[i, (i + 1) % n] += rates_right[i]
        Q[i, (i - 1) % n] += rates_left[i]
        Q[i, i] -= rates_right[i] + rates_left[i]
    return Q


def stationary(Q):
    n = len(Q)
    M = np.vstack([Q.T, np.ones(n)])
    return np.linalg.lstsq(M, np.r_[np.zeros(n), 1.0], rcond=None)[0]


# 格子：結び目の率（右へは w_i、左へは w_{i-1}）
def bond(w):
    return generator(w, np.roll(w, 1))


for w, speeds in [([1, 2, 3, 4], [-3, 1, 1, 1]), ([2, 6, 2, 6], [-4, 4, -4, 4])]:
    w = np.array(w, float)
    assert np.allclose(w - np.roll(w, 1), speeds)
    assert np.allclose(stationary(bond(w)), 0.25)
    assert abs(np.sum(w - np.roll(w, 1))) < 1e-12
q = np.array([2, 6, 2, 6], float)
assert np.allclose(stationary(generator(q, q)), [3 / 8, 1 / 8, 3 / 8, 1 / 8])


# 格子の連続極限（演習 C2）
def Dfun(x):
    return 1 + 0.8 * np.sin(x)


def dD(x):
    return 0.8 * np.cos(x)


x0, d = 0.7, 1e-4
for shift, alpha in [(0.0, 0), (0.5, 1), (1.0, 2)]:
    rp, rm = Dfun(x0 + shift * d) / d**2, Dfun(x0 - shift * d) / d**2
    close((rp - rm) * d, alpha * dD(x0), rel=1e-5, abs_=1e-6)
    close((rp + rm) * d**2 / 2, Dfun(x0), rel=1e-5)


# 流れ0の定常密度：J = A p - (D p)' = 0（差分で確認）
def U(x):
    return 1.3 * np.sqrt(x**2 + 1)


x = np.linspace(-3, 3, 13)
e = 1e-5
beta = 0.9
for alpha in [0, 0.5, 1]:
    p = lambda y: Dfun(y) ** (alpha - 1) * np.exp(-beta * U(y))
    A = -beta * Dfun(x) * (U(x + e) - U(x - e)) / (2 * e) + alpha * dD(x)
    J = A * p(x) - (Dfun(x + e) * p(x + e) - Dfun(x - e) * p(x - e)) / (2 * e)
    assert np.max(np.abs(J)) < 1e-8

# 定理の証明の g = G'（y = ∫dx/σ の変数）
sig = lambda y: np.sqrt(2 * Dfun(y))
for alpha in [0, 0.5, 1]:
    G = lambda y: -beta / 2 * U(y) + (alpha - 0.5) * np.log(sig(y))
    Ux = (U(x + e) - U(x - e)) / (2 * e)
    ds = (sig(x + e) - sig(x - e)) / (2 * e)
    g = (-beta * Dfun(x) * Ux + alpha * dD(x)) / sig(x) - ds / 2
    assert np.allclose(g, -beta / 2 * sig(x) * Ux + (alpha - 0.5) * ds, atol=1e-7)
    assert np.allclose(sig(x) * (G(x + e) - G(x - e)) / (2 * e), g, atol=1e-7)

# 壁の模型の数値
D0, r0 = 1.92e-13, 1e-6
D = lambda z: D0 * z / (z + r0)
Dp = lambda z: D0 * r0 / (z + r0) ** 2
close(D(r0), 9.6e-14)
close(Dp(r0), 4.8e-8)
close(np.sqrt(2 * D(r0)), 438e-9)
close((3 * 438 / 48) ** 2, 750)
close(D(3 * r0), 1.44e-13)
close(Dp(3 * r0), 1.2e-8)
close(np.sqrt(2 * D(3 * r0) * 10), 1.70e-6)
close(kT / (2 * r0), 2.07e-15)
close(kT / (20 * r0), 0.207e-15)
F = 4 / 3 * np.pi * r0**3 * 50 * 9.8
close(F, 2.05e-15, rel=0.01)
close(kT / 2.05e-15, 2.02e-6)
# ランソンらの D0 は半径約 1 μm のストークスの値と整合する（η = 0.99e-3 Pa s）
radius = 4.05e-21 / (6 * np.pi * 0.99e-3 * D0)
assert 0.9e-6 < radius < 1.3e-6

# 輪の上の E sin X
xs = np.linspace(0, 2 * np.pi, 200000, endpoint=False)


def Esin(c, power):
    w = (1 + c * np.sin(xs)) ** power
    return np.sum(np.sin(xs) * w) / np.sum(w)


close(Esin(0.8, -1), -0.5, rel=1e-8)
close(Esin(0.8, -0.5), -0.2590, rel=1e-3)
close(Esin(0.6, -2), -0.6, rel=1e-8)
close(Esin(0.6, -1), -1 / 3, rel=1e-8)


# モーメント方程式（演習 A4, B4, B5）を常微分方程式として数値積分
def rk4(f, y, T, n=4000):
    h = T / n
    y = np.array(y, float)
    for _ in range(n):
        k1 = f(y)
        k2 = f(y + h / 2 * k1)
        k3 = f(y + h / 2 * k2)
        k4 = f(y + h * k3)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return y


k, Om, z0 = 1.7, 50.0, 2.0
m, v = rk4(lambda y: np.array([-k * y[0], -2 * k * y[1] + k * y[0] / Om]), [z0, 0], np.log(2) / k)
close(m, z0 / 2, rel=1e-8)
close(v, z0 / (4 * Om), rel=1e-8)
kap, de = 3.0, 1.4
m, v = rk4(lambda y: np.array([kap - de * y[0], -2 * de * y[1] + (kap + de * y[0]) / Om]), [0, 0], 30)
close(m, kap / de, rel=1e-8)
close(v, kap / (de * Om), rel=1e-8)
m = rk4(lambda y: np.array([kap - de * y[0] + de / (4 * Om)]), [0], 30)[0]
close(m, kap / de + 1 / (4 * Om), rel=1e-8)
# 分解だけ、ストラトノビッチ型：平均は 1/(4Ω) へ
m = rk4(lambda y: np.array([-k * y[0] + k / (4 * Om)]), [z0], 30)[0]
close(m, 1 / (4 * Om), rel=1e-6)


# 揺れるばね：ストラトノビッチ型の平均の指数（Gauss の積分で）
def gauss_mean(fun, n=80):
    t, w = np.polynomial.hermite_e.hermegauss(n)
    return np.sum(w * fun(t)) / np.sqrt(2 * np.pi)


th, s, t = 1.3, 0.6, 2.0
for p in [1, 2]:
    lhs = gauss_mean(lambda z: np.exp(p * (-th * t - th * s * np.sqrt(t) * z)))
    rate = -th + th**2 * s**2 / 2 if p == 1 else -2 * th + 2 * th**2 * s**2
    close(lhs, np.exp(rate * t), rel=1e-8)

# 演習 C1：回転を含む σ の余分な項
def sigma(z, rot):
    a = z[0] if rot else 0.0
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return np.diag(z) @ R


def corr(z, rot):
    c = np.zeros(2)
    for j in range(2):
        dz = np.zeros(2)
        dz[j] = e
        ds_ = (sigma(z + dz, rot) - sigma(z - dz, rot)) / (2 * e)
        c += 0.5 * ds_ @ sigma(z, rot)[j]
    return c


z = np.array([1.3, 0.7])
assert np.allclose(corr(z, False), z / 2)
assert np.allclose(corr(z, True), [z[0] / 2, (z[1] + z[0] * z[1]) / 2])
assert np.allclose(sigma(z, True) @ sigma(z, True).T, np.diag(z**2))

# T→0 の反例：D = 1+x^2、U = x^2/(1+x^4)、伊藤型。x = tan(t) で dx/D = dt
tt = (np.arange(2_000_000) + 0.5) * (np.pi / 2) / 2_000_000
xx = np.tan(tt)
for b in [1e2, 1e3, 1e4]:
    w = np.exp(-b * xx**2 / (1 + xx**4))
    close(np.sum(w[xx < 0.5]) / np.sum(w), 0.5, rel=1e-2)

# 論文の η と T = 300 K での D0
close(kT / (6 * np.pi * 0.99e-3 * 1e-6), 2.22e-13)

print("check_ch03: ALL PASS")
