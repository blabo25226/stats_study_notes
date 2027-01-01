"""第5章の本文と解答の数値・恒等式・有限の例を確かめる。不一致なら非0で終わる。

乱数を使う実験は sim_ch05.py に分けてある。ここの計算はすべて決定論的である。
"""
import math

import numpy as np
from scipy.integrate import quad
from scipy.linalg import solve_banded


def Phi(x):
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def phi(x):
    return math.exp(-x * x / 2) / math.sqrt(2 * math.pi)


def close(a, b, tol=1e-8, name=""):
    assert abs(a - b) <= tol, f"{name}: {a} != {b}"


rng = np.random.default_rng(5)  # 恒等式を試す点を選ぶだけに使う

# 5.1 平均のずれ、E Z = 1
for x, th in rng.uniform(-3, 3, (20, 2)):
    close(phi(x) * math.exp(th * x - th * th / 2), phi(x - th), 1e-12, "shift")
close(quad(lambda x: phi(x) * math.exp(2 * x - 2), -12, 16)[0], 1.0, 1e-8, "EZ")

# 例題: E[W_T^2 Z_T] = T + T^2
for T in (0.3, 1.0, 2.5):
    v = quad(lambda w: w * w * math.exp(w - T / 2) * phi(w / math.sqrt(T)) / math.sqrt(T), -30, 40)[0]
    close(v, T + T * T, 1e-7, "reidai")

# 風巻の条件の指数の恒等式
for a, L, q in zip(rng.uniform(0.01, 0.99, 30), rng.normal(0, 3, 30), rng.uniform(0, 5, 30)):
    close(a * L - a * a * q / 2, a * a * (L - q / 2) + a * (1 - a) * L, 1e-10, "kazamaki")
    close(a * (1 - a) / (1 - a * a), a / (1 + a), 1e-12)
    r = 2 * a / (1 + a)
    close(r * (1 - a * a), 2 * a * (1 - a), 1e-12)
    close((1 - r) * (1 - a * a), (1 - a) ** 2, 1e-12)

# ノビコフが必要でない例: Var(int W) = T^3/3、Var/T >= 1 は T >= sqrt(3)
for T in (1.0, math.sqrt(3), 2.0):
    n = 2000
    s = (np.arange(n) + 0.5) * T / n
    var = float(np.minimum.outer(s, s).sum()) * (T / n) ** 2
    close(var, T**3 / 3, 1e-3 * T**3, "var int W")
close((math.sqrt(3) ** 3 / 3) / math.sqrt(3), 1.0, 1e-12)

# 線形増大の定理: E exp(g max B^2) <= 2/sqrt(1-2gT) の右辺の形
for g, T in ((0.1, 1.0), (0.4, 1.0)):
    v = quad(lambda x: math.exp((g * T - 0.5) * x * x) / math.sqrt(2 * math.pi), -60, 60)[0]
    close(v, 1 / math.sqrt(1 - 2 * g * T), 1e-7)


# 反例 1/|B|: E Z_t = 2 Phi(r/sqrt t) - 1（3次元の積分を半径で計算）と図の座標
def mean_Z(t, r=1.0):
    s = math.sqrt(t)

    def dens(rho):  # |x+B_t| の密度、|x| = r
        return rho / (r * s * math.sqrt(2 * math.pi)) * (
            math.exp(-(rho - r) ** 2 / (2 * t)) - math.exp(-(rho + r) ** 2 / (2 * t)))

    return quad(lambda rho: r / rho * dens(rho), 1e-12, r + 14 * s, points=[r])[0]


fig = {0.1: 0.9984, 0.25: 0.9545, 0.5: 0.8427, 1: 0.6827, 1.5: 0.5858, 2: 0.5205, 3: 0.4363, 4: 0.3829}
for t, y in fig.items():
    close(2 * Phi(1 / math.sqrt(t)) - 1, y, 6e-5, "fig inv")
    close(mean_Z(t), 2 * Phi(1 / math.sqrt(t)) - 1, 1e-7, "mean Z")

# 到達時刻の密度: f_mu = f0 exp(...)、総質量 min(1, e^{2 mu x0/sigma^2})
for x0, sig, mu in ((1.0, 1.0, 1.0), (1.0, 1.0, -1.0), (2.0, 0.7, 0.3), (0.5, 1.5, -0.8)):
    f0 = lambda t: x0 / (sig * math.sqrt(2 * math.pi * t**3)) * math.exp(-x0**2 / (2 * sig**2 * t))
    fm = lambda t: f0(t) * math.exp(mu * x0 / sig**2 - mu**2 * t / (2 * sig**2))
    for t in (0.1, 1.0, 3.0):
        ig = x0 / (sig * math.sqrt(2 * math.pi * t**3)) * math.exp(-(x0 - mu * t) ** 2 / (2 * sig**2 * t))
        close(fm(t), ig, 1e-12, "hit density")
    mass = quad(fm, 0, 1)[0] + quad(fm, 1, np.inf, limit=500)[0]
    close(mass, min(1.0, math.exp(2 * mu * x0 / sig**2)), 1e-6, "mass")

# 二次変分が違えば特異の節の例: sigma2 は x<=1 で 1
assert all(1 + max(x - 1, 0) == 1 for x in (-3.0, 0.0, 1.0))


# キャメロン・マーティン: 図の階段、I_n の単調性、ヘリンガー積分
def slopes(n, h=lambda t: t**0.25):
    t = np.linspace(0, 1, 2**n + 1)
    return np.diff(h(t)) * 2**n


for n, vals in ((2, [2.828, 0.535, 0.359, 0.278]),
                (3, [4.757, 0.900, 0.603, 0.467, 0.386, 0.332, 0.293, 0.263])):
    assert np.allclose(slopes(n), vals, atol=6e-4), slopes(n)
I = [float((slopes(n) ** 2).sum() / 2**n) for n in range(1, 16)]
assert all(b >= a for a, b in zip(I, I[1:])) and I[-1] > 100
for n in range(1, 16):
    assert I[n - 1] >= (2.0**-n) ** -0.5 - 1e-9  # 最初の区間だけで delta^{-1/2}
for In in (0.3, 2.0, 9.0):
    s = math.sqrt(In)  # sum Dh Dw / delta ~ N(0, I)
    v = quad(lambda z: math.exp((s * z - In / 2) / 2) * phi(z), -40, 40)[0]
    close(v, math.exp(-In / 8), 1e-8, "hellinger")
close(9 / 16 * quad(lambda t: t**-0.5, 0, 1)[0], 9 / 8, 1e-7)

# 数値実験の表の理論値
p4 = Phi(-4.0)
close(p4, 3.167e-5, 5e-9)
M4 = math.exp(16) * Phi(-8.0)
close(math.sqrt(M4 - p4**2) / p4, 2.124, 5e-4, "relSD")
crude = math.sqrt((1 - p4) / p4)
close(crude, 177.7, 0.05)
assert 6800 < (crude / 2.124) ** 2 < 7200
for steps, val in ((4, 0.51422), (16, 0.45069), (64, 0.43680)):
    h = 1 / steps
    close(h * sum((1 - h) ** (2 * k) for k in range(steps)), val, 5e-6, "Var_h")
exact = (1 - math.exp(-2)) / 2
close(exact, 0.43233, 5e-6)
for steps, err in ((4, 0.0819), (16, 0.0184), (64, 0.0045)):
    h = 1 / steps
    close(h * sum((1 - h) ** (2 * k) for k in range(steps)) - exact, err, 5e-5, "disc")

# M(theta) = E[1{W>c} e^{-theta W + theta^2/2}] = e^{theta^2} P(W > c + theta)
for c, th in ((4.0, 4.0), (1.5, 1.5), (1.5, 0.0), (0.7, -0.4)):
    v = quad(lambda w: math.exp(-th * w + th * th / 2) * phi(w), c, c + 40, epsabs=0, epsrel=1e-11)[0]
    close(v / (math.exp(th * th) * Phi(-c - th)), 1.0, 1e-8, "M(theta)")

# 演習 A1, A3
close(1 - Phi((10 - 8) / 2), 0.1587, 5e-5)
a = np.array([[2.0, 1.0], [1.0, 2.0]])
ai = np.linalg.inv(a)
assert np.allclose(ai, np.array([[2, -1], [-1, 2]]) / 3)
ell = lambda m: m @ ai @ np.array([3.0, 3.0]) - 1.5 * m @ ai @ m
mh = np.array([1.0, 1.0])
close(ell(mh), 1.0, 1e-12)
assert all(ell(mh + d) < ell(mh) for d in rng.normal(0, 0.3, (50, 2)))
# 演習 A2
close(quad(lambda t: (math.pi * math.cos(math.pi * t)) ** 2, 0, 1)[0], math.pi**2 / 2, 1e-9)
# 演習 B2
close(math.exp(-2), 0.135, 5e-4)
# 演習 B3
p = Phi(-1.5)
close(p, 0.0668, 5e-5)
close((1 - p) / p, 13.97, 0.02)
close((0.9332) / 0.0668, 13.97, 5e-3)
rel = (math.exp(2.25) * Phi(-3.0) - p * p) / p**2
close(rel, 1.87, 5e-3)


# 演習 B5: 後退方程式の両辺を差分法で比べる
def solve(T, drift, pot, term, L=9.0, nx=1801, nt=800):
    x = np.linspace(-L, L, nx)
    dx, dt = x[1] - x[0], T / nt
    b, V = drift(x), pot(x)
    lo = 0.5 / dx**2 - b / (2 * dx)
    di = -1.0 / dx**2 + V
    up = 0.5 / dx**2 + b / (2 * dx)
    u = term(x)
    ab = np.zeros((3, nx))
    ab[0, 1:] = -0.5 * dt * up[:-1]
    ab[1] = 1 - 0.5 * dt * di
    ab[2, :-1] = -0.5 * dt * lo[1:]
    for _ in range(nt):
        rhs = (1 + 0.5 * dt * di) * u
        rhs[1:] += 0.5 * dt * lo[1:] * u[:-1]
        rhs[:-1] += 0.5 * dt * up[:-1] * u[1:]
        u = solve_banded((1, 1), ab, rhs)
    return float(u[nx // 2])


f = lambda x: np.tanh(x - 0.3)
for T in (0.5, 1.5):
    lhs = solve(T, np.sin, lambda x: 0 * x, f)
    rhs = math.e * solve(T, lambda x: 0 * x, lambda x: -(np.sin(x) ** 2 + np.cos(x)) / 2,
                         lambda x: f(x) * np.exp(-np.cos(x)))
    close(lhs, rhs, 2e-4, "B5")

# 演習 B6: 区間 (-1,1) を出る時刻。固有関数展開で E0[exp(-mu^2 tau/2)] = 1/cosh(mu)
for mu in (0.5, 1.0, 2.0):
    lam = mu * mu / 2
    N = 200000
    k = np.arange(N)
    ev = (2 * k + 1) ** 2 * math.pi**2 / 8  # P0(tau>t) = sum 4(-1)^k/((2k+1)pi) e^{-ev t}
    coef = 4 * (-1.0) ** k / ((2 * k + 1) * math.pi)
    terms = coef * lam / (ev + lam)  # lam * int e^{-lam t} P(tau>t) dt
    s = np.cumsum(terms)
    close(1 - 0.5 * (s[-1] + s[-2]), 1 / math.cosh(mu), 1e-8, "B6")
close(1 / (1 + math.exp(-2)), 0.881, 5e-4)

# 演習 C1: ブラウン運動を離散化した行列式（独立な計算）
for lam, T in ((0.7, 1.0), (2.0, 1.5)):
    vals = []
    for n in (400, 800):
        s = (np.arange(n) + 0.5) * T / n
        K = np.minimum.outer(s, s)
        sign, ld = np.linalg.slogdet(np.eye(n) + lam**2 * K * (T / n))
        vals.append(math.exp(-ld / 2))
    close(vals[1], math.cosh(lam * T) ** -0.5, 1e-4, "C1")
# 演習 C2: 1次元の類似 P(|X-h|<e) >= e^{-h^2/2} P(|X|<e)
for h, e in zip(rng.uniform(-4, 4, 40), rng.uniform(0.05, 3, 40)):
    assert Phi(h + e) - Phi(h - e) >= math.exp(-h * h / 2) * (Phi(e) - Phi(-e)) - 1e-15

# 反例（X^2 のドリフト）で使う爆発確率の評価は PR4 命題6.18 の引用で、ここでは確かめない
print("check_ch05: all assertions passed")

# 本文の例: コイン2回のベイズの公式、拡散係数の判定の上界、到達時刻の最尤推定、t^2 の平行移動
close((0.5 * (2 * 9 / 4 + 1 * 3 / 4)) / 1.5, 7 / 4, 1e-12, "coin")
assert 2 * 1.01**4 / (2**20 * 0.01005**2) < 0.02
close((1 + 1.01**2) / 2, 1.01005, 1e-12)
ts = np.array([0.5, 1.0, 1.5, 2.0])
grid = np.linspace(0.0, 2.0, 200001)
close(grid[np.argmax(4 * grid - grid**2 * ts.sum() / 2)], 4 / ts.sum(), 1e-5, "hit mle")
for T in (0.5, 2.0):
    close(quad(lambda s: 4 * s * s, 0, T)[0], 4 * T**3 / 3, 1e-10)
    n = 4000
    w = np.concatenate(([0.0], np.cumsum(rng.standard_normal(n) * math.sqrt(T / n))))
    s = np.linspace(0, T, n + 1)
    lhs = float(np.sum(2 * s[:-1] * np.diff(w)))
    rhs = 2 * T * w[-1] - 2 * float(np.sum(w[1:]) * T / n)
    close(lhs, rhs, 1e-9, "parts")
print("check_ch05: example assertions passed")
