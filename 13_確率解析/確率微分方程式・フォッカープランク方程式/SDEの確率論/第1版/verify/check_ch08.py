"""第8章の本文と解答の数値・有限の反例・恒等式の確認。不一致なら AssertionError で非0終了する。"""
import math

import numpy as np

rng = np.random.default_rng(20261226)


def Phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def trapz(y, x):
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


# ---- ハリスの定理：有限状態の核で縮小係数を厳密に計算して、定理の値以下か調べる ----
def harris_check(trials=400):
    done = 0
    while done < trials:
        n = int(rng.integers(3, 9))
        P = rng.dirichlet(np.ones(n) * 0.4, size=n)
        V = np.concatenate([[0.0], np.sort(rng.exponential(5.0, n - 1))])
        gamma = float(rng.uniform(0.2, 0.9))
        K = float(max(np.max(P @ V - gamma * V), 1e-3))
        R = 2 * K / (1 - gamma) * float(rng.uniform(1.01, 3.0))
        C = V <= R
        mins = P[C].min(axis=0)
        alpha = min(mins.sum(), 0.99)
        if alpha < 1e-6:
            continue
        nu = mins / mins.sum()
        assert np.all(P[C] >= alpha * nu - 1e-12)
        a0 = alpha / 2
        beta = a0 / K
        g0 = gamma + 2 * K / R
        bar = max(1 - (alpha - a0), (2 + R * beta * g0) / (2 + R * beta))
        w = 1 + beta * V
        # 縮小係数は2点のディラック測度の組で達成される
        worst = 0.0
        for x in range(n):
            for y in range(n):
                if x != y:
                    d = np.sum(w * np.abs(P[x] - P[y]))
                    worst = max(worst, d / (w[x] + w[y]))
        assert worst <= bar + 1e-10, (worst, bar)
        done += 1
    return done


# ---- 例題：自己回帰 X'=X/2+Z ----
def ar_constants(rho, R):
    gamma, K = rho**2, 1.0
    assert R > 2 * K / (1 - gamma)
    m = abs(rho) * math.sqrt(R)
    alpha = 2 * (1 - Phi(m))
    a0 = alpha / 2
    beta = a0 / K
    g0 = gamma + 2 * K / R
    bar = max(1 - (alpha - a0), (2 + R * beta * g0) / (2 + R * beta))
    return alpha, g0, bar


alpha, g0, bar = ar_constants(0.5, 4.0)
assert abs(alpha - 0.3173) < 2e-4 and abs(g0 - 0.75) < 1e-12 and abs(bar - 0.940) < 5e-4
# 付表の値 Phi(1)=0.8413 で丸めた値
assert abs(2 * (1 - 0.8413) - 0.3174) < 1e-12
assert abs((2 + 0.6348 * 0.75) / 2.6348 - 0.9398) < 5e-5
# 密度の下限の積分を数値でも確かめる（min_{|m|<=1} φ(y-m) = φ(|y|+1)）
y = np.linspace(-12, 12, 48001)
ms = np.linspace(-1, 1, 401)
lower = np.min(np.exp(-0.5 * (y[:, None] - ms[None, :]) ** 2), axis=1) / math.sqrt(2 * math.pi)
assert abs(trapz(lower, y) - 2 * (1 - Phi(1))) < 1e-5
alpha, g0, bar = ar_constants(0.8, 9.0)
assert abs(alpha - 0.0164) < 1e-4 and abs(g0 - 0.8622) < 5e-5 and abs(bar - 0.995) < 5e-4
assert abs(2 * 1 / (1 - 0.64) - 5.56) < 5e-3

# ---- リヤプノフの不等式（格子の上で、生成作用素を数値微分で別に計算する） ----
x = np.linspace(-30, 30, 60001)


def gen(V, b, a, x, h=1e-4):
    d1 = (V(x + h) - V(x - h)) / (2 * h)
    d2 = (V(x + h) - 2 * V(x) + V(x - h)) / h**2
    return b(x) * d1 + 0.5 * a(x) * d2


def sq(z):
    return z * z


one = lambda z: np.ones_like(z)
for s in (0.5, 1.0, 2.0):
    lv = gen(sq, lambda z: z - z**3, lambda z: s * s * one(z), x)
    assert np.all(lv <= s * s + 2 - 2 * x**2 + 1e-1)
lv = gen(sq, lambda z: z - z**3, lambda z: (1 - z**2) ** 2, x)
assert np.all(np.abs(lv - (1 - x**4)) < 1e-4 * (1 + x**4))
assert np.all(1 - x**4 <= 2 - 2 * x**2 + 1e-9)
V3 = lambda z: (1 + z**2) ** 1.25
lv = gen(V3, lambda z: -z / (1 + z**2), one, x, h=1e-3)
formula = 1.25 * (1 + x**2) ** (-0.75) * (1 - x**2 / 2)
assert np.max(np.abs(lv - formula)) < 1e-4
assert formula.max() <= 1.25 + 1e-12 and formula[0] < -3
lv = gen(lambda z: np.log(1 + z**2), lambda z: 0 * z, one, x, h=1e-3)
assert np.max(np.abs(lv - (1 - x**2) / (1 + x**2) ** 2)) < 1e-4

# ---- ±1で雑音が消える例：当たる確率を尺度関数の数値積分で別に求める ----
z = np.linspace(-25, 25, 500001)
sp = np.exp(-4 * np.log(np.cosh(z)))  # exp(-∫2b) with b=2tanh
cum = np.concatenate([[0], np.cumsum(0.5 * (sp[1:] + sp[:-1]) * np.diff(z))])
for x0 in (-0.7, 0.0, 0.3, 0.9):
    z0 = math.atanh(x0)
    p_num = float(np.interp(z0, z, cum)) / cum[-1]
    assert abs(p_num - (2 + 3 * x0 - x0**3) / 4) < 1e-6
    assert abs((2 * (2 + 3 * x0 - x0**3) / 4 - 1) - (3 * x0 - x0**3) / 2) < 1e-12

# ---- 1次元の漸近分散の公式を、解の式 φ を使わずに数値積分で確かめる ----
def sigma2_formula(f_vals, p, x, a):
    dens = f_vals * p
    cr = np.concatenate([[0], np.cumsum(0.5 * (dens[1:] + dens[:-1]) * np.diff(x))])
    G = cr[-1] - cr  # ∫_x^∞ f p
    G = np.where(x < 0, -cr, G)  # 左側は左からの積分で桁落ちを避ける
    return trapz(4 * G**2 / (a * p), x)


for theta, sig in ((1.0, 1.0), (0.7, 1.3)):
    v = sig**2 / (2 * theta)
    xx = np.linspace(-9 * math.sqrt(v), 9 * math.sqrt(v), 200001)
    p = np.exp(-xx**2 / (2 * v)) / math.sqrt(2 * math.pi * v)
    for f, exact in (
        (xx, sig**2 / theta**2),
        (xx**2 - v, sig**4 / (2 * theta**3)),
        (xx**3, 11 * sig**6 / (4 * theta**4)),
    ):
        got = sigma2_formula(f, p, xx, sig**2)
        assert abs(got / exact - 1) < 1e-4, (got, exact)
    # 自己共分散の積分とも一致する（f=x）
    u = np.linspace(0, 60 / theta, 600001)
    assert abs(2 * trapz(v * np.exp(-theta * u), u) - sig**2 / theta**2) < 1e-6
    # 有限の T の分散の公式を二重積分で確かめる
    T = 3.0
    g = np.linspace(0, T, 3001)
    num = trapz(2 * (T - g) * v * np.exp(-theta * g), g) / T**2
    assert abs(num - 2 * v / (theta * T) * (1 - (1 - math.exp(-theta * T)) / (theta * T))) < 1e-6
assert abs((100 + math.sqrt(9800)) - 198.99) < 5e-3
var = lambda T: 2 / T * (1 - (1 - math.exp(-T)) / T)
assert var(199) <= 0.01 < var(198.9)

# ---- 回転を加えた2次元の例：リアプノフ方程式の方法で σ_f^2 = 2∫_0^∞ e^{-u}cos(cu) du ----
for c in (0.0, 0.5, 2.0):
    u = np.linspace(0, 50, 500001)
    assert abs(2 * trapz(np.exp(-u) * np.cos(c * u), u) - 2 / (1 + c**2)) < 1e-6
    M = np.array([[-1.0, -c], [c, -1.0]])
    assert np.allclose(M + M.T + 2 * np.eye(2), 0)  # N(0,I) は定常の共分散
    k = np.linalg.solve(M.T, np.array([-1.0, 0.0]))
    assert abs(2 * k @ k - 2 / (1 + c**2)) < 1e-12

# ---- -x^3 のドリフト：π(x^4)=1/2 ----
xx = np.linspace(-8, 8, 160001)
w = np.exp(-xx**4 / 2)
assert abs(trapz(xx**4 * w, xx) / trapz(w, xx) - 0.5) < 1e-8

# ---- 2状態 ----
P = np.array([[0.8, 0.2], [0.3, 0.7]])
assert abs(P.min(axis=0).sum() - 0.5) < 1e-12
for n in range(1, 8):
    Pn = np.linalg.matrix_power(P, n)
    assert abs(np.abs(Pn[0] - Pn[1]).sum() / 2 - 0.5**n) < 1e-12

# ---- 離散化：OU の定常分散を反復で求める ----
for h in (0.1, 0.5, 1.0, 1.5):
    v = 0.0
    for _ in range(4000):
        v = (1 - h) ** 2 * v + 2 * h
    assert abs(v - 1 / (1 - h / 2)) < 1e-9
assert abs(1 / (1 - 0.05) - 1.053) < 5e-4 and abs(1 / (1 - 0.5) - 2) < 1e-12
theta, sig, h = 1.5, 0.8, 0.3
v = 0.0
for _ in range(2000):
    v = (1 - theta * h) ** 2 * v + sig**2 * h
assert abs(v - sig**2 / (theta * (2 - theta * h))) < 1e-12

# 4次のポテンシャル：h x^2>=4 なら |x-hx^3|>=3|x|、積 Π P(|ξ|<=r2^n/√(2h)) は正
for h in (0.01, 0.3, 2.0):
    ell = 2 / math.sqrt(h)
    pts = ell * np.linspace(1, 20, 1000)
    assert np.all(np.abs(pts - h * pts**3) >= 3 * pts - 1e-9)
    prod = 1.0
    for n in range(60):
        prod *= math.erf(ell * 2**n / math.sqrt(2 * h) / math.sqrt(2))
    assert prod > 0

# ---- 重い裾：コーシーの裾 ----
for yv in (1.0, 2.0, 10.0, 1000.0):
    tail = 2 / math.pi * math.atan(1 / yv)
    assert tail >= 1 / (2 * yv) - 1e-15
for kappa in (0.6, 1.0, 2.0):
    for yv in (1.0, 3.0, 30.0):
        u = np.linspace(0, 1 / yv, 200001)[1:]  # z=1/u
        integral = trapz((1 + u**-2) ** (-kappa) / u**2, u)
        low = 2 ** (-kappa) * yv ** (1 - 2 * kappa) / (2 * kappa - 1)
        assert integral >= 0.95 * low, (kappa, yv, integral, low)

# ---- 二重井戸の準ポテンシャルの数値 ----
U = lambda z: z**4 / 4 - z**2 / 2
vbar = 2 * (U(0.1) - U(1.0))
assert abs(vbar - 0.490) < 1e-3 and vbar < 2 * (U(2.0) - U(1.0)) and abs(vbar - 0.09 - 0.4) < 1e-3

# ---- 二重井戸の σ_f^2（本文の 28.7）を差分法で別に解く ----
sig = 0.5
L, n = 3.0, 6000
xx = np.linspace(-L, L, n + 1)
hh = xx[1] - xx[0]
mid = 0.5 * (xx[1:] + xx[:-1])
logp = lambda z: 2 / sig**2 * (z**2 / 2 - z**4 / 4)
p, pm = np.exp(logp(xx)), np.exp(logp(mid))
# -(σ²/2)(p φ')' = x p（反射境界）。φ(0)=0 は奇関数なので x>0 側だけ解く
i0 = n // 2
N = n - i0
A = np.zeros((N, N))
rhs = np.zeros(N)
for k in range(1, N + 1):
    i = i0 + k
    left = sig**2 / 2 * pm[i - 1] / hh**2
    right = sig**2 / 2 * pm[i] / hh**2 if i < n else 0.0
    half = 0.5 if i == n else 1.0
    A[k - 1, k - 1] = left + right
    if k > 1:
        A[k - 1, k - 2] = -left
    if i < n:
        A[k - 1, k] = -right
    rhs[k - 1] = xx[i] * p[i] * half
phi = np.linalg.solve(A, rhs)
s2 = 2 * np.sum(phi * xx[i0 + 1:] * p[i0 + 1:]) * hh * 2 / (trapz(p, xx))
assert abs(s2 - 28.74) < 0.1, s2  # σ²=2π(φf)

count = harris_check()
print("harris trials", count, "sigma_f^2 (finite difference)", round(float(s2), 3))
print("check_ch08: OK")

# ---- 追加した例の数値 ----
a = 2 * (1 - Phi(2 / math.sqrt(3)))
assert abs(a - 0.248) < 1e-3
assert abs((0.8749 + 0.8770) / 2 - 0.8759) < 1e-4
beta = a / 2 / 0.75
bar = max(1 - a / 2, (2 + 4 * beta * 0.625) / (2 + 4 * beta))
assert abs(beta - 0.165) < 1e-3 and abs(bar - 0.907) < 1e-3
assert abs(-math.log(bar) - 0.098) < 2e-3 and -math.log(bar) / math.log(2) >= 0.14
assert abs(1.96**2 * 2 / 0.01 - 768.32) < 1e-9
# 2状態の分散の式（共分散の二重積分）
k1, k2, T = 0.7, 1.9, 400.0
q = k1 / (k1 + k2)
u = np.linspace(0, T, 400001)
v = 2 / T**2 * trapz((T - u) * q * (1 - q) * np.exp(-(k1 + k2) * u), u)
assert abs(v / (2 * q * (1 - q) / ((k1 + k2) * T)) - 1) < 2e-3
# コーシー分布で π(1/(1+x^2))=1/2、4G^2/p -> 1/π
t = np.linspace(-math.pi / 2, math.pi / 2, 200001)  # x=tan t
assert abs(trapz(np.cos(t) ** 2, t) / math.pi - 0.5) < 1e-8
for X in (1e2, 1e3):
    zz = np.linspace(0, 1 / X, 20001)[1:]  # y=1/z
    y_ = 1 / zz
    G = trapz((1 / (1 + y_**2) - 0.5) / (math.pi * (1 + y_**2)) / zz**2, zz)
    val = 4 * G**2 * math.pi * (1 + X**2)
    assert abs(val * math.pi - 1) < 0.05, val
# 2次元の回転つき二重井戸：LV<=2σ^2+2-2|x|^2
r = np.linspace(0, 100, 100001)
assert np.all(-2 * r**2 + 2 * r <= 2 - 2 * r + 1e-9)
print("check_ch08 (追加分): OK")

# 二重井戸の密度：π(x^4)=π(x^2)+σ^2/2 と2次モーメントの上界
for s in (0.5, 1.0, 1.7):
    g = np.linspace(-6, 6, 240001)
    d = np.exp((g**2 - g**4 / 2 - 0.5) / s**2)
    d /= trapz(d, g)
    m2, m4 = trapz(g**2 * d, g), trapz(g**4 * d, g)
    assert abs(m4 - m2 - s**2 / 2) < 1e-6
    assert m2 <= (1 + math.sqrt(1 + 2 * s**2)) / 2 <= (s**2 + 2) / 2 + 1e-12
assert abs((1 + math.sqrt(1.5)) / 2 - 1.112) < 1e-3
# 漸近分散=2∫自己共分散：2状態の例で、生成行列の擬似逆（別の方法）と比べる
k1, k2 = 0.7, 1.9
Q = np.array([[-k1, k1], [k2, -k2]])
pi = np.array([k2, k1]) / (k1 + k2)
f = np.array([0.0, 1.0])
fb = f - pi @ f
phi = np.linalg.lstsq(np.vstack([-Q, pi]), np.append(fb, 0), rcond=None)[0]
assert abs(2 * pi @ (phi * fb) - 2 * pi[0] * pi[1] / (k1 + k2)) < 1e-12
print("check_ch08 (追加分2): OK")
