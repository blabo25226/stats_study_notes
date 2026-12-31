"""第5章の本文と解答の式・数値・反例を確かめる。不一致なら非0で終わる。"""
import numpy as np
from scipy.integrate import quad
from scipy.stats import norm


def phi(y, m, v):
    return np.exp(-(y - m) ** 2 / (2 * v)) / np.sqrt(2 * np.pi * v)


def close(a, b, tol=1e-8):
    assert abs(a - b) <= tol * max(1.0, abs(b)), (a, b)


R = np.inf
# 定理(素朴な重みの2次モーメント)
for M in (1, 2, 5, 10, 50):
    for x, y, sig, D in ((0, 1, 1, 1), (0.3, -0.8, 0.7, 2.0)):
        r = sig**2 * D / M
        if M == 1:
            m1, m2 = phi(y, x, r), phi(y, x, r) ** 2
        else:
            v = (M - 1) * r
            lim = (x - 12 * np.sqrt(v), x + 12 * np.sqrt(v))
            m1 = quad(lambda u: phi(u, x, v) * phi(y, u, r), *lim, points=[y] if lim[0] < y < lim[1] else None)[0]
            m2 = quad(lambda u: phi(u, x, v) * phi(y, u, r) ** 2, *lim, points=[y] if lim[0] < y < lim[1] else None)[0]
        z = (y - x) / (sig * np.sqrt(D))
        close(m1, phi(y, x, sig**2 * D))
        close(m2 / m1**2, M / np.sqrt(2 * M - 1) * np.exp(z**2 * (M - 1) / (2 * M - 1)), 1e-6)
assert [round(float(M / np.sqrt(2 * M - 1) * np.exp((M - 1) / (2 * M - 1))), 2) for M in (1, 2, 5, 10, 50)] == [1.0, 1.61, 2.6, 3.68, 8.24]

# 定理(定数係数の橋の提案): ランダムな道で重みが一定
rng = np.random.default_rng(1)
for om in (0.0, 0.4):
    for M in (2, 5, 9):
        mu, sig, D, x, y = 0.7, 1.3, 0.8, 0.2, -1.1
        d = D / M
        ws = []
        for _ in range(20):
            z, logw = x, 0.0
            for j in range(M if om > 0 else M - 1):
                V = (M - j) * sig**2 * d + om**2
                mean = z + mu * d + sig**2 * d * (y - z - (M - j) * mu * d) / V
                var = sig**2 * d * (V - sig**2 * d) / V
                new = mean + np.sqrt(var) * rng.standard_normal()
                logw += np.log(phi(new, z + mu * d, sig**2 * d)) - np.log(phi(new, mean, var))
                z = new
            logw += np.log(phi(y, z, om**2)) if om > 0 else np.log(phi(y, z + mu * d, sig**2 * d))
            ws.append(np.exp(logw))
        for w in ws:
            close(w, phi(y, x + mu * D, sig**2 * D + om**2), 1e-9)

# 反例(OU, M=2): 指数のz^2の係数, 解答B3
th, sig, d, x, y = 0.6, 1.0, 0.5, 0.3, 1.0
q = lambda z: phi(z, (x + y) / 2, sig**2 * d / 2)
f1 = lambda z, t: phi(z, x * (1 - t * d), sig**2 * d)
f2 = lambda z, t: phi(y, z * (1 - t * d), sig**2 * d)
lw = lambda z, t: np.log(f1(z, t) * f2(z, t) / q(z))
c2 = (lw(1, th) - 2 * lw(0, th) + lw(-1, th)) / 2
close(c2, -((1 - th * d) ** 2 - 1) / (2 * sig**2 * d))
lq2 = lambda z, t: 2 * np.log(f1(z, t) * f2(z, t)) - np.log(q(z))
for t in (0.6, 2.0, 3.0):
    close((lq2(1, t) - 2 * lq2(0, t) + lq2(-1, t)) / 2, -((1 - t * d) ** 2) / (sig**2 * d))
# 反例(sqrt(1+z^2))
d = 0.5
w = lambda z: phi(z, 0, d) * phi(0, z, (1 + z * z) * d) / phi(z, 0, d / 2)
for z in (0.3, 1.0, 2.0):
    close(w(z) / w(0), np.exp(z**4 / (2 * d * (1 + z * z))) / np.sqrt(1 + z * z))

# 解答A1: M=2 の合成
th, sig, D, x, y = 0.7, 1.2, 0.9, 0.5, -0.2
d = D / 2
r = 1 - th * d
val = quad(lambda u: phi(u, r * x, sig**2 * d) * phi(y, r * u, sig**2 * d), -15, 15)[0]
close(val, phi(y, r**2 * x, sig**2 * d * (1 + r**2)))

# データ拡張の漸化式: 条件つき期待値, 自己相関時間, 移る幅
for n, a0, b0 in ((20, 2.0, 1.0), (100, 2.0, 1.0), (7, 0.8, 2.0)):
    S = 1.3 * n
    B, qq = b0 + S / 2, a0 + n / 2
    for M in (1, 2, 5, 10, 20, 50, 100):
        g, h = a0 + n * M / 2, n * (M - 1) / 2
        rho = n * (M - 1) / (n * M + 2 * a0 - 2)
        for s in (0.3, 2.0):
            close((B + s * h) / (g - 1), rho * s + (1 - rho) * B / (qq - 1))
        close((1 + rho) / (1 - rho), (2 * n * M - n + 2 * a0 - 2) / (n + 2 * a0 - 2))
    s = 1.7
    M = 10**6
    g, h = a0 + n * M / 2, n * (M - 1) / 2
    var = s**2 * h / ((g - 1) * (g - 2)) + (B + s * h) ** 2 / ((g - 1) ** 2 * (g - 2))
    bias = (B + s * h) / (g - 1) - s
    close(bias, (B - (qq - 1) * s) / (g - 1), 1e-6)
    close(M * (var + bias**2), 4 * s**2 / n, 1e-3)
    close(M * (B + s * h) ** 2 / ((g - 1) ** 2 * (g - 2)), 2 * s**2 / n, 1e-3)
rho = lambda M, n=20: n * (M - 1) / (n * M + 2)
assert [round(rho(M), 3) for M in (2, 5, 10, 20, 50)] == [0.476, 0.784, 0.891, 0.945, 0.978]
assert [float(f"{(1 + rho(M)) / (1 - rho(M)):.3g}") for M in (2, 5, 10, 20, 50)] == [2.82, 8.27, 17.4, 35.5, 90.1]
# 解答B2
assert round(rho(10, 100), 3) == 0.898 and round(rho(100, 100), 4) == 0.9898
t10, t100 = (200 * 10 - 98) / 102, (200 * 100 - 98) / 102
assert round(t10, 1) == 18.6 and round(t100) == 195 and round(10 * t100 / t10) == 105
# 解答B1
for M, K in ((5, 67), (50, 403)):
    ratio = M / np.sqrt(2 * M - 1)
    assert (ratio - 1) / K <= 0.01 < (ratio - 1) / (K - 1)
assert round(403 * 49 / (67 * 4)) == 74

# 補題(g の上の有界性)と例
c = np.linspace(-1, 1, 200001)
g = 1 - c**2 + c
close(g.min(), -1.0)
close(g.max(), 1.25, 1e-8)
close(g.max() / 2 - (-0.5), 9 / 8)
u = np.linspace(-6, 6, 2001)
close(np.max(np.abs(np.tanh(u) ** 2 + 1 / np.cosh(u) ** 2 - 1)), 0.0)

# 例(tanh): 混合分布と表示の一致
for x, D, y in ((0.5, 1.0, 1.3), (-1.0, 2.0, 0.2)):
    p1 = phi(y, x, D) * np.cosh(y) / np.cosh(x) * np.exp(-D / 2)
    p2 = (np.exp(x) * phi(y, x + D, D) + np.exp(-x) * phi(y, x - D, D)) / (np.exp(x) + np.exp(-x))
    close(p1, p2)
    m1 = quad(lambda v: v * phi(v, x, D) * np.cosh(v) / np.cosh(x) * np.exp(-D / 2), -30, 30)[0]
    m2 = quad(lambda v: v * v * phi(v, x, D) * np.cosh(v) / np.cosh(x) * np.exp(-D / 2), -30, 30)[0]
    close(m1, x + D * np.tanh(x))
    close(m2 - m1**2, D + D**2 * (1 - np.tanh(x) ** 2))
    # p_acc の式
    cc = quad(lambda v: np.cosh(v) * np.exp(-(v - x) ** 2 / (2 * D)), -30, 30)[0]
    close(np.sqrt(2 * np.pi * D) * np.cosh(x) * np.exp(D / 2) / cc, 1.0)

# 反例(OU): R=0 の出力は別の正規分布
th, x, D = 1.0, 1.0, 1.0
h = lambda v: np.exp(-th * v * v / 2 - (v - x) ** 2 / (2 * D))
cc = quad(h, -20, 20)[0]
m1 = quad(lambda v: v * h(v), -20, 20)[0] / cc
m2 = quad(lambda v: v * v * h(v), -20, 20)[0] / cc
close(m1, x / (1 + th * D))
close(m2 - m1**2, D / (1 + th * D))
assert abs(m1 - x * np.exp(-th * D)) > 0.1

# 解答A2
close(np.max(np.abs((np.tanh(u) ** 2 - 1 / np.cosh(u) ** 2) / 2 + 0.5 - np.tanh(u) ** 2)), 0.0)
print("check_ch05: all passed")

# 例題(2つの誤差)と区間の分割
var = lambda M: sum((1 - 1 / M) ** (2 * j) for j in range(M)) / M
assert var(2) == 0.625 and round(var(4), 3) == 0.514
true = (1 - np.exp(-2)) / 2
assert round(true, 3) == 0.432 and round(var(2) - true, 3) == 0.193 and round(var(4) - true, 3) == 0.082
# 自己相関と平均の分散の恒等式
for rho, N in ((0.3, 7), (0.9, 50)):
    cov = rho ** np.abs(np.subtract.outer(np.arange(N), np.arange(N)))
    k = np.arange(1, N)
    close(cov.sum() / N**2, (1 + 2 * np.sum((1 - k / N) * rho**k)) / N)
assert round((1 + 0.9) / 0.1) == 19 and round((1 + 0.99) / 0.01) == 199
print("check_ch05 (addenda): all passed")

# 例題(冒頭の図)
m = 1.048
for M, r6, val in ((10, 0.501, 2.03), (50, 0.875, 2.76)):
    r = 20 * (M - 1) / (20 * M + 2)
    assert round(r**6, 3) == r6 and round(m + r**6 * (3 - m), 2) == val
print("check_ch05 (figure example): all passed")

# 例題(冒頭の図)の事後平均: sim_ch05.py と同じ流れ(spawn の3番目)からデータを作る
Y = np.random.default_rng(np.random.SeedSequence(20261231).spawn(6)[2]).standard_normal(20)
assert round((1.0 + np.sum(Y**2) / 2) / (2.0 + 20 / 2 - 1), 3) == m

# 演習C1(4): 遷移密度の上界 exp(Rbar*D)/sqrt(2 pi D)。指数部の不等式と tanh の例
g2 = np.random.default_rng(2)
l, Rb, D, d = g2.uniform(-1, 3, 100000), g2.uniform(0, 3, 100000), g2.uniform(0.01, 4, 100000), g2.uniform(0, 8, 100000)
K = np.maximum(l + Rb, 0.0)
assert np.all(-d**2 / (2 * D) + np.sqrt(2 * K) * d - K * D <= 1e-9)
for c_ in (0.5, 2.0):  # alpha = c tanh(c y): (alpha^2+alpha')/2 = c^2/2, Rbar = 0
    for x, y, D in ((0.0, 1.5, 1.0), (-1.0, 2.0, 0.3), (0.4, 0.4, 2.0)):
        p = phi(y, x, D) * np.cosh(c_ * y) / np.cosh(c_ * x) * np.exp(-c_**2 * D / 2)
        assert p <= 1 / np.sqrt(2 * np.pi * D) + 1e-15
# 演習D1: (s,Z) の theta=0 の密度は、事後分布と橋の密度の積になる(s の指数)
for M in (2, 5, 50):
    assert -M / 2 + (M - 1) / 2 == -0.5
print("check_ch05 (data and bound): all passed")
