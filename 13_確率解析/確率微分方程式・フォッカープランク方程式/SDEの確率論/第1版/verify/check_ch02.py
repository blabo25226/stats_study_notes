"""第2章の恒等式・有限の反例・数値の確認。不一致は assert で非0終了。"""
import itertools
import math

import numpy as np

rng = np.random.default_rng(2)


def close(a, b, tol=1e-6):
    assert np.allclose(a, b, atol=tol, rtol=tol), (a, b)


# 雑音の構成：階数の落ちた sigma で HaH^T=Pi, sigma(I-Pi)=0, (I-Q)a(I-Q)=0
for _ in range(50):
    d, m, r = 3, 4, 2
    s = rng.standard_normal((d, r)) @ rng.standard_normal((r, m))
    H = np.linalg.pinv(s)
    a = s @ s.T
    Pi, Q = H @ s, s @ H
    close(H @ a @ H.T, Pi)
    close(s @ (np.eye(m) - Pi), 0)
    close((np.eye(d) - Q) @ a @ (np.eye(d) - Q), 0)
    close(Pi @ Pi.T + (np.eye(m) - Pi), np.eye(m))
    lam = 1e-8
    close(np.linalg.solve(s.T @ s + lam * np.eye(m), s.T), H, 1e-4)

# asinh の例：伊藤の公式の係数を数値微分で確認
y = np.linspace(-3, 3, 61)
h = 1e-4
g1 = (np.arcsinh(y + h) - np.arcsinh(y - h)) / (2 * h)
g2 = (np.arcsinh(y + h) - 2 * np.arcsinh(y) + np.arcsinh(y - h)) / h**2
x = np.arcsinh(y)
close(g1, 1 / np.cosh(x))
close(g2 / 2, -np.sinh(x) / (2 * np.cosh(x) ** 3), 1e-5)

# 酔歩：和の4乗は全列挙で 3k^2-2k
for k in range(1, 13):
    tot = sum(sum(e) ** 4 for e in itertools.product((-1, 1), repeat=k))
    assert tot / 2**k == 3 * k * k - 2 * k

# 折れ線の4次モーメント <= 135 (t-s)^2 を全列挙で確認
for n in (1, 2, 3, 5):
    K = 8
    paths = np.array(list(itertools.product((-1, 1), repeat=K)))
    S = np.concatenate([np.zeros((len(paths), 1)), np.cumsum(paths, axis=1)], axis=1) / math.sqrt(n)
    ts = np.linspace(0, K / n, 4 * K + 1)
    X = np.array([np.interp(ts, np.arange(K + 1) / n, p) for p in S])
    for i in range(len(ts)):
        for j in range(i + 1, len(ts)):
            assert np.mean((X[:, j] - X[:, i]) ** 4) <= 135 * (ts[j] - ts[i]) ** 2 + 1e-12

# 生成作用素の誤差 |A_n f - f''/2| <= sup|f''''|/(24n)  (f=cos)
x = np.linspace(-4, 4, 401)
for n in (1, 4, 100):
    r = n**-0.5
    A = n * ((np.cos(x + r) + np.cos(x - r)) / 2 - np.cos(x))
    assert np.max(np.abs(A + np.cos(x) / 2)) <= 1 / (24 * n) + 1e-10

# ドリフトつき酔歩（演習B2）の離散生成作用素
mu = 0.7
for n in (100, 10000):
    r = n**-0.5
    p = (1 + mu * r) / 2
    A = n * (p * np.sin(x + r) + (1 - p) * np.sin(x - r) - np.sin(x))
    assert np.max(np.abs(A - (-np.sin(x) / 2 + mu * np.cos(x)))) < 2 / n
    # 中心化した項の4乗の評価
    for k in (1, 3, 10):
        v = np.array([1 - mu * r, -1 - mu * r]) * r
        pr = np.array([p, 1 - p])
        e2, e4 = pr @ v**2, pr @ v**4
        assert k * e4 + 3 * k * (k - 1) * e2**2 <= 7 * (k / n) ** 2

# ライト・フィッシャー：二項分布の厳密なモーメント
for N in (5, 20, 80):
    for K in range(N + 1):
        p = K / N
        j = np.arange(N + 1)
        pm = np.array([math.comb(N, i) * p**i * (1 - p) ** (N - i) for i in j])
        D = j / N - p
        close(pm @ D, 0, 1e-12)
        close(pm @ D**2, p * (1 - p) / N, 1e-12)
        close(pm @ D**3, p * (1 - p) * (1 - 2 * p) / N**2, 1e-12)
        assert pm @ D**4 <= 1 / N**2
# モーメントの方程式 m_k' = k(k-1)/2 (m_{k-1}-m_k) を鎖の厳密な分布と照合
N = 400
P = np.array([[math.exp(math.lgamma(N + 1) - math.lgamma(j + 1) - math.lgamma(N - j + 1))
               * (i / N) ** j * (1 - i / N) ** (N - j) for j in range(N + 1)] for i in range(N + 1)])
dist = np.zeros(N + 1)
dist[120] = 1
for _ in range(N):
    dist = dist @ P
x0 = 0.3
m = np.array([1.0, x0, x0**2, x0**3])
dt = 1e-4
for _ in range(10000):
    m[2:] = m[2:] + dt * np.array([1 * (m[1] - m[2]), 3 * (m[2] - m[3])])
g = np.arange(N + 1) / N
close(dist @ g, x0, 1e-9)
close(dist @ g**2, m[2], 2e-3)
close(dist @ g**3, m[3], 2e-3)

# 反例：鎖 Y+b(Y)/n の偶奇で極限が違う
for n in (10**3, 10**5):
    u = n**-0.5
    for k in range(1, int(1.5 * n) + 1):
        u2 = u * u
        u = math.sqrt(u2 + min(u, 1) / n)
    assert k / (2 * n) + n**-0.5 - k * n**-1.5 / 8 - 1e-9 <= u <= n**-0.5 + k / (2 * n) + 1e-9
    assert abs(u * u - 1.5**2 / 4) < 3 * n**-0.5

# 反例の ODE の解 psi_c
def psi(t):
    return t * t / 4 if t <= 2 else t - 1


for c in (0, 0.7, 2.2):
    for t in (0.3, 1.0, 2.5, 4.0, 6.0):
        f = lambda s: psi(max(s - c, 0))
        d = (f(t + 1e-6) - f(t - 1e-6)) / 2e-6
        if abs(t - c - 2) > 1e-3 and abs(t - c) > 1e-3:
            close(d, min(math.sqrt(f(t)), 1), 1e-4)
# x=-1 から 0 に着くのは t=2
for t in (0.5, 1.5):
    xt = -(1 - t / 2) ** 2
    close((-(1 - (t + 1e-6) / 2) ** 2 + (1 - (t - 1e-6) / 2) ** 2) / 2e-6, math.sqrt(-xt), 1e-5)

# 演習B1：u(t,x)=E f(e^{-t}x+sqrt(v)Z) が u_t = u_xx/2 - x u_x （f はガウス型、解析式と差分）
def u(t, x):
    v = (1 - math.exp(-2 * t)) / 2
    z = np.linspace(-10, 10, 20001)
    w = np.exp(-z * z / 2) / math.sqrt(2 * math.pi)
    return float(np.sum(np.exp(-(math.exp(-t) * x + math.sqrt(v) * z) ** 2) * w) * (z[1] - z[0]))


for t, xx in ((0.3, 0.5), (1.2, -1.0)):
    e = 1e-3
    ut = (u(t + e, xx) - u(t - e, xx)) / (2 * e)
    ux = (u(t, xx + e) - u(t, xx - e)) / (2 * e)
    uxx = (u(t, xx + e) - 2 * u(t, xx) + u(t, xx - e)) / e**2
    close(ut, uxx / 2 - xx * ux, 1e-5)
    v = (1 - math.exp(-2 * t)) / 2
    close(u(t, xx), math.exp(-(math.exp(-t) * xx) ** 2 / (1 + 2 * v)) / math.sqrt(1 + 2 * v), 1e-9)

# ギルサノフの帰着：定数 b で E[Z_t 1{W_t<=c}] = P(W_t+bt<=c)
b, t, c = 0.8, 1.3, 0.4
w = np.linspace(-12, c, 200001)
dens = np.exp(-w * w / (2 * t)) / math.sqrt(2 * math.pi * t) * np.exp(b * w - b * b * t / 2)
close(np.trapz(dens, w), 0.5 * (1 + math.erf((c - b * t) / math.sqrt(2 * t))), 1e-6)

# 演習A1
close(0.5 * (1 + math.erf(2 / math.sqrt(2))), 0.9772, 1e-4)
print("check_ch02: ok")
