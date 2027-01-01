"""MB1 第1章の本文・解答の数値と恒等式の検査。不一致なら非0で終わる。

本文の式の微分をなぞるのではなく、RK4、行列の階数（分数の掃き出し法）、総当たりの格子、
行列指数（固有分解）など別の方法で同じ値が出ることを確かめる。
"""
import itertools
from fractions import Fraction

import numpy as np
from scipy.integrate import solve_ivp


def rank(rows):
    m = [[Fraction(x) for x in r] for r in rows]
    r = 0
    for c in range(len(m[0])):
        p = next((i for i in range(r, len(m)) if m[i][c] != 0), None)
        if p is None:
            continue
        m[r], m[p] = m[p], m[r]
        for i in range(len(m)):
            if i != r and m[i][c] != 0:
                f = m[i][c] / m[r][c]
                m[i] = [a - f * b for a, b in zip(m[i], m[r])]
        r += 1
    return r


def cols(*cs):
    return [list(t) for t in zip(*cs)]


def rk4(f, y0, T, n):
    y = np.array(y0, float)
    h = T / n
    path = [y]
    for _ in range(n):
        k1 = f(y)
        k2 = f(y + h / 2 * k1)
        k3 = f(y + h / 2 * k2)
        k4 = f(y + h * k3)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        path.append(y)
    return np.array(path)


# --- 化学量論行列と保存量 ---
Nenz = cols((-1, -1, 1, 0), (1, 1, -1, 0), (1, 0, -1, 1))
assert rank(Nenz) == 2
for c in [(1, 0, 1, 0), (0, 1, 1, 1), (1, 1, 2, 1)]:
    assert all(np.dot(c, np.array(Nenz))[j] == 0 for j in range(3))
NA2 = cols((-1, -1, 1, 0, 0), (1, 1, -1, 0, 0), (0, 1, -1, 1, 0), (1, 0, 0, -1, 0))
assert rank(NA2) == 2
assert not np.any(np.array([(0, 1, 1, 0, 0), (0, 0, 0, 0, 1), (1, 0, 1, 1, 0), (1, 1, 2, 1, 1)]) @ np.array(NA2))
Ncex = np.array(cols((0, 1, 0), (0, 0, 1)))
assert list(np.array((0, 1, -1)) @ Ncex) == [1, -1]

# 非負性：酵素反応を境界の初期値（E=0、C>0 など）から解く
def enz(y, k1=3.0, km=0.5, k2=2.0):
    v = np.array([k1 * y[0] * y[1], km * y[2], k2 * y[2]])
    return np.array(Nenz, float) @ v


for y0 in itertools.product([0.0, 0.7, 2.0], repeat=4):
    p = rk4(enz, y0, 5.0, 2000)
    assert p.min() > -1e-12
    assert np.abs(p @ [1, 1, 2, 1] - np.dot(y0, [1, 1, 2, 1])).max() < 1e-9
# 0次反応は負になる
assert rk4(lambda x: np.array([-1.0]), [1.0], 2.0, 100)[-1, 0] < -0.9
# x' = k x^2 の発散：t=0.99/k で 100
assert abs(rk4(lambda x: x**2, [1.0], 0.99, 200000)[-1, 0] - 100) < 1e-4

# --- 機構と次数：見かけの次数を差分で ---
V, K = 2.0, 3.0
v = lambda s: V * s / (K + s)
for s, nu in [(K / 9, 0.9), (K / 4, 0.8), (K, 0.5), (4 * K, 0.2), (9 * K, 0.1)]:
    h = 1e-6
    num = (np.log(v(s * np.exp(h))) - np.log(v(s * np.exp(-h)))) / (2 * h)
    assert abs(num - nu) < 1e-8

# --- 2A→0、X0=2：化学マスター方程式を2状態で解く ---
kap = 1.7
P = rk4(lambda p: np.array([-kap * p[0], kap * p[0]]), [1.0, 0.0], 1e-4, 10)  # P(X=2), P(X=0)
EX = 2 * P[:, 0]
assert abs((EX[1] - EX[0]) / 1e-5 + 2 * kap) < 1e-3
n = rk4(lambda n: -kap * n**2, [2.0], 1e-4, 10)[:, 0]
assert abs((n[1] - n[0]) / 1e-5 + 4 * kap) < 1e-3

# --- 次元行列の階数 ---
assert rank([[1, 0, 0, 1, 1], [0, 1, -1, 0, 0]]) == 2                  # ロジスティック
assert rank([[-1, 0, 0, 1, 1], [-1, -1, -1, 0, 0]]) == 2                # 酵素
assert rank([[1, 0, 0, 0, 0, 1], [0, 1, 1, 2, 0, 1], [0, 0, 0, -1, -1, -1]]) == 3  # A1
assert rank([[0, 1, 0, 1, 1, 1], [1, 0, -1, 0, 0, -1]]) == 2            # B2
assert rank([[1, 0, -1, 0, 1], [0, 1, -1, -1, 0]]) == 2                 # C1
# σ,ρ,ε を3つの積から作り直す
rng = np.random.default_rng(0)
for _ in range(20):
    k1, km, k2, E0, S0 = rng.uniform(0.1, 10, 5)
    KM = (km + k2) / k1
    m1, m2, m3 = km / k2, k1 * S0 / k2, E0 / S0
    sig = m2 / (1 + m1)
    assert np.isclose(sig, S0 / KM) and np.isclose(1 / (1 + m1), k2 / (km + k2))
    assert np.isclose(m3 * sig / (1 + sig), E0 / (S0 + KM))

# --- ロジスティック：時間のずれ、収穫の座標変換 ---
U = lambda t, u0: u0 / (u0 + (1 - u0) * np.exp(-t))
t = np.linspace(0, 10, 101)
for u0 in [0.05, 0.3, 0.8]:
    assert np.allclose(U(t, u0), U(t + np.log(u0 / (1 - u0)), 0.5))
    assert np.allclose(rk4(lambda u: u * (1 - u), [u0], 10, 2000)[::20, 0], U(t, u0), atol=1e-8)
h = 0.16
X = np.sqrt(0.25 - h)
u = rk4(lambda u: u * (1 - u) - h, [0.4], 3.0, 3000)[:, 0]
z = rk4(lambda z: 1 - z**2, [(0.4 - 0.5) / X], 3.0 * X, 3000)[:, 0]
assert np.allclose(u, 0.5 + X * z, atol=1e-9)

# --- 連鎖 A→B→C：固有分解で解いて3つの評価を格子で確かめる ---
for eps in [0.9, 0.5, 0.1, 0.01]:
    M = np.array([[-1.0, 0.0], [1 / eps, -1 / eps]])
    w, Q = np.linalg.eig(M)
    c = np.linalg.solve(Q, [1.0, 0.0])
    T = np.concatenate([np.linspace(0, 3 * eps, 3001), np.linspace(3 * eps, 40, 40001)])
    b = (Q[1] * c) @ np.exp(np.outer(w, T))
    tau = T / eps
    bs, bf = np.exp(-T), 1 - np.exp(-tau)
    for T1 in [0.05, 0.5, 2.0]:
        assert np.abs(b - bs)[T >= T1].max() <= eps / (1 - eps) * max(1, 1 / (np.e * T1)) + 1e-12
    for L in [0.5, 1, 3, 10]:
        assert np.abs(b - bf)[tau <= L].max() <= eps / (1 - eps) * max(1, L) + 1e-12
    assert abs(abs(b[0] - bs[0]) - 1) < 1e-12
    assert np.abs(b - (bs + bf - 1)).max() <= eps + 1e-12

# --- 相対値の観測：K を c 倍しても y が同じ ---
for c in [0.5, 3.0]:
    y1 = rk4(lambda N: 0.8 * N * (1 - N / 100), [5.0], 8, 4000) / 100
    y2 = rk4(lambda N: 0.8 * N * (1 - N / (100 * c)), [5.0 * c], 8, 4000) / (100 * c)
    assert np.allclose(y1, y2, atol=1e-12)

# --- 演習 A3、B2、B3 ---
r, Kc, E = 1.3, 50.0, 0.4
N = rk4(lambda N: r * N * (1 - N / Kc) - E * N, [4.0], 5.0, 5000)[:, 0]
X = Kc * (1 - E / r)
assert np.allclose(N / X, U(np.linspace(0, 5, 5001) * (r - E), 4.0 / X), atol=1e-9)
r, Kc, A, B = 0.7, 30.0, 2.0, 1.5
N = rk4(lambda N: r * N * (1 - N / Kc) - B * N**2 / (A**2 + N**2), [1.0], 4.0, 4000)[:, 0]
rho, kp = r * A / B, Kc / A
uu = rk4(lambda u: rho * u * (1 - u / kp) - u**2 / (1 + u**2), [1.0 / A], 4.0 * B / A, 4000)[:, 0]
assert np.allclose(N / A, uu, atol=1e-9)
k1, k2, n0 = 0.8, 1.0, 3.0
S_I = rk4(lambda y: np.array([-k1 * y[0] * y[1] + k2 * y[1], k1 * y[0] * y[1] - k2 * y[1]]), [2.9, 0.1], 40, 40000)
assert abs(S_I[-1, 1] - (n0 - k2 / k1)) < 1e-9

# --- 演習 B1：固有値と格子で |z - e^{-s}| <= 4 eps ---
for eps in [3 / 16, 0.1, 0.02, 0.002]:
    M = np.array([[0.0, 1.0], [-1 / eps, -1 / eps]])
    w, Q = np.linalg.eig(M)
    c = np.linalg.solve(Q, [1.0, 0.0])
    s = np.concatenate([np.linspace(0, 10 * eps, 2001), np.linspace(10 * eps, 30, 30001)])
    z = (Q[0] * c) @ np.exp(np.outer(w, s))
    assert np.abs(z - np.exp(-s)).max() <= 4 * eps
    assert 16 / 9 / np.e <= 0.66 and 0.66 + 8 / 3 <= 4

# --- 演習 C1 ---
kpl, kmi, M0 = 2.0, 0.7, 1.5
kap = 2 * kpl * M0 / kmi
ustar = 2 / (1 + np.sqrt(1 + 4 * kap))
assert abs(1 - ustar - kap * ustar**2) < 1e-12
for x0 in [0.0, 0.3, 1.5]:
    p = rk4(lambda y: np.array([-2 * kpl * y[0]**2 + 2 * kmi * y[1], kpl * y[0]**2 - kmi * y[1]]),
            [x0, (M0 - x0) / 2], 3.0, 30000)
    u = p[:, 0] / M0
    tau = kmi * np.linspace(0, 3.0, 30001)
    assert p.min() > -1e-12
    assert np.all(np.abs(u - ustar) <= np.abs(u[0] - ustar) * np.exp(-tau) + 1e-10)
    w = np.sqrt(kap) * u
    ww = rk4(lambda w: 1 - w**2 - w / np.sqrt(kap), [w[0]], np.sqrt(kap) * kmi * 3.0, 30000)[:, 0]
    assert np.allclose(w, ww, atol=1e-8)
# --- 追加の例題：開いた系の階数、表の値、半分になる時刻、mRNAの無次元化 ---
assert rank(cols((-1, -1, 1), (1, 1, -1))) == 1
assert rank(cols((-1, -1, 1), (1, 1, -1), (1, 0, 0), (0, 0, -1))) == 3
assert rank(cols((-1, -1, 1), (1, 1, -1), (0, 0, -1))) == 2
for s, a, b in [(K / 9, 0.1, 1 / 18), (K, 0.5, 0.5), (9 * K, 0.9, 4.5)]:
    assert np.isclose(v(s) / V, a) and np.isclose(s / (2 * K), b)
Nh = rk4(lambda N: 0.5 * N * (1 - N / 1000), [50.0], 5.89, 5890)[-1, 0]
assert abs(Nh - 500) < 0.5
assert rank([[0, 1, 1, 1, 0, 0, 0, 1], [1, 0, 0, -1, -1, -1, -1, 0]]) == 2
assert rank([[0, 1, 0, 1, 0, -1, 0, 0], [0, 0, 1, 0, 0, 1, 0, 1], [1, 0, 0, -1, -1, -1, -1, 0]]) == 3
am, dm, kpr, dp, Kp = 3.0, 2.0, 5.0, 0.5, 4.0
g = lambda u: 1 / (1 + u**2)
y = rk4(lambda y: np.array([am * g(y[1] / Kp) - dm * y[0], kpr * y[0] - dp * y[1]]), [0.2, 1.0], 6.0, 6000)
gam, al = dm / dp, kpr * am / (dm * dp * Kp)
z = rk4(lambda z: np.array([gam * (al * g(z[1]) - z[0]), z[0] - z[1]]), [kpr * 0.2 / (dp * Kp), 1.0 / Kp], 6.0 * dp, 6000)
assert np.allclose(z[:, 1], y[:, 1] / Kp, atol=1e-9) and np.allclose(z[:, 0], kpr * y[:, 0] / (dp * Kp), atol=1e-9)
# 測定値（英訳解説論文の表1）：最初の測定までの平均の速さと、その比
v41, v333 = 41.6 * 0.1147 / 10.25, 333 * 0.0164 / 7
assert round(v41, 2) == 0.47 and round(v333, 2) == 0.78 and round(v333 / v41, 1) == 1.7 and round(333 / 41.6) == 8
# 演習1.10の補足：等間隔の3点の 1/N から r, K, N0 が決まる
r0, K0, N00, D = 0.7, 120.0, 9.0, 0.8
z0, z1, z2 = [1 / K0 + (1 / N00 - 1 / K0) * np.exp(-r0 * k * D) for k in range(3)]
q = (z2 - z1) / (z1 - z0)
c = (z0 - z1) / (1 - q)
assert np.isclose(-np.log(q) / D, r0) and np.isclose(1 / (z0 - c), K0) and np.isclose(1 / z0, N00)
# 演習1.5：傾きの式 z' = -(e^{-as}-e^{-bs})/sqrt(1-4eps)
for e in (3 / 16, 0.05, 0.001):
    w = np.sqrt(1 - 4 * e)
    a_, b_ = 2 / (1 + w), (1 + w) / (2 * e)
    s_ = np.linspace(0, 5, 501)
    assert np.isclose(a_ * b_, 1 / e) and b_ >= 3 / (4 * e) - 1e-12
    assert np.allclose((-a_ * b_ * np.exp(-a_ * s_) + a_ * b_ * np.exp(-b_ * s_)) / (b_ - a_),
                       -(np.exp(-a_ * s_) - np.exp(-b_ * s_)) / w)
# 例題1.2の後の反例：k_{-1}=0、(S0,E0,K_M)=(1000,1,0.01)、k2=1（k1=k2/K_M=100）
def _enzyme(t, y):
    S, C = y
    return [-100 * (1 - C) * S, 100 * (1 - C) * S - C]
_x = 0.01 / 9
def _hit(t, y):
    return y[0] - _x
_hit.terminal = True
_sol = solve_ivp(_enzyme, (0, 2000), [1000.0, 0.0], method="Radau", rtol=1e-10, atol=1e-13, events=_hit)
assert abs(_sol.y_events[0][0][1] - 0.76) < 0.005 and np.isclose(_x / (0.01 + _x), 0.1)
print("check_ch01: all assertions passed")
