"""第8章の本文と解答の数値・恒等式・反例の確認。失敗すると非0で終わる。"""
import pathlib
import sys

import numpy as np
from scipy.linalg import solve_continuous_lyapunov
from scipy.sparse import diags
from scipy.sparse.linalg import expm_multiply
from scipy.stats import gamma, norm, poisson

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import sim_ch08 as sim  # noqa: E402

K1, K2, K3, K4 = sim.K1, sim.K2, sim.K3, sim.K4
close = lambda a, b, tol=1e-9: abs(a - b) <= tol * max(1.0, abs(b))

# --- シュレーグル型の平衡点と線形ノイズ近似 ---
F = lambda z: K1 - K2 * z + K3 * z ** 2 - K4 * z ** 3
dF = lambda z: -K2 + 2 * K3 * z - 3 * K4 * z ** 2
B = lambda z: K1 + K3 * z ** 2 + K2 * z + K4 * z ** 3
assert all(F(r) == 0 for r in (1, 2, 4))
assert dF(1) == -3 and dF(4) == -6 and dF(2) == 2
assert B(1) == 30 and B(4) == 240 and B(2) == 72
assert B(1) / (2 * 3) == 5 and B(4) / (2 * 6) == 20
for t in (0.1, 0.7):  # 不安定な点の近く V=18(e^{4t}-1)
    V = 18 * (np.exp(4 * t) - 1)
    assert close(72 * np.exp(4 * t), 4 * V + 72)
assert close(5 * (1 - np.exp(-3.0)), 4.751, 1e-4)

assert F(0) == 8 and F(4.5) < 0
# --- 定常分布の表と打ち切り ---
ratios = []
for om, lowc, lowq, lows3 in ((10, .7057, .7056, .7131), (40, .5891, .5891, .5906), (160, .1471, .1471, .1472)):
    n, p = sim.exact_pi(om)
    x, q = sim.cle_density(om, h=0.005)
    assert abs(p[n < 2 * om].sum() - lowc) < 6e-5
    cq = np.concatenate([[0.0], np.cumsum((q[1:] + q[:-1]) / 2 * 0.005)])
    assert abs(np.interp(2 * om - 0.5, x, cq) - lowq) < 6e-5  # 表の値（連続補正）
    assert abs(np.interp(2 * om, x, cq) - lows3) < 6e-5  # S3 の基準の値
    if om == 40:  # 定常分布の分散は、どちらの平衡点の Om*V にも近くない
        var40 = ((n - (n * p).sum()) ** 2 * p).sum()
        assert abs(var40 - 2944) < 1, var40
    ratios.append(q[0] / p[0])
    # 詳細釣り合い
    assert np.allclose(p[:-1] * sim.lam(n[:-1], om), p[1:] * sim.mu(n[1:], om), atol=1e-18)
    n1 = int(12 * om)
    m = np.arange(n1, 40 * om, dtype=float)
    assert np.max(sim.lam(m, om) / sim.mu(m + 1, om)) <= 0.6
    assert p[n1] < 1e-12  # 打ち切り誤差は 1.5*p[n1] 以下
assert abs(ratios[0] - 1.2) < 0.1 and abs(ratios[1] - 33) < 1 and abs(ratios[2] / 1.4e8 - 1) < 0.05, ratios

# --- 演習 D1：n=Om から 4Om への平均初到達時間（CME と反射 CLE）、指数の差 ---
def cum(y, h):
    return np.concatenate([[0.0], np.cumsum((y[1:] + y[:-1]) / 2 * h)])


hit = {}
for om in (10, 20, 40, 80):
    n, p = sim.exact_pi(om)
    c = np.cumsum(p)
    hit[om] = sum(c[k] / (sim.lam(k, om) * p[k]) for k in range(om, 4 * om))
    x = np.arange(0, 4 * om + 0.001, 0.002)
    up, dn = sim.lam(x, om), sim.mu(x, om)
    lp = cum(2 * (up - dn) / (up + dn), 0.002) - np.log(up + dn)
    q = np.exp(lp - lp.max())
    t = cum(2 / ((up + dn) * q) * cum(q, 0.002), 0.002)
    cle = np.interp(4 * om, x, t) - np.interp(om, x, t)
    assert abs(cle / hit[om] - 1) < 1e-3, (om, hit[om], cle)
assert abs(hit[10] - 3.62) < 0.005 and abs(hit[80] - 22.7) < 0.05
assert abs(np.log(hit[80] / hit[40]) / 40 - 0.020) < 5e-4
z = np.linspace(1, 2, 20001)
uu = np.log((14 * z + z ** 3) / (8 + 7 * z ** 2))
assert uu.max() < 0.029
assert abs(cum(uu, z[1] - z[0])[-1] - 0.0181) < 5e-5
assert abs(cum(uu - 2 * np.tanh(uu / 2), z[1] - z[0])[-1] - 8.2e-7) < 2e-8

# --- S1 の有限 Om の厳密な分散（基準を決めた後の確認） ---
om = 2000
w = int(12 * np.sqrt(5 * om))
n = np.arange(om - w, om + w + 1, dtype=float)
up, dn = sim.lam(n, om), sim.mu(n, om)
up[-1] = 0
dn[0] = 0
A = diags([-(up + dn), up[:-1], dn[1:]], [0, -1, 1], format="csr")
p0 = np.zeros(n.size)
p0[w] = 1
p = expm_multiply(A * 0.5, p0)
mean = (n * p).sum()
var = ((n - mean) ** 2 * p).sum() / om
assert abs(p.sum() - 1) < 1e-8 and abs(var - 4.808) < 2e-3, var
assert abs((var - 4.445) / 0.1063 - 3.4) < 0.1

# --- 2段階モデルのリヤプノフ方程式 ---
for kap, dm, kp, dp in ((2, 1, 10, 0.2), (3, 1, 8, 0.5)):
    z1 = kap / dm
    z2 = kp * z1 / dp
    Am = np.array([[-dm, 0], [kp, -dp]])
    Bm = np.diag([2 * kap, 2 * kp * z1])
    V = solve_continuous_lyapunov(Am, -Bm)
    assert close(V[1, 1] / z2, 1 + kp / (dm + dp))
    assert close(V[0, 1], kp * z1 / (dm + dp))
assert close(1 + 10 / 1.2, 9.333, 1e-4)
assert close(V[0, 0], 3) and close(V[0, 1], 16) and close(V[1, 1], 304)

# --- 変換の鎖 ---
kap, c, d = 1.7, 0.8, 2.3
Am = np.array([[-c, 0], [c, -d]])
Bm = np.array([[2 * kap, -kap], [-kap, 2 * kap]])
assert np.allclose(solve_continuous_lyapunov(Am, -Bm), np.diag([kap / c, kap / d]))

# --- 出生と分解：V(t) の式と 2A→0 のファノ因子 ---
kap, de, z0 = 2.0, 0.7, 5.0
rho = kap / de
V = lambda t: rho + (z0 - rho) * np.exp(-de * t) - z0 * np.exp(-2 * de * t)
ph = lambda t: rho + (z0 - rho) * np.exp(-de * t)
for t in (0.3, 2.0):
    h = 1e-5
    assert close((V(t + h) - V(t - h)) / (2 * h), -2 * de * V(t) + kap + de * ph(t), 1e-6)
assert abs(V(0)) < 1e-12
kap, k = 3.0, 1.5
z = np.sqrt(kap / (2 * k))
assert close((kap + 4 * k * z * z) / (2 * 4 * k * z), 0.75 * z)
# 有限の Om の厳密な定常分布（打ち切り）でファノ因子が 3/4 に近いこと
om = 400
N = int(4 * om)
x = np.arange(N + 1, dtype=float)
up = np.full(N + 1, om * kap)
up[-1] = 0
dn2 = k / om * x * (x - 1)
L = diags([-(up + dn2), up[:-1], dn2[2:]], [0, -1, 2], format="lil")
L[0, :] = 1
b = np.zeros(N + 1)
b[0] = 1
from scipy.sparse.linalg import spsolve  # noqa: E402
pi = spsolve(L.tocsr(), b)
m = (x * pi).sum()
assert abs(((x - m) ** 2 * pi).sum() / m - 0.75) < 0.01

# --- 分裂（Yule） ---
kap, z0, t, h = 0.9, 2.0, 1.1, 1e-5
Vy = lambda t: z0 * np.exp(kap * t) * (np.exp(kap * t) - 1)
assert close((Vy(t + h) - Vy(t - h)) / (2 * h), 2 * kap * Vy(t) + kap * z0 * np.exp(kap * t), 1e-6)

# --- 化学ランジュバンのガンマ分布 ---
rho = 0.5
G = gamma(a=4 * rho, scale=0.5)
assert close(G.cdf(rho), 1 - 2 * np.exp(-1))
assert abs(G.cdf(rho) - 0.2642) < 1e-4 and abs(poisson(rho).pmf(0) - 0.6065) < 1e-4
for rho in (0.5, 3.0):
    G = gamma(a=4 * rho, scale=0.5)
    m, v, sk = G.stats(moments="mvs")
    assert close(m - rho, rho) and close(v, rho) and close(sk * v ** 1.5, rho)

# --- 反例・例題の値 ---
assert abs(1 - norm.cdf(1.55) - 0.0606) < 1e-4
assert poisson(100).sf(115) > 1 - norm.cdf(1.55)  # 右の裾は LNA より重い
assert abs(norm.cdf(-1.06) - norm.cdf(-1.77) - 0.1062) < 2e-4
assert abs(np.exp(-2) - 0.1353) < 1e-4 and abs(norm.cdf(-1.77) - 0.0384) < 1e-4
assert 1000 / 20000 == 0.05
assert np.sqrt(80) - 8.94 < 0.01 and 160 * (1 - 0.5) == 80 and 160 * 0.5 == 80
assert np.log(3) < 2
# (C3) を外した反例の平均と分散
om, kap, c, t = 1e8, 2.0, 1.0, 1.5
mean = ((om * kap + np.sqrt(om) * c) * t - om * kap * t) / np.sqrt(om)
var = (om * kap + np.sqrt(om) * c) * t / om
assert close(mean, c * t) and abs(var - kap * t) < 1e-3
# (C2) を外した反例の率
for z in np.linspace(0, 3, 31):
    f1, f2 = z + abs(z - 1), z
    assert f1 >= 0 and f2 >= 0 and close(f1 - f2, abs(z - 1))
# 局所リプシッツを外した反例 phi=t^2/4
for t in (0.5, 2.0):
    assert close(t / 2, np.sqrt(t * t / 4))

# --- CLE と CME の指数（出生と分解） ---
r = 1.3
S = lambda y: r + y * np.log(y / r) - y
Sc = lambda y: 2 * (y - r) - 4 * r * np.log((y + r) / (2 * r))


def deriv(f, y, n, h=0.02):
    s = {1: (np.array([-1, 0, 1]), np.array([-.5, 0, .5])),
         2: (np.array([-1, 0, 1]), np.array([1., -2, 1])),
         3: (np.array([-2, -1, 0, 1, 2]), np.array([-.5, 1, 0, -1, .5])),
         4: (np.array([-2, -1, 0, 1, 2]), np.array([1., -4, 6, -4, 1]))}[n]
    return sum(c * f(y + i * h) for i, c in zip(*s)) / h ** n


for k in (1, 2, 3):
    assert abs(deriv(S, r, k) - deriv(Sc, r, k)) < 2e-3
assert abs(deriv(S, r, 4) - 2 / r ** 3) < 2e-2 and abs(deriv(Sc, r, 4) - 1.5 / r ** 3) < 2e-2
assert close(Sc(0), r * (4 * np.log(2) - 2)) and abs(4 * np.log(2) - 2 - 0.7726) < 1e-4
u = 0.3
assert abs(2 * np.tanh(u / 2) - (u - u ** 3 / 12)) < 1e-4

# --- SIS の平均絶滅時間 ---
ref = {10: 12.9, 20: 68.0, 40: 2.04e3, 80: 3.05e6, 160: 1.07e13}
logs = []
for N, val in ref.items():
    D = np.zeros(N + 2)
    D[N] = 1 / N
    for i in range(N - 1, 0, -1):
        D[i] = 1 / i + (2 * i * (N - i) / N) / i * D[i + 1]
    T = D[1:N // 2 + 1].sum()
    assert abs(T / val - 1) < 0.005, (N, T)
    logs.append(np.log(T) / N)
assert [round(v, 3) for v in logs[2:]] == [0.191, 0.187, 0.188]

# --- 質量作用型の差は O(1/Om) ---
zz = np.linspace(0, 5, 101)
for om in (10, 100, 1000):
    assert np.max(np.abs(zz * (zz - 1 / om) * (zz - 2 / om) - zz ** 3)) <= 80 / om

print("check_ch08: all assertions passed")
