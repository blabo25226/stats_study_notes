"""第16章の本文と解答の数値・恒等式・反例を、本文の式とは別の方法で確かめる。

本文の式をそのまま微分するのではなく、直交座標のニュートンの式の数値積分、総当たりの最小化、
厳密解との比較などで照合する。乱数は使わない。不一致なら AssertionError で非0終了する。
"""
import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize

TOL = dict(rtol=1e-11, atol=1e-12)


def ivp(f, z0, T, **kw):
    return solve_ivp(f, (0, T), z0, **{**TOL, **kw})


# 数値（水中の球、振り子）
m_b = 1000 * 4 / 3 * math.pi * (0.5e-6) ** 3
g_b = 6 * math.pi * 1e-3 * 0.5e-6
assert abs(m_b - 5.2e-16) < 0.05e-16 and abs(g_b - 9.4e-9) < 0.05e-9
assert abs(m_b / g_b - 5.6e-8) < 0.05e-8
assert abs(g_b / 1e-6 - 9.4e-3) < 0.05e-3
assert abs(m_b * 1e-6 / g_b**2 - 6e-6) < 0.3e-6
m, l, g, gam = 0.10, 1.0, 9.8, 0.020
assert abs(m * (m * g / l) / gam**2 - 245) < 0.5
assert abs(gam * 1.0**2 - 0.020) < 1e-15 and abs(m * g * l * 0.2**2 / 2 - 0.0196) < 1e-12
assert 6.9 < 2 * m * math.log(2) / gam < 7.0

# 定理16.rayleigh：直交座標（張力を未定乗数で解く）と、角の方程式が一致する


def cart(t, z):
    r, v = z[:2], z[2:]
    F = np.array([0.0, -m * g]) - gam * v
    lam = -(m * v @ v + r @ F) / (r @ r)
    return np.r_[v, (F + lam * r) / m]


def ang(t, z):
    th, w = z
    return [w, -(gam * l**2 * w + m * g * l * math.sin(th)) / (m * l**2)]


th0 = 2.0
a = ivp(cart, [l * math.sin(th0), -l * math.cos(th0), 0, 0], 5).y[:, -1]
b = ivp(ang, [th0, 0], 5).y[:, -1]
assert np.allclose(a[:2], [l * math.sin(b[0]), -l * math.cos(b[0])], atol=1e-7)

# 定理16.energy：E(t)-E(0) = -∫2F（直交座標の解で、散逸を別に積分する）


def cart2(t, z):
    return np.r_[cart(t, z[:4]), gam * z[2:4] @ z[2:4]]


s = ivp(cart2, [l * math.sin(th0), -l * math.cos(th0), 0, 0, 0], 5).y[:, -1]
E = lambda z: m * (z[2] ** 2 + z[3] ** 2) / 2 + m * g * z[1]
assert abs((E(s) - E([0, -l * math.cos(th0), 0, 0])) + s[4]) < 1e-8

# 反例（回る針金）：dE/dt = 2mΩ²r r' - γr'² で、-2F と異なる
Om, mm, gg = 5.0, 0.02, 0.05
rot = lambda t, z: [z[1], Om**2 * z[0] - gg / mm * z[1]]
sol = ivp(rot, [0.1, 0.0], 0.5, dense_output=True)
En = lambda t: mm * (sol.sol(t)[1] ** 2 + Om**2 * sol.sol(t)[0] ** 2) / 2
t0, h = 0.3, 1e-5
r, v = sol.sol(t0)
dE = (En(t0 + h) - En(t0 - h)) / (2 * h)
assert abs(dE - (2 * mm * Om**2 * r * v - gg * v**2)) < 1e-6
assert abs(dE + gg * (v**2 + Om**2 * r**2)) > 1e-3

# 半正定値の例：全運動量は保存、エネルギーは減る
two = lambda t, z: [z[2], z[3], -2 * (z[2] - z[3]), 2 * (z[2] - z[3])]
z = ivp(two, [0, 1, 3, -1], 4).y[:, -1]
assert abs(z[2] + z[3] - 2) < 1e-9 and z[2] ** 2 + z[3] ** 2 < 9 + 1
# 解答A1：u' = u0' exp(-2γt/m)
z = ivp(two, [0, 1, 3, -1], 0.25).y[:, -1]
assert abs((z[2] - z[3]) - 4 * math.exp(-1)) < 1e-8

# オンサーガー：数値の最小化と式（例と、解答A3）
for c, bv in [(np.array([[2.0, 1], [1, 2]]), np.array([3.0, 0])), (np.array([[3.0, -1], [-1, 1]]), np.array([1.0, 2]))]:
    R = lambda v: 0.5 * v @ c @ v + bv @ v
    for x0 in ([0, 0], [5, -5]):
        res = minimize(R, x0, method="BFGS", options={"gtol": 1e-10})
        assert np.allclose(res.x, -np.linalg.solve(c, bv), atol=1e-6)
    assert abs(R(res.x) + 0.5 * bv @ np.linalg.solve(c, bv)) < 1e-9
c = np.array([[2.0, 1], [1, 2]])
v = -np.linalg.solve(c, [3.0, 0])
assert np.allclose(v, [-2, 1]) and abs(0.5 * v @ c @ v - 3) < 1e-12 and abs(3 * v[0] + 6) < 1e-12
assert abs(-0.5 * 9 / 1.0 + 4.5) < 1e-12

# 拘束つき（定理と例題の円、解答B2）
a_, mg_ = 0.7, 2.0
for th in [0.3, 1.2, 2.5]:
    r = a_ * np.array([math.sin(th), -math.cos(th)])
    bv = np.array([0.0, mg_])
    res = minimize(lambda v: 0.5 * v @ v + bv @ v, [0, 0], constraints={"type": "eq", "fun": lambda v: r @ v}, method="SLSQP", options={"ftol": 1e-14})
    tang = np.array([math.cos(th), math.sin(th)])
    assert np.allclose(res.x, -mg_ * math.sin(th) * tang, atol=1e-6)
    lam = mg_ * r[1] / a_**2
    assert np.allclose(res.x, -bv + lam * r, atol=1e-6)
    assert abs(np.linalg.norm(lam * r) - mg_ * abs(math.cos(th))) < 1e-9
g1, g2, al, W = 2.0, 5.0, 0.6, 3.0
ss = np.linspace(-5, 5, 2000001)
D = g1 * math.cos(al) ** 2 + g2 * math.sin(al) ** 2
s_num = ss[np.argmin(D / 2 * ss**2 + W * math.sin(al) * ss)]
assert abs(s_num + W * math.sin(al) / D) < 1e-5
lam = W * g1 * math.cos(al) / D
n = np.array([-math.sin(al), math.cos(al)])
vv = -W * math.sin(al) / D * np.array([math.cos(al), math.sin(al)])
assert np.allclose(np.array([g1, g2]) * vv, -np.array([0, W]) + lam * n)

# 座標の取り替え（極座標の例）：直交座標の解と一致する
f_, gm = 1.5, 0.8
pol = lambda t, z: [f_ / gm * math.cos(z[1]), -f_ / gm * math.sin(z[1]) / z[0]]
r, th = ivp(pol, [1.0, 1.0], 2).y[:, -1]
assert np.allclose([r * math.cos(th), r * math.sin(th)], [math.cos(1) + f_ / gm * 2, math.sin(1)], atol=1e-8)

# 反例 psd：q2 = cos(sqrt(k/m) t) は m→0 で収束しない
assert max(abs(math.cos(math.sqrt(1 / mm_) * 1) - math.cos(math.sqrt(4 / mm_) * 1)) for mm_ in [1e-2, 1e-4, 1e-6]) > 0.5
# 反例 kick：q - y = V/γ (1-exp(-γt/m))
for mm_ in [1e-2, 1e-3]:
    s = ivp(lambda t, z: [z[1], -2 * z[1] / mm_], [0, 1 / mm_], 1, method="Radau")
    assert abs(s.y[0, -1] - 0.5) < 1e-6

# 時刻を含まないL（速度が正）：mv+γq が保存、Lのオイラー・ラグランジュ式を差分の作用で確かめる
mm, gm, v0 = 0.3, 0.2, 2.0
q = lambda t: mm * v0 / gm * (1 - np.exp(-gm * t / mm))
ts = np.linspace(0, 2, 401)
dt = ts[1]
Ld = lambda qa, qb: dt * (mm * v0 * (qb - qa) / dt * np.log((qb - qa) / dt / v0) - gm * v0 * (qa + qb) / 2)
x = q(ts)
i = 200
eps = 1e-6
S = lambda y: Ld(x[i - 1], y) + Ld(y, x[i + 1])
dS = (S(x[i] + eps) - S(x[i] - eps)) / (2 * eps)
assert abs(dS) / dt < 1e-3

# Caldirola-Kanai：H_γ の正準方程式の解が減衰の解と一致し、面積の倍率が exp(-γt/m)
mm, gm, k = 0.2, 0.1, 3.0
ck = lambda t, z: [z[1] / mm * math.exp(-gm * t / mm), -math.exp(gm * t / mm) * k * z[0]]
dmp = lambda t, z: [z[1], -(gm * z[1] + k * z[0]) / mm]
T = 4.0
a1 = ivp(ck, [1.0, 0.3 * mm], T).y[:, -1]
a2 = ivp(dmp, [1.0, 0.3], T).y[:, -1]
assert np.allclose([a1[0], a1[1] * math.exp(-gm * T / mm) / mm], a2, atol=1e-8)


def area(f, z0, scale):
    d = 1e-4
    cols = [(ivp(f, z0 + d * e, T).y[:, -1] - ivp(f, z0 - d * e, T).y[:, -1]) / (2 * d) for e in np.eye(2)]
    return np.linalg.det(np.array(cols).T) * scale


assert abs(area(dmp, np.array([1.0, 0.3]), 1) - math.exp(-gm * T / mm)) < 1e-5
assert abs(area(ck, np.array([1.0, 0.3]), 1) - 1) < 1e-5
# 解答A4
assert abs(math.exp(-2) - 0.1353) < 5e-5 and abs(2.0 * (1 - math.exp(-2)) - 1.73) < 0.005

# B1
gm, bb, mm, v0 = 0.7, 1.3, 0.5, 2.0
f = lambda t, z: [z[2], z[3], (-gm * z[2] + bb * z[3]) / mm, (-bb * z[2] - gm * z[3]) / mm]
z = ivp(f, [0, 0, v0, 0], 30).y[:, -1]
assert np.allclose(z[:2], mm * v0 / (gm**2 + bb**2) * np.array([gm, -bb]), atol=1e-8)
vd = np.linalg.solve([[gm, -bb], [bb, gm]], [1.0, 0])
assert abs(vd[1] / vd[0] + bb / gm) < 1e-12

# B3：H の保存
mm, gm, k = 1.0, 0.3, 2.0
bat = lambda t, z: [z[2], z[3], -(gm * z[2] + k * z[0]) / mm, (gm * z[3] - k * z[1]) / mm]
H = lambda z: mm * z[2] * z[3] + k * z[0] * z[1]
z0 = [1.0, 0.5, -0.2, 0.7]
assert abs(H(ivp(bat, z0, 8).y[:, -1]) - H(z0)) < 1e-7

# C1：厳密解との差が主要項 + O(τ²)
k, gm, q0, v0 = 2.0, 1.0, 1.0, 0.5
kap = k / gm
ts = np.linspace(0, 2, 20001)
rem = []
for tau in [0.02, 0.01, 0.005, 0.0025]:
    s_, f_ = (1 - math.sqrt(1 - 4 * tau * kap)) / (2 * tau), (1 + math.sqrt(1 - 4 * tau * kap)) / (2 * tau)
    A = (v0 + f_ * q0) / (f_ - s_)
    qq = A * np.exp(-s_ * ts) + (q0 - A) * np.exp(-f_ * ts)
    lead = tau * np.exp(-kap * ts) * (v0 + kap * q0 - kap**2 * q0 * ts) - tau * (v0 + kap * q0) * np.exp(-ts / tau)
    rem.append(np.max(np.abs(qq - q0 * np.exp(-kap * ts) - lead)) / tau**2)
assert max(rem) < 2 * rem[-1] and rem[-1] < 50

# C2：初期値を格子状に取り、谷底へ収束し、E<1/4 なら出発した側
gm = 0.5
dw = lambda t, z: [z[1], -gm * z[1] - z[0] * (z[0] ** 2 - 1)]
Ed = lambda z: z[1] ** 2 / 2 + (z[0] ** 2 - 1) ** 2 / 4
for q0 in [-1.8, -0.5, 0.3, 1.6]:
    for v0 in [-1.5, 0.0, 1.5]:
        z = ivp(dw, [q0, v0], 80, rtol=1e-9).y[:, -1]
        assert abs(abs(z[0]) - 1) < 1e-4 and abs(z[1]) < 1e-4
        if Ed([q0, v0]) < 0.25:
            assert z[0] * q0 > 0
roots = np.roots([1, gm, -1])
assert roots.max() > 0 > roots.min()

# 演習A2の k
assert abs(0.10 * 9.8 / 1.0 - 0.98) < 1e-12
# 本文の数値：振り子の速さと平均の散逸、流れが落ち着く時間、空気のレイノルズ数
assert abs(math.sqrt(9.8) * 0.2 - 0.63) < 0.01 and abs(0.020 / 0.10 * 0.0196 - 0.004) < 1e-4
assert abs(1000 * (0.5e-6) ** 2 / 1e-3 - 2.5e-7) < 1e-12 and 900 < 0.5 * 0.03 / 1.5e-5 < 1100
# 図16.4：描いた速度の矢印は -c^{-1}∇U の向き（主軸25度、半軸1.2と0.55）
rot = np.array([[math.cos(math.radians(25)), -math.sin(math.radians(25))], [math.sin(math.radians(25)), math.cos(math.radians(25))]])
w = -rot @ np.diag([1.2**2, 0.55**2]) @ rot.T @ np.array([1.5, 0.9 / 0.62**2])
assert abs(math.atan2(w[1], w[0]) - math.atan2(-0.85, -1.33)) < 0.01
# 図16.5：3つの力の和は0（θ=40度）
u = lambda d: np.array([math.cos(math.radians(d)), math.sin(math.radians(d))])
th = math.radians(40)
assert np.allclose(u(270) + math.cos(th) * u(130) + math.sin(th) * u(40), 0)

# 演習B4：角運動量 J = J(0) exp(-γt/m)
mm, gm, k = 0.5, 0.3, 2.0
f = lambda t, z: [z[2], z[3], z[0] * z[3] ** 2 - (k * z[0] + gm * z[2]) / mm, -2 * z[2] * z[3] / z[0] - gm * z[3] / mm]
z = ivp(f, [1.0, 0.0, 0.2, 1.5], 3).y[:, -1]
assert abs(mm * z[0] ** 2 * z[3] - mm * 1.5 * math.exp(-gm * 3 / mm)) < 1e-8
# 演習B5
g0, g1, F = 2.0, 3.0, 5.0
c = np.array([[g0 + g1, -g1], [-g1, g0 + g1]])
assert np.allclose(np.linalg.solve(c, [F, 0]), np.array([g0 + g1, g1]) * F / (g0 * (g0 + 2 * g1)))
assert np.allclose(c @ np.full(2, F / (2 * g0)), np.array([F, 0]) + (-F / 2) * np.array([1, -1]))
# 演習C3：強い凸の U で上界を超えないこと、q^4 の厳密解
c = np.array([[2.0, 0.5], [0.5, 1.0]])
al, lM = 1.0, np.linalg.eigvalsh(c)[-1]
U = lambda q: (q[0] ** 2 + 2 * q[1] ** 2) / 2 + math.sqrt(1 + q[0] ** 2)
gU = lambda q: np.array([q[0] + q[0] / math.sqrt(1 + q[0] ** 2), 2 * q[1]])
tt = np.linspace(0, 5, 51)
s = ivp(lambda t, q: -np.linalg.solve(c, gU(q)), [2.0, -1.0], 5, t_eval=tt)
assert all(U(q) - 1 <= (U([2.0, -1.0]) - 1) * math.exp(-2 * al * t / lM) + 1e-9 for t, q in zip(tt, s.y.T))
kap, gm, q0 = 2.0, 0.7, 1.3
z = ivp(lambda t, q: -kap * q**3 / gm, [q0], 4).y[0, -1]
assert abs(z - q0 / math.sqrt(1 + 2 * kap * q0**2 * 4 / gm)) < 1e-8
# 演習C2(6)：γ=0 ではエネルギーが保存し、E が 0 でも 1/4 でもない解は収束しない
z = ivp(lambda t, z: [z[1], -z[0] * (z[0] ** 2 - 1)], [1.0, 0.1], 50).y[:, -1]
assert abs(Ed(z) - 0.005) < 1e-7
# 演習D1(c)：N = N0 + a·v のとき μNv/|v| の回転は μ(a_x v_y - a_y v_x)/|v|
a_v, N0, mu, v, h = np.array([0.3, -0.7]), 5.0, 0.4, np.array([0.8, 0.5]), 1e-6
G = lambda v: mu * (N0 + a_v @ v) * v / np.linalg.norm(v)
e = np.eye(2)
curl = (G(v + h * e[0])[1] - G(v - h * e[0])[1]) / (2 * h) - (G(v + h * e[1])[0] - G(v - h * e[1])[0]) / (2 * h)
assert abs(curl - mu * (a_v[0] * v[1] - a_v[1] * v[0]) / np.linalg.norm(v)) < 1e-6 and abs(curl) > 0.1
print("check_ch16: OK")
