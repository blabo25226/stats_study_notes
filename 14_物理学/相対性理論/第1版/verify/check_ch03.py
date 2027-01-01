"""第3章の本文と解答の数値・恒等式・反例の検算。不一致なら非0で終わる。

本文の式を代入し直すのではなく、行列の総当たり、数値最適化、数値積分、
方程式の数値解、記号計算のいずれかで同じ値になることを確かめる。
"""
import math
import sys

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize

ETA = np.diag([-1.0, 1.0, 1.0, 1.0])
C = 3.00e8
ME, MP, MN, MD = 0.51099895069, 938.27208943, 939.56542194, 1875.612945
rng = np.random.default_rng(20270103)


def close(a, b, rel=1e-8, abs_=0.0):
    assert math.isclose(a, b, rel_tol=rel, abs_tol=abs_), (a, b)


def dot(a, b):
    return float(a @ ETA @ b)


def boost(beta_vec):
    b = np.asarray(beta_vec, float)
    b2 = b @ b
    L = np.eye(4)
    if b2 == 0:
        return L
    g = 1 / math.sqrt(1 - b2)
    L[0, 0] = g
    L[0, 1:] = L[1:, 0] = -g * b
    L[1:, 1:] += (g - 1) * np.outer(b, b) / b2
    return L


def fourp(m, q):
    q = np.asarray(q, float)
    return np.array([math.sqrt(m * m + q @ q), *q])  # c = 1


# ローレンツ行列、内積の不変性、順時性、4元ベクトルでない例
for _ in range(2000):
    d = rng.normal(size=3)
    d /= np.linalg.norm(d)
    Q, _r = np.linalg.qr(rng.normal(size=(3, 3)))
    R = np.eye(4)
    R[1:, 1:] = Q
    L = boost(rng.uniform(0, 0.99) * d) @ R
    assert np.allclose(L.T @ ETA @ L, ETA, atol=1e-9) and L[0, 0] > 0
    assert np.allclose(L @ ETA @ L.T, ETA, atol=1e-9)
    v = rng.normal(size=3)
    a = np.array([np.linalg.norm(v) * (1 + rng.random()), *v])
    assert (L @ a)[0] > 0
    b = rng.normal(size=4)
    assert abs(dot(L @ a, L @ b) - dot(a, b)) < 1e-7 * (1 + np.abs(L).max() ** 2 * 20)
L = boost([0.6, 0, 0])
assert np.allclose(L @ [5, 3, 0, 0], [4, 0, 0, 0])
assert np.allclose(L @ [5, 3, 4, 0], [4, 0, 4, 0])          # 演習A1
assert np.allclose(L @ [2, 1, 0, 0], [1.75, -0.25, 0, 0])
close(dot(np.array([5, 3, 4, 0.]), np.array([2, 1, 0, 0.])), -7)
close(dot(L @ [5, 3, 4, 0], L @ [2, 1, 0, 0]), -7)
assert not np.allclose(L @ [1, 0, 0, 0], [1, -0.6, 0, 0])   # (c, v) は4元ベクトルでない

# 合体の反例：速度を実際にブーストして mv の収支を調べる
def boosted_velocity(v, U):
    p = boost([U, 0, 0]) @ (np.array([1, v, 0, 0]) / math.sqrt(1 - v * v))
    return p[1] / p[0]


for U, m0 in [(0.6, 1.4706), (0.3, 1.3229)]:
    total = boosted_velocity(0.6, U) + boosted_velocity(-0.6, U)
    close(total / boosted_velocity(0.0, U), m0, rel=1e-4)
close(-boosted_velocity(-0.6, 0.6), 0.8824, rel=1e-4)
before = fourp(1, [0.75, 0, 0]) + fourp(1, [-0.75, 0, 0])
close(before[0], 2.5)
close((boost([0.6, 0, 0]) @ before)[1], -1.875)
close((boost([0.6, 0, 0]) @ before)[0], 3.125)

# E - mc^2 の展開
z = sp.symbols("z")
ser = sp.series(1 / sp.sqrt(1 - z) - 1, z, 0, 3).removeO()
assert ser.coeff(z, 1) == sp.Rational(1, 2) and ser.coeff(z, 2) == sp.Rational(3, 8)
close(0.6 * 1.25 * ME, 0.383, rel=2e-3)
close(1.25 * ME, 0.639, rel=2e-3)
assert abs((MP + MN - MD) - 2.224) < 1e-3 and abs((MP + MN - MD) / (MP + MN) - 0.0012) < 5e-5

# 作用：運動量とハミルトニアンを記号微分
v, m, c = sp.symbols("v m c", positive=True)
Lag = -m * c**2 * sp.sqrt(1 - v**2 / c**2)
p = sp.diff(Lag, v)
H = sp.simplify(p * v - Lag)
for val in (0.1, 0.6, 0.99):
    sub = {v: val, m: 2, c: 1}
    close(float(H.subs(sub)) ** 2, float((p.subs(sub)) ** 2 + 4), rel=1e-12)


# しきい値：反応後の運動量を総当たりで探し、必要な E1 の最小値を数値で求める
def min_E1(m1, m2, mus, starts=8):
    """全運動量 (p1,0,0) の反応後状態のエネルギー E_f が E1+m2 に等しい E1 の最小値"""
    K = len(mus)

    def e1_of(x):
        q = x.reshape(K, 3)
        P = q.sum(axis=0)
        Ef = sum(math.sqrt(mu * mu + qq @ qq) for mu, qq in zip(mus, q))
        M2 = Ef * Ef - P @ P                       # 反応後の不変質量の2乗
        return (M2 - m1 * m1 - m2 * m2) / (2 * m2)

    best = []
    for _ in range(starts):
        r = minimize(e1_of, rng.normal(scale=2, size=3 * K), method="BFGS", options={"gtol": 1e-9})
        best.append(r.fun)
    return min(best), max(best)


for m1, m2, mus in [(1, 1, [1, 1, 1, 1]), (1, 2, [1.5, 2.5]), (0, 10, [10, 0.5, 0.5])]:
    lo, hi = min_E1(m1, m2, mus)
    Mf = sum(mus)
    close(lo, (Mf**2 - m1**2 - m2**2) / (2 * m2), rel=1e-6)
    close(hi, lo, rel=1e-5)                       # 出発点を変えても同じ
close(min_E1(1, 1, [1, 1, 1, 1])[0] - 1, 6, rel=1e-6)
close(6 * MP / 1000, 5.63, rel=1e-3)
# 正面衝突と固定標的の使えるエネルギー（不変質量を直接計算）
for T, fx, col in [(2, None, 4), (6, 4, None)]:
    if col:
        s = fourp(1, [math.sqrt((1 + T / 2) ** 2 - 1), 0, 0]) + fourp(1, [-math.sqrt((1 + T / 2) ** 2 - 1), 0, 0])
        close(math.sqrt(-dot(s, s)), col)
    else:
        s = fourp(1, [math.sqrt((1 + T) ** 2 - 1), 0, 0]) + fourp(1, [0, 0, 0])
        close(math.sqrt(-dot(s, s)), fx)
# 電子・陽電子の例（桁落ちを避けて厳密な有理数で）
M_Z, me = sp.Rational(91200), sp.Rational(str(ME))
E_th = (M_Z**2 - 2 * me**2) / (2 * me)
close(float(E_th) / 1000, 8.14e6, rel=1e-3)


# 2体崩壊：保存の方程式を数値で解く
def decay(M, m1, m2):
    q = brentq(lambda q: math.hypot(m1, q) + math.hypot(m2, q) - M, 0, M)
    return math.hypot(m1, q), math.hypot(m2, q), q


E1, _, q = decay(500, 140, 140)
close(E1, 250)
close(q, 207, rel=1e-3)
Emu, Enu, q = decay(139.6, 105.7, 0)
close(Emu, 109.8, rel=1e-3)
close(Enu, 29.8, rel=2e-3)
lab = [(boost([-0.8, 0, 0]) @ fourp(0, q * np.array([math.cos(t), math.sin(t), 0])))[0]
       for t in np.linspace(0, math.pi, 20001)]
close(max(lab), 89.4, rel=2e-3)
close(min(lab), 9.9, rel=5e-3)
# 原子の反跳
M0, Ms = 100.0, 101.0
D = Ms - M0
E_em = decay(Ms, M0, 0)[1]
E_ab = brentq(lambda E: math.sqrt((E + M0) ** 2 - E**2) - Ms, 0, 10)
close(E_em, D - D**2 / (2 * Ms))
close(E_ab, D + D**2 / (2 * M0))
close(E_ab - E_em, D**2 / 2 * (1 / M0 + 1 / Ms))
# 原子核のそばでの対生成
MNu = 1000.0
E_g = brentq(lambda E: math.sqrt((E + MNu) ** 2 - E**2) - (MNu + 2), 0, 100)
close(E_g, 2 * (1 + 1 / MNu))

# コンプトン：電子の質量 1、h = c = 1 で反跳電子の質量殻の方程式を数値で解く
for th in (0.3, 1.5, 3.0):
    E = 2.0
    f = lambda Ep: dot(np.array([1 + E - Ep, E - Ep * math.cos(th), -Ep * math.sin(th), 0]),
                       np.array([1 + E - Ep, E - Ep * math.cos(th), -Ep * math.sin(th), 0])) + 1
    Ep = brentq(f, 1e-9, E)
    close(1 / Ep - 1 / E, 1 - math.cos(th), rel=1e-7)


# ドップラー：光源が出す波の山を、動く観測者が受ける固有時の間隔で数える
def received_ratio(beta, theta, r0=1e7):
    """光源の系で角 theta の向きに進む光を、遠方で受ける振動数の比"""
    n = np.array([math.cos(theta), math.sin(theta)])
    pos = lambda t: r0 * n + np.array([beta * (t - r0), 0])  # t = r0 のころに角 theta の位置

    def arrival(te):
        return brentq(lambda t: (t - te) - np.linalg.norm(pos(t)), te, te + 20 * r0)

    period = 100.0
    dt = arrival(period) - arrival(0.0)
    return period / (dt * math.sqrt(1 - beta**2))


for th in (0.0, math.pi / 2, math.pi, 1.0):
    g = 1 / math.sqrt(1 - 0.36)
    t_arr = received_ratio(0.6, th)
    close(t_arr, g * (1 - 0.6 * math.cos(th)), rel=1e-3)
close(received_ratio(0.6, 0.0), 0.5, rel=1e-4)
# 演習A3：近づく 2倍、遠ざかる 1/2、観測者の系で横向き 0.8
k_src = lambda th: boost([-0.6, 0, 0]) @ np.array([1, math.cos(th), math.sin(th), 0])
close(k_src(0)[0], 2)
close(k_src(math.pi)[0], 0.5)
th_src = brentq(lambda t: k_src(t)[1], 0, math.pi)       # 観測者の系で垂直
close(k_src(th_src)[0], 0.8)
lam = lambda b: 486 * math.sqrt((1 - b) / (1 + b))
close((lam(0.005) + lam(-0.005)) / 2 - 486, 0.006, rel=0.02)
close((lam(-0.005) - lam(0.005)) / 2, 2.4, rel=0.02)


# 一定の力：dp/dt = F を数値積分して閉じた式と比べる（a = c = 1）
def rhs(t, y):
    pm, x, tau = y
    vel = pm / math.sqrt(1 + pm * pm)
    return [1.0, vel, math.sqrt(1 - vel * vel)]


sol = solve_ivp(rhs, (0, 3), [0, 0, 0], rtol=1e-12, atol=1e-14, t_eval=[0.75, 1.0, 3.0])
for t, (pm, x, tau) in zip(sol.t, sol.y.T):
    close(x, math.sqrt(1 + t * t) - 1, rel=1e-9)
    close(tau, math.asinh(t), rel=1e-9)
close(sol.y[1, 0], 0.25, rel=1e-9)
close(sol.y[2, 0], math.log(2), rel=1e-9)
# 力の向き：運動量を微小時間で差分し、加速度を数値で解く
vv = np.array([0.8, 0, 0])
P = lambda w: w / math.sqrt(1 - w @ w)
J = np.column_stack([(P(vv + 1e-6 * e) - P(vv - 1e-6 * e)) / 2e-6 for e in np.eye(3)])
close(J[0, 0], (5 / 3) ** 3, rel=1e-6)
close(J[1, 1], 5 / 3, rel=1e-6)
alpha = np.linalg.solve(J, np.array([1.0, 1.0, 0]))
assert abs(alpha[0] - alpha[1]) > 0.1          # 斜めの力では加速度は平行でない
# 電子の例
g = 1 + 1.00 / 0.511
close(g, 2.96, rel=2e-3)
close(math.sqrt(1 - g**-2), 0.941, rel=1e-3)
close(math.sqrt(2 / 0.511), 1.98, rel=2e-3)
ca = 0.511 / 299792458          # c/a = m c^2 / (F c), F = 1 MeV/m
close(ca * 1e9, 1.70, rel=5e-3)
close(ca * math.sqrt(g * g - 1) * 1e9, 4.7, rel=2e-2)
u = 9.8 * 3.156e7 / C
close(u, 1.03, rel=2e-3)
close(u / math.sqrt(1 + u * u), 0.718, rel=1e-3)
# 演習B2
a = 9.80
close(C**2 / a, 9.18e15, rel=1e-3)
close(C**2 / a / 4, 2.30e15, rel=2e-3)
close(0.75 * C / a, 2.30e7, rel=2e-3)
close(C / a * math.log(2), 2.12e7, rel=2e-3)
close(0.75 / 0.6 - 1, 0.25)
close((0.75**2 / 2) / (math.sqrt(1 + 0.75**2) - 1) - 1, 0.125)
# 演習A2
g = 1 + 1.022 / ME
close(g, 3, rel=1e-4)
close(math.sqrt(g * g - 1) * ME, 1.445, rel=1e-3)
close(g * ME, 1.533, rel=1e-3)
# 演習B3
m0 = 135.0
s = lambda T: fourp(MP, [math.sqrt((T + MP) ** 2 - MP**2), 0, 0]) + fourp(MP, [0, 0, 0])
T_th = brentq(lambda T: math.sqrt(-dot(s(T), s(T))) - (2 * MP + m0), 1, 1000)
close(T_th, 279.7, rel=1e-3)
close(T_th / m0, 2.07, rel=2e-3)
# 演習C2：重心系で垂直に散らして実験室に戻す
for g1 in (1.001, 2.0, 10.0):
    tot = fourp(1, [math.sqrt(g1 * g1 - 1), 0, 0]) + fourp(1, [0, 0, 0])
    vcm = tot[1] / tot[0]
    back = boost([-vcm, 0, 0])
    qc = (boost([vcm, 0, 0]) @ fourp(1, [math.sqrt(g1 * g1 - 1), 0, 0]))[1]
    a1, a2 = back @ fourp(1, [0, qc, 0]), back @ fourp(1, [0, -qc, 0])
    close(a1[0], a2[0])
    close(a1[0] + a2[0], g1 + 1)
    close(a1[2] / a1[1], math.sqrt(2 / (g1 + 1)), rel=1e-7)

# 1次元の固有加速度：一定でない世界線で a^mu を差分し、瞬間静止系へ移して d(gamma v)/dt と比べる（c = 1）
vel = lambda t: 0.9 * math.sin(t)
u4 = lambda t: np.array([1, vel(t), 0, 0]) / math.sqrt(1 - vel(t) ** 2)
for t0 in (-1.2, 0.0, 0.4, 2.0):
    h = 1e-5
    acc = (u4(t0 + h) - u4(t0 - h)) / (2 * h) * u4(t0)[0]
    rest = boost([vel(t0), 0, 0]) @ acc
    w = (u4(t0 + h)[1] - u4(t0 - h)[1]) / (2 * h)
    assert abs(rest[0]) < 1e-8
    close(rest[1], w, rel=1e-7)
    close(dot(acc, acc), w * w, rel=1e-7)
# 一定の力の解は t < 0 でも |v| < c
for t in (-30.0, -1.0, 2.0):
    assert abs(t / math.sqrt(1 + t * t)) < 1 and (t / math.sqrt(1 + t * t)) * t > 0
# 光子2個（重心系）から電子対：4元運動量が合う
for E in (1.0, 1.5, 7.0):  # 電子の質量 1
    q = math.sqrt(E * E - 1)
    assert np.allclose(fourp(0, [E, 0, 0]) + fourp(0, [-E, 0, 0]), fourp(1, [0, q, 0]) + fourp(1, [0, -q, 0]))
# 向かってくる核子に当たると不変質量が増える
p_in = fourp(1, [3, 0, 0])
assert -dot(p_in + fourp(1, [-0.3, 0, 0]), p_in + fourp(1, [-0.3, 0, 0])) > -dot(p_in + fourp(1, [0, 0, 0]), p_in + fourp(1, [0, 0, 0]))
# 光の向きの変換
for th in (0.2, math.acos(0.6), 2.5):
    k = boost([0.6, 0, 0]) @ np.array([1, math.cos(th), math.sin(th), 0])
    close(k[1] / k[0], (math.cos(th) - 0.6) / (1 - 0.6 * math.cos(th)), abs_=1e-12)

print("check_ch03: all assertions passed")
sys.exit(0)
