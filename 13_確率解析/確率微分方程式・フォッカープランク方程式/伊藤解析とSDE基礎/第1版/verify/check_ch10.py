"""第10章の本文・解答の数値と恒等式の検算。不一致なら非0で終わる。

実行: python verify/check_ch10.py
本文の式を写すだけにせず、数値積分・ガウス求積・モンテカルロでない厳密な列挙などで別に求めて比べる。
"""
import math

import numpy as np

n_ok = 0


def ok(name, cond):
    global n_ok
    assert cond, name
    n_ok += 1


# 標準正規の期待値を Gauss-Hermite 求積で計算する（多項式・指数なら厳密に近い）
_x, _w = np.polynomial.hermite_e.hermegauss(80)
_w = _w / _w.sum()


def E(f):
    return float(np.sum(_w * f(_x)))


def Phi_upper(x):
    return 0.5 * math.erfc(x / math.sqrt(2))


# --- 命題: 幾何ブラウン運動のミルシュタイン法の誤差（求積で1段の積率を出して比べる）
for h in (0.25, 0.125, 0.0625, 1 / 32):
    s = math.sqrt(h)
    ea2 = E(lambda z: np.exp(2 * (s * z - h / 2)))
    eb2 = E(lambda z: (1 + s * z + (h * z ** 2 - h) / 2) ** 2)
    eab = E(lambda z: np.exp(s * z - h / 2) * (1 + s * z + (h * z ** 2 - h) / 2))
    N = round(1 / h)
    err = ea2 ** N - 2 * eab ** N + eb2 ** N
    ok("gbm milstein", abs(err - (math.e - (1 + h + h * h / 2) ** N)) < 1e-10)
table = [(0.25, 0.2769, 0.0234), (0.125, 0.1525, 0.00644), (0.0625, 0.0804, 0.00169), (1 / 32, 0.0413, 0.000432)]
for h, eu, mi in table:
    N = round(1 / h)
    ok("table euler", abs(math.e - (1 + h) ** N - eu) < 5e-5)
    ok("table milstein", abs(math.e - (1 + h + h * h / 2) ** N - mi) < 0.6 * 10 ** (math.floor(math.log10(mi)) - 2))
h = 1e-3
ok("limit e/6", abs((math.e - (1 + h + h * h / 2) ** 1000) / h ** 2 - math.e / 6) < 2e-3)

# --- レヴィ面積: 細かい離散和の厳密な2次モーメント（M 分割の和の分散）
h = 0.7
M = 400
# I12 のリーマン和の分散 = sum_i E W1(s_i)^2 ds = h^2 (M-1)/(2M)
s_i = np.arange(M) * h / M
var_i12 = np.sum(s_i) * h / M
ok("var I", abs(var_i12 - h * h / 2) < h * h / M)
# E[S_M | W_h] = sum (s_i/h) d1 d2 / M -> d1 d2 /2
ok("cond mean", abs(np.sum(s_i / h) / M - 0.5) < 1 / M)
ok("area var", abs(0.25 * (h ** 2 / 2 + h ** 2 / 2) - h ** 2 / 4) < 1e-15)

# --- クラーク・キャメロン: 離散化した二次形式の厳密計算
# 区間を K 等分した離散ブラウン運動で、X = sum W1_{left} dW2、条件付き期待値との差の2次モーメントを
# 線形代数で求める（粗い刻み N、細かい刻み NK）。連続極限 Th/4, Th/2 に近づくことを見る
T, N, K = 1.0, 4, 200
n = N * K
dt = T / n
L = np.tril(np.ones((n, n)), -1)  # W1_left = L dW1
P = np.zeros((n, n))              # ブロック平均への射影 (E[dW | 粗い増分])
for b in range(N):
    P[b * K:(b + 1) * K, b * K:(b + 1) * K] = 1.0 / K
# X = dW1^T L^T dW2 。E[X|G] = dW1^T P L^T P dW2
A = L.T
B = P @ A @ P
err_opt = dt ** 2 * np.sum((A - B) ** 2)
ok("CC optimal", abs(err_opt - T * (T / N) / 4) < 2 * T * T / n)
# オイラー: 左端の W1（粗い格子）
E_c = np.zeros((n, n))
for b in range(N):
    for c in range(b):
        E_c[c * K:(c + 1) * K, b * K:(b + 1) * K] = 1.0
err_eu = dt ** 2 * np.sum((A - E_c) ** 2)
ok("CC euler", abs(err_eu - T * (T / N) / 2) < 2 * T * T / n)

# --- 演習 C1: int W ds
W_cov = np.minimum.outer(np.arange(1, n + 1), np.arange(1, n + 1)) * dt  # 右端の値
# X_fine = 台形公式の細かい和を dW の線形形式で表す
trap_w = np.array([(n - j - 0.5) * dt for j in range(n)])  # X = sum trap_w[j] dW_j
proj = P @ trap_w
ok("C1 opt", abs(dt * np.sum((trap_w - proj) ** 2) - T * (T / N) ** 2 / 12) < 1e-4)
left = np.zeros(n)
for b in range(N):
    left[b * K:(b + 1) * K] = (N - 1 - b) * T / N
ok("C1 left", abs(dt * np.sum((trap_w - left) ** 2) - T * (T / N) ** 2 / 3) < 5e-4)

# --- 線形の安定性
lam, mu = -3.0, 2.0


def R(h):
    return (1 + lam * h) ** 2 + mu ** 2 * h


for h in (0.1, 0.25):
    ok("R quadrature", abs(E(lambda z: (1 + lam * h + mu * math.sqrt(h) * z) ** 2) - R(h)) < 1e-12)
ok("R values", abs(R(0.1) - 0.89) < 1e-12 and abs(R(0.25) - 1.0625) < 1e-12)
ok("h*", abs(R(2 / 9) - 1) < 1e-12)
ok("h=0.1 abs R", abs((1 - 2 * 0.1 + 9 * 0.01) - R(0.1)) < 1e-12)
# E|0.25+Z|
phi = math.exp(-0.25 ** 2 / 2) / math.sqrt(2 * math.pi)
ok("Q(0.25)", abs(Phi_upper(0.25) - 0.4013) < 5e-5)
ok("phi bound", phi <= 0.3867)
z = np.linspace(-12, 12, 2_000_001)
dens = np.exp(-z * z / 2) / math.sqrt(2 * math.pi)
val = float(np.sum(np.abs(0.25 + z) * dens) * (z[1] - z[0]))
ok("E|a+Z| formula", abs(val - (0.25 * (1 - 2 * Phi_upper(0.25)) + 2 * phi)) < 1e-6)
ok("E|a+Z|<=0.83", val <= 0.83)
# 1.0625^40, ^80
ok("long theory", abs(R(0.25) ** 40 - 11.3) < 0.05 and abs(R(0.25) ** 80 - 128) < 1)
# theta 法
for th in (0, 0.25, 0.5, 1):
    for l_, m_, h_ in ((-3, 2, 0.3), (-10, 2, 1.0), (-1, 2, 3.0), (-1 + 4j, 1, 0.2)):
        s = math.sqrt(h_)
        num = E(lambda z: np.abs((1 + (1 - th) * l_ * h_ + m_ * s * z) / (1 - th * l_ * h_)) ** 2)
        cond = 2 * complex(l_).real + abs(m_) ** 2 + (1 - 2 * th) * h_ * abs(l_) ** 2 < 0
        ok("theta", (num < 1) == cond)
ok("unstable but numerically decays", abs(E(lambda z: ((1 + 2 * math.sqrt(2.5) * z) / 3.5) ** 2)) < 1)
# 演習 A3, B1
ok("A3", abs((1 - 5) ** 2 + 4 - 20) < 1e-12 and 20 / 36 < 1)
for h_ in (0.05, 0.11, 0.12, 0.2):
    s = math.sqrt(h_)
    rm = E(lambda z: (1 - 3 * h_ + 2 * s * z + 0.5 * 4 * (h_ * z * z - h_)) ** 2)
    ok("B1 RM", abs(rm - (1 - 2 * h_ + 17 * h_ ** 2)) < 1e-10)
    ok("B1 range", (rm < 1) == (h_ < 2 / 17))

# --- ホイン法
for h_ in (1 / 16, 0.1):
    s = math.sqrt(h_)
    ok("heun gbm", abs(E(lambda z: 1 + s * z + h_ * z * z / 2) - (1 + h_ / 2)) < 1e-12)

    def heun_factor(z):
        d = s * z
        yt = 1 - h_ + d
        return 1 + (-1 - yt) / 2 * h_ + (1 + yt) / 2 * d

    def formula(z):
        d = s * z
        return 1 - h_ + h_ ** 2 / 2 + (1 - h_) * d + d * d / 2

    ok("B3", np.allclose(heun_factor(_x), formula(_x)))
    ok("B3 mean", abs(E(heun_factor) - (1 - h_ / 2 + h_ ** 2 / 2)) < 1e-12)
ok("heun value", abs((1 + 1 / 32) ** 16 - 1.6362) < 5e-5)

# --- 陰的・飼いならし（A4, B5）
ok("A4 euler", 4 - 0.25 * 64 == -12)
ok("A4 sqrt", abs(4 - 0.25 * 64 / (1 + 0.5 * 64) - 3.515) < 5e-4)
ok("A4 h", abs(4 - 0.25 * 64 / (1 + 0.25 * 64) - 3.059) < 5e-4)
ok("A4 implicit", 2 + 0.25 * 8 == 4)
roots = np.roots([2, 0, -1, 0])
ok("B5 three roots", len(roots) == 3 and np.all(np.abs(roots.imag) < 1e-12))
# A1
y1 = 0 * (1 + 0.4 ** 2 / 2) + 1 * 0.4
y2 = y1 * (1 + 0.2 ** 2 / 2) + math.sqrt(1 + y1 ** 2) * (-0.2)
ok("A1", abs(y1 - 0.4) < 1e-12 and abs(y2 - 0.1926) < 5e-5)
# A2
B1m, B2m = np.diag([1.0, 2.0]), np.array([[0.0, 1], [0, 0]])
ok("A2", np.allclose(B1m @ B2m, [[0, 1], [0, 0]]) and np.allclose(B2m @ B1m, [[0, 2], [0, 0]]))

# --- CIR
kappa, th, nu = 1.0, 0.2, 0.6
al, be = (4 * kappa * th - nu ** 2) / 8, kappa / 2
ok("alpha", abs(al - 0.055) < 1e-12)
c = 0.5 + nu / 2 * (-0.8)
v = (c + math.sqrt(c * c + 4 * (1 + be * 0.25) * al * 0.25)) / (2 * (1 + be * 0.25))
ok("B4 V", abs(v - 0.2755) < 5e-5 and abs(v * v - 0.0759) < 5e-5)
ok("B4 quad", abs((1 + be * 0.25) * v * v - c * v - al * 0.25) < 1e-12)
ok("B4 euler", abs(0.25 + kappa * (th - 0.25) * 0.25 + nu * 0.5 * (-0.8) - (-0.0025)) < 1e-12)
# 変換後のドリフトを有限差分で確かめる: V=sqrt(X) の生成作用素
for x in (0.3, 1.7):
    d1 = 0.5 / math.sqrt(x)
    d2 = -0.25 * x ** -1.5
    drift = kappa * (th - x) * d1 + 0.5 * nu ** 2 * x * d2
    ok("lamperti", abs(drift - (al / math.sqrt(x) - be * math.sqrt(x))) < 1e-12)
    ok("diffusion", abs(nu * math.sqrt(x) * d1 - nu / 2) < 1e-12)
ok("exact mean", abs(th + (0.05 - th) * math.exp(-1) - 0.1448) < 5e-5)

# --- 発散: 漸化式の確認
for h_ in (0.1, 0.01):
    y = 2.0 / math.sqrt(h_)
    z = math.sqrt(h_) * y
    for k in range(1, 4):
        ok("growth", z >= 2 ** (2 ** (k - 1)))
        y = y * (1 - h_ * y * y) - 1 / math.sqrt(h_) * np.sign(y * (1 - h_ * y * y))
        z = math.sqrt(h_) * abs(y)
    y = 2.0 * h_ ** -0.25
    z = h_ ** 0.25 * y
    for k in range(1, 4):
        ok("growth5", z >= 2 ** (2 ** (k - 1)))
        y = y * (1 - h_ * y ** 4) - h_ ** -0.25 * np.sign(y * (1 - h_ * y ** 4))
        z = h_ ** 0.25 * abs(y)
# (C3) の r の上界と |f(y)|<=|y|
ys = np.linspace(-200, 200, 400001)
for g in (0.5, 1.0):
    for h_ in (1.0, 0.3, 0.01):
        f = ys - h_ * ys ** 3 / (1 + h_ ** g * np.abs(ys) ** 3)
        ok("C3", np.all(np.abs(f) <= np.abs(ys) + 1e-12))
u = np.linspace(0, 50, 500001)
ok("max u2/(1+u3)", abs(np.max(u * u / (1 + u ** 3)) - 2 ** (2 / 3) / 3) < 1e-8)
# 雑音なしのオイラー h=1/2, x=3 の2段
y = 3.0
y = y - 0.5 * y ** 3
ok("two steps", y == -10.5)
y = y - 0.5 * y ** 3
ok("two steps b", abs(y - 568.3125) < 1e-9)

# 追加した本文の数値
for h_, r_, t_ in zip((0.05, 0.1, 1 / 9, 0.2, 2 / 9, 0.25), (0.9225, 0.89, 0.8889, 0.96, 1.0, 1.0625),
                      (0.9048, 0.8187, 0.8007, 0.6703, 0.6412, 0.6065)):
    ok("R table", abs(R(h_) - r_) < 5e-5 and abs(math.exp(-2 * h_) - t_) < 5e-5)
for N_, lb_, pr_ in ((4, -13, -15), (8, 15, -57), (10, 213, -88), (12, 1098, -127)):
    lb = math.log10(N_) + 2 ** (N_ - 1) * math.log10(4) - (2 * N_ + 1) ** 2 / 2 * math.log10(math.e) - 0.5 * math.log10(2 * math.pi)
    pr = math.log10(math.erfc(2 * N_ / math.sqrt(2)))
    ok("lower bound table", round(lb) == lb_ and round(pr) == pr_)
    if N_ == 8:
        ok("N=8 > 1e14", lb > 14)
y = 4.0
newton = []
for _ in range(3):
    y -= (y + y ** 3 / 4 - 4) / (1 + 0.75 * y * y)
    newton.append(y)
ok("newton", np.allclose(newton, [2.769, 2.165, 2.010], atol=5e-4))
ok("theta R", abs((0.625 ** 2 + 1) / 1.375 ** 2 - 0.736) < 6e-4 and abs(2 / 3.0625 - 0.653) < 5e-4)
ok("tamed y=10", abs(10 - 0.25 * 1000 / 501 - 9.50) < 1e-2)
ok("taylor example", abs(math.exp(0.475) - 1.608) < 5e-4 and abs(math.exp(0.875) - 2.399) < 5e-4)
# OU の theta 法の定常分散を漸化式の反復で確かめる
for th in (0.0, 0.5, 1.0):
    a_, s_, h_ = 1.3, 0.7, 0.6
    v = 0.0
    for _ in range(2000):
        v = ((1 - (1 - th) * a_ * h_) / (1 + th * a_ * h_)) ** 2 * v + s_ ** 2 * h_ / (1 + th * a_ * h_) ** 2
    ok("OU theta", abs(v - s_ ** 2 / (2 * a_) / (1 + (th - 0.5) * a_ * h_)) < 1e-10)
# G_jk の例 (有限差分)
s1 = lambda x: np.array([x[0], 0.0])
s2 = lambda x: np.array([x[1], x[1]])
x0 = np.array([1.3, -0.4])


def G(sj, sk):
    v = sj(x0)
    return (sk(x0 + 1e-6 * v) - sk(x0 - 1e-6 * v)) / 2e-6


ok("G", np.allclose(G(s1, s1), [1.3, 0]) and np.allclose(G(s1, s2), [0, 0])
   and np.allclose(G(s2, s1), [-0.4, 0]) and np.allclose(G(s2, s2), [-0.4, -0.4]))
# クラーク・キャメロンの数値
ok("CC numbers", abs(math.sqrt(0.01) / 2 - 0.05) < 1e-12 and abs(math.sqrt(0.005) - 0.071) < 5e-4)

# 例題: 可換な雑音の更新は、行列指数の1段と h^{3/2} の誤差で合う (刻みを 1/100 にすると差は約 1/1000)
J_ = np.array([[0.0, -1.0], [1.0, 0.0]])
nu_, c_ = 0.8, 1.1
errs = []
for h_ in (1e-2, 1e-4):
    d1, d2 = 0.7 * math.sqrt(h_), -1.3 * math.sqrt(h_)
    rot = np.array([[math.cos(c_ * d2), -math.sin(c_ * d2)], [math.sin(c_ * d2), math.cos(c_ * d2)]])
    ex = math.exp(nu_ * d1 - (nu_ ** 2 - c_ ** 2) * h_ / 2) * rot
    mil = (1 + nu_ * d1 + (nu_ ** 2 * (d1 ** 2 - h_) - c_ ** 2 * (d2 ** 2 - h_)) / 2) * np.eye(2) \
        + (c_ * d2 + nu_ * c_ * d1 * d2) * J_
    errs.append(np.abs(ex - mil).max())
ok("commute reidai", 500 < errs[0] / errs[1] < 2000)
# 例題: 硬い方程式
ok("stiff h*", abs(99 / 2500 - 0.0396) < 1e-12 and math.ceil(2500 / 99) == 26)
for th_, val in ((0.5, 0.45), (1.0, 1.2 / 121)):
    num = (1 - (1 - th_) * 10) ** 2 + 0.2
    ok("stiff R", abs(num / (1 + th_ * 10) ** 2 - val) < 1e-12)

print(f"check_ch10: {n_ok} 項目すべて合格")
# 例題 10: ミルシュタイン法の括弧の式
for d in (-3.0, -1.2, 0.0, 0.7):
    r_, K_, nu_, h_, y_ = 1.5, 2.0, 0.8, 0.3, 1.1
    a_ = 1 + r_ * (1 - y_ / K_) * h_ + nu_ * d + 0.5 * nu_ ** 2 * (d * d - h_)
    b_ = ((nu_ * d + 1) ** 2 + 1) / 2 - nu_ ** 2 * h_ / 2 + r_ * h_ * (1 - y_ / K_)
    assert abs(a_ - b_) < 1e-12
assert abs(E(lambda z: np.exp(4 * ((1.5 - 0.32) * 0.3 + 0.8 * math.sqrt(0.3) * z)))
           / math.exp(4 * (1.5 - 0.32) * 0.3 + 8 * 0.64 * 0.3) - 1) < 1e-8
print("追加の例題の検査も合格")
