"""第6章の本文と解答の数値・恒等式を確かめる。不一致なら非0で終わる。乱数は使わない（実験は sim_ch06.py）。"""
import sys

import numpy as np

ok = True


def check(name, a, b, tol=1e-9):
    global ok
    a, b = np.asarray(a, float), np.asarray(b, float)
    if not np.all(np.abs(a - b) <= tol):
        ok = False
        print("FAIL", name, a, b)


def true(name, cond):
    check(name, float(bool(cond)), 1.0)


# ---- 重み関数の内積（補題、定理、系） ----
def psi(u, a, d):
    return np.where(u <= a - d, 1.0, np.clip((a - u) / d, 0, 1))


def cov_h(dt, d, k, m=400000):
    u = np.linspace(0, 6 * dt, m + 1)
    u = (u[1:] + u[:-1]) / 2
    w = 6 * dt / m
    h = lambda i: psi(u, (i + 1) * dt, d) - psi(u, i * dt, d)
    return np.sum(h(2) * h(2 + k)) * w


for d in (1.0, 0.5, 0.2):
    check("R0", cov_h(1, d, 0), 1 - d / 3, 1e-6)
    check("R1", cov_h(1, d, 1), d / 6, 1e-6)
    check("R2", cov_h(1, d, 2), 0, 1e-9)
check("rho expo", [(d / 6) / (1 - d / 3) for d in (1, .5, .2)], [1 / 4, 1 / 10, 1 / 28])
# MA(1) の根
th = 2 - np.sqrt(3)
check("ma root", th / (1 + th**2), 0.25)
check("ma var", (1 + th**2) / (6 * th), 2 / 3)
# 2乗和の分散と長期分散の推定量の分散（正規2次形式 2 tr(A S A S)）
for n in (1, 5, 50):
    S = np.diag(np.full(n, 2 / 3)) + np.diag(np.full(n - 1, 1 / 6), 1) + np.diag(np.full(n - 1, 1 / 6), -1)
    check("var sumD2", 2 * np.trace(S @ S), (9 * n - 1) / 9)
n = 3000
S = np.diag(np.full(n + 1, 2 / 3)) + np.diag(np.full(n, 1 / 6), 1) + np.diag(np.full(n, 1 / 6), -1)
A = np.zeros((n + 1, n + 1))
i = np.arange(n)
A[i, i] = 1
A[i, i + 1] = 1
A[i + 1, i] = 1
AS = A @ S
check("var longrun", 2 * np.sum(AS * AS.T) / n, 44 / 9, 0.01)
# マルコフでない
check("markov", [0.5 * 4 / 3, 0.5 * 1.5], [2 / 3, 3 / 4])


# ---- OU ----
def g(x):
    return 2 * (x + np.expm1(-x)) / x**2


def phi1(x):
    return np.expm1(-x) ** 2 / (2 * (x + np.expm1(-x)))


def gam_num(theta, dt, d, k, m=2000):
    v = 1 / (2 * theta)
    s = (np.arange(m) + 0.5) / m * d + dt - d
    t = s + k * dt
    return v * np.exp(-theta * np.abs(np.subtract.outer(t, s))).mean()


for theta, dt in ((1.0, 0.5), (2.0, 1.0)):
    x, v = theta * dt, 1 / (2 * theta)
    check("g0", gam_num(theta, dt, dt, 0), v * g(x), 1e-6)
    for k in (1, 3):
        check("gk", gam_num(theta, dt, dt, k), v * (np.expm1(-x) / x) ** 2 * np.exp(-(k - 1) * x), 1e-6)
    for d in (0.3 * dt, 0.8 * dt):
        y = theta * d
        check("expo g0", gam_num(theta, dt, d, 0), v * g(y), 1e-6)
        check("expo gk", gam_num(theta, dt, d, 2), v * (np.expm1(-y) / y) ** 2 * np.exp(y - 2 * x), 1e-6)
x = np.linspace(1e-3, 30, 30000)
true("phi<phi1", np.all(phi1(x) > np.exp(-x)))
true("phi1<(1+phi)/2", np.all(phi1(x) < (1 + np.exp(-x)) / 2))
true("g<1", np.all(g(x) < 1))
# 表 tab:06-fit
table = {0.05: (.9674, .9512, .984, .664, .653, .653, .632), 0.2: (.8771, .8187, .937, .656, .614, .614, .540),
         0.5: (.7266, .6065, .852, .639, .544, .547, .402), 1: (.5431, .3679, .736, .611, .449, .457, .259),
         2: (.3293, .1353, .568, .555, .315, .335, .127)}
for x0, row in table.items():
    p = phi1(x0)
    ta = -np.log(p) / x0
    vals = (p, np.exp(-x0), g(x0), ta, ta * g(x0), (1 - p) / x0, g(x0) * (1 - p * p) / (2 * x0))
    check(f"table {x0}", vals[:2], row[:2], 5.1e-5)
    check(f"table {x0}", vals[2:], row[2:], 5.1e-4)
# x->0 の展開
x0 = 1e-3
p = phi1(x0)
check("exp phi", p, 1 - 2 * x0 / 3 + 5 * x0**2 / 18, 1e-9)
check("exp th", -np.log(p) / x0, 2 / 3 - x0 / 18, 1e-6)
check("exp s", -np.log(p) / x0 * g(x0), 2 / 3 - 5 * x0 / 18, 1e-6)
# 残差のラグ1相関
res = lambda y: phi1(y) ** 2 * (phi1(y) - np.exp(-y)) / (1 - phi1(y) ** 2)
check("res small", res(1e-4), 0.25, 1e-4)
check("res 1", res(1.0), 0.07, 0.005)


# ---- (X,J) の1刻み ----
def qmat(theta, dt, m=200000):
    r = (np.arange(m) + 0.5) / m * dt
    e = np.exp(-theta * r)
    a, b = e, (1 - e) / theta
    return np.array([[a @ a, a @ b], [a @ b, b @ b]]) * dt / m


def qf(theta, dt):
    p = np.exp(-theta * dt)
    return np.array([[(1 - p**2) / (2 * theta), (1 - p) ** 2 / (2 * theta**2)],
                     [(1 - p) ** 2 / (2 * theta**2), (dt - 2 * (1 - p) / theta + (1 - p**2) / (2 * theta)) / theta**2]])


for theta, dt in ((1, .5), (2, .25)):
    check("Q", qmat(theta, dt), qf(theta, dt), 1e-8)
# 例題の1歩（付表の丸め）
check("reidai Q", [qf(1, .5)[0, 0], qf(1, .5)[0, 1], qf(1, .5)[1, 1]], [.3161, .0774, .0291], 1.5e-4)
Q = qf(1, .5)
h = 1 - np.exp(-.5)
S = (h * h * .5 + Q[1, 1]) / .25
K = (np.exp(-.5) * h * .5 + Q[0, 1]) / (.5 * S)
P = np.exp(-1) * .5 + Q[0, 0] - K * K * S
check("reidai", [S, K, P], [.426, .924, .136], 1e-3)
check("reidai S=g0", S, g(.5) * .5)
# 演習 A1-A4
check("A1", [2 / 3 * 2, 2 / 6, 3 * 130 / (2 * 50), 130 / 50], [4 / 3, 1 / 3, 3.9, 2.6])
check("A2", [cov_h(2, 1, 0) / 2, cov_h(2, 1, 1) / cov_h(2, 1, 0)], [5 / 6, 1 / 10], 1e-5)
check("A3", np.sqrt(np.array([17, 18, 16]) / 40000), [.0206, .0212, .020], 5e-5)
check("A4", [qf(2, .25)[0, 0], qf(2, .25)[0, 1], qf(2, .25)[1, 1], np.exp(-.5), (1 - np.exp(-.5)) / 2],
      [.1580, .0194, .0036, .6065, .1967], 1.5e-4)
rat = np.array([qf(2, .25)[0, 0] / .25, qf(2, .25)[0, 1] / (.25**2 / 2), qf(2, .25)[1, 1] / (.25**3 / 3)])
true("A4 3-4割", np.all((1 - rat > 0.29) & (1 - rat < 0.41)))
# B1 の積分 (1+2c)^2(2+c)^2 の平均
l = np.linspace(0, 2 * np.pi, 100000, endpoint=False)
check("B1 mean", np.mean((1 + 2 * np.cos(l)) ** 2 * (2 + np.cos(l)) ** 2), 22)
# B2
xx = -np.log(0.6)
check("B2", [xx, g(xx), .85 / g(xx), 2 * xx * .85 / g(xx)], [.5108, .849, 1.00, 1.02], 5e-3)
check("B2 euler", [.6 / .85, 1 - .6 / .85, .85 * (1 - (.6 / .85) ** 2), phi1(xx)], [.706, .294, .426, .722], 1e-3)
# B3
check("B3", [1 + 2 * 1000 * .01, 981 * (.001 + .02 / 20), 981 * .001 * .95, 1000 / (981 * .95)], [21, 1.962, .932, 1.073], 5e-4)
# TSRV の期待値を共分散行列から
n, K_, dt, om2, s2 = 60, 7, .05, .3, 1.7
t = np.arange(n + 1) * dt
C = s2 * np.minimum.outer(t, t) + om2 * np.eye(n + 1)


def msq(lag):
    return sum(C[i, i] + C[i - lag, i - lag] - 2 * C[i, i - lag] for i in range(lag, n + 1))


rvK = msq(K_) / K_
check("TSRV", [rvK, rvK - (n - K_ + 1) / (n * K_) * msq(1)],
      [(n - K_ + 1) * (s2 * dt + 2 * om2 / K_), (n - K_ + 1) * s2 * dt * (1 - 1 / K_)])
# C2
for x0 in (.2, 1, 3):
    g1 = .5 * (np.expm1(-x0) / x0) ** 2
    w2 = g1 / np.exp(-x0) - .5 * g(x0)
    true("C2 positive", w2 > 0)
    check("C2 AR", g1 / (.5 * g(x0) + w2), np.exp(-x0))
# C2: 雑音が閾値より大きいときは、点観測に雑音分散 w2_int - w2 を入れた法則と一致する
for x0 in (.2, 1, 3):
    g1 = .5 * (np.expm1(-x0) / x0) ** 2
    vp = g1 / np.exp(-x0)
    w2 = vp - .5 * g(x0)
    wi = w2 + 0.3
    true("C2 point noise", wi - w2 > 0)
    check("C2 same g0", .5 * g(x0) + wi, vp + (wi - w2))
# D1: OU で Y_i で条件づけた D_i の係数は -(2/3)x
check("D1 coef", (phi1(1e-4) - 1) / 1e-4, -2 / 3, 1e-4)
# D2: 分散の t->0 と t->inf の極限（kappa=1.3, sigma=0.8, theta, delta）
for th_, de_ in ((0.7, 2.0), (2.0, 0.7)):
    k_, sg = 1.3, 0.8

    def var_z(t, m=2000):
        r = (np.arange(m) + .5) * t / m
        K = np.exp(-de_ * (r[:, None] + r[None, :]) - th_ * np.abs(r[:, None] - r[None, :]))
        return k_**2 * sg**2 / (2 * th_) * K.sum() * (t / m) ** 2

    check("D2 small t", var_z(1e-3) / 1e-6, k_**2 * sg**2 / (2 * th_), 3e-3)
    check("D2 large t", var_z(30.0), k_**2 * sg**2 / (2 * th_ * de_ * (th_ + de_)), 1e-3)
# C3: 雑音の2次形式の組み替え
rng = np.random.default_rng(1)
e = rng.standard_normal(12)
n = 10
b = np.diff(e)
C3 = np.sum(b[:n] ** 2 + 2 * b[:n] * b[1:n + 1])
M = np.sum(e[2:n + 2] * (e[1:n + 1] - e[:n]))
check("C3 telescope", C3, e[0] ** 2 - e[n] ** 2 + 2 * M)
# 速さ
check("rates", [100 ** (-1 / 6), 100 ** (-1 / 4)], [.46, .32], 5e-3)
# Gloter の 9/16 と 9/4
check("9/16", (9 / 4) / 4, 9 / 16)
# 蓄積型: スペクトルの対称性
lam = np.linspace(-5, 5, 101)
sp = lambda a_, b_: 1 / ((lam**2 + a_**2) * (lam**2 + b_**2))
check("spectrum", sp(1.3, .4), sp(.4, 1.3))

# 厳密な最尤推定量の分散（M^{-1} を使う2次形式）と重みの命題
n = 30
M = np.diag(np.full(n, 2 / 3)) + np.diag(np.full(n - 1, 1 / 6), 1) + np.diag(np.full(n - 1, 1 / 6), -1)
AS = np.linalg.solve(M, M) / n
check("mle var", 2 * np.trace(AS @ AS), 2 / n)
r = (np.arange(200000) + 0.5) / 200000
for F in (r, r**3, np.clip((r - 0.6) / 0.4, 0, 1)):
    q = np.mean(F * (1 - F))
    check("weight", [np.mean(F**2 + (1 - F) ** 2) + 2 * q], [1.0])
check("weight expo", np.mean(np.clip((r - 0.6) / 0.4, 0, 1) * (1 - np.clip((r - 0.6) / 0.4, 0, 1))), 0.4 / 6, 1e-8)
# 例題: 6つの区間平均
D = np.diff([0, 1, 3, 2, 2, 0]).astype(float)
check("hand", [np.sum(D**2) / 5, 1.5 * np.sum(D**2) / 5, np.sum(D[:4] ** 2 + 2 * D[:4] * D[1:]) / 4], [2, 3, 1.5])
# 例題: 間隔0.5
g0, g1 = .5 * g(.5), .5 * (np.expm1(-.5) / .5) ** 2
check("fit ex", [g0, g1, g1 / g0, -np.log(g1 / g0) / .5], [.426, .3097, .727, .638], 1.5e-3)
# 例題: 併存
s2 = 2.0 - 0.6
w2 = s2 / 6 + 0.3
check("mix ex", [s2, w2, 2 / 3 * s2 + 2 * w2], [1.4, .533, 2.0], 5e-4)


# 2つの尺度の推定量の分散を正規雑音で厳密に計算し、上界の3項と比べる
def var_ts(n, K, sig2=1.0, om2=0.04, T=1.0):
    t = np.arange(n + 1) * T / n
    C = sig2 * np.minimum.outer(t, t) + om2 * np.eye(n + 1)

    def diffm(lag):
        L = np.zeros((n + 1 - lag, n + 1))
        i = np.arange(n + 1 - lag)
        L[i, i] = -1
        L[i, i + lag] = 1
        return L

    A = diffm(K).T @ diffm(K) / K - (n - K + 1) / (n * K) * diffm(1).T @ diffm(1)
    AC = A @ C
    return 2 * np.sum(AC * AC.T)


ratios = [var_ts(n, int(round(n ** (2 / 3)))) / (n ** (-1 / 3)) for n in (125, 512, 1000)]
true("tsrv var bounded", max(ratios) < 2 * min(ratios))
print("TS var * n^(1/3):", np.round(ratios, 3))

# 定理の重みの面積・2乗・重なり（ell=delta/Delta）
for ell in (1.0, 0.5, 0.2):
    u = np.linspace(-1.0, 4.0, 500001)
    du = u[1] - u[0]

    def psi_(a):
        return np.clip((a - u) / ell, 0, 1)

    h1, h2 = psi_(2.0) - psi_(1.0), psi_(3.0) - psi_(2.0)
    check("lln kernel", [h1.sum() * du, (h1 * h1).sum() * du, (h1 * h2).sum() * du],
          [1.0, 1 - ell / 3, ell / 6], 1e-4)

# 例題: CIR の拡散係数
D = np.diff([4, 5, 4, 6, 5])
nu2 = 1.5 * np.sum(D**2) / (0.1 * np.sum([4, 5, 4, 6]))
check("cir ex", [np.sum(D**2), nu2, nu2 * 2 / 3], [7, 5.526, 3.684], 1e-3)

# 雑音があるときの情報量: 固有値の和と行列の直接計算、極限 1/(8 omega s^{3/2})
for n_, s_, om_ in ((7, 1.3, 0.2), (60, 0.7, 0.05)):
    M0 = 2 * np.eye(n_) - np.eye(n_, k=1) - np.eye(n_, k=-1)
    S = s_ / n_ * np.eye(n_) + om_**2 * M0
    A_ = np.linalg.solve(S, np.eye(n_) / n_)
    lam = 4 * np.sin(np.arange(1, n_ + 1) * np.pi / (2 * (n_ + 1))) ** 2
    check("info matrix", 0.5 * np.trace(A_ @ A_), 0.5 * np.sum((s_ + om_**2 * n_ * lam) ** -2.0), 1e-9)
errs = []
for n_ in (10**4, 10**6):
    lam = 4 * np.sin(np.arange(1, n_ + 1) * np.pi / (2 * (n_ + 1))) ** 2
    val = 0.5 * np.sum((1.0 + 0.3**2 * n_ * lam) ** -2.0) / np.sqrt(n_)
    errs.append(abs(val * 8 * 0.3 - 1))
    print("info ratio", n_, val * 8 * 0.3)
true("info limit", errs[1] < errs[0] and errs[1] < 0.01)

# 仮定を外したときの値
check("mle delta=D/2", 1.5 * (1 - 0.5 / 3), 1.25, 1e-12)
for x_, ell in ((0.5, 0.5), (2.0, 0.2)):
    g_ = lambda z: 2 * (z - 1 + np.exp(-z)) / z**2
    true("iv delta<Delta biased up", g_(ell * x_) / g_(x_) > 1)

print("ALL OK" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
