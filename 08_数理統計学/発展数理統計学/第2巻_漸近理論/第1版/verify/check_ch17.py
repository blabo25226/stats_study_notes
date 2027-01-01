"""第17章の本文と解答の数値・恒等式・有限の例を確かめる。不一致なら非0で終わる。"""
import math

import numpy as np

n_ok = 0


def chk(cond, label):
    global n_ok
    assert cond, label
    n_ok += 1


def near(a, b, tol, label):
    chk(abs(a - b) <= tol, f"{label}: {a} vs {b}")


def Phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def stationary(P):
    m = len(P)
    A = np.vstack([P.T - np.eye(m), np.ones(m)])
    b = np.zeros(m + 1)
    b[-1] = 1
    return np.linalg.lstsq(A, b, rcond=None)[0]


rng = np.random.default_rng(20261241)

# AR(1) の恒等式
th, n = 0.7, 500
e = rng.standard_normal(n)
X = np.zeros(n + 1)
for k in range(1, n + 1):
    X[k] = th * X[k - 1] + e[k - 1]
lhs = (1 - th**2) * np.sum(X[:-1]**2)
rhs = -X[n]**2 + 2 * th * np.sum(X[:-1] * e) + np.sum(e**2)
near(lhs, rhs, 1e-8, "AR identity")

# リンデベルグの反例: 特性関数の零点
t = math.pi / math.sqrt(2)
near(math.cos(t / math.sqrt(2)) * math.exp(-t * t / 4), 0, 1e-15, "cf zero")

# 情報量がランダムな例: 尖度
ratio = 3 * (1 + 16) / 2 / 2.5**2
near(ratio, 4.08, 1e-12, "kurtosis")

# スコアの恒等式 (ポアソン): E xi = 0, E xi^2 = -E d2
for theta, c in [(0.7, 1), (1.3, 2)]:
    lam = theta * c
    ks = np.arange(0, 80)
    pm = np.array([math.exp(-lam + k * math.log(lam) - math.lgamma(k + 1)) for k in ks])
    xi = ks / theta - c
    near(pm @ xi, 0, 1e-10, "E xi")
    near(pm @ xi**2, c / theta, 1e-10, "info")
    near(pm @ (ks / theta**2), c / theta, 1e-10, "obs info mean")

# マルコフ連鎖: 条件つき共分散と Sigma、周期2の例
p = 0.3
P = np.array([[0, p, 1 - p], [1, 0, 0], [1, 0, 0]])
pi = stationary(P)
near(pi[0], 0.5, 1e-12, "pi1 periodic")
near(p * (1 - p) / pi[0], 2 * p * (1 - p), 1e-12, "var periodic")
chk(np.allclose(np.linalg.matrix_power(P, 2) @ P, P), "period 2")
for i in range(3):
    V = np.diag(P[i]) - np.outer(P[i], P[i])
    near(np.linalg.eigvalsh(V).min(), 0, 1e-12, "cov psd")
# 対の連鎖の定常分布 pi_i p_ij
Q = np.array([[0.75, 0.25], [0.2, 0.8]])
pq = stationary(Q)
states = [(i, j) for i in range(2) for j in range(2)]
T = np.array([[Q[j, l] if k == j else 0 for (k, l) in states] for (i, j) in states])
mu = np.array([pq[i] * Q[i, j] for i, j in states])
near(np.abs(mu @ T - mu).max(), 0, 1e-12, "pair chain")

# 最尤の最大性 (Gibbs)
nij = np.array([36, 12])
ph = nij / nij.sum()
best = nij @ np.log(ph)
for q in rng.uniform(0.01, 0.99, 200):
    chk(nij @ np.log([q, 1 - q]) <= best + 1e-12, "gibbs")

# 例題: 遺伝子
a, b = 12 / 48, 12 / 52
near(math.sqrt(a * (1 - a) / 48), 0.0625, 1e-12, "se p12")
near(1.96 * 0.0625, 0.1225, 1e-12, "half")
near(b / (a + b), 0.48, 1e-12, "pi1")
v = (b / (a + b)**2)**2 * a * (1 - a) / 48 + (a / (a + b)**2)**2 * b * (1 - b) / 52
near(v, 0.00789, 2e-5, "var pi1")
near(math.sqrt(v), 0.0888, 1e-4, "se pi1")
lam = 1 - a - b
near(v, 0.48 * 0.52 * (1 + lam) / (1 - lam) / 100, 1e-12, "closed form")
near(0.48 - 1.96 * math.sqrt(v), 0.306, 1e-3, "ci lo")
near(0.48 + 1.96 * math.sqrt(v), 0.654, 1e-3, "ci hi")

# OU: 例題、対数尤度比の恒等式
kh = (50 - 0.36) / 48
near(kh, 1.034, 5e-4, "kappa hat")
near(math.sqrt(2 * kh / 50), 0.203, 1e-3, "se1")
near(1 / math.sqrt(24), 0.204, 1e-3, "se2")
for se, lo, hi in [(0.203, 0.636, 1.432), (0.204, 0.634, 1.434)]:
    near(kh - 1.96 * se, lo, 6e-4, "ci lo")
    near(kh + 1.96 * se, hi, 6e-4, "ci hi")
near(2 * Phi(1) - 1, 0.6826, 2e-4, "P delta>0")

# C1: E J の式
for h in (1.0, -0.5, 2.0):
    s = (np.arange(200000) + 0.5) / 200000
    num = np.mean((1 - np.exp(-2 * h * s)) / (2 * h))
    near(num, (math.exp(-2 * h) + 2 * h - 1) / (4 * h * h), 1e-8, "EJ")
near((math.exp(-2) + 1) / 4, 0.284, 1e-3, "EJ1")

# C1 補足: U_t = sqrt(h) Y_{t/h} で T*kappa_hat = h * kappa_hat^U (格子上の道で恒等)
for h in (0.5, 3.0, 40.0):
    m = 2000
    Ys = np.concatenate([[0.0], np.cumsum(np.random.default_rng(7).standard_normal(m)) / math.sqrt(m)])
    U = math.sqrt(h) * Ys
    IY = np.sum(Ys[:-1]**2) / m
    IU = np.sum(U[:-1]**2) * h / m
    near(IU, h * h * IY, 1e-9 * h * h, "C1 area")
    near(h * (h - U[-1]**2) / (2 * IU), (1 - Ys[-1]**2) / (2 * IY), 1e-9, "C1 scaling")

# 例17.7: n=2 では制約なしの最小点が範囲 |theta|<1 の外に出うる。B2: 端の場合の確率
near((1.0 * 2.0) / 1.0**2, 2.0, 0, "AR n=2 outside")
for t in (0.2, 0.6, 0.9):
    chk(t**999 + (1 - t)**999 < 1e-30, "B2 boundary prob (a class)")
near(0.6 * 0.693, 0.416, 5e-4, "B1 numeric")

# A1, A2
near(math.sqrt(.1875 / 40), 0.0685, 1e-4, "A1 se")
near(0.25 - 1.96 * 0.0685, 0.116, 1e-3, "A1 lo")
near(math.sqrt(2 * .1875 / 40), 0.0968, 1e-4, "A1 se pi")
near(0.5 - 1.96 * 0.0968, 0.310, 1e-3, "A1 pi lo")
near((100 - 0.16) / 104, 0.960, 1e-3, "A2")
near(math.sqrt(1.92 / 100), 0.139, 1e-3, "A2 se1")
near(1 / math.sqrt(52), 0.139, 1e-3, "A2 se2")

# B1: theta = log 2
th = math.log(2)
Y = np.array([[math.exp(-th), 1 - math.exp(-th)], [math.exp(-2 * th), 1 - math.exp(-2 * th)]])
near(stationary(Y)[1], 2 / 3, 1e-12, "B1 pi")
near(th / (1 + 2 / 3), 0.416, 1e-3, "B1 var")

# B2: b 連鎖の定常分布
for t in (0.2, 0.6, 0.9):
    R = np.array([[t, 1 - t], [1, 0]])
    near(stationary(R)[0], 1 / (2 - t), 1e-12, "B2 pi")

# B3
near(Phi(2 / 0.8 - 1.645), 0.80, 0.005, "B3 power")

# B4
k4 = (8 - 900) / 1800
near(k4, -0.496, 5e-4, "B4 kappa")
near(k4 - 1.96 / 30, -0.561, 1e-3, "B4 lo")
near(k4 + 1.96 / 30, -0.430, 1e-3, "B4 hi")
ah = -k4
half = 2 * ah * math.exp(-ah * 8) * 12.706
near(half, 0.239, 5e-4, "B4 half")
near(k4 + half, -0.257, 5e-4, "B4 hi2")
near(k4 - half, -0.735, 5e-4, "B4 lo2")
near(0.01832 * (1 + 0.035 + 0.035**2 / 2), 0.01897, 1e-5, "B4 exp")
near(2 / math.pi * math.atan(12.706), 0.95, 1e-4, "cauchy quantile")

# C2
for k in (0.3, 1.0, 3.0):
    for d in (1.0, 0.1, 0.001):
        ph = math.exp(-k * d)
        near((1 - ph**2) / (ph**2 * d**2), math.expm1(2 * k * d) / d**2, 1e-6 / d**2, "C2 var")
        chk(math.expm1(2 * k * d) / d >= 2 * k, "C2 ineq")

# C3
W = (0.75 - 12 / 52)**2 / (0.48 * 0.52 * (1 / 48 + 1 / 52))
near(W, 26.96, 0.02, "C3 W")
for q in (0.2, 0.7):
    near(q * (1 - q) / q + q * (1 - q) / (1 - q), 1, 1e-12, "C3 var")

# 実験の結果ファイルの確認(sim_ch17.py の出力)
import json
import pathlib
res = json.loads(pathlib.Path(__file__).with_name("sim_ch17_result.json").read_text(encoding="utf-8"))
chk(all(r["ok"] for r in res["rows"]), "sim")
val = {r["label"]: round(r["p"], 4) for r in res["rows"]}
for label, want in [("k1 P(Z<=-1)", 0.125), ("k1 P(Z<=0)", 0.470), ("k1 P(Z<=1)", 0.810),
                    ("k0 T=10", 0.679), ("k0 T=100", 0.688),
                    ("km P(|W|<=1)", 0.500), ("km P(|W|<=3)", 0.795)]:
    near(val[label], want, 6e-4, "text " + label)
rows = {r["label"]: r for r in res["rows"]}
for c, want in [(-1, 0.125), (0, 0.472), (1, 0.807)]:
    r = rows[f"k1 P(Z<={c})"]
    near(r["target"], want, 6e-4, "text exact")
    chk(abs(r["p"] - r["limit"]) > 8 * r["se"], "limit is off by more than 8 SE")
for label, want in [("k1 P(Z<=-1)", 0.0023), ("k1 P(Z<=0)", 0.0035), ("k1 P(Z<=1)", 0.0028),
                    ("k0 T=10", 0.0033), ("k0 T=100", 0.0033),
                    ("km P(|W|<=1)", 0.0035), ("km P(|W|<=3)", 0.0029)]:
    near(rows[label]["se"], want, 5e-5, "text se " + label)

# 特性関数の式: u=0 で 1、平均の一致、小さな T の乱数との一致
from sim_ch17 import cf_q, exact_k1

kap, k, T = 1.0, 1.1, 3.0
h = 1e-6
ph = cf_q(np.arange(0, 3) * h, k, kap, T)
near(abs(ph[0] - 1), 0, 1e-12, "cf(0)")
EA = T / (2 * kap) - (1 - math.exp(-2 * kap * T)) / (4 * kap**2)
EX2 = (1 - math.exp(-2 * kap * T)) / (2 * kap)
near((-3 * ph[0] + 4 * ph[1] - ph[2]).imag / (2 * h), EX2 + 2 * k * EA, 1e-6, "cf mean")
m, ns = 100000, 600
dt = T / ns
phi, sd = math.exp(-kap * dt), math.sqrt((1 - math.exp(-2 * kap * dt)) / (2 * kap))
x, area = np.zeros(m), np.zeros(m)
for _ in range(ns):
    y = phi * x + sd * rng.standard_normal(m)
    area += 0.5 * dt * (x * x + y * y)
    x = y
u0 = 0.4
near(abs(np.mean(np.exp(1j * u0 * (x * x + 2 * k * area))) - cf_q(np.array([0, u0]), k, kap, T)[1]),
     0, 0.01, "cf mc")

# D1: 正になる確率
near(2 * (1 - Phi(1)), 0.317, 5e-4, "D1 prob")

# B2: 観測情報量（2階差分で確かめる）。簡約した形は両方の度数が正の場合に限る
def _info(ns, nc, t, d=1e-4):
    l = lambda u: ns * math.log(u) + nc * math.log(1 - u)
    return -(l(t + d) - 2 * l(t) + l(t - d)) / d**2


for ns, nc in ((7, 3), (1, 0), (0, 4)):
    t = 1 / 3
    near(_info(ns, nc, t), ns / t**2 + nc / (1 - t)**2, 1e-4, "B2 info")
near((7 / .7**2 + 3 / .3**2), 10 / (.7 * .3), 1e-9, "B2 info simplified")
near(1 / (1 / 3)**2, 9.0, 1e-12, "B2 (1,0): general")
near(1 / ((1 / 3) * (2 / 3)), 4.5, 1e-12, "B2 (1,0): simplified fails")

# D1: 連続側で観測情報量により規格化した量 sqrt(A_T) khat_T / sigma = (1-Y1^2)/(2 sqrt(int Y^2))
T, sig, IY, Y1 = 7.0, 1.3, 0.8, -0.6
AT, XT = sig**2 * T**2 * IY, sig * math.sqrt(T) * Y1
khat = (sig**2 * T - XT**2) / (2 * AT)
near(math.sqrt(AT) * khat / sig, (1 - Y1**2) / (2 * math.sqrt(IY)), 1e-12, "D1 scaling")

# 吸収のある連鎖: P(n1=2)
near(0.5**2, 0.25, 0, "absorb")

print("check_ch17: OK", n_ok)
