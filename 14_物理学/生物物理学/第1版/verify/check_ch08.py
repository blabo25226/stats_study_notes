"""第8章の数値・恒等式・反例の確認（決定的）。不一致なら非0で終わる。

本文の式を写すだけでなく、打ち切った生成行列の定常分布を直接解く、二項分布の畳み込み、
総当たりの和、行列指数関数などの別の方法で同じ値になることを確かめる。
"""
import math

import numpy as np
import scipy.sparse as sp
from scipy.linalg import expm, solve_continuous_lyapunov
from scipy.sparse.linalg import spsolve
from scipy.stats import binom, nbinom, poisson

count = 0


def check(cond, msg):
    global count
    count += 1
    assert cond, msg


def close(a, b, msg, tol=1e-6):
    check(abs(a - b) <= tol * max(1.0, abs(b)), f"{msg}: {a} != {b}")


def stationary(states, transitions):
    """打ち切った状態空間で釣り合いの式を直接解く。transitions(x) -> [(y, rate)]"""
    index = {s: i for i, s in enumerate(states)}
    rows, cols, vals = [], [], []
    for s, i in index.items():
        for y, r in transitions(s):
            j = index.get(y)
            if j is None or r == 0:
                continue
            rows += [j, i]
            cols += [i, i]
            vals += [r, -r]
    n = len(states)
    Q = sp.csr_matrix((vals, (rows, cols)), shape=(n, n)).tolil()
    Q[0, :] = 1.0
    rhs = np.zeros(n)
    rhs[0] = 1.0
    return spsolve(Q.tocsr(), rhs)


def telegraph(kon, koff, ksyn, dm, M):
    states = [(g, m) for g in (0, 1) for m in range(M + 1)]

    def tr(x):
        g, m = x
        out = [((1 - g, m), kon if g == 0 else koff), ((g, m - 1), dm * m)]
        if g == 1:
            out.append(((g, m + 1), ksyn))
        return out

    pi = stationary(states, tr)
    a = np.array(states, dtype=float)
    mean = pi @ a
    cov = (a - mean).T @ (pi[:, None] * (a - mean))
    return mean, cov


def fano_formula(kon, koff, ksyn, dm):
    return 1 + ksyn * koff / ((kon + koff) * (kon + koff + dm))


# 定理8.5（テレグラフ）：直接解と式、命題8.6のリアプノフ方程式
for kon, koff, ksyn, dm, M in [(2, 0.7, 15, 1, 80), (1, 4, 20, 1, 90), (1, 3, 20, 1, 90), (0.5, 2, 40, 1, 130), (3, 12, 240, 6, 130)]:
    mean, cov = telegraph(kon, koff, ksyn, dm, M)
    p = kon / (kon + koff)
    close(mean[0], p, "p_on")
    close(mean[1], ksyn * p / dm, "mean m")
    close(cov[1, 1] / mean[1], fano_formula(kon, koff, ksyn, dm), "fano")
    close(cov[0, 1], ksyn * p * (1 - p) / (kon + koff + dm), "cov gm")
    A = np.array([[-(kon + koff), 0], [ksyn, -dm]], float)
    D = np.diag([2 * kon * (1 - p), 2 * ksyn * p])
    S = solve_continuous_lyapunov(A, -D)
    check(np.allclose(S, cov, rtol=1e-6), "lyapunov telegraph")
m1, c1 = telegraph(0.5, 2, 40, 1, 130)
m2, c2 = telegraph(3, 12, 240, 6, 130)
check(np.allclose(m1, m2) and np.allclose(c1, c2), "time scale")
close(m1[1], 8, "scale mean")
check(abs(c1[1, 1] / m1[1] - 10.1) < 0.05, "scale fano 10.1")
# 例題8.2
close(fano_formula(2, 0.7, 15, 1), 1 + 10.5 / 9.99, "ex tele")
check(abs(fano_formula(2, 0.7, 15, 1) - 2.05) < 0.005 and abs(1 + 15 / 0.7 - 22.4) < 0.05, "2.05/22.4")

# 定理8.4（2段階）：直接解と式
km, kp, dm, dp = 0.8, 3.0, 1.0, 0.4
Mm, Nn = 14, 80
states = [(m, n) for m in range(Mm + 1) for n in range(Nn + 1)]
pi = stationary(states, lambda x: [((x[0] + 1, x[1]), km), ((x[0] - 1, x[1]), dm * x[0]),
                                   ((x[0], x[1] + 1), kp * x[0]), ((x[0], x[1] - 1), dp * x[1])])
a = np.array(states, dtype=float)
mean = pi @ a
cov = (a - mean).T @ (pi[:, None] * (a - mean))
mbar, nbar = km / dm, kp * km / (dm * dp)
close(mean[1], nbar, "nbar", 1e-5)
close(cov[0, 0], mbar, "var m", 1e-5)
close(cov[0, 1], kp * mbar / (dm + dp), "cov mn", 1e-5)
close(cov[1, 1] / mean[1], 1 + kp / (dm + dp), "fano n", 1e-4)
close(cov[1, 1] / mean[1] ** 2, 1 / nbar + (dp / dm) / (1 + dp / dm) / mbar, "cv2 split", 1e-4)
S = solve_continuous_lyapunov(np.array([[-dm, 0], [kp, -dp]]), -np.diag([2 * dm * mbar, 2 * dp * nbar]))
check(np.allclose(S, cov, rtol=1e-4), "lyapunov two stage")

# 定理8.2と反例8.3（行列指数関数）
rho, d, t, M = 4, 1.0, 0.7, 40
Q = np.zeros((M + 1, M + 1))
for n in range(M + 1):
    if n < M:
        Q[n, n + 1] = rho * d
    if n > 0:
        Q[n, n - 1] = d * n
    Q[n, n] = -Q[n].sum()
pt = expm(Q * t)[rho]
n = np.arange(M + 1)
mu = pt @ n
close(mu, rho, "transient mean")
close((pt @ (n - mu) ** 2) / mu, 1 - math.exp(-2 * d * t), "transient fano")
# 自己相関 (8.6)：定常のポアソンから始めて E[m_t m_{t+s}]
st = poisson.pmf(n, rho)
cov_ts = (st * n) @ (expm(Q * t) @ n) - rho * rho
close(cov_ts, rho * math.exp(-d * t), "autocorrelation")

# 例題8.1
dmv, dpv = 0.693 / 5, 0.693 / 30
eta = dpv / dmv
nb_ = 20 * 0.5 / eta
F = 1 + 20 / (1 + eta)
check(abs(eta - 1 / 6) < 1e-12 and abs(nb_ - 60) < 1e-9 and abs(F - 18.14) < 0.01, "ecoli")
check(abs(F / nb_ - 0.302) < 0.001 and abs(math.sqrt(F / nb_) - 0.55) < 0.005, "ecoli cv")
corr = math.sqrt(eta * 20 / F) / (1 + eta)
direct = (20 * dmv * 0.5 / (dmv + dpv)) / math.sqrt(0.5 * nb_ * F)
close(corr, direct, "corr")
check(abs(corr - 0.37) < 0.005, "corr 0.37")

# 命題8.7と表8.2
for koff, m_t, f_t, err in [(1, 5.00, 2.67, 0.83), (10, 9.09, 8.58, 0.24), (100, 9.90, 10.71, 0.029), (1000, 9.99, 10.97, 0.0030)]:
    mean, cov = telegraph(1, koff, 10 * koff, 1, 300)
    f = cov[1, 1] / mean[1]
    check(abs(mean[1] - m_t) < 0.005 and abs(f - f_t) < 0.005, f"burst table {koff}")
    check(abs((11 - f) / 10 - err) < 0.05 * err, f"burst err {koff} {(11 - f) / 10}")
    x, y = 1 / koff, 2 / koff
    check(0 <= 10 - (f - 1) <= 10 * (x + y) + 1e-9, "burst bound")
# 大きいk_offで負の二項分布へ
states = [(g, m) for g in (0, 1) for m in range(121)]
pi = stationary(states, lambda x: [((1 - x[0], x[1]), 1 if x[0] == 0 else 2000), ((x[0], x[1] - 1), x[1]),
                                   ((x[0], x[1] + 1), 20000 if x[0] else 0)])
marg = pi.reshape(2, -1).sum(axis=0)
check(np.abs(marg - nbinom.pmf(np.arange(121), 1, 1 / 11)).sum() < 0.01, "NB limit")

# 定理8.8（混合ポアソン）
for lams, f_t in [((5, 15), 3.5), ((12, 24), 3.0)]:
    k = np.arange(150)
    pm = 0.5 * poisson.pmf(k, lams[0]) + 0.5 * poisson.pmf(k, lams[1])
    mu = pm @ k
    close(pm @ (k - mu) ** 2 / mu, f_t, "mixed", 1e-8)

# 定理8.9と反例（総当たりの和）
k = np.arange(60)


def moments(joint):
    X, Y = np.meshgrid(k, k, indexing="ij")
    ex, ey = (joint * X).sum(), (joint * Y).sum()
    return (joint * X * Y).sum() - ex * ey, 0.5 * (joint * (X - Y) ** 2).sum()


J = 0.5 * sum(np.outer(poisson.pmf(k, v), poisson.pmf(k, v)) for v in (5, 15))
ext, intr = moments(J)
close(ext, 25, "dual ext", 1e-8)
close(intr, 10, "dual int", 1e-8)
lam = 6.0
ext, intr = moments(np.diag(poisson.pmf(k, lam)))
close(ext, lam, "break H2", 1e-8)
for lam_, c_ in [(2.0, 1), (6.0, 1), (6.0, 3)]:  # (H3)だけを外す：X2 = Y + c
    shifted = np.concatenate([np.zeros(c_), poisson.pmf(k[:-c_], lam_)])
    ext, intr = moments(np.outer(poisson.pmf(k, lam_), shifted))
    check(abs(ext) < 1e-8, "break H3 cov")
    close(intr, lam_ + c_ ** 2 / 2, "break H3", 1e-8)


# 定理8.11（薄化：二項分布の畳み込み）
def thin_stats(pmf, p):
    n = np.arange(len(pmf))
    py = binom.pmf(n[:, None], n[None, :], p) @ pmf
    mu = py @ n
    return mu, py @ (n - mu) ** 2


n = np.arange(600)
base = nbinom.pmf(n, 4, 1 / 11)  # F = 11
for p, f_t in [(0.1, 2.0), (0.9, 10.0)]:
    mu, v = thin_stats(base, p)
    close(v / mu, f_t, "thin", 1e-6)
# 負の二項の薄化は NB(k, p b)
py = binom.pmf(n[:, None], n[None, :], 0.3) @ base
check(np.abs(py[:200] - nbinom.pmf(n[:200], 4, 1 / (1 + 3.0))).max() < 1e-10, "thinned NB")

# 演習
d1 = 0.693 / 5
close(0.2772 / d1, 2.0, "A1", 1e-9)
check(abs(math.exp(-2) - 0.135) < 0.001 and abs(0.3679 ** 2 - 0.135) < 0.001, "A1 p0")
check(abs(1 + 20 / 1.1 - 19.18) < 0.005 and abs(19.18 / 400 - 0.04795) < 1e-6 and abs(math.sqrt(0.04795) - 0.219) < 5e-4, "A2")
mean, cov = telegraph(1, 3, 20, 1, 90)
close(mean[1], 5, "A3 mean")
close(cov[1, 1], 20, "A3 var")
mu, v = thin_stats(nbinom.pmf(n, 10, 0.2), 0.1)  # 平均40、F=5
close(mu, 4, "A4 mean")
close(v / mu, 1.4, "A4 F")
close(v / mu ** 2, 0.35, "A4 cv2")
check(abs((1 + 10 / 1.1) / 400 - 0.0252) < 5e-5, "B1")
for mm in (1, 2, 4, 8):
    b = 400 * 0.1 / mm
    check(abs((1 + b / 1.1) / 400 - (1 / 400 + 0.1 / 1.1 / mm)) < 1e-12, "B1 general")
close(math.exp(-10 * 2 * 0.693 / 10), 0.25, "B2", 1e-3)
check((10900 - 1e4) / 1e4 == 0.09 and 400 / 1e4 == 0.04, "B3")
kk = np.arange(2000)
pm = nbinom.pmf(kk, 4, 1 / 6)
mu = pm @ kk
close(mu, 20, "B4 mean")
close(pm @ (kk - mu) ** 2, 120, "B4 var")
# 混合の分布は数値積分で確認
from scipy.integrate import quad
from scipy.stats import gamma as gam
for j in (0, 3, 20, 45):
    val = quad(lambda x: poisson.pmf(j, x) * gam.pdf(x, 4, scale=5), 0, 400, limit=200)[0]
    close(val, nbinom.pmf(j, 4, 1 / 6), "B4 mixture", 1e-7)
t_min = (2.7 + math.sqrt(7.29 + 0.72)) / 0.2
check(abs(t_min - 27.65) < 0.005, "B5 root")
mean, cov = telegraph(1, 27.66, 276.6, 1, 300)
check((cov[1, 1] / mean[1] - 1) / 10 >= 0.9, "B5 above")
mean, cov = telegraph(1, 27.6, 276, 1, 300)
check((cov[1, 1] / mean[1] - 1) / 10 < 0.9, "B5 below")


def cv2_c1(nbar):
    return (1 + 20 / 1.1) / nbar + 0.09


check(abs(cv2_c1(100) - 0.282) < 5e-4 and abs(cv2_c1(10000) - 0.092) < 5e-4, "C1")
# C2：P が2値（平均0.1、標準偏差0.03）で総当たり
for N_pmf, F, mu0 in [(poisson.pmf(np.arange(200), 40), 1.0, 40), (nbinom.pmf(n, 10, 0.2), 5.0, 40)]:
    nn = np.arange(len(N_pmf))
    py = sum(0.5 * binom.pmf(nn[:, None], nn[None, :], q) @ N_pmf for q in (0.07, 0.13))
    m = py @ nn
    lhs = py @ (nn - m) ** 2 / m
    close(lhs, 1 + 0.1 * (F - 1) + 0.0009 / 0.1 * (F + mu0 - 1), "C2 formula", 1e-6)
    if F == 1:
        close(lhs, 1.36, "C2 value", 1e-6)

# C3：テレグラフ＋タンパク質の3成分。式、リアプノフ方程式、打ち切った生成行列の直接解
def c3_formula(kon, koff, ksyn, dm, kp, dp):
    K = kon + koff
    Fm = fano_formula(kon, koff, ksyn, dm)
    return 1 + kp / (dm + dp) * (1 + (Fm - 1) * (K + dm + dp) / (K + dp))


def c3_lyap(kon, koff, ksyn, dm, kp, dp):
    p = kon / (kon + koff)
    nbar = kp * ksyn * p / (dm * dp)
    A = np.array([[-(kon + koff), 0, 0], [ksyn, -dm, 0], [0, kp, -dp]], float)
    D = np.diag([2 * kon * (1 - p), 2 * ksyn * p, 2 * dp * nbar])
    return solve_continuous_lyapunov(A, -D), nbar


for pars in [(1, 3, 20, 1, 5, 0.2), (2, 0.7, 15, 1, 3, 0.4)]:
    S, nbar = c3_lyap(*pars)
    close(S[2, 2] / nbar, c3_formula(*pars), "C3 formula", 1e-9)
check(abs(c3_formula(1, 3, 20, 1, 5, 0.2) - 20.64) < 0.005 and abs(1 + 5 / 1.2 - 5.17) < 0.005, "C3 value")
kon, koff, ksyn, dm, kp, dp = 1, 2, 6, 1, 2, 0.5
states = [(g, m, q) for g in (0, 1) for m in range(23) for q in range(61)]
pi = stationary(states, lambda x: [((1 - x[0], x[1], x[2]), kon if x[0] == 0 else koff),
                                   ((x[0], x[1] + 1, x[2]), ksyn if x[0] else 0), ((x[0], x[1] - 1, x[2]), dm * x[1]),
                                   ((x[0], x[1], x[2] + 1), kp * x[1]), ((x[0], x[1], x[2] - 1), dp * x[2])])
a = np.array(states, dtype=float)
mean = pi @ a
var_n = pi @ (a[:, 2] - mean[2]) ** 2
close(var_n / mean[2], c3_formula(kon, koff, ksyn, dm, kp, dp), "C3 direct", 1e-4)

# 8.9節と演習D1：時間差の共分散
kon, koff, ksyn, dm, M, s = 1, 4, 20, 1, 60, 0.6
states = [(g, m) for g in (0, 1) for m in range(M + 1)]
index = {x: i for i, x in enumerate(states)}
Q = np.zeros((len(states), len(states)))
for (g, m), i in index.items():
    for y, r in [((1 - g, m), kon if g == 0 else koff), ((g, m - 1), dm * m), ((g, m + 1), ksyn * g)]:
        if y in index and r > 0:
            Q[i, index[y]] += r
            Q[i, i] -= r
a = np.array(states, dtype=float)
pi = stationary(states, lambda x: [((1 - x[0], x[1]), kon if x[0] == 0 else koff),
                                   ((x[0], x[1] - 1), dm * x[1]), ((x[0], x[1] + 1), ksyn * x[0])])
mean, cov = telegraph(kon, koff, ksyn, dm, M)
lhs = (pi * a[:, 1]) @ (expm(Q * s) @ a[:, 1]) - mean[1] ** 2
K = kon + koff
rhs = cov[1, 1] * math.exp(-dm * s) + ksyn * cov[0, 1] * (math.exp(-K * s) - math.exp(-dm * s)) / (dm - K)
close(lhs, rhs, "telegraph autocov", 1e-6)
n2 = np.arange(41)
Q = np.zeros((41, 41))
acc = 0.0
for lam_ in (5, 15):  # 速さが細胞ごとに固定の混合
    Q[:] = 0
    for i in range(41):
        if i < 40:
            Q[i, i + 1] = lam_
        if i > 0:
            Q[i, i - 1] = i
        Q[i, i] = -Q[i].sum()
    acc += 0.5 * ((poisson.pmf(n2, lam_) * n2) @ (expm(Q * s) @ n2))
close(acc - 100, 25 + 10 * math.exp(-s), "mixture autocov", 1e-6)

# C2(3)：P が 0 か 1
nn = np.arange(600)
py = 0.5 * nbinom.pmf(nn, 10, 0.2)
py[0] += 0.5
mu = py @ nn
close(py @ (nn - mu) ** 2 / mu, 25, "C2 (3)", 1e-6)
# NB(alpha, beta) の確率関数
al, be = 4.0, 5.0
for j in (0, 1, 7, 30):
    val = math.exp(math.lgamma(al + j) - math.lgamma(al) - math.lgamma(j + 1)) * (1 + be) ** -al * (be / (1 + be)) ** j
    close(val, nbinom.pmf(j, al, 1 / (1 + be)), "NB pmf", 1e-10)

print(f"all {count} checks passed")
