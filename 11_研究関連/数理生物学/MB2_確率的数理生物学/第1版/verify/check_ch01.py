"""MB2 第1章の数値・恒等式・有限の反例の確認。不一致があれば非0で終了する（assert）。乱数は使わない（sim_ch01.py を参照）。

本文の式を写すだけでなく、行列指数関数、定常の連立方程式の数値解、打ち切った行列、数値積分で同じ値を出す。
"""
import itertools
import math
from fractions import Fraction as F

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.linalg import expm, null_space
from scipy.stats import poisson

n_checks = 0


def ok(cond, msg):
    global n_checks
    n_checks += 1
    assert cond, msg


def close(a, b, tol, msg):
    ok(np.all(np.abs(np.asarray(a) - np.asarray(b)) <= tol), f"{msg}: {a} vs {b}")


def Qmat(n, rates):
    Q = np.zeros((n, n))
    for (i, j), r in rates.items():
        Q[i, j] += r
    np.fill_diagonal(Q, Q.diagonal() - Q.sum(axis=1))
    return Q


def stat(Q):
    ns = null_space(Q.T)
    ok(ns.shape[1] == 1, "定常分布が1次元")
    v = ns[:, 0]
    return v / v.sum()


def bd(N, lam, mu):
    r = {}
    for n in range(N):
        if lam(n) > 0:
            r[(n, n + 1)] = lam(n)
        if mu(n + 1) > 0:
            r[(n + 1, n)] = mu(n + 1)
    return Qmat(N + 1, r)


# --- 2状態の例題 ---
Q2 = Qmat(2, {(0, 1): 0.2, (1, 0): 0.3})
p = expm(4 * Q2.T) @ np.array([1.0, 0.0])
close(p[1], 0.4 * (1 - math.exp(-2)), 1e-12, "p1(4) 行列指数")
sol = solve_ivp(lambda t, y: [0.2 * (1 - y[0]) - 0.3 * y[0]], (0, 4), [0.0], rtol=1e-11, atol=1e-13)
close(sol.y[0, -1], p[1], 1e-9, "p1(4) ODE")
close(0.4 * (1 - 0.1353), 0.3459, 5e-5, "本文の値")
s = 0.5
Pi = np.array([[0.6, 0.6], [0.4, 0.4]])
R = np.eye(2) - Pi
close(R @ R, R, 1e-12, "R^2=R")
close(Q2.T, -s * R, 1e-12, "A=-sR")
close(np.array([1.0, 0.0]) @ Q2.T, [-0.2, 0.3], 1e-12, "誤った向き")
# ジャンプ連鎖は (1/2,1/2)
close(stat(np.array([[-1.0, 1.0], [1.0, -1.0]])), [0.5, 0.5], 1e-12, "jump 2")

# --- 率と確率 ---
close(1 - math.exp(-1), 1 - 0.3679, 5e-5, "5分")
close(1 - math.exp(-4), 1 - 0.0183, 5e-5, "20分")

# --- 反例: 収束しない（打ち切りで確かめる） ---
M = 200
r = {(1, 0): 1.0, (1, 2): 1.0}
for n in range(2, M):
    r[(n, n + 1)] = 1.0
P = expm(80 * Qmat(M + 1, r))
close(P[1, 0], 0.5, 1e-9, "逃げる連鎖の吸収確率")
ok(P[1, 2:20].max() < 1e-3, "逃げる状態の確率は0へ")

# --- mRNA: 打ち切った行列指数関数とポアソン ---
k, d = 2.0, 0.2
Qm = bd(80, lambda n: k, lambda n: d * n)
P5 = expm(5 * Qm)[0]
m5 = 10 * (1 - math.exp(-1))
close(P5, poisson.pmf(np.arange(81), m5), 1e-10, "Po(m(5))")
close(10 * (1 - 0.3679), 6.321, 5e-4, "m(5)")
# 演習 B2: n0 からの分布
n0, t = 4, 3.0
e = math.exp(-d * t)
m = k / d * (1 - e)
conv = np.convolve([math.comb(n0, j) * e**j * (1 - e) ** (n0 - j) for j in range(n0 + 1)], poisson.pmf(np.arange(81), m))[:81]
Pn = expm(t * Qm)[n0]
close(Pn[:60], conv[:60], 1e-10, "B2 分布")
x = np.arange(81)
close(Pn @ x, n0 * e + m, 1e-8, "B2 平均")
close(Pn @ x**2 - (Pn @ x) ** 2, n0 * e * (1 - e) + m, 1e-7, "B2 分散")
# ジャンプの直前の分布
pi = poisson.pmf(x[:60], 10)
varpi = pi * (k + d * x[:60]) / (2 * k)
close(varpi.sum(), 1, 1e-10, "varpi 合計")
close(varpi[0], pi[0] / 2, 1e-15, "varpi0")
close(pi[:10].sum(), 0.4579, 5e-5, "時間の割合(<=9)")
close(varpi[:10].sum(), 0.3954, 5e-5, "直前の頻度(<=9)")
close(poisson.cdf(5, m5), 0.3956, 5e-5, "cdf")
# varpi がジャンプ連鎖の定常分布（打ち切りの端を除く）
for n in range(1, 50):
    inflow = varpi[n - 1] * k / (k + d * (n - 1)) + varpi[n + 1] * d * (n + 1) / (k + d * (n + 1))
    close(inflow, varpi[n], 1e-12, "varpi R = varpi")

# --- 非爆発の命題: 漸化式の増大と反例の例 ---
def reuter(lam, mu, theta, N):
    z = [1.0, 1.0 + theta / lam(0)]
    for n in range(1, N):
        z.append(z[n] + (theta * z[n] + mu(n) * (z[n] - z[n - 1])) / lam(n))
    return z


z = reuter(lambda n: 2.0, lambda n: 0.2 * n, 1.0, 200)
ok(all(b > a for a, b in zip(z, z[1:])) and z[-1] > 1e6, "mRNA: 非有界")
z = reuter(lambda n: (n + 1.0) ** 2, lambda n: 0.0, 1.0, 4000)
ok(z[-1] < math.exp(math.pi**2 / 6) + 1e-9, "n^2 の出生は有界解をもつ（爆発）")

# --- 流行に達する確率（3通り）---
lam_, mu_ = (lambda n: 2 * n * (10 - n) / 10), (lambda n: float(n))
Qs = bd(3, lam_, mu_)
Qs[3] = 0
Ps = expm(200 * Qs)
close(Ps[1, 3], 72 / 137, 1e-10, "h1 行列指数")
h1, h2 = F(72, 137), F(112, 137)
ok(h1 == F(9, 14) * h2 and h2 == (F(16, 5) + 2 * h1) / F(26, 5), "h 連立")
close(72 / 137, 0.526, 5e-4, "丸め")
# 全体の定常分布は delta_0
Qf = bd(10, lam_, mu_)
close(stat(Qf), np.eye(11)[0], 1e-10, "delta0")
close(2 * 5 * (10 - 5) / 10, 5, 1e-12, "平衡点 y=5")

# --- 3状態の輪 ---
def ring(kp, km):
    r = {}
    for i in range(3):
        j = (i + 1) % 3
        if kp[i]:
            r[(i, j)] = kp[i]
        if km[i]:
            r[(j, i)] = km[i]
    return Qmat(3, r)


def ring_w(kp, km):
    w = []
    for o in range(3):
        a, b = [kp[(o + i) % 3] for i in range(3)], [km[(o + i) % 3] for i in range(3)]
        w.append(a[1] * a[2] + a[2] * b[0] + b[0] * b[1])
    return w


def irreducible(Q):
    return np.all(np.linalg.matrix_power((Q > 0).astype(int) + np.eye(3, dtype=int), 2) > 0)


cnt = 0
for vals in itertools.product([0, 1, 3], repeat=6):
    kp, km = vals[:3], vals[3:]
    Q = ring(kp, km)
    if not irreducible(Q):
        continue
    cnt += 1
    w = ring_w(kp, km)
    pi = stat(Q)
    close(pi, np.array(w) / sum(w), 1e-9, f"pi 木の式 {vals}")
    J = [pi[i] * kp[i] - pi[(i + 1) % 3] * km[i] for i in range(3)]
    close(J, (np.prod(kp) - np.prod(km)) / sum(w), 1e-9, f"J {vals}")
    db = max(abs(v) for v in J) < 1e-9
    ok(db == (np.prod(kp) == np.prod(km)), f"同値 {vals}")
ok(cnt > 200, f"既約な組の数 {cnt}")
for kp, km, pi_, J_ in [((3, 2, 1), (1, 2, 3), (1 / 7, 3 / 7, 3 / 7), 0), ((3, 2, 1), (1, 1, 1), (4 / 20, 7 / 20, 9 / 20), 0.25),
                        ((2, 1, 4), (1, 2, 4), (0.25, 0.5, 0.25), 0), ((2, 1, 8), (1, 2, 4), (9 / 28, 0.5, 5 / 28), 1 / 7)]:
    pi = stat(ring(kp, km))
    close(pi, pi_, 1e-10, "例の pi")
    close(pi[0] * kp[0] - pi[1] * km[0], J_, 1e-10, "例の J")

# 逆向きの連鎖（演習 B4、D1）
kp, km = (3, 2, 1), (1, 1, 1)
Q = ring(kp, km)
pi = stat(Q)
Qh = np.diag(1 / pi) @ Q.T @ np.diag(pi)
close(Qh.sum(axis=1), 0, 1e-12, "逆向きの行和")
close([Qh[0, 1], Qh[1, 2], Qh[2, 0]], [7 / 4, 9 / 7, 4 / 9], 1e-12, "逆向き kappa+")
close([Qh[1, 0], Qh[2, 1], Qh[0, 2]], [12 / 7, 14 / 9, 9 / 4], 1e-12, "逆向き kappa-")
close(Qh[2, 0] + Qh[2, 1], 2, 1e-12, "開の率")
for t in (0.1, 0.7, 2.0):
    P1, P2 = expm(t * Q), expm(t * Qh)
    for A, B in itertools.product([[2], [0, 1]], repeat=2):
        v1 = sum(pi[i] * P1[i, j] for i in A for j in B)
        v2 = sum(pi[i] * P2[i, j] for i in A for j in B)
        close(v1, v2, 1e-12, "開閉の2時刻")
    Mc, Mh = Q[:2, :2], Qh[:2, :2]
    s1 = np.array([Q[2, 0], Q[2, 1]]) / 2 @ expm(t * Mc) @ np.ones(2)
    s2 = np.array([Qh[2, 0], Qh[2, 1]]) / 2 @ expm(t * Mh) @ np.ones(2)
    close(s1, s2, 1e-10, "閉の長さの生存関数")
t = 1e-5
P1 = expm(t * Q)
close((pi[0] * P1[0, 1] - pi[1] * P1[1, 0]) / t, 0.25, 1e-4, "B4 (2)")

# --- 時間の割合と直前の頻度（定理の式とジャンプ連鎖の固有ベクトル）---
rng_rates = [{(0, 1): 1, (1, 0): 2, (1, 2): 2, (2, 1): 4}, {(0, 1): 3, (1, 2): 2, (2, 0): 1, (1, 0): 1, (2, 1): 1, (0, 2): 1}]
for rates in rng_rates:
    Q = Qmat(3, rates)
    pi = stat(Q)
    q = -Q.diagonal()
    Rj = Q / q[:, None] + np.eye(3)
    v = stat(Rj - np.eye(3))
    close(v, pi * q / (pi @ q), 1e-10, "varpi")
pi = stat(Qmat(3, rng_rates[0]))
close(pi, [4 / 7, 2 / 7, 1 / 7], 1e-12, "A5 pi")
close(pi * [1, 4, 4] / (pi @ [1, 4, 4]), [0.25, 0.5, 0.25], 1e-12, "A5 varpi")

# --- 演習 A1–A3 ---
Q = Qmat(3, {(0, 1): 1.3, (1, 0): 0.7, (1, 2): 0.4})
close(stat(Q), [0, 0, 1], 1e-10, "A1")
Q = bd(3, lambda n: 0.0, lambda n: 0.2 * n)
close(expm(5 * Q)[3, 3], math.exp(-3), 1e-12, "A2 (3)")
close(math.exp(-3), 0.0498, 5e-5, "付表 e^-3")
T = np.linalg.solve(Q[1:, 1:], -np.ones(3))
close(T[2], 55 / 6, 1e-10, "A2 (4)")
A = np.array([[-2.0, 1], [2, -1]])
close((expm(A / 3) @ [1, 0])[1], 2 / 3 * (1 - math.exp(-1)), 1e-12, "A3")
close(2 / 3 * 0.6321, 0.4214, 5e-5, "A3 値")

# --- 演習 B1 ---
Qb = bd(60, lambda n: n + 1.0, lambda n: float(n * n))
pi = stat(Qb)
close(pi[:10], poisson.pmf(np.arange(10), 1), 1e-10, "B1 Po(1)")
qb = np.array([n * n + n + 1 for n in range(40)], float)
close(poisson.pmf(np.arange(40), 1) @ qb, 4, 1e-10, "B1 sum=4")
close(math.exp(-1) / 4, 0.0920, 5e-5, "B1 varpi0")

# --- 演習 B3 ---
Q = bd(3, lambda n: n * (5 - n) / 2, lambda n: float(n))
Q[3] = 0
P = expm(100 * Q)
close([P[1, 3], P[2, 3]], [6 / 11, 9 / 11], 1e-10, "B3 h")
tau = np.linalg.solve(Q[1:3, 1:3], -np.ones(2))
close(tau, [7 / 11, 5 / 11], 1e-12, "B3 tau")
num = quad(lambda t: expm(t * Q)[1, 1:3].sum(), 0, 60, limit=200)[0]
close(num, 7 / 11, 1e-8, "B3 tau 数値積分")

# --- 演習 C1: 時間平均の分散（共分散の数値積分と、拡大した行列の指数関数）---
kon, koff, T = 0.2, 0.3, 100.0
s, p1 = kon + koff, 0.4
v = p1 * (1 - p1)
cov = lambda r: p1 * expm(r * Q2)[1, 1] - p1**2
close(cov(3.0), v * math.exp(-s * 3), 1e-12, "cov")
num = 2 / T**2 * quad(lambda r: (T - r) * v * math.exp(-s * r), 0, T)[0]
formula = 2 * v / (s * T) * (1 - (1 - math.exp(-s * T)) / (s * T))
close(num, formula, 1e-12, "C1 分散")
# Van Loan: int_0^T int_0^t exp((t-u)Q) をブロック行列で
B = np.zeros((6, 6))
D = np.diag([0.0, 1.0])
B[:2, :2], B[:2, 2:4], B[2:4, 2:4], B[2:4, 4:6], B[4:6, 4:6] = Q2, D, Q2, D, Q2
E = expm(T * B)
second = 2 * np.array([0.6, 0.4]) @ E[:2, 4:6] @ np.ones(2) / T**2
close(second - p1**2, formula, 1e-9, "C1 分散（行列指数）")
close(formula, 0.009408, 1e-6, "値")
close(v / formula, 25.5, 0.05, "M")
close(math.sqrt(formula), 0.097, 5e-4, "SD")

# --- 演習 C2 ---
al, be, ga = 0.7, 1.9, 1.3
Q = Qmat(3, {(0, 1): al, (1, 2): be, (2, 0): ga})
pi = stat(Q)
close(pi, np.array([1 / al, 1 / be, 1 / ga]) / (1 / al + 1 / be + 1 / ga), 1e-12, "C2 pi")
close(pi[0] * al, 1 / (1 / al + 1 / be + 1 / ga), 1e-12, "C2 J")
M = np.array([[-al, al], [0, -be]])
f = lambda t: al * be / (be - al) * (math.exp(-al * t) - math.exp(-be * t))
for t in (0.2, 1.0, 3.0):
    close(f(t), (np.array([1.0, 0]) @ expm(t * M))[1] * be, 1e-12, "C2 密度")
m1 = quad(lambda t: t * f(t), 0, np.inf)[0]
m2 = quad(lambda t: t * t * f(t), 0, np.inf)[0]
close(m1, 1 / al + 1 / be, 1e-8, "C2 平均")
close(m2 - m1**2, 1 / al**2 + 1 / be**2, 1e-7, "C2 分散")

# --- 爆発する出生死滅（反例の確認）: 詳細釣り合い ---
for n in range(20):
    a, b = F(1, 4) * F(3, 4) ** n * F(3, 2) * 2**n, F(1, 4) * F(3, 4) ** (n + 1) * 2 ** (n + 1)
    ok(a == b, "PR3 反例7.18 の詳細釣り合い")

# --- mRNA: 冪級数 sum t^n Q^n/n! は成分ごとに収束する（帯行列なので打ち切りの影響なし）---
Qbig = bd(90, lambda n: k, lambda n: d * n)
for x0, y0, t0 in [(3, 5, 1.0), (0, 8, 2.0), (6, 2, 1.5)]:
    row = np.zeros(91)
    row[x0] = 1.0
    total = 0.0
    for n in range(75):
        total += row[y0]
        row = row @ Qbig * (t0 / (n + 1))
    e0 = math.exp(-d * t0)
    exact = sum(math.comb(x0, j) * e0**j * (1 - e0) ** (x0 - j) * poisson.pmf(y0 - j, k / d * (1 - e0))
                for j in range(min(x0, y0) + 1))
    close(total, exact, 1e-9, "冪級数")

# --- 演習 D1: 閉の長さのラプラス変換と、同じ記録を与える率の組 ---
def closed_numbers(kp, km):
    a = kp[2] + km[1]
    al, x1, x2 = kp[2] / a, km[2], kp[1]
    return (a, al * x1 + (1 - al) * x2, kp[0] + km[0] + x1 + x2, kp[0] * x2 + km[0] * x1 + x1 * x2)


def from_x(a, c, tau, De, x1, x2):
    P = lambda s: s * s - tau * s + De
    al = (x2 - c) / (x2 - x1)
    kp = (P(x1) / (x2 - x1), x2, al * a)
    km = (-P(x2) / (x2 - x1), (1 - al) * a, x1)
    return kp, km


A1 = ((F(1), F(3), F(1, 2)), (F(1), F(1, 2), F(1)))
A2 = ((F(2, 3), F(4), F(2, 3)), (F(1, 3), F(1, 3), F(1)))
for kp, km in (A1, A2):
    ok(closed_numbers(kp, km) == (1, 2, 6, 7), "D1 の例の4つの数")
    ok(from_x(F(1), F(2), F(6), F(7), km[2], kp[1]) == (kp, km), "D1 の解く式")
for kp, km in (A1, A2, ((3, 2, 1), (1, 1, 1)), ((7 / 4, 9 / 7, 4 / 9), (12 / 7, 14 / 9, 9 / 4))):
    kp, km = [float(v) for v in kp], [float(v) for v in km]
    a, c_, tau_, De = closed_numbers(kp, km)
    Mc = ring(kp, km)[:2, :2]
    start = np.array([kp[2], km[1]]) / a
    for s_ in (0.3, 1.0, 4.0):
        lt = start @ np.linalg.solve(s_ * np.eye(2) - Mc, np.array([km[2], kp[1]]))
        close(lt, (c_ * s_ + De) / (s_**2 + tau_ * s_ + De), 1e-12, "D1 ラプラス変換")
# 範囲の内側は全部正、外側はどれかが正でない
c_, tau_, De = 2.0, 6.0, 7.0
l1, l2 = 3 - math.sqrt(2), 3 + math.sqrt(2)
for x1 in np.linspace(0.05, 5, 60):
    for x2 in np.linspace(0.07, 6, 61):
        if x1 >= x2:
            continue
        kp, km = from_x(1.0, c_, tau_, De, x1, x2)
        inside = x1 < min(c_, l1) and max(c_, l1) < x2 < l2
        ok((min(kp + km) > 0) == inside, f"D1 の範囲 {x1} {x2}")

print(f"check_ch01: {n_checks} checks passed")
