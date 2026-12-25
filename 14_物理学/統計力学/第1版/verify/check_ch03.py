"""第3章の検算。本文と解答の数値、有限の反例、恒等式を確かめる。乱数は使わない（乱数の実験は sim_ch03.py）。

使い方: python verify/check_ch03.py   （不一致があれば AssertionError で非0終了）

定数の出典: k_B, N_A, h は定義値（R = k_B N_A）。固体の熱容量は NIST Chemistry WebBook の式と値
（銅、アルミニウム、鉛の固体の Shomate の式の係数と、ダイヤモンドの 298.15 K の値 6.117）。
"""
import itertools
import math

import numpy as np
import sympy as sp
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import comb, gammaln
from scipy.stats import beta as betadist

KB, NA, H = 1.380649e-23, 6.02214076e23, 6.62607015e-34
R = KB * NA
log, sqrt, pi, exp = math.log, math.sqrt, math.pi, math.exp
count = 0


def near(x, y, rel, what):
    global count
    count += 1
    assert abs(x - y) <= rel * abs(y), f"{what}: {x} != {y}"


def check(cond, what):
    global count
    count += 1
    assert cond, what


# --- 熱浴 ---
# 振動子の熱浴の比: prod の式と二項係数
for N_R, q, n0 in itertools.product((1, 2, 5, 30), (10, 40), (0, 1, 3, 7)):
    a = comb(q - n0 + N_R - 1, q - n0, exact=True) / comb(q + N_R - 1, q, exact=True)
    prod = 1.0
    for k in range(n0):
        prod *= (q - k) / (q + N_R - 1 - k)
    near(a, prod, 1e-12, "einstein ratio")
rho, n0 = 1.7, 3
N_R = 10 ** 7
prod = math.prod((int(rho * N_R) - k) / (int(rho * N_R) + N_R - 1 - k) for k in range(n0))
near(prod, (rho / (1 + rho)) ** n0, 1e-6, "einstein limit")
# 小さい熱浴
check(all(comb(10 - n + 1 - 1, 10 - n, exact=True) == 1 for n in range(11)), "N_R=1 uniform")
check(all(comb(10 - n + 2 - 1, 10 - n, exact=True) == 11 - n for n in range(11)), "N_R=2 linear")
# 強い結合の反例: 比の積と極限
for N_R, q, n0, k in ((7, 20, 2, 3), (12, 15, 0, 5)):
    q1 = q - n0
    lhs = comb(q1 + N_R - k - 1, q1, exact=True) / comb(q + N_R - 1, q, exact=True)
    fac = math.prod((N_R - j) / (q1 + N_R - j) for j in range(1, k + 1))
    rhs = fac * comb(q1 + N_R - 1, q1, exact=True) / comb(q + N_R - 1, q, exact=True)
    near(lhs, rhs, 1e-12, "strong coupling identity")
N_R, rho, k, n0 = 10 ** 6, 1.3, 3, 2
x = log(1 + 1 / rho)
q = int(rho * N_R)
lg = lambda a: math.lgamma(a + 1)
lb = lambda n, r: lg(n) - lg(r) - lg(n - r)
ratio = exp(lb(q - n0 + N_R - k - 1, q - n0) - lb(q + N_R - 1, q))
near(ratio, (1 - exp(-x)) ** k * exp(-n0 * x), 1e-4, "strong coupling limit")
# 理想気体の熱浴: 指数型への収束（全変動距離が減る）
def tv(NR):
    a = 1.5 * NR - 1
    Et = 1.5 * NR          # kT=1
    f = lambda E: sqrt(E) * (1 - E / Et) ** a if E < Et else 0.0
    Zf = quad(f, 0, Et, limit=200)[0]
    g = lambda E: sqrt(E) * exp(-E) / math.gamma(1.5)
    top = min(Et, 60)
    return 0.5 * (quad(lambda E: abs(f(E) / Zf - g(E)), 0, top, limit=400)[0] + quad(g, top, 200)[0])


d = [tv(n) for n in (2, 10, 100, 1000)]
check(d[0] > d[1] > d[2] > d[3] and d[3] < 1e-3, f"gas bath TV {d}")

# --- 3準位（図と演習 A1） ---
w = [1 * 1, 3 * 0.5, 5 * 0.25]
near(sum(w), 15 / 4, 1e-12, "Z")
near(w[1] / sum(w), 2 / 5, 1e-12, "level prob")
near(0.5 / sum(w), 2 / 15, 1e-12, "state prob")
near((w[1] + 2 * w[2]) / sum(w), 16 / 15, 1e-12, "U")
# 図の棒の長さ（横 5 が確率 1）と、棒に書いた分数
for bar, num, p in zip([1.333, 2.0, 1.667], [4, 6, 5], [1 / 3.75, 1.5 / 3.75, 1.25 / 3.75]):
    near(bar, 5 * p, 0.001, "figure level bar")
    near(num / 15, p, 1e-12, "figure level label")
for bar, num, p in zip([1.333, 0.667, 0.333], [4, 2, 1], [1 / 3.75, 0.5 / 3.75, 0.25 / 3.75]):
    near(bar, 5 * p, 0.002, "figure state bar")
    near(num / 15, p, 1e-12, "figure state label")

# --- モーメント・エントロピー ---
rng_levels = [(np.array([0.0, 1.0, 1.0, 2.5, 4.0]), b) for b in (0.1, 0.7, 2.0, -0.5)]
for E, b in rng_levels:
    lz = lambda b: math.log(np.exp(-b * E).sum())
    p = np.exp(-b * E - lz(b))
    U, V = (p * E).sum(), (p * E ** 2).sum() - (p * E).sum() ** 2
    h = 1e-4
    near(-(lz(b + h) - lz(b - h)) / (2 * h), U, 1e-6, "U")
    near((lz(b + h) - 2 * lz(b) + lz(b - h)) / h ** 2, V, 1e-5, "Var")
    near(-(p * np.log(p)).sum(), b * U + lz(b), 1e-12, "Gibbs-Shannon")
    s = sqrt(V)
    nuJ = ((E >= U - 2 * s - 1e-12) & (E <= U + 2 * s + 1e-12)).sum()
    check(abs(lz(b) + b * U - log(nuJ)) <= 2 * abs(b) * s + log(4 / 3), "entropy bound")
# 大きい系でのエントロピーの上界（2準位 N 個）
for N, b in ((50, 0.3), (400, 1.0), (3000, 2.0), (400, -1.0), (3000, -0.4)):
    n = np.arange(N + 1)
    lnu = gammaln(N + 1) - gammaln(n + 1) - gammaln(N - n + 1)
    lz = N * log(1 + exp(-b))
    p = np.exp(lnu - b * n - lz)
    U, s = (p * n).sum(), sqrt((p * n ** 2).sum() - (p * n).sum() ** 2)
    m = (n >= U - 2 * s) & (n <= U + 2 * s)
    top = lnu[m].max()
    lJ = top + log(np.exp(lnu[m] - top).sum())
    check(abs(lz + b * U - lJ) <= 2 * abs(b) * s + log(4 / 3), "entropy bound N")
    y = U / N
    near(lz + b * U, N * (-y * log(y) - (1 - y) * log(1 - y)), 1e-9, "S_c = N h")

# --- 独立でない2スピン、区別できない粒子 ---
for bJ in (0.3, 1.2):
    st = list(itertools.product((-1, 1), repeat=2))
    wt = [exp(bJ * a * b) for a, b in st]
    near(sum(wt), 4 * math.cosh(bJ), 1e-12, "two spin Z")
    near(sum(v for v, (a, b) in zip(wt, st) if a == b) / sum(wt), exp(bJ) / (2 * math.cosh(bJ)), 1e-12, "P equal")
for x in (0.05, 0.5, 0.99):
    check(x < (1 + x) ** 2 / 2 < 1 + x + x * x, "F<z^2/2<B")
for N, K in ((3, 4), (4, 6)):
    eps = [0.3 * k for k in range(K)]
    z = sum(exp(-e) for e in eps)
    ZB = sum(exp(-sum(eps[i] for i in c)) for c in itertools.combinations_with_replacement(range(K), N))
    ZF = sum(exp(-sum(eps[i] for i in c)) for c in itertools.combinations(range(K), N))
    check(ZF <= z ** N / math.factorial(N) <= ZB, "ZF<=z^N/N!<=ZB")

# --- 古典の数値 ---
kT = KB * 300
m_N2 = 4.65e-26
near(kT / 1.602176634e-19 * 1000, 25.9, 0.002, "kT meV")
near(sqrt(kT / m_N2), 298, 0.002, "sigma v")
near(sqrt(3 * kT / m_N2), 517, 0.002, "rms v")
near(kT / (m_N2 * 9.8) / 1000, 9.1, 0.002, "scale height")
near(exp(-1), 0.37, 0.01, "e^-1")
near(exp(-10), 4.5e-5, 0.01, "e^-10")
near(R * 300 / 1000, 2.5, 0.01, "RT")
near(1.5 * R, 12.5, 0.005, "3R/2")
near(2.5 * R, 20.8, 0.005, "5R/2")
near(3 * R, 24.9, 0.003, "3R")
near(sqrt(2 / (3 * 6.022e23)), 1e-12, 0.1, "fluct 1 mol")

# 切り詰めた範囲のばね
for a in (0.05, 0.7, 2.0, 5.0):
    f = lambda y: exp(-y * y / 2)
    num = quad(lambda y: y * y * f(y), -a, a)[0] / quad(f, -a, a)[0]
    phi = exp(-a * a / 2) / sqrt(2 * pi)
    near(num, 1 - 2 * a * phi / math.erf(a / sqrt(2)), 1e-9, "truncated")
    if a < 0.1:
        near(num, a * a / 3, 1e-3, "small a")
# べきのエネルギー
for s in (1, 2, 4, 3.5):
    f = lambda y: exp(-abs(y) ** s)
    near(quad(lambda y: y ** s * f(y), 0, 60)[0] / quad(f, 0, 60)[0], 1 / s, 1e-8, "power")

# 固体の熱容量
def shomate(c, T):
    A, B, C, D, E = c
    t = T / 1000
    return A + B * t + C * t ** 2 + D * t ** 3 + E / t ** 2


cu = (17.72891, 28.09870, -31.25289, 13.97243, 0.068611)
al = (28.08920, -5.414849, 8.560423, 3.427370, -0.277375)
pb = (25.01450, 5.441836, 4.061367, -1.236214, -0.010657)
near(shomate(cu, 298.15), 24.47, 0.001, "Cu")
near(shomate(al, 298.15), 24.20, 0.001, "Al")
near(shomate(pb, 298.15), 26.84, 0.001, "Pb")

# --- 振動子 ---
fE = lambda x: x * x * exp(x) / (exp(x) - 1) ** 2
for x in (0.3, 1.0, 4.0):
    n = np.arange(2000)
    z = np.exp(-x * (n + 0.5)).sum()
    near(z, 1 / (2 * math.sinh(x / 2)), 1e-12, "z osc")
    p = np.exp(-x * (n + 0.5)) / z
    E = n + 0.5
    near((p * E).sum(), 0.5 + 1 / math.expm1(x), 1e-10, "U osc")
    near(x * x * ((p * E ** 2).sum() - (p * E).sum() ** 2), fE(x), 1e-9, "C osc")
near(fE(0.05), 1 - 0.05 ** 2 / 12, 1e-6, "high T")
near(4.69e-20 / kT, 11.3, 0.003, "vib x")
near(R * fE(11.3), 0.013, 0.02, "vib C")
xd = brentq(lambda x: 3 * R * fE(x) - 6.117, 1, 20)
near(xd, 4.4, 0.01, "diamond x")
near(xd * 298.15, 1300, 0.01, "diamond theta")

# --- 2準位、ショットキー ---
xs = brentq(lambda x: x * math.tanh(x / 2) - 2, 1, 5)
near(xs, 2.399, 3e-4, "peak x")
sch = lambda x, g=1: x * x * g * exp(-x) / (1 + g * exp(-x)) ** 2
near(sch(xs), 0.439, 0.001, "peak C")
near(1 / xs, 0.417, 0.001, "peak T")
for g in (1, 3, 0.5):
    U = lambda T: g * exp(-1 / T) / (1 + g * exp(-1 / T))
    for T in (0.2, 1.0, 5.0):
        near((U(T + 1e-5) - U(T - 1e-5)) / 2e-5, sch(1 / T, g), 1e-6, "C two level")
    integ = quad(lambda T: sch(1 / T, g) / T if T > 2e-3 else 0.0, 0, 1)[0] + quad(lambda x: sch(x, g) / x if x > 0 else 0, 0, 1)[0]
    near(integ, log(1 + g), 1e-6, "entropy area")

# --- 常磁性 ---
ma = 9.3e-24
near(ma ** 2 * 6.02e23 / KB, 3.8, 0.02, "Curie const")
near(ma * 1 / (KB * 300), 2.2e-3, 0.03, "b300")
near(ma * 1 / (KB * 1), 0.67, 0.01, "b1")
near(math.tanh(0.674), 0.588, 0.002, "tanh")
near(0.674 / 0.588, 1.15, 0.01, "15 percent")
for N, b in ((5, 0.4), (8, 1.5)):
    st = np.array(list(itertools.product((-1, 1), repeat=N)))
    S = st.sum(axis=1)
    w = np.exp(b * S)
    near(w.sum(), (2 * math.cosh(b)) ** N, 1e-12, "para Z")
    p = w / w.sum()
    near((p * S).sum(), N * math.tanh(b), 1e-12, "M")
    near((p * S ** 2).sum() - (p * S).sum() ** 2, N / math.cosh(b) ** 2, 1e-10, "Var M")
    near(b * b / math.cosh(b) ** 2, sch(2 * b), 1e-12, "heat capacity = schottky")

# --- メトロポリス: 詳細釣り合いと反例 ---
def chain(pi_, q):
    n = len(pi_)
    P = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j and q[i, j] > 0:
                P[i, j] = q[i, j] * min(1, pi_[j] / pi_[i])
        P[i, i] = 1 - P[i].sum()
    return P


def stationary(P):
    n = len(P)
    A = np.vstack([P.T - np.eye(n), np.ones(n)])
    b = np.zeros(n + 1)
    b[-1] = 1
    return np.linalg.lstsq(A, b, rcond=None)[0]


n = 40
pi_ = np.exp(-0.8 * np.arange(n))
pi_ /= pi_.sum()
q = np.zeros((n, n))
for i in range(n - 1):
    q[i, i + 1] = q[i + 1, i] = 0.5
P = chain(pi_, q)
check(np.allclose(pi_[:, None] * P, (pi_[:, None] * P).T), "detailed balance")
check(np.allclose(stationary(P), pi_), "stationary")
q2 = q.copy()
q2[0, 1] = 1.0
s = stationary(chain(pi_, q2))
near(s[0] / s[1], pi_[0] / (2 * pi_[1]), 1e-8, "asymmetric proposal")
P2 = chain(np.array([0.5, 0.5]), np.array([[0, 1.0], [1.0, 0]]))
check(np.allclose(np.linalg.matrix_power(P2, 5), [[0, 1], [1, 0]]), "period 2")

# --- 演習 ---
near(exp(-11.3), 1.24e-5, 0.005, "A2 e^-11.3")
near(exp(-3), 0.0498, 0.001, "A2 e^-3")
near(9 * 20.09 / 19.09 ** 2, 0.496, 0.002, "A2 C")
near(fE(3), 0.496, 0.002, "A2 C exact")
near(3390 / 300, 11.3, 0.001, "A2 x300")
near(3390 / 1130, 3, 1e-12, "A2 x1130")
near(sqrt(KB * 300 / 1e-6), 6.43e-8, 0.001, "A3 x")
near(sqrt(4.14e-21 / 5.5e-16), 2.74e-3, 0.002, "A3 v")
near(9.3e-24 / 1.38e-23, 0.674, 0.001, "A4 b")
# B1
for u in (1e-3, 0.7, 30.0):
    f = lambda z: exp(-u * z)
    near(u * quad(lambda z: z * f(z), 0, 1)[0] / quad(f, 0, 1)[0], 1 - u / math.expm1(u), 1e-7, "B1")
# B2
kap, T = 1.0, 1.0
def U_an(g, T):
    f = lambda y: exp(-(kap * y * y / 2 + g * y ** 4) / T)
    return T / 2 + quad(lambda y: (kap * y * y / 2 + g * y ** 4) * f(y), -20, 20)[0] / quad(f, -20, 20)[0]


g = 1e-5  # 2次の項の相対的な大きさは g の程度
near((T - U_an(g, T)) / g, 3 * T ** 2 / kap ** 2, 3e-3, "B2 first order")
# B3
for b in (0.2, 2.0):
    z = quad(lambda t: exp(b * math.cos(t)) * math.sin(t), 0, pi)[0] * 2 * pi
    near(z, 4 * pi * math.sinh(b) / b, 1e-10, "B3 z")
    mm = quad(lambda t: math.cos(t) * exp(b * math.cos(t)) * math.sin(t), 0, pi)[0] * 2 * pi / z
    near(mm, 1 / math.tanh(b) - 1 / b, 1e-9, "B3 m")
# B4
near(sqrt(2 / 3e22), 8.2e-12, 0.01, "B4")
for N in (10, 1000, 100000):
    a = 1.5 * N
    ratio = exp((a - 1) * log(a - 1) - (a - 1) + 0.5 * log(2 * pi * a) - gammaln(a))
    near(ratio, sqrt(a / (a - 1)), 0.2 / a, "B4 laplace")
# B5
x, T_, w_ = sp.symbols("x T w", positive=True)
Nb = sp.symbols("Nb", positive=True)
ll = -Nb * x + sp.log(1 - sp.exp(-x))
check(sp.simplify(ll.diff(x).subs(x, sp.log(1 + 1 / Nb))) == 0, "B5 mle")
check(sp.simplify(-ll.diff(x, 2) - sp.exp(x) / (sp.exp(x) - 1) ** 2) == 0, "B5 fisher")
# C1
for NR in (1, 4, 50):
    d = betadist(1.5, 1.5 * NR)
    Et = 1.5 * (NR + 1)
    near(d.mean() * Et, 1.5, 1e-12, "C1 mean")
    near(d.var() * Et ** 2, 9 * NR / (2 * (3 * NR + 5)), 1e-12, "C1 var")
g32 = lambda u: sqrt(u) * exp(-u) / math.gamma(1.5)
for u in (0.3, 1.5, 4.0):
    errs = []
    for NR in (100, 1000):
        Et = 1.5 * (NR + 1)
        f = betadist(1.5, 1.5 * NR).pdf(u / Et) / Et
        errs.append(abs(f / g32(u) - 1 - (5 * u / 3 - u * u / 3 - 1.25) / NR))
    check(errs[1] < errs[0] / 50, f"C1 second order {errs}")
near(quad(lambda u: u * (5 * u / 3 - u * u / 3 - 1.25) * g32(u), 0, 80)[0] + 1, 1.0, 1e-9, "C1 mean correction")
# C3: 上界と下界、平均場の停留条件
J, h, b = 0.8, 0.2, 1.0
st = list(itertools.product((-1, 1), repeat=2))
E = np.array([-J * a * c - h * (a + c) for a, c in st])
F = -log(np.exp(-b * E).sum()) / b
p = np.exp(-b * E)
p /= p.sum()
Phi = []
for b0 in np.linspace(-3, 3, 601):
    E0 = np.array([-b0 * (a + c) for a, c in st])
    F0 = -log(np.exp(-b * E0).sum()) / b
    p0 = np.exp(-b * E0)
    p0 /= p0.sum()
    check(F <= F0 + (p0 * (E - E0)).sum() + 1e-12, "upper")
    check(F >= F0 + (p * (E - E0)).sum() - 1e-12, "lower")
    Phi.append(F0 + (p0 * (E - E0)).sum())
b0 = np.linspace(-3, 3, 601)[int(np.argmin(Phi))]
m = math.tanh(b * b0)
check(abs(m - math.tanh(b * (h + J * m))) < 0.02, "mean field")

# --- 独立検証の指摘を受けて加えた確認 ---
# 定理「大きい熱浴の極限」の (H4)。振動子: D=0、beta_N hbar omega = log((q+N-1)/q)
for N_R, q in ((1, 7), (10, 10), (10, 25), (1000, 1000), (1000, 300)):
    bN = log((q + N_R - 1) / q)
    for n0 in range(q + 1):
        lr = lb(q - n0 + N_R - 1, q - n0) - lb(q + N_R - 1, q)
        check(lr <= -bN * n0 + 1e-7, "H4 oscillator bath")
near(log((1000 * 1.7 + 999) / 1700), log(2.7 / 1.7), 1e-3, "beta_N limit")
# 理想気体: D=0、beta_N = a / E_t
for N_R in (1, 5, 200):
    a, Et = 1.5 * N_R - 1, 1.5 * N_R
    for E in np.linspace(0, 0.999 * Et, 50):
        check((1 - E / Et) ** a <= exp(-a * E / Et) + 1e-15, "H4 gas bath")
# (H4) を外した例: 1点に逃げる確率は 1/(1+Z) より大きい
for bw, N_R in ((0.3, 50), (1.0, 5)):
    Z = 1 / (1 - exp(-bw))
    check((1 + exp(-bw * N_R)) / (1 + Z) > 1 / (1 + Z), "escaping mass")
# 熱浴の大きさの条件
near(300 * sqrt(2 * KB * 4.2), 3.2e-9, 0.02, "1 g water")
near(log(300 * sqrt(2 * KB * 4.2) / kT, 10), 12, 0.02, "10^12 kT")
for N, N_R in ((1000, 10 ** 5), (1000, 10 ** 6)):   # 巨視的な系: |E| の条件は外れるが、C << C_R なら分散が合う
    A, B = 1.5 * N, 1.5 * N_R
    Et = A + B                                       # kT = 1、<E> = A
    var = Et ** 2 * A * B / ((A + B) ** 2 * (A + B + 1))
    near(var / A, N_R / (N + N_R + 2 / 3), 1e-12, "beta variance ratio")
    check(abs(var / A - 1) < 1.1 * N / N_R, "C << C_R")
check(1500 > sqrt(2 * 1.5 * 10 ** 5), "E0 condition violated")
# 反例「熱浴が小さい」: 量子1個を失うときの log W_R の減り
for m in (5, 50):
    near(log((m + 1) / m), 1 / m, 0.6 / m, "N_R=2 inverse temperature")
# 圧力の命題で (H2) を外した例: Z の部分和は収束し、beta*U の部分和は 1/(i log i) の和より大きい
i = np.arange(3, 10 ** 6 + 1, dtype=float)
li = np.log(i)
w = 1 / (i * li ** 2)
be = li + 2 * np.log(li)
check(w.sum() < 0.997 + 0.001 and w.sum() + 1 / log(1e6) < 1.075, "Z finite")
check((be * w).sum() > (1 / (i * li)).sum() > log(log(1e6)) - log(log(3)), "U diverges")
# 箱の中の質点: 準位 n^2 V^(-2/3)（1粒子）で p = 2U/(3V)
def boxF(V, b):
    n = np.arange(1, 200)
    return -3 * log(np.exp(-b * n ** 2 * V ** (-2 / 3)).sum()) / b


b, V, hh = 0.05, 1.3, 1e-4
n = np.arange(1, 200)
pn = np.exp(-b * n ** 2 * V ** (-2 / 3))
U = 3 * (n ** 2 * V ** (-2 / 3) * pn).sum() / pn.sum()
near(-(boxF(V + hh, b) - boxF(V - hh, b)) / (2 * hh), 2 * U / (3 * V), 1e-6, "box pressure")
# 回転の1段、tanh b、図の点
near(4.0e-23 / kT, 0.01, 0.05, "rotation / kT")
near(math.tanh(0.67), 0.59, 0.01, "tanh 0.67")
near(fE(11.3), 0.0016, 0.02, "figure N2")
near(fE(1 / 0.227), 0.244, 0.01, "figure diamond")
near(1 / 11.3, 0.0885, 0.001, "figure N2 T")
# 2準位系の低温・高温の近似
for g in (1, 3, 0.5):
    near(sch(20.0, g), g * 400 * exp(-20), 1e-6, "low T")
    near(sch(0.01, g), g * 1e-4 / (1 + g) ** 2, 0.01, "high T")
    # 演習 C2(4): 足りない面積
    lowA = quad(lambda x: sch(x, g) / x, 14.0, 80)[0]
    near(lowA, g * 14 * exp(-14), 0.08, "C2 low edge")
    highA = quad(lambda x: sch(x, g) / x, 0, 0.05)[0]
    near(highA, g * 0.05 ** 2 / (2 * (1 + g) ** 2), 0.03, "C2 high edge")
# B1(3): 熱容量の式と極限
for u in (0.01, 1.0, 30.0):
    pot = lambda T: T * (1 - (u / T) / math.expm1(u / T))
    near((pot(1 + 1e-5) - pot(1 - 1e-5)) / 2e-5, 1 - u * u * exp(u) / math.expm1(u) ** 2, 1e-4 if u > 0.1 else 0.1, "B1 C")
near(1 - 0.01 ** 2 * exp(0.01) / math.expm1(0.01) ** 2, 0.01 ** 2 / 12, 1e-3, "B1 small u")
# B2(2): 熱容量の補正
g, dT = 1e-3, 1e-3
CB2 = (U_an(g, 1 + dT) - U_an(g, 1 - dT)) / (2 * dT)
check(abs(CB2 - (1 - 6 * g)) < 350 * g * g, "B2 C first order")
# B4(3): 密度の最大点
a = 1.5 * 40
Es = np.linspace(40, 80, 400001)
near(Es[np.argmax((a - 1) * np.log(Es) - Es)], a - 1, 1e-5, "B4 mode")
# B5(3): T のフィッシャー情報量（kB = hbar omega = 1）。下限は低温で発散する
for T in (0.2, 1.0, 3.0):
    x = 1 / T
    n = np.arange(4000)
    lp = lambda T: np.log1p(-exp(-1 / T)) - n / T
    sc = (lp(T * (1 + 1e-5)) - lp(T * (1 - 1e-5))) / (2e-5 * T)
    near((np.exp(lp(T)) * sc ** 2).sum(), fE(x) / T ** 2, 1e-6, "B5 I(T)")
check(0.05 ** 2 / fE(20.0) > 1e3 * 0.1 ** 2 / fE(10.0), "B5 bound diverges")
# B5(3): T(r)/r は r→0 で発散するので、べき級数 E h(S) と一致しない
Tr = [1 / (-log(r)) / r for r in (1e-2, 1e-4, 1e-8)]
check(Tr[0] < Tr[1] / 10 and Tr[1] < Tr[2] / 100, "B5 no unbiased estimator")
# C1(5): 規格化定数
for NR in (100, 1000, 10000):
    A = 1.5 * (NR + 1)
    lG = gammaln(A) - gammaln(A - 1.5) - 1.5 * log(A)
    check(abs(lG * NR + 1.25) < 2 / NR, "C1 constant")
    check(abs(lG + 15 / (8 * A)) < 3 / A ** 2, "C1 constant in A")
# C3(3): 最小点の位置と、最小でない停留点
def Phi(b0, J, h, b):
    m = math.tanh(b * b0)
    return -2 * log(2 * math.cosh(b * b0)) / b - J * m * m - 2 * (h - b0) * m


for J, h, b in ((0.8, 0.2, 1.0), (2.0, 0.0, 1.0), (1.0, -0.4, 3.0)):
    grid = np.linspace(-12, 12, 24001)
    v = np.array([Phi(b0, J, h, b) for b0 in grid])
    k = int(np.argmin(v))
    check(h - J - 1e-9 <= grid[k] <= h + J + 1e-9, "C3 minimum inside")
    near(math.tanh(b * grid[k]), math.tanh(b * (h + J * math.tanh(b * grid[k]))), 3e-3, "C3 stationary")
    check((np.diff(v[grid > h + J]) > -1e-12).all() and (np.diff(v[grid < h - J]) < 1e-12).all(), "C3 monotone outside")
ms = brentq(lambda m: m - math.tanh(2 * m), 0.1, 1)
near(ms, 0.958, 1e-3, "C3 m*")
near(Phi(0.0, 2.0, 0.0, 1.0), -1.386, 1e-3, "C3 Phi(0)")
near(Phi(math.atanh(ms), 2.0, 0.0, 1.0), -2.039, 1e-3, "C3 Phi(m*)")
# 自己相関から見積もった標準誤差
near(sqrt(92.07 * 13 / (64 * 20000)), 0.031, 0.02, "SE from tau")

print(f"check_ch03: {count} 件すべて一致")
