"""PR3 第7章「連続時間マルコフ連鎖」の本文と解答に出る数値・有限の反例・恒等式を assert で確かめる。

使い方: python verify/check_ch07.py   （不一致があれば AssertionError で非0終了）

乱数は使わない（直接法と爆発時刻の実験は sim_ch07.py）。
コメントでは、番号が変わっても分かるように、本文のラベル（thm:… など）で場所を示す。
決めた母数での数値しか調べていないので、一般の主張の証明の代わりにはならない。
"""
from fractions import Fraction as F
from math import comb, exp, factorial, isclose, log, pi, prod, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.linalg import expm, null_space
from scipy.special import hyp1f1, roots_jacobi
from scipy.stats import poisson


def near(a, b, tol=1e-9):
    assert isclose(a, b, rel_tol=tol, abs_tol=tol), (a, b)


def close(a, b, tol=1e-9):
    assert np.max(np.abs(np.asarray(a) - np.asarray(b))) <= tol, (a, b)


def qmatrix(n, rate):
    """rate(i) が {j: 率} を返す n 状態の Q 行列。範囲の外へ出る率は、対角成分にだけ残す（切断）"""
    Q = np.zeros((n, n))
    for i in range(n):
        for j, r in rate(i).items():
            Q[i, i] -= r
            if 0 <= j < n:
                Q[i, j] += r
    return Q


def statdist(Q):
    v = null_space(Q.T)
    assert v.shape[1] == 1
    return v[:, 0] / v[:, 0].sum()


def surv(t, N=200):
    """2Σ(-1)^{n-1}e^{-n^2 t}"""
    return 2 * sum((-1) ** (n - 1) * exp(-n * n * t) for n in range(1, N))


# ---------- 7.1 lem:clocks ----------
a = [0.5, 1.2, 2.3]
for k in range(3):
    for t in (0.0, 0.3):
        v = quad(lambda s: a[k] * exp(-a[k] * s) * prod(exp(-a[l] * s) for l in range(3) if l != k), t, np.inf)[0]
        near(v, a[k] / sum(a) * exp(-sum(a) * t), 1e-8)

# ---------- 7.3 lem:sumexp, thm:explosion ----------
for N in (10, 100, 1000):  # (b) の積の評価 Π(1+1/λ)^{-1} <= (1+Σ1/λ)^{-1}、λ_n=n なら積は 1/(N+1)
    p = prod(F(1) / (1 + F(1, n)) for n in range(1, N + 1))
    assert p == F(1, N + 1) and p <= 1 / (1 + sum(F(1, n) for n in range(1, N + 1)))
assert sum(F(1, x * (x - 1)) for x in range(2, 1001)) == 1 - F(1, 1000)  # 2X->3X：E_2 ζ=1/c
near(sum(1 / n**2 for n in range(1, 10**6)) + 1e-6, pi**2 / 6, 1e-9)

# ---------- 7.4, cex:birth：λ_n=n^2。Q を 1..M で切ると、上三角なので j<=M の p_{1j} は正確 ----------
# その和は P(S_M>t) で、M を大きくすると、1 より小さい P(ζ>t) へ下から近づく（残りの平均時間 1/M 程度の差）
for t in (0.5, 1.0, 2.0):
    gap = []
    for M in (20, 40, 80, 160):
        gap.append(surv(t) - expm(t * qmatrix(M, lambda i: {i + 1: (i + 1) ** 2}))[0].sum())
    assert all(0 < g <= 1 / M for g, M in zip(gap, (20, 40, 80, 160))) and gap == sorted(gap, reverse=True)
    near(gap[2] / gap[3], 2, 0.05)
    assert surv(t) < 1
# 後退方程式 w'=Qw の有界な解 w_i(t)=P_i(ζ<=t)。w_1'=w_2-w_1 から w_2 を作り、w_2'=4(w_3-w_2) から w_3 を作ると 0<=w<=1 で増加する
for t in (0.3, 1.0, 2.0):
    d = lambda k: 2 * sum((-1) ** (n - 1) * (-n * n) ** k * exp(-n * n * t) for n in range(1, 200))  # surv の k 階微分
    s1, s2 = surv(t), surv(t) + d(1)
    s3 = s2 + (d(1) + d(2)) / 4
    assert 1 > s1 > s2 > s3 > 0

# ---------- 7.5 reidai:07-1、thm:forward（作用 A, B と a^(n)） ----------
kon, koff = 0.7, 1.3
Q = np.array([[-kon, kon], [koff, -koff]])
for t in (0.2, 1.0, 3.0):
    P, k = expm(t * Q), kon + koff
    near(P[0, 1], kon / k * (1 - exp(-k * t)))
    near(P[1, 1], kon / k + koff / k * exp(-k * t))
    near(kon / k * (P[1, 1] - kon / k), kon * koff / k**2 * exp(-k * t))
# a^(1), a^(2) を、最初のジャンプで分けた式と最後のジャンプで分けた式で計算して比べる（3状態）
Q3 = np.array([[-3.0, 1, 2], [2, -2, 0], [0, 4, -4]])
G = 4000
h = 1.0 / G
tt = np.linspace(0, 1, G + 1)
q3 = -np.diag(Q3)
E0 = np.exp(-np.outer(tt, q3))  # e^{-q_i t}


def convall(f, g):
    n = len(f)
    c = np.convolve(f, g)[:n] - (f[0] * g + f * g[0]) / 2
    return h * c


off = Q3 - np.diag(np.diag(Q3))
a0 = np.zeros((3, 3, G + 1))
for i in range(3):
    a0[i, i] = E0[:, i]
left, right, total = a0, a0, a0.copy()
for n in range(1, 25):
    left = np.array([[convall(E0[:, i], np.tensordot(off[i], left[:, j], 1)) for j in range(3)] for i in range(3)])
    right = np.array([[convall(np.tensordot(off[:, j], right[i], 1), E0[:, j]) for j in range(3)] for i in range(3)])
    close(left, right, 1e-6)  # 台形則の誤差は h^2=6e-8 の程度
    total += left
close(total[:, :, -1], expm(Q3), 1e-5)

# ---------- 7.6 cex:bd ----------
lam = lambda n: F(3, 2) * 2**n
mu = lambda n: F(2) ** n if n else F(0)
pin = lambda n: F(1, 4) * F(3, 4) ** n
assert sum(pin(n) for n in range(60)) == 1 - F(3, 4) ** 60
for n in range(40):
    assert pin(n) * lam(n) == pin(n + 1) * mu(n + 1)
    inflow = (pin(n - 1) * lam(n - 1) if n else 0) + pin(n + 1) * mu(n + 1)
    assert pin(n) * (lam(n) + mu(n)) == inflow
    if n:
        assert lam(n) / (lam(n) + mu(n)) == F(3, 5)
# P_π(ζ>t)：M を大きくして p_{ij} の和が増えて収束し、1 より小さいこと
vals = []
for M in (16, 20, 24):
    A = qmatrix(M, lambda i: {i + 1: float(lam(i)), i - 1: float(mu(i))} if i else {1: 1.5})
    p0 = np.array([float(pin(n)) for n in range(M)])
    vals.append((p0 @ expm(1.0 * A)).sum())
print("cex:bd  P_pi(zeta>1), truncated at 16,20,24:", np.round(vals, 6))
assert vals[0] <= vals[1] <= vals[2] < 0.9 and vals[2] - vals[1] < 1e-3

# ---------- cex:cycle ----------
C = np.array([[-1.0, 1, 0], [0, -1, 1], [1, 0, -1]])
close(statdist(C), [1 / 3] * 3)
assert C[0, 1] == 1 and C[1, 0] == 0

# ---------- thm:posrec の式 π_i=1/(q_i m_i)（有限の例） ----------
piA = statdist(Q3)
for i in range(3):
    o = [j for j in range(3) if j != i]
    hh = np.linalg.solve(-Q3[np.ix_(o, o)], np.ones(2))  # i までの平均時間
    m_i = 1 / q3[i] + sum(Q3[i, j] / q3[i] * hh[r] for r, j in enumerate(o))
    near(piA[i], 1 / (q3[i] * m_i))

# ---------- prop:db ----------
w = np.array([1.0, 2.0, 0.5, 1.5])
S = np.array([[0, 1, 0.3, 0], [1, 0, 0.7, 2], [0.3, 0.7, 0, 0.1], [0, 2, 0.1, 0]])
R = S / w[:, None]
R -= np.diag(R.sum(1))
P = expm(0.6 * R)
close(w[:, None] * P, (w[:, None] * P).T)

# ---------- cex:dynkin (2)：E_1 f(X_t)=2P(S>t)、S=Σ Exp(4^n) ----------
M = 14
D = qmatrix(M, lambda i: {i + 1: 4.0**i / 2, 0: 4.0**i / 2} if i else {})
f = np.array([0.0] + [2.0**n for n in range(1, M)])
H = qmatrix(M - 1, lambda i: {i + 1: 4.0 ** (i + 1)})  # 状態 1..M-1 の出生過程（率 4^n）
for t in (0.1, 0.5, 1.0):  # どの t>0 でも f(1)=2 より小さい
    v = expm(t * D)[1] @ f
    near(v, 2 * expm(t * H)[0].sum(), 1e-6)
    assert v < 2
for n in range(1, 10):
    assert F(4**n, 2) * (2 ** (n + 1) - 2**n) + F(4**n, 2) * (0 - 2**n) == 0

# ---------- 7.8 reidai:07-2、thm:ssa ----------
c = 0.8
K = np.array([[0.0, 0, 0], [c, -c, 0], [0, 6 * c, -6 * c]])  # 状態 0,2,4
for t in (0.1, 0.7, 2.0):
    p = expm(t * K)[2]
    close(p, [1 - 6 / 5 * exp(-c * t) + exp(-6 * c * t) / 5, 6 / 5 * (exp(-c * t) - exp(-6 * c * t)), exp(-6 * c * t)])
    near(p @ [0, 2, 4], 12 / 5 * exp(-c * t) + 8 / 5 * exp(-6 * c * t))

# ================= 演習 =================
# A1
near(2 / 3 * (1 - exp(-1)), 0.421, 1e-3)
assert F(1, 3) + F(1, 3) * F(1, 2) + F(2, 3) * F(1, 4) == F(2, 3)
close(piA, [1 / 3, 1 / 2, 1 / 6])
# A2
al, be = 0.4, 1.1
Q2 = np.array([[-be, be], [al, -al]])
pt = lambda t: be / (al + be) + al / (al + be) * exp(-(al + be) * t)
near(expm(0.9 * Q2)[1, 1], pt(0.9))
near(quad(pt, 0, 2)[0], be * 2 / (al + be) + al / (al + be) ** 2 * (1 - exp(-(al + be) * 2)))
# A3
assert sum(F(1, n * (n + 1)) for n in range(1, 500)) == 1 - F(1, 500)
assert sum(F(1, 2**n) for n in range(1, 50)) == 1 - F(1, 2**49)
# A4
for n in range(12):
    assert prod((F(1, k) for k in range(1, n + 1)), start=F(1)) == F(1, factorial(n))
    assert prod((F(4 ** (k - 1), 1) / (2 * F(4) ** (k - 1)) for k in range(1, n + 1)), start=F(1)) == F(1, 2**n)
assert F(4**3) / (4**3 + 2 * 4**2) == F(2, 3)
# A5
near(-log(0.5) / 10, 0.0693, 1e-3)
assert 2 < 0.62 * 10 <= 7
# B1：前進方程式を切断行列の exp で解いた値と Po(m(t))
L, U, M = 3.0, 0.8, 60
B1 = qmatrix(M, lambda i: {i + 1: L, i - 1: U * i} if i else {1: L})
for t in (0.5, 2.0, 6.0):
    close(expm(t * B1)[0], poisson.pmf(range(M), L / U * (1 - exp(-U * t))), 1e-9)
# cor:backf：i から出発した M/M/∞ は Bin(i,e^{-μt}) と Po(m(t)) の独立な和。f(n)=sin n で u'=Lu を差分で見る
def u_sin(i, t):
    q, mt = exp(-U * t), L / U * (1 - exp(-U * t))
    d = np.convolve([comb(i, k) * q**k * (1 - q) ** (i - k) for k in range(i + 1)], poisson.pmf(range(80), mt))
    return d @ np.sin(np.arange(len(d)))


for i in (0, 1, 4):
    for t in (0.3, 1.5):
        dudt = (u_sin(i, t + 1e-4) - u_sin(i, t - 1e-4)) / 2e-4
        Lu = L * (u_sin(i + 1, t) - u_sin(i, t)) + (U * i * (u_sin(i - 1, t) - u_sin(i, t)) if i else 0)
        near(dudt, Lu, 1e-6)
    near(u_sin(i, 0.0), np.sin(i))
# B2
r, m2 = 0.8, 1.0
near(sum(n * (1 - r) * r**n for n in range(2000)), r / (1 - r))
for s in (0.5, 3.0):
    near(sum((1 - r) * r**k * m2 ** (k + 1) * s**k / factorial(k) * exp(-m2 * s) for k in range(80)), (1 - r) * exp(-(1 - r) * s))
near((1 / (1 - 0.9)) / (1 / (1 - 0.8)), 2)
# B3
for x, y in ((1.0, 0.0), (1.3, 0.4), (0.7, 0.7)):
    T = np.array([[-(x + y), x, y], [y, -(x + y), x], [x, y, -(x + y)]])
    for t in (0.3, 1.5):
        near(expm(t * T)[0, 0], 1 / 3 + 2 / 3 * exp(-1.5 * (x + y) * t) * np.cos(sqrt(3) / 2 * (x - y) * t))
# B4
lm = 0.6
Y = qmatrix(200, lambda i: {i + 2 - 1: lm * (i + 1)})  # 状態 1..200
for t in (0.5, 2.0):
    x = exp(-lm * t)
    close(expm(t * Y)[0], [x * (1 - x) ** n for n in range(200)], 1e-9)
    n = np.arange(1, 4000)
    p = x * (1 - x) ** (n - 1)
    near((n * p).sum(), exp(lm * t))
    near((n**2 * p).sum() - (n * p).sum() ** 2, exp(2 * lm * t) - exp(lm * t), 1e-8)
# B5
c5, t, m = 5.0, 0.7, 6
Rh = np.eye(3) + Q3 / c5
assert Rh.min() >= 0
part = sum(poisson.pmf(n, c5 * t) * np.linalg.matrix_power(Rh, n) for n in range(m + 1))
close((expm(t * Q3) - part).sum(1), [poisson.sf(m, c5 * t)] * 3)
assert (expm(t * Q3) - part).min() > 0
# B6
for l, u in ((1.0, 0.0), (0.5, 3.0)):
    hh = np.linalg.solve(-np.array([[-2 * l, 2 * l], [u, -(l + u)]]), np.ones(2))
    close(hh, [(3 * l + u) / (2 * l * l), (2 * l + u) / (2 * l * l)])
    near(hh[0] / (3 / (2 * l)), 1 + u / (3 * l))
# B7
rho = piA * q3 / (piA @ q3)
Rj = off / q3[:, None]
close(rho @ Rj, rho)
# B8：x0=2 と、x0=7 での m<=y
near(expm(1.3 * np.array([[0, 0], [c, -c]]))[1] @ [0, 2], 2 * exp(-c * 1.3))
A8 = qmatrix(8, lambda i: {i - 2: c * i * (i - 1) / 2} if i >= 2 else {})
for t in np.linspace(0, 6, 25):
    mm = expm(t * A8)[7] @ np.arange(8)
    y = 1 / (1 - 6 / 7 * exp(-c * t))
    assert mm <= y + 1e-12
y = lambda t: 1 / (1 - 0.5 * exp(-c * t))
near((y(1 + 1e-5) - y(1 - 1e-5)) / 2e-5, -c * y(1) * (y(1) - 1), 1e-7)
near(y(0), 2)
# C1：切断行列の exp と比べる
for l, u in ((1.0, 0.6), (0.6, 1.0), (0.8, 0.8)):
    A = qmatrix(260, lambda i: {i + 1: l * i, i - 1: u * i} if i else {})
    for t in (0.5, 2.0):
        e = l * t / (1 + l * t) if l == u else u * (1 - exp(-(l - u) * t)) / (l - u * exp(-(l - u) * t))
        P = expm(t * A)
        for i in (1, 2, 5):
            near(P[i, 0], e**i, 1e-8)
# C2
for N in range(1, 9):
    cs = [prod((F(m * m, m * m - n * n) for m in range(1, N + 1) if m != n), start=F(1)) for n in range(1, N + 1)]
    for n in range(1, N + 1):
        assert cs[n - 1] == F(2 * (-1) ** (n - 1) * factorial(N) ** 2, factorial(N - n) * factorial(N + n))
        assert abs(cs[n - 1]) <= 2
    assert sum(cs) == 1
    A = qmatrix(N, lambda i: {i + 1: (i + 1) ** 2})
    near(expm(0.7 * A)[0].sum(), sum(float(cs[n - 1]) * exp(-n * n * 0.7) for n in range(1, N + 1)), 1e-8)
near(surv(1.0), 0.6994, 1e-4)
near(2 * (0.3679 - 0.0183 + 0.0498**3), 0.6994, 2e-4)
near(sum((-1) ** (n - 1) / n**2 for n in range(1, 200001)), pi**2 / 12, 1e-9)
# C3：z_n=Π_{k>=n}(1+θ/k^2)^{-1} と E_1[e^{-θζ}]=1-θ∫e^{-θt}P(ζ>t)dt。(R) の漸化式
th = 0.7
zc = lambda n: exp(-sum(log(1 + th / k**2) for k in range(n, 200000)) - th / 200000)
near(zc(1), 1 - th * sum(2 * (-1) ** (n - 1) / (n * n + th) for n in range(1, 200001)), 1e-7)
for n in (1, 2, 5):
    near(zc(n + 1), (1 + th / n**2) * zc(n), 1e-9)
near(zc(1), pi * sqrt(th) / np.sinh(pi * sqrt(th)), 1e-8)
# C4：巡回条件の成り立つ場合と破れる場合。流れ ψ（コードでは J）の向き
for g0, g1, b0, b1 in ((0.5, 2.0, 1.2, 0.3), (0.5, 2.0, 1.2, 0.9), (2.0, 0.5, 1.2, 0.9)):
    al4, de = 0.7, 1.1
    A = np.zeros((4, 4))  # (0,0),(1,0),(1,1),(0,1)
    A[0, 1], A[1, 2], A[2, 3], A[3, 0] = al4, g1, b1, de
    A[1, 0], A[2, 1], A[3, 2], A[0, 3] = b0, de, al4, g0
    A -= np.diag(A.sum(1))
    v = statdist(A)
    J = [v[i] * A[i, (i + 1) % 4] - v[(i + 1) % 4] * A[(i + 1) % 4, i] for i in range(4)]
    close(J, [J[0]] * 4)
    d = g1 * b1 - g0 * b0
    assert abs(J[0]) < 1e-12 if abs(d) < 1e-12 else J[0] * d > 0
# C5
near(60 / 400, 0.15)
near(0.15 / sqrt(60), 0.019, 0.02)
near(60 / 80, 0.75)
# E[N12]=q12 E[S1]（3状態）：N12 の平均は、Q を (状態, 回数) に広げた行列の微分 ∫ e^{sQ}[0,0]ds q12
aug = np.block([[Q3, np.outer(np.eye(3)[0], np.eye(3)[1]) * Q3[0, 1]], [np.zeros((3, 3)), Q3]])
EN = expm(1.4 * aug)[0, 3:].sum()
near(EN, Q3[0, 1] * quad(lambda s: expm(s * Q3)[0, 0], 0, 1.4)[0], 1e-8)

# D1：切断した Q の πQ=0 と、ベータ混合の式。合格基準 1e-8（計算の前に固定）
print("enshu:07-D1  sum|numerical-formula| (criterion 1e-8)")
for kon, koff, km, peak, fano in ((0.7, 1.3, 15.0, [0], 4.25), (7.0, 13.0, 15.0, [4], 1.46)):
    n = 101
    g0 = np.diag(np.arange(1, n) * 1.0, -1)
    birth = np.diag(np.full(n - 1, km), 1)
    A = np.block([[g0, kon * np.eye(n)], [koff * np.eye(n), g0 + birth]])
    A -= np.diag(A.sum(1))
    # πQ=0 と Σπ=1 を最小二乗で解く
    v = np.linalg.lstsq(np.vstack([A.T, np.ones(2 * n)]), np.r_[np.zeros(2 * n), 1.0], rcond=None)[0]
    x, wt = roots_jacobi(120, koff - 1, kon - 1)  # Be(kon,koff) のガウス求積
    x, wt = (1 + x) / 2, wt / wt.sum()
    pm = poisson.pmf(np.arange(n)[:, None], km * x[None, :])
    fm, f1 = pm @ wt, pm @ (wt * x)
    err = np.abs(v[:n] + v[n:] - fm).sum()
    assert err <= 1e-8 and np.abs(v[n:] - f1).sum() <= 1e-8
    near(np.arange(n) @ fm, km * kon / (kon + koff), 1e-8)
    s = kon + koff
    poch = lambda a, k: prod(a + j for j in range(k))
    for k in range(12):  # MB2 の式 ρ^n/n! (a)_n/(a+b)_n 1F1(a+n; a+b+n; -ρ)
        near(fm[k], km**k / factorial(k) * poch(kon, k) / poch(s, k) * hyp1f1(kon + k, s + k, -km), 1e-8)
    var = np.arange(n) ** 2 @ fm - (np.arange(n) @ fm) ** 2
    near(var / (km * kon / s), 1 + km * koff / (s * (s + 1)), 1e-7)
    peaks = [k for k in range(1, 40) if fm[k] > fm[k - 1] and fm[k] > fm[k + 1]] + ([0] if fm[0] > fm[1] else [])
    # 本文の値：平均 5.25、最大の位置（n=0 と n=4）、ファノ因子 4.25 と 1.46（小数第2位まで）
    near(km * kon / s, 5.25)
    assert sorted(peaks) == peak and int(np.argmax(fm)) == peak[0], peaks
    assert abs(var / 5.25 - fano) <= 0.005, var / 5.25
    # (4)：数値解 πQ=0 の階乗モーメントの比 g_x から a+b, ρ, a を逆算すると、元の値に戻る
    k = np.arange(n)
    fac = [(v[:n] + v[n:]) @ w for w in (np.ones(n), k, k * (k - 1), k * (k - 1) * (k - 2))]
    g = [fac[x + 1] / fac[x] for x in range(3)]
    assert g[2] - 2 * g[1] + g[0] < 0
    ab = 2 * (g[1] - g[2]) / (g[2] - 2 * g[1] + g[0])
    r_ = (g[1] - g[0]) * ab + g[1]
    close([ab, r_, g[0] * ab / r_], [s, km, kon], 1e-6)
    print(f"  kon={kon} koff={koff} km={km}: {err:.2e}, local maxima at {sorted(peaks)}, P(0)={fm[0]:.4f}, Fano={var / 5.25:.3f}")

# D2：w^J_0(t)<=1e-6 となる最小の m（λ=10, μ=1, X_0=0, J={0..m}）と、Po(m(t)) との差の和
ms = []
for t in (0.5, 1, 2, 5, 10, 100):
    for m in range(5, 80):
        A = qmatrix(m + 1, lambda i: {i + 1: 10.0, i - 1: 1.0 * i} if i else {1: 10.0})
        p = expm(t * A)[0]
        eta = 1 - p.sum()
        if eta <= 1e-6:
            break
    ex = poisson.pmf(range(400), 10 * (1 - exp(-t)))
    err = np.abs(ex[: m + 1] - p).sum() + ex[m + 1:].sum()
    assert err <= eta + 1e-10, (t, m, err, eta)
    ms.append(m)
print("enshu:07-D2  minimal m:", ms)
assert ms == [17, 22, 27, 31, 32, 35], ms  # 解答の表の値
near(1 - surv(1.0), 0.301, 0.01)
# D2(4)：詳細釣り合いのある系で、外へ出る率を 0 にした打ち切りの定常分布は π の条件付き
m = 12
A = np.zeros((m + 1, m + 1))
for i in range(m):
    A[i, i + 1], A[i + 1, i] = 10.0, i + 1.0
A -= np.diag(A.sum(1))
ex = poisson.pmf(range(m + 1), 10)
close(statdist(A), ex / ex.sum())
print("check_ch07: ok")
