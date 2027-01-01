"""MB2 第5章の数値・恒等式・有限の反例の確認。不一致があれば非0で終了する（assert）。乱数は使わない（sim_ch05.py を参照）。"""
import math
from fractions import Fraction as F

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.special import hyp1f1, gammaln
from scipy.stats import nbinom, poisson, beta as betad

n_checks = 0


def ok(cond, msg):
    global n_checks
    n_checks += 1
    assert cond, msg


def close(a, b, tol, msg):
    ok(abs(a - b) <= tol, f"{msg}: {a} vs {b}")


def poch(a, r):
    out = 1.0
    for i in range(r):
        out *= a + i
    return out


def pmf(al, be, rho, n):
    """式(5.pmf)。クンマー変換で正の項の級数にして計算する。"""
    c = al + be
    lg = n * math.log(rho) - gammaln(n + 1) + gammaln(al + n) - gammaln(al) - gammaln(c + n) + gammaln(c)
    return math.exp(lg - rho) * hyp1f1(c - al, c + n, rho)


def telegraph_generator(kon, koff, k, d, N):
    """n<=N に反射で打ち切る。状態番号は g*(N+1)+n。"""
    m = 2 * (N + 1)
    Q = np.zeros((m, m))
    for g in (0, 1):
        for n in range(N + 1):
            i = g * (N + 1) + n
            moves = [((1 - g, n), kon if g == 0 else koff), ((g, n + 1), k * g if n < N else 0), ((g, n - 1), d * n)]
            for (gg, nn), r in moves:
                if r:
                    j = gg * (N + 1) + nn
                    Q[i, j] += r
                    Q[i, i] -= r
    return Q


def stationary(Q):
    A = Q.T.copy()
    A[-1, :] = 1
    b = np.zeros(len(Q))
    b[-1] = 1
    return np.linalg.solve(A, b)


# --- 定理5.telegraph: 打ち切った生成行列の定常分布と式の一致（設計の検証値）---
for al, be, rho in [(0.7, 1.3, 15.0), (0.3, 0.3, 30.0), (1.0, 1.0, 2.0), (2.0, 3.0, 20.0)]:
    N = 130
    pi = stationary(telegraph_generator(al, be, rho, 1.0, N))
    p0, p1 = pi[: N + 1], pi[N + 1:]
    f = np.array([pmf(al, be, rho, n) for n in range(N + 1)])
    ok(np.max(np.abs(p0 + p1 - f)) <= 1e-12, f"pmf mismatch {al},{be},{rho}: {np.max(np.abs(p0+p1-f))}")
    c = al + be
    n = np.arange(N + 1)
    mean = (f * n).sum()
    var = (f * n**2).sum() - mean**2
    close(mean, rho * al / c, 1e-9, "mean")
    close(var / mean, 1 + rho * be / (c * (c + 1)), 1e-8, "fano")
    for r in (1, 2, 3):
        fall = np.prod([n - i for i in range(r)], axis=0)
        close((f * fall).sum() / (rho**r * poch(al, r) / poch(c, r)), 1, 1e-9, "factorial moment")
    # G1 と階乗の上界、g=1 の分布
    for m in (0, 3, 10):
        g1 = al / c * math.exp(m * math.log(rho) - gammaln(m + 1)) * poch(al + 1, m) / poch(c + 1, m) * math.exp(-rho) * hyp1f1(c - al, c + 1 + m, rho)
        close(p1[m], g1, 1e-12, "pi(1,n)")
        # ベータ混合
        for h, w in ((1, lambda x: x), (0, lambda x: 1 - x)):
            val = quad(lambda x: w(x) * poisson.pmf(m, rho * x), 0, 1, weight="alg", wvar=(al - 1, be - 1))[0] / math.exp(gammaln(al) + gammaln(be) - gammaln(c))
            close(val, pi[h * (N + 1) + m], 1e-9, "beta mixture")
close(15 * 0.7 / 2, 5.25, 1e-12, "design mean")
close(1 + 15 * 1.3 / 6, 4.25, 1e-12, "design fano")
close(5.25 * 4.25, 22.3125, 1e-12, "var")
close(15 / 1.3, 11.5, 0.05, "Bbar in warnbox")

# --- 例 二峰 ---
p = [pmf(0.3, 0.3, 30, n) for n in range(80)]
close(p[0], 0.181, 5e-4, "P0")
close(p[15], 0.016, 5e-4, "P15")
peaks = [n for n in range(1, 79) if p[n] > p[n - 1] and p[n] > p[n + 1]]
ok(p[0] > p[1] and peaks == [27], f"peaks {peaks}")

# --- 定理5.mix: 時刻 t の分布（N0=0）。前進方程式と PDMP の混合を比べる ---
kon, koff, k, d, N, t = 0.7, 1.3, 6.0, 1.0, 40, 1.4
Q = telegraph_generator(kon, koff, k, d, N)
from scipy.linalg import expm
pt = expm(Q * t)[0]   # g0=0, n=0
# (g, Phi) の法則を特性的な格子ではなく、w_n の期待値の ODE で独立に計算: Phi のモーメント系
R = 45


def rhs(s, y):
    A, B = y[: R + 1], y[R + 1:]   # A_r=E Phi^r, B_r=E g Phi^r
    Eg = B[0]
    dA = np.zeros(R + 1)
    dB = np.zeros(R + 1)
    for r in range(R + 1):
        if r:
            dA[r] = d * r * (B[r - 1] - A[r])
        dB[r] = kon * (A[r] - B[r]) - koff * B[r] + (d * r * (B[r - 1] - B[r]) if r else 0)
    return np.concatenate([dA, dB])


y0 = np.zeros(2 * (R + 1))
y0[0] = 1
y = solve_ivp(rhs, (0, t), y0, rtol=1e-12, atol=1e-14).y[:, -1]
A, B = y[: R + 1], y[R + 1:]
rho = k / d
for n in range(6):
    u = 0.0
    u1 = 0.0
    for r in range(R + 1 - n):
        coef = rho ** (n + r) * (-1) ** r / math.factorial(n) / math.factorial(r)
        u += coef * A[n + r]
        u1 += coef * B[n + r]
    close(u1, pt[(N + 1) + n], 1e-9, "mix g=1")
    close(u - u1, pt[n], 1e-9, "mix g=0")

# --- 補題5.kummer と反例 ---


def kres(H, al, c, u, h=1e-4):
    d1 = (H(u + h) - H(u - h)) / (2 * h)
    d2 = (H(u + h) - 2 * H(u) + H(u - h)) / h**2
    return u * d2 + (c - u) * d1 - al * H(u)


al, c = 0.3, 0.6
H1 = lambda u: hyp1f1(al, c, u)
H2 = lambda u: (-u) ** (1 - c) * hyp1f1(al - c + 1, 2 - c, u)
for u in (-3.0, -1.0, -0.3):
    ok(abs(kres(H1, al, c, u)) < 1e-5, "kummer M")
    ok(abs(kres(H2, al, c, u)) < 1e-5, "kummer second")
ok(H2(-1e-12) < 1e-4, "H2 -> 0")
ok(abs((H2(-1e-10) - H2(-2e-10)) / 1e-10) > 1e3, "H2 derivative unbounded")
# 積分表示とクンマー変換
for al, c, u in [(0.7, 2.0, -15.0), (0.3, 0.6, 2.0), (1.5, 4.0, -1.0)]:
    close(hyp1f1(al, c, u), math.exp(u) * hyp1f1(c - al, c, -u), 1e-9, "kummer transform")
    close(betad(al, c - al).expect(lambda x: math.exp(u * x)), hyp1f1(al, c, u), 1e-8, "integral rep")

# --- バースト極限 ---
al, bb = 0.7, 3.0
nbp = nbinom(al, 1 / (1 + bb))
prev = None
for be in (10.0, 100.0, 1000.0):
    err = max(abs(pmf(al, be, bb * be, n) - nbp.pmf(n)) for n in range(30)) if be < 200 else None
    if err is None:
        G = lambda z: hyp1f1(al, al + be, bb * be * (z - 1))
        err = abs(G(0.9) - (1 - bb * (0.9 - 1)) ** (-al))
    else:
        ok(prev is None or err < prev, "burst convergence")
        prev = err
ok(err < 1e-3, "burst limit pgf")
q = bb / (1 + bb)
for n in range(8):
    close(nbp.pmf(n), poch(al, n) / math.factorial(n) * q**n * (1 + bb) ** (-al), 1e-12, "NB def")
close(nbp.mean(), al * bb, 1e-12, "NB mean")
close(nbp.var(), al * bb * (1 + bb), 1e-12, "NB var")
for z in (0.0, 0.5, 0.9):
    lam = al * math.log(1 + bb)
    GB = math.log(1 - q * z) / math.log(1 - q)
    close(math.exp(lam * (GB - 1)), (1 - bb * (z - 1)) ** (-al), 1e-12, "compound Poisson")

# --- 2段階モデル（有理数で漸化式を解く）---


def two(km, dm, kp, dp, I, J):
    memo = {}

    def Fm(i, j):
        if i < 0 or j < 0:
            return F(0)
        if i == 0 and j == 0:
            return F(1)
        if (i, j) not in memo:
            rhs_ = i * km * Fm(i - 1, j) + (j * kp * (Fm(i + 1, j - 1) + i * Fm(i, j - 1)) if j else 0)
            memo[i, j] = F(rhs_) / (i * dm + j * dp)
        return memo[i, j]

    return Fm(I, J)


km, dm, kp, dp = F(2), F(1), F(10), F(1, 5)
pbar = two(km, dm, kp, dp, 0, 1)
var = two(km, dm, kp, dp, 0, 2) + pbar - pbar**2
ok(pbar == 100 and var / pbar == F(28, 3), "two-stage design value")
close(float(var), 933.3, 0.05, "var 933.3")
# NB(10,10)
ok(10 * 10 * 11 == 1100, "NB var")
# 打ち切った生成行列でも確認
Mm, Nn = 14, 70
k2 = (2.0, 1.0, 2.0, 0.5)
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
S = (Mm + 1) * (Nn + 1)
Q = lil_matrix((S, S))
for m in range(Mm + 1):
    for n in range(Nn + 1):
        i = m * (Nn + 1) + n
        for (mm, nn), r in (((m + 1, n), k2[0]), ((m - 1, n), k2[1] * m), ((m, n + 1), k2[2] * m), ((m, n - 1), k2[3] * n)):
            if r and 0 <= mm <= Mm and 0 <= nn <= Nn:
                j = mm * (Nn + 1) + nn
                Q[i, j] += r
                Q[i, i] -= r
A = Q.T.tolil()
A[0, :] = 1
b = np.zeros(S)
b[0] = 1
pi = spsolve(A.tocsc(), b).reshape(Mm + 1, Nn + 1)
pn = pi.sum(axis=0)
n = np.arange(Nn + 1)
mean = pn @ n
close(mean, 8.0, 1e-6, "trunc mean")
close((pn @ n**2 - mean**2) / mean, 1 + 2 / 1.5, 1e-6, "trunc fano")
# 短命極限: 階乗モーメントが (alpha)_j B^j に近づく
al_, Bb = F(10), F(10)
for j in (1, 2, 3, 4):
    target = F(1)
    for i in range(j):
        target *= (al_ + i) * Bb
    errs = [abs(float(two(F(2), F(dmv), Bb * dmv, F(1, 5), 0, j) / target) - 1) for dmv in (10, 1000, 100000)]
    ok(errs[-1] < 1e-4 and errs[0] >= errs[1] >= errs[2], f"moment limit {j} {errs}")
    # H(i,j)->0 (i>=2)
    h6, h8 = (float(10**e * two(F(2), F(10**e), Bb * 10**e, F(1, 5), 2, j)) for e in (6, 8))
    ok(h8 < h6 / 50, f"H(2,j)->0 {h6} {h8}")
# ガンマ極限（特性関数）
Bb = 1e6
for tt in (0.5, 2.0):
    close(abs((1 - Bb * (np.exp(1j * tt / Bb) - 1)) ** (-2.0) - (1 - 1j * tt) ** (-2.0)), 0, 1e-4, "gamma limit")

# --- 演習 ---
ok(2 / 5 * 20 == 8 and 1 + 20 * 3 / 30 == 3, "A1")
close((1 - math.exp(-3)) / 3, pmf(1, 1, 3, 0), 1e-12, "A2 p0")
close((1 - 4 * math.exp(-3)) / 3, pmf(1, 1, 3, 1), 1e-12, "A2 p1")
close((1 - 0.0498) / 3, 0.3167, 5e-5, "A2 table p0")
close((1 - 4 * 0.0498) / 3, 0.2669, 5e-5, "A2 table p1")
close(4 * 0.6931, 2.772, 5e-4, "A3 lambda")
close(3 / (8 * 0.6931), 0.541, 5e-4, "A3 PB1")
close(10 / math.sqrt(2 * 360), 0.373, 5e-4, "A4 corr")
ok(two(F(4), F(2), F(12), F(2, 5), 0, 1) == 60, "A4 mean")
m = [F(1)]
for r in range(1, 4):
    m.append(m[-1] * 6 * F(1 + r - 1, 3 + r - 1))
ok(m[1:] == [2, 6, F(108, 5)], f"B1 moments {m}")
c1, c2, c3 = F(2), F(3), F(18, 5)
c = 2 * (c3 - c2) / (2 * c2 - c1 - c3)
rho = c * (c2 - c1) + c2
ok((c, rho, c1 * c / rho) == (3, 6, 1), "B1 solve")
post = (1 - 3 * math.exp(-2)) / (2 * (1 - math.exp(-2)))
close(post, (1 / 2) * hyp1f1(2, 3, -2) / hyp1f1(1, 2, -2), 1e-12, "B2")
close(0.5941 / 1.7294, 0.3435, 5e-5, "B2 table")
close(post, 0.34, 5e-3, "B2 two digits")
pi_ = stationary(telegraph_generator(1, 1, 2, 1, 40))
close(pi_[41] / (pi_[0] + pi_[41]), post, 1e-10, "B2 generator")
# B3, B4
for z in (0.2, 0.8):
    close(hyp1f1(0.3 * 1e6, 1e6, 5 * (z - 1)), math.exp(5 * 0.3 * (z - 1)), 1e-5, "B3")
    close(hyp1f1(0.3 * 1e-8, 1e-8, 5 * (z - 1)), 0.7 + 0.3 * math.exp(5 * (z - 1)), 1e-6, "B4")
# C1: NB はバーストの連鎖の πQ=0
kon, dlt, bb = 1.7, 0.8, 2.5
q = bb / (1 + bb)
law = nbinom(kon / dlt, 1 - q)
for n in range(40):
    val = sum(kon * (1 - q) * q**j * law.pmf(n - j) for j in range(1, n + 1)) - kon * q * law.pmf(n) + dlt * ((n + 1) * law.pmf(n + 1) - n * law.pmf(n))
    ok(abs(val) < 1e-12, f"C1 {n} {val}")
# C2: 自己共分散。有限の打ち切りで計算
al, be, rho_, d, s = 0.6, 1.4, 6.0, 1.0, 0.9
c = al + be
N = 60
Q = telegraph_generator(al, be, rho_, d, N)
pi_ = stationary(Q)
nv = np.tile(np.arange(N + 1), 2)
Ps = expm(Q * s)
cov = (pi_ * nv) @ Ps @ nv - (pi_ @ nv) ** 2
p_, V = al / c, al * be / (c**2 * (c + 1))
covA = (rho_ * p_ + rho_**2 * V) * math.exp(-d * s) + rho_**2 * V * (math.exp(-d * s) - math.exp(-d * c * s)) / (c - 1)
close(cov, covA, 1e-8, "C2 A")

# --- 追加の節の値 ---
close(math.exp(-2.5), 0.0821, 5e-5, "bd P0")
close(math.exp(-5), 0.0067, 5e-5, "bd stationary P0")
close(math.exp(-2.5) / math.exp(-5), 12.2, 0.05, "ratio")
# 出生死滅の時刻 t の母関数（打ち切った生成行列）
NN = 60
Qb = np.zeros((NN + 1, NN + 1))
for i in range(NN + 1):
    if i < NN:
        Qb[i, i + 1] += 5
        Qb[i, i] -= 5
    if i:
        Qb[i, i - 1] += i
        Qb[i, i] -= i
pt_ = expm(Qb * 0.8)[3]
for z in (0.0, 0.4, 0.9):
    e = math.exp(-0.8)
    close(pt_ @ (z ** np.arange(NN + 1)), (1 - (1 - z) * e) ** 3 * math.exp(5 * (z - 1) * (1 - e)), 1e-9, "bd pgf")
# オフから始めた平均
al, be, rho_, t = 0.3, 0.3, 30.0, 2.0
c = al + be
Qt = telegraph_generator(al, be, rho_, 1.0, 110)
mt = expm(Qt * t)[0] @ np.tile(np.arange(111), 2)
close(mt, rho_ * al / c * (1 - math.exp(-t) - (math.exp(-t) - math.exp(-c * t)) / (c - 1)), 1e-8, "relax mean")
# バースト極限の表
from mpmath import mp, mpf, hyp1f1 as mhyp, rf, factorial as mfac
mp.dps = 40
nb1 = nbinom(1, 1 / 6)
for be, p0_, fano_, tv_ in [(2, 0.1800, 2.667, 0.130), (10, 0.1690, 4.788, 0.025), (50, 0.1671, 5.713, 0.0050), (250, 0.1668, 5.941, 0.0010)]:
    rho_ = 5 * be
    c = 1 + be
    ps = [mpf(rho_) ** n / mfac(n) * rf(1, n) / rf(c, n) * mhyp(1 + n, c + n, -rho_) for n in range(120)]
    close(float(ps[0]), p0_, 5e-5, "table P0")
    close(1 + rho_ * be / (c * (c + 1)), fano_, 5e-4, "table fano")
    close(0.5 * sum(abs(float(ps[n]) - nb1.pmf(n)) for n in range(120)), tv_, tv_ * 0.02 + 5e-5, "table tv")
for lam, v in [(1, 6.0), (5, 9.33), (25, 10.62), (125, 10.92)]:
    close(1 + 10 * lam / (lam + 1), v, 5e-3, "fano vs ratio")
# 捕捉効率の反例
ok(F(1, 2) ** 2 / 2 == F(1, 8) and F(1, 2) * F(3, 2) == F(3, 4), "capture cex")

a2 = (F(2), F(1), F(10), F(1, 5))
for ij, v in [((3, 0), F(8)), ((1, 1), F(650, 3)), ((2, 1), F(1400, 3)), ((0, 2), F(32500, 3)), ((1, 2), F(530000, 21)), ((0, 3), F(26500000, 21))]:
    ok(two(*a2, *ij) == v, f"F{ij}")
close(5.25 / 3.25 * math.log(4.25), 2.337, 5e-4, "same-moments exponent")
close(4.25 ** (-21 / 13), 0.097, 5e-4, "same-moments P0 NB")
close(pmf(0.7, 1.3, 15, 0), 0.165, 5e-4, "same-moments P0 telegraph")
# 2段階の平均の時間変化
kmf, dmf, kpf, dpf, tt = 2.0, 1.0, 10.0, 0.2, 3.0
sol = solve_ivp(lambda s, y: [kmf - dmf * y[0], kpf * y[0] - dpf * y[1]], (0, tt), [0, 0], rtol=1e-11, atol=1e-13).y[:, -1]
close(sol[1], 100 * (1 - (dmf * math.exp(-dpf * tt) - dpf * math.exp(-dmf * tt)) / (dmf - dpf)), 1e-7, "two-stage mean(t)")

# 分散の分解と、流れの式から出る密度
al, be, rho_ = 0.7, 1.3, 15.0
c, p_ = al + be, al / (al + be)
close(rho_ * p_ + rho_**2 * p_ * (1 - p_) / (c + 1), rho_ * p_ * (1 + rho_ * be / (c * (c + 1))), 1e-10, "var decomposition")
for x in (0.2, 0.5, 0.8):
    f = lambda y: y ** (al - 1) * (1 - y) ** (be - 1)
    h = 1e-5
    e1 = -(((1 - (x + h)) * (x + h) * f(x + h)) - ((1 - (x - h)) * (x - h) * f(x - h))) / (2 * h) - be * x * f(x) + al * (1 - x) * f(x)
    ok(abs(e1) < 1e-6, "flux equation")

for kmv, kpv, fano, v in [(20, 1, F(11, 6), 183), (2, 10, F(28, 3), 933)]:
    a3 = (F(kmv), F(1), F(kpv), F(1, 5))
    mu_ = two(*a3, 0, 1)
    va = two(*a3, 0, 2) + mu_ - mu_**2
    ok(mu_ == 100 and va / mu_ == fano and abs(va - v) < 1, "noise example")
# --- 演習 A4: Var N と Cov(M,N) を漸化式から ---
a4 = (F(4), F(2), F(12), F(2, 5))
m10, m01 = two(*a4, 1, 0), two(*a4, 0, 1)
ok(two(*a4, 0, 2) + m01 - m01**2 == 360, "A4 var")
ok(two(*a4, 1, 1) - m10 * m01 == 10, "A4 cov")
# --- 演習 B4: c->0 のファノ因子を生成行列から ---
p_, rho_, c = 0.3, 5.0, 1e-6
pi_ = stationary(telegraph_generator(p_ * c, (1 - p_) * c, rho_, 1.0, 40))
pn = pi_[:41] + pi_[41:]
nn = np.arange(41)
mu_ = pn @ nn
close((pn @ nn**2 - mu_**2) / mu_, 1 + (1 - p_) * rho_, 1e-4, "B4 fano")
# --- 演習 C2 モデルB: Phi ごとの出生死滅の生成行列を Be で平均 ---
from scipy.special import roots_jacobi
al, be, rho_, s = 0.6, 1.4, 6.0, 0.9
x, w = roots_jacobi(24, be - 1, al - 1)
w = w / w.sum()
nn = np.arange(46)
e1 = e2 = 0.0
for phi, wt in zip((x + 1) / 2, w):
    Qb = np.zeros((46, 46))
    for i in range(46):
        if i < 45:
            Qb[i, i + 1] = rho_ * phi
        if i:
            Qb[i, i - 1] = i
        Qb[i, i] = -Qb[i].sum()
    law_ = stationary(Qb)
    e1 += wt * (law_ @ nn)
    e2 += wt * ((law_ * nn) @ expm(Qb * s) @ nn)
c = al + be
close(e2 - e1**2, rho_ * al / c * math.exp(-s) + rho_**2 * al * be / (c**2 * (c + 1)), 1e-8, "C2 B")
# --- 命題 prop:05-capture: 二項の間引きは rho (NB では Bbar) を q 倍する ---
from scipy.stats import binom
q = 0.4
full = np.array([pmf(0.7, 1.3, 15.0, n) for n in range(100)])
nbfull = nbinom(2.0, 1 / 4).pmf(np.arange(200))
for y in range(12):
    close(full @ binom.pmf(y, np.arange(100), q), pmf(0.7, 1.3, 15.0 * q, y), 1e-12, "capture telegraph")
    close(nbfull @ binom.pmf(y, np.arange(200), q), nbinom.pmf(y, 2.0, 1 / (1 + 3 * q)), 1e-12, "capture NB")
# --- 定理5.two の後: k_p=0 の漸化式 ---
for i in range(4):
    for j in range(4):
        ok(two(F(2), F(1), F(0), F(1, 5), i, j) == (F(2) ** i if j == 0 else 0), "kp=0 recursion")
# --- 演習 D1: ガンマ分布の速さでの入れ替えの対称性と a=c の場合 ---


def fr(a, th, al, be, r):
    out = F(1)
    for i in range(r):
        out *= th * (a + i) * F(al + i, al + be + i)
    return out


for r in range(1, 9):
    ok(fr(1, 2, 2, 1, r) == fr(2, 2, 1, 2, r), "D1 swap")
    nbm = F(1)
    for i in range(r):
        nbm *= 2 * (1 + i)
    ok(fr(3, 2, 1, 2, r) == nbm == fr(6, 2, 1, 5, r), "D1 a=c")
R = [fr(1, 2, 2, 1, r) / fr(1, 2, 2, 1, r - 1) for r in (1, 2, 3, 4)]
for r, Rr in enumerate(R, 1):
    ok(Rr * (3 + r - 1) == 4 + (r - 1) * 6 + (r - 1) ** 2 * 2, "D1 linear form")
print(f"ok: {n_checks} checks")
