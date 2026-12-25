"""第9章の本文と解答の数値・有限の反例・恒等式の確認（乱数を使わない）。不一致なら非0で終了。"""
import itertools
import math
import sys
from fractions import Fraction as Fr

import numpy as np
from scipy import integrate, linalg, sparse, stats
from scipy.sparse.linalg import spsolve

n_checks = 0


def ok(cond, msg):
    global n_checks
    n_checks += 1
    if not cond:
        print("NG:", msg)
        sys.exit(1)


def close(a, b, msg, tol=1e-8):
    ok(abs(a - b) <= tol * max(1.0, abs(b)), f"{msg}: {a} != {b}")


def poisson_pmf(lam, N):
    return stats.poisson.pmf(np.arange(N), lam)


def moments(p):
    n = np.arange(len(p))
    m = (n * p).sum()
    v = ((n - m) ** 2 * p).sum()
    return m, v, ((n - m) ** 3 * p).sum()


def decomp(weights, means, variances):
    w, mu, v = map(np.asarray, (weights, means, variances))
    m = (w * mu).sum()
    return (w * v).sum() / m**2, (w * (mu - m) ** 2).sum() / m**2


# 2つの型の例
i, e = decomp([.5, .5], [10, 30], [10, 30])
close(i, .05, "int 2type"); close(e, .25, "ext 2type")
# 反例9.3
close(2 / 9, stats.poisson.var(2) / 9, "nest G"); close(1 / 9, stats.poisson.var(1) / 9, "nest H")

# テレグラフの分解：定常分布を打ち切りQ行列で解いて比べる
for kon, koff, rho in [(.5, .5, 10.), (2., 3., 20.), (.3, 1.7, 7.)]:
    N = 90
    Q = np.zeros((2 * N, 2 * N))
    for g in range(2):
        for n in range(N):
            s = g * N + n
            to = [((1 - g) * N + n, koff if g else kon)]
            if g and n + 1 < N:
                to.append((s + 1, rho))
            if n:
                to.append((s - 1, float(n)))
            for t, rate in to:
                Q[s, t] += rate
                Q[s, s] -= rate
    A = Q.T.copy(); A[-1] = 1
    b = np.zeros(2 * N); b[-1] = 1
    pi = linalg.solve(A, b).reshape(2, N)
    pg = pi.sum(1)
    ms = [moments(pi[g] / pg[g]) for g in range(2)]
    i, e = decomp(pg, [x[0] for x in ms], [x[1] for x in ms])
    c, p = kon + koff, kon / (kon + koff)
    close(e, (1 - p) / (p * (c + 1) ** 2), "ext g0", 1e-7)
    close(i, 1 / (rho * p) + (1 - p) * c / (p * (c + 1) ** 2), "int g0", 1e-7)
    close(i + e, 1 / (rho * p) + (1 - p) / (p * (c + 1)), "tot", 1e-7)
    close(ms[1][0], rho * (kon + 1) / (c + 1), "E[N|1]", 1e-7)
    close(ms[0][0], rho * kon / (c + 1), "E[N|0]", 1e-7)
    # 履歴の外因性 = rho^2 Var(Beta)
    close((rho**2 * stats.beta.var(kon, koff)) / (rho * p) ** 2, (1 - p) / (p * (c + 1)), "ext hist")
close(5 * 5 * .7, 17.5, "Var 17.5")


# 2レポーター：恒等式と反例を厳密に
def joint(z_pairs, N=130):
    """Zの値ごとに (重み, X1の平均, X2の平均) の条件付き独立ポアソン"""
    return sum(w * np.outer(poisson_pmf(a, N), poisson_pmf(b, N)) for w, a, b in z_pairs)


def pair_stats(P):
    n = np.arange(P.shape[0])
    X, Y = np.meshgrid(n, n, indexing="ij")
    E = lambda f: (f * P).sum()
    m1, m2 = E(X), E(Y)
    return m1, m2, E((X - m1) * (Y - m2)), E((X - Y) ** 2) / 2


m1, m2, cov, d = pair_stats(joint([(.5, 10, 10), (.5, 30, 30)]))
close(m1, 20, "m", 1e-7); close(cov, 100, "cov", 1e-6); close(d, 20, "D", 1e-6)
m1, m2, cov, d = pair_stats(joint([(.5, 10, 30), (.5, 30, 10)]))
close(m2, 20, "notid m2", 1e-7); close(cov / 400, -.25, "notid ext", 1e-6); close(d / 400, .55, "notid int", 1e-6)
# 捕捉効率 q1≠q2（演習B2）
q1, q2 = .3, .8
m1, m2, cov, d = pair_stats(joint([(.5, q1 * 10, q2 * 10), (.5, q1 * 30, q2 * 30)]))
m, s2 = 20, 100
close(cov / (m1 * m2), s2 / m**2, "B2(1)", 1e-6)
close(d / (m1 * m2), (q1 * m + q2 * m + (q1 - q2) ** 2 * (s2 + m * m)) / (2 * q1 * q2 * m * m), "B2(2)", 1e-6)
n = np.arange(130); X, Y = np.meshgrid(n, n, indexing="ij")
P = joint([(.5, q1 * 10, q2 * 10), (.5, q1 * 30, q2 * 30)])
close(((X / m1 - Y / m2) ** 2 * P).sum() / 2, (1 / (q1 * m) + 1 / (q2 * m)) / 2, "B2(3)", 1e-6)

# 例題9.1：推定量の分散
P = joint([(.5, 10, 10), (.5, 30, 30)])
mu22 = (((X - 20.) ** 2) * ((Y - 20.) ** 2) * P).sum()
close(mu22, 14500, "mu22", 1e-6)
nn = 100
vC = mu22 / nn - (nn - 2) * 100**2 / (nn * (nn - 1)) + 120 * 120 / (nn * (nn - 1))
close(vC, 47.4646464646, "VarC", 1e-8)
ED4 = (((X - Y) ** 4) * P).sum(); ED2 = (((X - Y) ** 2) * P).sum()
close(ED4, 6040, "ED4", 1e-6); close((ED4 - ED2**2) / (4 * nn), 11.1, "VarD", 1e-6)
# 分散の公式を小さな有限分布で全列挙して確かめる
pts = [(0, 1), (2, 1), (3, 5)]; pr = [Fr(1, 2), Fr(1, 3), Fr(1, 6)]
for k in (2, 3, 4):
    vals = []
    for idx in itertools.product(range(3), repeat=k):
        w = math.prod(pr[i] for i in idx)
        xs = [pts[i][0] for i in idx]; ys = [pts[i][1] for i in idx]
        xb, yb = Fr(sum(xs), k), Fr(sum(ys), k)
        vals.append((w, sum((a - xb) * (b - yb) for a, b in zip(xs, ys)) / (k - 1)))
    Ex = sum(p * a for p, (a, _) in zip(pr, pts)); Ey = sum(p * b for p, (_, b) in zip(pr, pts))
    E = lambda f: sum(p * f(a - Ex, b - Ey) for p, (a, b) in zip(pr, pts))
    kap, m22, v1, v2 = E(lambda a, b: a * b), E(lambda a, b: a * a * b * b), E(lambda a, b: a * a), E(lambda a, b: b * b)
    mean = sum(w * c for w, c in vals); var = sum(w * (c - mean) ** 2 for w, c in vals)
    ok(mean == kap, "unbiased")
    ok(var == m22 / k - (k - 2) * kap**2 / (k * (k - 1)) + v1 * v2 / (k * (k - 1)), "VarC formula")

# 時間平均の減衰 D
for a, dlt in [(1., .3), (2.5, 4.)]:
    end = 30 / dlt
    v = 2 * integrate.dblquad(lambda s, u: dlt**2 * math.exp(-dlt * (u + s) - a * (s - u)),
                              0, end, lambda u: u, lambda u: end)[0]  # s>u の三角形の2倍
    close(v, dlt / (dlt + a), "D double integral", 1e-6)
    w = .75
    close(integrate.quad(lambda t: dlt * math.exp(-dlt * t) * (w * math.exp(-a * t) + 1 - w), 0, np.inf)[0],
          w * dlt / (dlt + a) + 1 - w, "B5")
# 例題9.2
for dp, val in [(1, .1), (.1, 1 / 55), (.01, 1 / 505)]:
    close(dp / (1 + dp) / 5, val, "damp")
# 演習A4
close(1 / 24 + (1 / 2) * (.5 / 2.5), 17 / 120, "A4"); close(24 * 17 / 120, 1 + 6 / 2.5, "A4 FF")
# LNA：リヤプノフ方程式を数値で解く
psi = lambda z: z / (1 + z); dpsi = lambda z: 1 / (1 + z) ** 2
kap, aU, dl, Om = 3., 1.5, .4, 50.
u = kap / aU; y = psi(u) / dl
Am = np.array([[-aU, 0], [dpsi(u), -dl]]); Bm = np.diag([2 * kap, 2 * psi(u)])
V = linalg.solve_continuous_lyapunov(Am, -Bm)
H = u * dpsi(u) / psi(u); close(H, 1 / (1 + u), "H")
close(V[1, 1] / (Om * y * y), 1 / (Om * y) + H * H / (Om * u) * dl / (aU + dl), "LNA")

# 自己抑制の不等式
for seq, dlt in [([4, 4], 1.), ([30, 20, 9, 9, 2, .5], 2.), ([7] * 3 + [1] * 10, .7)]:
    p = [1.]
    for i, l in enumerate(seq):
        p.append(p[-1] * l / (dlt * (i + 1)))
    p = np.array(p) / sum(p)
    m, v, _ = moments(p)
    ok(v < m, "FF<1")
    if seq == [4, 4]:
        close(m, 20 / 13, "m auto"); close(v, 68 / 169, "v auto"); close(v / m, 17 / 65, "ff auto")


# 分裂
def thin_matrix(N, q):
    return np.array([stats.binom.pmf(np.arange(N), k, q) for k in range(N)])


p = np.zeros(201); p[30] = .5; p[50] = .5
m, v, _ = moments(p)
p2 = p @ thin_matrix(201, .5)
close(moments(p2)[0], m / 2, "split mean"); close(moments(p2)[1], m / 4 + v / 4, "split var")
p3 = .5 * p @ thin_matrix(201, .4) + .5 * p @ thin_matrix(201, .6)
close(moments(p3)[1], (.24) * m + (.26) * v + .01 * m * m, "random Q var")
close((40 / 2), 20, "A3"); close(40 / 4 + 100 / 4, 35, "A3 var"); close(35 / 20, 1.75, "A3 FF")

# モデルA（不均等分裂）の定常分布
N = 420
T04, T06 = thin_matrix(N, .4), thin_matrix(N, .6)
pois = poisson_pmf(74, N)
pA = poisson_pmf(74, N)
for _ in range(60):
    pre = np.convolve(pA, pois)[:N]
    new = .5 * (pre @ T04 + pre @ T06)
    diff = np.abs(new - pA).sum()
    pA = new
close(pA.sum(), 1, "mass", 1e-10); ok(diff < 1e-10, "converged")
mA, vA, t3A = moments(pA)
close(mA, 74, "mean A", 1e-8); close(vA, 370, "var A", 1e-8)
q3 = (.4**3 + .6**3) / 2
m1l, m2l = 74., 74.**2 + 296
m3l = q3 * (74**3 + 3 * 74**2 * m1l + 3 * 74 * m2l) / (1 - q3)
mu3l = m3l - 3 * m1l * m2l + 2 * m1l**3
close(t3A, 74 + 3 * 296 + mu3l, "third A", 1e-7); close(round(t3A, 1), 2490.2, "third A value")
pB = stats.nbinom.pmf(np.arange(N), 18.5, 1 / 5)
mB, vB, t3B = moments(pB)
close(mB, 74, "mean B"); close(vB, 370, "var B"); close(t3B, 3330, "third B", 1e-7)
tv = np.abs(pA - pB).sum() / 2
print(f"model A third={t3A:.2f}, TV(A,B)={tv:.4f}")
close(round(tv, 3), 0.088, "TV")

# 希釈と複製
kap, dl, T, V0 = 5., .7, 2., 1.3
mu = math.log(2) / T
r = math.exp(-dl * T)
L = lambda a: integrate.quad(lambda u: kap * V0 * math.exp(mu * u) * math.exp(-dl * (a - u)), 0, a)[0]
m0 = L(T) / (2 - r)
for a in (0, .6, 1.9):
    close(m0 * math.exp(-dl * a) + L(a), kap / (dl + mu) * V0 * math.exp(mu * a), "dilution")
close(1.5 / math.sqrt(2), 1.0607, "conc mid", 1e-4)
f = lambda a: 2 * math.log(2) * 2 ** (-a)
EV = integrate.quad(lambda a: f(a) * 2**a, 0, 1)[0]; EV2 = integrate.quad(lambda a: f(a) * 4**a, 0, 1)[0]
close(EV, 2 * math.log(2), "EV"); close(EV2, 2, "EV2")
ext = EV2 / EV**2 - 1
close(ext, 1 / (2 * math.log(2) ** 2) - 1, "ext V"); close(round(ext, 3), .041, "ext V value")
m0 = 10 * (2 - .4)
ok(m0 == 16 and m0 + 4 == 20 and (20 + 20 * .6) / 2 == m0, "dup")

# 演習B1
W = [(1, .5), (2, .5)]
atoms = [(w, r_, pw * .5) for w, pw in W for r_ in (w, 3 * w)]
m = sum(p * 10 * r_ for _, r_, p in atoms); close(m, 30, "B1 m")
eH = sum(p * (10 * r_ - m) ** 2 for _, r_, p in atoms); close(eH, 350, "B1 H")
eG = sum(pw * (20 * w - m) ** 2 for w, pw in W); close(eG, 100, "B1 G")
close(sum(p * (10 * r_ - 20 * w) ** 2 for w, r_, p in atoms), eH - eG, "B1 diff")
# A1
i, e = decomp([.75, .25], [2, 8], [2, 8]); close(i, 2 / 7, "A1 i"); close(e, 27 / 49, "A1 e"); close(i + e, 41 / 49, "A1 t")
# A2
close((2600 - 2500) / 2500, .04, "A2"); close(150 / 2500, .06, "A2 i"); close(250, 100 + 150, "A2 var")
# B3
pm = stats.nbinom.pmf(np.arange(200), 3, .4)
P = np.zeros((200, 200))
for M in range(200):
    for k in range(M + 1):
        P[k, M - k] = pm[M] * stats.binom.pmf(k, M, .5)
n = np.arange(200); X, Y = np.meshgrid(n, n, indexing="ij")
mm, vv, _ = moments(pm)
close(((X - mm / 2) * (Y - mm / 2) * P).sum(), (vv / mm - 1) * mm / 4, "B3", 1e-7)
# B4
T = math.log(2); r = .5
L = lambda a: 30 * (1 - math.exp(-a))
close(L(T) / (2 - r), 10, "B4 m0"); close(10 * math.exp(-T / 2) + L(T / 2), 30 - 20 / math.sqrt(2), "B4 mid")
close(10 * .5 + L(T), 20, "B4 pre")
# C1：Uの定常分布で直接
a_, dlt, Om = 1.3, .6, 7
N = 80
pU = poisson_pmf(Om, N)
Q = np.zeros((N, N))
for n_ in range(N):
    if n_ + 1 < N:
        Q[n_, n_ + 1] = a_ * Om
    if n_:
        Q[n_, n_ - 1] = a_ * n_
    Q[n_, n_] = -Q[n_].sum()
fU = (np.arange(N) - Om) ** 2.
g = fU - (pU * fU).sum()
# Var Λ = δ∫e^{-δτ}C(τ)dτ = δ <g, (δ-Q)^{-1} g>_π
val = dlt * (pU * g) @ linalg.solve(dlt * np.eye(N) - Q, g)
close(val, 2 * Om**2 * dlt / (dlt + 2 * a_) + Om * dlt / (dlt + a_), "C1 var", 1e-7)
tau = .4
C2 = (np.arange(N) - Om) ** 2. - np.arange(N)
ok(np.allclose((linalg.expm(Q * tau) @ C2)[:25], math.exp(-2 * a_ * tau) * C2[:25], rtol=1e-7, atol=1e-6), "C2 eigen")
# C2（齢の混合と捕捉）
k, T, q = 8., 3., .35
dens = lambda a: 2 * math.log(2) / T * 2 ** (-a / T)
lam = lambda a: q * k * (T + a)
m1 = integrate.quad(lambda a: dens(a) * lam(a), 0, T)[0]
m2 = integrate.quad(lambda a: dens(a) * (lam(a) + lam(a) ** 2), 0, T)[0]
close(m1, q * k * T / math.log(2), "C2 mean")
ff = (m2 - m1**2) / m1
close(ff, 1 + q * k * T * (1 / math.log(2) - 2 * math.log(2)), "C2 FF")
close(1 / math.log(2) - 2 * math.log(2), .0564, "0.0564", 2e-3)
ok(round(1 / .6931 - 2 * .6931, 4) == .0566, "0.0566 with table value")
ok(round(2 - 4 * .6931**2, 4) == .0784 and round(1 + 7.84 / 13.86, 2) == 1.57, "conc with table value")

# 追加した本文の表と例
for c_, tot, ig, eg in [(.1, 1.109, .283, .826), (1, .700, .450, .250), (10, .291, .283, .008)]:
    e_h = 1 / (c_ + 1); e_g = 1 / (c_ + 1) ** 2
    ok(abs(.2 + e_h - tot) < 6e-4 and abs(e_g - eg) < 6e-4 and abs(.2 + e_h - e_g - ig) < 6e-4, f"table c={c_}")
x1 = np.array([12, 30, 9, 25, 14]); x2 = np.array([14, 27, 10, 31, 13])
close(np.cov(x1, x2)[0, 1], 78.75, "data C"); close(((x1 - x2) ** 2).mean() / 2, 5.1, "data D")
close(x1.mean() * x2.mean(), 342, "data m")
# 消費する反例：打ち切りQ行列で定常分布を解き、独立ポアソンの積になることを確かめる
k1, k2, k3, N = 2., 1., .5, 22
idx = lambda u, v: u * N + v
Q = np.zeros((N * N, N * N))
for u in range(N):
    for v in range(N):
        for du, dv, rate in [(1, 0, k1), (-1, 1, k2 * u), (0, -1, k3 * v)]:
            a2, b2 = u + du, v + dv
            if rate > 0 and 0 <= a2 < N and 0 <= b2 < N:
                Q[idx(u, v), idx(a2, b2)] += rate
                Q[idx(u, v), idx(u, v)] -= rate
A = Q.T.copy(); A[-1] = 1
b = np.zeros(N * N); b[-1] = 1
pi = linalg.solve(A, b).reshape(N, N)
ok(np.abs(pi - np.outer(poisson_pmf(k1 / k2, N), poisson_pmf(k1 / k3, N))).max() < 1e-7, "consume product form")
# LNAとの比較の表
for Om, ex, ln in [(2, .1061, .3333), (10, .0450, .0667), (50, .01216, .01333), (200, .00326, .00333)]:
    M = int(Om + 12 * Om**.5 + 30)
    Q = np.zeros((M, M))
    for k in range(M):
        if k + 1 < M:
            Q[k, k + 1] = Om
        if k:
            Q[k, k - 1] = k
        Q[k, k] = -Q[k].sum()
    pu = poisson_pmf(Om, M); pu /= pu.sum()
    z = np.arange(M) / Om; f = Om * z**4 / (1 + z**4); mf = pu @ f; g = f - mf
    val = .2 * (pu * g) @ linalg.solve(.2 * np.eye(M) - Q, g) / mf**2
    ok(abs(val / ex - 1) < 2e-3 and abs(4 * .2 / 1.2 / Om / ln - 1) < 2e-3, f"LNA table {Om}: {val}")
for nh, vals in [(2, [.544, .507, .501]), (8, [.385, .249, .209])]:
    for Om, val in zip([2, 10, 50], vals):
        pp = [1.]
        for k in range(int(6 * Om + 40)):
            pp.append(pp[-1] * Om * 2 / (1 + (k / Om) ** nh) / (k + 1))
        pp = np.array(pp) / sum(pp)
        m, v, _ = moments(pp)
        ok(abs(v / m - val) < 6e-4, f"auto table {nh} {Om}: {v / m}")
for k, val in [(1, 58), (3, 26.5), (6, 17.3125)]:
    close(100 / 2**k + (1 - 2.0**-k) * 16, val, "memory")
for d_, lo, hi in [(pA, .105, .035), (pB, .100, .040)]:
    ok(abs(d_[:51].sum() - lo) < 6e-4 and abs(d_[111:].sum() - hi) < 6e-4, "tails")
close(2 * 18.5 * 4**3, 2368, "gamma third")

# 寿命の例と濃度の例
r_ = .25; dT = math.log(4)
LT = (1 - r_) / dT
close(LT / (2 - r_), 3 / (7 * math.log(4)), "lifetime m0"); close(round(LT / (2 - r_), 3), .309, "m0 value")
close(r_ * LT / (2 - r_) + LT, 2 * LT / (2 - r_), "double")
W1 = integrate.quad(lambda w: 2 / w**2 * w, 1, 2)[0]; Wm = integrate.quad(lambda w: 2 / w**3, 1, 2)[0]
close(W1, 2 * math.log(2), "EW"); close(Wm, .75, "E1/W")
vW = 2 - 4 * math.log(2) ** 2
close(round(1 + 100 * vW / (10 * W1), 2), 1.56, "FF number")

# 直線的な体積成長
m0l = 1.5
for a, val in [(0, 1.5), (.5, 17 / 12), (1, 1.5)]:
    close((m0l + a + a * a / 2) / (1 + a), val, "linear growth")
close((m0l + 1.5) / 2, m0l, "linear periodic")

# 同じ切り替えを共有する2つのレポーター：(g,N1,N2) の定常分布を打ち切って解く
kon, koff, rho, N = .5, .7, 3., 16
idx = lambda g, a, b: (g * N + a) * N + b
Q = sparse.lil_matrix((2 * N * N, 2 * N * N))
for g_ in range(2):
    for a in range(N):
        for b_ in range(N):
            s = idx(g_, a, b_)
            to = [(idx(1 - g_, a, b_), koff if g_ else kon)]
            if g_ and a + 1 < N:
                to.append((idx(g_, a + 1, b_), rho))
            if g_ and b_ + 1 < N:
                to.append((idx(g_, a, b_ + 1), rho))
            if a:
                to.append((idx(g_, a - 1, b_), float(a)))
            if b_:
                to.append((idx(g_, a, b_ - 1), float(b_)))
            for t, rate in to:
                Q[s, t] += rate
                Q[s, s] -= rate
A = Q.T.tolil(); A[-1, :] = 1
b = np.zeros(2 * N * N); b[-1] = 1
pi = spsolve(A.tocsr(), b).reshape(2, N, N).sum(0)
m1, m2, cov, _ = pair_stats(pi)
c, p = kon + koff, kon / (kon + koff)
close(cov / (m1 * m2), (1 - p) / (p * (c + 1)), "shared switch reporters", 1e-6)
# 反例 Q=1, δ=0：各点の確率が 0 に近づく
ok(all(stats.poisson.cdf(20, n_ * 2.) < 1e-6 for n_ in (50, 100)), "no limit when Q=1")

print(f"all {n_checks} checks passed")
