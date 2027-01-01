"""MB3 第8章の本文・解答の数値と恒等式の検算（不一致なら非0で終わる）。

本文の式を写すだけにせず、総当たり（切り詰めた和）、行列の固有値、差分法、
線形計画の総当たりなど、別の方法で同じ値が出ることを確かめる。
"""
import itertools
import math
import sys

import numpy as np

FAIL = []


def check(name, cond):
    if not cond:
        FAIL.append(name)
        print("FAIL", name)


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1.0, abs(b))


def pois(k, mu):
    return math.exp(k * math.log(mu) - mu - math.lgamma(k + 1)) if mu > 0 else float(k == 0)


def binom(k, n, q):
    return math.comb(n, k) * q ** k * (1 - q) ** (n - k)


# 1. ポアソン混合の薄化（総当たり） ----------------------------------------
def thinned(lams, probs, q, K=80):
    out = np.zeros(K)
    for lam, p in zip(lams, probs):
        for n in range(K):
            pn = p * pois(n, lam)
            for y in range(n + 1):
                out[y] += pn * binom(y, n, q)
    return out


a = thinned([2, 9], [0.4, 0.6], 0.25)
b = np.array([0.4 * pois(y, 0.5) + 0.6 * pois(y, 2.25) for y in range(80)])
check("mix thinning", np.max(np.abs(a - b)) < 1e-12)
# 系: (q, Lambda) と (q', Lambda') で同じ
c = thinned([2 * 0.25 / 0.5, 9 * 0.25 / 0.5], [0.4, 0.6], 0.5)
check("q non-identifiable", np.max(np.abs(a - c)) < 1e-12)

# 例題 reidai:08-nb : NB
M = [math.comb(y + 1, y) * (2 / 3) ** 2 * (1 / 3) ** y for y in range(60)]
m1 = sum(y * p for y, p in enumerate(M))
m2 = sum(y * y * p for y, p in enumerate(M))
check("nb mean var p0", close(m1, 1) and close(m2 - m1 ** 2, 1.5) and close(M[0], 4 / 9))
# ガンマ混合の数値積分
x = np.linspace(0, 40, 400001)
dens = 4 * x * np.exp(-2 * x)
for y in range(5):
    v = np.trapz(dens * np.exp(-x) * x ** y / math.factorial(y), x)
    check(f"gamma mix {y}", abs(v - M[y]) < 1e-7)


# 2. 分散の分解（総当たり） ------------------------------------------------
def joint_moments(q_vals, q_probs, mu1, mu2, K):
    EY = np.zeros(2)
    EYY = np.zeros((2, 2))
    for q, pq in zip(q_vals, q_probs):
        m = []
        for mu in (mu1, mu2):
            dist = np.zeros(K)
            for n in range(K):
                pn = pois(n, mu)
                for y in range(n + 1):
                    dist[y] += pn * binom(y, n, q)
            ys = np.arange(K)
            m.append(((ys * dist).sum(), (ys ** 2 * dist).sum()))
        EY += pq * np.array([m[0][0], m[1][0]])
        EYY += pq * np.array([[m[0][1], m[0][0] * m[1][0]], [m[0][0] * m[1][0], m[1][1]]])
    return EY, EYY - np.outer(EY, EY)


EY, C = joint_moments([0.05, 0.15], [0.5, 0.5], 20, 40, 110)
check("cov ex", np.allclose(C, [[3, 2], [2, 8]], atol=1e-8))
check("corr ex", close(C[0, 1] / math.sqrt(C[0, 0] * C[1, 1]), 2 / math.sqrt(24), 1e-8))
# 反例 q が N に依存
EYq = 0.5 * 1 * 1 + 0.5 * 3 * (1 / 3)
check("cex qdep", close(EYq, 1) and close((1 + 1 / 3) / 2 * 2, 4 / 3))

# 3. 対数変換 -------------------------------------------------------------
A, B = 0.5, 0.05
xs = np.linspace(1e-4, 60, 600001)
pz = xs ** (A - 1) * np.exp(-B * xs) * (1 + xs)
sg = np.sign(np.diff(pz))
turn = xs[1:-1][sg[1:] != sg[:-1]]
check("B2 extrema", len(turn) == 2 and abs(turn[0] - (9 - math.sqrt(41)) / 2) < 1e-3
      and abs(turn[1] - (9 + math.sqrt(41)) / 2) < 1e-3)
check("B2 px decreasing", np.all(np.diff(xs ** (A - 1) * np.exp(-B * xs)) < 0))
# A=1 の場合: B<1 なら p_Z だけに内部の極大、B>=1 ならどちらにもない
zz = np.linspace(0, 6, 600001)
for B1, has in ((0.5, True), (1.0, False), (2.0, False)):
    pz1 = B1 * np.exp(-B1 * np.expm1(zz)) * np.exp(zz)
    i = int(np.argmax(pz1))
    check(f"A=1 B={B1}", (abs(zz[i] + math.log(B1)) < 1e-4) if has else i == 0)
# A>1: p_Z の内部の極値は極大1つ
for A1, B1 in ((2.0, 0.3), (1.5, 4.0)):
    x1 = np.linspace(1e-4, 60, 600001)
    sg1 = np.sign(np.diff((A1 - 1) * np.log(x1) - B1 * x1 + np.log1p(x1)))
    check("A>1 one peak", int(np.sum(sg1[1:] != sg1[:-1])) == 1 and sg1[0] > 0 > sg1[-1])
# 対数の平均の順序
check("order", 0.5 * math.log(21) < math.log(9) and 10 > 8)
check("order val", abs(0.5 * 3.0445 - 1.522) < 1e-3)
# 相関の符号
Y = np.array([[0, 0], [3, 30], [30, 4]], float)
c1 = np.cov(Y.T, bias=True)[0, 1]
L = np.log1p(Y)
c2 = np.cov(L.T, bias=True)[0, 1]
check("corr sign", close(c1, -164 / 3) and abs(c2 - 0.728) < 2e-3)


# ポアソンの log(1+Y) の分散
def vlog(mu):
    K = int(mu + 12 * math.sqrt(mu) + 30)
    p = np.array([pois(k, mu) for k in range(K)])
    l = np.log1p(np.arange(K))
    return float((p * l ** 2).sum() - (p * l).sum() ** 2)


v = [vlog(m) for m in (1e-4, 1.0, 1e3)]
check("vlog nonmonotone", v[0] < v[1] and v[2] < v[1] and v[0] < 1e-3 and v[2] < 2e-3)

# 4. 構成比 ---------------------------------------------------------------
lam = [1.0, 2.0, 3.0]
t = 4
tot = 0.0
for y in itertools.product(range(t + 1), repeat=3):
    if sum(y) != t:
        continue
    joint = np.prod([pois(y[i], lam[i]) for i in range(3)])
    mult = math.factorial(t) / np.prod([math.factorial(k) for k in y]) * np.prod(
        [(lam[i] / 6) ** y[i] for i in range(3)])
    check("multinomial", close(joint / pois(t, 6.0), mult))
# 交換可能な G 個の相関（総当たり: 値 1,2,5 の iid）
for G in (2, 3, 4):
    R = []
    for y in itertools.product([1, 2, 5], repeat=G):
        R.append(np.array(y, float) / sum(y))
    R = np.array(R)
    cm = np.cov(R.T, bias=True)
    check(f"closure G={G}", close(cm[0, 1] / cm[0, 0], -1 / (G - 1)))
check("A2", np.allclose(np.array([25, 10, 35]) * 100 / 70, [250 / 7, 100 / 7, 50]))


# 5. 定常密度・増殖（差分法） ------------------------------------------------
def phi(x):
    return np.exp(-x ** 2 / 2) / math.sqrt(2 * math.pi)


x = np.linspace(-6, 6, 24001)
h = x[1] - x[0]


def Lstar(b, p):
    return -np.gradient(b * p, h) + np.gradient(np.gradient(p, h), h)  # eps=2, a=1


p = phi(x)
inner = slice(10, -10)
for kappa in (0.7, -1.8):
    g0 = 0.3
    res = Lstar(-x - kappa, p) + (g0 + kappa * x - g0) * p
    check("growth linear", np.max(np.abs(res[inner])) < 1e-6)
    res = Lstar(-(1 + kappa) * x, p) + kappa * (x ** 2 - 1) * p
    check("growth B3", np.max(np.abs(res[inner])) < 1e-5)
# C1(3): b = -x + C/p は定常の式を満たす
res = Lstar(-x + 0.05 / np.maximum(p, 1e-300), p)
mid = np.abs(x) < 3
check("C1 flux", np.max(np.abs(res[mid])) < 1e-5)


# 6. 同じ定常分布をもつ族（線形の系はリアプノフ方程式を別の方法で解く） -------------
def lyap(Amat, Q):
    n = Amat.shape[0]
    K = np.kron(Amat, np.eye(n)) + np.kron(np.eye(n), Amat)
    return np.linalg.solve(K, -Q.reshape(-1)).reshape(n, n)


Gm = np.array([[0, -1], [1, 0]], float)
for om in (-2.0, 0.0, 1.0, 3.0):
    S = lyap(-np.eye(2) + om * Gm, 2 * np.eye(2))
    check("rot stationary", np.allclose(S, np.eye(2)))


# 7. RNA velocity（常微分方程式の数値解と比較） ------------------------------------
def rk4(al, be, ga, u, s, T, n=4000):
    dt = T / n
    y = np.array([u, s], float)

    def f(t, y):
        return np.array([al(t) - be * y[0], be * y[0] - ga * y[1]])

    for i in range(n):
        t = i * dt
        k1 = f(t, y)
        k2 = f(t + dt / 2, y + dt / 2 * k1)
        k3 = f(t + dt / 2, y + dt / 2 * k2)
        k4 = f(t + dt, y + dt * k3)
        y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return y


for be, ga in ((1.0, 0.5), (0.7, 0.7), (0.3, 2.0)):
    al, u0, s0, T = 1.3, 0.4, 2.0, 2.3
    v0, w0 = u0 - al / be, s0 - al / ga
    u = al / be + v0 * math.exp(-be * T)
    if be != ga:
        s = al / ga + w0 * math.exp(-ga * T) + be * v0 / (ga - be) * (math.exp(-be * T) - math.exp(-ga * T))
    else:
        s = al / ga + (w0 + be * v0 * T) * math.exp(-be * T)
    num = rk4(lambda t: al, be, ga, u0, s0, T)
    check("velocity solution", np.allclose(num, [u, s], atol=1e-8))
    # 誘導: u/s は狭義に減少
    ts = np.linspace(0.05, 8, 80)
    rat = []
    for t in ts:
        y = rk4(lambda _: 1.0, be, ga, 0, 0, t, 800)
        rat.append(y[0] / y[1])
    check("ratio decreasing", np.all(np.diff(rat) < 0) and rat[-1] > ga / be)
# 例題 reidai:08-induce
pts = [rk4(lambda _: 1.0, 1, 1, 0, 0, t) for t in (1.0, 2.0)]
rho = sum(u * s for u, s in pts) / sum(s * s for u, s in pts)
u2, s2 = pts[1]
check("induce", abs(rho - 1.610) < 2e-3 and abs((u2 - rho * s2) + 0.092) < 2e-3 and abs(u2 - s2 - 0.271) < 1e-3)
# B4: パルス
T = 1.7
ts = np.linspace(T, T + 3, 601)
ss = [rk4(lambda t: 1.0 if t < T else 0.0, 1, 1, 0, 0, T, 1700)]
uT, sT = ss[0]
tau = ts - T
s_after = (sT + uT * tau) * np.exp(-tau)
check("B4 max", abs(tau[np.argmax(s_after)] - T / (math.exp(T) - 1)) < 6e-3)
# パルスの道は (u,s) を2回通らない: 同じ u で比べて 切り替え前の s/u < 切り替え後の s/u
t_on = np.linspace(0.01, T - 1e-6, 2000)
u_on = 1 - np.exp(-t_on)
ratio_on = (u_on - t_on * np.exp(-t_on)) / u_on
uTe, sTe = 1 - math.exp(-T), 1 - math.exp(-T) - T * math.exp(-T)  # 時刻 T の厳密な値
ratio_off = sTe / uTe + np.log(uTe / u_on)  # u = uT e^{-tau}
check("pulse no revisit", np.all(ratio_on < ratio_off))
# 2つの集団
rho2 = (1 * 1 + 3 * 1) / 2
check("two pops", rho2 == 2 and 1.2 - rho2 < 0 < 1.2 - 1 and 2.5 - rho2 > 0 > 2.5 - 3)


# 8. 最適輸送（順列の総当たり） ----------------------------------------------
def best(xs, ys, cost):
    vals = [(sum(cost(x, ys[i]) for x, i in zip(xs, perm)) / len(xs), perm)
            for perm in itertools.permutations(range(len(ys)))]
    return min(vals), max(vals)


lo, hi = best([0, 1, 2], [1, 3, 5], lambda x, y: (y - x) ** 2)
check("A4", close(lo[0], 14 / 3) and close(hi[0], 10))
rng = np.random.default_rng(1)
for _ in range(30):
    xs = np.sort(rng.normal(size=6))
    ys = np.sort(rng.normal(size=6))
    lo, _hi = best(list(xs), list(ys), lambda x, y: (y - x) ** 2)
    check("monotone optimal", lo[1] == tuple(range(6)))
lo, hi = best([0, 1], [1, 2], lambda x, y: abs(y - x))
check("abs tie", close(lo[0], 1) and close(hi[0], 1))
# B5: 正則化（格子の総当たり）
for eta0 in (0.2, 1.0, 5.0):
    th = np.linspace(1e-6, 0.5 - 1e-6, 500001)
    obj = 1 - 2 * th + eta0 * (2 * th * np.log(4 * th) + (1 - 2 * th) * np.log(2 - 4 * th))
    t0 = th[np.argmin(obj)]
    f = math.exp(1 / eta0) / (2 * (1 + math.exp(1 / eta0)))
    check("B5", abs(t0 - f) < 1e-5)
check("B5 value", abs(2.7183 / (2 * 3.7183) - 0.3655) < 1e-4)
# C2: 一様分布の格子版（順列の端）
n = 2000
u = (np.arange(n) + 0.5) / n
check("C2 range", abs(np.mean((1 - u - u) ** 2) - 1 / 3) < 1e-6)
m = 400
g_ = (np.arange(m) + 0.5) / m
cost = (g_[:, None] - g_[None, :]) ** 2
for th_ in (0.0, 0.25, 0.5, 0.8, 1.0):
    J_ = th_ * np.eye(m) / m + (1 - th_) * np.eye(m)[::-1] / m
    check("C2 mixture", np.allclose(J_.sum(0), 1 / m) and np.allclose(J_.sum(1), 1 / m)
          and abs((J_ * cost).sum() - (1 - th_) / 3) < 1e-5)
check("C2 indep", abs(np.mean((u[:, None] - u[None, :]) ** 2) - 1 / 6) < 1e-6)

# 正則化した費用の恒等式（離散版: 参照 mu(x)k(x,y)） ---------------------------------
mu = np.array([0.3, 0.7])
nu = np.array([0.6, 0.4])
X = np.array([0.0, 1.0])
Yv = np.array([0.5, 2.0])
k = np.exp(-(X[:, None] - Yv[None, :]) ** 2 / (2 * 0.4))
diffs = []
for th in (0.05, 0.1, 0.2, 0.28):
    pi = np.array([[th, mu[0] - th], [nu[0] - th, nu[1] - mu[0] + th]])
    lhs = (pi * np.log(pi / (mu[:, None] * k))).sum()
    rhs = ((pi * (X[:, None] - Yv[None, :]) ** 2 / 2).sum()
           + 0.4 * (pi * np.log(pi / np.outer(mu, nu))).sum()) / 0.4
    diffs.append(lhs - rhs)
check("entropic identity", np.ptp(diffs) < 1e-12)


# 9. 拡散写像: 円周上の行列を作り、作用素の差分と固有値の両方で確かめる ------------------------
def dm_matrix(N, eta, theta):
    g = np.arange(N) / N
    d = g[:, None] - g[None, :]
    ker = sum(np.exp(-(d + m) ** 2 / (2 * eta)) for m in (-1, 0, 1))
    r = np.exp(0.6 * np.cos(2 * math.pi * g))
    q = ker @ r
    K = ker / np.outer(q ** theta, q ** theta) * r[None, :]
    return g, r, K / K.sum(1, keepdims=True)


for theta in (0.0, 0.5, 1.0):
    errs = []
    for eta in (2e-3, 1e-3):
        g, r, P = dm_matrix(800, eta, theta)
        w = 2 * math.pi
        f = np.sin(w * g) + 0.3 * np.cos(2 * w * g)
        df = w * np.cos(w * g) - 0.6 * w * np.sin(2 * w * g)
        d2f = -w ** 2 * np.sin(w * g) - 1.2 * w ** 2 * np.cos(2 * w * g)
        dlr = -0.6 * w * np.sin(w * g)
        lim = 0.5 * d2f + (1 - theta) * dlr * df
        errs.append(np.max(np.abs((P @ f - f) / eta - lim)))
    check(f"dmap theta={theta}", errs[1] < 0.6 * errs[0] and errs[1] < 0.05 * np.max(np.abs(lim)))
    # 固有値: (P-I)/eta の第2固有値と、差分で離散化した生成作用素の固有値
    ev = np.sort(np.linalg.eigvals(P).real)[::-1]
    lam_dm = (ev[1] - 1) / 1e-3
    N = 800
    hh = 1 / N
    b = (1 - theta) * (-0.6 * 2 * math.pi * np.sin(2 * math.pi * g))
    Lm = np.zeros((N, N))
    for i in range(N):
        Lm[i, i] = -1 / hh ** 2
        Lm[i, (i + 1) % N] = 0.5 / hh ** 2 + b[i] / (2 * hh)
        Lm[i, (i - 1) % N] = 0.5 / hh ** 2 - b[i] / (2 * hh)
    lam_fd = np.sort(np.linalg.eigvals(Lm).real)[::-1][1]
    check(f"dmap eig theta={theta}", abs(lam_dm - lam_fd) < 0.05 * abs(lam_fd))
# 境界
for eta in (1e-3, 1e-5):
    z = np.linspace(0, 1, 2000001)
    wz = np.exp(-z ** 2 / (2 * eta))
    check("boundary", abs(np.trapz(z * wz, z) / np.trapz(wz, z) / math.sqrt(2 * eta / math.pi) - 1) < 1e-4)

# 10. 演習 A1, A3 と付表の値
p0 = 0.5 * (math.exp(-0.3) + math.exp(-2.7))
check("A1", abs(p0 - 0.4040) < 2e-4 and close(0.3 * 5, 1.5) and close(1.5 + 0.09 * 16, 2.94))
check("A3", close(1 - 0.25 * 6, -0.5))
check("table exp", abs(0.1353 * 0.4966 - 0.0672) < 1e-4)
# 数値実験の理論値
h_, om = 0.01, 1.0
M = (1 - h_) * np.eye(2) + h_ * om * Gm
S = np.eye(2)
for _ in range(5000):
    S = M @ S @ M.T + 2 * h_ * np.eye(2)
Cm = np.linalg.matrix_power(M, 50) @ S
check("EM D", abs((Cm[1, 0] - Cm[0, 1]) - 0.59287) < 2e-5)
check("cont D", abs(2 * math.exp(-0.5) * math.sin(0.5) - 0.5816) < 1e-4)

# 追加の例: 積率の例題、全か無かの薄化、log(c+y)、正規どうしの正則化
nbq = [math.comb(y, y) * (1 / 3) * (2 / 3) ** y for y in range(200)]  # NB(1, 2)
m1 = sum(y * p for y, p in enumerate(nbq))
m2 = sum(y * y * p for y, p in enumerate(nbq))
check("moment reidai", close(m1, 2) and close(m2 - m1 ** 2, 6))
mu_, q_ = 3.0, 0.4
allnone = [q_ * pois(n, mu_) + (1 - q_) * (n == 0) for n in range(80)]
m1 = sum(y * p for y, p in enumerate(allnone))
m2 = sum(y * y * p for y, p in enumerate(allnone))
check("all or none", close(m1, q_ * mu_) and close(m2 - m1 ** 2, q_ * mu_ + q_ * (1 - q_) * mu_ ** 2))
for c, bigger_B in ((1.0, True), (10.0, True), (30.0, False)):
    check("log c", (math.log(c + 8) > 0.5 * (math.log(c) + math.log(c + 20))) == bigger_B)
for kap in (0.1, 1.0, 4.0):
    rr = np.linspace(-0.999999, 0.999999, 2000001)
    f = 1 - rr - kap / 2 * np.log(1 - rr ** 2)
    check("gauss entropic rho", abs(rr[np.argmin(f)] - (math.sqrt(kap ** 2 + 4) - kap) / 2) < 1e-5)
# 正規分布の周辺を離散化した正則化輸送（シンクホーン法）で同じ相関が出るか
g = np.linspace(-6, 6, 601)
w = np.exp(-g ** 2 / 2)
w /= w.sum()
kap = 0.5
K = np.exp(-(g[:, None] - g[None, :]) ** 2 / (2 * kap))
u_ = np.ones_like(g)
for _ in range(3000):
    v_ = w / (K.T @ u_)
    u_ = w / (K @ v_)
P = u_[:, None] * K * v_[None, :]
check("sinkhorn rho", abs(g @ P @ g - (math.sqrt(kap ** 2 + 4) - kap) / 2) < 1e-4)
h_ = 0.05
check("rho expansion", abs((math.sqrt(h_ ** 2 + 1) - h_) - math.exp(-h_)) < h_ ** 3 / 5)
x123 = [1 - math.exp(-t_) for t_ in (1, 2, 3)]
check("speed rei pos", all(abs(a_ - b_) < 5e-4 for a_, b_ in zip(x123, (0.632, 0.865, 0.950))))
check("speed rei", abs((x123[1] - x123[0]) - 0.233) < 5e-4 and abs((x123[2] - x123[1]) - 0.086) < 5e-4)

# 混ぜた分子（m=100）の例: ex:08-cov の量が戻るか
qs, pr, m_ = (0.05, 0.15), 0.5, 100
ES = sum(pr * m_ * q for q in qs)
ES2 = sum(pr * (m_ * q * (1 - q) + (m_ * q) ** 2 - m_ * q) for q in qs)
Eq_, Eq2_ = ES / m_, ES2 / (m_ * (m_ - 1))
Vq_ = Eq2_ - Eq_ ** 2
check("spike moments", close(Eq_, 0.1) and close(Eq2_, 0.0125) and close(ES2, 123.75))
EN1, EN2 = 2 / Eq_, 4 / Eq_
check("spike recover", close((2 - Vq_ * EN1 * EN2) / Eq2_, 0.0) and close((3 - (Eq_ - Eq2_) * EN1 - Vq_ * EN1 ** 2) / Eq2_, 20.0)
      and close((8 - (Eq_ - Eq2_) * EN2 - Vq_ * EN2 ** 2) / Eq2_, 40.0))
# 増殖を移動と読み違える例: 分位点の結合
u = (np.arange(600000) + 0.5) / 600000
X0 = (u > 0.5).astype(int)
Y0 = (u > 2 / 3).astype(int)
check("ot growth", close(np.mean((X0 == 1) & (Y0 == 0)), 1 / 6) and close(np.mean((X0 == 1) & (Y0 == 1)), 1 / 3))
# 速さと齢の分布: 一定の速さ v と齢の密度 v p(v a) が同じ分布を与える
T_ = 3.0
vc = (1 - math.exp(-T_)) / T_
a = np.linspace(0, T_, 200001)
fa = vc / (T_ * (1 - vc * a))
check("age free", abs(np.sum((fa[1:] + fa[:-1]) / 2) * (a[1] - a[0]) - 1) < 1e-6)

# 細胞周期の混合の例
pc, mu_c, qc = 0.5, 30.0, 0.1
EL = (1 - pc) * mu_c + pc * 2 * mu_c
VL = (1 - pc) * mu_c ** 2 + pc * 4 * mu_c ** 2 - EL ** 2
check("cell cycle fano", close(1 + qc * VL / EL, 1.5) and close(VL, pc * (1 - pc) * mu_c ** 2))

# enshu:08-D2 の解答: 円周の上の L f = (w f')'/(2w), w = r^{2(1-theta)} の最初の固有値の組
def circle_eigs(logr, theta, N=40, M=1024):
    x = np.arange(M) / M
    E = np.exp(2j * np.pi * np.outer(x, np.arange(-N, N + 1)))
    w = np.exp(2 * (1 - theta) * logr(2 * np.pi * x))
    B = (E.conj().T * w) @ E / M
    D = E * (2j * np.pi * np.arange(-N, N + 1))
    A = 0.5 * (D.conj().T * w) @ D / M
    Li = np.linalg.inv(np.linalg.cholesky((B + B.conj().T) / 2))
    return np.linalg.eigvalsh(Li @ A @ Li.conj().T)


for th_ in (0.0, 0.5):
    e1 = circle_eigs(lambda p: 0.6 * np.cos(p), th_)
    e2 = circle_eigs(lambda p: 0.6 * np.cos(p) + 0.4 * np.cos(2 * p), th_)
    check("circle pair stays double", abs(e1[2] - e1[1]) < 1e-8)
    check("circle pair splits", e2[2] - e2[1] > 1)

print("FAILED" if FAIL else "ALL OK", len(FAIL))
sys.exit(1 if FAIL else 0)
