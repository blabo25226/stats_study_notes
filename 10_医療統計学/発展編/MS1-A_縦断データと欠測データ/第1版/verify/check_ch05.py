"""MS1-A 第5章の数値・反例・恒等式の検算。本文の式を写すだけでなく、数値最適化・数値積分・
全列挙・行列計算など別の方法でも同じ値になることを assert で確かめる。不一致なら非0で終了する。
"""
import itertools
import json
import math
import pathlib
import sys

import numpy as np
from scipy import integrate, optimize

N = 0


def chk(a, b, tol=1e-8, msg=""):
    global N
    N += 1
    if not np.allclose(a, b, rtol=0, atol=tol):
        print("NG", msg, a, b)
        sys.exit(1)


def phi(z):
    return math.exp(-z * z / 2) / math.sqrt(2 * math.pi)


# ---------- 例題5.1 ----------
pop = {(a, x): 10 - 2 * a + 10 * x for a in (0, 1) for x in (0, 1)}
pr = {(0, 0): .9, (0, 1): .9, (1, 0): .9, (1, 1): .5}
cc = {a: sum(.5 * pr[a, x] * pop[a, x] for x in (0, 1)) / sum(.5 * pr[a, x] for x in (0, 1)) for a in (0, 1)}
chk(cc[1], 8.1 / .7)
chk(round(cc[1] - cc[0], 2), -3.43)
chk(round((cc[1] - cc[0]) / -2, 1), 1.7)

# ---------- MNAR の反例（H1 だけ外す） ----------
a, b, c = 25, 45, 30


def ll_mnar(t):
    return a * math.log(.5 * t) + b * math.log(.9 * (1 - t)) + c * math.log(.1 + .4 * t)


r = optimize.minimize_scalar(lambda t: -ll_mnar(t), bounds=(1e-6, 1 - 1e-6), method="bounded", options={"xatol": 1e-10})
chk(r.x, .5, 1e-6)
chk(a / (a + b), 25 / 70)
chk(.1 + .4 * .5, 1 - .5 * .5 - .9 * .5)

# ---------- 母数が直積でない反例 ----------
K, cc_, s = 10, 6, 3
r = optimize.minimize_scalar(lambda t: -(cc_ * math.log(t) + (K - cc_) * math.log(1 - t) + s * math.log(t) + (cc_ - s) * math.log(1 - t)),
                             bounds=(1e-9, 1 - 1e-9), method="bounded", options={"xatol": 1e-12})
chk(r.x, 9 / 16, 1e-6)
chk(s / cc_, .5)


# ---------- MMRM の閉じた式と数値最適化 ----------
def closed(groups):
    """groups: [(y1 全員, y2 観測した人（先頭から）)]"""
    S11 = S12 = S22 = 0.
    S = 0.
    K = 0
    c = 0
    for y1, y2 in groups:
        y1, y2 = np.array(y1, float), np.array(y2, float)
        z = y1[:len(y2)]
        S11 += ((z - z.mean()) ** 2).sum()
        S12 += ((z - z.mean()) * (y2 - y2.mean())).sum()
        S22 += ((y2 - y2.mean()) ** 2).sum()
        S += ((y1 - y1.mean()) ** 2).sum()
        K += len(y1)
        c += len(y2)
    beta = S12 / S11
    mu2 = [np.mean(y2) + beta * (np.mean(y1) - np.mean(y1[:len(y2)])) for y1, y2 in groups]
    return dict(beta=beta, mu2=mu2, s11=S / K, tau2=(S22 - S12 ** 2 / S11) / c, S11=S11, S22=S22, c=c, K=K)


def neg_full(par, groups):
    """(mu1_a, mu2_a) と Cholesky で表した共分散の、観測データの2変量正規の負の対数尤度（因数分解を使わない）。"""
    G = len(groups)
    l11, l21, l22 = math.exp(par[2 * G]), par[2 * G + 1], math.exp(par[2 * G + 2])
    Sig = np.array([[l11 ** 2, l11 * l21], [l11 * l21, l21 ** 2 + l22 ** 2]])
    Si = np.linalg.inv(Sig)
    ld = math.log(np.linalg.det(Sig))
    v = 0.
    for g, (y1, y2) in enumerate(groups):
        m = par[2 * g:2 * g + 2]
        for i, u in enumerate(y1):
            if i < len(y2):
                d = np.array([u, y2[i]]) - m
                v += .5 * (ld + d @ Si @ d)
            else:
                v += .5 * (math.log(Sig[0, 0]) + (u - m[0]) ** 2 / Sig[0, 0])
    return v


def numeric(groups):
    G = len(groups)
    x0 = np.zeros(2 * G + 3)
    for g, (y1, y2) in enumerate(groups):
        x0[2 * g], x0[2 * g + 1] = np.mean(y1), np.mean(y2)
    r = optimize.minimize(neg_full, x0, args=(groups,), method="BFGS", options={"gtol": 1e-9, "maxiter": 2000})
    return r.x


g1 = [([1, 2, 3, 4, 5], [2, 3, 5])]
f = closed(g1)
chk(f["mu2"][0], 29 / 6)
chk(f["beta"], 1.5)
x = numeric(g1)
chk(x[1], 29 / 6, 1e-4)
chk(math.exp(2 * x[2]), f["s11"], 1e-3)
chk(x[3] ** 2 + math.exp(2 * x[4]), 41 / 9, 1e-3, "sigma22")
chk(f["tau2"], 1 / 18)
chk(f["tau2"] + f["beta"] ** 2 * f["s11"], 41 / 9)
chk(f["S22"] / f["c"] + f["beta"] ** 2 * (f["s11"] - f["S11"] / f["c"]), 41 / 9)
chk([1 / 3 + 1.5 * 4, 1 / 3 + 1.5 * 5], [19 / 3, 47 / 6])

g2 = [([1, 2, 3, 4, 5], [2, 3, 5]), ([2, 4, 3, 1], [5, 7, 6])]
f = closed(g2)
chk(f["beta"], 1.25)
chk(f["mu2"], [55 / 12, 43 / 8])
chk(f["mu2"][1] - f["mu2"][0], 19 / 24)
x = numeric(g2)
chk([x[1], x[3]], [55 / 12, 43 / 8], 1e-4)


# ---------- REML でも傾きと平均が同じ ----------
def neg_reml(par, groups):
    """Cholesky の共分散で、平均を積分した制限つき尤度（N(Xβ,V) の定義どおりに行列で計算）。"""
    l11, l21, l22 = math.exp(par[0]), par[1], math.exp(par[2])
    Sig = np.array([[l11 ** 2, l11 * l21], [l11 * l21, l21 ** 2 + l22 ** 2]])
    G = len(groups)
    Xs, ys, Vs = [], [], []
    for g, (y1, y2) in enumerate(groups):
        for i, u in enumerate(y1):
            m = 2 if i < len(y2) else 1
            X = np.zeros((m, 2 * G))
            X[:, 2 * g:2 * g + 2] = np.eye(2)[:m]
            Xs.append(X)
            ys.append(np.array([u, y2[i]][:m] if m == 2 else [u], float))
            Vs.append(Sig[:m, :m])
    H = sum(X.T @ np.linalg.inv(V) @ X for X, V in zip(Xs, Vs))
    bvec = sum(X.T @ np.linalg.solve(V, y) for X, V, y in zip(Xs, Vs, ys))
    mu = np.linalg.solve(H, bvec)
    q = sum((y - X @ mu) @ np.linalg.solve(V, y - X @ mu) for X, V, y in zip(Xs, Vs, ys))
    return .5 * (sum(math.log(np.linalg.det(V)) for V in Vs) + math.log(np.linalg.det(H)) + q), mu


x = optimize.minimize(lambda p: neg_reml(p, g2)[0], np.zeros(3), method="BFGS", options={"gtol": 1e-9}).x
mu = neg_reml(x, g2)[1]
chk([mu[1], mu[3]], [55 / 12, 43 / 8], 1e-4, "REML means")
chk(x[1] / math.exp(x[0]), 1.25, 1e-4, "REML slope")
ff = closed(g2)
S = ff["s11"] * ff["K"]
chk(math.exp(2 * x[0]), S / (ff["K"] - 2), 1e-3, "REML s11")
chk(math.exp(2 * x[2]), ff["tau2"] * ff["c"] / (ff["c"] - 2), 1e-3, "REML tau2")

# ---------- 固定した誤った共分散 ----------
y1, y2 = g1[0]
for bw in (0., .5, 2.):
    Sw = np.array([[1., bw], [bw, bw ** 2 + 1]])
    g = [([1, 2, 3, 4, 5], [2, 3, 5])]

    def f_(m):
        v = 0.
        for i, u in enumerate(y1):
            if i < 3:
                d = np.array([u, y2[i]]) - m
                v += d @ np.linalg.solve(Sw, d)
            else:
                v += (u - m[0]) ** 2
        return v

    x = optimize.minimize(f_, [0, 0], method="BFGS", options={"gtol": 1e-10}).x
    chk(x, [3., 10 / 3 + bw * (3 - 2)], 1e-5)


# ---------- 数値積分で積率（反例・漸近分散） ----------
def mom(pi, k):
    f = lambda y: y ** k * phi(y) * pi(y)
    return integrate.quad(f, -12, 0)[0] + integrate.quad(f, 0, 12)[0]


def moments(lo):
    pi = lambda y: 1. if y < 0 else lo
    p = mom(pi, 0)
    m1 = mom(pi, 1) / p
    m2 = mom(pi, 2) / p
    m3 = mom(pi, 3) / p
    return p, m1, m2, m3


p, m1, m2, m3 = moments(.2)
v = m2 - m1 ** 2
chk(p, .6)
chk(m1, -.8 * phi(0) / .6)
chk([round(m1, 3), round(m2, 6), round(m3, 3), round(v, 3)], [-.532, 1, -1.064, .717])
slope = (m3 - m1 * m2) / v
chk(round(slope, 3), -.742)
chk(round(m2 - slope * m1, 3), .605)
true_ = .64 + .36 * (1 + m1 ** 2 / v) / p
chk([round(true_, 3), round(.64 + .36 / p, 3), round(true_ / (.64 + .36 / p), 2)], [1.477, 1.240, 1.19])
chk(round(.8 * m1, 2), -.43)
chk(round(m1 ** 2 / v, 3), .395)

p, m1, m2, m3 = moments(.5)
v = m2 - m1 ** 2
true_ = .36 + .64 * (1 + m1 ** 2 / v) / p
chk([p, round(m1, 4), round(v, 4), round(true_, 3), round(.36 + .64 / p, 3)], [.75, -.2660, .9293, 1.278, 1.213])

# ---------- 観測情報量：対数尤度の数値 Hessian とデルタ法 ----------
rng = np.random.default_rng(5)
K = 60
y1 = rng.normal(size=K)
obs = (y1 < 0) | (rng.random(K) < .2)
y2 = .8 * y1 + .6 * rng.normal(size=K)


def nll(t):
    m1_, s11, al, be, t2 = t
    return (.5 * K * math.log(s11) + ((y1 - m1_) ** 2).sum() / (2 * s11)
            + .5 * obs.sum() * math.log(t2) + ((y2 - al - be * y1)[obs] ** 2).sum() / (2 * t2))


z = y1[obs]
w = y2[obs]
S11 = ((z - z.mean()) ** 2).sum()
be = ((z - z.mean()) * (w - w.mean())).sum() / S11
al = w.mean() - be * z.mean()
t2 = ((w - al - be * z) ** 2).mean()
s11 = ((y1 - y1.mean()) ** 2).mean()
th = np.array([y1.mean(), s11, al, be, t2])
h = 1e-4
H = np.array([[(nll(th + h * (np.eye(5)[i] + np.eye(5)[j])) - nll(th + h * (np.eye(5)[i] - np.eye(5)[j]))
                - nll(th - h * (np.eye(5)[i] - np.eye(5)[j])) + nll(th - h * (np.eye(5)[i] + np.eye(5)[j]))) / (4 * h * h)
               for j in range(5)] for i in range(5)])
grad = np.array([be, 0, 1, th[0], 0])
chk(grad @ np.linalg.solve(H, grad), be ** 2 * s11 / K + t2 * (1 / obs.sum() + (y1.mean() - z.mean()) ** 2 / S11), 1e-6, "obs info")

# ---------- EM（演習5.B2） ----------
y1, y2 = np.array([1, 2, 3, 4, 5.]), np.array([2, 3, 5.])
for with_var in (True, False):
    al, be, t2 = 0., 0., 1.
    for _ in range(2000):
        yt = np.r_[y2, al + be * y1[3:]]
        X = np.c_[np.ones(5), y1]
        al2, be2 = np.linalg.lstsq(X, yt, rcond=None)[0]
        res = ((yt - al2 - be2 * y1) ** 2).sum() + (2 * t2 if with_var else 0)
        al, be, t2 = al2, be2, res / 5
    rss = (1 / 18) * 3
    chk([al, be, t2], [1 / 3, 1.5, rss / 3 if with_var else rss / 5], 1e-8, "EM")

# ---------- 定理（有限回の代入）：ベータ・ベルヌーイを全列挙 ----------
a0, b0 = 2 + 2, 3 + 1  # 観測の下の事後 Beta(4,4)
M = 3                  # 欠けた数


def beta_fn(x, y):
    return math.exp(math.lgamma(x) + math.lgamma(y) - math.lgamma(x + y))


pred = [math.comb(M, k) * beta_fn(a0 + k, b0 + M - k) / beta_fn(a0, b0) for k in range(M + 1)]
pm = lambda k: (a0 + k) / (a0 + b0 + M)
pv = lambda k: (a0 + k) * (b0 + M - k) / ((a0 + b0 + M) ** 2 * (a0 + b0 + M + 1))
EQ = a0 / (a0 + b0)
EQ2 = a0 * (a0 + 1) / ((a0 + b0) * (a0 + b0 + 1))
Winf = sum(q * pv(k) for k, q in enumerate(pred))
Binf = sum(q * (pm(k) - EQ) ** 2 for k, q in enumerate(pred))
chk(Winf + Binf, EQ2 - EQ ** 2)
for m in (2, 3):
    mse = ET = 0.
    for ks in itertools.product(range(M + 1), repeat=m):
        pr_ = math.prod(pred[k] for k in ks)
        qs = np.array([pm(k) for k in ks])
        Qb = qs.mean()
        mse += pr_ * (EQ2 - 2 * EQ * Qb + Qb ** 2)
        ET += pr_ * (np.mean([pv(k) for k in ks]) + (1 + 1 / m) * qs.var(ddof=1))
    chk(mse, Winf + (1 + 1 / m) * Binf)
    chk(ET, Winf + (1 + 1 / m) * Binf)

# improper の例
K, c, s2 = 10, 4, 1.
chk((s2 / K + s2 * (K - c) / K ** 2) < s2 / c, True)
chk(s2 / K + s2 * (K - c) / (K * c), s2 / c)


# ---------- congeniality：行列で独立に計算 ----------
def mi_linear(w, obs, pool):
    """解析の推定値 w·y、代入は pool（群の番号）内で共通の平均の正規モデル（分散1、平坦事前）。
    戻り値：Var(Qhat_inf)（観測値の真の分散1）と B_inf。"""
    w = np.asarray(w, float)
    obs = np.asarray(obs, bool)
    pool = np.asarray(pool)
    coef = np.where(obs, w, 0.)
    A = np.zeros((0, len(w)))
    Binf = 0.
    cols = []
    for g in np.unique(pool):
        miss = (pool == g) & ~obs
        o = (pool == g) & obs
        wm = w[miss].sum()
        coef[o] += wm / o.sum()
        Binf += wm ** 2 / o.sum() + (w[miss] ** 2).sum()
    return coef @ coef, Binf


for K, p in ((8, .5), (20, .25), (40, .75)):
    c = int(p * K)
    # 型1：群を無視（両群を1つの pool）
    w = np.r_[-np.ones(K) / K, np.ones(K) / K]
    obs = np.r_[np.arange(K) < c, np.arange(K) < c]
    V, B = mi_linear(w, obs, np.zeros(2 * K))
    chk([V, 2 / K + B], [2 * p / K, 2 * (2 - p) / K])
    # 型2
    w = np.r_[np.ones(K) / K, np.zeros(K)]
    obs = np.r_[np.arange(K) < c, np.ones(K, bool)]
    V, B = mi_linear(w, obs, np.zeros(2 * K))
    chk([V, 1 / K + B], [1 / K, (3 - p) / (1 + p) / K])
    # 型3：参照群の pool で実薬の欠けを代入（参照群の平均の事後から引く）
    coef_ref = -1 / K + (K - c) / K / K          # 参照の各人
    coef_act = 1 / K                              # 実薬の観測した人
    V = c * coef_act ** 2 + K * coef_ref ** 2
    B = ((K - c) / K) ** 2 / K + (K - c) / K ** 2
    chk([V, 2 / K + B], [p * (1 + p) / K, (4 - 3 * p + p * p) / K])
    # C3：層2の大きさ kK
    for k in (.5, 2, 4):
        K2 = int(k * K)
        w = np.r_[np.ones(K) / K, np.zeros(K2)]
        obs = np.r_[np.arange(K) < c, np.ones(K2, bool)]
        V, B = mi_linear(w, obs, np.zeros(K + K2))
        kk = K2 / K
        chk([V, 1 / K + B], [(1 + p * kk) / (p + kk) / K, (1 + 2 * kk - p * kk) / (p + kk) / K])

# 小さすぎる反例
w = [.4, .4, .1, .1]
V, B = mi_linear(w, [1, 1, 0, 0], [0, 0, 0, 0])
chk([V, np.dot(w, w), B, np.dot(w, w) + B], [.5, .34, .04, .38])

# J2R の数値と information anchored の比較
chk([.5 * 1.5, 4 - 1.5 + .25], [.75, 2.75])
chk(round(2.75 / .75, 1), 3.7)
chk([(1 + .5) / .5, (1 + .25) / .25, 4 - .75 + .0625], [3, 5, 3.3125])
chk([.75 + .75 / 5, 2 + 1.2 * .75], [.9, 2.9])


# ---------- 完全ケースの反例（全列挙） ----------
def wls_slope(x, y, w):
    X = np.c_[np.ones(len(x)), x]
    W = np.diag(w)
    return np.linalg.solve(X.T @ W @ X, X.T @ W @ y)[1]


# 2値（H2だけ外す）
rows = []
for x_, py in ((0, .2), (1, .6)):
    for y_ in (0, 1):
        pr_y = py if y_ else 1 - py
        rows.append((x_, y_, .5 * pr_y * (.5 if y_ else .9)))
x_, y_, wt = map(np.array, zip(*rows))
sl = wls_slope(x_, y_, wt)
chk(round(sl, 3), .333)
p1 = {x: sum(wt[(x_ == x) & (y_ == 1)]) / sum(wt[x_ == x]) for x in (0, 1)}
chk([round(p1[0], 3), round(p1[1], 3)], [.122, .455])
chk((p1[1] / (1 - p1[1])) / (p1[0] / (1 - p1[0])), 6)
x3 = np.array([0., 1, 2])
chk(wls_slope(x3, x3 ** 2, [1, 1, 1]), 2)
chk(wls_slope(x3, x3 ** 2, [.9, .9, .3]), 7 / 4)

# ---------- 演習5.A2 ----------
q = np.array([1.2, 1.5, .9, 1.4, 1.0])
B = q.var(ddof=1)
T = .25 + 1.2 * B
nu = 4 * (1 + .25 / (1.2 * B)) ** 2
chk([q.mean(), B, T, round(nu, 1), round(math.sqrt(T), 4)], [1.2, .065, .328, 70.7, .5727])

# ---------- 演習5.C2 ----------
K, c, s = 10, 6, 3
ratio = lambda f: integrate.quad(lambda t: t * f(t), 0, 1)[0] / integrate.quad(f, 0, 1)[0]
chk(ratio(lambda t: t ** s * (1 - t) ** (c - s)), .5)
chk(ratio(lambda t: t ** c * (1 - t) ** (K - c) * t ** s * (1 - t) ** (c - s)), 5 / 9)

# ---------- 追加の例：2値の識別、群差の分散、3時点 ----------
chk([27 / 60, .4 * .2 + .6 * .7, .4 * (.75 * .2 + .25 * .4) + .6 * (.5 * .7 + .5 * .9)], [.45, .5, .58])
chk([.4 * .75 * .2 + .6 * .5 * .7, .4 * (.75 * .2 + .25) + .6 * (.5 * .7 + .5)], [.27, .67])

# 群差の分散：対数尤度の数値 Hessian と閉じた式
G2 = [([1, 2, 3, 4, 5], [2, 3, 5]), ([2, 4, 3, 1], [5, 7, 6])]
f = closed(G2)


def nll2(t):
    mu0, mu1, al0, al1, be, s11, t2 = t
    v = 0.
    for (y1, y2), mu, al in zip(G2, (mu0, mu1), (al0, al1)):
        y1, y2 = np.array(y1, float), np.array(y2, float)
        v += .5 * len(y1) * math.log(s11) + ((y1 - mu) ** 2).sum() / (2 * s11)
        v += .5 * len(y2) * math.log(t2) + ((y2 - al - be * y1[:len(y2)]) ** 2).sum() / (2 * t2)
    return v


al = [np.mean(y2) - f["beta"] * np.mean(y1[:len(y2)]) for y1, y2 in G2]
th = np.array([np.mean(G2[0][0]), np.mean(G2[1][0]), al[0], al[1], f["beta"], f["s11"], f["tau2"]])
E = np.eye(7)
h = 1e-4
H = np.array([[(nll2(th + h * (E[i] + E[j])) - nll2(th + h * (E[i] - E[j])) - nll2(th - h * (E[i] - E[j]))
                + nll2(th - h * (E[i] + E[j]))) / (4 * h * h) for j in range(7)] for i in range(7)])
grad = np.array([-th[4], th[4], -1, 1, th[1] - th[0], 0, 0])
D = [np.mean(y1) - np.mean(y1[:len(y2)]) for y1, y2 in G2]
formula = f["beta"] ** 2 * f["s11"] * (1 / 5 + 1 / 4) + f["tau2"] * (1 / 3 + 1 / 3 + (D[1] - D[0]) ** 2 / f["S11"])
chk(grad @ np.linalg.solve(H, grad), formula, 1e-5, "diff var")

# 3時点：分解を使わない3変量正規の観測尤度を数値で最大化
Y3 = [[0, 0, 1], [2, 0, 3], [0, 2, 4], [2, 2, 8], [6, 7], [4]]


def nll3(t):
    mu = t[:3]
    L = np.zeros((3, 3))
    L[0, 0], L[1, 1], L[2, 2] = np.exp(t[3:6])
    L[1, 0], L[2, 0], L[2, 1] = t[6:9]
    S_ = L @ L.T
    v = 0.
    for y in Y3:
        k = len(y)
        d = np.array(y, float) - mu[:k]
        v += .5 * (np.linalg.slogdet(S_[:k, :k])[1] + d @ np.linalg.solve(S_[:k, :k], d))
    return v


x0 = np.array([2, 2, 4, .5, .5, 0, 1, 1.5, 2.])
r = optimize.minimize(nll3, x0, method="BFGS", options={"gtol": 1e-9, "maxiter": 5000})
chk(r.x[:3], [7 / 3, 38 / 15, 136 / 15], 1e-3, "three")
chk([.5 + 1.5 * 6 + 2 * 7, .2 + 4, .5 + 1.5 * 4 + 2 * 4.2, (1 + 3 + 4 + 8 + 23.5 + 14.9) / 6], [23.5, 4.2, 14.9, 136 / 15])

# 回帰による代入の事後平均は MMRM に戻る（モンテカルロ、シード固定。5 標準誤差以内）
rng = np.random.default_rng(11)
y1 = rng.normal(size=30)
y2 = 1 + .7 * y1 + .5 * rng.normal(size=30)
cn = 20
X = np.c_[np.ones(cn), y1[:cn]]
g_hat = np.linalg.lstsq(X, y2[:cn], rcond=None)[0]
rss = ((y2[:cn] - X @ g_hat) ** 2).sum()
R_ = 200000
t2s = rss / rng.chisquare(cn - 2, R_)
gs = g_hat + np.sqrt(t2s)[:, None] * (rng.standard_normal((R_, 2)) @ np.linalg.cholesky(np.linalg.inv(X.T @ X)).T)
imp = gs[:, :1] + gs[:, 1:] * y1[cn:] + np.sqrt(t2s)[:, None] * rng.standard_normal((R_, 10))
Qk = (y2[:cn].sum() + imp.sum(1)) / 30
mu2 = y2[:cn].mean() + g_hat[1] * (y1.mean() - y1[:cn].mean())
chk(abs(Qk.mean() - mu2) <= 5 * Qk.std() / math.sqrt(R_), True)

# 型ごとの比の表
for p_, r1, r2, r3 in ((.25, 7, 2.2, 10.6), (.5, 3, 1.67, 3.67), (.75, 1.67, 1.29, 1.76)):
    chk([(2 - p_) / p_, (3 - p_) / (1 + p_), (4 - 3 * p_ + p_ ** 2) / (p_ * (1 + p_))], [r1, r2, r3], 0.005)

# ---------- 追加の例：実現値 MAR、結果を入れない代入 ----------
chk(.5 / (.5 + .5 * .5), 2 / 3)
rng = np.random.default_rng(13)
n_ = 2_000_000
x_ = rng.standard_normal(n_)
yy = 1.3 * x_ + rng.standard_normal(n_)
xs = np.where(rng.random(n_) < .6, x_, rng.standard_normal(n_))
chk(np.cov(xs, yy)[0, 1] / xs.var(ddof=1), .6 * 1.3, 0.006)

# --- common-slope counterexample and identical draws, hand example m=3
def _added():
    from math import sqrt, pi
    ez = -1 / sqrt(2 * pi)
    mR = (ez + 0.2 * (-ez)) / 0.6
    assert abs(mR + 0.532) < 5e-4
    bbar = (0.4 + 1.2) / 2
    bias0, bias1 = (0.4 - bbar) * mR, (1.2 - bbar) * mR
    assert abs(bias0 - 0.21) < 5e-3 and abs(bias1 + 0.21) < 5e-3
    assert abs((bias1 - bias0) + 0.43) < 5e-3
    q = [(6 * 3 + t) / 10 for t in (16, 8, 12)]
    qb = sum(q) / 3
    B = sum((x - qb) ** 2 for x in q) / 2
    assert abs(qb - 3) < 1e-12 and abs(B - 0.16) < 1e-12
    assert abs(6 / 10 + 4 / 3 * B - 0.813) < 5e-4
    Binf = 6 * 4 / (10 * 6)
    assert abs(Binf - 0.4) < 1e-12 and abs(6 / 10 + Binf - 6 / 6) < 1e-12
    assert abs(6 / 10 + 4 / 3 * Binf - 1.13) < 5e-3


_added()

# --- 独立検証の後に足した確認
def _review():
    from itertools import combinations
    w = (.4, .4, .1, .1)
    var, tot = [], []
    for o in combinations(range(4), 2):
        mis = [w[j] for j in range(4) if j not in o]
        wm = sum(mis)
        var.append(sum((w[i] + wm / 2) ** 2 for i in o))
        tot.append(sum(x * x for x in w) + wm ** 2 / 2 + sum(x * x for x in mis))
    assert abs(sum(var) / 6 - .53) < 1e-12 and abs(sum(tot) / 6 - .65) < 1e-12
    # 演習 A3(b) の例：Y=X+e、e=±1、Y<=1 だけ観測
    means = [np.mean([y for y in (x - 1, x + 1) if y <= 1]) for x in (0, 1)]
    assert means == [0, 0]
    # 演習 C1：欠けた人の y1 が散らばらなくても補正の向きは全員の分散で決まる
    y1c, y1m = np.array([1., 2, 3]), np.array([2., 2])
    assert np.r_[y1c, y1m].var() < y1c.var()
    # 演習 D1 の表と実験の結果
    d = json.loads(pathlib.Path(__file__).with_name("sim_ch05_d1_result.json").read_text(encoding="utf-8"))
    table = {1: (.724, .563, 1.0, 1.0), 5: (.893, .793, 5.9, 14), 20: (.931, .851, 22, 60),
             50: (.941, .866, 64, 174)}
    for c in d["chains"]:
        a, b, s, u = table[c["M"]]
        assert abs(c["theta"]["mean"] - a) < 5e-4 and abs(c["v"]["mean"] - b) < 5e-4
        assert abs(c["theta"]["iat"] - s) < .5 and abs(c["v"]["iat"] - u) < .5
    assert abs(d["exact"]["theta"] - .945) < 5e-4 and abs(d["exact"]["v"] - .874) < 5e-4
    last = d["chains"][-1]
    for n in ("theta", "v"):
        assert abs(last[n]["mean"] - d["exact"][n]) < 2 * last[n]["mcse"]


_review()


print(f"OK: {N} 件の assert を通過")
