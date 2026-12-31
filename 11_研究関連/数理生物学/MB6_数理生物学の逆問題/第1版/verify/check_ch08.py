"""第8章の本文と解答の数値・恒等式の検算。不一致なら非0で終わる。

別の方法（数値の最適化、行列式の総当たり、モンテカルロ）でも同じ結果になることを確かめる。
"""
import itertools
import math
import sys

import numpy as np
from scipy import integrate
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.stats import chi2, norm

FAIL = []


def check(name, cond):
    if not cond:
        FAIL.append(name)
        print("NG", name)


def close(name, a, b, tol):
    check(f"{name}: {a} vs {b}", abs(a - b) <= tol)


rng = np.random.default_rng(8)

# 冒頭の例
ts = np.array([.1, .2, .3, .4, .5])
y = 1 - np.exp(-ts)
b = minimize_scalar(lambda b: np.sum((y - b * ts) ** 2)).x
close("intro b", b, 0.82, 0.005)
close("intro resid", np.max(np.abs(y - b * ts)), 0.018, 0.0005)
close("intro extrap", 3 * b, 2.47, 0.005)

# AIC: 模型が誤り (N(0,tau^2) に N(theta,1)) の補正は tau^2
tau, n = 1.7, 30
X = rng.normal(0, tau, (200000, n))
xb = X.mean(1)
val = n * xb ** 2  # ell - nM の theta 依存部分
close("tau^2 correction", val.mean(), tau ** 2, 0.05)

# 端の正規平均: 混合分布と AIC 補正 Phi(sqrt(n) theta0)
for th0 in [0.0, 0.2]:
    Z = rng.normal(size=10 ** 6)
    a = math.sqrt(25) * th0
    val = (np.maximum(Z + a, 0) * Z).mean()
    close("stein Phi", val, norm.cdf(a), 0.005)
    q = integrate.quad(lambda z: z * (z + a) * norm.pdf(z), -a, np.inf)[0]
    close("stein quad", q, norm.cdf(a), 1e-8)
for c in [0.5, 2.706, 3.2]:
    close("half tail", np.mean(np.maximum(Z - 0, 0) ** 2 > c), 0.5 * chi2.sf(c, 1), 0.002)
close("crit", chi2.sf(2.706, 1), 0.10, 1e-4)
close("A1 half", 0.5 * chi2.sf(3.2, 1), 0.037, 0.0005)
close("A1 naive", chi2.sf(3.2, 1), 0.074, 0.0007)

# 混合のスコアの共分散
for g, h in [(1.0, -1.0), (0.5, 2.0)]:
    v = integrate.quad(lambda x: (math.exp(g * x - g * g / 2) - 1) * (math.exp(h * x - h * h / 2) - 1) * norm.pdf(x), -30, 30)[0]
    close("score cov", v, math.exp(g * h) - 1, 1e-7)
g = 2.0
close("corr", (math.exp(-g * g) - 1) / (math.exp(g * g) - 1), -math.exp(-g * g), 1e-12)


# Bayes 因子（周辺尤度を数値積分で作り直す）
def B01(n, z, tau, sig=1.0):
    xbar = z * sig / math.sqrt(n)
    se = sig / math.sqrt(n)
    m1 = integrate.quad(lambda th: norm.pdf(xbar, th, se) * norm.pdf(th, 0, tau), -10 * tau - 1, 10 * tau + 1,
                        points=[xbar, 0], limit=400)[0]
    return norm.pdf(xbar, 0, se) / m1


def formula(n, z, r):
    x = n * r * r
    return math.sqrt(1 + x) * math.exp(-z * z / 2 * x / (1 + x))


for n_, z_, r_ in [(100, 2, 1), (400, 2.5, 1), (10, 1.3, 0.4)]:
    close("B01 formula", B01(n_, z_, r_), formula(n_, z_, r_), 1e-6)
close("B01 n=100", formula(100, 2, 1), 1.39, 0.005)
close("B01 n=1e4", formula(10000, 2, 1), 13.5, 0.05)
close("B01 A2", formula(400, 2.5, 1), 0.89, 0.005)
close("p A2", 2 * norm.sf(2.5), 0.0124, 0.0001)
res = minimize_scalar(lambda lr: formula(100, 2, math.exp(lr)), bounds=(-8, 3), method="bounded")
close("min B01", res.fun, 2 * math.exp(-1.5), 1e-6)
close("argmin tau/sig", math.exp(res.x), math.sqrt(3) / 10, 1e-4)
close("e^-2", math.exp(-2), 0.135, 0.001)
close("7.4 times", math.exp(2), 7.4, 0.02)

# 模型の誤り
eta = lambda t: .5 * np.exp(-2 * t) + .5 * np.exp(-.5 * t)
for t, v in [(.25, 1.18), (1, .99), (4, .67), (2, .822)]:
    close(f"k* t={t}", -math.log(eta(t)) / t, v, 0.005)
tg = np.linspace(0.01, 50, 2000)
ks = -np.log(eta(tg)) / tg
check("k* decreasing", np.all(np.diff(ks) < 0))
close("k* t->0", -math.log(eta(1e-6)) / 1e-6, 1.25, 1e-4)
t2 = np.array([.25, 4.])
r = minimize_scalar(lambda k: np.sum((eta(t2) - np.exp(-k * t2)) ** 2), bounds=(.05, 5), method="bounded",
                    options={"xatol": 1e-12})
k = r.x
gg = np.exp(-k * t2)
res_ = eta(t2) - gg
J = np.sum(t2 ** 2 * gg * (gg - res_))
K = np.sum(t2 ** 2 * gg ** 2)
close("k* two", k, 1.10, 0.006)
close("J", J, 0.0282, 5e-4)
close("K", K, 0.0383, 5e-4)
close("ratio", (K / J) ** 2, 1.84, 0.005)
# サンドイッチの分散をシミュレーションで
sig, n, R = 0.02, 400, 20000
Yb = eta(t2) + rng.normal(0, sig / math.sqrt(n), (R, 2))
kk = np.full(R, k)
for _ in range(30):
    G = np.exp(-np.outer(kk, t2))
    d1 = -t2 * G
    d2 = t2 ** 2 * G
    f = np.sum((Yb - G) * d1, 1)
    fp = np.sum((Yb - G) * d2 - d1 ** 2, 1)
    kk = kk - f / fp
close("sandwich sim", kk.std() * math.sqrt(n), sig * math.sqrt(K) / J, 0.02 * sig * math.sqrt(K) / J)

# 1時刻の最適
for kk_ in [0.3, 1.0, 4.0]:
    grid = np.linspace(0, 40 / kk_, 400001)
    info = grid ** 2 * np.exp(-2 * kk_ * grid)
    close("opt t", grid[np.argmax(info)], 1 / kk_, 1e-3 / kk_)
    close("opt val", info.max(), 1 / (math.e * kk_) ** 2, 1e-8)
eff = lambda r_: r_ ** 2 * math.exp(2 * (1 - r_))
for r_, v in [(2, .54), (.5, .68), (3, .16), (1.5, .828)]:
    close(f"eff {r_}", eff(r_), v, 0.005)
close("A3 n", 100 / eff(1.5), 120.8, 0.1)
tstar = 4 * math.log(2) / 3
close("maximin t", tstar, 0.924, 0.001)
grid = np.linspace(0.05, 5, 100001)
worst = np.minimum.reduce([np.array((kv * grid) ** 2 * np.exp(2 * (1 - kv * grid))) for kv in np.linspace(.5, 2, 61)])
close("maximin argmax", grid[np.argmax(worst)], tstar, 2e-3)
close("maximin val", worst.max(), 0.63, 0.005)
close("k0=1 worst", min(eff(.5), eff(2)), 0.54, 0.002)
# 分散が値に比例する場合の情報量 (数値微分)
for t, s in [(1.0, .3), (3.0, .5)]:
    k0 = 1.0
    mu = lambda k_: math.exp(-k_ * t)
    v = lambda k_: s * s * math.exp(-2 * k_ * t)
    h = 1e-5
    mp = (mu(k0 + h) - mu(k0 - h)) / (2 * h)
    vp = (v(k0 + h) - v(k0 - h)) / (2 * h)
    close("cex var info", mp * mp / v(k0) + vp * vp / (2 * v(k0) ** 2), t * t / s ** 2 + 2 * t * t, 1e-4)


# D 最適: 3点・4点の計画を数値で最適化しても {0,1/k} を超えない
def detM(ts_, ws, A=2.0, k_=1.3):
    F = np.stack([np.exp(-k_ * ts_), -A * ts_ * np.exp(-k_ * ts_)], 1)
    return np.linalg.det((F * ws[:, None]).T @ F)


best = detM(np.array([0, 1 / 1.3]), np.array([.5, .5]))
found = 0.0
for trial in range(40):
    m = 3 + trial % 2
    x0 = np.concatenate([rng.uniform(0, 3, m), rng.uniform(-1, 1, m)])

    def neg(x):
        t_ = np.abs(x[:m])
        w = np.exp(x[m:])
        return -detM(t_, w / w.sum())

    s = minimize(neg, x0, method="Nelder-Mead", options={"maxiter": 3000, "xatol": 1e-9, "fatol": 1e-13})
    found = max(found, -s.fun)
check("D-opt not beaten", found <= best * (1 + 1e-6))
check("D-opt reached", found >= best * 0.999)
u = np.linspace(0, 30, 300001)
d = 2 * ((1 - u) ** 2 + math.e ** 2 * u ** 2) * np.exp(-2 * u)
check("d<=2", d.max() <= 2 + 1e-10)
u0 = 0.5 * math.log((1 + math.e ** 2) / 2)
close("u0", u0, 0.72, 0.005)
# d(u) を行列の計算で作り直す
G = np.array([[1, math.exp(-1)], [0, math.exp(-1)]])
M = G @ G.T / 2
for uu in [0.2, 0.7, 2.5]:
    g_ = np.array([math.exp(-uu), uu * math.exp(-uu)])
    close("d matrix", g_ @ np.linalg.solve(M, g_), 2 * ((1 - uu) ** 2 + math.e ** 2 * uu ** 2) * math.exp(-2 * uu), 1e-10)
# D 効率
for r_ in [0.5, 2.0]:
    k_ = r_
    ratio = detM(np.array([0, 1.0]), np.array([.5, .5]), 1.0, k_) / detM(np.array([0, 1 / k_]), np.array([.5, .5]), 1.0, k_)
    close("D-eff", math.sqrt(ratio), r_ * math.exp(1 - r_), 1e-10)
# 区間の制限つき
for S in [0.4, 2.5]:
    k_ = 1.0
    tt = np.linspace(0, S, 401)
    T1, T2 = np.meshgrid(tt, tt, indexing="ij")
    val = (T2 - T1) ** 2 * np.exp(-2 * k_ * (T1 + T2))
    i, j = np.unravel_index(np.argmax(val), val.shape)
    lo, hi = sorted([tt[i], tt[j]])
    close("B4 t1", lo, 0, 1e-9)
    close("B4 t2", hi, min(1 / k_, S), S / 400 + 1e-9)

# T 最適
S = 3.0
e1 = lambda t: 1 - np.exp(-t)
t1 = brentq(lambda t: math.exp(-t) * (t + S) - (e1(t) + e1(S)), 1e-6, S)
close("t1", t1, 0.93, 0.005)
close("w1", S / (t1 + S), 0.76, 0.005)
gval = (S * e1(t1) - t1 * e1(S)) / (t1 + S)
close("sqrtT", gval, 0.237, 0.0005)


def Tcrit(ts_, ws):
    e_ = e1(ts_)
    b_ = np.sum(ws * ts_ * e_) / np.sum(ws * ts_ ** 2)
    return np.sum(ws * (e_ - b_ * ts_) ** 2)


close("T value", Tcrit(np.array([t1, S]), np.array([S / (t1 + S), t1 / (t1 + S)])), gval ** 2, 1e-12)
grid = np.linspace(1e-3, S, 121)
mx = 0
for a_, b_ in itertools.combinations(grid, 2):
    for w in np.linspace(.02, .98, 49):
        mx = max(mx, Tcrit(np.array([a_, b_]), np.array([w, 1 - w])))
check("T grid <= optimum", mx <= gval ** 2 + 1e-12)
check("T grid near", mx >= gval ** 2 * 0.998)
for _ in range(3000):
    m = 4
    tt = rng.uniform(1e-3, S, m)
    w = rng.dirichlet(np.ones(m))
    check("T random", Tcrit(tt, w) <= gval ** 2 + 1e-12)
# C2: 定数の相手
for _ in range(3000):
    tt = rng.uniform(0, S, 3)
    w = rng.dirichlet(np.ones(3))
    v = np.sum(w * e1(tt) ** 2) - np.sum(w * e1(tt)) ** 2
    check("C2 bound", v <= e1(S) ** 2 / 4 + 1e-12)

# デルタ法の被覆
kh = rng.normal(1, .2, 10 ** 6)
tau_h = np.exp(-5 * kh)
cov = np.mean((tau_h * (1 - 1.96) <= math.exp(-5)) & (math.exp(-5) <= tau_h * (1 + 1.96)))
close("delta cov", cov, 0.86, 0.003)
close("k bound", 1 + math.log(2.96) / 5, 1.217, 0.001)
close("interval lo", math.exp(-5 * (1 + 1.96 * .2)), 0.0009, 0.00006)
close("interval hi", math.exp(-5 * (1 - 1.96 * .2)), 0.048, 0.0005)
kh = rng.normal(1, .25, 10 ** 6)
kh = kh[kh > 0]
th = math.log(2) / kh
cov = np.mean((th * (1 - .49 / kh) <= math.log(2)) & (math.log(2) <= th * (1 + .49 / kh)))
close("B5", cov, 0.925, 0.002)

# AR(1): 共分散行列から条件つき分散を作り直す
rho, L = 0.9, 41
C = rho ** np.abs(np.subtract.outer(np.arange(L), np.arange(L)))
i = 20
o = [j for j in range(L) if j != i]
v = C[i, i] - C[i, o] @ np.linalg.solve(C[np.ix_(o, o)], C[o, i])
close("ar interp", v, (1 - rho ** 2) / (1 + rho ** 2), 1e-9)
past = list(range(i + 1))
h = 10
v = C[i + h, i + h] - C[i + h, past] @ np.linalg.solve(C[np.ix_(past, past)], C[past, i + h])
close("ar ahead", v, 1 - rho ** (2 * h), 1e-9)
close("ar values", (1 - .81) / 1.81, 0.105, 0.0005)
close("ar values2", 1 - .9 ** 20, 0.88, 0.005)

# C1(3)
c = np.array([1., 1.]); v_ = np.array([1., 4.])
close("C1", np.sum(c ** 2 * v_) / np.sum(c ** 2) ** 2, 1.25, 1e-12)
# A4
close("A4", -math.log(eta(2)) / 2, 0.822, 0.001)

# AIC と BIC の選択確率
close("aic sel", chi2.sf(2, 1), 0.157, 0.0005)
close("bic sel 100", chi2.sf(math.log(100), 1), 0.032, 0.0005)
close("bic sel 1e4", chi2.sf(math.log(1e4), 1), 0.0024, 0.0001)
# BIC と厳密な -2logB01 の差の極限（固定した theta, tau）
th, tau = 0.7, 1.9
n = 10 ** 8
z = math.sqrt(n) * th
x = n * tau ** 2
diff = (z * z * x / (1 + x) - math.log(1 + x)) - (z * z - math.log(n))
close("bic limit", diff, -th ** 2 / tau ** 2 - math.log(tau ** 2), 1e-5)
# 分散0の境界
for n, v in [(10, .56), (100, .52), (1000, .51)]:
    close(f"var P0 {n}", chi2.cdf(n, n), v, 0.005)
S = rng.chisquare(2000, 200000) / 2000
lr = np.where(S > 1, 2000 * (S - 1 - np.log(S)), 0)
close("var tail", np.mean(lr > 2.706), 0.05, 0.004)
# 尤度を直接最大化しても vhat = max(S-1,0)
for S_ in [0.6, 1.8]:
    r_ = minimize_scalar(lambda v: math.log(1 + v) + S_ / (1 + v), bounds=(0, 10), method="bounded", options={"xatol": 1e-10})
    close("vhat", r_.x, max(S_ - 1, 0), 1e-4)
# 外挿
close("extrap", math.exp(-1.18 * 4), 0.0089, 0.0001)
# c 最適: 時刻 0 と t の 2 点の重みと時刻を数値で最小化
def var_k(x_):
    t_, a = x_
    w0 = 1 / (1 + math.exp(-a))
    F = np.stack([np.exp(-np.array([0, t_])), -np.array([0, t_]) * np.exp(-np.array([0, t_]))], 1)
    M_ = (F * np.array([w0, 1 - w0])[:, None]).T @ F
    return np.linalg.inv(M_)[1, 1]


s_ = minimize(var_k, [1.0, 0.0], method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 5000})
close("c-opt u", s_.x[0], 1.278, 0.002)
close("c-opt w0", 1 / (1 + math.exp(-s_.x[1])), 0.218, 0.001)
close("c vs D", math.sqrt(var_k([1.0, 0.0]) / s_.fun), 1.14, 0.005)

# 候補が2つの混合
z1, z2 = rng.standard_normal(10 ** 6), rng.standard_normal(10 ** 6)
r_ = -math.exp(-4)
w_ = r_ * z1 + math.sqrt(1 - r_ * r_) * z2
close("two gamma", np.mean(np.maximum(np.maximum(z1, 0), np.maximum(w_, 0)) ** 2 > 2.706), 0.098, 0.002)
# 当てはまりの検定の検出力と必要数
lam = brentq(lambda l: norm.sf(1.96 - math.sqrt(l)) + norm.cdf(-1.96 - math.sqrt(l)) - 0.8, 0.1, 30)
close("lambda", lam, 7.85, 0.01)
T5 = np.mean((y - b * ts) ** 2)
close("T five", T5, 0.00018, 0.00001)
close("n five", lam * 0.04 / T5, 1700, 15)
close("n opt", lam * 0.04 / gval ** 2, 5.6, 0.05)
ni, tt = np.array([7, 3]), np.array([t1, 3.0])
mu = e1(tt)
Ybar = mu + rng.normal(0, 0.2, (200000, 2)) / np.sqrt(ni)
bb = (Ybar * ni * tt).sum(1) / (ni * tt ** 2).sum()
Q = (ni * (Ybar - np.outer(bb, tt)) ** 2).sum(1) / 0.04
lam10 = 10 * Tcrit(tt, ni / 10) / 0.04
close("Q mean", Q.mean(), 1 + lam10, 0.03 * (1 + lam10))
# 予測の標準偏差
F = lambda ts_: np.stack([np.exp(-ts_), -ts_ * np.exp(-ts_)], 1)
f3 = F(np.array([3.0]))[0]
for name, ts_, v in [("D", np.repeat([0., 1.], 20), 0.0047), ("late", np.repeat([2., 3.], 20), 0.0112)]:
    X_ = F(ts_)
    close("predse " + name, 0.05 * math.sqrt(f3 @ np.linalg.solve(X_.T @ X_, f3)), v, 0.00006)

# 役割を入れ替えた T 最適
hh = lambda t: 1 - np.exp(-t)
bb_ = 0.822
g2 = bb_ * (3 * hh(t1) - t1 * hh(3)) / (hh(t1) + hh(3))
close("swap sqrtT", g2, 0.49, 0.005)
close("swap w1", hh(3) / (hh(t1) + hh(3)), 0.61, 0.005)


def Tsw(ts_, ws):
    h_ = hh(ts_)
    a_ = np.sum(ws * bb_ * ts_ * h_) / np.sum(ws * h_ ** 2)
    return np.sum(ws * (bb_ * ts_ - a_ * h_) ** 2)


close("swap val", Tsw(np.array([t1, 3.0]), np.array([hh(3), hh(t1)]) / (hh(t1) + hh(3))), g2 ** 2, 1e-12)
for _ in range(5000):
    tt_ = rng.uniform(1e-3, 3, 4)
    check("swap random", Tsw(tt_, rng.dirichlet(np.ones(4))) <= g2 ** 2 + 1e-12)

# 計画の表の T
for name, ts_, ws, v in [("D", [0, 1.], [.5, .5], 0), ("c", [0, 1.278], [.218, .782], 0),
                         ("even", [0, .75, 1.5, 2.25, 3], [.2] * 5, 0.028)]:
    close("T table " + name, Tcrit(np.array(ts_, float), np.array(ws)), v, 0.0005)
close("T table S", Tcrit(np.array([3.0]), np.array([1.0])), 0, 1e-15)

# 残差で気づくのに要る回数（非線形の当てはめをそのまま模擬）
Qk = np.sum(res_ ** 2)
close("Qk", Qk, 0.0033, 0.00005)
close("n lack", lam * 0.0025 / Qk, 6, 0.2)
Yb = eta(t2) + rng.normal(0, 0.05 / math.sqrt(6), (100000, 2))
kg = np.linspace(0.6, 2.0, 2801)
Gk = np.exp(-np.outer(kg, t2))
stat = np.concatenate([((b_[:, None, :] - Gk[None]) ** 2).sum(2).min(1) for b_ in np.array_split(Yb, 50)]) * 6 / 0.0025
close("lack power", np.mean(stat > 3.84), 0.8, 0.05)

# 分散を誤ったときのAIC、新しい観測の予測の標準偏差
close("AIC tau2=4", math.erfc(math.sqrt(0.5 / 2)), 0.48, 0.005)
close("AIC tau2 corrected", math.erfc(math.sqrt(2 / 2)), 0.157, 0.001)
close("pred new D", 0.05 * math.sqrt(1 + 0.350 / 40), 0.0502, 0.00005)
close("pred new late", math.hypot(0.05, 0.0112), 0.0512, 0.00005)

# 冒頭の例: 各時刻1回ずつ(sigma=0.02)の非心度と自由度1の検出力
bb = np.sum(ts * y) / np.sum(ts ** 2)
lam1 = np.sum((y - bb * ts) ** 2) / 0.02 ** 2
close("intro noncentrality", lam1, 2.25, 0.05)
close("intro power", norm.cdf(-1.96 + math.sqrt(lam1)) + norm.cdf(-1.96 - math.sqrt(lam1)), 0.32, 0.01)

# 調べる母数も攪乱母数も端で無相関: LR は max(Z1,0)^2
z1, z2 = rng.normal(size=(2, 1000))
full = np.maximum(z1, 0) ** 2 - z1 ** 2 + np.maximum(z2, 0) ** 2 - z2 ** 2
null = -z1 ** 2 + np.maximum(z2, 0) ** 2 - z2 ** 2
check("orthogonal nuisance at boundary", np.allclose(full - null, np.maximum(z1, 0) ** 2))

# 演習8.9: 写した区間が含む確率
close("B5 mapped", norm.cdf(0.49 / 0.25) - norm.cdf(-0.49 / 0.25), 0.95, 1e-3)


# 演習8.12: 双曲線との見分け。max e^2 = T なら全計画の中で最適
def d1_fit(t, w):
    from scipy.optimize import least_squares
    fits = [least_squares(lambda p: np.sqrt(w) * (1 - np.exp(-t) - p[1] * t / (t + p[0])), x0,
                          bounds=([0.1, 0], [10, 10]), xtol=1e-14, ftol=1e-15, gtol=1e-15)
            for x0 in [(1, 1), (0.3, 0.5), (3, 2), (8, 5)]]
    r = min(fits, key=lambda r: r.cost)
    return r.x, 2 * r.cost


d1_t = np.array([0.308, 2.044, 5.0])
d1_w = np.array([0.3155, 0.4284, 0.2561])
(Bh, Ch), Th = d1_fit(d1_t, d1_w / d1_w.sum())
tg = np.linspace(0, 5, 20001)
ratio = np.max((1 - np.exp(-tg) - Ch * tg / (tg + Bh)) ** 2) / Th
check(f"D1 certificate {ratio}", ratio < 1.002 and 0.1 < Bh < 10 and 0 < Ch < 10)

print("FAILED" if FAIL else "all checks passed", len(FAIL))
sys.exit(1 if FAIL else 0)
