"""第12章の本文と解答の数値・反例・恒等式の確認。不一致なら非0で終わる。"""
import itertools
from math import comb, e, lgamma, log, pi, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, minimize
from scipy.stats import beta as beta_dist

kB = 1.38e-23
rng = np.random.default_rng(0)


def near(a, b, tol=1e-3):
    assert abs(a - b) <= tol * max(1.0, abs(b)), (a, b)


def rel(a, b, tol=0.01):
    assert abs(a - b) <= tol * abs(b), (a, b)


# 光ピンセット（本文と演習 A1）
rel(sqrt(kB * 300 / 1e-6), 64e-9)
rel(1e-13 / 1e-6, 100e-9)
rel(sqrt(kB * 300 / 2e-6), 45.5e-9)
# 罠の平均と分散を数値積分で（別の方法）
kt, kap, f = 1.0, 2.0, 0.7
w = lambda y: np.exp(-(kap * y * y / 2 - f * y) / kt)
Z = quad(w, -20, 20)[0]
m1 = quad(lambda y: y * w(y), -20, 20)[0] / Z
near(m1, f / kap)
near(quad(lambda y: (y - m1) ** 2 * w(y), -20, 20)[0] / Z, kt / kap)

# 静的な揺動応答：乱数の有限系で差分と比べる
E = rng.normal(size=30)
Bm = rng.normal(size=(30, 2))
A = rng.normal(size=30)
bet = 1.3


def dist(lam, b=bet):
    p = np.exp(-b * (E - Bm @ lam))
    return p / p.sum()


lam0 = np.array([0.2, -0.4])
p = dist(lam0)
mu = p @ Bm
cov = (Bm - mu).T @ (p[:, None] * (Bm - mu))
eps = 1e-5
for j in range(2):
    d = np.zeros(2)
    d[j] = eps
    near(np.abs((dist(lam0 + d) @ Bm - dist(lam0 - d) @ Bm) / (2 * eps) - bet * cov[:, j]).max(), 0, 1e-6)
    near((dist(lam0 + d) @ A - dist(lam0 - d) @ A) / (2 * eps), bet * ((p * (A - p @ A)) @ (Bm[:, j] - mu[j])), 1e-6)
# 3次のキュムラントと積分の式
bm = Bm[:, 0]


def cum(s):
    q = dist(np.array([s, 0.0]))
    m = q @ bm
    return m, q @ (bm - m) ** 2, q @ (bm - m) ** 3


near(quad(lambda s: bet * cum(s)[1], 0, 0.6)[0], cum(0.6)[0] - cum(0)[0], 1e-7)
near((cum(0.3 + eps)[1] - cum(0.3 - eps)[1]) / (2 * eps), bet * cum(0.3)[2], 1e-6)

# 1個のスピンと席の例題
near(np.tanh(0.5), 0.462)
assert 0.07 < 0.5 / np.tanh(0.5) - 1 < 0.09
p0 = 0.1
near(p0 * (1 - p0) * (1 - 2 * p0), 0.072)
near(p0 + p0 * (1 - p0) + 0.5 * 0.072, 0.226)
near(p0 * e / (1 - p0 + p0 * e), 0.232)
near(np.exp(0.5) / (1 + np.exp(0.5)), 0.6225)

# 反例 弱い閉じ込め: a=1, beta c=2
q = lambda y: (1 + y * y) ** -2
near(quad(q, -np.inf, np.inf)[0], pi / 2)
near(quad(lambda y: y * y * q(y), -np.inf, np.inf)[0], pi / 2)

# 反例 極限の順序（キュリー・ワイス）
a = 2.0
ms = brentq(lambda m: m - np.tanh(a * m), 0.5, 1)
near(ms, 0.9575)
near(1 - ms**2, 0.0832)
near((1 - ms**2) / (1 - a * (1 - ms**2)), 0.0998, 1e-3)
N = 1000
j = np.arange(N + 1)
mm = (2 * j - N) / N
lw = np.array([lgamma(N + 1) - lgamma(k + 1) - lgamma(N - k + 1) for k in j]) + a * N * mm**2 / 2
pm = np.exp(lw - lw.max())
pm /= pm.sum()
rel(N * (pm @ mm**2), 916, 0.002)
rel(N * (pm @ mm**2 - (pm @ np.abs(mm)) ** 2), 0.101, 0.01)

# 小さな部分のゆらぎ（理想気体 1 μm^3）
Np = 1e5 * 1e-18 / (kB * 300)
rel(Np, 2.4e7)
rel(300 * sqrt(2 / (3 * Np)), 0.050)
rel(1 / sqrt(Np), 2.0e-4, 0.02)
# 厳密な分布（体積とエネルギーのベータ分布）と比べる
Ns, Nr = 1000, 10**6
rel(beta_dist(Ns + 1, Nr + 1).std() / beta_dist(Ns + 1, Nr + 1).mean(), 1 / sqrt(Ns), 0.01)
rel(beta_dist(1.5 * Ns, 1.5 * Nr).std() / beta_dist(1.5 * Ns, 1.5 * Nr).mean(), sqrt(2 / (3 * Ns)), 0.01)

# B2: ベータ分布の分散と2次の近似
for Nn in (1, 10):
    al = 1.5 * Nn
    near(beta_dist(al, al).var(), 1 / (4 * (2 * al + 1)), 1e-9)
    near((1 / (8 * (al - 1))) / beta_dist(al, al).var(), (2 * al + 1) / (2 * (al - 1)), 1e-9)
near((2 * 1.5 + 1) / (2 * 0.5), 4)
near(31 / 28, 1.107)

# ギブス変分（乱数の分布）と最大エントロピーの恒等式
for _ in range(20):
    E2 = rng.normal(size=8)
    nu = rng.uniform(0.2, 2, size=8)
    peq = np.exp(-bet * E2) / (np.exp(-bet * E2) @ nu)
    r = rng.dirichlet(np.ones(8)) / nu
    F = -log(np.exp(-bet * E2) @ nu) / bet
    Fp = (nu * r) @ E2 + (nu * r) @ np.log(r) / bet
    D = (nu * r) @ np.log(r / peq)
    near(Fp - F, D / bet, 1e-10)
    B8 = rng.normal(size=(8, 2))
    th = rng.normal(size=2) * 0.5
    pt = np.exp(B8 @ th)
    Zt = pt @ nu
    pt /= Zt
    bvec = (nu * pt) @ B8
    # 同じモーメントをもつ別の分布: モーメントを変えない方向へ動かす
    M = np.vstack([nu, (B8 * nu[:, None]).T])
    null = np.linalg.svd(M)[2][3:]
    v = null.T @ rng.normal(size=null.shape[0])
    t = 0.9 * np.min(np.where(v < 0, -pt / np.where(v < 0, v, -1), np.inf))
    r = pt + min(t, 1.0) * v
    near(np.abs((nu * r) @ B8 - bvec).max(), 0, 1e-9)
    S = lambda s: -(nu * s) @ np.log(s)
    near(S(r), S(pt) - (nu * r) @ np.log(r / pt), 1e-9)
    near(S(pt), log(Zt) - th @ bvec, 1e-9)
    assert S(r) <= S(pt) + 1e-12

# 2準位 F[p] の最小と励起の確率（図と B3）
g = lambda x: x + x * log(x) + (1 - x) * log(1 - x)
pe = 1 / (1 + e)
near(pe, 0.2689)
near(g(pe), -0.3133)
near((g(1 - pe) - g(pe)), 0.462)
near(kB * 300 * log(2), 2.87e-21, 0.01)
rel(8.31 * 300 * log(2), 1.73e3)

# さいころ
k = np.arange(1, 7)


def die(t):
    w = np.exp(t * k)
    return w / w.sum()


th = brentq(lambda t: die(t) @ k - 4.5, 0, 2)
near(th, 0.3710)
near(np.abs(die(th) - [0.054, 0.079, 0.114, 0.165, 0.240, 0.347]).max(), 0, 6e-4)
near(-(die(th) @ np.log(die(th))), 1.614)
# 直接の最適化でも同じ
res = minimize(lambda p: p @ np.log(p), np.full(6, 1 / 6), bounds=[(1e-9, 1)] * 6, method="SLSQP",
               constraints=[{"type": "eq", "fun": lambda p: p.sum() - 1}, {"type": "eq", "fun": lambda p: p @ k - 4.5}])
near(np.abs(res.x - die(th)).max(), 0, 1e-3)
assert die(20) @ k < 6

# 3次のモーメントの構成
rho = 1.0
hg = 0.5 * log(2 * pi * e)
prev = None
for L in (10.0, 30.0, 100.0):
    def parts(ep):
        m = -ep * L / (1 - ep)
        s2 = (1 - ep - ep * L * L) / (1 - ep) - m * m
        t3 = (1 - ep) * (m**3 + 3 * m * s2) + ep * (L**3 + 3 * L)
        return m, s2, t3

    ep = brentq(lambda x: parts(x)[2] - rho, 0, 2 * rho / L**3)
    m, s2, _ = parts(ep)
    assert s2 > 0

    def dens(y):
        return (1 - ep) * np.exp(-(y - m) ** 2 / (2 * s2)) / sqrt(2 * pi * s2) + ep * np.exp(-(y - L) ** 2 / 2) / sqrt(2 * pi)

    pts = [(-12, 12), (L - 12, L + 12)] if L > 24 else [(-12, L + 12)]
    mom = [sum(quad(lambda y: y**n * dens(y), *iv, limit=200)[0] for iv in pts) for n in (0, 1, 2, 3)]
    near(np.abs(np.array(mom) - [1, 0, 1, rho]).max(), 0, 1e-6)
    H = -sum(quad(lambda y: dens(y) * np.log(dens(y) + 1e-300), *iv, limit=200)[0] for iv in pts)
    gap = hg - H
    assert gap > 0 and (prev is None or gap < prev)
    prev = gap
assert prev < 0.01

# 運動エネルギーの分散（例題12-2）
kt = 1.0
dv = lambda v: np.exp(-v * v / 2) / sqrt(2 * pi)
near(quad(lambda v: (v * v / 2 - 0.5) ** 2 * dv(v), -12, 12)[0], 0.5)
near(quad(lambda K: (K - 0.5) ** 2 * 2 * np.exp(-2 * K), 0, 60)[0], 0.25)

# 温度の推定：2準位の系。漸近分散 = k T^2 / C1 (k_B=1, eps=1)
T = 0.8
pT = lambda T: 1 / (1 + np.exp(1 / T))
p1 = pT(T)
dT = (pT(T + eps) - pT(T - eps)) / (2 * eps)
C1 = dT  # C1 = d(eps p)/dT
near(p1 * (1 - p1) / dT**2, T**2 / C1, 1e-6)
# 理想気体の全エネルギー（ガンマ分布）の推定量が下限に等しい
kk = 1500.0
x = rng.gamma(kk, 300.0, size=200000)
rel((x / kk).var(), 300.0**2 / kk, 0.02)
rel(300 * sqrt(2 / 3000), 7.75)

# 演習 A3, B1
x = (sqrt(13) - 1) / 6
pa = np.array([1, x, x * x]) / (1 + x + x * x)
near(pa @ [0, 1, 2], 0.5)
near(np.abs(pa - [0.616, 0.268, 0.116]).max(), 0, 6e-4)
for K in (0.01, 0.7, 6.0):
    st = list(itertools.product([-1, 1], repeat=2))
    w = np.array([np.exp(K * s * t) for s, t in st])
    w /= w.sum()
    Mv = np.array([s + t for s, t in st])
    near(w @ Mv**2, 2 * (1 + np.tanh(K)), 1e-9)

# B4
cnt = {(1, 1): 40, (1, -1): 10, (-1, 1): 20, (-1, -1): 30}
h1, h2, J = log(2 / 3) / 4, log(8 / 3) / 4, log(6) / 4
w = {s: np.exp(h1 * s[0] + h2 * s[1] + J * s[0] * s[1]) for s in cnt}
for s in cnt:
    near(w[s] / sum(w.values()), cnt[s] / 100, 1e-9)
near(h1, -0.101)
near(h2, 0.245)
near(J, 0.448)

# 反例 対ごとには足りても推定できない / C2
S3 = np.array(list(itertools.product([-1, 1], repeat=3)))
six = S3[[len(set(s)) > 1 for s in S3]]
assert len(six) == 6
for i, j in ((0, 1), (0, 2), (1, 2)):
    assert len({(s[i], s[j]) for s in six}) == 4
fval = lambda s: s[0] * s[1] + s[0] * s[2] + s[1] * s[2]
assert {fval(s) for s in six} == {-1}
ll = []
for r in (0, 1, 2, 4):
    w = np.exp(-r * np.array([fval(s) for s in S3]))
    ll.append(r - log(w.sum()))
assert all(np.diff(ll) > 0) and abs(ll[-1] + log(6)) < 1e-4
# 罰則つき: 最大点は等しく負
for gam in (0.1, 1.0):
    obj = lambda J3: -(-J3.sum() - log(sum(np.exp(J3 @ [s[0] * s[1], s[0] * s[2], s[1] * s[2]]) for s in S3)) - gam / 2 * J3 @ J3)
    sol = minimize(obj, rng.normal(size=3), tol=1e-12).x
    assert sol.max() < 0 and np.ptp(sol) < 1e-5

# 隠れた変数
for J13, J23 in ((1.0, 1.0), (1.0, -1.0), (0.4, 0.9)):
    st = list(itertools.product([-1, 1], repeat=2))
    w = np.array([np.cosh(J13 * s + J23 * t) for s, t in st])
    Jp = 0.25 * sum(s * t * log(v) for (s, t), v in zip(st, w))
    near(Jp, 0.5 * log(np.cosh(J13 + J23) / np.cosh(J13 - J23)), 1e-10)
near(0.5 * log(np.cosh(2)), 0.66, 0.005)
# D1: 3個に結ぶ隠れた点は、場が0なら3体の項が出ない
st3 = S3
for hh, zero in ((0.0, True), (0.5, False)):
    v = np.log(2 * np.cosh(hh + st3 @ [0.7, -0.4, 0.9]))
    c3 = (st3.prod(axis=1) @ v) / 8
    assert (abs(c3) < 1e-12) == zero

# D1: 場 g の隠れた点1個（結合 a, b）が作る対の結合の閉じた式
for g, a, b in ((0.0, 1.0, 1.0), (0.5, 0.7, -0.4), (-1.2, 0.3, 0.9)):
    st = list(itertools.product([-1, 1], repeat=2))
    lhs = sum(s * t * log(2 * np.cosh(g + a * s + b * t)) for s, t in st) / 4
    c = np.cosh
    near(lhs, 0.25 * log(c(g + a + b) * c(g - a - b) / (c(g + a - b) * c(g - a + b))), 1e-10)

# 最頻値の相対差 1/a（a = 3N/2）
near(1 / 1.5, 0.67, 0.01)
near(1 / 4.5, 0.22, 0.02)

# B5: 2準位 10000 個で励起 1000 個
x = log(9)
near(1 / x, 0.455, 0.002)
near((1 / x) / (x * sqrt(10000 * 0.1 * 0.9)), 0.0069, 0.01)

# C3: 共通の J の3スピン。最尤と擬似尤度が同じ (1/4)log(3r/(1-r))
fv = np.array([fval(s) for s in S3])
for r in (0.1, 0.25, 0.6, 0.9):
    nll = lambda J: -(J[0] * (4 * r - 1) - log(np.exp(J[0] * fv).sum()))
    Jml = minimize(nll, [0.0], tol=1e-12).x[0]
    near(Jml, 0.25 * log(3 * r / (1 - r)), 1e-5)

    def npl(J):
        tot = 0.0
        for s in S3:
            w = r / 2 if fval(s) == 3 else (1 - r) / 6
            u = J[0] * (s.sum() - s)
            tot += w * np.sum(s * u - np.log(2 * np.cosh(u)))
        return -tot

    near(minimize(npl, [0.0], tol=1e-12).x[0], Jml, 1e-5)
    pr = np.exp(Jml * fv) / np.exp(Jml * fv).sum()
    near(pr @ fv**2 - (pr @ fv) ** 2, 16 * r * (1 - r), 1e-4)

# 情報量の数
assert abs(2.0**100 / 1.27e30 - 1) < 0.01
near(comb(10, 5) / comb(10, 5), 1)
print("check_ch12: OK")
