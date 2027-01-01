"""第16章の本文と解答の数値・反例・恒等式の検算。不一致なら AssertionError で非0終了する。"""
import itertools
import math

import numpy as np
from scipy import integrate
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit, comb
from scipy.stats import norm, t as tdist, binom

rng = np.random.default_rng(16)


def close(a, b, tol):
    assert abs(a - b) <= tol, (a, b, tol)


def meta(y, s2, t2=None):
    y, s2 = np.asarray(y, float), np.asarray(s2, float)
    K = len(y)
    w = 1 / s2
    mf = (w * y).sum() / w.sum()
    Q = (w * (y - mf) ** 2).sum()
    if t2 is None:
        t2 = max(0.0, (Q - (K - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    ws = 1 / (s2 + t2)
    m = (ws * y).sum() / ws.sum()
    q = (ws * (y - m) ** 2).sum() / (K - 1)
    return dict(Q=Q, t2=t2, m=m, S=ws.sum(), q=q)


# ---- 16.1 冒頭の例 ----
r = meta([0.10, 0.35, 0.60], [0.04] * 3)
close(r["Q"], 3.125, 1e-12); close(r["t2"], 0.0225, 1e-12); close(r["m"], 0.35, 1e-12); close(r["q"], 1.0, 1e-12)
se = math.sqrt(1 / r["S"])
close(se, 0.14434, 1e-5); close(r["m"] / se, 2.425, 1e-3)
close(tdist.isf(0.025, 2), 4.303, 5e-4)
close(4.303 * se, 0.621, 5e-4)
# 別の方法：同じ分散なら HKSJ は1標本の t 統計量
y = np.array([0.10, 0.35, 0.60])
close(r["m"] / math.sqrt(r["q"] / r["S"]), y.mean() / math.sqrt(y.var(ddof=1) / 3), 1e-12)
# 狭くなる例
r = meta([0.10, 0.12, 0.14], [0.04] * 3)
close(r["t2"], 0, 0); close(r["q"], 0.01, 1e-12)
close(4.303 * math.sqrt(r["q"] / r["S"]), 0.0497, 5e-5)
close(1.96 * math.sqrt(1 / r["S"]), 0.2263, 5e-4)
close((1.96 / 4.303) ** 2, 0.2075, 1e-4)

# 定理の直交分解の恒等式（乱数の重み・データ）
for K in (2, 3, 7):
    v = rng.uniform(0.1, 2, K); c = 3.7; w = c / v; mu = 0.3
    yy = mu + np.sqrt(v) * rng.standard_normal(K)
    z = np.sqrt(w / c) * (yy - mu)
    u = np.sqrt(w / w.sum())
    m = (w * yy).sum() / w.sum(); q = (w * (yy - m) ** 2).sum() / (K - 1)
    close((m - mu) / math.sqrt(q / w.sum()), (u @ z) / math.sqrt((z @ z - (u @ z) ** 2) / (K - 1)), 1e-9)

# 反例：分散は等しいのに重みが (1,9)
def cauchy_tail(loc, sc, c):
    return 1 - (math.atan((c - loc) / sc) - math.atan((-c - loc) / sc)) / math.pi


c1 = tdist.isf(0.025, 1)
close(c1, 12.706, 5e-4)
size = cauchy_tail(-4 / 3, 5 / 3, c1)
close(size, 0.0842, 5e-4)
e = rng.standard_normal((2_000_000, 2))
m = (e[:, 0] + 9 * e[:, 1]) / 10
q = (e[:, 0] - m) ** 2 + 9 * (e[:, 1] - m) ** 2
sim = np.mean(np.abs(m) / np.sqrt(q / 10) > c1)
close(sim, size, 4 * math.sqrt(size * (1 - size) / len(e)))
# 重みを定数倍まで合わせれば 0.05
close(cauchy_tail(0, 1, c1), 0.05, 1e-6)

# ---- I^2 ----
close(0.04 / (0.04 + 0.36), 0.1, 1e-12); close(0.04 / 0.044, 0.909, 5e-4)
for s in (1e-2, 1e-4, 1e-6):
    yy = np.array([0.3, -0.1, 0.25]) + s * np.array([1.0, -0.5, 0.2])
    Q = meta(yy, [s * s] * 3)["Q"]
    assert (Q - 2) / Q > 1 - 4 * (s / 0.2) ** 2

# ---- 0 のある表 ----
def cc(rt, nt, rc, nc, c):
    a, b, cc_, d = rt + c, nt - rt + c, rc + c, nc - rc + c
    return math.log(a * d / (b * cc_)), 1 / a + 1 / b + 1 / cc_ + 1 / d


for c, yv, vv in ((0.5, -2.414, 2.332), (0.1, -3.935, 10.355), (0.01, -6.215, 100.36)):
    y_, v_ = cc(0, 20, 4, 20, c)
    close(y_, yv, 2e-3); close(v_, vv, 5e-3)
close(cc(0, 20, 4, 20, 0.5)[0] / math.sqrt(cc(0, 20, 4, 20, 0.5)[1]), -1.58, 5e-3)
close(cc(0, 20, 4, 20, 0.1)[0] / math.sqrt(cc(0, 20, 4, 20, 0.1)[1]), -1.22, 5e-3)


def hyp(r_, s, n1, n0, theta):
    lo, hi = max(0, s - n0), min(n1, s)
    w = {k: comb(n1, k) * comb(n0, s - k) * math.exp(theta * k) for k in range(lo, hi + 1)}
    return w[r_] / sum(w.values())


close(hyp(0, 4, 20, 20, 0), 4845 / 91390, 1e-12)
assert hyp(0, 4, 20, 20, -20) > 0.9999999
assert all(hyp(0, 4, 20, 20, a) < hyp(0, 4, 20, 20, a - 0.5) for a in range(-3, 4))
close(hyp(0, 0, 20, 20, 1.3), 1, 0)
close(cc(0, 20, 0, 20, 0.5)[0], 0, 1e-15)
close(cc(0, 10, 0, 30, 0.5)[0], math.log(61 / 21), 1e-12)  # 群の大きさが違うと 0 でもない
# s を与えた後の theta の分布は N(mu, tau^2) ではない
th = np.linspace(-8, 8, 4001)
prior = norm.pdf(th, 0, 1)
n1 = n0 = 10; alpha = -2.0
ps = sum(binom.pmf(k, n1, expit(alpha + th)) * binom.pmf(2 - k, n0, expit(alpha)) for k in range(3))
post = prior * ps; post /= post.sum()
pm = float((post * th).sum())
close(pm, -0.268, 0.001)

# ---- ネットワーク ----
# 多群：独立な治療ごとの変量効果
tau2 = 0.7
u = math.sqrt(tau2 / 2) * rng.standard_normal((1_000_000, 3))
d1, d2 = u[:, 1] - u[:, 0], u[:, 2] - u[:, 0]
close(np.corrcoef(d1, d2)[0, 1], 0.5, 0.004)
B = np.array([[-1, 1, 0], [-1, 0, 1], [0, -1, 1]], float)  # AB, AC, BC
v = np.array([0.04, 0.09, 0.05]); y = np.array([0.2, 0.7, 0.3])
L = B.T @ np.diag(1 / v) @ B
d = np.linalg.pinv(L) @ B.T @ (y / v)
cAB = np.array([-1, 1, 0.0])
close(cAB @ d, 0.24444, 1e-5)
close(cAB @ np.linalg.pinv(L) @ cAB, 1 / (1 / 0.04 + 1 / 0.14), 1e-12)
close(cAB @ np.linalg.pinv(L) @ cAB, 0.031111, 1e-6)
# 別の方法：最小2乗を A=0 と固定して解く
X = B[:, 1:]; W = np.diag(1 / v)
dd = np.linalg.solve(X.T @ W @ X, X.T @ W @ y)
close(dd[0], cAB @ d, 1e-12); close(np.linalg.inv(X.T @ W @ X)[0, 0], 0.031111, 1e-6)
close(y[1] - y[0] - y[2], 0.2, 1e-12); close(v.sum(), 0.18, 1e-12)

# 推移性の反例（平均の差）
dab = lambda x: 1 + x
dac = lambda x: 2 + 3 * x
E = lambda f, p: (1 - p) * f(0) + p * f(1)
ind = E(dac, 0.8) - E(dab, 0.2)
close(ind, 3.2, 1e-12)
close(E(lambda x: dac(x) - dab(x), 0.2), 1.4, 1e-12); close(E(lambda x: dac(x) - dab(x), 0.8), 2.6, 1e-12)


def mlor(p1):
    pa = (1 - p1) * expit(-2) + p1 * expit(1)
    pb = (1 - p1) * expit(-1) + p1 * expit(2)
    return logit(pb) - logit(pa)


close(mlor(0), 1, 1e-12); close(mlor(0.5), 0.6035, 5e-4)

# ---- SUCRA ----
def sucra_exact(m, s, N=400_000):
    g = np.random.default_rng(3).standard_normal((N, len(m)))
    x = np.array(m) + np.array(s) * g
    T = len(m)
    rank = 1 + (x[:, :, None] < x[:, None, :]).sum(2)  # 大きいほど良い
    a = [sum((rank[:, t] <= r).mean() for r in range(1, T)) / (T - 1) for t in range(T)]
    b = [sum(norm.cdf((m[t] - m[s_]) / math.hypot(s[t], s[s_])) for s_ in range(T) if s_ != t) / (T - 1) for t in range(T)]
    close(max(abs(np.array(a) - np.array(b))), 0, 0.004)
    return b, (rank == 1).mean(0)


b1, _ = sucra_exact([0, 0.01, 0.02], [0.001] * 3)
b2, _ = sucra_exact([0, 1, 2], [0.1] * 3)
assert np.allclose(b1, b2, atol=1e-9) and np.allclose(b2, [0, 0.5, 1], atol=1e-9)
b3, best = sucra_exact([0.0, 0.1, -0.2], [0.05, 0.05, 2.0])
print("SUCRA", np.round(b3, 3), "P(best)", np.round(best, 3))
close(b3[0], 0.309, 2e-3); close(b3[1], 0.74, 2e-3); close(b3[2], 0.450, 2e-3)
close(best[2], 0.440, 3e-3); close(best[1], 0.517, 3e-3)

# ---- 出版バイアス ----
def pub_mean(theta, s, z=1.96, pi=0.0):
    a = z - theta / s
    return theta + (1 - pi) * s * norm.pdf(a) / (pi + (1 - pi) * norm.sf(a))


for theta, s, pi in itertools.product((-0.2, 0, 0.3), (0.05, 0.2), (0.0, 0.3)):
    w = lambda x: norm.pdf(x, theta, s) * (1.0 if x > 1.96 * s else pi)
    cut = 1.96 * s; lo, hi = min(theta - 12 * s, cut - 1), max(theta + 12 * s, cut + 1)
    num = integrate.quad(lambda x: x * w(x), lo, cut)[0] + integrate.quad(lambda x: x * w(x), cut, hi)[0]
    den = integrate.quad(w, lo, cut)[0] + integrate.quad(w, cut, hi)[0]
    close(num / den, pub_mean(theta, s, pi=pi), 1e-6)
close(pub_mean(0, 0.2), 0.4676, 5e-4); close(pub_mean(0.2, 0.2), 0.499, 1e-3); close(pub_mean(0.2, 0.05), 0.2025, 5e-4)
ss = np.linspace(0.01, 2, 400)
for theta in (0.0, 0.2, 1.0):
    assert np.all(np.diff(pub_mean(theta, ss) - theta) >= -1e-14)


# オッズ比の漏斗：全列挙
def enum(n, pt, pc):
    Y, V, P = [], [], []
    for rt in range(n + 1):
        for rc in range(n + 1):
            y_, v_ = cc(rt, n, rc, n, 0.5)
            Y.append(y_); V.append(math.sqrt(v_)); P.append(binom.pmf(rt, n, pt) * binom.pmf(rc, n, pc))
    Y, V, P = map(np.array, (Y, V, P))
    Ey, Ev = P @ Y, P @ V
    cov = P @ ((Y - Ey) * (V - Ev))
    corr = cov / math.sqrt((P @ (Y - Ey) ** 2) * (P @ (V - Ev) ** 2))
    med_cut = 1.0
    big = V > med_cut
    return Ey, corr, (P[big] @ Y[big]) / P[big].sum(), (P[~big] @ Y[~big]) / P[~big].sum(), P[big].sum()


for args in ((20, 0.1, 0.2), (20, 0.2, 0.2)):
    print("OR funnel", args, [round(float(x), 4) for x in enum(*args)])
e_ = enum(20, 0.1, 0.2)
close(e_[0], -0.790, 1e-3); close(e_[1], -0.478, 1e-3)
close(enum(20, 0.2, 0.2)[1], 0, 1e-12)
close(e_[2], -1.169, 1e-3); close(e_[3], -0.603, 1e-3); close(e_[4], 0.331, 1e-3)

# ---- 診断精度 ----
se_ = [norm.cdf(2 - c) for c in (0.5, 1.5)]; sp_ = [norm.cdf(c) for c in (0.5, 1.5)]
close(np.cov(se_, sp_, bias=True)[0, 1], -0.01461, 2e-5)
both = [norm.cdf(d_ / 2) for d_ in (1, 3)]
assert np.var(both) > 0
# 周辺共分散（全列挙）
ses, sps, n1, n0 = [0.9, 0.7], [0.6, 0.8], 7, 5
ex = ey = exy = 0
for a, b in zip(ses, sps):
    mx = sum(k / n1 * binom.pmf(k, n1, a) for k in range(n1 + 1))
    my = sum(k / n0 * binom.pmf(k, n0, b) for k in range(n0 + 1))
    ex += mx / 2; ey += my / 2; exy += mx * my / 2
close(exy - ex * ey, np.cov(ses, sps, bias=True)[0, 1], 1e-12)

# ---- 演習 ----
# A1
r = meta([0.2, 0.4, 0.9], [0.09, 0.09, 0.09])
close(r["Q"], 2.889, 1e-3); close(r["t2"], 0.04, 1e-12); close(r["m"], 0.5, 1e-12); close(r["q"], 1, 1e-12)
close(math.sqrt(1 / r["S"]), 0.20817, 1e-5); close(0.5 / 0.20817, 2.402, 1e-3)
close(4.303 * 0.20817, 0.896, 1e-3)
# A2
close(0.02 / (0.02 + 0.08), 0.2, 1e-12); close(0.02 / 0.025, 0.8, 1e-12)
# A3
close(0.30 + 0.20, 0.50, 1e-12); close(0.02 + 0.03, 0.05, 1e-12)
a3 = meta([0.80, 0.50], [0.05, 0.05], t2=0.0)
close(a3["m"], 0.65, 1e-12); close(1 / a3["S"], 0.025, 1e-12)
close(0.80 - 0.50, 0.30, 1e-12); close(0.02 + 0.03 + 0.05, 0.10, 1e-12); close(0.30 / math.sqrt(0.10), 0.95, 5e-3)
# A4
close(pub_mean(0.0, 0.3), 0.701, 2e-3)
# B1 : DL の切断なし版で q=1（一般の分散ではずれる）
r = meta([0.0, 0.5, 1.4], [0.04, 0.04, 0.04]); close(r["q"], 1, 1e-12)
r = meta([0.0, 0.5, 1.4], [0.01, 0.04, 0.25]); assert r["t2"] > 0 and abs(r["q"] - 1) > 1e-3
close(meta([0.0, 0.5, 1.4], [0.01, 0.04, 0.25], t2=0.0)["m"], 0.140, 5e-4)
close(r["Q"], 11.55, 5e-3); close(r["t2"], 0.205, 5e-4); close(r["q"], 1.46, 5e-3)
ws_ = 1 / (np.array([0.01, 0.04, 0.25]) + 0.20533)
assert np.allclose(ws_, [4.644, 4.076, 2.196], atol=5e-4)
close(r["S"], 10.916, 1e-3); close(r["m"], 0.468, 5e-4); close(2 * r["q"], 2.929, 1e-3)
print("B1 hetero q", r["q"])
# B2 : tau^2=0 の K=2 の HKSJ
K2 = meta([0.0, 0.4], [0.01, 0.04], t2=0.0)
close(K2["q"], (0.4 ** 2) / 0.05, 1e-12)
cut_ = (1.96 / 12.706) ** 2
close(cut_, 0.0238, 5e-5); close(math.sqrt(cut_), 0.154, 5e-4)
close(2 * norm.cdf(math.sqrt(cut_)) - 1, 0.12, 5e-3)
# B3 : 星型は任意の値が作れる
Bs = np.array([[-1, 1, 0, 0], [-1, 0, 1, 0], [-1, 0, 0, 1]], float)
assert np.linalg.matrix_rank(Bs) == 3
Bc = np.vstack([Bs, [0, -1, 1, 0]]); assert np.linalg.matrix_rank(Bc) == 3 and Bc.shape[0] - 3 == 1
# 三角形の有効抵抗
close(1 / (1 / 1 + 1 / 2), 2 / 3, 1e-12)
# B4 : 閾値の式
a_, b_ = 2.0, 1.0
for c_ in (0.3, 1.1):
    close(logit(expit(a_ - c_)) + logit(expit(c_)), a_, 1e-12)
# C1 : 重みが誤っているとき
for r_ in (1, 4, 9):
    loc, sc = (1 - r_) / (2 * math.sqrt(r_)), (1 + r_) / (2 * math.sqrt(r_))
    z = rng.standard_normal((1_000_000, 2))
    T = (z[:, 0] + r_ * z[:, 1]) / (math.sqrt(r_) * np.abs(z[:, 0] - z[:, 1]))
    pred = cauchy_tail(loc, sc, c1)
    close(np.mean(np.abs(T) > c1), pred, 4 * math.sqrt(pred * (1 - pred) / len(z)) + 1e-9)
    print("C1", r_, round(pred, 4))
# 全ての r>1 で 0.05 を超える
for r_ in (1.01, 2, 9, 100):
    assert cauchy_tail((1 - r_) / (2 * math.sqrt(r_)), (1 + r_) / (2 * math.sqrt(r_)), c1) > 0.05
# C2 : 2 群の条件つき尤度と全尤度
close(hyp(1, 1, 1, 1, 0.8), math.exp(0.8) / (1 + math.exp(0.8)), 1e-12)
# C2(c) : 正確な値 E[pg]/E[g] と超幾何・正規の値 E[p] の大小
for al in (-2.0, 0.0, 2.0):
    for mu_c in (-1.0, 0.3, 2.0):
        dens = norm.pdf(th, mu_c, 1.0)
        g_ = expit(al) * (1 - expit(al + th)) + expit(al + th) * (1 - expit(al))
        diff = (dens * expit(th) * g_).sum() / (dens * g_).sum() - (dens * expit(th)).sum() / dens.sum()
        if al == 0:
            close(diff, 0, 1e-12)
        else:
            assert diff * al < 0 and abs(diff) > 1e-3, (al, mu_c, diff)
# 多群の試験：比較の共分散の逆行列は、コンダクタンス w_a w_b / S の回路網になる
for n_arm in (3, 4, 6):
    s2a = rng.uniform(0.02, 1.0, n_arm); wa = 1 / s2a
    C = np.hstack([-np.ones((n_arm - 1, 1)), np.eye(n_arm - 1)])
    Lm = C.T @ np.linalg.inv(C @ np.diag(s2a) @ C.T) @ C
    assert np.allclose(Lm, np.diag(wa) - np.outer(wa, wa) / wa.sum())
print("ALL OK")

# ---- 追加：等分散の3つの方法と、そのときの過誤 ----
def size_dl(K, s2, t2):
    v = s2 + t2
    z = 1.96
    f = lambda w: 2 * norm.sf(z * max(math.sqrt(s2 / v), math.sqrt(w / (K - 1)))) * chi2.pdf(w, K - 1)
    cut = (K - 1) * s2 / v
    return integrate.quad(f, 0, cut)[0] + integrate.quad(f, cut, np.inf)[0]


from scipy.stats import chi2
p3 = size_dl(3, 0.05, 0.05); p10 = size_dl(10, 0.05, 0.05)
print("size DL equal var", round(p3, 4), round(p10, 4))
g = np.random.default_rng(5).standard_normal((1_000_000, 3)) * math.sqrt(0.1)
mu_, s_ = g.mean(1), g.std(1, ddof=1)
close(np.mean(np.abs(mu_) * math.sqrt(3) > 1.96 * np.maximum(math.sqrt(0.05), s_)), p3, 0.001)
assert 0.05 < p10 < p3
# 0/20 対 4/20 の条件つき尤度
for th_, v_ in ((0, 0.053), (-1, 0.250), (-2, 0.560)):
    close(hyp(0, 4, 20, 20, th_), v_, 1e-3)
from scipy.optimize import brentq
up = brentq(lambda a: hyp(0, 4, 20, 20, a) - 0.025, -1, 3)
print("upper bound theta", round(up, 3))
# 図の例のラプラシアン
close(np.abs(L - np.array([[25 + 100 / 9, -25, -100 / 9], [-25, 45, -20], [-100 / 9, -20, 20 + 100 / 9]])).max(), 0, 1e-9)
rhs = B.T @ (y / v)
close(np.abs(rhs - np.array([-(5 + 70 / 9), -1, 6 + 70 / 9])).max(), 0, 1e-9)
sol = np.linalg.solve(L[1:, 1:], rhs[1:])
close(sol[0], 0.24444, 1e-5); close(sol[1], 0.6, 1e-9); close(np.linalg.det(L[1:, 1:]), 1000, 1e-6)
close(np.linalg.inv(L[1:, 1:])[0, 0], 0.031111, 1e-6)
# 漏斗：r_C=4 を固定したときの y と標準誤差
for rt_, yy_, se_v in ((0, -2.41, 1.53), (2, -0.70, 0.86), (4, 0.0, 0.75)):
    a_, b_ = cc(rt_, 20, 4, 20, 0.5)
    close(a_, yy_, 5e-3); close(math.sqrt(b_), se_v, 5e-3)
# 要約曲線の2つの回帰
s1_, s2_, rho_ = 1.0, 0.8, -0.6
close(rho_ * s1_ / s2_, -0.75, 1e-12); close(s1_ / (rho_ * s2_), -2.0833, 1e-4)
print("ALL OK 2")

# ---- 追加：例題（研究内分散が不揃い） ----
r = meta([0.9, 0.3, 0.3], [0.04, 0.04, 0.16])
print("reidai", r, 1 / math.sqrt(r["S"]))
close(r["Q"], 5.0, 1e-9)
close(r["m"], 0.538, 5e-4); close(r["q"], 0.835, 1e-3); close(1 / math.sqrt(r["S"]), 0.227, 5e-4)
close(r["m"] * math.sqrt(r["S"]), 2.37, 5e-3); close(4.303 * math.sqrt(r["q"] / r["S"]), 0.893, 1e-3)
W = np.array([25, 25, 6.25]); close(W.sum(), 56.25, 0)
close(r["t2"], 3 / (56.25 - (625 + 625 + 39.0625) / 56.25), 1e-12)
close(r["t2"], 0.09, 1e-12)
close(pub_mean(0, 0.2, pi=0.2), 0.0425, 1e-3)
