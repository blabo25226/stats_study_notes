"""第7章の数値・反例・恒等式の検算。乱数は使わない（実験は sim_ch07.py）。

本文の式を写すだけでなく、総当たり・数値の最小化・別の実装（scikit-learn）でも確かめる。
不一致があれば非0で終わる。
"""
import itertools
import math
import sys

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import binom
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

FAIL = []


def chk(name, a, b=True, tol=1e-9):
    if isinstance(b, bool):
        ok = bool(a) == b
    else:
        ok = np.allclose(a, b, atol=tol, rtol=0)
    if not ok:
        FAIL.append(name)
        print("FAIL", name, a, b)


def auc_brute(pos, neg):
    return sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg))


def murphy(q, y):
    q, y = np.asarray(q, float), np.asarray(y, float)
    bs = np.mean((q - y) ** 2)
    rel = res = 0.0
    for v in np.unique(q):
        m = q == v
        rel += m.mean() * (v - y[m].mean()) ** 2
        res += m.mean() * (y[m].mean() - y.mean()) ** 2
    return bs, rel, res, y.mean() * (1 - y.mean())


# ---- 表 tab:07-data
V = [0.1, 0.3, 0.5, 0.7, 0.9]
N = [40, 20, 20, 10, 10]
E = [8, 6, 10, 5, 6]
q = np.concatenate([[v] * n for v, n in zip(V, N)])
y = np.concatenate([[1] * e + [0] * (n - e) for n, e in zip(N, E)])
bs, rel, res, unc = murphy(q, y)
chk("murphy table", [bs, rel, res, unc], [0.222, 0.017, 0.0225, 0.2275])
chk("sklearn brier", brier_score_loss(y, q), 0.222)
chk("constant", np.mean((0.35 - y) ** 2), 0.2275)
ybar_of = {v: e / n for v, n, e in zip(V, N, E)}
g = np.array([ybar_of[v] for v in q])
chk("recal BS", np.mean((g - y) ** 2), 0.205)
chk("murphy identity table", bs, rel - res + unc)
auc = auc_brute(q[y == 1], q[y == 0])
chk("AUC table", auc, 1542.5 / (35 * 65))
chk("AUC sklearn", roc_auc_score(y, q), auc)
chk("AUC approx", auc, 0.678, 5e-4)
pts = [(0, 0)] + [(np.mean(q[y == 0] >= v), np.mean(q[y == 1] >= v)) for v in V[::-1]]
chk("ROC points", np.round(pts, 4),
    [[0, 0], [0.0615, 0.1714], [0.1385, 0.3143], [0.2923, 0.6], [0.5077, 0.7714], [1, 1]], 1e-4)
area = sum((b[0] - a[0]) * (a[1] + b[1]) / 2 for a, b in zip(pts, pts[1:]))
chk("area=AUC", area, auc)
thr = (q > 0.4).astype(float)
chk("threshold AUC", auc_brute(thr[y == 1], thr[y == 0]), (0.6 + 1 - 19 / 65) / 2)
chk("threshold AUC approx", (0.6 + 1 - 19 / 65) / 2, 0.654, 5e-4)


# ---- 決定曲線
def nb(score, t):
    d = score > t
    return np.mean(d & (y == 1)) - t / (1 - t) * np.mean(d & (y == 0))


def seg(t, table):
    for hi, a, b in table:
        if t < hi:
            return a - b * t / (1 - t)


raw_tab = [(0.1, .35, .65), (0.3, .27, .33), (0.5, .21, .19), (0.7, .11, .09), (0.9, .06, .04)]
rec_tab = [(0.2, .35, .65), (0.3, .27, .33), (0.5, .21, .19), (0.6, .06, .04), (2, 0, 0)]
for t in np.arange(0.0137, 0.75, 0.0119):
    chk("fig raw", nb(q, t), seg(t, raw_tab))
    chk("fig recal", nb(g, t), seg(t, rec_tab))
    chk("recal dominates", nb(g, t) >= max(0, (0.35 - t) / (1 - t)) - 1e-12)
    chk("treat all", nb(np.ones_like(q), t), (0.35 - t) / (1 - t))
    if t > 0.55:
        chk("raw negative", nb(q, t) < 0)
chk("NB at .6", nb(q, 0.6), -0.025)

# ---- 採点規則：数値の最小化
brier = lambda e, r: e * (1 - r) ** 2 + (1 - e) * r ** 2
logs = lambda e, r: -e * math.log(r) - (1 - e) * math.log(1 - r)
sph = lambda e, r: 1 - (e * r + (1 - e) * (1 - r)) / math.hypot(r, 1 - r)
for e in [0.03, 0.2, 0.5, 0.7, 0.99]:
    for name, f in [("brier", brier), ("log", logs), ("spherical", sph)]:
        r = minimize_scalar(lambda r: f(e, r), bounds=(1e-9, 1 - 1e-9), method="bounded",
                            options={"xatol": 1e-10}).x
        chk("proper " + name, r, e, 1e-5)
chk("absolute", [0.7 * (1 - 0.7) + 0.3 * 0.7, 0.7 * 0 + 0.3 * 1], [0.42, 0.30])
p_b = sum(binom.pmf(k, 10, 0.7) for k in range(11)
          if k * 0.09 + (10 - k) * 0.49 > k * 0.01 + (10 - k) * 0.81 + 1e-12)
chk("B wins prob", p_b, 10 * 0.7 ** 9 * 0.3 + 0.7 ** 10)
chk("B wins approx", p_b, 0.149, 5e-4)
chk("C/D brier", [(0.98 ** 2 + 0) / 2, 0.7 ** 2], [0.4802, 0.49])
chk("C/D log", [-math.log(0.02) / 2, -math.log(0.3)], [1.956, 1.204], 5e-4)

# ---- 母集団の分解と区分（有限の分布で厳密に）
xp = np.array([0.1, 0.2, 0.15, 0.25, 0.2, 0.1])
eta = np.array([0.05, 0.6, 0.3, 0.9, 0.4, 0.2])
Q = np.array([0.2, 0.2, 0.35, 0.8, 0.55, 0.55])
pi = xp @ eta


def cond(val, key):
    out = np.empty_like(val)
    for k in np.unique(key):
        m = key == k
        out[m] = xp[m] @ val[m] / xp[m].sum()
    return out


W = cond(eta, Q)
score = xp @ (eta * (1 - Q) ** 2 + (1 - eta) * Q ** 2)
varW = xp @ (W - pi) ** 2
chk("pop decomp", score, xp @ (Q - W) ** 2 - varW + pi * (1 - pi))
chk("pop decomp 2", score, xp @ (Q - W) ** 2 + xp @ (eta - W) ** 2 + xp @ (eta * (1 - eta)))
for cut in [[0.5], [0.3, 0.7], []]:
    B = np.searchsorted(cut, Q)
    Qb, WB = cond(Q, B), cond(eta, B)
    chk("bin REL", xp @ (Qb - WB) ** 2 <= xp @ (Q - W) ** 2 + 1e-12)
    chk("bin ECE", xp @ abs(Qb - WB) <= xp @ abs(Q - W) + 1e-12)
    chk("bin RES", xp @ (WB - pi) ** 2 <= varW + 1e-12)
    lhs = score
    ybar = xp @ (eta * (1 - Qb) ** 2 + (1 - eta) * Qb ** 2)
    cross = xp @ ((Q - Qb) * (eta - WB))
    chk("bin identity", lhs, ybar + xp @ (Q - Qb) ** 2 - 2 * cross)
chk("reversed example", [0.5 * (0.2 - 0.8) ** 2 + 0.5 * (0.8 - 0.2) ** 2], [0.36])

# ---- 適合率、立方の変換
ppv = lambda p, a=0.8, b=0.1: p * a / (p * a + (1 - p) * b)
chk("ppv", [ppv(.5), ppv(.1), ppv(.01)], [0.889, 0.471, 0.075], 5e-4)
chk("cube BS", 0.16 + 0.5 * (0.192 ** 2 + 0.288 ** 2), 0.220, 5e-4)
chk("cube BS direct", 0.5 * (0.2 * (1 - .008) ** 2 + 0.8 * .008 ** 2)
    + 0.5 * (0.8 * (1 - .512) ** 2 + 0.2 * .512 ** 2), 0.16 + 0.5 * (0.192 ** 2 + 0.288 ** 2))
chk("t=.6 gain in cFN", 0.5 * (0.8 - 0.2 * 1.5), 0.25)


# ---- 事前確率の補正
def shift(e, ptr, p):
    w1, w0 = p / ptr, (1 - p) / (1 - ptr)
    return w1 * e / (w1 * e + w0 * (1 - e))


chk("shift ex", shift(0.8, 0.5, 0.1), 4 / 13)
chk("shift thr", shift(0.9, 0.5, 0.1), 0.5)
# 2群の有限の分布から直接ベイズの定理で確かめる
f1 = np.array([0.5, 0.3, 0.2, 0.0])
f0 = np.array([0.1, 0.2, 0.3, 0.4])
for ptr, p in [(0.5, 0.05), (0.2, 0.7)]:
    etr = ptr * f1 / (ptr * f1 + (1 - ptr) * f0)
    chk("shift bayes", shift(etr, ptr, p), p * f1 / (p * f1 + (1 - p) * f0))
chk("covariate", [0.5 * 0.1 + 0.5 * 0.7, 0.9 * 0.1 + 0.1 * 0.7], [0.4, 0.16])
chk("covariate wrong", shift(0.7, 0.4, 0.16), 0.4)
chk("covariate cond", [0.5 * 0.7 / 0.4, 0.1 * 0.7 / 0.16], [0.875, 0.4375])

# ---- ECE
k = np.arange(11)
e10 = sum(binom.pmf(k, 10, 0.5) * abs(k / 10 - 0.5))
chk("ece n=10", e10, 1260 / 10240)
chk("ece n=10 approx", e10, 0.123, 5e-4)


def ece_exact(n, M):
    tot = 0.0
    for m in range(M):
        r = (m + 0.5) / M
        nm = np.arange(n + 1)
        w = binom.pmf(nm, n, 1 / M)
        for i in nm[w > 1e-13]:
            s = np.arange(i + 1)
            tot += w[i] * float(binom.pmf(s, i, r) @ np.abs(s - i * r))
    return tot / n


vals = [ece_exact(100, 10), ece_exact(1000, 10)]
chk("ece exact", vals, [0.100, 0.032], 5e-4)


def ece_merged(n, M):
    """Q は10の中点を等確率（固定）。区分だけを M 個にまとめる。1件の寄与の分布を畳み込む。"""
    tot = 0.0
    for m in range(M):
        p = np.zeros(41)  # (Y-Q)*20 の分布（添字 20 が 0）
        for j in range(10):
            a = 2 * j + 1
            if j * M // 10 == m:
                p[40 - a] += 0.1 * a / 20
                p[20 - a] += 0.1 * (1 - a / 20)
            else:
                p[20] += 0.1
        L = 40 * n + 1
        size = 1 << L.bit_length()
        d = np.fft.irfft(np.fft.rfft(p, size) ** n, size)[:L]
        tot += np.abs(np.arange(L) - 20 * n) @ d / 20
    return tot / n


chk("ece merged", [ece_merged(100, M) for M in (1, 2, 5)], [0.033, 0.046, 0.071], 5e-4)
chk("ece merged = exact at M=10", ece_merged(100, 10), vals[0])
chk("ece exact 6digits", vals[:2], [0.100325, 0.031624], 5e-7)
chk("ece bound", vals[0] <= 0.5 * math.sqrt(10 / 100))


# ---- 温度の最尤推定量
def ll(b, z, yy):
    return float(np.sum(yy * b * z - np.logaddexp(0, b * z)))


z = np.array([2.0, 1.0, -0.5, -1.5, 0.7, -0.2])
yy = np.array([1, 0, 1, 0, 1, 0])
d = (2 * yy - 1) * z
chk("both signs", (d > 0).any() and (d < 0).any())
bh = minimize_scalar(lambda b: -ll(b, z, yy), bounds=(-50, 50), method="bounded",
                     options={"xatol": 1e-10}).x
chk("score zero", np.sum(z * (yy - 1 / (1 + np.exp(-bh * z)))), 0, 1e-6)
chk("sign rule", (bh > 0) == (np.sum(z * (yy - 0.5)) > 0))
chk("ll two forms", ll(0.7, z, yy), -np.sum(np.log1p(np.exp(-0.7 * d))))
zsep = np.array([1.0, 2.0, -1.0])
ysep = np.array([1, 1, 0])
v = [ll(b, zsep, ysep) for b in np.linspace(-5, 30, 100)]
chk("separated increasing", all(np.diff(v) > 0))


# ---- 単調回帰
def pava(v, w):
    blocks = []
    for vi, wi in zip(v, w):
        blocks.append([vi, wi, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            b2, b1 = blocks.pop(), blocks.pop()
            blocks.append([(b1[0] * b1[1] + b2[0] * b2[1]) / (b1[1] + b2[1]), b1[1] + b2[1], b1[2] + b2[2]])
    return np.concatenate([[b[0]] * b[2] for b in blocks])


def check_iso(tag, x, yv, expected, a0, a1):
    yv = np.array(yv, float)
    m = pava(yv, np.ones(len(yv)))
    chk(tag + " pava", m, expected)
    chk(tag + " sklearn", IsotonicRegression().fit(x, yv).predict(x), m)
    cons = [{"type": "ineq", "fun": lambda u, i=i: u[i + 1] - u[i]} for i in range(len(yv) - 1)]
    r = minimize(lambda u: np.sum((yv - u) ** 2), np.full(len(yv), yv.mean()), constraints=cons,
                 method="SLSQP", options={"ftol": 1e-12, "maxiter": 500})
    chk(tag + " SLSQP", r.x, m, 1e-4)
    pos, neg = yv == 1, yv == 0
    chk(tag + " AUC before", auc_brute(x[pos], x[neg]), a0)
    mr = np.round(m, 12)
    chk(tag + " AUC after", auc_brute(mr[pos], mr[neg]), a1)


x8 = np.array([.1, .2, .35, .5, .6, .7, .8, .9])
check_iso("ex", x8, [0, 1, 0, 0, 1, 1, 0, 1], [0] + [1 / 3] * 3 + [2 / 3] * 3 + [1], 11 / 16, 13 / 16)
x7 = np.arange(1, 8) / 10
check_iso("B5", x7, [1, 0, 0, 1, 0, 1, 1], [1 / 3] * 3 + [.5] * 2 + [1] * 2, 2 / 3, 19 / 24)

# ---- 演習
qa = np.array([0.8, 0.6, 0.3, 0.1])
ya = np.array([1, 0, 1, 0])
chk("A1 brier", np.mean((qa - ya) ** 2), 0.225)
chk("A1 log", -np.mean(ya * np.log(qa) + (1 - ya) * np.log(1 - qa)), 0.6122, 1e-4)
pos, neg = [.9, .6, .6, .3], [.6, .4, .2, .1, .1]
chk("A2 AUC", auc_brute(pos, neg), 0.85)
allv = sorted(pos + neg)
r1 = sum(np.mean([i + 1 for i, a in enumerate(allv) if a == v]) for v in pos)
chk("A2 ranksum", [r1, r1 - 10], [27, 17])
tp, fp = sum(a > .5 for a in pos), sum(a > .5 for a in neg)
chk("A2 recall precision", [tp / 4, tp / (tp + fp)], [0.75, 0.75])
chk("A3", [0.18 - 0.24 / 9, (0.2 - 0.1) / 0.9], [0.15333333, 0.11111111], 1e-7)
chk("B2", [shift(.9, .5, .02), .2 * .98 / .5 / (.02 / .5 * .8 + .2 * .98 / .5)], [9 / 58, 49 / 53])
chk("B2 thr back", shift(49 / 53, .5, .02), 0.2)
qb = [.2] * 50 + [.5] * 30 + [.9] * 20
yb = [1] * 5 + [0] * 45 + [1] * 18 + [0] * 12 + [1] * 16 + [0] * 4
chk("B3", murphy(qb, yb), [0.159, 0.01, 0.0889, 0.2379])
qq = np.array([.2, .5, .8])
ww = np.array([.3, .3, .9])
chk("B4 moments", [np.mean(ww - qq), np.mean((ww - qq) * qq)], [0, 0])
chk("B4 rel var", [np.mean((ww - qq) ** 2), np.var(ww)], [0.02, 0.08])
# B6
e4 = np.mean([abs(sum(c) / 4 - .5) for c in itertools.product([0, 1], repeat=4)])
e22 = np.mean([(abs(sum(c[:2]) / 2 - .5) + abs(sum(c[2:]) / 2 - .5)) / 2
               for c in itertools.product([0, 1], repeat=4)])
chk("B6", [e4, e22], [3 / 16, 1 / 4])
# C2
pq = {0.8: 0.5, 0.2: 0.5}
c1 = pq[.8] * .8 / .5
c0 = pq[.8] * .2 / .5
chk("C2 cond", [c1, c0], [.8, .2])
pn8 = .1 * c1 + .9 * c0
w8, w2 = .1 * c1 / pn8, .1 * (1 - c1) / (1 - pn8)
chk("C2 new", [pn8, w8, w2], [.26, 4 / 13, 1 / 37])
chk("C2 matches shift", [shift(.8, .5, .1), shift(.2, .5, .1)], [w8, w2])
bsq = pn8 * (w8 * .2 ** 2 + (1 - w8) * .8 ** 2) + (1 - pn8) * (w2 * .8 ** 2 + (1 - w2) * .2 ** 2)
bsg = pn8 * w8 * (1 - w8) + (1 - pn8) * w2 * (1 - w2)
chk("C2 BS", [bsq, bsg, bsq - bsg], [0.16, 0.0748, 0.0852], 5e-5)
chk("C2 NB", pn8 * w8 - pn8 * (1 - w8), -0.10)
chk("C2 AUC", c1 * (1 - c0) + .5 * (c1 * c0 + (1 - c1) * (1 - c0)), 0.8)
chk("C2 PPV", [pq[.8] * .8 / pq[.8], w8], [.8, 4 / 13])
# C1 の分解（対数損失、有限の分布）
G = lambda e: -e * np.log(e) - (1 - e) * np.log(1 - e)
lhs = xp @ (-(eta * np.log(Q) + (1 - eta) * np.log(1 - Q)))
kl = xp @ (W * np.log(W / Q) + (1 - W) * np.log((1 - W) / (1 - Q)))
chk("C1 log", lhs, kl - (G(pi) - xp @ G(W)) + G(pi))
# C3: すべてのスコアの順序（同点を含む）を総当たり
m4 = np.array([0.1, 0.4, 0.3, 0.2])
e4v = np.array([0.0, 0.2, 0.7, 0.7])
f1v = m4 * e4v / (m4 @ e4v)
f0v = m4 * (1 - e4v) / (m4 @ (1 - e4v))


def theta(s):
    return sum(f1v[i] * f0v[j] * ((s[i] > s[j]) + .5 * (s[i] == s[j])) for i in range(4) for j in range(4))


best = theta(e4v)
for s in itertools.product(range(4), repeat=4):
    t = theta(s)
    chk("C3 max", t <= best + 1e-12)
    cond_eq = all(e4v[i] == e4v[j] or (s[i] - s[j]) * (e4v[i] - e4v[j]) > 0
                  for i in range(4) for j in range(4))
    chk("C3 equality", (abs(t - best) < 1e-12) == cond_eq)

# ---- 仮定を外した例と端の場合
s0, s1 = [1, 2, 3], [2, 3, 1]
chk("auc dependent theta", sum((b > a) + .5 * (a == b) for a, b in zip(s0, s1)) / 3, 2 / 3)
pts = [(0, 0)] + [(np.mean([x >= k for x in s0]), np.mean([x >= k for x in s1])) for k in (3, 2, 1)]
chk("auc dependent area", sum((c - a) * (b + d) / 2 for (a, b), (c, d) in zip(pts, pts[1:])), 0.5)
qm = np.array([0.2] * 5 + [0.8] * 5)
ym = np.array([1, 1, 1, 1, 0, 1, 0, 0, 0, 0])
chk("merged bin BS", np.mean((ym - qm) ** 2), 0.52)
chk("merged bin formula", (qm.mean() - ym.mean()) ** 2 + ym.mean() * (1 - ym.mean()), 0.25)
ll = lambda d, b: -sum(math.log1p(math.exp(-b * v)) for v in d)
bs = np.linspace(-3, 3, 61)
chk("temp nonpositive d", np.all(np.diff([ll([0, -1, -2], b) for b in bs]) < 0))
chk("temp zero d", np.ptp([ll([0, 0], b) for b in bs]), 0)
# 端の S(0,0)=G(0)（G(q)=sqrt(q)+1-q, 端で傾きが無限大の凹関数）
G = lambda q: math.sqrt(q) + 1 - q
dG = lambda q: 0.5 / math.sqrt(q) - 1
chk("concave end S(0,q)", G(1e-12) - 1e-12 * dG(1e-12), G(0), 1e-5)
for r in [0.01, 0.3, 0.9]:
    for e in [0, 0.2, 0.5, 1]:
        chk("concave tangent", G(r) + dG(r) * (e - r) >= G(e) - 1e-12)

if FAIL:
    print(len(FAIL), "failures")
    sys.exit(1)
print("check_ch07: all assertions passed")
