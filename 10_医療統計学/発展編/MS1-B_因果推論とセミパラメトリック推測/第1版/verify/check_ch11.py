"""第11章の数値・有限の反例・恒等式の確認。不一致なら非0で終わる。

本文の式を写すのではなく、潜在結果と潜在型を全部列挙した分布、重みつき最小二乗、
数値積分、行列の直接計算などの別の方法で同じ値を出す。
"""
from __future__ import annotations

import itertools
import math
from fractions import Fraction as F

import numpy as np
from scipy import integrate
from scipy.stats import norm

FAIL = []


def ok(name, cond):
    if not cond:
        FAIL.append(name)


def close(name, a, b, tol=1e-9):
    ok(f"{name}: {a} != {b}", abs(float(a) - float(b)) <= tol)


# ---------- 操作変数：型の列挙 ----------
TYPES = {"c": (0, 1), "a": (1, 1), "n": (0, 0), "d": (1, 0)}


def wald(cells, pz=F(1, 2)):
    """cells: list of (prob, type, u, y(z,a) function)。観測分布からワルド比。pz(u) は Z=1 の確率。"""
    num = {0: F(0), 1: F(0)}
    den = {0: F(0), 1: F(0)}
    ea = {0: F(0), 1: F(0)}
    for p, t, u, y in cells:
        q = pz(u) if callable(pz) else pz
        for z in (0, 1):
            w = p * (q if z else 1 - q)
            a = TYPES[t][z]
            den[z] += w
            num[z] += w * y(z, a)
            ea[z] += w * a
    itt_y = num[1] / den[1] - num[0] / den[0]
    itt_a = ea[1] / den[1] - ea[0] / den[0]
    return itt_y / itt_a, itt_y, itt_a


# 単調性の反例：c 0.3, d 0.2, a,n 0.25。効果は 0 か 1
cells = []
for t, p, pe in (("c", F(3, 10), F(2, 10)), ("d", F(2, 10), F(5, 10)), ("a", F(1, 4), F(0)), ("n", F(1, 4), F(0))):
    # 型の中で割合 pe が効果1（Y0=0,Y1=1）、残りは効果0（Y0=Y1=0）
    cells.append((p * pe, t, 0, lambda z, a: a))
    cells.append((p * (1 - pe), t, 0, lambda z, a: 0))
b, _, itt_a = wald(cells)
close("mono counterexample", b, F(-4, 10))
close("mono itt_a", itt_a, F(1, 10))

# 排除制約の反例
cells = [(F(2, 10), "c", 0, lambda z, a: a + F(1, 10) * z), (F(8, 10), "n", 0, lambda z, a: a + F(1, 10) * z)]
close("exclusion", wald(cells)[0], F(3, 2))

# 独立性の反例
cells = [(F(1, 2), "c", u, (lambda uu: (lambda z, a: 2 * a + 3 * uu))(u)) for u in (0, 1)]
close("independence", wald(cells, pz=lambda u: F(2, 10) + F(6, 10) * u)[0], F(38, 10))

# 定理11.1：単調性があればワルド比 = 遵守者の平均効果（乱数で作った分布で確認）
rng = np.random.default_rng(1)
for _ in range(50):
    pt = rng.dirichlet([1, 1, 1])
    y0 = rng.normal(size=3)
    y1 = rng.normal(size=3)
    cells = [(F(float(pt[i])).limit_denominator(10**8), t, 0,
              (lambda i_: (lambda z, a: F(float(y1[i_] if a else y0[i_])).limit_denominator(10**8)))(i))
             for i, t in enumerate("can")]
    b, _, ia = wald(cells, pz=F(3, 10))
    close("late random", b, y1[0] - y0[0], 1e-5)

# 例題11.1
close("reidai wald", (0.09 - 0.06) / (0.5 - 0.2), 0.10)

# 飽和 2SLS：母集団の 4*層の列挙から重みつき最小二乗で
pX, pZ, strata = [0.5, 0.5], 0.5, [(0.8, 1.0), (0.2, 3.0)]
rows, wts, ys, A = [], [], [], []
for x, (pi, eff) in enumerate(strata):
    pa, pn = (1 - pi) / 2, (1 - pi) / 2
    for t, p, d in (("c", pi, eff), ("a", pa, 7.0), ("n", pn, -2.0)):
        for z in (0, 1):
            a = TYPES[t][z]
            rows.append((x, z))
            wts.append(pX[x] * p * 0.5)
            A.append(a)
            ys.append(x + d * a)
W = np.array(wts)
keys = {k: i for i, k in enumerate(sorted(set(rows)))}
Ahat = {k: sum(w * a for w, a, r in zip(W, A, rows) if r == k) / sum(w for w, r in zip(W, rows) if r == k) for k in keys}
X = np.array([[Ahat[r], r[0] == 0, r[0] == 1] for r in rows], float)
coef = np.linalg.lstsq(X * np.sqrt(W)[:, None], np.array(ys) * np.sqrt(W), rcond=None)[0]
close("saturated 2sls", coef[0], (0.64 + 0.12) / 0.68)
close("complier avg", (0.8 + 0.6) / 1.0, 1.4)

# 共変量なしの 2SLS = ワルド比（標本）
Z = rng.integers(0, 2, 200)
Ad = (rng.random(200) < 0.2 + 0.4 * Z).astype(float)
Yd = rng.normal(size=200) + Ad
ah = np.where(Z == 1, Ad[Z == 1].mean(), Ad[Z == 0].mean())
slope = np.polyfit(ah, Yd, 1)[0]
close("2sls=wald", slope, (Yd[Z == 1].mean() - Yd[Z == 0].mean()) / (Ad[Z == 1].mean() - Ad[Z == 0].mean()))

# ---------- 弱い操作変数：比の密度（数値積分） ----------
su, sv, rho = 1.5, 0.7, 0.8
loc, sc = rho * su / sv, su * math.sqrt(1 - rho**2) / sv
cov = np.array([[su**2, rho * su * sv], [rho * su * sv, sv**2]])
inv = np.linalg.inv(cov)
det = np.linalg.det(cov)


def ratio_density(t):
    def g(v):
        vec = np.array([t * v, v])
        return abs(v) * math.exp(-0.5 * vec @ inv @ vec) / (2 * math.pi * math.sqrt(det))

    return integrate.quad(g, -np.inf, 0)[0] + integrate.quad(g, 0, np.inf)[0]


for t in (-2.0, 0.3, 1.7, 5.0):
    close("cauchy density", ratio_density(t), 1 / (math.pi * sc * (1 + ((t - loc) / sc) ** 2)), 1e-7)


# ---------- AR の信頼集合 ----------
def arset(DA, DY, vY, vA, c, z=1.96):
    a = DA**2 - z**2 * vA
    b = DY * DA - z**2 * c
    c0 = DY**2 - z**2 * vY
    r = sorted(np.roots([a, -2 * b, c0]).real)
    return a, r


a1, r1 = arset(0.3, 0.6, 0.04, 0.01, 0.01)
ok("arset1 a>0", a1 > 0)
close("arset1 lo", r1[0], 0.86, 0.01)
close("arset1 hi", r1[1], 4.62, 0.01)
a2, r2 = arset(0.15, 0.6, 0.04, 0.01, 0.01)
ok("arset2 a<0", a2 < 0)
close("arset2 lo", r2[0], -8.1, 0.05)
close("arset2 hi", r2[1], 1.60, 0.01)
# 直接の不等式で照合
for b0, inside in ((0.5, False), (1.0, True), (4.0, True), (5.0, False)):
    ok("arset direct", ((0.6 - b0 * 0.3) ** 2 <= 1.96**2 * (0.04 - 0.02 * b0 + 0.01 * b0**2)) == inside)
close("delta se", math.sqrt(0.04 - 2 * 2 * 0.01 + 4 * 0.01) / 0.3, 0.6667, 1e-3)
a3, r3 = arset(0.5, 1.0, 0.16, 0.04, 0.02)
close("A3 lo", r3[0], 0.48, 0.01)
close("A3 hi", r3[1], 8.30, 0.01)

# ---------- 差の差 ----------
close("antic", (25 - 21) - (12 - 10), 2)
close("antic att", 25 - 22, 3)
close("nonparallel", (27 - 20) - (12 - 10), 5)
close("level att", 40 - (20 + 10), 10)
close("log att", 40 - 20 * 20 / 10, 0)
power = norm.cdf(1 - 1.96) + norm.cdf(-1 - 1.96)
close("pretest power", power, 0.170, 5e-4)
close("table 0.96", norm.cdf(-0.96), 0.1685, 1e-4)


# ---------- 2方向の固定効果：群と時点のダミー付き重みつき最小二乗（別の方法） ----------
def twfe(shares, starts, theta, T=3):
    rows, w, y, d = [], [], [], []
    G = len(shares)
    for g in range(G):
        for t in range(1, T + 1):
            D = int(starts[g] is not None and t >= starts[g])
            mu = 3 * g + 2.0 * t + (theta.get((g, t), 0) if D else 0)
            rows.append([D] + [int(g == k) for k in range(G)] + [int(t == s) for s in range(2, T + 1)])
            w.append(shares[g] / T)
            y.append(mu)
    X, w, y = np.array(rows, float), np.array(w), np.array(y)
    return np.linalg.lstsq(X * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0][0]


three = dict(shares=[0.4, 0.4, 0.2], starts=[2, 3, None])
for cell, weight in (((0, 2), 5 / 8), ((0, 3), -1 / 8), ((1, 3), 1 / 2)):
    close(f"twfe weight {cell}", twfe(theta={cell: 1.0}, **three), weight)
close("twfe example", twfe(theta={(0, 2): 1, (0, 3): 10, (1, 3): 1}, **three), -0.125)
two = dict(shares=[0.5, 0.5], starts=[2, 3])
for cell, weight in (((0, 2), 1.0), ((0, 3), -0.5), ((1, 3), 0.5)):
    close(f"twfe2 weight {cell}", twfe(theta={cell: 1.0}, **two), weight)
close("B2", twfe(theta={(0, 2): 2, (0, 3): 6, (1, 3): 1}, **two), -0.5)
# 分母と tilde D
D = np.array([[0, 1, 1], [0, 0, 1], [0, 0, 0]], float)
p = np.array([0.4, 0.4, 0.2])
row = D.mean(1, keepdims=True)
col = (p[:, None] * D).sum(0, keepdims=True)
tot = float((p * D.mean(1)).sum())
Dt = D - row - col + tot
exp = np.array([[-4 / 15, 1 / 3, -1 / 15], [1 / 15, -1 / 3, 4 / 15], [2 / 5, 0, -2 / 5]])
ok("Dtilde", np.allclose(Dt, exp))
close("denominator", float((p[:, None] / 3 * Dt**2).sum() * 3), 16 / 75)
close("L-E comparison", 1 - (10 - 1), -8)

# ---------- 回帰不連続 ----------


def proj_const_slope(m, f, h, deg=1):
    """[0,h] 上の密度 f の重み付き最小二乗（数値積分）。切片を返す。"""
    mom = lambda k: integrate.quad(lambda x: x**k * f(x), 0, h, epsabs=0, epsrel=1e-12)[0]
    cr = lambda k: integrate.quad(lambda x: x**k * m(x) * f(x), 0, h, epsabs=0, epsrel=1e-12)[0]
    M = np.array([[mom(i + j) for j in range(deg + 1)] for i in range(deg + 1)])
    v = np.array([cr(i) for i in range(deg + 1)])
    return np.linalg.solve(M, v)[0]


f = lambda x: 1 + 0.7 * x
m = lambda x: math.exp(x) + 0.5 * x
for h in (0.1, 0.05):
    bias = proj_const_slope(m, f, h) - m(0)
    close("boundary bias", bias / h**2, -1 / 12, 0.01)
    bc = proj_const_slope(m, f, h, deg=0) - m(0)
    close("const bias", bc / h, (1 + 0.5) / 2, 0.05)
close("fig projection", proj_const_slope(lambda x: 1 + 0.5 * x + x * x, lambda x: 1.0, 1.0), 1 - 1 / 6)
# 最適帯域幅
B, V, n = 0.7, 3.0, 5000.0
hs = np.linspace(0.02, 1.0, 200001)
mse = B**2 * hs**4 + V / (n * hs)
h_star = (V / (4 * B**2 * n)) ** 0.2
close("h*", hs[mse.argmin()], h_star, 1e-4)
close("bias/sd", B * h_star**2 / math.sqrt(V / (n * h_star)), 0.5)
close("coverage", norm.cdf(1.96 - 0.5) - norm.cdf(-1.96 - 0.5), 0.921, 5e-4)
close("B4 bias", -(2 - (-4)) * 0.25 / 12, -0.125)


# ---------- フロントドア：潜在変数を含む全列挙（真値は切断した因数分解） ----------
def frontdoor(pU, pW, pa, pm, ey):
    """U,W: (0,1)。pa(u,w)=P(A=1), pm(a,w)=P(M=1), ey(m,u,w,a)=E[Y]。"""
    J = []
    for u, w, a, m in itertools.product((0, 1), repeat=4):
        p = (pU if u else 1 - pU) * (pW if w else 1 - pW)
        q = pa(u, w)
        p *= q if a else 1 - q
        r = pm(a, w)
        p *= r if m else 1 - r
        J.append((u, w, a, m, p, ey(m, u, w, a)))
    PA = {a: sum(j[4] for j in J if j[2] == a) for a in (0, 1)}
    E = lambda m, a: sum(j[4] * j[5] for j in J if j[2] == a and j[3] == m) / sum(j[4] for j in J if j[2] == a and j[3] == m)
    PM = lambda m, a: sum(j[4] for j in J if j[2] == a and j[3] == m) / PA[a]
    formula = {a: sum(PM(m, a) * sum(E(m, x) * PA[x] for x in (0, 1)) for m in (0, 1)) for a in (0, 1)}
    truth = {}
    for a in (0, 1):
        s = F(0)
        for u, w, m in itertools.product((0, 1), repeat=3):
            p = (pU if u else 1 - pU) * (pW if w else 1 - pW)
            r = pm(a, w)
            s += p * (r if m else 1 - r) * ey(m, u, w, a)
        truth[a] = s
    naive = sum(j[4] * j[5] for j in J if j[2] == 1) / PA[1] - sum(j[4] * j[5] for j in J if j[2] == 0) / PA[0]
    return formula[1], formula[0], truth[1] - truth[0], naive


half = F(1, 2)
t = lambda x: F(x).limit_denominator(1000)
base_pa = lambda u, w: F(2, 10) + F(6, 10) * u
base_pm = lambda a, w: F(2, 10) + F(6, 10) * a
e1, e0, tr, nv = frontdoor(half, half, base_pa, base_pm, lambda m, u, w, a: F(1, 10) + F(5, 10) * m + F(3, 10) * u)
close("fd E1", e1, F(65, 100))
close("fd E0", e0, F(35, 100))
close("fd truth", tr, F(3, 10))
close("fd naive", nv, F(48, 100))
# (i) 直接の道
e1, e0, tr, _ = frontdoor(half, half, base_pa, base_pm, lambda m, u, w, a: F(1, 10) + F(5, 10) * m + F(3, 10) * u + F(1, 10) * a)
close("cex1 formula", e1 - e0, F(3, 10))
close("cex1 truth", tr, F(4, 10))
# (ii) A-M の裏の道
e1, e0, tr, _ = frontdoor(half, half, lambda u, w: F(2, 10) + F(6, 10) * w, lambda a, w: F(1, 10) + F(4, 10) * a + F(4, 10) * w,
                          lambda m, u, w, a: F(2, 10) + F(5, 10) * m)
close("cex2 formula", e1 - e0, F(32, 100))
close("cex2 truth", tr, F(2, 10))
# (iii) M-Y の裏の道
e1, e0, tr, _ = frontdoor(half, half, lambda u, w: F(2, 10) + F(6, 10) * u, lambda a, w: F(1, 10) + F(4, 10) * a + F(4, 10) * w,
                          lambda m, u, w, a: F(1, 10) + F(4, 10) * m + F(2, 10) * u + F(2, 10) * w)
close("cex3 formula", e1 - e0, F(104, 525))
close("cex3 truth", tr, F(16, 100))
# B3
g = {1: F(4, 10) * F(8, 10) + F(6, 10) * F(6, 10), 0: F(4, 10) * F(5, 10) + F(6, 10) * F(2, 10)}
E1 = F(7, 10) * g[1] + F(3, 10) * g[0]
E0 = F(2, 10) * g[1] + F(8, 10) * g[0]
close("B3", E1 - E0, F(18, 100))
close("B3 naive", (F(7, 10) * F(8, 10) + F(3, 10) * F(5, 10)) - (F(2, 10) * F(6, 10) + F(8, 10) * F(2, 10)), F(43, 100))


# ---------- AR(1) の分散：共分散行列から直接 ----------
def ar_var(n1, n2, r):
    S = np.array([[r ** abs(i - j) for j in range(n1 + n2)] for i in range(n1 + n2)], float)
    w = np.r_[-np.ones(n1) / n1, np.ones(n2) / n2]
    return w @ S @ w


def vif(m, r):
    S = np.array([[r ** abs(i - j) for j in range(m)] for i in range(m)], float)
    return S.sum() / m


close("vif12", vif(12, 0.5), 2.667, 1e-3)
close("diff var", ar_var(12, 12, 0.5), 0.4167, 1e-4)
close("diff ratio", ar_var(12, 12, 0.5) / (1 / 6), 2.50, 1e-2)
close("A4", vif(4, 0.5), 2.0625)
close("vif limit", vif(4000, 0.5), 3.0, 2e-3)

# ---------- 並べ替え ----------
for J1 in (3, 5):
    for _ in range(200):
        S = rng.integers(0, 3, J1)  # 同順位を含む
        for alpha in (0.2, 0.4, 0.5, 0.67):
            frac = np.mean([np.sum(S >= S[i]) / J1 <= alpha for i in range(J1)])
            ok("perm bound", frac <= alpha + 1e-12)
S = rng.normal(size=(1000, 20))
ok("perm counterexample", np.all([np.sum(s >= s[s.argmax()]) / 20 == 0.05 for s in S]))

# ---------- 演習の数値 ----------
close("A1", (0.3 - 0.24) / 0.6, 0.1)
close("A2 level", 96 - 90, 6)
close("A2 ratio", 96 - 80 * 50 / 40, -4)
close("B1 cov", (0.36 - 0.06) / 0.4, 0.75)
close("B1 ate", 0.4 * 2 + 0.2 * 5 + 0.4 * -1, 1.4)

# C1 の2つの式を有限の分布で
px = {0: 0.6, 1: 0.4}
pg = {0: 0.3, 1: 0.7}
base = {0: 1.0, 1: 2.5}
trend = {0: 0.4, 1: 1.3}
att_eff = {0: 0.5, 1: 2.0}
att = sum(px[x] * pg[x] * att_eff[x] for x in px) / sum(px[x] * pg[x] for x in px)
PG = sum(px[x] * pg[x] for x in px)
f1 = sum(px[x] * pg[x] * (trend[x] + att_eff[x] - trend[x]) for x in px) / PG
f2 = sum(px[x] * (pg[x] * (trend[x] + att_eff[x]) - (1 - pg[x]) * pg[x] / (1 - pg[x]) * trend[x]) for x in px) / PG
close("C1 a", f1, att)
close("C1 b", f2, att)

# ---------- 追加の例 ----------
pt = {"c": 0.4, "a": 0.2, "n": 0.4}
y0 = {"c": 0.2, "a": 0.5, "n": 0.1}
tr = (pt["a"] * (y0["a"] + 0.1) + pt["c"] * 0.5 * (y0["c"] + 0.1)) / (pt["a"] + 0.5 * pt["c"])
un = (pt["n"] * y0["n"] + pt["c"] * 0.5 * y0["c"]) / (pt["n"] + 0.5 * pt["c"])
close("as treated", tr - un, 0.317, 1e-3)
pp1 = (pt["a"] * 0.6 + pt["c"] * 0.3) / 0.6
pp0 = (pt["c"] * 0.2 + pt["n"] * 0.1) / 0.8
close("per protocol", pp1 - pp0, 0.25)
mu = np.array([[5, 7, 17], [3, 4, 6], [1, 2, 3]], float)
rows = (Dt * mu).sum(1)
close("rows E", rows[0], -2 / 15)
close("rows L", rows[1], 7 / 15)
close("rows N", rows[2], -4 / 5)
close("beta by table", (p * rows).sum() / (p[:, None] * Dt**2).sum(), -0.125)
close("did se", math.sqrt(16 / 100 + 9 / 100), 0.5)
left = np.polyfit([-2, -1], [2, 3], 1)[1]
right = np.polyfit([0, 1, 2], [7, 8, 9.5], 1)[1]
close("rd hand", right - left, 2.92, 5e-3)
close("rd const", np.mean([7, 8, 9.5]) - np.mean([2, 3]), 5.67, 5e-3)
# 観測分布への含意：型の列挙（単調性あり）
for _ in range(100):
    pp = rng.dirichlet([1, 1, 1])
    y1p = rng.random(3)
    y0p = rng.random(3)
    for a in (0, 1):
        for yv in (0, 1):
            def pr(z):
                return sum(pp[i] * (yp[i] if yv else 1 - yp[i]) for i, t in enumerate("can")
                           for yp in [y1p if a else y0p] if TYPES[t][z] == a)
            ok("testable", pr(a) >= pr(1 - a) - 1e-12)

# ---------- 演習 C3：C^1 だけの場合の直線の偏り（h^{3/2} の例） ----------
for h in (0.1, 0.01):
    close("c1 line bias", proj_const_slope(lambda x: x + x**1.5, lambda x: 1.0, h) / h**1.5, -4 / 35, 1e-6)

# ---------- 演習 D1：基準の重みと検定の対比の共分散（行列で直接） ----------
s2 = np.eye(4)
slope_c = np.array([-0.5, 0, 0.5, 0])
second_c = np.array([1.0, -2.0, 1.0, 0])
for c_vec in (slope_c, second_c):
    close("d1 mean base", np.array([-1 / 3, -1 / 3, -1 / 3, 1]) @ s2 @ c_vec, 0)
close("d1 last base", np.array([0, 0, -1, 1]) @ s2 @ slope_c, -0.5)

# ---------- ITT_A=0 のとき AR の集合が有界でない確率は約 1-alpha ----------
n_h, R = 500, 4000
A0 = (rng.random((R, n_h)) < 0.3).astype(float)
A1 = (rng.random((R, n_h)) < 0.3).astype(float)
DA_ = A1.mean(1) - A0.mean(1)
vA_ = (A1.var(1, ddof=1) + A0.var(1, ddof=1)) / n_h
close("unbounded prob", np.mean(DA_**2 - 1.96**2 * vA_ < 0), 0.95, 0.015)

if FAIL:
    print(f"FAILED {len(FAIL)}")
    for x in FAIL[:30]:
        print("  ", x)
    raise SystemExit(1)
print("all checks passed")
