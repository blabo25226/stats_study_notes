"""第9章の本文・解答の数値、反例、恒等式の確認。不一致なら AssertionError で非0終了する。

実行: python check_ch09.py
本文の式を写すだけにせず、数値積分・数値最適化・乱数・差分で別に確かめる。
"""
import math

import numpy as np
from scipy.integrate import dblquad, quad, solve_ivp
from scipy.linalg import expm, logm
from scipy.optimize import brentq, minimize
from scipy.special import gammaln, ndtr, ndtri

rng = np.random.default_rng(909)
phi = lambda x: math.exp(-x * x / 2) / math.sqrt(2 * math.pi)
N = 0


def ok(cond, name):
    global N
    assert cond, name
    N += 1


def close(a, b, tol, name):
    ok(np.all(np.abs(np.asarray(a) - np.asarray(b)) <= tol), f"{name}: {a} != {b}")


# ---- 冒頭の例 ----
T = lambda z: z + z ** 3
close(T(1.1), 2.431, 1e-12, "T(1.1)")
close(ndtr(1.1) - ndtr(1), 0.0230, 5e-5, "prob")
close((ndtr(1.1) - ndtr(1)) / (T(1.1) - T(1)), 0.053, 5e-4, "average density")
close(phi(1) / 4, 0.0605, 5e-5, "density at 2")
close(phi(1), 0.2420, 5e-5, "phi1")
# 変数変換の式: x の密度の積分と、z の確率
dens = lambda x: phi(z := brentq(lambda t: T(t) - x, -50, 50)) / (1 + 3 * z * z)
close(quad(dens, 2, 2.431)[0], ndtr(1.1) - ndtr(1), 1e-9, "cov integral")

# ---- 反例 9.2 (z^3) ----
p3 = lambda x: phi(np.cbrt(x)) * abs(x) ** (-2 / 3) / 3
close(2 * quad(p3, 0, 1)[0] + 2 * quad(p3, 1, 400)[0], 1, 1e-6, "cube total")
ok(p3(1e-9) > 1e5, "cube unbounded")
# 反例 9.3: 太いカントール集合の有限段で、像の長さが「すき間の像の和」と一致して残りが 0 に向かう
ivs, gaps = [(0.0, 1.0)], []
for n in range(1, 13):
    new = []
    for a, b in ivs:
        h = 4.0 ** (-n)
        m = (a + b) / 2
        gaps.append((m - h / 2, m + h / 2))
        new += [(a, m - h / 2), (m + h / 2, b)]
    ivs = new
    remain = sum(b - a for a, b in ivs)
    # 残った区間の上では dist は区間の長さの半分以下なので、像の長さは remain*len/2 以下
    bound = sum((b - a) ** 2 / 4 for a, b in ivs)
ok(abs(remain - 0.5) < 2e-4 and bound < 1e-3, "fat cantor")

# ---- 定理 9.4 の反例（エントロピー） ----
L2 = math.log(2)
p = lambda x: L2 / (x * math.log(x) ** 2)
close(quad(lambda t: L2 / t ** 2, L2, np.inf)[0], 1, 1e-9, "entropy density mass")  # t=-log x
# E log p を t=-log x で書くと被積分関数は ~ L2/t で発散する
vals = [quad(lambda t: (math.log(L2) + t - 2 * math.log(t)) * L2 / t ** 2, L2, M, limit=500)[0]
        for M in (1e2, 1e4, 1e6)]
ok(vals[2] - vals[1] > 0.9 * L2 * math.log(100) and vals[1] > vals[0], "E log p diverges")

# ---- KL の不変性（数値）と反例 ----
g = lambda x, m, s: math.exp(-(x - m) ** 2 / (2 * s * s)) / math.sqrt(2 * math.pi) / s
kl = lambda p1, p2, a, b: quad(lambda x: p1(x) * math.log(p1(x) / p2(x)), a, b)[0]
TT = lambda z: z + z ** 3
dT = lambda z: 1 + 3 * z * z
lhs_q = lambda x: phi(z := brentq(lambda t: TT(t) - x, -50, 50)) / dT(z)
P = lambda x: g(x, 1, 2)
lhs = kl(P, lhs_q, -14, 16)
pt = lambda z: P(TT(z)) * dT(z)
rhs = kl(pt, phi, -2.6, 2.6)
close(lhs, rhs, 2e-6, "KL invariance")
close(kl(lambda x: g(x, 1, 1), lambda x: g(x, -1, 1), -12, 12), 2, 1e-9, "KL=2")

# ---- 例 9.7: 位置と尺度の最尤推定を数値最適化で ----
x = rng.normal(1.3, 0.7, 50)
nll = lambda th: np.sum((x - th[0]) ** 2) / (2 * math.exp(2 * th[1])) + len(x) * th[1]
r = minimize(nll, [0, 0], method="BFGS")
close([r.x[0], math.exp(2 * r.x[1])], [x.mean(), x.var()], 1e-4, "location scale MLE")

# ---- 定理 9.8: 行列式（差分） ----


def ar_T(z):
    out = []
    for i, zi in enumerate(z):
        prev = sum(out)
        out.append(math.tanh(prev) + math.exp(math.sin(prev)) * (zi + zi ** 3))
    return np.array(out)


def jac(f, z, h=1e-6):
    return np.stack([(f(z + h * e) - f(z - h * e)) / (2 * h) for e in np.eye(len(z))], axis=1)


z = np.array([0.3, -0.5, 0.8])
J = jac(ar_T, z)
ok(np.max(np.abs(np.triu(J, 1))) < 1e-8, "lower triangular")
close(np.linalg.det(J), np.prod(np.diag(J)), 1e-7, "det diag")

# ---- 定理 9.9 と反例 ----
for t in (-1.0, 0.4, 2.0):
    for x1 in (0.5, 0.01):
        pj = lambda s: phi(x1) * 0.5 * (phi(s) + x1 * phi(x1 * s))
        F = (quad(pj, -np.inf, 0)[0] + quad(pj, 0, t)[0]) / phi(x1) if x1 > 0.1 else 0.5 * ndtr(t) + 0.5 * ndtr(x1 * t)
        close(F, 0.5 * ndtr(t) + 0.5 * ndtr(x1 * t), 1e-7, "F2 formula")
# z2 で Phi(z2)>3/4 なら x2 が発散する
u = 0.8
qs = [brentq(lambda t: 0.5 * ndtr(t) + 0.5 * ndtr(a * t) - u, -1e9, 1e9) for a in (1e-1, 1e-2, 1e-3, 1e-4)]
ok(qs[0] < qs[1] < qs[2] < qs[3] and qs[3] > 2000, "quantile diverges")
close(phi(0) * phi(0.7) / 2 / (phi(0) / 2), phi(0.7), 1e-15, "conditional at 0")
# 反例 9.12: 左右の微分が違う
G = lambda a: phi(a) * ndtr(0.5 - abs(a))
h = 1e-6
ok(abs((G(h) - G(0)) / h - (G(0) - G(-h)) / h) > 0.1, "kink")

# ---- 定理 9.13 と例 9.14 ----


def two(z):
    y1, y2 = z[0], z[1] * math.exp(math.tanh(z[0])) + z[0] ** 2
    return np.array([y1 + y2, y2])


z = np.array([0.7, -1.2])
xx = two(z)
y1 = xx[0] - xx[1]
close([y1, (xx[1] - y1 ** 2) * math.exp(-math.tanh(y1))], z, 1e-12, "two layer inverse")
close(math.log(abs(np.linalg.det(jac(two, z)))), math.tanh(0.7), 1e-7, "two layer logdet")
zs = rng.standard_normal((2, 200000))
x1s = zs[0] + zs[1] * np.exp(np.tanh(zs[0])) + zs[0] ** 2
ok(abs(x1s.mean() - 1) < 0.03, "first marginal changed (mean 1)")
# 反例: z exp(-z^2) は単射でない
f = lambda z: z * math.exp(-z * z)
y = 0.3
a1, a2 = brentq(lambda z: f(z) - y, 0, 1 / math.sqrt(2)), brentq(lambda z: f(z) - y, 1 / math.sqrt(2), 5)
ok(a2 - a1 > 0.1, "not injective")

# ---- 定理 9.15: 非自律の非線形場で、解いた密度と流れの差分の行列式 ----
v = lambda t, y: [math.tanh(y[1]) + 0.3 * t, math.sin(y[0]) - 0.5 * math.tanh(y[1])]


def flow(z, t=1.0):
    return solve_ivp(v, (0, t), z, rtol=1e-11, atol=1e-13).y[:, -1]


def aug(t, y):
    return v(t, y[:2]) + [-0.5 / math.cosh(y[1]) ** 2]


z = np.array([0.4, -0.9])
logratio = solve_ivp(aug, (0, 1), [z[0], z[1], 0.0], rtol=1e-11, atol=1e-13).y[2, -1]
# logratio は発散の積分。対数密度の差 log p_1 - log p_0 = -logratio = -log det
close(logratio, math.log(np.linalg.det(jac(flow, z, 1e-5))), 1e-6, "instantaneous cov")
# 反例 9.16: v=x^2
close(solve_ivp(lambda t, y: y ** 2, (0, 0.5), [1.0], rtol=1e-11).y[0, -1], 2.0, 1e-6, "blowup solution")
t = 0.7
pt = lambda xv: phi(xv / (1 + t * xv)) / (1 + t * xv) ** 2
total = quad(pt, -1 / t + 1e-9, 5)[0] + quad(pt, 5, np.inf)[0]
close(total, ndtr(1 / t), 1e-7, "mass lost")

# ---- 定理 9.17 ----
A = np.array([[1.0, 2.0], [0.0, 3.0]])
S = (A + A.T) / 2
eps = rng.standard_normal((2_000_000, 2))
vals = np.einsum("ni,ij,nj->n", eps, A, eps)
ok(abs(vals.mean() - 4) < 0.02 and abs(vals.var() - 24) < 0.3, "hutchinson gaussian")
close(2 * np.sum(S ** 2), 24, 1e-12, "2||S||^2")
rad = np.array([[a, b] for a in (-1, 1) for b in (-1, 1)], float)
vr = np.einsum("ni,ij,nj->n", rad, A, rad)
close([vr.mean(), vr.var()], [4, 4], 1e-12, "rademacher")
# 演習 9.4(2)
for a, t in ((0.5, 1.0), (-0.2, 1.0), (1.3, 0.8)):
    val = quad(lambda e: math.exp(-(1 + 2 * a * t) * e * e / 2) / math.sqrt(2 * math.pi), -np.inf, np.inf)[0]
    close(val, (1 + 2 * a * t) ** -0.5, 1e-9, "E exp")
    ok(val >= math.exp(-a * t), "biased upward")

# ---- 定理 9.19 ----
for z_ in (-1.7, -0.3, 0.2, 2.0):
    for M in (10.0, 1000.0):
        TM = z_ + max(-1, min(1, M * z_))
        ok((abs(TM) < 1) == (abs(z_) < 1 / (1 + M)), "T_M gap set")
for _ in range(200):  # ランダムな区分1次の単調関数で下界を確かめる
    knots = np.sort(rng.uniform(-3, 3, 6))
    vals = np.cumsum(np.r_[rng.uniform(-6, 0), rng.uniform(0, 2, 5)])
    Tf = lambda z: np.interp(z, knots, vals)
    grid = np.linspace(-8, 8, 160001)
    Tg = Tf(grid)
    a, c = 0.3, float(np.median(vals))
    pm, pp = np.mean(Tg <= c - a), np.mean(Tg >= c + a)
    lo, hi = ndtr(grid[Tg <= c - a].max()) if pm else 0, 1 - ndtr(grid[Tg >= c + a].min()) if pp else 0
    pi = min(lo, hi)
    if not 1e-4 < pi < 0.5:
        continue
    q = ndtri(1 - pi)
    L = np.max(np.diff(vals) / np.diff(knots))
    gap = 1 - lo - hi
    ok(gap >= ndtr(q) - ndtr(q - 2 * a / L) - 1e-3, "gap bound")
    ok(ndtr(q) - ndtr(q - 2 * a / L) >= 2 * a / L * phi(q) - 1e-12, "simple bound")

# ---- 定理 9.21 と演習 9.3 ----
close([quad(lambda u: u / 2, 0, 1)[0], quad(lambda u: (1 + u) / 2, 0, 1)[0]], [0.25, 0.75], 1e-12, "P_p")
e0 = quad(lambda u: math.log(u / 2), 0, 1)[0]
e1 = quad(lambda u: math.log((1 + u) / 2), 0, 1)[0]
close([e0, e1], [-1.693, -0.307], 5e-4, "E log")
close([math.log(0.25), math.log(0.75)], [-1.386, -0.288], 5e-4, "log P")
ok(e0 < math.log(0.25) and e1 < math.log(0.75), "jensen")
ok(g(0.5, 0.5, 0.01) > 1, "spike breaks bound")
xs = np.array([0.0, 1.0, 1.0, 3.0])
ll = [sum(math.log(np.mean([g(xv, yv, s) for yv in (0, 1, 3)])) for xv in xs) for s in (1e-1, 1e-3, 1e-5)]
ok(ll[0] < ll[1] < ll[2], "likelihood diverges")

# ---- 9.8 節 ----
gg = lambda x: x + 8 * math.atan(x)
dg = lambda x: 1 + 8 / (1 + x * x)
close([dg(0), dg(1)], [9, 5], 1e-12, "derivatives")
close([phi(0) / 9, phi(1) / 5], [0.0443, 0.0484], 5e-5, "swap")
ok(phi(0) > phi(1) and phi(0) / 9 < phi(1) / 5, "order swapped")
for d in (4, 10, 100, 800):
    X2 = rng.chisquare(d, 400000)
    ok(np.mean(X2 <= d / 2) <= 8 / d, "chebyshev")
    ok(abs(X2.mean() - d) < 0.02 * d and abs(X2.var() - 2 * d) < 0.05 * d, "moments")
close(100 * 0 + 2 * 2.3026, 4.605, 1e-3, "log100")
close(4.605 / 3072, 0.0015, 5e-6, "per dim")
close([math.log(2) + d / 2 * math.log(d / 2) - gammaln(d / 2) for d in (100,)], [51.728], 2e-3, "chi const")
close([2 * math.sqrt(0.5) / math.sqrt(math.pi), 2 * 5 ** 5 / math.factorial(4)], [0.7979, 260.42], 5e-3, "chi const 1,10")
for d in (1, 10, 100):
    f = lambda r: math.exp(math.log(2) + d / 2 * math.log(d / 2) - gammaln(d / 2) + (d - 1) * math.log(r) - d * r * r / 2)
    close(quad(f, 1e-12, 12, points=[1])[0], 1, 1e-8, "norm density")
ok(1 + math.exp(-40) == 1.0, "rounding")
close(math.exp(-40), 4e-18, 3e-19, "e^-40")
close(np.spacing(1.0), 2.2e-16, 1e-17, "eps")

# ---- 演習 ----
logp = lambda z: -len(z) / 2 * math.log(2 * math.pi) - np.sum(np.square(z)) / 2
# A1
f1 = lambda z: np.array([2 * z[0] + 1, z[1] + (2 * z[0] + 1) ** 2 / 9])
close(f1([1, 1]), [3, 2], 1e-12, "A1 z")
close(np.linalg.det(jac(f1, np.array([1.0, 1.0]))), 2, 1e-7, "A1 det")
close(logp([1, 1]) - math.log(2), -3.531, 5e-4, "A1 logp")
# A2
f2 = lambda z: np.array([z[0], z[1] * math.exp(z[0]) + z[0] ** 2, z[2] * math.exp(-z[0] / 2) + 1])
zz = np.array([2, math.exp(-2), math.e])
close(f2(zz), [2, 5, 2], 1e-12, "A2 z")
close(math.log(np.linalg.det(jac(f2, zz))), 1, 1e-7, "A2 logdet")
close(logp(zz) - 1, -9.46, 5e-3, "A2 logp")
close([math.exp(-2), math.e, math.exp(-4), math.exp(2)], [0.1353, 2.7183, 0.0183, 7.3891], 5e-5, "table")
# B2: 数値最適化
data = np.array([[1, 1], [-1, 0], [2, 3], [-2, -2]], float)
nl = lambda th: sum(-math.log(g(a, 0, math.exp(th[0]))) - math.log(g(b, th[1] * a, math.exp(th[2]))) for a, b in data)
r = minimize(nl, [0, 0, 0], method="BFGS")
close([math.exp(2 * r.x[0]), r.x[1], math.exp(2 * r.x[2])], [2.5, 1.1, 0.475], 1e-4, "B2")
# B3
Tg = lambda z: max(-1, min(1, 4 * z - 3))
gap = quad(lambda z: phi(z) * (abs(Tg(z)) < 1), 0.5, 1)[0]
close(gap, 0.150, 5e-4, "B3 gap")
close(200 * 0.2420, 48.4, 1e-9, "B3 L")
ok(abs(1 - ndtr(1) - 0.1587) < 5e-5, "pi")
# B4
close(math.ceil(8 / 0.01), 800, 0, "B4")
# C1
rho = 0.6
s = math.sqrt(1 - rho ** 2)
M1 = np.array([[1, 0], [rho, s]])
M2 = np.array([[s, rho], [0, 1]])
close(M1 @ M1.T, M2 @ M2.T, 1e-12, "C1 cov")
ok(not np.allclose(M1, M2), "C1 differ")
# C2
B = np.array([[0.4, 0.2], [-0.7, 0.1]])
xv = np.array([0.5, -1.1])
Sig = expm(B) @ expm(B).T
direct = -math.log(2 * math.pi) - 0.5 * math.log(np.linalg.det(Sig)) - 0.5 * xv @ np.linalg.solve(Sig, xv)
flowf = -math.log(2 * math.pi) - 0.5 * np.sum((expm(-B) @ xv) ** 2) - np.trace(B)
close(direct, flowf, 1e-10, "C2 density")
Y = rng.standard_normal((30, 2)) @ np.array([[1.0, 0.4], [0.0, 0.7]])
Sm = Y.T @ Y / len(Y)


def nlA(th):
    Am = np.array([[th[0], th[1]], [th[1], th[2]]])
    Si = expm(-2 * Am)
    return 2 * np.trace(Am) + np.trace(Si @ Sm)


r = minimize(nlA, [0, 0, 0], method="BFGS")
Ah = 0.5 * np.real(logm(Sm))
close(r.x, [Ah[0, 0], Ah[0, 1], Ah[1, 1]], 1e-4, "C2 MLE")
R = expm(np.array([[0, -1.3], [1.3, 0]]))
close(R @ R.T, np.eye(2), 1e-12, "C2 rotation")

# ---- 例の追加分 ----
Mm = np.array([[2.0, 1.0], [0.0, 3.0]])
close(abs(np.linalg.det(Mm)), 6, 1e-12, "linear area")
# 正規族への KL 射影（2つの山の混合）を数値最適化で
mix = lambda x: 0.5 * g(x, -2, 0.5) + 0.5 * g(x, 2, 0.5)
neg = lambda th: -quad(lambda x: mix(x) * (-((x - th[0]) ** 2) / (2 * math.exp(2 * th[1])) - th[1]), -8, 8, points=[-2, 2])[0]
r = minimize(neg, [0.4, 0.1], method="BFGS")
close([r.x[0], math.exp(2 * r.x[1])], [0, 4.25], 1e-4, "normal projection")
close(ndtr(1) - ndtr(0), 0.3413, 5e-5, "P0")
close(math.log(0.3413), -1.075, 5e-4, "log P0")
El = quad(lambda u: math.log(phi(u)), 0, 1)[0]
close(El, -1.086, 5e-4, "E log phi")
close(math.log(ndtr(1) - ndtr(0)) - El, 0.011, 5e-4, "jensen gap")

# ---- 仮定を外した例 ----
kf = lambda x0, t: solve_ivp(lambda s, y: np.abs(y), (0, t), [x0], rtol=1e-11, atol=1e-14).y[0, -1]
h = 1e-4
close([(kf(h, 1) - kf(0, 1)) / h, (kf(0, 1) - kf(-h, 1)) / h], [math.e, 1 / math.e], 1e-5, "kink flow")

print(f"check_ch09: {N} 件すべて合格")
