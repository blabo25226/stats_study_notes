"""第8章の数値・有限の反例・恒等式の検算。不一致なら非0で終わる。

式を写すだけにせず、有限分布の全列挙と、母集団の汎関数を数値微分した影響関数（ガトー微分）でも確かめる。
"""
import itertools
from fractions import Fraction as F

import numpy as np

checks = 0


def eq(a, b, msg, tol=1e-9):
    global checks
    checks += 1
    assert abs(float(a) - float(b)) <= tol, f"{msg}: {float(a)} != {float(b)}"


def ok(c, msg):
    global checks
    checks += 1
    assert c, msg


expit = lambda t: 1 / (1 + np.exp(-t))
H = F(1, 2)

# ---- 8.1 冒頭の例と3値の反例
e = {(0, 0): F(1, 4), (0, 1): F(1, 2), (1, 0): F(1, 2), (1, 1): F(3, 4)}
for a in (0, 1):
    w = {x: F(1, 4) * (e[x] if a else 1 - e[x]) for x in [(0, 1), (1, 0)]}
    eq(w[(0, 1)] / sum(w.values()), H, "e=0.5 の層のつり合い")
three = [(F(1, 5), F(1, 2), F(3, 10)), (F(2, 5), F(1, 2), F(1, 10))]
ok(three[0][1] == three[1][1] and three[0][0] != three[1][0], "3値の反例")

# ---- cex:08-outcome と Lin の (R2) を外した極限
px = np.ones(3) / 3
ex = np.array([.2, .3, .8])
x = np.arange(3.)
rows, W, Y = [], [], []
for i in range(3):
    for a in (0, 1):
        rows.append([1, a, x[i]])
        W.append(px[i] * (ex[i] if a else 1 - ex[i]))
        Y.append(x[i] ** 2)
rows, W, Y = np.array(rows), np.array(W), np.array(Y)
b = np.linalg.solve(rows.T @ (W[:, None] * rows), rows.T @ (W * Y))
eq(b[1], 40 / 167, "標準化の誤モデル")
pred = []
for a in (0, 1):
    w = px * (ex if a else 1 - ex)
    X = np.stack([np.ones(3), x], 1)
    c = np.linalg.solve(X.T @ (w[:, None] * X), X.T @ (w * x ** 2))
    pred.append(c @ [1, px @ x])
eq(pred[1] - pred[0], 640 / 3149, "交互作用ありの極限")

# ---- ex:08-ht
ee = np.array([.2, .5])
m = np.array([-1., 1.])
for c in (-3, .2, 0, 1):
    Ya = m + c
    V_ht = np.mean(Ya ** 2 / ee + Ya ** 2 / (1 - ee))
    eq(V_ht, 5.125 - 2.25 * c + 5.125 * c * c, f"V_HT c={c}")
    eq(np.mean(m ** 2 / ee + m ** 2 / (1 - ee)), 5.125, "V_H")
ok(np.mean((m + .2) ** 2 / (ee * (1 - ee))) < 5.125, "HTが小さい場合")
eq(2.25 / 5.125, 18 / 41, "区間の端")
eq(5.125 - 2.25 * -3 + 5.125 * 9, 58.0, "c=-3", 0.01)


# ---- 影響関数をガトー微分で確かめる（有限の台、飽和ロジスティック）
def atoms(pz, e, mu0, mu1, s2=1.0):
    """(z, a, y) と確率。y は平均 mu、分散 s2 の2点分布。"""
    out = []
    for z in range(len(pz)):
        for a in (0, 1):
            for sgn in (-1, 1):
                p = pz[z] * (e[z] if a else 1 - e[z]) / 2
                out.append((z, a, (mu1 if a else mu0)[z] + sgn * np.sqrt(s2), p))
    return out


def gateaux_var(at, T, h=1e-6):
    P = np.array([t[3] for t in at])
    ifs = []
    for k in range(len(at)):
        d = -P.copy()
        d[k] += 1
        ifs.append((T(at, P + h * d) - T(at, P - h * d)) / (2 * h))
    ifs = np.array(ifs)
    return float(P @ ifs ** 2)


def stats(at, P):
    z = np.array([t[0] for t in at])
    a = np.array([t[1] for t in at], float)
    y = np.array([t[2] for t in at])
    ehat = np.array([P[(z == k) & (a == 1)].sum() / P[z == k].sum() for k in range(z.max() + 1)])
    return z, a, y, ehat


def make(kind, e_true, est):
    def T(at, P):
        z, a, y, eh = stats(at, P)
        ev = (eh if est else np.array(e_true))[z]
        if kind == "HT":
            return P @ (a * y / ev - (1 - a) * y / (1 - ev))
        if kind == "ATT":
            w = (1 - a) * ev / (1 - ev)
            return P @ (a * y) / (P @ a) - P @ (w * y) / (P @ w)
        h = {"H": np.ones_like(ev)}[kind]
        w1, w0 = a * h / ev, (1 - a) * h / (1 - ev)
        return P @ (w1 * y) / (P @ w1) - P @ (w0 * y) / (P @ w0)
    return T


# 演習B2
at = atoms([.5, .5], [.2, .8], [0, 1], [1, 2])
eq(gateaux_var(at, make("HT", [.2, .8], False)), 12.75, "B2 known", 1e-5)
eq(gateaux_var(at, make("HT", [.2, .8], True)), 6.25, "B2 est", 1e-5)
# ATT の例
at = atoms([.5, .5], [.2, .4], [0, 1], [2, 2])
eq(gateaux_var(at, make("ATT", [.2, .4], False)), 2615 / 486, "ATT known", 1e-5)
eq(gateaux_var(at, make("ATT", [.2, .4], True)), 35 / 6, "ATT est", 1e-5)
# prop:08-att の式と定理 estps の式を乱択の分布で照合
rng = np.random.default_rng(1)
for _ in range(30):
    pz = rng.dirichlet([3, 3, 3])
    ev = rng.uniform(.15, .85, 3)
    m0, m1 = rng.normal(size=3), rng.normal(size=3)
    at = atoms(pz, ev, m0, m1)
    p = pz @ ev
    psi1 = pz @ (ev * m1) / p
    psi0 = pz @ (ev * m0) / p
    c1, c0 = m1 - psi1, m0 - psi0
    rhs = pz @ (ev * (2 * c1 * c0 + (2 * ev - 1) / (1 - ev) * c0 ** 2)) / p ** 2
    lhs = gateaux_var(at, make("ATT", ev, False)) - gateaux_var(at, make("ATT", ev, True))
    eq(lhs, rhs, "prop att", 2e-4)
    Z = np.eye(3)
    info = np.diag(pz * ev * (1 - ev))
    for kind, a1, a0 in (("HT", m1, m0), ("H", m1 - pz @ m1, m0 - pz @ m0)):
        C = pz * ((1 - ev) * a1 + ev * a0)
        lhs = gateaux_var(at, make(kind, ev, False)) - gateaux_var(at, make(kind, ev, True))
        eq(lhs, C @ np.linalg.solve(info, C), f"estps {kind}", 2e-4)

# ---- 8.4
eq(4 * np.mean([1, 9]), 20, "hetero overlap")
eq(4 / np.mean([1, 1 / 9]), 7.2, "hetero best")


def V_h(h, ev, m, s2=1.0):
    n = len(h)
    psi = np.sum(h * m) / np.sum(h)
    return np.mean(h ** 2 * (s2 + (m - psi) ** 2) / (ev * (1 - ev))) / np.mean(h) ** 2


m3 = np.array([0, 0, 10.])
eh = np.full(3, .5)
eq(V_h(np.ones(3), eh, m3), 836 / 9, "total overlap")
eq(V_h(np.array([1., 1, 0]), eh, m3), 6, "total other")
for _ in range(2000):  # コーシー・シュワルツの下界
    ev = rng.uniform(.01, .99, 6)
    h = rng.uniform(0, 1, 6)
    ok(np.mean(h ** 2 / (ev * (1 - ev))) / np.mean(h) ** 2 >= 1 / np.mean(ev * (1 - ev)) - 1e-12, "CS")
# 定数項なしの反例と厳密なつり合い
eq(3 * .5 - (1 + 2) * .5, 0, "no intercept score")
X = np.stack([np.ones(200), rng.normal(size=200), rng.uniform(size=200)], 1)
A = (rng.random(200) < expit(X @ [0, 1, -1] + .5 * X[:, 1] ** 2 - .5)).astype(float)
eta = np.zeros(3)
for _ in range(60):
    p = expit(X @ eta)
    eta += np.linalg.solve(X.T @ ((p * (1 - p))[:, None] * X), X.T @ (A - p))
p = expit(X @ eta)
for j in (1, 2):
    eq(np.average(X[A == 1, j], weights=1 - p[A == 1]), np.average(X[A == 0, j], weights=p[A == 0]), "exact balance")
# 上限つきの重み
ev, mm, K = np.array([.05, .5]), np.array([1., 0]), 5
lim = [np.sum(q * np.minimum(1 / q, K) * mm) / np.sum(q * np.minimum(1 / q, K)) for q in (ev, 1 - ev)]
eq(lim[0], .2, "cap1")
eq(lim[1], .5, "cap0")

# ---- 8.5
eq(.1 * np.sqrt(100 / 2), .7071, "d n=100", 1e-3)
eq(.1 * np.sqrt(10000 / 2), 7.071, "d n=10000", 1e-3)
for ee, vz in ((np.array([.1, .9]), 1 / .09), (np.array([.2, .8]), 6.25)):
    eq(np.mean(1 / ee + 1 / (1 - ee)), vz, "iv var")
    p1, p0 = ee[1] / ee.sum(), (1 - ee[1]) / (2 - ee.sum())
    eq(p1 * (1 - p0) + .5 * (p1 * p0 + (1 - p1) * (1 - p0)), ee[1], "c statistic")
for beta in (0, 1, 2.5):
    W = np.array([[1, -1], [1, 1.]])
    info = .25 * W.T @ W / 2
    C = (W * (beta * W[:, 1])[:, None]).mean(0)
    eq(4 * (beta ** 2 + 1) - C @ np.linalg.solve(info, C), 4, "prognostic")

# ---- 8.6 一様分布の最近傍距離（数値積分）
for n0 in (1, 5, 99):
    t = np.linspace(0, 1, 200001)
    eq(np.trapz((1 - t) ** n0, t), 1 / (n0 + 1), "B4 x=1", 1e-6)
    s = np.linspace(0, .5, 200001)
    eq(np.trapz((1 - 2 * s) ** n0, s), 1 / (2 * (n0 + 1)), "B4 x=1/2", 1e-6)
    for k in (1, 2, 3):
        from math import gamma
        for xk in (0.0, 0.3):
            side = np.minimum(xk + t, 1) - np.maximum(xk - t, 0)
            ok(np.trapz((1 - side ** k) ** n0, t) <= gamma(1 + 1 / k) * n0 ** (-1 / k) + 1e-6, "match bound")


# ---- 8.7 Lin と ANCOVA を、有限分布の母集団回帰の影響関数で確かめる
def rct_check(p, xs, px, m1, m0, s=1.0):
    at = []
    for i, xv in enumerate(xs):
        for a in (0, 1):
            for sg in (-1, 1):
                at.append((xv, a, (m1 if a else m0)[i] + sg * s, px[i] * (p if a else 1 - p) / 2))
    xa = np.array([t[0] for t in at], float)
    aa = np.array([t[1] for t in at], float)
    ya = np.array([t[2] for t in at])

    def ols(P, D, keep=1):
        return np.linalg.solve(D.T @ ((P * keep)[:, None] * D), D.T @ (P * keep * ya))

    def lin(_, P):
        xb = P @ xa
        D = np.stack([np.ones_like(xa), xa], 1)
        return ols(P, D, aa) @ [1, xb] - ols(P, D, 1 - aa) @ [1, xb]

    def anc(_, P):
        return ols(P, np.stack([np.ones_like(xa), aa, xa], 1))[1]

    def unadj(_, P):
        return P @ (aa * ya) / (P @ aa) - P @ ((1 - aa) * ya) / (P @ (1 - aa))

    return [gateaux_var(at, T) for T in (unadj, anc, lin)]


r = rct_check(.8, [-1, 1], [.5, .5], [-2, 2], [0, 0])
for got, want in zip(r, (11.25, 19.25, 10.25)):
    eq(got, want, "ancova example", 1e-5)
r = rct_check(.75, [-1, 1], [.5, .5], [-1, 1], [1, -1])
for got, want in zip(r, (32 / 3, 44 / 3, 28 / 3)):
    eq(got, want, "A4", 1e-5)
# 非線形な平均でも式 eq:08-lin と V(b) が成り立つ
for _ in range(20):
    p = rng.uniform(.1, .9)
    xs = np.array([-1.3, 0, .4, 2.0])
    px = rng.dirichlet([3] * 4)
    m1, m0 = rng.normal(size=4) * 2, rng.normal(size=4) * 2
    u, c, l = rct_check(p, xs, px, m1, m0)
    xc = xs - px @ xs
    sig = px @ xc ** 2
    b1, b0 = px @ (xc * m1) / sig, px @ (xc * m0) / sig
    bs, bc, q = (1 - p) * b1 + p * b0, p * b1 + (1 - p) * b0, 1 - p
    eq(u - l, bs ** 2 * sig / (p * q), "eq lin", 1e-3)
    eq(c, u + ((bc - bs) ** 2 - bs ** 2) * sig / (p * q), "V(bc)", 1e-3)

# ---- 標準化はモデルが誤りでも一致（母集団の尤度方程式を解く）
xs = np.array([-2., 0, 1, 3])
px = np.array([.3, .2, .3, .2])
pr = {1: np.array([.9, .2, .7, .4]), 0: np.array([.3, .6, .1, .8])}
p = .3
D = np.array([[1, a, v] for a in (0, 1) for v in xs], float)
w = np.concatenate([(1 - p) * px, p * px])
yy = np.concatenate([pr[0], pr[1]])
th = np.zeros(3)
for _ in range(50):
    g = expit(D @ th)
    th += np.linalg.solve(D.T @ ((w * g * (1 - g))[:, None] * D), D.T @ (w * (yy - g)))
for a in (0, 1):
    eq(px @ expit(th[0] + th[1] * a + th[2] * xs), px @ pr[a], "gcomp")

# ---- 演習の残り
ev, tau, pp = np.array([.05, .5, .95]), np.array([3, 1, 1.]), np.array([.2, .6, .2])
for h, want in ((np.ones(3), 1.4), (ev, 1.04), (ev * (1 - ev), 188 / 169), (np.array([0, 1, 0.]), 1)):
    eq(pp @ (h * tau) / (pp @ h), want, "B3")
n1, n0 = np.array([20, 60]), np.array([80, 40])
y1, y0 = np.array([12, 48]) / n1, np.array([24, 24]) / n0
eh = n1 / (n1 + n0)
for h, want in ((np.ones(2), .25), (eh, .225), (eh * (1 - eh), .24)):
    w1, w0 = n1 * h / eh, n0 * h / (1 - eh)
    eq(w1 @ y1 / w1.sum() - w0 @ y0 / w0.sum(), want, "A2")
eq(60 / 80 - 48 / 120, .35, "A2 crude")
# 冒頭の参照値（第7章の例題の分布）
eq(.852 - .544, .308, "crude")
# ex:08-std（2層の飽和モデル）。母集団の最小二乗とガトー型の有限差分で漸近分散を確かめる
def std_example():
    cells = []  # (x, a, P, E[Y], E[Y^2])
    for x_, e_, m0_, m1_ in ((0, .2, 0., 1.), (1, .5, 1., 4.)):
        for a_, p_, m_ in ((1, e_, m1_), (0, 1 - e_, m0_)):
            cells.append((x_, a_, .5 * p_, m_, m_ ** 2 + 1))
    z = lambda a_, x_: np.array([1., a_, x_, a_ * x_])
    Z_ = np.array([z(a_, x_) for x_, a_, *_ in cells])
    P_ = np.array([c[2] for c in cells])
    M_ = np.array([c[3] for c in cells])
    beta = np.linalg.solve(Z_.T @ (P_[:, None] * Z_), Z_.T @ (P_ * M_))
    tau = np.array([z(1, x_) @ beta - z(0, x_) @ beta for x_ in (0, 1)])
    eq(tau[0], 1, "std tau0")
    eq(tau[1], 3, "std tau1")
    D_ = sum(.5 * (z(1, x_) - z(0, x_)) for x_ in (0, 1))
    f = Z_ @ np.linalg.solve(Z_.T @ (P_[:, None] * Z_), D_)
    for k, (x_, a_, *_) in enumerate(cells):
        e_ = (.2, .5)[x_]
        eq(f[k], a_ / e_ - (1 - a_) / (1 - e_), "std representer")
    psi = tau.mean()
    var = sum(P_[k] * ((tau[c[0]] - psi) ** 2 + f[k] ** 2 * 1.0) for k, c in enumerate(cells))
    eq(var, 6.125, "std V")
    ht = sum(c[2] * c[4] / (.2, .5)[c[0]] ** 2 if c[1] else c[2] * c[4] / (1 - (.2, .5)[c[0]]) ** 2 for c in cells) - psi ** 2
    eq(ht, 165 / 8, "std V_HT")
    m = {a_: np.mean([c[3] for c in cells if c[1] == a_]) for a_ in (0, 1)}
    hj = sum(c[2] * (1 + (c[3] - m[c[1]]) ** 2) / ((.2, .5)[c[0]] if c[1] else 1 - (.2, .5)[c[0]]) ** 2 for c in cells)
    eq(hj, 429 / 32, "std V_H")


std_example()

print(f"check_ch08: {checks} checks OK")
