"""第9章の本文と解答の数値・反例・恒等式の検算。不一致なら非0で終了する。
式を写すのではなく、数値積分、差分、行列指数、固有値計算で同じ値が出るかを見る。"""
import sys
import numpy as np
from scipy.integrate import quad
from scipy.linalg import expm, eigh_tridiagonal
from scipy.stats import norm

FAIL = []


def check(name, cond):
    if not cond:
        FAIL.append(name)
        print("NG", name)


X = np.linspace(-30, 30, 120001)
dx = X[1] - X[0]


def integ(f):
    return np.sum(f) * dx


def lg(x, m, v):          # log normal density
    return -0.5 * np.log(2 * np.pi * v) - (x - m) ** 2 / (2 * v)


# 例 9.2: KL と chi^2
for m, v in [(0.7, 0.5), (-1.3, 1.7), (2.0, 1.0)]:
    p = np.exp(lg(X, m, v))
    lh = lg(X, m, v) - lg(X, 0, 1)
    check("KL", abs(integ(p * lh) - 0.5 * (m * m + v - 1 - np.log(v))) < 1e-8)
    c2 = integ(np.exp(2 * lg(X, m, v) - lg(X, 0, 1))) - 1
    f = np.exp(m * m / (2 - v)) / np.sqrt(v * (2 - v)) - 1
    check("chi2", abs(c2 - f) < 1e-7 * (1 + f))

# 演習 A1・例 9.5: OU の H' を差分と積分の両方で
th, sg, m0, v0 = 0.8, 1.3, 1.1, 0.4
s2 = sg ** 2 / (2 * th)


def state(t):
    return m0 * np.exp(-th * t), s2 + (v0 - s2) * np.exp(-2 * th * t)


def H(t):
    m, v = state(t)
    return integ(np.exp(lg(X, m, v)) * (lg(X, m, v) - lg(X, 0, s2)))


for t in [0.1, 0.7, 2.0]:
    m, v = state(t)
    p = np.exp(lg(X, m, v))
    dlh = -(X - m) / v + X / s2
    diss = -0.5 * sg ** 2 * integ(p * dlh ** 2)
    fd = (H(t + 1e-5) - H(t - 1e-5)) / 2e-5
    u = v / s2
    closed = -th * (m * m / s2 + (u - 1) ** 2 / u)
    check("OU diss", abs(fd - diss) < 1e-6 and abs(closed - diss) < 1e-8)
    check("OU H", abs(H(t) - 0.5 * (m * m / s2 + u - 1 - np.log(u))) < 1e-8)

# 例 9.6・演習 B3: 回転する OU（2次元を格子積分、時間は行列指数と分散の常微分方程式）
g = np.linspace(-9, 9, 361)
G1, G2 = np.meshgrid(g, g, indexing="ij")
da = (g[1] - g[0]) ** 2
for c, w0 in [(0.0, 0.5), (3.0, 0.5), (3.0, 1.0)]:
    A = np.array([[-1.0, -c], [c, -1.0]])
    mm0 = np.array([1.2, -0.4])

    def H2(t):
        m = expm(A * t) @ mm0
        v = 1 + (w0 - 1) * np.exp(-2 * t)
        lp = -np.log(2 * np.pi * v) - ((G1 - m[0]) ** 2 + (G2 - m[1]) ** 2) / (2 * v)
        lq = -np.log(2 * np.pi) - (G1 ** 2 + G2 ** 2) / 2
        p = np.exp(lp)
        d1 = -(G1 - m[0]) / v + G1
        d2 = -(G2 - m[1]) / v + G2
        return np.sum(p * (lp - lq)) * da, -np.sum(p * (d1 ** 2 + d2 ** 2)) * da, m, v

    for t in [0.2, 1.0]:
        h, diss, m, v = H2(t)
        fd = (H2(t + 1e-5)[0] - H2(t - 1e-5)[0]) / 2e-5
        check("rot diss", abs(fd - diss) < 1e-6)
        check("rot H", abs(h - ((mm0 @ mm0) * np.exp(-2 * t) / 2 + v - 1 - np.log(v))) < 1e-8)

# 反例 9.7: 定常でない基準
m = 1.5
for t in [0.3, 1.0]:
    def Hq(s):
        return integ(np.exp(lg(X, m * np.exp(-s), 1)) * (lg(X, m * np.exp(-s), 1) - lg(X, m, 1)))
    mt = m * np.exp(-t)
    dlh = -(X - mt) + (X - m)
    rhs = -integ(np.exp(lg(X, mt, 1)) * dlh ** 2)
    lhs = (Hq(t + 1e-5) - Hq(t - 1e-5)) / 2e-5
    check("nonstat", lhs > 0 and rhs < 0 and abs(Hq(t) - m * m * (1 - np.exp(-t)) ** 2 / 2) < 1e-8)

# 反例 9.8: 境界
rhs = -quad(lambda x: 1 / (0.5 + x), 0, 1)[0]
bd = 0.5 * (2 * (np.log(1.5) + 1) - 2 * (np.log(0.5) + 1))
check("bdry", abs(rhs + np.log(3)) < 1e-10 and abs(bd - np.log(3)) < 1e-12 and abs(rhs + bd) < 1e-10)

# データ処理: ランダムな有限の核
rng = np.random.default_rng(9)
for _ in range(2000):
    mu, nu = rng.dirichlet(np.ones(5)), rng.dirichlet(np.ones(5))
    K = rng.dirichlet(np.ones(4) * 0.3, size=5)
    kl = lambda p, q: np.sum(p[p > 0] * np.log(p[p > 0] / q[p > 0]))
    check("dpi", kl(mu @ K, nu @ K) <= kl(mu, nu) + 1e-12)

# ガウスの LSI（試験関数）と指数関数の等号、PI への展開
gam = np.exp(lg(X, 0, 1))


def ent(f2, w):
    f = np.where(f2 > 0, f2, 1.0)
    M = integ(f2 * w)
    return integ(f2 * np.log(f) * w) - M * np.log(M)


for f, df in [(np.sin(X) + 0.3 * X, np.cos(X) + 0.3), (np.tanh(2 * X), 2 / np.cosh(2 * X) ** 2),
              (1 + X ** 2, 2 * X)]:
    check("LSI gauss", ent(f ** 2, gam) <= 2 * integ(df ** 2 * gam) + 1e-9)
for c in [0.5, -2.0, 3.0]:
    f2 = np.exp(c * X)
    lhs, rhs = ent(f2, gam), 2 * integ(c * c / 4 * f2 * gam)
    check("LSI eq", abs(lhs - rhs) < 1e-7 * rhs)
for eps in [1e-2, 1e-3]:
    gg = np.sin(X) + np.exp(-X ** 2)
    var = integ(gg ** 2 * gam) - integ(gg * gam) ** 2
    check("expand", abs(ent((1 + eps * gg) ** 2, gam) / (2 * eps ** 2) - var) < 5 * eps)

# 系 9.18・演習 A2: c=8
check("A2", abs(ent(np.exp(1.0 * X), np.exp(lg(X, 0, 4))) / integ(np.exp(X) / 4 * np.exp(lg(X, 0, 4))) - 8) < 1e-6)


# 固有値の計算（形式 int f'^2 dpi、対称な差分）
def gap(Phi, L, N):
    h = 2 * L / N
    x = -L + h * (np.arange(N) + 0.5)
    face = -L + h * np.arange(1, N)
    w = Phi(x)
    off = -np.exp(-Phi(face) + 0.5 * (w[1:] + w[:-1])) / h ** 2
    d = np.zeros(N)
    d[:-1] += np.exp(-Phi(face) + w[:-1]) / h ** 2
    d[1:] += np.exp(-Phi(face) + w[1:]) / h ** 2
    return eigh_tridiagonal(d, off, select="i", select_range=(0, 2))[0]


ev = gap(lambda x: np.sqrt(1 + x * x), 80, 8000)
check("laplace PI", ev[1] >= 1 / (4 * np.e))
for gv, dg in [(np.arctan(X), 1 / (1 + X ** 2)), (np.sin(X / 3), np.cos(X / 3) / 3)]:
    w = 0.5 * np.exp(-np.abs(X))
    var = integ(gv ** 2 * w) - integ(gv * w) ** 2
    check("PI laplace0", var <= 4 * integ(dg ** 2 * w))
check("x-sqrt", abs(1e4 - np.sqrt(1 + 1e8)) < 1e-3)

# 例題 9.2: 二重井戸 D=0.05（lambda_P = gap of int f'^2 dpi）
D = 0.05
lamP = gap(lambda x: (x ** 4 / 4 - x ** 2 / 2) / D, 2.5, 4000)[1]
asym = np.sqrt(2) / (np.pi * D) * np.exp(-1 / (4 * D))
print("double well lambda_P", lamP, "asymptotic", asym, "ratio", lamP / asym)
check("well", abs(asym - 0.061) < 5e-4 and 0.85 < lamP / asym < 1.05)
lamP2 = gap(lambda x: (x ** 4 / 4 - x ** 2 / 2) / 0.025, 2.5, 4000)[1]
a2 = np.sqrt(2) / (np.pi * 0.025) * np.exp(-10)
check("well limit", abs(lamP2 / a2 - 1) < abs(lamP / asym - 1))
xs = np.linspace(-1.2, -1e-6, 1000)
check("W cond", np.all(xs ** 4 / 4 - xs ** 2 / 2 < 0) and -1.2 ** 3 + 1.2 < 0 and 3 * 1.2 ** 2 - 1 > 0)

# 例題 9.1
check("r1 log300", abs(np.log(300) - 5.704) < 1e-3)
H1 = 0.5 * (9 * np.exp(-2) - np.exp(-2) - np.log(1 - np.exp(-2)))
check("r1 H1", abs(H1 - 0.614) < 6e-4)
T = 1 + np.log(np.sqrt(H1 / 2) / 0.005)
check("r1 T", abs(T - 5.71) < 6e-3)
for t, m, v in [(np.log(300), 3 * np.exp(-np.log(300)), 1.0), (T, 3 * np.exp(-T), 1 - np.exp(-2 * T))]:
    tv = 0.5 * integ(np.abs(np.exp(lg(X, m, v)) - gam))
    check("r1 tv", tv <= 0.005)

# 距離の反例（大きな指数は対数で計算）
for n in [50, 200]:
    for eps, ld in [(1 / n, -n * n), (1 / n, -3 * np.log(n))]:
        d = np.exp(ld)
        la = np.log(eps) - ld
        big = np.logaddexp(np.log1p(-eps), la)
        muA = eps + (1 - eps) * d
        Hv = muA * big + (1 - muA) * np.log1p(-eps)
        if ld == -n * n:
            check("(i)", abs(Hv / n - 1) < 0.2)
        else:
            check("(ii)", 0.5 < Hv / (2 * np.log(n) / n) < 1.5 and eps ** 2 * (1 - d) / d > 0.9 * n)
for n in [30, 100, 1000]:
    eps, d = n ** -2.0, np.exp(-n) / 2
    muA = eps + (1 - eps) * d
    Hv = muA * np.logaddexp(np.log1p(-eps), np.log(eps) - (-n - np.log(2))) + (1 - muA) * np.log1p(-eps)
    sec = 2 * (1 - eps) + eps * (n * n + 2 * n + 2)
    check("(iv)", 0.5 < Hv * n < 1.3 and abs(sec - 3) < 3 / n)
check("(iv) moment", abs(quad(lambda e: (10 + e) ** 2 * np.exp(-e), 0, np.inf)[0] - (100 + 20 + 2)) < 1e-6)

# 順序の不等式
for m, v in [(0.5, 0.8), (2.0, 1.2)]:
    Hv = 0.5 * (m * m + v - 1 - np.log(v))
    c2 = np.exp(m * m / (2 - v)) / np.sqrt(v * (2 - v)) - 1
    tv = 0.5 * integ(np.abs(np.exp(lg(X, m, v)) - gam))
    check("order", Hv <= np.log1p(c2) <= c2 and tv <= np.sqrt(Hv / 2) and tv <= np.sqrt(c2) / 2)

# 分散だけのずれ: H(t) <= e^{-4t} H(0)、平均のずれは e^{-2t}
tt = np.linspace(0, 6, 601)
for w0 in [0.05, 0.25, 0.9]:
    v = 1 + (w0 - 1) * np.exp(-2 * tt)
    h = 0.5 * (v - 1 - np.log(v))
    check("fast", np.all(h <= np.exp(-4 * tt) * h[0] * (1 + 1e-7) + 1e-15))

# クラマース（演習 C2）
A = np.array([[0.0, 1.0], [-1.0, -1.0]])
w = np.sqrt(3) / 2
x0 = 1.7
for t in np.linspace(0, 8, 81):
    mv = expm(A * t) @ np.array([x0, 0.0])
    f = np.array([x0 * np.exp(-t / 2) * (np.cos(w * t) + np.sin(w * t) / np.sqrt(3)),
                  -2 * x0 / np.sqrt(3) * np.exp(-t / 2) * np.sin(w * t)])
    check("kr sol", np.allclose(mv, f, atol=1e-10))
    ratio = (mv @ mv) / (x0 ** 2 * np.exp(-t))
    check("kr bound", 2 / 3 - 1e-9 <= ratio <= 2 + 1e-9)
Hk = lambda t: 0.5 * np.sum((expm(A * t) @ np.array([x0, 0.0])) ** 2)
t = 1e-2
check("kr cubic", abs((Hk(t) - Hk(0)) / (-x0 ** 2 * t ** 3 / 3) - 1) < 0.02 and Hk(t) > np.exp(-0.01 * t) * Hk(0))
# 2次元格子で散逸 = H'
m = expm(A * 0.9) @ np.array([x0, 0.0])
p = np.exp(-((G1 - m[0]) ** 2 + (G2 - m[1]) ** 2) / 2) / (2 * np.pi)
diss = -np.sum(p * m[1] ** 2) * da
check("kr diss", abs((Hk(0.9 + 1e-5) - Hk(0.9 - 1e-5)) / 2e-5 - diss) < 1e-6)

# 演習 B1
check("B1", abs(np.log(500) - 6.21) < 5e-3 and abs(50 + np.log(50) - 53.9) < 0.02)
r = 2 * norm.ppf(0.505)
check("B1 tv", abs(r - 0.025) < 1e-4 and abs(np.log(10 / r) - 5.99) < 0.01)
# 演習 B2: 定数を固有値と比べる
for beta in [0.5, -1.5]:
    lam = gap(lambda x: x ** 2 / 2 + beta * np.cos(x), 10, 4000)[1]
    check("B2", lam >= np.exp(-2 * abs(beta)) and (abs(beta) >= 1 or lam >= 1 - abs(beta)))
# 演習 C1
check("C1", abs(np.exp(-2) - 0.135) < 1e-3 and abs(norm.sf(2) - 0.0228) < 5e-5)

# 命題 9.3（積の分布）: 2次元の格子積分
for (m1, v1), (m2, v2) in [((0.5, 0.7), (-1.0, 1.4))]:
    l1 = -0.5 * np.log(v1) - (G1 - m1) ** 2 / (2 * v1) + G1 ** 2 / 2
    l2 = -0.5 * np.log(v2) - (G2 - m2) ** 2 / (2 * v2) + G2 ** 2 / 2
    pi2 = np.exp(-(G1 ** 2 + G2 ** 2) / 2) / (2 * np.pi)
    Hp = np.sum(pi2 * np.exp(l1 + l2) * (l1 + l2)) * da
    Hs = sum(0.5 * (m * m + v - 1 - np.log(v)) for m, v in [(m1, v1), (m2, v2)])
    check("product H", abs(Hp - Hs) < 1e-6)

# 命題（積の LSI）: 試験関数
pi2 = np.exp(-(G1 ** 2 + G2 ** 2) / 2) / (2 * np.pi)
f2 = (1 + np.sin(G1 + 2 * G2) * 0.5 + 0.2 * G1) ** 2
g1 = np.cos(G1 + 2 * G2) * 0.5 + 0.2
g2 = np.cos(G1 + 2 * G2)
M = np.sum(f2 * pi2) * da
E2 = np.sum(f2 * np.log(np.where(f2 > 0, f2, 1)) * pi2) * da - M * np.log(M)
check("tensor LSI", E2 <= 2 * np.sum((g1 ** 2 + g2 ** 2) * pi2) * da)

# 系（一意性）の反例: N(0,4I) は回転の流れで定常
p4 = lambda x, y: np.exp(-(x * x + y * y) / 8)
e = 1e-5
for x, y in [(0.3, 1.1), (-2.0, 0.5)]:
    div = (-(y) * (p4(x + e, y) - p4(x - e, y)) + x * (p4(x, y + e) - p4(x, y - e))) / (2 * e)
    check("radial stationary", abs(div) < 1e-9)

# 有限体積法の対角成分（本文の約1.3e3と、CN の非負性の条件）
from fv_ch15 import operator
_, _, Q, _, _ = operator(lambda y: y * y / 2, lambda y: np.ones_like(y), -8.0, 8.0, 400)
qmax = np.max(np.abs(Q.diagonal()))
check("CN cond", 1.2e3 < qmax < 1.35e3 and 1e-3 * qmax <= 2)

# 図9.4 の式（低減衰の H(t)/H(0)）
for t in [0.3, 1.7, 4.2]:
    f = np.exp(-t) * (4 / 3 - np.cos(np.radians(99.239 * t)) / 3 + np.sin(np.radians(99.239 * t)) / np.sqrt(3))
    check("fig kinetic", abs(f - Hk(t) / Hk(0)) < 1e-4)

# chi^2 の減衰の式（回転する OU、2次元）
A = np.array([[-1.0, -2.0], [2.0, -1.0]])


def chi2rot(t):
    m = expm(A * t) @ np.array([0.6, -0.2])
    lq = -np.log(2 * np.pi) - (G1 ** 2 + G2 ** 2) / 2
    h = np.exp(m[0] * G1 + m[1] * G2 - (m @ m) / 2)
    q = np.exp(lq)
    return np.sum((h - 1) ** 2 * q) * da, -np.sum(q * 2 * h ** 2 * (m @ m)) * da


fd = (chi2rot(0.4 + 1e-5)[0] - chi2rot(0.4 - 1e-5)[0]) / 2e-5
check("chi2 diss", abs(fd - chi2rot(0.4)[1]) < 1e-6)

# 混合正規分布の例題
for mm in [1.0, 2.0, 4.0]:
    w = 0.5 * (np.exp(lg(X, mm, 1)) + np.exp(lg(X, -mm, 1)))
    f = np.clip(X, -1, 1)
    var = integ(f * f * w) - integ(f * w) ** 2
    diric = integ((np.abs(X) <= 1) * w)
    lam = gap(lambda x: x * x / 2 - np.log(np.cosh(mm * x)), mm + 9, 6000)[1]
    bound = 4 / np.sqrt(2 * np.pi) * np.exp(-(mm - 1) ** 2 / 2)
    check("mix", var >= 0.5 and lam <= diric / var + 1e-3 and lam <= bound and lam <= 1 / (1 + mm * mm) + 1e-4)
check("mix num", abs(4 / np.sqrt(2 * np.pi) * np.exp(-4.5) - 0.0177) < 1e-4)
for mm in [0.5, 0.9]:
    lam = gap(lambda x: x * x / 2 - np.log(np.cosh(mm * x)), 10, 6000)[1]
    check("mix BE", 1 - mm * mm <= lam <= 1 / (1 + mm * mm) + 1e-4)

# 交差項を足した量 Q' = -Q
for t in np.linspace(0, 5, 11):
    m = expm(np.array([[0.0, 1.0], [-1.0, -1.0]]) * t) @ np.array([x0, 0.0])
    Qv = m @ m + m[0] * m[1]
    check("Q decay", abs(Qv - x0 ** 2 * np.exp(-t)) < 1e-10)
ts = np.linspace(0, 20, 20001)
rat = 4 / 3 - np.cos(np.sqrt(3) * ts) / 3 + np.sin(np.sqrt(3) * ts) / np.sqrt(3)
check("C2 range", abs(rat.max() - 2) < 1e-5 and abs(rat.min() - 2 / 3) < 1e-5)

if FAIL:
    print("FAILED", sorted(set(FAIL)))
    sys.exit(1)
print("check_ch09: all passed")
