"""第28章の本文と解答の数値・有限の反例・恒等式の確認。

式を書き写すのでなく、別の方法(最小2乗、直接の最小化、離散化、数値積分、
格子探索)で同じ値が出るかを見る。1つでも合わなければ非0で終わる。
乱数は固定の seed で、恒等式の確認にだけ使う。
"""
import sys
from fractions import Fraction as F
from itertools import product

import numpy as np
from scipy import integrate, optimize

rng = np.random.default_rng(2028)
FAIL = []
N = 0


def ok(name, cond):
    global N
    N += 1
    if not bool(cond):
        FAIL.append(name)
        print("FAIL", name)


def close(name, a, b, tol=1e-9):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok(name + f" got={a} want={b}", np.allclose(a, b, rtol=0, atol=tol))


def lsq(B, y):
    return np.linalg.lstsq(B, y, rcond=None)[0]


def tik_aug(A, y, alpha, x0=None):
    """チホノフの解を、拡大した最小2乗として解く(正規方程式を使わない)。"""
    n = A.shape[1]
    x0 = np.zeros(n) if x0 is None else x0
    B = np.vstack([A, np.sqrt(alpha) * np.eye(n)])
    return lsq(B, np.concatenate([y, np.sqrt(alpha) * x0]))


# ---------- 条件付き期待値 ----------
def block_project(x, p, blocks):
    B = np.array([[1.0 if i in b else 0.0 for b in blocks] for i in range(len(x))])
    s = np.sqrt(p)
    return B @ lsq(B * s[:, None], x * s)


x = np.array([1.0, 3, 4, 8])
p = np.full(4, 0.25)
w = block_project(x, p, [{0, 1}, {2, 3}])
close("ce example", w, [2, 2, 6, 6])
close("ce var", [np.var(x), np.mean((x - w) ** 2), np.var(w)], [6.5, 2.5, 4])
x = np.arange(1.0, 7)
w = block_project(x, np.full(6, 1 / 6), [{0, 1, 2}, {3, 4, 5}])
close("A1", w, [2, 2, 2, 5, 5, 5])
close("A1 var", [np.var(x), np.mean((x - w) ** 2), np.var(w)], [35 / 12, 2 / 3, 9 / 4])
# L^1 の条件付き期待値は L^1 距離の最小化ではない
cs = np.linspace(0, 1, 1001)
obj = 0.2 * np.abs(1 - cs) + 0.8 * np.abs(cs)
ok("L1 not nearest: argmin=0, mean=0.2", cs[np.argmin(obj)] == 0 and obj[200] > obj[0])

# ---------- 正定値の核 ----------
for _ in range(50):
    d, n, m = 3, 7, int(rng.integers(1, 5))
    X = rng.normal(size=(n, d))
    G = (X @ X.T) ** m
    ok("B8 poly kernel PSD", np.linalg.eigvalsh(G).min() > -1e-8 * max(1, abs(G).max()))

# A2: K=1+xy
a, b = 1.3, -0.7
for y0 in [-2.0, 0.0, 0.5, 3.0]:
    # K_y の係数は (1, y)。内積は係数のユークリッド内積
    close("A2 reproducing", np.dot([a, b], [1, y0]), a + b * y0)


def Kmin(s, t):
    return np.minimum.outer(np.asarray(s, float), np.asarray(t, float))


# |f(x)-f(y)| <= ||f|| |x-y|^{1/2}
for _ in range(100):
    xs, c = rng.uniform(0, 1, 6), rng.normal(size=6)
    nf = np.sqrt(c @ Kmin(xs, xs) @ c)
    s, t = rng.uniform(0, 1, 2)
    f = Kmin([s, t], xs) @ c
    ok("min modulus", abs(f[0] - f[1]) <= nf * np.sqrt(abs(s - t)) + 1e-12)

# ---------- カーネルリッジ回帰(2点の例題) ----------
xs, y, rho = np.array([0.25, 0.75]), np.array([1.0, 1.0]), 0.25
K = Kmin(xs, xs)


def J_of(c):
    return np.sum((y - K @ c) ** 2) + rho * c @ K @ c


r = optimize.minimize(J_of, np.zeros(2), method="BFGS", options={"gtol": 1e-12})
close("KRR c (direct min)", r.x, [12 / 7, 4 / 7], 1e-5)
c = np.array([12 / 7, 4 / 7])
close("KRR fitted", K @ c, [4 / 7, 6 / 7])
close("KRR residual = rho c", y - K @ c, rho * c)
# 有理数で (K+rho I)c=y
M = [[F(1, 2), F(1, 4)], [F(1, 4), F(1, 1)]]
cf = [F(12, 7), F(4, 7)]
ok("KRR exact", all(M[i][0] * cf[0] + M[i][1] * cf[1] == 1 for i in range(2)))

# ガウス過程: (f(1/2), Y1, Y2) の条件付けを精度行列で
pts = np.array([0.5, 0.25, 0.75])
S = Kmin(pts, pts) + np.diag([0, 0.25, 0.25])
P = np.linalg.inv(S)
close("GP mean", -(P[0, 1:] @ y) / P[0, 0], 5 / 7)
close("GP var", 1 / P[0, 0], 3 / 14)

# B3: データを増やすと事後分散は増えない
for _ in range(100):
    xs_ = rng.uniform(0.01, 1, 6)
    t = rng.uniform(0.01, 1)
    prev = t
    for n in range(1, 7):
        G = Kmin(xs_[:n], xs_[:n]) + 0.1 * np.eye(n)
        k = Kmin([t], xs_[:n])[0]
        v = t - k @ np.linalg.solve(G, k)
        ok("B3 monotone", v <= prev + 1e-10 and v >= -1e-10)
        prev = v

# 偏りと分散の分解(式 ridgebv): 雑音の共分散を使った厳密な計算と比べる
G = Kmin(rng.uniform(0, 1, 5), rng.uniform(0, 1, 5))
X_ = rng.uniform(0.05, 1, 5)
G = Kmin(X_, X_)
H = G @ np.linalg.inv(G + 0.3 * np.eye(5))
th_f = rng.normal(size=5)
mu, W = np.linalg.eigh(G)
lhs = np.sum((H @ th_f - th_f) ** 2) + 0.04 * np.trace(H @ H.T)
rhs = np.sum((0.3 / (mu + 0.3)) ** 2 * (W.T @ th_f) ** 2) + 0.04 * np.sum((mu / (mu + 0.3)) ** 2)
close("ridge bias-variance", lhs, rhs)

# A3
cs = np.linspace(0, 6, 60001)
J = (3 - cs * 0.5) ** 2 + 0.5 * cs**2 * 0.5
close("A3 c", cs[np.argmin(J)], 3, 1e-4)
close("A3 J", J.min(), 4.5, 1e-8)

# B1: ノルムの2式
xs_, ys_ = np.array([0.25, 0.75]), np.array([1.0, 1.0])
close("B1 quad form", ys_ @ np.linalg.solve(Kmin(xs_, xs_), ys_), 4)
dx = np.diff(np.concatenate([[0], xs_]))
dy = np.diff(np.concatenate([[0], ys_]))
close("B1 slopes", np.sum(dy**2 / dx), 4)
# B1: 細かい格子の上の最小ノルム補間(差分ノルム)でも 4
h = 1 / 200
D = (np.eye(200) - np.eye(200, k=-1)) / np.sqrt(h)
C = np.zeros((2, 200))
C[0, 49] = C[1, 149] = 1
Q = D.T @ D
kkt = np.block([[2 * Q, C.T], [C, np.zeros((2, 2))]])
sol = np.linalg.solve(kkt, np.concatenate([np.zeros(200), ys_]))[:200]
close("B1 grid minimum", sol @ Q @ sol, 4, 1e-8)

# B2: max(0,1-a)+lam a^2/kappa の最小点
for kappa, lam in [(1.0, 0.1), (1.0, 2.0), (3.0, 0.5), (0.5, 0.4)]:
    a_ = np.linspace(-1, 3, 400001)
    val = np.maximum(0, 1 - a_) + lam * a_**2 / kappa
    close("B2", a_[np.argmin(val)], min(1, kappa / (2 * lam)), 2e-5)

# representer: 単調非減少だけでは V の外にも最小点がある(本文の種類の例)
# Omega(r)=0, データ1点。f(x1)=y1 を満たすものは V の外にもある
xs_ = np.array([0.5, 1.0])
h_perp = np.linalg.solve(Kmin(xs_, xs_), np.array([0.0, 1.0]))
close("representer monotone only: h(x1)=0", Kmin([0.5], xs_) @ h_perp, [0])
ok("representer monotone only: h != 0", h_perp @ Kmin(xs_, xs_) @ h_perp > 0)

# C4: 定数項つき
for _ in range(20):
    n = 5
    X_ = rng.uniform(0.05, 1, n)
    G = Kmin(X_, X_)
    yy, rr = rng.normal(size=n), 0.2
    sysm = np.block([[G + rr * np.eye(n), np.ones((n, 1))], [np.ones((1, n)), np.zeros((1, 1))]])
    s_ = np.linalg.solve(sysm, np.concatenate([yy, [0]]))
    L = np.linalg.cholesky(G + 1e-14 * np.eye(n))
    Bm = np.block([[G, np.ones((n, 1))], [np.sqrt(rr) * L.T, np.zeros((n, 1))]])
    z = lsq(Bm, np.concatenate([yy, np.zeros(n)]))

    def Jb(v):
        return np.sum((yy - v[n] - G @ v[:n]) ** 2) + rr * v[:n] @ G @ v[:n]

    close("C4 min value", Jb(s_), Jb(z), 1e-6)
    Mi = np.linalg.inv(G + rr * np.eye(n))
    res = yy - s_[n]
    close("C4 value formula", Jb(s_), rr * res @ Mi @ res, 1e-8)

# ---------- min の核の固有値(マーサー) ----------
n = 2000
t = (np.arange(n) + 0.5) / n
ev = np.linalg.eigvalsh(Kmin(t, t) / n)[::-1]
lam = 1 / ((np.arange(1, 6) - 0.5) * np.pi) ** 2
ok("min eigenvalues (midpoint Nystrom)", np.max(np.abs(ev[:5] / lam - 1)) < 1e-4)
close("trace", ev.sum(), 0.5, 1e-9)
close("sum lambda^2 (grid)", np.sum(ev**2), 1 / 6, 1e-6)
close("double integral", integrate.dblquad(lambda s, u: min(s, u) ** 2, 0, 1, 0, 1)[0], 1 / 6, 1e-6)
j = np.arange(1, 200001)
close("sum (2j-1)^-4", np.sum((2.0 * j - 1) ** -4), np.pi**4 / 96, 1e-12)

# C1: sum <Vh,e_j>^2/lambda_j = int h^2 (h=1+t で数値積分)
h_ = lambda s: 1 + s
Vh = lambda s: s + s**2 / 2
tot = 0.0
for jj in range(1, 201):
    om = (jj - 0.5) * np.pi
    ip = integrate.quad(Vh, 0, 1, weight="sin", wvar=om)[0] * np.sqrt(2)
    tot += ip**2 * om**2
close("C1 Parseval (partial sum)", tot, 7 / 3, 0.02)
ok("C1 partial sum below", tot <= 7 / 3)

# C2: S_n の平均と分散(カイ2乗の厳密な値)
for nn in [4, 100]:
    Z = rng.normal(size=(200000, nn)) / np.sqrt(nn)
    Sn = (Z**2).sum(1)
    close("C2 mean", Sn.mean(), 1, 0.01)
    close("C2 var", Sn.var(), 2 / nn, 0.03 * 2 / nn)

# ---------- 作用素 V の特異値と x=1 の係数 ----------
n = 2000
V = np.tril(np.ones((n, n))) / n - np.eye(n) / (2 * n)
U, sv, Vt = np.linalg.svd(V)
ok("V singular values", np.max(np.abs(sv[:5] * (np.arange(1, 6) - 0.5) * np.pi - 1)) < 1e-4)
om = (np.arange(1, 6) - 0.5) * np.pi
t = (np.arange(n) + 0.5) / n
for k, o in enumerate(om):
    v = np.sqrt(2) * np.cos(o * t)
    close("C6 coefficient", v.sum() / n, np.sqrt(2) * (-1) ** k / o, 1e-5)
# C6: nu<1/4 で部分和が頭打ち、nu=1/4 で log 発散
om = (np.arange(1, 10**6 + 1) - 0.5) * np.pi
for nu, bounded in [(0.15, True), (0.25, False)]:
    cs_ = np.cumsum(om ** (4 * nu - 2))
    inc1, inc2 = cs_[10**5 - 1] - cs_[10**4 - 1], cs_[10**6 - 1] - cs_[10**5 - 1]
    if bounded:
        ok("C6 converges", inc2 < 0.5 * inc1)
    else:
        close("C6 log divergence", inc2, inc1, 1e-4)

# 例題(ピカール): y=s は解ける(和=1)、y=1 は発散
om = (np.arange(1, 10**6 + 1) - 0.5) * np.pi
close("picard y=s", np.sum(2 / om**2), 1, 1e-5)
for k in range(1, 4):
    o = (k - 0.5) * np.pi
    close("picard coef s", np.sqrt(2) * integrate.quad(lambda s: s, 0, 1, weight="sin", wvar=o)[0],
          np.sqrt(2) * (-1) ** (k + 1) / o**2)
    close("picard coef 1", np.sqrt(2) * integrate.quad(lambda s: 1.0, 0, 1, weight="sin", wvar=o)[0],
          np.sqrt(2) / o)

# A4
for pp, inl2, solvable in [(0.4, False, False), (1.0, True, False), (2.0, True, True)]:
    def inc(q):
        j_ = np.arange(1, 10**6 + 1, dtype=float)
        t_ = j_**-q
        return t_[10**5:].sum() < 0.5 * t_[10**4:10**5].sum()

    ok("A4 y in l2", inc(2 * pp) == inl2)
    ok("A4 solvable", inc(2 * pp - 2) == solvable if 2 * pp - 2 > 0 else not solvable)

# ---------- チホノフ ----------
for al in [1e-4, 0.01, 0.25, 3.0]:
    res = optimize.minimize_scalar(lambda s: -s / (s * s + al), bounds=(1e-8, 100), method="bounded",
                                   options={"xatol": 1e-12})
    close("filter max", -res.fun * 2 * np.sqrt(al), 1, 1e-6)
    close("filter argmax", res.x / np.sqrt(al), 1, 1e-4)
close("A5", [0.1 / (0.01 + 0.01), 0.25 / (0.25 + 0.25)], [5, 0.5])

for _ in range(30):
    A = rng.normal(size=(6, 4)) @ np.diag([1, 0.3, 0.05, 0.001])
    yy = rng.normal(size=6)
    al = 10 ** rng.uniform(-5, 0)
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    xf = Vt.T @ (s / (s**2 + al) * (U.T @ yy))
    close("filter formula vs augmented LSQ", tik_aug(A, yy, al), xf, 1e-6 * max(1, np.abs(xf).max()))
    x0 = rng.normal(size=4)
    xb = x0 + np.linalg.solve(A.T @ A + al * np.eye(4), A.T @ (yy - A @ x0))
    close("B9", tik_aug(A, yy, al, x0), xb, 1e-6 * max(1, np.abs(xb).max()))
    # 単調性
    al2 = al * 5
    x1, x2 = tik_aug(A, yy, al), tik_aug(A, yy, al2)
    ok("monotone norm", np.linalg.norm(x2) <= np.linalg.norm(x1) + 1e-10)
    ok("monotone residual", np.linalg.norm(A @ x2 - yy) >= np.linalg.norm(A @ x1 - yy) - 1e-10)

# 2次元の例の表と不一致原理
A = np.diag([1.0, 0.01])
xd = np.array([1.0, 1.0])
yd = A @ xd + np.array([0, 0.02])
table = {0.0: (0, 3, 2, 2.0), 1e-4: (1e-4, 1.5, 0.5, 0.50), 3e-4: (3e-4, 0.75, 0.25, 0.25),
         1e-3: (1e-3, 0.27, 0.73, 0.73), 1e-2: (1e-2, 0.030, 0.97, 0.97)}
for al, (e1, x2, e2, et) in table.items():
    xa = tik_aug(A, yd, al) if al > 0 else np.linalg.solve(A, yd)
    close("table e1", abs(xa[0] - 1), e1, 0.02 * max(e1, 1e-12))
    close("table x2", xa[1], x2, 0.005)
    close("table e2", abs(xa[1] - 1), e2, 0.005)
    close("table total", np.linalg.norm(xa - xd), et, 0.005)
al = optimize.brentq(lambda a_: np.linalg.norm(A @ tik_aug(A, yd, a_) - yd) - 1.1 * 0.02, 1e-7, 1e-1, xtol=1e-14)
xa = tik_aug(A, yd, al)
close("discrepancy alpha", al, 2.75e-4, 5e-6)
close("discrepancy x2", xa[1], 0.80, 0.005)
close("discrepancy error", np.linalg.norm(xa - xd), 0.20, 0.005)

# 飽和の例: sup >= delta^{2/3}/5 (対角の例を k<=5000 で打ち切る。下からの評価になる)
k = np.arange(1, 5001, dtype=float)
sig = 1 / k
for dl in [1.0, 0.3, 0.1, 1e-2, 1e-3, 1e-4]:
    for al in np.logspace(-6, 1, 141):
        g = sig / (sig**2 + al)
        bias = al / (1 + al)
        m = int(np.argmax(g))
        # 雑音は u_m の向き。m が偏りと同じ向き(m=0)なら足し合わせ、違えば直交する
        err = dl * g[0] + bias if m == 0 else np.hypot(dl * g[m], bias)
        ok("saturation lower bound", err >= dl ** (2 / 3) / 5 - 1e-12)

# ソース条件の上界
for nu in [0.1, 0.5, 0.9, 1.0]:
    cnu = 1.0 if nu == 1 else nu**nu * (1 - nu) ** (1 - nu)
    for al in [1e-4, 0.1, 2.0]:
        lm = np.concatenate([np.logspace(-10, 6, 200001)])
        val = (al * lm**nu / (lm + al)).max()
        ok("source sup", val <= cnu * al**nu * (1 + 1e-10))
        if nu < 1:
            close("source sup attained", val / (cnu * al**nu), 1, 1e-6)
    # ランダムな対角作用素で定理の上界
    for _ in range(20):
        s = np.sort(10 ** rng.uniform(-4, 0, 30))[::-1]
        ww = rng.normal(size=30)
        xd_ = s ** (2 * nu) * ww
        dl = 10 ** rng.uniform(-6, -1)
        e = rng.normal(size=30)
        e *= dl / np.linalg.norm(e)
        al = (dl / np.linalg.norm(ww)) ** (2 / (2 * nu + 1))
        xa = s * (s * xd_ + e) / (s**2 + al)
        bnd = (0.5 + cnu) * dl ** (2 * nu / (2 * nu + 1)) * np.linalg.norm(ww) ** (1 / (2 * nu + 1))
        ok("source rate", np.linalg.norm(xa - xd_) <= bnd * (1 + 1e-10))
# C3
for al in [1e-4, 0.3]:
    s = np.logspace(-8, 4, 400001)
    close("C3 sup1", (al * s / (s**2 + al)).max(), np.sqrt(al) / 2, 1e-6 * np.sqrt(al))
    ok("C3 sup2", (al * s**2 / (s**2 + al)).max() <= al)

# B4
for s_ in [1e-3, 1e-5]:
    nn = np.arange(1, 2000)
    j_ = np.arange(1, 10**6 + 1, dtype=float)
    tail = np.cumsum((j_**-4)[::-1])[::-1]
    mse = s_**2 * np.cumsum(nn.astype(float) ** 2) + tail[nn]
    nbest = nn[np.argmin(mse)]
    ok("B4 n^3 ~ 1/s", 0.6 < nbest**3 * s_ < 1.6)
    ok("B4 mse ~ s", 0.4 < mse.min() / s_ < 1.0)

# C5: 2つの候補の和の下界は三角不等式。小さい特異値で同じデータを許す
sj, dl = 0.009, 0.01
for _ in range(100):
    R0 = rng.normal(size=4)
    v = np.zeros(4)
    v[2] = 1
    ok("C5", max(np.linalg.norm(R0 - v), np.linalg.norm(R0 + v)) >= 1 and sj <= dl)

# 数値微分
for M2, dl in [(1.0, 1e-4), (1.0, 1e-2), (3.0, 1e-6)]:
    f = lambda h: 2 * dl / h + M2 * h / 2
    res = optimize.minimize_scalar(f, bounds=(1e-7, 10), method="bounded", options={"xatol": 1e-12})
    close("forward h", res.x / (2 * np.sqrt(dl / M2)), 1, 1e-4)
    close("forward min", res.fun / (2 * np.sqrt(M2 * dl)), 1, 1e-8)
ok("h=1e-4 bound > 2", 2 * 1e-4 / 1e-4 + 1e-4 / 2 > 2)
M3, dl = 3.0, 1e-6
res = optimize.minimize_scalar(lambda h: dl / h + M3 * h**2 / 6, bounds=(1e-5, 1), method="bounded",
                               options={"xatol": 1e-12})
close("central h", res.x, 1e-2, 1e-6)
close("central min", res.fun, 1.5e-4, 1e-9)

# ---------- ソボレフの核 H^1(R): K=(1/2)exp(-|x-y|) ----------
x0 = 0.3
f = lambda s: np.exp(-s * s)
df = lambda s: -2 * s * np.exp(-s * s)
Kf = lambda s: 0.5 * np.exp(-abs(s - x0))
dK = lambda s: -np.sign(s - x0) * Kf(s)
val = sum(integrate.quad(lambda s: f(s) * Kf(s) + df(s) * dK(s), lo, hi)[0]
          for lo, hi in [(-np.inf, x0), (x0, np.inf)])
close("H1 reproducing", val, f(x0), 1e-8)
# s<=1/2 では int (1+xi^2)^{-s} が発散する
I = lambda s, R: integrate.quad(lambda u: (1 + u * u) ** -s, 0, R, limit=2000)[0]
ok("H^s diverges s=0.5", abs((I(0.5, 1e4) - I(0.5, 1e3)) - np.log(10)) < 1e-3)
ok("H^s converges s=1", I(1, 1e4) - I(1, 1e3) < 1e-2)

# ---------- セミパラメトリック(有限の離散分布で厳密に) ----------
# 回帰の有効スコア(B6): (z1,z2) は有限分布、eps は ±1(平均0、分散1)
Z = np.array([[1.0, 0.2], [-0.5, 1.0], [2.0, -1.0]])
pz = np.array([0.2, 0.5, 0.3])
S1, S2, P = [], [], []
for (z1, z2), q in zip(Z, pz):
    for e in [1.0, -1.0]:
        S1.append(e * z1)
        S2.append(e * z2)
        P.append(q / 2)
S1, S2, P = map(np.array, (S1, S2, P))
w = np.sqrt(P)
co = lsq((S2 * w)[:, None], S1 * w)[0]
eff = np.sum(P * (S1 - co * S2) ** 2)
e11, e12, e22 = [np.sum(pz * u) for u in (Z[:, 0] ** 2, Z[:, 0] * Z[:, 1], Z[:, 1] ** 2)]
close("B6 information", eff, e11 - e12**2 / e22)
close("B6 inverse info", 1 / eff, np.linalg.inv([[e11, e12], [e12, e22]])[0, 0])

# C7: 増える分割で射影は収束し、最後は X 自身
X_ = rng.normal(size=16)
errs = []
for m in [1, 2, 4, 8, 16]:
    bl = [set(range(i * 16 // m, (i + 1) * 16 // m)) for i in range(m)]
    errs.append(np.linalg.norm(block_project(X_, np.full(16, 1 / 16), bl) - X_))
ok("C7 monotone", all(a_ >= b_ - 1e-12 for a_, b_ in zip(errs, errs[1:])) and errs[-1] < 1e-12)

# D2: 不一致原理の最悪の雑音(対角の例 sigma_k=1/k, x=e_1)。誤差/sqrt(delta) が下から抑えられる
for k in [10, 100, 1000]:
    d, tau = 1.0 / k**2, 1.1
    res = lambda a: np.hypot(a / (1 + a), a * d / (d + a))
    lo, hi = 1e-14, 1.0
    for _ in range(200):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if res(mid) < tau * d else (lo, mid)
    errk = d**1.5 / (d + lo) - 0.0  # x_k=0
    err1 = lo / (1 + lo)
    ok(f"D2 worst case k={k}", np.hypot(errk, err1) / np.sqrt(d) > 0.3)

# B4: 打ち切り番号の最適値は floor(s^{-1/3})
for s_ in [0.3, 0.01, 3e-4]:
    n_ = np.arange(0, 400)
    j_ = np.arange(1, 200001, dtype=float)
    tail = np.concatenate([np.cumsum((j_**-4)[::-1])[::-1]])
    F = np.array([s_**2 * n * (n + 1) * (2 * n + 1) / 6 + tail[n] for n in n_])
    ok(f"B4 optimal n s={s_}", int(n_[np.argmin(F)]) == int(np.floor(s_ ** (-1 / 3))))

# D4: 一個抜き残差の公式と、tau^2 を消去した周辺尤度
Xd = np.sort(rng.uniform(size=7))
Kd = np.exp(-np.abs(Xd[:, None] - Xd[None, :]) / 0.3)
yd = rng.normal(size=7)
rho_ = 0.2
Mi = np.linalg.inv(Kd + rho_ * np.eye(7))
loo = []
for i in range(7):
    m_ = np.arange(7) != i
    c_ = np.linalg.solve(Kd[np.ix_(m_, m_)] + rho_ * np.eye(6), yd[m_])
    loo.append(yd[i] - Kd[i, m_] @ c_)
ok("D4 loo formula", np.allclose(loo, (Mi @ yd) / np.diag(Mi)))
that = yd @ Mi @ yd / 7


def ll(t2):
    S = t2 * (Kd + rho_ * np.eye(7))
    return -0.5 * np.linalg.slogdet(S)[1] - 0.5 * yd @ np.linalg.solve(S, yd)


ok("D4 tau2 maximizer", ll(that) > ll(that * 1.01) and ll(that) > ll(that * 0.99))
close("D4 profile likelihood", ll(that),
      -3.5 * np.log(that) - 0.5 * np.linalg.slogdet(Kd + rho_ * np.eye(7))[1] - 3.5)

print(f"{N} checks, {len(FAIL)} failed")
sys.exit(1 if FAIL else 0)
