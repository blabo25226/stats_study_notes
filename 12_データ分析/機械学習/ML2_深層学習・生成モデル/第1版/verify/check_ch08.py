"""第8章の本文と解答の数値・恒等式・反例の検算。不一致なら非0で終了する。

期待値の式を写すだけでなく、総当たり、線形計画、数値の最適化、行列の固有値で同じ値を確かめる。
乱数は固定シードの default_rng。
"""
import itertools
import sys

import numpy as np
from scipy.integrate import quad
from scipy.optimize import linprog, minimize, minimize_scalar

rng = np.random.default_rng(8)
fail = []


def check(name, ok):
    if not ok:
        fail.append(name)


def xlog(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(sum(x * np.log(y) if x > 0 else 0.0 for x, y in zip(a, b)))


def KL(p, q):
    return np.inf if any((p > 0) & (q == 0)) else float(sum(a * np.log(a / b) for a, b in zip(p, q) if a > 0))


def JS(p, q):
    m = (p + q) / 2
    return (KL(p, m) + KL(q, m)) / 2


def TV(p, q):
    return 0.5 * np.abs(p - q).sum()


def sup_tv(p, q):
    n = len(p)
    return max(abs(sum(p[i] - q[i] for i in s)) for r in range(n + 1) for s in itertools.combinations(range(n), r))


def V(D, p, q):
    with np.errstate(divide="ignore"):
        return xlog(p, D) + xlog(q, 1 - D)


def best_value(p, q):
    """点ごとの数値最大化（D* の公式を使わない）"""
    tot = 0.0
    D = []
    for a, b in zip(p, q):
        r = minimize_scalar(lambda t: -((a * np.log(t) if a else 0) + (b * np.log1p(-t) if b else 0)),
                            bounds=(1e-12, 1 - 1e-12), method="bounded", options={"xatol": 1e-12})
        tot -= r.fun
        D.append(r.x)
    return tot, np.array(D)


# 冒頭の3点の例
p = np.array([0.5, 0.3, 0.2])
q = np.array([0.2, 0.3, 0.5])
val, D = best_value(p, q)
check("intro D*", np.allclose(D, [5 / 7, 0.5, 2 / 7], atol=1e-5))
check("intro V", abs(val - (-1.2535)) < 2e-4 and abs(val - (2 * JS(p, q) - np.log(4))) < 1e-8)
check("intro table", abs(np.log(5 / 7) + 0.3365) < 1e-4 and abs(0.6 * np.log(.5) + 0.4159) < 1e-4
      and abs(0.4 * np.log(2 / 7) + 0.5011) < 1e-4 and abs(val + np.log(4) - 0.1328) < 2e-4)

# 像の体積（放物線の被覆の面積が 0 へ）と2進展開の例
for N in (10, 100, 1000):
    z = np.linspace(-1, 1, N + 1)
    area = sum((2 * np.hypot(2 / N, b * b - a * a)) ** 2 for a, b in zip(z[:-1], z[1:]))
    check("cover", area < 100 / N)
u = rng.random(200000)
bits = np.array([(np.floor(u * 2.0**i) % 2) for i in range(1, 21)])
x1 = (bits[0::2] * 2.0 ** -np.arange(1, 11)[:, None]).sum(0)
x2 = (bits[1::2] * 2.0 ** -np.arange(1, 11)[:, None]).sum(0)
H, _, _ = np.histogram2d(x1, x2, bins=4, range=[[0, 1], [0, 1]])
check("digits uniform", np.all(np.abs(H / u.size - 1 / 16) < 4 * np.sqrt(1 / 16 * 15 / 16 / u.size)))

# JS の性質と TV
for _ in range(300):
    n = int(rng.integers(2, 6))
    a, b = rng.dirichlet(np.ones(n) * 0.5), rng.dirichlet(np.ones(n) * 0.5)
    if rng.random() < 0.5:
        a[0] = 0
        a /= a.sum()
    t = TV(a, b)
    check("TV sup", abs(t - sup_tv(a, b)) < 1e-12)
    check("JS bounds", 0.5 * t * t - 1e-12 <= JS(a, b) <= np.log(2) * t + 1e-12)
    v, _ = best_value(a, b)
    check("opt value", abs(v - (2 * JS(a, b) - np.log(4))) < 1e-7)
    for _ in range(3):
        check("V<=max", V(rng.random(n), a, b) <= 2 * JS(a, b) - np.log(4) + 1e-12)
check("singular", abs(JS(np.array([1., 0]), np.array([0, 1.])) - np.log(2)) < 1e-14)
for t in np.linspace(0.01, 1, 100):
    g = lambda s: np.log(2 / (1 + s)) + s * np.log(2 * s / (1 + s))
    check("g", g(t) <= (1 - t) * np.log(2) + 1e-14)
    h = 1e-5
    if t < 0.99:
        check("g'", abs((g(t + h) - g(t - h)) / (2 * h) - np.log(2 * t / (1 + t))) < 1e-6)

# 制限した族（ロジスティック）
sig = lambda a: 1 / (1 + np.exp(-a))


def Vlog(th, feats_p, feats_q):
    return (-np.mean(np.logaddexp(0, -(feats_p @ th))) - np.mean(np.logaddexp(0, feats_q @ th)))


F1p, F1q = np.array([[1, -1.], [1, 1.]]), np.array([[1, 0.]])
r = minimize(lambda t: -Vlog(t, F1p, F1q), rng.standard_normal(2), method="BFGS")
check("logistic max", abs(-r.fun + np.log(4)) < 1e-9)
F2p, F2q = np.array([[1, -1, 1.], [1, 1, 1.]]), np.array([[1, 0, 0.]])
t = 60.0
check("quad sup", -1e-9 < Vlog(np.array([-t / 2, 0, t]), F2p, F2q) < 0)

# 生成器の勾配（有限集合）、KL-2JS = 2KL(M||P)
for _ in range(20):
    n = 4
    p = rng.dirichlet(np.ones(n) * 2)
    W = rng.standard_normal((n, 3))
    qf = lambda th: np.exp(W @ th) / np.exp(W @ th).sum()
    th0 = rng.standard_normal(3)
    D0 = p / (p + qf(th0))
    S = lambda th: float(qf(th) @ np.log(1 - D0))
    N = lambda th: float(-qf(th) @ np.log(D0))
    J2 = lambda th: 2 * JS(p, qf(th))
    K = lambda th: KL(qf(th), p) - J2(th)
    for e in np.eye(3):
        h = 1e-5
        d = lambda f: (f(th0 + h * e) - f(th0 - h * e)) / (2 * h)
        check("sat", abs(d(S) - d(J2)) < 1e-7)
        check("nonsat", abs(d(N) - d(K)) < 1e-7)
    a = qf(rng.standard_normal(3))
    check("identity", abs(KL(a, p) - 2 * JS(p, a) - 2 * KL((a + p) / 2, p)) < 1e-12)
check("support cex", KL(np.array([.7, .3]), np.array([1., 0])) == np.inf)
s = lambda a: 1 / (1 + np.exp(-a))
a0 = np.log(0.01 / 0.99)
h = 1e-6
check("logit sat", abs((np.log1p(-s(a0 + h)) - np.log1p(-s(a0 - h))) / (2 * h) + 0.01) < 1e-7)
check("logit ns", abs((-np.log(s(a0 + h)) + np.log(s(a0 - h))) / (2 * h) + 0.99) < 1e-7)


# W1：線形計画（主と双対）と分布関数の公式
def w1_lp(x, a, b):
    n = len(x)
    C = np.abs(x[:, None] - x[None, :]).ravel()
    A = np.zeros((2 * n, n * n))
    for i in range(n):
        A[i, i * n:(i + 1) * n] = 1
        A[n + i, i::n] = 1
    r = linprog(C, A_eq=A, b_eq=np.r_[a, b], bounds=(0, None), method="highs")
    A2, b2 = [], []
    for i in range(n):
        for j in range(n):
            if i != j:
                row = np.zeros(n)
                row[i], row[j] = 1, -1
                A2.append(row)
                b2.append(abs(x[i] - x[j]))
    bounds = [(0, 0)] + [(None, None)] * (n - 1)
    d = linprog(-(a - b), A_ub=A2, b_ub=b2, bounds=bounds, method="highs")
    return r.fun, -d.fun


def w1_cdf(x, a, b):
    return float(np.sum(np.abs(np.cumsum(a - b))[:-1] * np.diff(x)))


for _ in range(100):
    n = int(rng.integers(2, 6))
    x = np.sort(rng.standard_normal(n) * 3)
    a, b = rng.dirichlet(np.ones(n)), rng.dirichlet(np.ones(n))
    pri, dua = w1_lp(x, a, b)
    check("W1", abs(pri - w1_cdf(x, a, b)) < 1e-8 and abs(dua - pri) < 1e-8)
    check("W1<=R TV", pri <= (x[-1] - x[0]) * TV(a, b) + 1e-9)
for n in (2, 10, 100):
    x = np.array([0.0, n])
    a, b = np.array([1.0, 0]), np.array([1 - 1 / n, 1 / n])
    check("far", abs(w1_cdf(x, a, b) - 1) < 1e-12 and abs(TV(a, b) - 1 / n) < 1e-12)
check("near", abs(w1_cdf(np.array([0, 0.01]), np.array([1., 0]), np.array([0, 1.])) - 0.01) < 1e-14)

# 図8.3の「θ=3から下ると4の近くへ」
xx = np.linspace(-10, 16, 130001)
dxx = xx[1] - xx[0]


def mix(z):
    return 0.5 * (np.exp(-2 * (z + 2) ** 2) + np.exp(-2 * (z - 2) ** 2)) / (0.5 * np.sqrt(2 * np.pi))


def js_shift(t):
    a, b = mix(xx), mix(xx - t)
    m = (a + b) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.where(a > 0, a * np.log(np.where(a > 0, a, 1) / np.where(m > 0, m, 1)), 0) + \
            np.where(b > 0, b * np.log(np.where(b > 0, b, 1) / np.where(m > 0, m, 1)), 0)
    return 0.5 * f.sum() * dxx


grid = np.arange(3.0, 4.51, 0.02)
vals = np.array([js_shift(t) for t in grid])
i = int(vals.argmin())
check("local min near 4", abs(grid[i] - 4) < 0.05 and np.all(np.diff(vals[: i + 1]) < 0))

# 切り詰めた網の Lipschitz 定数
m, dim, c = 7, 3, 0.3
for _ in range(2000):
    Wm, v, bb = rng.uniform(-c, c, (m, dim)), rng.uniform(-c, c, m), rng.standard_normal(m)
    x, y = rng.standard_normal(dim), rng.standard_normal(dim)
    f = lambda z: v @ np.maximum(Wm @ z + bb, 0)
    check("lip", abs(f(x) - f(y)) <= m * c * c * np.sqrt(dim) * np.linalg.norm(x - y) + 1e-12)
check("linear critic", w1_cdf(np.array([-1., 0, 1]), np.array([.5, 0, .5]), np.array([0, 1., 0])) == 1.0)

# 双線形ゲーム：固有値と不変量
for e in (0.1, 0.5, 1.0, 1.9):
    A = np.array([[1, -e], [e, 1 - e * e]])
    Q = np.array([[1, -e / 2], [-e / 2, 1]])
    check("alt inv", np.allclose(A.T @ Q @ A, Q) and abs(np.linalg.det(A) - 1) < 1e-12)
    check("alt eig", np.allclose(np.abs(np.linalg.eigvals(A)), 1))
    check("sim", np.allclose(np.abs(np.linalg.eigvals([[1, -e], [e, 1]])), np.sqrt(1 + e * e)))
check("alt 2", np.linalg.norm(np.linalg.matrix_power(np.array([[1, -2.], [2, -3]]), 200) @ [1, 0]) > 100)
ev, vec = np.linalg.eig(np.array([[1, -2.5], [2.5, 1 - 6.25]]))
check("alt >2", np.abs(ev).max() > 1 > np.abs(ev).min() and abs(np.prod(ev) - 1) < 1e-9)
for e in (0.3, 0.9, 1.0, 1.2):
    A = np.array([[1 - e * e, -e], [e, 1 - e * e]])
    rho = np.abs(np.linalg.eigvals(A)).max()
    check("extra", (rho < 1 - 1e-9) == (e < 1))
for lam in (0.2, 1.0, 3.0):
    th = 2 * lam / (1 + lam * lam)
    for e, ok in ((0.99 * th, True), (1.01 * th, False)):
        rho = np.abs(np.linalg.eigvals([[1 - e * lam, -e], [e, 1 - e * lam]])).max()
        check("strong", (rho < 1) == ok)

# 最小と最大の順序
A = np.array([[1, -1], [-1, 1]])
check("minmax", A.min(axis=0).max() == -1 and A.max(axis=1).min() == 1)

# モード崩壊：総当たり
D = np.array([0.2, 0.7, 0.7, 0.1])
vals = [float(np.array(Qg) @ np.log(1 - D)) for Qg in rng.dirichlet(np.ones(4), 5000)]
check("collapse", min(vals) >= np.log(0.3) - 1e-12 and abs(np.array([0, .4, .6, 0]) @ np.log(1 - D) - np.log(0.3)) < 1e-12)

# 尤度と JS の例
P = np.array([.5, .5, 0])
QA, QB = np.array([.5, 0, .5]), np.array([.01, .01, .98])
check("mle", KL(P, QA) == np.inf and abs(KL(P, QB) - np.log(50)) < 1e-12)
check("js ex", abs(JS(P, QA) - 0.347) < 5e-4 and abs(JS(P, QB) - 0.644) < 5e-4)

# 演習
P = np.array([.5, .5, 0])
Qx = np.array([0, .5, .5])
v, D = best_value(P, Qx)
check("A1", abs(v + np.log(2)) < 1e-8 and abs(JS(P, Qx) - np.log(2) / 2) < 1e-12)
for th in (0.0, 0.3, 1.0, 1.7):
    ed = np.unique([0, 1, th, th + 1])
    mid = (ed[1:] + ed[:-1]) / 2
    ln = np.diff(ed)
    a = ((mid > 0) & (mid < 1)) * ln
    b = ((mid > th) & (mid < th + 1)) * ln
    check("A2", abs(TV(a, b) - min(th, 1)) < 1e-12 and abs(JS(a, b) - np.log(2) * min(th, 1)) < 1e-12)
    F = lambda t: np.clip(t, 0, 1)
    check("A2 W1", abs(quad(lambda t: abs(F(t) - F(t - th)), -1, 4, points=[0, 1, th, th + 1])[0] - th) < 1e-8)
P = np.array([.2, .8])
qt = lambda t: np.array([1 - t, t])
D0 = P / (P + qt(.5))
h = 1e-6
d = lambda f: (f(.5 + h) - f(.5 - h)) / (2 * h)
sd = d(lambda t: qt(t) @ np.log(1 - D0))
nd = d(lambda t: -qt(t) @ np.log(D0))
check("B1", abs(sd - np.log(7 / 13)) < 1e-7 and abs(nd - np.log(13 / 28)) < 1e-7)
check("B1 direct", abs(d(lambda t: 2 * JS(P, qt(t))) - sd) < 1e-7 and abs(d(lambda t: KL(qt(t), P)) - np.log(.25)) < 1e-7)
z, orbit = np.array([1, 0]), []
for _ in range(6):
    xn = z[0] - z[1]
    z = np.array([xn, z[1] + xn])
    orbit.append(tuple(int(v) for v in z))
check("B2(1)", orbit == [(1, 1), (0, 1), (-1, 0), (-1, -1), (0, -1), (1, 0)])
check("B2(2)", abs(np.linalg.norm(np.linalg.matrix_power(np.array([[1, -1.], [1, 1]]), 6) @ [1, 0]) - 8) < 1e-9)
A = np.array([[0.75, -0.5], [0.5, 0.75]])
dist = [np.linalg.norm(np.linalg.matrix_power(A, k) @ [1, 0]) for k in range(40)]
check("B2(3)", next(k for k, v in enumerate(dist) if v <= 0.1) == 23)
x = np.array([0., 1, 3])
a, b = np.ones(3) / 3, np.array([.5, 0, .5])
pri, dua = w1_lp(x, a, b)
fx = 1 - np.abs(x - 1)
check("B3", abs(pri - .5) < 1e-9 and abs(dua - .5) < 1e-9 and abs((a - b) @ fx - .5) < 1e-12)
for eps in (0.5, 0.05):
    check("B4", abs(quad(lambda s: abs(s) / (2 * eps), -eps, eps, points=[0])[0] - eps / 2) < 1e-10)
Pp = np.array([.2, .3, .5])
best = -np.inf
for D in itertools.product(np.linspace(0.01, 0.99, 99), repeat=3):
    D = np.array(D)
    best = max(best, float(Pp @ np.log(D)) + np.log(1 - D.max()))
check("C2", abs(best + np.log(4)) < 1e-9)

# 経験分布：原子のない分布との JS は、格子を細かくすると log 2 に近づく
pts = np.array([0.1237, 0.5518, 0.9071])
for K in (10**3, 10**5):
    a = np.bincount((pts * K).astype(int), minlength=K) / 3
    b = np.full(K, 1 / K)
    check("emp", 0 < np.log(2) - JS(a, b) < 30 / K)

print("check_ch08:", "OK" if not fail else f"NG {sorted(set(fail))}")
sys.exit(1 if fail else 0)
