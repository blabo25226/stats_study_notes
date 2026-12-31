"""第8章の本文・演習の数値、反例、恒等式を確かめる。不一致なら非0で終わる。"""
import itertools
import math
from fractions import Fraction as F

import numpy as np
from scipy.integrate import quad

rng = np.random.default_rng(8)
close = lambda a, b, tol=1e-10: abs(a - b) <= tol


def order(dist):
    return sorted(range(len(dist)), key=lambda i: (dist[i], i))


# ---- 8.1 の6人の表 ----
H = [F("1.50"), F("1.72"), F("1.69"), F("1.55"), F("1.71"), F("1.85")]
W = [61, 65, 68, 58, 66, 59]
Y = [2, 8, 10, 3, 9, 7]
for unit, exp1, exp3, dists in [
        (1, 7, 4, ["1.04", "25.0004", "64.0001", "4.0225", "36.0001", "1.0225"]),
        (100, 8, 9, ["401", "29", "65", "229", "37", "226"])]:
    D = [(unit * (h - F("1.70"))) ** 2 + (w - 60) ** 2 for h, w in zip(H, W)]
    assert D == [F(v) for v in dists]
    o = order(D)
    assert Y[o[0]] == exp1 and F(sum(Y[i] for i in o[:3]), 3) == exp3

# ---- 定理8.3：偏りと分散（±1 の誤差を総当たり） ----
def knn_moments(x, m, k, x0, chooser=None):
    n = len(x)
    vals = []
    for eps in itertools.product([-1, 1], repeat=n):
        y = [F(m(x[i])) + eps[i] for i in range(n)]
        if chooser is None:
            nb = order([abs(x[i] - x0) for i in range(n)])[:k]
        else:
            nb = chooser(x, y, x0, k)
        vals.append(sum(y[i] for i in nb) / k)
    mean = sum(vals) / len(vals)
    return mean, sum((v - mean) ** 2 for v in vals) / len(vals)


mean, var = knn_moments([0, 1, 3], lambda t: t * t, 2, 1)
assert mean == F(1, 2) and var == F(1, 2) and order([1, 0, 2])[:2] == [1, 0]
# 反例8.5：同点を y の大きい方で決める
mean, var = knn_moments([0, 0], lambda t: 0, 1, 0,
                        chooser=lambda x, y, x0, k: [max(range(2), key=lambda i: y[i])])
assert mean == F(1, 2) and var == F(3, 4)


# ---- 命題8.6、反例8.7 ----
def smoother(x, k):
    n = len(x)
    S = np.zeros((n, n))
    for i in range(n):
        S[i, order([abs(x[j] - x[i]) for j in range(n)])[:k]] = 1 / k
    return S


for _ in range(200):
    n = int(rng.integers(2, 12))
    x = list(rng.permutation(100)[:n])
    for k in range(1, n + 1):
        assert close(np.trace(smoother(x, k)), n / k)
S = smoother([0, 0], 1)
assert (S == np.array([[1, 0], [1, 0]])).all() and np.trace(S) == 1
# 楽観 2σ²df/n を行列から直接
S = smoother([0, 1, 3, 7], 2)
assert (2 * S == np.array([[1, 1, 0, 0], [1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]])).all()
I = np.eye(4)
opt = (4 + np.trace(S @ S.T) - np.trace((I - S) @ (I - S).T)) / 4
assert close(opt, 1.0) and close(np.trace(S), 2)

# ---- 定理8.10：不等式と等号（乱数の有限分布） ----
for _ in range(3000):
    s = int(rng.integers(1, 6))
    p = rng.dirichlet(np.ones(s))
    eta = rng.random(s)
    R = p @ np.minimum(eta, 1 - eta)
    Rnn = p @ (2 * eta * (1 - eta))
    assert R - 1e-12 <= Rnn <= 2 * R * (1 - R) + 1e-12
assert close(2 * 0.3 * 0.7, 0.42)
# 例題8.1
a = quad(lambda x: min(x, 1 - x), 0, 1, points=[0.5])[0]
b = quad(lambda x: 2 * x * (1 - x), 0, 1)[0]
assert close(a, 0.25) and close(b, 1 / 3) and a < b < 2 * a * (1 - a) == 0.375
# E eta^2 / E eta = 2/3
assert close(quad(lambda x: x * x, 0, 1)[0] / 0.5, 2 / 3)

# 反例8.11：eta=1{x>=0}、x=0 の最も近い点が負の側にある確率（模擬）
Xs = rng.uniform(-1, 1, size=(100000, 30))
near = Xs[np.arange(len(Xs)), np.abs(Xs).argmin(1)]
assert abs((near < 0).mean() - 0.5) < 4 * 0.5 / math.sqrt(len(Xs))
# 反例8.12：全部が同じ写し
p_err = sum(F(1, 4) for x1 in [0, 1] for x in [0, 1] if x1 != x)
assert p_err == F(1, 2)

# ---- 演習8.4：3近傍の式（総当たり） ----
for eta in [F(i, 17) for i in range(18)]:
    err = F(0)
    for labs in itertools.product([0, 1], repeat=4):
        pr = F(1)
        for l in labs:
            pr *= eta if l else 1 - eta
        if (sum(labs[1:]) >= 2) != labs[0]:
            err += pr
    v = eta * (1 - eta)
    assert err == v + 4 * v * v and err <= 2 * v
    assert (err == 2 * v) == (eta in (0, 1))  # 17 分割には 1/2 がない
assert F(1, 4) + 4 * F(1, 16) == 2 * F(1, 4)
assert close(F(1, 6) + 4 * quad(lambda x: (x * (1 - x)) ** 2, 0, 1)[0], 0.3)


# ---- 核の節 ----
def K(u):
    return np.where(np.abs(u) <= 1, 0.75 * (1 - u * u), 0.0)


uu = np.linspace(-1.2, 1.2, 240001)
for j in range(3):
    g = uu ** j * K(uu)
    assert abs(np.max(np.abs(np.diff(g) / np.diff(uu))) - 1.5) < 1e-3


def grid(n):
    return (np.arange(1, n + 1) - 0.5) / n


def nw_w(n, h, x):
    w = K((grid(n) - x) / h)
    return w / w.sum()


def ll_w(n, h, x):
    d = grid(n) - x
    k = K(d / h) / h
    S0, S1, S2 = k.sum(), (k * d).sum(), (k * d * d).sum()
    return k * (S2 - d * S1) / (S0 * S2 - S1 ** 2)


# 補題8.14 と定理8.15 の上界を多くの (n,h,x) で
m = lambda t: np.sin(3 * t) + t * t
m1 = lambda t: 3 * np.cos(3 * t) + 2 * t
M = 9 * 1 + 2
for _ in range(3000):
    n = int(rng.integers(20, 2000))
    h = rng.uniform(max(3.0 / n, 0.005), 0.5)
    x = rng.uniform(h, 1 - h)
    u = (grid(n) - x) / h
    for j, mu in [(0, 1.0), (1, 0.0), (2, 0.2)]:
        assert abs((K(u) * u ** j).sum() / (n * h) - mu) <= 1.5 / (n * h) + 1e-12
    w = nw_w(n, h, x)
    assert abs(w @ m(grid(n)) - m(x)) <= 2 * 1.5 * abs(m1(x)) / n + M * h * h / 2 + 1e-12
    assert (w ** 2).sum() <= 2 * 0.75 / (n * h) + 1e-12
# 命題8.16 の先頭の項
n, h, x = 400000, 0.02, 0.4
w = nw_w(n, h, x)
m2 = -9 * math.sin(3 * x) + 2
assert abs((w @ m(grid(n)) - m(x)) / (h * h / 2 * 0.2 * m2) - 1) < 0.01
assert abs((w ** 2).sum() * n * h / 0.6 - 1) < 0.01
# h* は先頭の2項の最小点
s2, m2v, nn = 0.7, 3.0, 5000
hs = np.linspace(0.01, 1, 200001)
obj = hs ** 4 / 4 * (0.2 * m2v) ** 2 + s2 * 0.6 / (nn * hs)
assert abs(hs[obj.argmin()] - (15 * s2 / (m2v ** 2 * nn)) ** 0.2) < 1e-4
# 反例8.17
n, h = 200000, 0.05
w = nw_w(n, h, 0.5)
assert abs(w @ np.abs(grid(n) - 0.5) / h - 0.375) < 1e-3
# 非対称の核
u = (grid(n) - 0.5) / h
k = np.where((u >= 0) & (u <= 1), 6 * u * (1 - u), 0)
assert abs((k @ grid(n) / k.sum() - 0.5) / h - 0.5) < 1e-3

# 境界：命題8.19 と分散の係数
nu = [quad(lambda u: u ** j * 0.75 * (1 - u * u), 0, 1)[0] for j in range(4)]
assert np.allclose(nu, [0.5, 3 / 16, 0.1, 1 / 16])
n, h = 200000, 0.01
w = nw_w(n, h, 0.0)
assert abs(w @ (1 + grid(n)) - 1 - 3 / 8 * h) < 1e-5
c_nw = quad(lambda u: (0.75 * (1 - u * u)) ** 2, 0, 1)[0] / nu[0] ** 2
c_ll = quad(lambda u: ((nu[2] - u * nu[1]) * 0.75 * (1 - u * u)) ** 2, 0, 1)[0] / (nu[0] * nu[2] - nu[1] ** 2) ** 2
assert close(c_nw, 1.2) and abs(c_ll - 4.50) < 0.005
assert abs((w ** 2).sum() * n * h / c_nw - 1) < 1e-3
assert abs((ll_w(n, h, 0.0) ** 2).sum() * n * h / c_ll - 1) < 1e-3

# 局所1次：重みつき最小二乗と一致、直線の再現、h^2 の上界
for _ in range(500):
    n = int(rng.integers(30, 600))
    h = rng.uniform(12 / n, 0.5) if 12 / n < 0.5 else 0.5
    x = rng.choice([0.0, 1.0, rng.random()])
    l = ll_w(n, h, x)
    d = grid(n) - x
    k = K(d / h) / h
    y = rng.normal(size=n)
    A = np.stack([np.ones(n), d], 1) * np.sqrt(k)[:, None]
    coef = np.linalg.lstsq(A, y * np.sqrt(k), rcond=None)[0]
    assert close(coef[0], l @ y, 1e-7)
    assert close(l.sum(), 1, 1e-8) and close(l @ d, 0, 1e-10)
    assert abs(l @ m(grid(n)) - m(x)) <= 5 * M * h * h
    assert (l ** 2).sum() <= 10 / (n * h)
    S = [(k * d ** j).sum() for j in range(3)]
    assert close(S[0] * S[2] - S[1] ** 2,
                 0.5 * (np.outer(k, k) * (d[:, None] - d[None, :]) ** 2).sum(), 1e-6 * S[0] * S[2])

# 図8.2 の座標（n=200, h=0.2, m=1+x）。本文の tikz と照合する
import pathlib
import re
tex = (pathlib.Path(__file__).resolve().parents[1] / "parts" / "ch08.tex").read_text(encoding="utf-8")
block = tex.split("addplot[bkred,thick,dashed] coordinates {")[1].split("}")[0]
pts = [(float(a), float(b)) for a, b in re.findall(r"\((-?[\d.]+),(-?[\d.]+)\)", block)]
assert len(pts) > 20
bias_nw = lambda x: float(nw_w(200, 0.2, x) @ (1 + grid(200))) - (1 + x)  # 図は偏り
bad = [(x, y, round(bias_nw(x), 4)) for x, y in pts if abs(bias_nw(x) - y) > 6e-5]
assert not bad, "figure 8.2: " + " ".join(f"({x},{t})" for x, y, t in bad)

# 図8.2 の局所1次の線（偏り0）
for x in np.linspace(0, 1, 201):
    assert abs(ll_w(200, 0.2, x) @ (1 + grid(200)) - (1 + x)) < 1e-12

# §8.1 列が落ちたノルム最小の解は、単位を変えると予測が変わる
for unit, pred in [(1, 0.5), (100, 10000 / 10001)]:
    A = np.array([[unit, 1.0]])
    beta = np.linalg.pinv(A) @ np.array([1.0])
    assert close(np.array([unit, 0.0]) @ beta, pred)

# ---- 命題8.18 ----
for n in [1, 2, 7, 30]:
    for p in [F(1, 10), F(1, 3), F(9, 10), F(1, 1)]:
        pm = [math.comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(n + 1)]
        e1 = sum(q / (j + 1) for j, q in enumerate(pm))
        assert e1 == (1 - (1 - p) ** (n + 1)) / ((n + 1) * p)
        assert sum(q / j for j, q in enumerate(pm) if j) <= 2 / ((n + 1) * p)
# 模擬：d=2、m(x)=x1+x2、最大値ノルム（L=2）
n, h, sig = 200, 0.15, 0.5
errs = []
for _ in range(4000):
    X = rng.random((n, 2))
    y = X.sum(1) + sig * rng.normal(size=n)
    inw = np.abs(X - 0.5).max(1) <= h
    mh = y[inw].mean() if inw.any() else 0.0
    errs.append((mh - 1) ** 2)
ph = (2 * h) ** 2
assert np.mean(errs) <= (2 * h) ** 2 + 2 * sig ** 2 / ((n + 1) * ph) + (1 - ph) ** n

# ---- 次元 ----
assert close(0.01 ** 0.5, 0.1) and abs(0.01 ** 0.1 - 0.63) < 0.01 and abs(0.01 ** 0.01 - 0.955) < 0.001
assert 1000 / 2 ** 20 < 0.001
mu = quad(lambda z: z ** 2 * 2 * (1 - z), 0, 1)[0]
m4 = quad(lambda z: z ** 4 * 2 * (1 - z), 0, 1)[0]
assert close(mu, 1 / 6) and close(m4, 1 / 15) and close(math.sqrt(m4 - mu ** 2) / mu, math.sqrt(7 / 5))
j = np.arange(1, 10 ** 6 + 1, dtype=float)
lim = math.sqrt(7 / 5) * math.sqrt((j ** -4).sum()) / (j ** -2).sum()
assert abs(lim - math.sqrt(0.56)) < 1e-5 and abs(lim - 0.75) < 0.002
# 反例8.23：比は d によらない
V = rng.random(20)
q = rng.random()
rat = [math.sqrt((d * (V - q) ** 2).max() / (d * (V - q) ** 2).min()) for d in [1, 10, 1000]]
assert np.allclose(rat, rat[0]) and rat[0] > 1
# 直線の上の点の上界
for v in np.linspace(0, 1, 11):
    for t in np.linspace(0, 1, 11):
        assert min(1, v + t) - max(0, v - t) >= t - 1e-12

# ---- 演習 ----
P = [(F("0.1"), 3, 1), (F("1.2"), 1, 0), (F("0.3"), 4, 1), (F("2.0"), 0, 0), (F("0.2"), 6, 0)]
for unit, o3, v1, v3, ds in [(1, [1, 3, 0], 0, 0, ["9.01", "2.44", "16.09", "4", "36.04"]),
                             (100, [0, 4, 2], 1, 1, ["109", "14401", "916", "40000", "436"])]:
    D = [(unit * a) ** 2 + b * b for a, b, _ in P]
    assert D == [F(s) for s in ds]
    o = order(D)
    assert o[:3] == o3 and P[o[0]][2] == v1 and int(sum(P[i][2] for i in o[:3]) >= 2) == v3
assert abs(10 ** -0.2 - 0.631) < 5e-4 and abs(10 ** -0.1 - 0.794) < 5e-4 and abs(0.1 ** 0.5 - 0.316) < 5e-4
assert min(d for d in range(1, 1000) if 7 / (5 * d) <= 0.01 + 1e-12) == 140
# 8.5
x = [F(0), F(1, 4), F(1, 2)]
k = [3, 2, 1]
S0, S1, S2 = [sum(ki * xi ** p for ki, xi in zip(k, x)) for p in range(3)]
assert (S0, S1, S2, S0 * S2 - S1 ** 2) == (6, 1, F(3, 8), F(5, 4))
l = [ki * (S2 - xi * S1) / (S0 * S2 - S1 ** 2) for ki, xi in zip(k, x)]
w = [F(ki, 6) for ki in k]
assert l == [F(9, 10), F(1, 5), F(-1, 10)]
dot = lambda a, f: sum(ai * f(xi) for ai, xi in zip(a, x))
assert dot(w, lambda t: 1 + 2 * t) == F(4, 3) and dot(l, lambda t: 1 + 2 * t) == 1
assert dot(w, lambda t: t * t) == F(1, 16) and dot(l, lambda t: t * t) == F(-1, 80)
assert sum(a * a for a in w) == F(7, 18) and sum(a * a for a in l) == F(43, 50)
# 8.6：最小点を数値でも
for d in [1, 2, 10]:
    L, sg, n = 1.3, 0.8, 10000
    hs = np.linspace(0.01, 1.5, 300001)
    f = L * L * hs ** 2 + 2 * sg ** 2 / ((n + 1) * (2 * hs) ** d)
    assert abs(hs[f.argmin()] - (d * sg ** 2 / (L ** 2 * (n + 1) * 2 ** d)) ** (1 / (d + 2))) < 1e-4
    assert close((10.0 ** (d + 2)) ** (-2 / (d + 2)), 0.01)
# 8.7：多クラスの上下の不等式と等号
for _ in range(5000):
    Mc = int(rng.integers(2, 7))
    s = int(rng.integers(1, 5))
    p = rng.dirichlet(np.ones(s))
    eta = rng.dirichlet(np.ones(Mc) * 0.5, size=s)
    R = p @ (1 - eta.max(1))
    Rnn = p @ (1 - (eta ** 2).sum(1))
    assert R - 1e-12 <= Rnn <= R * (2 - Mc / (Mc - 1) * R) + 1e-12
for Mc in [2, 3, 6]:
    a = 0.2
    e = np.array([1 - a] + [a / (Mc - 1)] * (Mc - 1))
    assert close(1 - (e ** 2).sum(), a * (2 - Mc / (Mc - 1) * a))
    e = np.array([1 / 2, 1 / 2] + [0] * (Mc - 2))
    assert close(1 - (e ** 2).sum(), 1 - e.max())
print("check_ch08: OK")
