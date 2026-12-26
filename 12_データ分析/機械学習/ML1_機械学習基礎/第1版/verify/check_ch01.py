"""ML1 第1章の数値・有限の反例・恒等式の検算（乱数を使わない）。

本文の式を写すだけにせず、総当たり、数値の最小化、厳密な有理数の列挙など別の方法で確かめる。
不一致は assert で非0終了する。
"""
from fractions import Fraction as F
from itertools import product

import numpy as np
import scipy
from scipy import integrate, optimize

print("numpy", np.__version__, "scipy", scipy.__version__)


def close(a, b, tol=1e-8):
    assert abs(float(a) - float(b)) <= tol, (a, b)


# ---- 例題1.x 指数分布（数値積分と数値最小化） ----
def risk(loss, a):
    f = lambda y: loss(y - a) * np.exp(-y)
    v1 = integrate.quad(f, 0, max(a, 0))[0]
    v2 = integrate.quad(f, max(a, 0), np.inf)[0]
    return v1 + v2


sq = lambda u: u * u
ab = lambda u: abs(u)
pin = lambda u: u * (0.9 - (u < 0))
best = {}
for name, loss in [("sq", sq), ("abs", ab), ("pin", pin)]:
    res = optimize.minimize_scalar(lambda a: risk(loss, a), bounds=(0, 8), method="bounded",
                                   options={"xatol": 1e-9})
    best[name] = res.x
close(best["sq"], 1, 1e-5)
close(best["abs"], np.log(2), 1e-5)
close(best["pin"], np.log(10), 1e-4)
acts = {"mean": 1.0, "median": np.log(2), "q90": np.log(10)}
table = {"mean": (1.000, 0.736, 0.368), "median": (1.094, 0.693, 0.469), "q90": (2.697, 1.503, 0.230)}
for k, a in acts.items():
    for loss, v in zip((sq, ab, pin), table[k]):
        close(risk(loss, a), v, 5.1e-4)

# ---- 演習A1 離散分布 ----
vals = [1, 2, 3, 10]
probs = [F(4, 10), F(3, 10), F(2, 10), F(1, 10)]
mean = sum(p * v for p, v in zip(probs, vals))
assert mean == F(26, 10)
assert sum(p * (v - mean) ** 2 for p, v in zip(probs, vals)) == F(664, 100)
grid = [F(i, 100) for i in range(0, 1101)]


def er(a, tau):
    return sum(p * (v - a) * (tau - (1 if v - a < 0 else 0)) for p, v in zip(probs, vals))


for tau, argmin, value in [(F(1, 2), [F(2)], F(7, 10)), (F(9, 10), None, F(74, 100))]:
    r = {a: er(a, tau) for a in grid}
    mn = min(r.values())
    am = [a for a in grid if r[a] == mn]
    assert mn == value, (tau, mn)
    if argmin is None:
        assert am[0] == 3 and am[-1] == 10 and len(am) == 701
    else:
        assert am == argmin

# ---- 分位点の等式 eq:01-pinball（離散分布、有理数で区分積分） ----
for tau in (F(1, 4), F(1, 2), F(9, 10)):
    for a, b in [(F(-1), F(5, 2)), (F(3, 2), F(11))]:
        pts = sorted({a, b} | {F(v) for v in vals if a < v < b})
        integral = sum((t1 - t0) * (sum(p for p, v in zip(probs, vals) if v <= t0) - tau)
                       for t0, t1 in zip(pts, pts[1:]))
        assert er(b, tau) - er(a, tau) == integral

# ---- 費用つき分類：全ての規則の総当たり（演習A2、反例、系） ----
px = [F(1, 2), F(3, 10), F(2, 10)]
eta = [F(1, 20), F(3, 10), F(4, 5)]


def crisk(f, cfn=9, cfp=1):
    return sum(p * (cfn * e if a == 0 else cfp * (1 - e)) for p, e, a in zip(px, eta, f))


risks = {f: crisk(f) for f in product((0, 1), repeat=3)}
fstar = min(risks, key=risks.get)
assert fstar == (0, 1, 1) and risks[fstar] == F(475, 1000)
half = tuple(int(e > F(1, 2)) for e in eta)
assert risks[half] == F(1075, 1000)
t = F(1, 10)
for f, r in risks.items():
    assert r - risks[fstar] == 10 * sum(p * abs(e - t) for p, e, a, s in zip(px, eta, f, fstar) if a != s)
# 反例：eta=0.3, c_FN=4
assert min(4 * F(3, 10), 1 * F(7, 10)) == F(7, 10) and 4 * F(3, 10) == F(12, 10)

# ---- 保留の費用（演習B1）：K=3 の単体上の総当たり ----
for d in (F(1, 3), F(2, 3), F(7, 10)):
    used = False
    N = 30
    for i in range(N + 1):
        for j in range(N + 1 - i):
            e = (F(i, N), F(j, N), F(N - i - j, N))
            if d < 1 - max(e):
                used = True
    assert used == (d < F(2, 3))

# ---- 演習B2(2)：列挙 ----
ern, er_ = F(0), F(0)
for ys in product((0, 1), repeat=3):
    losses = {c: F(sum(y != c for y in ys), 3) for c in (0, 1)}
    c = min(losses, key=losses.get)
    ern += F(1, 8) * losses[c]
    er_ += F(1, 8) * F(1, 2)
assert ern == F(1, 4) and er_ == F(1, 2)

# ---- 例 (どの分布にも勝つ学習法はない)：N=4, n=2 で、すべての g にわたる平均 ----
N, n = 4, 2
# 最良の学習法は、観測した点は正しく、ほかは何を答えても誤り確率 1/2
tot = F(0)
for g in product((0, 1), repeat=N):
    for xs in product(range(N), repeat=n):
        seen = {x: g[x] for x in xs}
        err = sum(int(seen.get(x, 0) != g[x]) for x in range(N))
        tot += F(err, N) / (2 ** N * N ** n)
assert tot == F(9, 32)

# ---- 例題 2次の真と直線：9通りの列挙と、雑音を +-sigma の2点分布にした全列挙 ----
X = (-1, 0, 1)


def fit(xs, ys):
    xs_u = set(xs)
    if len(xs_u) == 1:
        return (F(sum(ys), 2), F(0))
    (x1, x2), (y1, y2) = xs, ys
    b = F(y2 - y1, x2 - x1) if isinstance(y1, (int, F)) else (y2 - y1) / (x2 - x1)
    return (y1 - b * x1, b)


for s in (F(1, 2), F(2)):  # sigma = 1/2, 2（分散 sigma^2）
    preds = {x: [] for x in X}
    for xs in product(X, repeat=2):
        for es in product((-s, s), repeat=2):
            ys = tuple(F(x * x) + e for x, e in zip(xs, es))
            a, b = fit(xs, ys)
            for x in X:
                preds[x].append(a + b * x)
    fbar = {x: sum(v) / len(v) for x, v in preds.items()}
    assert all(fbar[x] == F(4, 9) for x in X)
    bias2 = sum((fbar[x] - x * x) ** 2 for x in X) / 3
    var = sum(sum((v - fbar[x]) ** 2 for v in preds[x]) / len(preds[x]) for x in X) / 3
    total = s * s + sum(sum((v - x * x) ** 2 for v in preds[x]) / len(preds[x]) for x in X) / 3
    s2 = s * s
    assert bias2 == F(22, 81)
    assert var == F(44, 81) + F(25, 18) * s2
    assert total == F(22, 27) + F(43, 18) * s2
    assert total == s2 + bias2 + var
    # 直線の中の最良の式（正規方程式を解かず、格子で総当たり）
    grid = [F(i, 18) for i in range(-36, 37)]
    approx = min(sum((a + b * x - x * x) ** 2 for x in X) / 3 for a in grid for b in grid)
    assert approx == F(2, 9)
    assert total - s2 - approx == F(16, 27) + F(25, 18) * s2
s2 = F(1, 4)
row = [s2, F(2, 9), F(16, 27) + F(25, 18) * s2, F(22, 81), F(44, 81) + F(25, 18) * s2, F(22, 27) + F(43, 18) * s2]
for v, w in zip(row, [0.250, 0.222, 0.940, 0.272, 0.890, 1.412]):
    close(v, w, 5.1e-4)

# ---- 0-1 損失の分散の例と、二乗損失としての分解 ----
e, p = F(9, 10), F(2, 5)
assert e * (1 - p) + (1 - e) * p == F(58, 100)
assert e * (1 - e) + (p - e) ** 2 + p * (1 - p) == F(58, 100)

# ---- 固定した説明変数の楽観：行列のトレースで厳密に（一般の mu） ----
rng = np.random.default_rng(1)  # 行列の値を作るためだけに使う
n, p = 7, 3
Xm = rng.normal(size=(n, p))
H = Xm @ np.linalg.solve(Xm.T @ Xm, Xm.T)
mu = rng.normal(size=n)
sig2 = 1.7
I = np.eye(n)
# 雑音を +-sigma の独立な2点分布にして全列挙（2^7 x 2^7）
s = np.sqrt(sig2)
eps = np.array(list(product((-s, s), repeat=n)))
ys = mu + eps
fit_ = ys @ H
T = np.mean(np.sum((ys - fit_) ** 2, axis=1)) / n
err = np.mean(np.sum((ys[None, :, :] - fit_[:, None, :]) ** 2, axis=2)) / n
b = np.sum(((I - H) @ mu) ** 2) / n
close(T, b + sig2 * (1 - p / n))
close(err, b + sig2 * (1 + p / n))
# kNN（演習C2(3)）：tr S = n/k
for k in (1, 2, 3):
    x = np.arange(n) + 0.01 * np.arange(n) ** 2
    S = np.zeros((n, n))
    for i in range(n):
        S[i, np.argsort(np.abs(x - x[i]))[:k]] = 1 / k
    close(np.trace(S), n / k)
# 反例：雑音が全成分共通
z = np.array([-1.0, 1.0])
close(np.mean([(b_ - a_) ** 2 for a_ in z for b_ in z]), 2.0)

# ---- 無作為な説明変数：E[1/chi2_nu] を数値積分で、p=1 の式を確認 ----
from scipy.stats import chi2

for nu in (3, 5, 11):
    v = integrate.quad(lambda x: chi2.pdf(x, nu) / x, 0, np.inf)[0]
    close(v, 1 / (nu - 2), 1e-7)
assert F(10, 20 - 10 - 1) + 1 == F(19, 9)

# ---- 対数損失のベイズ規則と演習B4（数値最小化と離散の theta） ----
for eta_ in (0.05, 0.3, 0.9):
    res = optimize.minimize_scalar(lambda q: -eta_ * np.log(q) - (1 - eta_) * np.log(1 - q),
                                   bounds=(1e-9, 1 - 1e-9), method="bounded", options={"xatol": 1e-10})
    close(res.x, eta_, 1e-6)
KL = lambda a, b: a * np.log(a / b) + (1 - a) * np.log((1 - a) / (1 - b))
sig = lambda t: 1 / (1 + np.exp(-t))
th = np.array([-1.3, 0.2, 2.5])
w = np.array([0.5, 0.2, 0.3])
eta_ = 0.35
qh = sig(th)
lhs = np.sum(w * (-eta_ * np.log(qh) - (1 - eta_) * np.log(1 - qh))) - (-eta_ * np.log(eta_) - (1 - eta_) * np.log(1 - eta_))
qbar = sig(np.sum(w * th))
close(lhs, KL(eta_, qbar) + np.sum(w * KL(qbar, qh)), 1e-12)

# ---- 反例 (H1) の密度 |t|^{-3} ----
close(2 * integrate.quad(lambda t: t ** -3, 1, np.inf)[0], 1)
close(2 * integrate.quad(lambda t: t ** -2, 1, np.inf)[0], 2)

# ---- 演習A3 ----
close(np.sqrt(0.15 * 0.85 / 400), 0.0179, 5e-5)
assert 1 / (2 * np.sqrt(2500)) == 0.01
print("check_ch01: all assertions passed")
