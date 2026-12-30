"""第5章の本文と解答の数値・反例・恒等式の検算。不一致なら AssertionError で止まる。"""
import itertools
import math
import pathlib
import re
from fractions import Fraction as Fr

import numpy as np
import sympy as sp
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit

rng = np.random.default_rng(505)


def close(a, b, tol=1e-9):
    assert np.allclose(a, b, atol=tol, rtol=tol), (a, b)


def soft(z, t):
    z = np.asarray(z, float)
    return np.sign(z) * np.maximum(np.abs(z) - t, 0.0)


def spd(p, lo=0.5, hi=5.0):
    Q, _ = np.linalg.qr(rng.standard_normal((p, p)))
    return Q @ np.diag(np.linspace(lo, hi, p)) @ Q.T


# ---- 図と冒頭 ----
x = np.array([-6.0, 1.0])
A = np.array([1.0, 10.0])
for _ in range(20):
    x = x - 0.18 * A * x
close(x, [-6 * 0.82**20, (-0.8) ** 20])
close(math.sqrt(46), 6.782, 1e-3)

# 図の座標と歩数を原稿から読んで、更新式と照合する
TEX = (pathlib.Path(__file__).resolve().parent.parent / "parts" / "ch05.tex").read_text(encoding="utf-8")


def figure_path(label):
    """label をもつ図の、赤い折れ線の座標とキャプションの歩数を返す。"""
    end = TEX.index("\\label{" + label + "}")
    block = TEX[TEX.rindex("\\begin{figure}", 0, end) : end]
    line = next(t for t in block.splitlines() if t.startswith("\\draw[bkred"))
    pts = np.array([[float(a), float(b)] for a, b in re.findall(r"\((-?[\d.]+),(-?[\d.]+)\)", line)])
    steps = int(re.search(r"(\d+)歩", block).group(1))
    assert len(pts) == steps + 1, (label, len(pts), steps)
    return pts


pts = figure_path("fig:05-zigzag")
close(pts, [[-6 * 0.82**k, (-0.8) ** k] for k in range(len(pts))], 6e-4)
pts = figure_path("fig:05-sgd")
# x' = (1-0.15) x - 0.15 (±1.5)。座標は小数2桁に丸めてある
dev = np.abs(np.abs(pts[1:] - 0.85 * pts[:-1]) - 0.225)
assert dev.max() <= 0.005 * 1.85 + 1e-9, dev.max()
assert np.allclose(pts[0], [3, 2])

# ---- 降下補題 ----
X_, Y_ = sp.symbols("x y")
assert sp.expand(X_**2 + 2 * X_ * (Y_ - X_) + (Y_ - X_) ** 2 - Y_**2) == 0
for L in (0.1, 1, 100):
    y = (4 / (3 * L)) ** 2 * 0.9
    assert 2 / 3 * y**1.5 > L / 2 * y**2
# ロジスティック損失で降下補題と減少量
M = rng.standard_normal((30, 4)) * rng.choice([-1, 1], (30, 1))
fl = lambda w: np.logaddexp(0, -(M @ w)).mean()
gl = lambda w: -(M * expit(-(M @ w))[:, None]).mean(0)
Ll = np.linalg.eigvalsh(M.T @ M / 30)[-1] / 4
for _ in range(200):
    w, v = rng.standard_normal((2, 4))
    g = gl(w)
    assert fl(w) + g @ (v - w) - 1e-12 <= fl(v) <= fl(w) + g @ (v - w) + Ll / 2 * ((v - w) ** 2).sum() + 1e-12
    eta = rng.uniform(0.01, 1.99) / Ll
    assert fl(w - eta * g) <= fl(w) - eta * (1 - Ll * eta / 2) * g @ g + 1e-12

# ---- 勾配降下 ----
for k in range(1, 20):
    assert 0.5 * 4.0**-k <= 1 / k
assert math.pi**2 / 6 < 2 and math.pi**2 / 4 > 2
close([(-2) ** k for k in range(4)], np.cumprod([1] + [1 - 1.5 * 2] * 3))
close(1 - 1 * 2, -1)

# 乱数の二次関数で O(1/k) と線形収束、加速法
for _ in range(20):
    H = spd(5)
    L, mu = 5.0, 0.5
    f = lambda w: 0.5 * w @ H @ w
    x0 = rng.standard_normal(5)
    w = x0.copy()
    r_prev = np.linalg.norm(w)
    for k in range(1, 60):
        w = w - H @ w / L
        assert f(w) <= L * x0 @ x0 / (2 * k) + 1e-12
        assert f(w) <= (1 - mu / L) ** k * f(x0) + 1e-12
        assert np.linalg.norm(w) <= r_prev + 1e-12
        r_prev = np.linalg.norm(w)
        assert (H @ w) @ (H @ w) >= 2 * mu * f(w) - 1e-12
    # 加速法（非強凸版）
    xk = yk = x0.copy()
    lam = 1.0
    for k in range(1, 40):
        lam2 = (1 + math.sqrt(1 + 4 * lam**2)) / 2
        y2 = xk - H @ xk / L
        gam = (1 - lam) / lam2
        xk = (1 - gam) * y2 + gam * yk
        yk, lam = y2, lam2
        assert f(yk) <= 2 * L * x0 @ x0 / (k + 1) ** 2 + 1e-12
    # 強凸版
    xk = yk = x0.copy()
    kap = L / mu
    q = (math.sqrt(kap) - 1) / (math.sqrt(kap) + 1)
    for k in range(1, 40):
        y2 = xk - H @ xk / L
        xk = (1 + q) * y2 - q * yk
        yk = y2
        assert f(yk) <= (mu + L) / 2 * x0 @ x0 * math.exp(-k / math.sqrt(kap)) + 1e-12

close([1 - 1 / 9, 10 / 2, 1 - 2 / 10], [8 / 9, 5, 4 / 5])

# 強凸でない反例
fc = lambda t: abs(t) ** 3 / 3 if abs(t) <= 1 else t * t - abs(t) + 1 / 3
gc = lambda t: t * abs(t) if abs(t) <= 1 else 2 * t - np.sign(t)
close([fc(1), gc(1)], [1 - 1 + 1 / 3, 1])
grid = np.linspace(-3, 3, 601)
sl = np.diff([gc(t) for t in grid]) / np.diff(grid)
assert sl.min() >= -1e-9 and sl.max() <= 2 + 1e-9
t = 1.0
for k in range(1, 200):
    t = t - gc(t) / 2
    assert t >= 1 / (k + 1) - 1e-12
    if k == 10:
        assert abs(fc(t) - 8.9e-4) < 5e-6 and fc(t) > 2**-10 / 3

# 最小点のないロジスティック損失
assert sp.simplify(sp.diff(sp.log(1 + sp.exp(-X_)), X_, 2).subs(X_, 0)) == sp.Rational(1, 4)
t = 0.0
for _ in range(20000):
    t2 = t + 4 * expit(-t)
    assert t2 > t
    t = t2
assert t > 10 and np.logaddexp(0, -t) < 1e-4
for t in (0.5, 3, 10):
    t2 = t - 4 * (expit(t) - 0.5)
    assert abs(t2) < abs(t)

# 非凸
close(2 * 1 * (math.cos(math.pi / 2) + 1), 2)
assert 2 * 0.5 / 3 < 1

# ---- 近接作用素 ----
t = 0.05
for _ in range(2):
    t -= 0.1 * np.sign(t)
close(t, 0.05)
close(minimize_scalar(lambda t: t * t / 2 - t).x, 1, 1e-5)
close([minimize_scalar(lambda t: -abs(t) + t * t / 2, bounds=b, method="bounded").x for b in ((0, 3), (-3, 0))], [1, -1], 1e-4)
v = np.array([2.0, -0.3])
close(soft(v, 0.5), [1.5, 0])
for z in (-3, -0.2, 0.7, 4):
    eta, lam = 0.7, 1.3
    r = minimize_scalar(lambda t: lam * abs(t) + (t - z) ** 2 / (2 * eta), bounds=(-6, 6), method="bounded", options={"xatol": 1e-10})
    close(r.x, soft(z, eta * lam), 1e-5)
    close(eta * soft(z / eta, lam), soft(z, eta * lam))
# 中点の恒等式
a_, b_, c_ = rng.standard_normal((3, 4))
close(((a_ + b_) / 2 - c_) @ ((a_ + b_) / 2 - c_), (((a_ - c_) ** 2).sum() + ((b_ - c_) ** 2).sum()) / 2 - ((a_ - b_) ** 2).sum() / 4)


def ista(C, c, lam, L, K, x0=None):
    F = lambda w: -c @ w + w @ C @ w / 2 + lam * abs(w).sum()
    w = np.zeros(len(c)) if x0 is None else x0
    path = [w]
    for _ in range(K):
        w = soft(w + (c - C @ w) / L, lam / L)
        path.append(w)
    return path, F


C = np.array([[1, 0.5], [0.5, 1]])
c = np.array([3, 2.5])
path, F = ista(C, c, 1, 2, 2)
close(path[1:], [[1, 0.75], [1.3125, 0.875]])
close(c - C @ path[1], [1.625, 1.25])
close([F(path[1]), F(path[2])], [-1.969, -2.119], 1e-3)
C3, c3 = np.ones((3, 3)), np.full(3, 3.0)
path, F = ista(C3, c3, 1, 1, 1)
close(F(path[1]), 6)
path, F = ista(C3, c3, 1, 3, 1)
close(path[1], [2 / 3] * 3)
close(F(path[1]), -2)
for _ in range(10):
    Xd = rng.standard_normal((8, 12))
    yd = rng.standard_normal(8)
    Cd, cd = Xd.T @ Xd / 8, Xd.T @ yd / 8
    L = np.linalg.eigvalsh(Cd)[-1]
    path, F = ista(Cd, cd, 0.1, L, 20000)
    xs = path[-1]
    for k in range(1, 300):
        d2 = ((path[k] - path[k - 1]) ** 2).sum()
        assert F(path[k - 1]) - F(path[k]) >= L / 2 * d2 - 1e-10
        assert F(path[k]) - F(xs) <= L * xs @ xs / (2 * k) + 1e-8

# ---- SGD ----
close(math.sqrt(2) / math.sqrt(200), 0.1)
close(np.mean(1 + 0.1 * np.arange(100)), 5.95)
# 全経路の数え上げで期待値の上界を確かめる
T, D, G = 10, 1.0, math.sqrt(2)
eta = D / (G * math.sqrt(T))
tot = 0
for xi in itertools.product([-1, 1], repeat=T):
    t, s = 1.0, 0.0
    for e in xi:
        s += t
        t -= eta * (np.sign(t) + e)
    tot += abs(s / T)
assert tot / 2**T <= D * G / math.sqrt(T)

# 強凸 SGD の係数
mu_, t_ = sp.symbols("mu t", positive=True)
et = 2 / (mu_ * (t_ + 1))
assert sp.simplify(t_ * (1 / (2 * et) - mu_ / 2) - mu_ / 4 * t_ * (t_ - 1)) == 0
assert sp.simplify(t_ / (2 * et) - mu_ / 4 * t_ * (t_ + 1)) == 0

# ---- 定常分散 ----
a, e_, s2, cc = sp.symbols("a eta s2 c", positive=True)
rho = 1 - e_ * a
assert sp.simplify(e_**2 * s2 / (1 - rho**2) - e_ * s2 / (a * (2 - e_ * a))) == 0
assert sp.simplify(e_**2 * s2 / (1 - rho**2 - e_**2 * cc**2) - e_ * s2 / (a * (2 - e_ * a) - e_ * cc**2)) == 0
close(0.5 / 1.5, 1 / 3)
close(1 / (1 - 0.05), 1.053, 1e-3)
# 状態依存の漸化式を数え上げで
dist = {0.3: 1.0}
m2 = 0.09
for _ in range(6):
    new = {}
    for t, pr in dist.items():
        for z1, z2 in itertools.product((-1, 1), repeat=2):
            t2 = round(t - 0.5 * (t + z1 + t * z2), 12)
            new[t2] = new.get(t2, 0) + pr / 4
    dist = new
    m2 = 0.5 * m2 + 0.25
    close(sum(pr * t * t for t, pr in dist.items()), m2)

# 共分散
W = np.array([[2, 0], [2, 0], [0, 1], [0, 1.0]])
yv = np.array([1, -1, 1, -1.0])
cov = lambda b: np.cov(((W @ b - yv)[:, None] * W).T, bias=True)
close(cov(np.zeros(2)), np.diag([2, 0.5]))
close(cov(np.array([1.0, 0])), np.diag([6, 0.5]))

# 計算量
close([1e6 / (2 * 1e-2), 1e-2**-2, 1e6 / 2e-7, 1e-7**-2], [5e7, 1e4, 5e12, 1e14])

# ---- 演習 ----
close([3 / 2, 3 / 4, 8 * 9 / 6, 2 * (3 / 8) ** 2, 1 - 3], [1.5, 0.75, 12, 9 / 32, -2])
v = np.array([3, -0.4, 1.0])
close(soft(v, 1), [2, 0, 0])
close(minimize(lambda w: w @ w + (w - v) @ (w - v), np.zeros(3), tol=1e-12).x, v / 2, 1e-5)
kmin = lambda q: next(k for k in range(1, 1000) if q**k <= 0.01)
assert kmin(8 / 9) == 40 and kmin(4 / 5) == 21 and kmin(0.0) == 1
# 解答 B1：付表の4桁の常用対数と、境目の累乗
close([2 * 0.4771 - 3 * 0.3010, 1 - 3 * 0.3010], [0.0512, 0.0970])
assert (8 / 9) ** 39 > 0.01 >= (8 / 9) ** 40 and (4 / 5) ** 20 > 0.01 >= (4 / 5) ** 21

C = np.array([[2, 1], [1, 2.0]])
c = np.array([5, 3.0])
path, F = ista(C, c, 1, 3, 5000)
close(path[1], [4 / 3, 2 / 3])
close(path[2], [14 / 9, 4 / 9])
close(path[-1], [2, 0], 1e-7)
close([F(path[1]), F(path[2])], [-32 / 9, -308 / 81])
close([1.5 * ((path[1]) ** 2).sum(), 1.5 * ((path[2] - path[1]) ** 2).sum()], [10 / 3, 4 / 27])
assert 32 / 9 >= 10 / 3 and Fr(308, 81) - Fr(32, 9) == Fr(20, 81) >= Fr(4, 27)

gv = np.array([-3, 0, 3.0])
close(np.var([np.mean(p) for p in itertools.product(gv, repeat=2)]), 3)
close(np.var([np.mean(p) for p in itertools.combinations(gv, 2)]), 1.5)
gv2 = rng.standard_normal(7)
for b in (1, 3, 7):
    close(np.var([np.mean(p) for p in itertools.combinations(gv2, b)]), (7 - b) / 6 * gv2.var() / b)
close(np.mean([p[1] for p in itertools.permutations(gv) if p[0] == 3]), -1.5)
close(0.25 * 2 * 1 + 0.75 * (2 / 3) * 4, 2.5)

bd = lambda eta, T: 4 / (2 * eta * T) + eta * 9 / 2
close([bd(1 / 30, 400), bd(1 / 15, 400), 6 / math.sqrt(1e4)], [0.3, 0.375, 0.06])
close(36 / (1e4 * 2), 1.8e-3)

# C1
Xd, yd = rng.standard_normal((5, 9)), rng.standard_normal(5)
U, d, Vt = np.linalg.svd(Xd, full_matrices=False)
aj = d**2 / 5
eta = 1 / aj[0]
b = np.zeros(9)
for k in range(1, 3000):
    b = b - eta * Xd.T @ (Xd @ b - yd) / 5
    if k == 7:
        close(b, Vt.T @ ((1 - (1 - eta * aj) ** k) * (U.T @ yd) / d))
close(b, np.linalg.pinv(Xd) @ yd, 1e-6)
close(np.linalg.solve(Xd.T @ Xd / 5 + 0.3 * np.eye(9), Xd.T @ yd / 5), Vt.T @ (aj / (aj + 0.3) * (U.T @ yd) / d))
close([1 - 0.25, 1 / (1 + 1 / 3)], [0.75, 0.75])

# C2
r = 100.0
for t in range(1, 500):
    eta = 1 / (t + 1)
    r = (1 - 2 * eta) * r + eta**2
    assert r <= 1 / (t + 1)
assert all(math.log(1 - s) >= -2 * s for s in np.linspace(0, 0.5, 50))
t = 1.0
for k in range(1, 5000):
    t *= 1 - 1 / (8 * (k + 1))
    assert t * t >= (k + 1) ** -0.5

# C3
for v in (np.array([3.0, 4]), np.array([0.3, -0.4]), np.array([0.0, 0])):
    nv = np.linalg.norm(v)
    sol = max(1 - 1.2 / nv, 0) * v if nv > 0 else v
    obj = lambda w: 2 * np.linalg.norm(w) + (w - v) @ (w - v) / 1.2
    res = minimize(obj, v + 0.1, method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-14, "maxiter": 5000})
    close(res.x, sol, 1e-4)
for z in (-2, 0.3, 3):
    r = minimize_scalar(lambda t: 0.8 * abs(t) + 0.7 * t * t + (t - z) ** 2 / 1.0, bounds=(-5, 5), method="bounded", options={"xatol": 1e-10})
    close(r.x, soft(z, 0.4) / 1.7, 1e-5)
P = lambda w: max(1 - 1 / np.linalg.norm(w), 0) * w
for _ in range(100):
    v1, v2 = rng.standard_normal((2, 3))
    assert np.linalg.norm(P(v1) - P(v2)) <= np.linalg.norm(v1 - v2) + 1e-12

# 強凸 SGD（射影つき、雑音 ±1 の全経路）
for T in (1, 2, 5, 9):
    mean = 0.0
    for xi in itertools.product([-1, 1], repeat=T):
        x, s = 0.8, 0.0
        for t, e in enumerate(xi, 1):
            s += 2 * t / (T * (T + 1)) * x
            x = float(np.clip(x - 2 / (t + 1) * (x + e), -1, 1))
        mean += s * s / 2 / 2**T
    assert mean <= 2 * 2.0**2 / (T + 1)  # mu=1、G=2
# D1：線形回帰の2次モーメントの漸化式を、1歩の全抽出の平均と照合
Wd, yd = rng.standard_normal((6, 3)), rng.standard_normal(6)
bh = np.linalg.lstsq(Wd, yd, rcond=None)[0]
rd = yd - Wd @ bh
close((rd[:, None] * Wd).mean(0), np.zeros(3))
S0 = rng.standard_normal((3, 3))
M0 = S0 @ S0.T
pts = np.sqrt(3) * np.vstack([S0.T, -S0.T])  # 平均 0、2次モーメント M0 の6点
close(pts.T @ pts / 6, M0)
lhs, rhs = 0, 0
for wi, ri in zip(Wd, rd):
    Ai = np.eye(3) - 0.3 * np.outer(wi, wi)
    after = pts @ Ai + 0.3 * ri * wi
    lhs = lhs + after.T @ after / 36
    rhs = rhs + (Ai @ M0 @ Ai + 0.09 * ri**2 * np.outer(wi, wi)) / 6
close(lhs, rhs)

print("check_ch05: all passed")
