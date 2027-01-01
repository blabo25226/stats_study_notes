"""第4章の本文・解答の式と数値を確かめる。不一致なら AssertionError で非0終了。"""
import itertools
import math

import numpy as np
from scipy.integrate import quad
from scipy.optimize import linprog, minimize_scalar
from scipy.special import digamma, gammaln

rng = np.random.default_rng(4)


def close(a, b, tol=1e-6):
    assert abs(a - b) <= tol * (1 + abs(b)), (a, b)


# --- 冪の基準測度 (1+x)^{-a}（反例と図、演習 C1）---
def mom(eta, k, a=3.0):
    return quad(lambda x: x ** k * math.exp(eta * x) * (1 + x) ** (-a), 0, np.inf, limit=400)[0]


close(mom(0, 0), 0.5)
close(mom(0, 1), 0.5)
for al in (2.5, 3.0, 4.0):
    close(mom(0, 1, al) / mom(0, 0, al), 1 / (al - 2), 1e-5)
means = [mom(e, 1) / mom(e, 0) for e in (-5, -1, -0.1, -0.01, -0.001)]
assert all(u < v < 1 for u, v in zip(means, means[1:]))

# 図の座標（本文の pgfplots と照合する）
import pathlib
import re

tex = (pathlib.Path(__file__).resolve().parent.parent / "parts" / "ch04.tex").read_text(encoding="utf-8")
plots = re.findall(r"\\addplot\[[^\]]*(?:solid|thick)[^\]]*\] coordinates \{([^}]*)\};", tex)
assert len(plots) == 3
for t, body in zip((0.5, 1.0, 2.0), plots):
    pts = re.findall(r"\((-?[\d.]+),(-?[\d.]+)\)", body)
    assert len(pts) >= 11
    for e, f in pts:
        close(t * float(e) - math.log(mom(float(e), 0)), float(f), 2e-4)
best = minimize_scalar(lambda e: -(0.5 * e - math.log(mom(e, 0))), bounds=(-3, 0), method="bounded")
assert abs(best.x + 0.45) < 0.05 and abs(-best.fun - 0.7574) < 2e-3, (best.x, -best.fun)

# --- ブレグマン図（ベルヌーイ）---
A = lambda e: math.log1p(math.exp(e))
close(A(0), 0.693147)
close(0.693147 + 0.5 * 2, 1.693147)
close(A(2), 2.126928)

# --- KL = ブレグマン（多項、ポアソン、ガンマ）---
for _ in range(20):
    e1, e2 = rng.normal(size=2), rng.normal(size=2)
    P = lambda e: np.exp(np.r_[e, 0]) / np.exp(np.r_[e, 0]).sum()
    Am = lambda e: math.log(np.exp(np.r_[e, 0]).sum())
    kl = float(np.sum(P(e1) * np.log(P(e1) / P(e2))))
    close(kl, Am(e2) - Am(e1) - (e2 - e1) @ P(e1)[:2], 1e-9)
    l1, l2 = rng.uniform(0.3, 5, size=2)
    pm = [math.exp(-l1 + x * math.log(l1) - math.lgamma(x + 1)) for x in range(80)]
    kl = sum(p * (x * math.log(l1 / l2) - l1 + l2) for x, p in enumerate(pm))
    close(kl, l2 - l1 - l1 * math.log(l2 / l1), 1e-9)


def Ag(e1, e2):
    return gammaln(e1 + 1) - (e1 + 1) * math.log(-e2)


al, be, h = 2.3, 1.7, 1e-4
e1, e2 = al - 1, -1 / be
close((Ag(e1, e2 + h) - Ag(e1, e2 - h)) / (2 * h), al * be, 1e-6)
close((Ag(e1 + h, e2) - Ag(e1 - h, e2)) / (2 * h), digamma(al) + math.log(be), 1e-6)
close((Ag(e1 + h, e2 + h) - Ag(e1 + h, e2 - h) - Ag(e1 - h, e2 + h) + Ag(e1 - h, e2 - h)) / (4 * h * h), be, 1e-5)

# --- 曲がった指数型 N(theta, theta^2): E g = 0 と尤度の最大点 ---
for n in (2, 3, 7):
    for th in (0.4, 2.0):
        Et1sq = n * th ** 2 + (n * th) ** 2
        Et2 = n * 2 * th ** 2
        close(2 * Et1sq - (n + 1) * Et2, 0, 1e-12)
    assert 2 * n * n - (n + 1) * n == n * (n - 1) > 0
for _ in range(20):
    x = rng.normal(1.0, 2.0, size=6)
    xb, m2 = x.mean(), (x ** 2).mean()
    hat = (-xb + math.sqrt(xb * xb + 4 * m2)) / 2
    ll = lambda t: -len(x) * math.log(t) - np.sum((x - t) ** 2) / (2 * t * t)
    grid = np.linspace(0.05, 20, 4000)
    assert ll(hat) >= max(ll(t) for t in grid) - 1e-9


# --- 分離の判定（系、演習 B3）---
def separable(X, y):
    m = (2 * np.asarray(y) - 1)[:, None] * np.asarray(X, float)
    r = linprog(-m.sum(0), A_ub=-m, b_ub=np.zeros(len(m)), bounds=[(-1, 1)] * m.shape[1], method="highs")
    return -r.fun > 1e-7


def D(xs):
    return [[1, v] for v in xs]


assert separable(D([1, 2, 3, 4]), [0, 0, 1, 1])
assert separable(D([1, 2, 2, 3]), [0, 0, 1, 1])
assert not separable(D([1, 2, 3, 4]), [0, 1, 0, 1])


# 系の条件と「t が凸包の内部」の一致を小さい例で総当たりで確かめる
def interior(S, t):
    """t = sum w_i S_i, sum w = 1, w_i >= eps の eps の最大値が正で、S がアフィンに全次元。"""
    S = np.asarray(S, float)
    N, k = S.shape
    if np.linalg.matrix_rank(S - S[0]) < k:
        return False
    c = np.r_[np.zeros(N), -1]
    Aeq = np.vstack([np.c_[S.T, np.zeros(k)], np.r_[np.ones(N), 0]])
    Aub = np.c_[-np.eye(N), np.ones(N)]
    r = linprog(c, A_ub=Aub, b_ub=np.zeros(N), A_eq=Aeq, b_eq=np.r_[t, 1], bounds=[(0, None)] * N + [(None, None)], method="highs")
    return r.status == 0 and -r.fun > 1e-9


for trial in range(30):
    n, p = 5, 2
    X = rng.integers(-2, 3, size=(n, p)).astype(float)
    if np.linalg.matrix_rank(X) < p:
        continue
    Z = np.array(list(itertools.product([0, 1], repeat=n)))
    S = Z @ X
    for y in Z:
        assert interior(S, y @ X) == (not separable(X, y)), (X, y)


# --- Cover の式: 小さい n,p で総当たり ---
def cover(n, p):
    return 2 * sum(math.comb(n - 1, k) for k in range(p))


for n, p in [(3, 2), (4, 2), (6, 3), (8, 4)]:
    X = rng.standard_normal((n, p))
    cnt = sum(separable(X, np.array(y)) for y in itertools.product([0, 1], repeat=n))
    assert cnt == cover(n, p), (n, p, cnt)
for p in range(1, 12):
    assert cover(2 * p, p) / 2 ** (2 * p) == 0.5

# --- 0 で切ったポアソン（B2）と三項（B1）、ベルヌーイ（A4）---
for lam in (0.3, 1.0, 4.0):
    pm = [math.exp(x * math.log(lam) - math.lgamma(x + 1)) / math.expm1(lam) for x in range(1, 80)]
    close(sum(pm), 1.0)
    close(sum(x * p for x, p in enumerate(pm, 1)), lam / -math.expm1(-lam))
assert 2 * 0.5 ** 10 == 1 / 512

# --- コーシーの独立性（C2）: 行列の階数 ---
xs = np.linspace(-6, 6, 200)
M = np.array([np.log1p(xs ** 2) - np.log1p((xs - t) ** 2) for t in (-2.0, -0.7, 1.0, 2.5)] + [np.ones_like(xs)])
assert np.linalg.matrix_rank(M) == 5

# --- D1: 1母数の指数型の形（比の恒等式）---
k1, k2, k3, k4 = 1.3, 0.7, 2.0, 0.5
a, b, c = k1 / k3, k2 / k4, k3 / k4
for x in range(1, 15):
    q = (x - 1) * (x - 2)
    close((k1 + k3 * q) / (x * (k2 + k4 * q)), c * (a + q) / (x * (b + q)), 1e-12)

# --- D1: テレグラフのクンマー変換、漸近展開の最高次の係数 beta/k、1次独立 ---
import mpmath as mp

mp.mp.dps = 60
al_, be_ = mp.mpf("0.7"), mp.mpf("1.3")
c0 = al_ + be_
for rho in (mp.mpf("0.8"), mp.mpf(15)):
    for x in (0, 3, 20):
        close(float(mp.hyp1f1(al_ + x, c0 + x, -rho) / (mp.exp(-rho) * mp.hyp1f1(be_, c0 + x, rho))), 1.0, 1e-12)


def a_coeffs(rho, K):
    """log M_rho の u=1/(c0+x) についての展開係数 a_0..a_K。"""
    M = [mp.mpf(0)] * (K + 1)
    M[0] = mp.mpf(1)
    inv = [mp.mpf(1)] + [mp.mpf(0)] * K  # 1/prod_{i<r}(1+iu)
    for r in range(1, K + 1):
        i = r - 1
        for k in range(1, K + 1):
            inv[k] -= i * inv[k - 1]
        coef = mp.rf(be_, r) * rho ** r / mp.factorial(r)
        for k in range(r, K + 1):
            M[k] += coef * inv[k - r]
    L = [mp.mpf(0)] * (K + 1)
    for n in range(1, K + 1):
        L[n] = M[n] - sum(k * L[k] * M[n - k] for k in range(1, n)) / n
    return L


rho = mp.mpf("2.5")
x = 4000
u = 1 / (c0 + x)
series = sum(a * u ** k for k, a in enumerate(a_coeffs(rho, 6)))
assert abs(mp.log(mp.hyp1f1(be_, c0 + x, rho)) - series) < mp.mpf("1e-18")
for k in (1, 2, 3, 4):
    big = mp.mpf("1e12")
    close(float(a_coeffs(big, k)[k] / big ** k), float(be_ / k), 1e-9)
rhos = [mp.mpf(s) for s in ("1", "2", "3", "4.5", "6")]
base = a_coeffs(rhos[0], 4)
mat = mp.matrix([[a_coeffs(r, 4)[k] - base[k] for r in rhos[1:]] for k in range(1, 5)])
assert abs(mp.det(mat)) > mp.mpf("1e-6")

# --- 例題: 負の二項分布の平均・分散、二群のロジスティック回帰 ---
for r, q in [(0.5, 0.3), (2.0, 0.7), (3.5, 0.2)]:
    pm = [math.exp(math.lgamma(r + x) - math.lgamma(r) - math.lgamma(x + 1) + r * math.log(1 - q) + x * math.log(q)) for x in range(400)]
    m1 = sum(x * p for x, p in enumerate(pm))
    close(sum(pm), 1.0)
    close(m1, r * q / (1 - q))
    close(sum(x * x * p for x, p in enumerate(pm)) - m1 ** 2, r * q / (1 - q) ** 2)
n0, n1, s0, s1 = 7, 9, 2, 5
X = np.array([[1, 0]] * n0 + [[1, 1]] * n1, float)
y = np.array([1] * s0 + [0] * (n0 - s0) + [1] * s1 + [0] * (n1 - s1))
beta = np.array([math.log(s0 / (n0 - s0)), math.log(s1 * (n0 - s0) / ((n1 - s1) * s0))])
assert np.allclose(X.T @ (y - 1 / (1 + np.exp(-X @ beta))), 0, atol=1e-10)
assert not separable(X, y)
for a0, a1 in [(0, 5), (7, 5), (2, 0), (2, 9)]:
    yy = [1] * a0 + [0] * (n0 - a0) + [1] * a1 + [0] * (n1 - a1)
    assert separable(X, yy)

# --- 例: ガンマ分布の尤度方程式 ---
from scipy.optimize import brentq

xs_g = rng.gamma(2.0, 1.5, size=8)
rhs = math.log(xs_g.mean()) - np.log(xs_g).mean()
assert rhs > 0
ah = brentq(lambda a: math.log(a) - digamma(a) - rhs, 1e-3, 1e4)
bh = xs_g.mean() / ah
lg = lambda a, b: np.sum((a - 1) * np.log(xs_g) - xs_g / b) - len(xs_g) * (gammaln(a) + a * math.log(b))
for da, db in [(0.01, 0), (-0.01, 0), (0, 0.01), (0, -0.01)]:
    assert lg(ah, bh) > lg(ah + da, bh + db)

# --- 負の二項分布の比（例題4.1の次元の判定）---
for r_, q_, x_ in [(0.4, 0.3, 0), (2.5, 0.7, 5), (7.0, 0.2, 11)]:
    lp = lambda x: gammaln(r_ + x) - gammaln(r_) - gammaln(x + 1) + r_ * math.log(1 - q_) + x * math.log(q_)
    close(math.exp(lp(x_ + 1) - lp(x_)), q_ * (x_ + r_) / (x_ + 1), 1e-10)

# --- 演習 D1: 級数の剰余の上界 ---
def poch(a, r):
    return math.prod(a + i for i in range(r))


for al_, be_, rho_, x_, K_ in [(0.5, 0.8, 2.0, 0, 3), (2.0, 5.0, 4.0, 7, 4), (0.1, 0.1, 0.5, 30, 2)]:
    c0_ = al_ + be_
    u_ = 1 / (c0_ + x_)
    tail_ = sum(poch(be_, r) / poch(c0_ + x_, r) * rho_ ** r / math.factorial(r) for r in range(K_ + 1, 80))
    assert 0 < tail_ <= poch(be_, K_ + 1) * math.exp(rho_) * u_ ** (K_ + 1)

print("check_ch04: all assertions passed")
