"""第11章の数値・反例・恒等式の検算。不一致なら非0で終了する。乱数は使わない。"""
import math
import sys

import numpy as np

FAIL = []


def ok(cond, name):
    if not cond:
        FAIL.append(name)


def close(a, b, tol, name):
    ok(abs(a - b) <= tol, f"{name}: {a} vs {b}")


def phibar(x):
    return 0.5 * math.erfc(x / math.sqrt(2))


def integral(f, lo, hi, n=400_001):
    x = np.linspace(lo, hi, n)
    y = f(x)
    return float((y[0] / 2 + y[1:-1].sum() + y[-1] / 2) * (x[1] - x[0]))


def log_integral(expo, lo, hi, n=400_001):
    """log int exp(expo(x)) dx を、最大値をくくり出して計算する。"""
    x = np.linspace(lo, hi, n)
    e = expo(x)
    m = float(e.max())
    y = np.exp(e - m)
    return m + math.log(float((y[0] / 2 + y[1:-1].sum() + y[-1] / 2) * (x[1] - x[0])))


# ---- 11.1 非復元抽出の平均と分散（全列挙）
from itertools import combinations

n, m, k = 10, 7, 4  # 長さ n、+1 の個数 m、途中の時刻 k
vals = []
for pos in combinations(range(n), m):
    s = set(pos)
    vals.append(sum(1 if i in s else -1 for i in range(k)))
a = (2 * m - n) / n
vals = np.array(vals, float)
close(vals.mean(), a * k, 1e-12, "walk mean")
close(vals.var(), (1 - a * a) * k * (n - k) / (n - 1), 1e-12, "walk var")

# ---- 表11.1（前因子）
rows = [(1, 0.3173, 0.6065, 0.523, -1.148), (4, 0.04550, 0.1353, 0.336, -0.773),
        (9, 0.002700, 0.01111, 0.243, -0.657), (25, 5.73e-7, 3.73e-6, 0.154, -0.575),
        (100, 1.52e-23, 1.93e-22, 0.079, -0.525)]
for inv, p, e, r, lg in rows:
    eps = 1 / inv
    pe = 2 * phibar(1 / math.sqrt(eps))
    ee = math.exp(-1 / (2 * eps))
    close(pe / p, 1, 4e-3, f"tab p {inv}")
    close(ee / e, 1, 2e-3, f"tab e {inv}")
    close(pe / ee, r, 6e-4, f"tab ratio {inv}")
    close(eps * math.log(pe), lg, 6e-4, f"tab log {inv}")
    x = 1 / math.sqrt(eps)
    ok(pe <= math.sqrt(2 / math.pi) * math.exp(-x * x / 2) / x, "mills")

# ---- E[W_1 | S_1 >= a] = a（密度の積分）
dens = lambda x: np.exp(-x * x / 2) / math.sqrt(2 * math.pi)
for a in (0.5, 1.0, 2.5):
    num = integral(lambda x: x * dens(x), a, 12) + integral(lambda x: x * dens(2 * a - x), -12, a)
    den = integral(dens, a, 12) + integral(lambda x: dens(2 * a - x), -12, a)
    close(num / den, a, 1e-6, f"E W1 | max {a}")
    close(den, 2 * phibar(a), 1e-6, "max law")

# ---- 凸共役（格子で直接の上限）とポアソン、ガウス、コイン
def conj(L, x, lo=-30, hi=30, n=600_001):
    lam = np.linspace(lo, hi, n)
    return float(np.max(lam * x - L(lam)))


for x in (0.5, 2.0, 4.0):
    close(conj(lambda l: 2 * (np.exp(l) - 1), x, -30, 5), x * math.log(x / 2) - x + 2, 1e-6, "poisson conj")
close(conj(lambda l: l * l / 2, 1.7), 1.7 ** 2 / 2, 1e-6, "gauss conj")
close(4 * 0.6931 - 2, 0.7724, 1e-4, "A3 table value")
close(4 * math.log(2) - 2, 0.772, 1e-3, "A3 value")
# ポアソンの厳密な裾から指数を確かめる（N ~ Po(2/eps), P(eps N >= 4)）
for inv in (200, 2000):
    mu, k0 = 2 * inv, 4 * inv
    terms = [-mu + j * math.log(mu) - math.lgamma(j + 1) for j in range(k0, k0 + 2000)]
    mx = max(terms)
    lp = mx + math.log(sum(math.exp(t - mx) for t in terms))
    close(lp / inv, -(4 * math.log(2) - 2), 5 / inv * math.log(inv), f"poisson tail {inv}")

# ---- ±1 の反例
for lam in (-1.5, 0.3, 2.0):
    eps = 1e-3
    y = abs(lam) / eps
    close(eps * (y + math.log1p(math.exp(-2 * y)) - math.log(2)), abs(lam), 1e-2, "logcosh")
for x in (-0.9, 0.0, 1.0):
    close(conj(np.abs, x), 0.0, 1e-9, "abs conj in")
ok(conj(np.abs, 1.2) > 5, "abs conj out")

# ---- (G2) を外す反例の極限
for lam1, lam2, want in ((-0.5, 3.0, 0.0), (0.0, 3.0, 2.0), (0.0, 0.5, 0.0)):
    eps = 1e-3
    t = (-1 + lam1 / eps + lam2) / eps
    v = eps * np.logaddexp(math.log1p(-math.exp(-1 / eps)), t)
    close(float(v), want, 1e-2, f"G2 limit {lam1},{lam2}")

# ---- ヴァラダンの反例
for eps in (0.1, 0.01):
    v = eps * np.logaddexp(math.log1p(-math.exp(-1 / eps ** 2)), 2 / eps ** 2 - 1 / eps ** 2)
    close(float(v), 1 / eps, 1e-9, "varadhan counter")

# ---- B1: 定常分布（数値積分で指数を確かめる）
V = lambda x: (x * x - 1) ** 2 / 2
prev = 1e9
for eps in (0.02, 0.005, 0.00125):
    val = eps * (log_integral(lambda x: -V(x) / eps, -0.5, 0.5) - log_integral(lambda x: -V(x) / eps, -5, 5))
    err = abs(val + 9 / 32)
    ok(err < prev, "B1 monotone")
    prev = err
ok(prev < 0.01, f"B1 limit err {prev}")

# ---- B2: 極限と厳密な積分
g = lambda x: -np.minimum((x - 1) ** 2, 4)
x = np.linspace(-6, 6, 1_200_001)
close(float(np.max(g(x) - x * x / 2)), -1 / 3, 1e-9, "B2 sup")
for eps in (0.2, 0.05):
    s = math.sqrt(eps)
    lv = log_integral(lambda x: -(x - 1) ** 2 / eps - x * x / (2 * eps), -6, 6) - 0.5 * math.log(2 * math.pi * eps)
    close(lv, -0.5 * math.log(3) - 1 / (3 * eps), 1e-8, "B2 exact")

# ---- エネルギー: A2 の値と折れ線の上限（差分で）
def En(phi, n):
    t = np.linspace(0, 1, n + 1)
    return n / 2 * float(np.sum(np.diff(phi(t)) ** 2))


for phi, val in ((lambda t: t ** 2, 2 / 3), (lambda t: np.sin(np.pi * t / 2), math.pi ** 2 / 16),
                 (lambda t: t ** 0.75, 9 / 16)):
    seq = [En(phi, 2 ** m) for m in range(0, 19)]
    ok(all(b >= a - 1e-12 for a, b in zip(seq, seq[1:])), "En monotone")
    ok(seq[-1] <= val + 1e-9, "En bounded by I")
    ok(val - seq[-1] < 4e-3, f"En -> I {val - seq[-1]}")
seq = [En(lambda t: t ** 0.25, 2 ** m) for m in (6, 10, 14)]
ok(seq[1] > 3 * seq[0] and seq[2] > 3 * seq[1], "t^{1/4} diverges")


# ---- 離散化した最小化（独立な方法）: 二次形式の最小化
def min_energy(n, T, rows, rhs, theta=0.0):
    """x_1..x_n（x_0=0）で 1/2 sum ((dx/dt + theta x_mid))^2 dt を線形制約の下で最小化。"""
    dt = T / n
    M = np.zeros((n, n))
    for i in range(n):
        M[i, i] = 1 / dt + theta / 2
        if i:
            M[i, i - 1] = -1 / dt + theta / 2
    Q = M.T @ M * dt
    R = np.array(rows, float)
    K = np.block([[Q, R.T], [R, np.zeros((len(rhs), len(rhs)))]])
    sol = np.linalg.solve(K, np.concatenate([np.zeros(n), rhs]))[:n]
    return 0.5 * float(sol @ Q @ sol), sol


n = 200
e = lambda i: np.eye(n)[i]
# C1
theta, T, a = 1.3, 2.0, 0.8
val, sol = min_energy(n, T, [e(n - 1)], [a], theta)
close(val, theta * a * a / (1 - math.exp(-2 * theta * T)), 1e-4, "C1 value")
t = np.linspace(0, T, n + 1)[1:]
ok(np.max(np.abs(sol - a * np.sinh(theta * t) / math.sinh(theta * T))) < 1e-4, "C1 path")
# 解写像が方程式を解く: x = phi - theta int e^{-theta(t-s)} phi
tt = np.linspace(0, T, 20001)
phi = np.sin(3 * tt) + tt ** 2
h = tt[1] - tt[0]
ig = np.exp(theta * tt) * phi
cum = np.concatenate([[0], np.cumsum((ig[1:] + ig[:-1]) / 2 * h)])
xx = phi - theta * np.exp(-theta * tt) * cum
cx = np.concatenate([[0], np.cumsum((xx[1:] + xx[:-1]) / 2 * h)])
ok(np.max(np.abs(xx + theta * cx - phi)) < 1e-5, "C1 solution map")
# B3: 到達時刻を全て試す
best = []
for j in range(1, n - 1):
    v, _ = min_energy(n, 1.0, [e(j), e(n - 1)], [1.0, 0.0])
    best.append((v, (j + 1) / n))
v, tau = min(best)
close(v, 2.0, 1e-9, "B3 value")
close(tau, 0.5, 1e-12, "B3 tau")
for inv in (25, 100):
    x = 2 * math.sqrt(inv)
    close(math.log(phibar(x)) / inv, -2.0, 6 / inv, "B3 reflection")
# 最大値だけの場合の下限（直線）
vals = [min_energy(n, 1.0, [e(j)], [1.0])[0] for j in range(n)]
close(min(vals), 0.5, 1e-9, "line value")
ok(int(np.argmin(vals)) == n - 1, "line tau")

# ---- シルダーの上界の道具
# chi2 の指数評価（自由度 4 は生存関数が (1+x/2)e^{-x/2}）
for x in (5.0, 20.0, 80.0):
    exact = (1 + x / 2) * math.exp(-x / 2)
    for th in (0.3, 0.9):
        ok(exact <= math.exp(-th * x / 2) * (1 - th) ** -2, "chi2 markov")
# 最大不等式（厳密な分布 2 Phibar との比較）
for u in (0.2, 1.0, 3.0):
    for D in (0.01, 0.5):
        ok(2 * phibar(u / math.sqrt(D)) <= math.exp(-u * u / (2 * D)) + 1e-15, "max ineq")
# 折れ線のエネルギー = eps/2 * (n/T) sum |dW|^2
rng_free = np.array([0.3, -0.2, 0.5, 0.1, -0.4])
nn, T, eps = 5, 2.0, 0.3
pts = np.concatenate([[0], np.cumsum(rng_free)]) * math.sqrt(eps)
I = 0.5 * float(np.sum((np.diff(pts) / (T / nn)) ** 2) * (T / nn))
close(I, eps * nn / (2 * T) * float(np.sum(rng_free ** 2)), 1e-12, "polygon energy")

# ---- 良いレート関数の反例: B = {n+1/n}
for delta in (0.1, 0.01):
    N0 = int(1 / delta) + 2
    ok(abs((N0 + 1 / N0) - N0) <= delta and abs(N0 + 1 / N0 - round(N0 + 1 / N0)) > 0, "good counter")

# ---- (H2) を外す反例の値
close((-0.5) ** 2 / 2, 1 / 8, 1e-15, "cond counter")

# ---- 2乗の積分: 離散化した作用素の最小固有値（独立な方法）
m = 600
h = 1.0 / m
D = (np.eye(m) - np.eye(m, k=-1)) / h          # (x_i - x_{i-1})/h, x_0 = 0
w = np.full(m, h)
w[-1] = h / 2                                   # 台形公式
Ws = np.diag(1 / np.sqrt(w))
lam, vec = np.linalg.eigh(Ws @ (D.T @ D * h) @ Ws)
close(lam[0] / 2, math.pi ** 2 / 8, 1e-4, "L2 rate")
v = Ws @ vec[:, 0]
v *= math.copysign(1, v[-1])
ok(np.max(np.abs(v - math.sqrt(2) * np.sin(math.pi * np.arange(1, m + 1) * h / 2))) < 1e-2, "L2 minimizer")
# ---- 直線のまわりの管
for delta in (0.1, 0.5):
    v_, _ = min_energy(n, 1.0, [e(n - 1)], [1 - delta])
    close(v_, (1 - delta) ** 2 / 2, 1e-9, "tube")
# ---- ガンマの例と2次元ガウスの共役
for x_ in (0.3, 1.0, 3.0):
    close(conj(lambda l: -np.log1p(-l), x_, -200, 0.9999), x_ - 1 - math.log(x_), 1e-4, "gamma conj")
S = np.array([[2.0, 1.0], [1.0, 2.0]])
xv = np.array([1.0, -0.5])
lstar = np.linalg.solve(S, xv)
val0 = 0.5 * xv @ lstar
for dv in ((0.01, 0), (0, 0.01), (-0.01, 0.01)):
    l = lstar + np.array(dv)
    ok(l @ xv - 0.5 * l @ S @ l <= val0, "gauss2 max")

# ---- 境界で傾きが発散しない反例
for lam_, eps_ in ((0.5, 0.02), (1.0, 0.02), (-1.0, 0.02)):
    k_ = np.arange(-4000, 4001)
    tv = (lam_ * k_ - np.abs(k_)) / eps_
    s_ = float(np.sum(np.exp(tv) / (1 + k_ ** 2)))
    close(eps_ * math.log(s_), 0.0, 0.03, "steep")
# ---- 重点サンプリングの2乗の平均
for a in (0.5, 1.5, 3.0):
    lhs = math.exp(a * a / 2) * (integral(lambda x: np.exp(-a * x) * dens(x), a, 14)
                                 + integral(lambda x: np.exp(-a * x) * dens(2 * a - x), -14, a))
    rhs = math.exp(a * a) * phibar(2 * a) + math.exp(-a * a) / 2
    close(lhs / rhs, 1.0, 1e-6, f"second moment {a}")
# ---- 有限次元の周辺: Sigma^{-1} の2次形式 = 増分の和
ts = np.array([0.2, 0.7, 1.0])
xs = np.array([0.4, -0.3, 1.1])
Sig = np.minimum.outer(ts, ts)
close(float(xs @ np.linalg.solve(Sig, xs)), float(np.sum(np.diff(np.r_[0, xs]) ** 2 / np.diff(np.r_[0, ts]))), 1e-12, "marginal")

# ---- 例題: 硬貨, 相関のある2成分
for x_ in (0.2, 0.7):
    pp = 0.3
    close(conj(lambda l: np.log(1 - pp + pp * np.exp(l)), x_), x_ * math.log(x_ / pp) + (1 - x_) * math.log((1 - x_) / (1 - pp)), 1e-6, "coin")
A_ = np.array([[2.0, 1.0], [1.0, 2.0]]); nv = np.array([1.0, 1.0])
K_ = np.block([[np.linalg.inv(A_), nv[:, None]], [nv[None, :], np.zeros((1, 1))]])
y_ = np.linalg.solve(K_, [0, 0, 3.0])[:2]
close(0.5 * y_ @ np.linalg.solve(A_, y_), 0.75, 1e-12, "half value")
ok(np.allclose(y_, [1.5, 1.5]), "half point")
for a_ in (0.01, 0.1):
    eta = (1 + a_) / 2 * math.log1p(a_) + (1 - a_) / 2 * math.log1p(-a_)
    close(eta / (a_ * a_ / 2), 1.0, a_ * a_, "eta")
    close(conj(lambda l: np.log(np.cosh(l)), a_), eta, 1e-7, "walk conj")

if FAIL:
    print("FAIL", len(FAIL))
    for f in FAIL[:20]:
        print(" ", f)
    sys.exit(1)
print("check_ch11: ALL PASS")
