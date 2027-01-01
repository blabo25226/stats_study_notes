"""第11章（大偏差原理）の本文と解答の数値・恒等式の検算。

演習11.11の恒等式を調べる点（確率ベクトル200個）だけは、シードを1に固定した乱数で選ぶ。
ほかは乱数を使わない。

不一致があれば AssertionError で非0終了する。図 figs/ch11_ldp.pdf もここで作る。

二項分布の裾の合格基準（実行前に固定）:
  log P / (-nI) は n とともに単調に減り、n=10000 で 1 との差が 0.01 未満。
  r = e^{nI} P は単調に減る。r sqrt(n) / C は n>=1000 で 1 との差が 0.05 未満。
"""
import math
import pathlib
import sys
from itertools import product

import numpy as np
from scipy import stats
from scipy.optimize import minimize_scalar

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
log = math.log


def close(a, b, tol, msg):
    assert abs(a - b) <= tol, f"{msg}: {a} vs {b}"


def legendre(Lam, x, lo, hi):
    r = minimize_scalar(lambda t: -(t * x - Lam(t)), bounds=(lo, hi), method="bounded",
                        options={"xatol": 1e-12})
    return -r.fun


def log_binom_tail(n, k, p):
    """log P(Bin(n,p) >= k)（対数の和）"""
    j = np.arange(k, n + 1)
    lp = stats.binom.logpmf(j, n, p)
    mx = lp.max()
    return float(mx + np.log(np.exp(lp - mx).sum()))


def I_bern(x, p):
    out = 0.0
    if x > 0:
        out += x * log(x / p)
    if x < 1:
        out += (1 - x) * log((1 - x) / (1 - p))
    return out


# ---- 表11-motive ----
vals = {}
for n, k in [(10, 7), (100, 70), (1000, 700)]:
    ex = math.exp(log_binom_tail(n, k, 0.5))
    exact_int = sum(math.comb(n, j) for j in range(k, n + 1)) / 2 ** n
    close(ex / exact_int, 1, 1e-9, "binom tail")
    cheb = 0.25 / (n * 0.2 ** 2) / 2
    clt = stats.norm.sf(0.4 * math.sqrt(n))
    vals[n] = (ex, cheb, clt)
    print("motive", n, f"{ex:.3g} {cheb:.3g} {clt:.3g}")
close(vals[10][0], 0.172, 5e-4, "m10")
close(vals[100][0], 3.93e-5, 5e-8, "m100")
close(vals[1000][0] / 8.83e-38, 1, 5e-3, "m1000")
close(vals[10][2], 0.103, 5e-4, "clt10")
close(vals[100][2] / 3.17e-5, 1, 5e-3, "clt100")
close(vals[1000][2] / 5.66e-37, 1, 5e-3, "clt1000")
close(vals[10][1], 0.3125, 1e-12, "cheb")

# ---- 表11-examples（数値のルジャンドル変換と比較） ----
p = 0.3
for x in [0.05, 0.3, 0.5, 0.9]:
    close(legendre(lambda t: log(1 - p + p * math.exp(t)), x, -40, 40), I_bern(x, p), 1e-7, "bern")
close(legendre(lambda t: log(1 - p + p * math.exp(t)), 1.0, -40, 40), -log(p), 1e-7, "bern1")
close(legendre(lambda t: log(1 - p + p * math.exp(t)), 0.0, -40, 40), -log(1 - p), 1e-7, "bern0")
lam = 1.7
for x in [0.2, 1 / lam, 2.0]:
    close(legendre(lambda t: log(lam / (lam - t)), x, -200, lam - 1e-9), lam * x - 1 - log(lam * x), 1e-6, "exp")
for x in [0.5, 2.0, 5.0]:
    close(legendre(lambda t: 2 * (math.exp(t) - 1), x, -30, 10), x * log(x / 2) - x + 2, 1e-7, "poisson")
for x in [-1.0, 1.0, 2.5]:
    close(legendre(lambda t: t + 2 * t * t, x, -30, 30), (x - 1) ** 2 / 8, 1e-9, "normal")

# ---- 3次の展開（演習 C1） ----
for h in [1e-2, 5e-3]:
    lp_ = 2.0
    exact = (lp_ + h) * math.log1p(h / lp_) - h
    close(exact, h * h / (2 * lp_) - h ** 3 / (6 * lp_ ** 2), h ** 4, "poisson expansion")
    v, k3 = p * (1 - p), p * (1 - p) * (1 - 2 * p)
    close(I_bern(p + h, p), h * h / (2 * v) - k3 * h ** 3 / (6 * v ** 3), 10 * h ** 4, "bern expansion")

# ---- 型の確率（補題）と型の最頻性を有限の場合に全数確認 ----
pv = [0.2, 0.3, 0.5]
for n in [1, 4, 9, 15]:
    total = 0.0
    for na in range(n + 1):
        for nb in range(n - na + 1):
            c = (na, nb, n - na - nb)
            coef = math.factorial(n) // math.prod(math.factorial(i) for i in c)
            prob = coef * math.prod(q ** i for q, i in zip(pv, c))
            D = sum((i / n) * log(i / n / q) for i, q in zip(c, pv) if i)
            assert (n + 1) ** -3 * math.exp(-n * D) <= prob * (1 + 1e-12)
            assert prob <= math.exp(-n * D) * (1 + 1e-12)
            total += prob
    close(total, 1, 1e-12, "types sum")
for n, r in product(range(1, 9), range(9)):
    assert math.factorial(n) / math.factorial(r) <= float(n) ** (n - r) * (1 + 1e-12), (n, r)

# ---- 系（D の最小値 = I）と演習 C3 の恒等式（さいころ） ----
a = np.arange(1, 7, dtype=float)
pd = np.full(6, 1 / 6)


def Lam_die(t):
    return float(np.log(np.sum(pd * np.exp(t * a))))


x = 4.5
I45 = legendre(Lam_die, x, -20, 20)
th = minimize_scalar(lambda t: -(t * x - Lam_die(t)), bounds=(-20, 20), method="bounded",
                     options={"xatol": 1e-12}).x
es = pd * np.exp(th * a - Lam_die(th))
close(es.sum(), 1, 1e-12, "eta star")
close(es @ a, x, 1e-5, "eta star mean")
rng = np.random.default_rng(1)
for _ in range(200):
    e = rng.dirichlet(np.ones(6))
    lhs = float(np.sum(e * np.log(e / pd)))
    rhs = float(np.sum(e * np.log(e / es))) + th * float(e @ a) - Lam_die(th)
    close(lhs, rhs, 1e-10, "C3 identity")
    if e @ a >= x:
        assert lhs >= I45 - 1e-8

# ---- 反例：パレート ----
close(3 / 2, 3 / (3 - 1), 0, "pareto mean")
close(3 / (3 - 2) - (3 / 2) ** 2, 0.75, 1e-15, "pareto var")

# ---- Lambda'(1-) = 2 の例 ----
from scipy.integrate import quad
num = quad(lambda s: s ** -2, 1, np.inf)[0]
den = quad(lambda s: s ** -3, 1, np.inf)[0]
close(num / den, 2, 1e-9, "slope 2")
slopes = []
for th_ in [0.0, 0.5, 0.9, 0.99, 0.999]:
    s2 = quad(lambda y: y ** -2 * math.exp(-(1 - th_) * y), 1, np.inf, limit=400)[0]
    s3 = quad(lambda y: y ** -3 * math.exp(-(1 - th_) * y), 1, np.inf, limit=400)[0]
    slopes.append(s2 / s3)
assert all(u < w for u, w in zip(slopes, slopes[1:])) and slopes[-1] < 2, slopes
close(slopes[-1], 2, 0.02, "slope limit")

# ---- (H1) を外した例：X_i = X_1（公平な硬貨）、x = 1 ----
close(I_bern(1.0, 0.5), log(2), 1e-15, "I(1) = log 2")
assert abs(log(0.5) / 10 ** 6) < 1e-6  # 極限は 0 で、-log 2 ではない

# ---- 演習 A ----
for t in np.linspace(-5, 5, 101):
    assert math.log(math.cosh(t)) <= t * t / 2 + 1e-12
for x in [-0.6, 0.3, 0.9]:
    close(legendre(lambda t: log(math.cosh(t)), x, -30, 30),
          (1 + x) / 2 * log(1 + x) + (1 - x) / 2 * log(1 - x), 1e-7, "A1")
close(math.exp(-4.5), 0.0111, 5e-5, "A2 bound")
close(stats.norm.sf(3), 0.00135, 5e-6, "A2 exact")
close(1 / (3 * math.sqrt(2 * math.pi)), 0.13, 5e-3, "A2 factor")
close(math.exp(-10 * (4 * log(2) - 2)), 4.4e-4, 5e-6, "A3 bound")
close(math.exp(-10 * (1 - log(2))), 0.0465, 5e-5, "A3 lower")
close(2.7183 ** 20 / 4.852e8, 1, 2e-4, "A3 e^20 (table)")
close(1024 ** 4 / 1.0995e12, 1, 1e-4, "A3 2^40")
close(4.852e8 / 1.0995e12, 4.4e-4, 5e-6, "A3 bound (table)")
close(2.7183 ** 10 / 2.203e4, 1, 3e-4, "A3 e^10 (table)")
close(1024 / 2.203e4, 0.0465, 5e-5, "A3 lower (table)")
assert stats.poisson.sf(39, 20) <= math.exp(-10 * (4 * log(2) - 2))
assert stats.poisson.cdf(10, 20) <= math.exp(-10 * (1 - log(2)))

# ---- 演習 B ----
# 解答で引いた付表の常用対数（小数第4位）と、そこから手計算で出した値の両方を照合する
T = {9: 0.9542, 8: 0.9031, 2: 0.3010, 3: 0.4771, 5: 0.6990, 7: 0.8451,
     1.6: 0.2041, 4: 0.6021, 6.8: 0.8325, 1.1: 0.0414, 1.2: 0.0792}
for k_, v_ in T.items():
    assert round(math.log10(k_), 4) == v_, (k_, v_)
L10 = 2.3026
close(I_bern(0.9, 0.8), 0.037, 5e-4, "B1")
b1 = 0.9 * (T[9] - T[8]) - 0.1 * T[2]
close(b1, 0.0159, 5e-5, "B1 (table)")
close(L10 * 0.0159, 0.037, 5e-4, "B1 (table) final")
for x in [0.1, 0.5, 0.9]:
    close(I_bern(x, 0.2) - I_bern(x, 0.8), (2 * x - 1) * log(4), 1e-12, "B1 difference")
close(I_bern(0.5, 0.3), 0.087, 5e-4, "B3 up")
close(I_bern(0.1, 0.3), 0.116, 5e-4, "B3 down")
close((2 * T[5] - T[3] - T[7]) / 2, 0.0379, 5e-5, "B3 up (table)")
close(-0.1 * T[3] + 0.9 * (T[9] - T[7]), 0.0505, 5e-5, "B3 down (table)")
close(L10 * 0.0379, 0.087, 5e-4, "B3 up (table) final")
close(L10 * 0.0505, 0.116, 5e-4, "B3 down (table) final")
c = log(1.6) / log(4)
close(c, 0.339, 5e-4, "B5 c")
close(T[1.6] / T[4], 0.339, 5e-4, "B5 c (table)")
close(I_bern(c, 0.2), I_bern(c, 0.5), 1e-12, "B5 equal")
close(I_bern(c, 0.5), 0.053, 5e-4, "B5 exponent")
close(L10 * (T[6.8] - 1) - 0.0029, -0.3886, 5e-5, "B5 log 0.678 (table)")
close(L10 * (T[1.1] + T[1.2]) + 0.0015, 0.2792, 5e-5, "B5 log 1.322 (table)")
close(log(0.678), -0.3886, 5e-5, "B5 log 0.678")
close(log(1.322), 0.2792, 6e-5, "B5 log 1.322")
close(0.339 * -0.3886 + 0.661 * 0.2792, 0.053, 5e-4, "B5 (table) final")
close(1 / (2.7183 * 1.0618), 0.35, 5e-3, "B5 factor")
close(quad(lambda t: math.exp(-math.sqrt(t)), 0, np.inf)[0], 2, 1e-6, "B2 mean")

# ---- 演習 D1：2次モーメントを数値積分で ----
for n, aa in [(5, 0.7), (20, 0.5)]:
    sd = 1 / math.sqrt(n)
    dens = lambda y: stats.norm.pdf(y, 0, sd)
    w1 = lambda y: math.exp(-n * aa * y + n * aa * aa / 2)
    upper = quad(lambda y: dens(y) * w1(y), aa, aa + 12 * sd)[0]
    lower = quad(lambda y: dens(y) * w1(y), -aa - 14 * sd, -aa)[0]
    assert upper <= math.exp(-n * aa * aa)
    close(lower / (math.exp(n * aa * aa) / 2), 1, 1e-6, "D1(2)")
    wm = lambda y: math.exp(n * aa * aa / 2) / math.cosh(n * aa * y)
    mix = 2 * quad(lambda y: dens(y) * wm(y), aa, aa + 12 * sd)[0]
    assert mix <= 4 * math.exp(-n * aa * aa)


def second_moment_itemwise(n, aa, h=0.005, half=80.0):
    """X_i ごとに a, -a を選び直す混合での2次モーメント E[1_A prod e^{a^2/2}/cosh(a X_i)]。
    1個あたりの重み付き密度を FFT で n 回畳み込む。"""
    N = int(2 * half / h)
    y = (np.arange(N) - N // 2) * h
    f = np.exp(-y * y / 2) / math.sqrt(2 * math.pi) * np.exp(aa * aa / 2) / np.cosh(aa * y)
    g = np.fft.fftshift(np.fft.irfft(np.fft.rfft(np.fft.ifftshift(f)) ** n, N)) * h ** (n - 1)
    return float(g[np.abs(y) >= n * aa - 1e-9].sum() * h)


# n=1 では2つの混合は同じ分布なので、列全体の混合の数値積分と合うはず
one = 2 * quad(lambda y: stats.norm.pdf(y) * math.exp(0.5) / math.cosh(y), 1, 14)[0]
close(second_moment_itemwise(1, 1.0), one, 3e-3, "D1(3) n=1")
item = second_moment_itemwise(10, 1.0)
print("D1(3) item-wise mixture, a=1, n=10:", item, "bound", 4 * math.exp(-10))
close(item, 3.7e-4, 5e-6, "D1(3) item-wise")
close(4 * math.exp(-10), 1.8e-4, 5e-6, "D1(3) bound")
assert item > 4 * math.exp(-10)

# D1(4)：A = {mean >= a} ∪ {mean <= -2a} を a だけで傾けると、2次モーメントは増える
prev = 0.0
for n in [10, 40, 100]:
    aa = 0.5
    sd = 1 / math.sqrt(n)
    low = quad(lambda y: math.exp(stats.norm.logpdf(y, 0, sd) - n * aa * y + n * aa * aa / 2),
               -2 * aa - 14 * sd, -2 * aa, points=[-2 * aa - sd])[0]
    close(low / (math.exp(n * aa * aa) * stats.norm.sf(aa * math.sqrt(n))), 1, 1e-6, "D1(4)")
    assert low > prev
    prev = low

# ---- 二項分布の裾（表11-binom と図） ----
p, x = 0.3, 0.5
I = I_bern(x, p)
theta = log(x * (1 - p) / (p * (1 - x)))
C = 1 / ((1 - math.exp(-theta)) * 0.5 * math.sqrt(2 * math.pi))
close(theta, log(7 / 3), 1e-12, "theta")
close(C, 1.396, 5e-4, "C")
close(I, 0.0872, 5e-5, "I")
ns = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]
rows = []
for n in ns:
    lP = log_binom_tail(n, n // 2, p)
    r = math.exp(lP + n * I)
    rows.append((n, lP / (-n * I), r, r * math.sqrt(n) / C))
    print("binom", n, f"{lP / (-n * I):.4f} {r:.4f} {r * math.sqrt(n) / C:.3f}")
assert all(rows[i][1] > rows[i + 1][1] for i in range(len(rows) - 1))
assert all(rows[i][2] > rows[i + 1][2] for i in range(len(rows) - 1))
assert abs(rows[-1][1] - 1) < 0.01
assert all(abs(row[3] - 1) < 0.05 for row in rows if row[0] >= 1000)
table = {10: (2.1741, 0.3593, 0.814), 100: (1.2299, 0.1348, 0.965),
         1000: (1.0358, 0.0440, 0.996), 10000: (1.0049, 0.0140, 1.000)}
bad = []
for n, lr, r, s in rows:
    if n in table:
        t = table[n]
        if not (abs(lr - t[0]) <= 5e-5 and abs(r - t[1]) <= 5e-5 and abs(s - t[2]) <= 5e-4):
            bad.append((n, lr, r, s))
assert not bad, f"table 11-binom mismatch: {bad}"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42})
grid = [2 * k for k in range(5, 101)] + [int(v) // 2 * 2 for v in np.geomspace(220, 10000, 60)]
lr, rr = [], []
for n in grid:
    lP = log_binom_tail(n, n // 2, p)
    lr.append(lP / (-n * I))
    rr.append(math.exp(lP + n * I))
fig, ax = plt.subplots(1, 2, figsize=(8.2, 3.0))
ax[0].semilogx(grid, lr, lw=1.8)
ax[0].axhline(1, color="gray", lw=0.8)
ax[0].set_xlabel("n")
ax[0].set_ylabel(r"$\log P\,/\,(-nI)$")
ax[1].loglog(grid, rr, lw=1.8, label=r"$r=e^{nI}P$")
ax[1].loglog(grid, [C / math.sqrt(n) for n in grid], "--", lw=1.2, label=r"$C/\sqrt{n}$")
ax[1].set_xlabel("n")
ax[1].legend(frameon=False)
fig.tight_layout()
FIGS.mkdir(exist_ok=True)
fig.savefig(FIGS / "ch11_ldp.pdf", metadata={"CreationDate": None})
print("check_ch11: all assertions passed")
