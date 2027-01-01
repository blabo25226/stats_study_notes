"""M1 第2章「一様収束と極限の交換」の本文と解答の数値・有限の反例・恒等式を assert で確かめる。

使い方: python verify/check_ch02.py   （不一致があれば AssertionError で非0終了）

乱数は使わない（図2.3は fig_ch02.py）。有限個の点や次数で成り立つことは証明の代わりにならない。
"""
from fractions import Fraction
from math import atan, comb, e, log, pi, sqrt

import numpy as np
import sympy as sp
from scipy.integrate import quad
from scipy.stats import binom

x, s, th = sp.symbols("x s theta", real=True)
n_ = sp.symbols("n", positive=True, integer=True)
X = np.linspace(0, 1, 2001)

# ---- 表2.2：上限ノルムと積分値 ----
def midpoint(fun, length, cells):
    """区間 [0, length] の中点リーマン和（有理数で厳密に計算）。跳びが分点に乗れば積分値に等しい。"""
    h = Fraction(length) / cells
    vals = [fun((j + Fraction(1, 2)) * h) for j in range(cells)]
    return max(vals), sum(vals) * h


TABLE = {  # n: (sup a_n, int a_n, sup b_n, int b_n, sup |c_n - g|, int c_n)
    1: (1, 1, 1, 1, 1, Fraction(1, 2)),
    10: (10, 1, Fraction(1, 10), 1, 1, Fraction(1, 11)),
    100: (100, 1, Fraction(1, 100), 1, 1, Fraction(1, 101)),
}
near_one = np.concatenate([X[:-1], 1 - 10.0 ** -np.arange(4, 10)])  # [0,1) の点。g = 0
for n, (sa, ia, sb, ib, sc, ic) in TABLE.items():
    a_n = lambda t, n=n: n if 0 < t < Fraction(1, n) else 0
    b_n = lambda t, n=n: Fraction(1, n) if 0 <= t <= n else 0
    assert midpoint(a_n, 1, 1000) == (sa, ia)
    assert midpoint(b_n, 100, 1000) == (sb, ib)       # n <= 100 なので [0,100] で足りる
    assert sc - 1e-6 < np.max(near_one**n) <= sc      # 上限 1 は x -> 1 で近づく値
    assert abs(quad(lambda t: t**n, 0, 1)[0] - float(ic)) < 1e-12

# ---- 反例（微分 cex:02-deriv）と例 ----
f = x / (1 + n_ * x**2)
assert sp.simplify(sp.diff(f, x) - (1 - n_ * x**2) / (1 + n_ * x**2) ** 2) == 0
for n in (1, 4, 100):
    t = np.linspace(0, 10, 200001)
    assert abs(np.max(t / (1 + n * t**2)) - 1 / (2 * sqrt(n))) < 1e-6
    assert np.max(np.abs(np.sqrt(t**2 + 1 / n) - t)) <= 1 / sqrt(n) + 1e-12
    assert abs(np.max(n * t / (1 + n**2 * t**2)) - 0.5) < 1e-4
    assert np.max(n * X * (1 - X) ** n) <= (n / (n + 1)) ** (n + 1) + 1e-12 <= 1
assert sp.diff(sp.sin(n_**2 * x) / n_, x).subs(x, 0) == n_
# e^{-1/x^2} の導関数の形（k=1,2,3）と x->0 の差分商
g = sp.exp(-1 / x**2)
for k in (1, 2, 3):
    ratio = sp.simplify(sp.diff(g, x, k) / g)
    u = sp.symbols("u")
    assert sp.together(ratio.subs(x, 1 / u)).as_numer_denom()[1].free_symbols == set()

# 微分可能だが C^1 でない一定の列 x^2 sin(1/x)（thm:02-diff の後の段落）
h_ = x**2 * sp.sin(1 / x)
assert sp.simplify(sp.diff(h_, x) - (2 * x * sp.sin(1 / x) - sp.cos(1 / x))) == 0
assert sp.limit(h_ / x, x, 0) == 0
for k in (10, 100, 1000):                              # x = 1/(k pi) での導関数は ±1 のまま
    assert abs(float(sp.diff(h_, x).subs(x, 1 / (k * sp.pi)).evalf()) + (-1) ** k) < 1e-12

# 項別微分の例 ex:02-series：sum 2^{-k} cos kx
K = np.arange(1, 60)
F_ = lambda t: np.sum(2.0**-K * np.cos(K * t))
for t in (0.0, 0.7, 2.5):
    assert abs((F_(t + 1e-5) - F_(t - 1e-5)) / 2e-5 + np.sum(K * 2.0**-K * np.sin(K * t))) < 1e-8
assert abs(np.sum(2.0**-K) - 1) < 1e-12

# ---- M判定法の反例 x^k/k ----
for N in (5, 50, 500):
    assert sum(1 / k for k in range(N + 1, 2 * N + 1)) >= 0.5

# ---- 例題 reidai:02-log：アーベル ----
M = 200000
k = np.arange(1, M + 1)
assert abs(np.sum((-1.0) ** (k + 1) / k) - log(2)) < 1 / M
assert abs(np.sum((-1.0) ** (k - 1) / (2 * k - 1)) - pi / 4) < 1 / M
assert abs(atan(1) - pi / 4) < 1e-15
# アーベルの変形の恒等式
a = [Fraction((-1) ** j, j + 1) for j in range(30)]
r = [sum(a[j:]) for j in range(31)]
z, m, top = Fraction(3, 4), 4, 25
lhs = sum(a[j] * z**j for j in range(m, top + 1))
rhs = r[m] * z**m + sum(r[j] * (z**j - z ** (j - 1)) for j in range(m + 1, top + 1)) - r[top + 1] * z**top
assert lhs == rhs

# ---- reidai:02-theta と cex:02-theta3：θ e^{-θ^2 x} と θ^3 e^{-θ^2 x} ----
for t in (0.5, -0.5, 2.0):
    assert abs(quad(lambda y: t * np.exp(-t * t * y), 0, np.inf)[0] - 1 / t) < 1e-8
    assert abs(quad(lambda y: t**3 * np.exp(-t * t * y), 0, np.inf)[0] - t) < 1e-8
    d = quad(lambda y: (3 * t**2 - 2 * t**4 * y) * np.exp(-t * t * y), 0, np.inf)[0]
    assert abs(d - 1) < 1e-8
assert sp.simplify(sp.diff(th**3 * sp.exp(-th**2 * x), th) - (3 * th**2 - 2 * th**4 * x) * sp.exp(-th**2 * x)) == 0
for y in (0.3, 1.0, 7.0):
    t = np.linspace(0, 10, 1000001)
    assert abs(np.max(t * np.exp(-t * t * y)) - 1 / sqrt(2 * e * y)) < 1e-8

# ---- ベルンシュタイン多項式 ----
def B(fun, n, pts):
    j = np.arange(n + 1)
    return binom.pmf(j[None, :], n, pts[:, None]) @ fun(j / n)


expected = {"f1": {10: 0.1165, 40: 0.0304, 160: 0.0077}, "f2": {10: 0.1230, 40: 0.0627, 160: 0.0315}}
funs = {"f1": lambda t: np.sin(np.pi * t), "f2": lambda t: np.abs(t - 0.5)}
errs = {}
for name, vals in expected.items():
    for n, v in vals.items():
        errs[name, n] = np.max(np.abs(B(funs[name], n, X) - funs[name](X)))
        assert round(float(errs[name, n]), 4) == v, (name, n, errs[name, n])
for n in (10, 40, 160):
    assert errs["f1", n] <= np.pi**2 / (8 * n)        # 命題（C^2）：x(1-x) <= 1/4、|f''| <= pi^2
    assert errs["f2", n] <= 1.5 / sqrt(n)             # 定理(b)
    assert np.max(np.abs(B(lambda t: t**2, n, X) - X**2 - X * (1 - X) / n)) < 1e-10

# 数値の節の両対数の傾き（n = 10, 20, ..., 320）
NS = [10, 20, 40, 80, 160, 320]
for name, slope_text in (("f1", -0.99), ("f2", -0.49)):
    e_ = [np.max(np.abs(B(funs[name], n, X) - funs[name](X))) for n in NS]
    assert round(float(np.polyfit(np.log(NS), np.log(e_), 1)[0]), 2) == slope_text, name

# 演習B5(2)：有限和の x -> 1 での値の下からの評価
for N in (1, 5, 50, 500):
    assert sum(1 / m for m in range(N + 1, 2 * N + 1)) >= 0.5 - 1e-12
    assert sum(log(m) / m for m in range(N + 1, 2 * N + 1)) >= log(N) / 2

# 演習B3
for m_ in range(1, 30):
    am = Fraction(comb(2 * m_, m_), 4**m_)
    bn = sum(abs(Fraction(j, 2 * m_) - Fraction(1, 2)) * Fraction(comb(2 * m_, j), 4**m_) for j in range(2 * m_ + 1))
    assert bn == am / 2
    assert am * am >= Fraction(1, 4 * m_)
    for j in range(1, 2 * m_ + 1):
        assert (j - m_) * comb(2 * m_, j) == m_ * (comb(2 * m_ - 1, j - 1) - comb(2 * m_ - 1, j))

# ---- 演習 A ----
assert abs(sum(j * 0.5**j for j in range(1, 200)) - 2) < 1e-12
assert sp.simplify(sp.diff(1 / (1 - x), x) * x - x / (1 - x) ** 2) == 0

# ---- 演習 B1 ----
for n in (2, 10, 1000):
    for alpha in (0.25, 0.75):
        xs = (2 * n + 1) ** -0.5
        t = np.linspace(0, 1, 400001)
        peak = n**alpha / sqrt(2 * n + 1) * (1 - 1 / (2 * n + 1)) ** n
        assert abs(np.max(n**alpha * t * (1 - t * t) ** n) - peak) < 1e-6 * max(1, peak)
        assert abs(quad(lambda y: n**alpha * y * (1 - y * y) ** n, 0, 1, points=[xs])[0] - n**alpha / (2 * (n + 1))) < 1e-9
assert abs((1 - 1 / (2 * 10**7 + 1)) ** (10**7) - np.exp(-0.5)) < 1e-6

# ---- 演習 C1 ----
assert sp.simplify(sp.diff(-sp.exp(-s * x) * (s * sp.sin(x) + sp.cos(x)) / (1 + s**2), x) - sp.exp(-s * x) * sp.sin(x)) == 0
for sv in (0.5, 1.0, 3.0):
    val = quad(lambda y: np.exp(-sv * y) * np.sinc(y / np.pi), 0, np.inf, limit=500)[0]
    assert abs(val - (pi / 2 - atan(sv))) < 1e-8
for sv in (0.0, 0.3, 2.0):
    for T, T2 in ((1.0, 10.0), (5.0, 50.0), (20.0, 200.0)):
        val = quad(lambda y: np.exp(-sv * y) * np.sin(y) / y, T, T2, limit=1000)[0]
        assert abs(val) <= 2 / T + 1e-9

# ---- 演習 C3 ----
for n in range(0, 200):
    c = sum(1 / sqrt((j + 1) * (n - j + 1)) for j in range(n + 1))
    assert c >= 2 * (n + 1) / (n + 2) - 1e-12 >= 1 - 1e-12

print("check_ch02: all assertions passed")
