"""PR2 第4章「確率変数の収束」の本文と解答に出る数値・有限の反例・恒等式を assert で確かめる。

使い方: python verify/check_ch04.py   （不一致があれば AssertionError で非0終了）

乱数は使わない（乱数の実験は sim_ch04.py）。極限の主張は、式の極限（SymPy）か、大きい n での正確な値で調べる。
特別な場合しか調べていないので、証明の代わりにはならない。
"""
from fractions import Fraction as F
from math import ceil, comb, erf, exp, floor, gamma, lgamma, log, pi, sqrt

import numpy as np
import sympy as sp
from scipy import integrate, stats

import sim_ch04 as sim


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1, abs(b))


Phi = stats.norm.cdf
x, y, t, n, lam, mu, sg, p, C, B, h = sp.symbols("x y t n lambda mu sigma p C B h", positive=True)
R = sp.Rational

# ---- 4.2 定義と例 ----
Fn = lambda a: (lambda v: 1 if v >= a else 0)          # 定数 a の分布関数
assert [Fn(1 / k)(0) for k in (1, 5, 100)] == [0, 0, 0] and Fn(0)(0) == 1
assert all(Fn(1 / 1000)(v) == Fn(0)(v) for v in (-0.5, -0.01, 0.01, 0.5))
for m in (5, 40):                                       # 一様分布の近似：差は 1/m 以下、分位点は ceil(mu)/m
    g = [F(j, 997) for j in range(1, 997)]
    assert max(abs(F(floor(m * v), m) - v) for v in g) <= F(1, m)
    assert max(abs(F(ceil(m * v), m) - v) for v in g) <= F(1, m)
    for u in g[::50]:
        assert F(ceil(m * u), m) == min(F(k, m) for k in range(1, m + 1) if F(k, m) >= u)
assert sp.limit((1 - x / n) ** n, n, sp.oo) == sp.exp(-x)
assert close(Phi(1.7 / sqrt(1e12)), 0.5, 1e-5)

# 補題：挟みうちの不等式を有限の同時分布で確かめる
rng_grid = [(i, j) for i in range(-3, 4) for j in range(-3, 4)]
wt = {ij: F(1 + (ij[0] * 5 + ij[1] * 3) % 7, 1) for ij in rng_grid}
tot = sum(wt.values())
P = lambda ev: sum(w for ij, w in wt.items() if ev(*ij)) / tot
for a in range(-3, 4):
    for e in (1, 2, 3):
        gap = P(lambda i, j: abs(i - j) > e)
        assert P(lambda i, j: j <= a - e) - gap <= P(lambda i, j: i <= a) <= P(lambda i, j: j <= a + e) + gap

# ---- 4.3 反例 ----
for q in (2, 3):
    for r in (1, 1.5):
        N = 10 ** 6
        assert close(N ** (r / q) / N, N ** (r / q - 1)) and close(N ** (q / q) / N, 1.0)
assert [k ** 1 * F(1, k) for k in (2, 10)] == [1, 1] and 10 ** 2 * F(1, 10) == 10   # E[X_n^p]=n^{p-1}
assert close(2 * (1 - Phi(0.25)), 1 - (Phi(0.25) - Phi(-0.25)))

# ---- 4.4 スコロホッド：標準化した二項分布の分位点が正規分布の分位点に近づく ----
for u in (0.1, 0.37, 0.5, 0.8, 0.95):
    d = [abs((stats.binom.ppf(u, k, 0.5) - k / 2) / (sqrt(k) / 2) - stats.norm.ppf(u)) for k in (100, 10 ** 4, 10 ** 6)]
    assert d[2] < 0.003 and d[2] <= d[0] + 1e-12
# 図の値：u=0.8 でのロジスティック型の曲線の切り口、二項分布 Bin(4,1/2) の分布関数
assert abs(log(0.8 / 0.2) / 1.7 - 0.815) < 1e-3
assert [sum(comb(4, i) for i in range(k + 1)) / 16 for k in range(5)] == [0.0625, 0.3125, 0.6875, 0.9375, 1]

# ---- 4.6 t 分布 ----
assert abs(stats.t.ppf(0.975, 10 ** 6) - 1.96) < 1e-3
for k in (5, 50):
    assert close(stats.chi2.mean(k), k) and close(stats.chi2.var(k), 2 * k)
    assert 1 - stats.chi2.cdf(1.5 * k, k) + stats.chi2.cdf(0.5 * k, k) <= 2 / (k * 0.25)

# 分位点の収束（定理4.10）：上側 2.5% 点と 10% 点
for u in (0.9, 0.975):
    d = [abs(stats.t.ppf(u, k) - stats.norm.ppf(u)) for k in (10, 100, 1000)]
    assert d[0] > d[1] > d[2] and d[2] < 3e-3

# ---- 4.7 デルタ法 ----
g = 1 / x
assert sp.simplify(sp.diff(g, x).subs(x, 1 / lam) ** 2 / lam ** 2 - lam ** 2) == 0
for k in (10 ** 4, 10 ** 6):                            # P(sqrt n (1/Xbar-1)<=v)、指数分布 λ=1、nXbar~Ga(n,1)
    for v in (-1.0, 0.5, 1.3):
        exact = 1 - stats.gamma.cdf(k / (1 + v / sqrt(k)), k)
        assert abs(exact - Phi(v)) < 1.5 / sqrt(k)
v_ = p * (1 - p)
assert sp.factor(sp.diff(v_, p)) == 1 - 2 * p and sp.diff(v_, p, 2) == -2
q_ = sp.symbols("q")
assert sp.expand(q_ * (1 - q_) - R(1, 4) + (q_ - R(1, 2)) ** 2) == 0
se = 0.2 * sqrt(0.24 / 100)
assert abs(sqrt(0.24 / 100) - 0.04899) < 1e-5 and abs(se - 0.00980) < 1e-5 and abs(1.96 * se - 0.0192) < 5e-5
assert abs(0.24 - 0.0192 - 0.2208) < 1e-12 and 0.24 + 0.0192 > 0.25
assert abs(2 * 0.0228 - 0.0456) < 1e-12 and abs(1 - Phi(2) - 0.0228) < 1e-4
tail = 2 * stats.binom.cdf(40, 100, 0.5)
assert abs(tail - 0.0569) < 1e-4 and round(tail, 3) == 0.057
assert abs(1.96 * 0.04899 - 0.0960) < 5e-5              # p の区間 (0.304, 0.496) を v で写す
assert F(304, 1000) * F(696, 1000) == F(211584, 10 ** 6) and F(496, 1000) * F(504, 1000) == F(249984, 10 ** 6)
# 2次のデルタ法の反例：|x|^{3/2} の割合
assert close(100 * abs(0.7 / 10) ** 1.5, 100 ** 0.25 * 0.7 ** 1.5)
# 2次の展開の誤差 h(t) -> 0（g=cos、θ=0）
assert abs((np.cos(1e-3) - 1) / 1e-6 + 0.5) < 1e-6

# ---- 4.8 モーメント ----
assert close(integrate.quad(lambda z: abs(z) * stats.norm.pdf(z), -12, 12)[0], sqrt(2 / pi), 1e-8)
for k in (10 ** 3, 10 ** 5):                            # 指数分布（μ=σ=1）：E|Xbar-1|=2 n^n e^{-n}/n!
    val = sqrt(k) * 2 * exp(k * log(k) - k - lgamma(k + 1))
    assert abs(val - sqrt(2 / pi)) < 0.2 / k
assert close(sqrt(4) * integrate.quad(lambda s: abs(s / 4 - 1) * stats.gamma.pdf(s, 4), 0, 80)[0],
             sqrt(4) * 2 * 4 ** 4 * exp(-4) / gamma(5), 1e-6)
assert 2 * 7 * F(1, 14) == 1                            # ±n を確率 1/(2n) ずつ：E|X_n|=1

# 漸近分散の段落：liminf での等号だけなら一様可積分性は要らない
# σ=1、T_n = 標本平均（n 奇数）、標本平均 + n 1_{A_n}（n 偶数、A_n は独立で確率 1/n^2）。n E[(T_n-μ)^2] = 1, 1+n
nmse = [1 if k % 2 else k * (F(1, k) + F(k * k, k * k)) for k in range(1, 13)]
assert nmse[:6] == [1, 3, 1, 5, 1, 7] and min(nmse) == 1 and nmse[-1] == 13
# log 0 を 0 とおいたポアソン標本平均の対数：E|log Xbar| <= log n + λ（有限）
k, l_ = 10, 1.0
elog = sum(stats.poisson.pmf(j, k * l_) * abs(log(j / k)) for j in range(1, 200))
assert elog <= log(k) + l_ and abs(elog - 0.265) < 1e-3

# ---- 演習 A ----
for k in (10 ** 5, 10 ** 6):
    for v in (0.3, 1.0, 2.5):
        assert abs((1 - 1.7 / k) ** floor(k * v) - exp(-1.7 * v)) < 10 / k
assert sp.simplify((sp.diff(sp.sqrt(x), x).subs(x, lam)) ** 2 * lam) == R(1, 4)
assert sp.simplify((2 * lam) ** 2 * lam) == 4 * lam ** 3
lo, hi = 2 - 0.098, 2 + 0.098
assert close(1.96 / 20, 0.098) and abs(lo ** 2 - 3.618) < 5e-4 and abs(hi ** 2 - 4.402) < 5e-4

# ---- 演習 B1 ----
for v in (-1.0, 0.0, 2.0):
    k = 10 ** 6
    assert abs((1 - exp(-v) / k) ** k - exp(-exp(-v))) < 1e-5
    assert close(1 - exp(-exp(log(1.4))), 1 - exp(-1.4))
# (4) は収束が遅い（1/log n）。n=10^60 で P((log n) log(M_n/log n)<=v) を極限と比べる
for v in (-0.5, 0.5, 1.5):
    errs = []
    for L in (60 * log(10), 600 * log(10)):
        m_ = L * exp(v / L)
        errs.append(abs(exp(-exp(-(m_ - L))) - exp(-exp(-v))))
    assert errs[1] < errs[0] < 0.01

# ---- 演習 B2 ----
qf = lambda u, pr: 0 if u <= 1 - pr else 1
pr = F(2, 5)
seq = [qf(1 - pr, pr - F((-1) ** k, k)) for k in range(3, 13)]
assert seq == [1, 0] * 5 and qf(1 - pr, pr) == 0
for u in (F(1, 2), F(7, 10)):
    assert all(qf(u, pr - F((-1) ** k, k)) == qf(u, pr) for k in range(20, 60))
assert close(integrate.quad(lambda u: -log(1 - u), 0, 1)[0], 1.0, 1e-8)

# ---- 演習 B3 ----
assert sp.simplify(sp.integrate(B * t ** 2 / 2, (t, -h, h)) / (2 * h) - B * h ** 2 / 6) == 0
f, F_ = stats.norm.pdf, stats.norm.cdf                  # 正規密度：C=f(0)、B=sup|f''|=f(0)
Cc = Bb = f(0)
for pt in (0.0, 0.7, 2.0):
    for hh in (0.5, 0.1):
        pn = F_(pt + hh) - F_(pt - hh)
        assert abs(pn / (2 * hh) - f(pt)) <= Bb * hh ** 2 / 6 + 1e-15
        assert pn * (1 - pn) / (4 * 100 * hh ** 2) <= Cc / (2 * 100 * hh)
zz = np.linspace(-8, 8, 100001)
assert np.max(np.abs((zz ** 2 - 1) * f(zz))) <= Bb + 1e-12
assert R(-2, 5) == -2 * R(1, 5) == -R(1, 2) * (1 - R(1, 5))

# (4) の剰余 ρ(t) -> 0（f(x)=0.4）
rho = lambda s_: (log(0.4 + s_) - log(0.4)) / s_ - 1 / 0.4
assert abs(rho(1e-5)) < 1e-4 and abs(rho(-1e-5)) < 1e-4

# ---- 演習 B4(3)：正規標本で母分散が等しければ、統計量は自由度 2n-2 の t 分布に従う ----
d = [max(abs(stats.t.cdf(v, 2 * k - 2) - Phi(v)) for v in (-2, -0.5, 1, 1.96)) for k in (5, 50, 500)]
assert d[0] > d[1] > d[2] and d[2] < 1e-3

# ---- 演習 B5 ----
for k in (10, 1000):
    assert close(sqrt(k ** 3 / k ** 2), sqrt(k)) and F(k, k * k) == F(1, k)

# ---- 演習 B6 ----
assert abs(1 - stats.norm.cdf(3.0) - 0.0013) < 1e-4 and close(1 - 2 * 0.0013, 0.9974)
assert 2 * stats.norm.cdf(3.92) - 1 > 0.9974
# 正確な確率：正規標本で σ を既知とみなした場合
m0 = 1.0
for k, target, tol in ((10 ** 6, 0.95, 2e-3),):
    c = 2 * 1.96 / sqrt(k)
    # X^2 - c|X| <= m0^2 <= X^2 + c|X|（X~N(m0,1/k)、X>0）
    a_ = (-c + sqrt(c * c + 4 * m0 ** 2)) / 2
    b_ = (c + sqrt(c * c + 4 * m0 ** 2)) / 2
    assert abs(Phi((b_ - m0) * sqrt(k)) - Phi((a_ - m0) * sqrt(k)) - target) < tol
# μ=0：区間が 0 を含む条件は |Xbar| <= 2z S/√n。σ 既知の正規標本なら、どの n でも 2Φ(2z)-1 で、0.95 と違う
p0 = 2 * Phi(3.92) - 1
assert abs(p0 - 0.99991) < 5e-6 and p0 - 0.95 > 0.049
for v in (0.0, 0.1, -0.39, 0.391, -0.393, 0.5):         # n=100、S=1 で条件の言いかえを確かめる
    w = 2 * 1.96 * abs(v) / 10
    assert (v ** 2 - w <= 0 <= v ** 2 + w) == (10 * abs(v) <= 2 * 1.96)
cov = [2 * stats.t.cdf(3.92, k - 1) - 1 for k in (10, 100, 10 ** 4)]   # S_n を使うと t 分布（自由度 n-1）
assert cov[0] < cov[1] < cov[2] < p0 and p0 - cov[2] < 1e-5

# ---- 演習 C1 ----
grid = np.linspace(-9, 9, 4001)
sup_t = [np.max(np.abs(stats.t.cdf(grid, k) - Phi(grid))) for k in (5, 50, 500)]
assert sup_t[0] > sup_t[1] > sup_t[2] and sup_t[2] < 1e-3
assert Fn(-1 / 7)(-1 / 7) - Fn(0)(-1 / 7) == 1
# (1) の評価：sup <= max_j + 1/m を t(3) と m=10 で
xs = stats.norm.ppf(np.arange(1, 10) / 10)
assert np.max(np.abs(stats.t.cdf(grid, 3) - Phi(grid))) <= np.max(np.abs(stats.t.cdf(xs, 3) - Phi(xs))) + 0.1

# (4) t(k) に従う T_n：p 値 1-Φ(T_n) の分布関数が u に、P(T_n>c+1/n) が 1-Φ(c) に近づく
for u in (0.05, 0.3, 0.8):
    d = [abs(1 - stats.t.cdf(stats.norm.ppf(1 - u), k) - u) for k in (5, 50, 500)]
    assert d[0] > d[1] > d[2] and d[2] < 1e-3
assert abs(1 - stats.t.cdf(1.645 + 1e-6, 10 ** 6) - (1 - Phi(1.645))) < 1e-5

# ---- 演習 C2：分位点から尺度と位置を復元する ----
a0, b0 = 2.5, -1.0
qn = lambda u, k: stats.t.ppf(u, k)                    # X_n~t(k) -> N(0,1)、a_n=a0+1/k、b_n=b0-1/k
for k in (10 ** 3, 10 ** 5):
    rn = lambda u: (a0 + 1 / k) * qn(u, k) + b0 - 1 / k
    a_hat = (rn(0.9) - rn(0.2)) / (stats.norm.ppf(0.9) - stats.norm.ppf(0.2))
    b_hat = rn(0.2) - a_hat * stats.norm.ppf(0.2)
    assert abs(a_hat - a0) < 10 / k and abs(b_hat - b0) < 10 / k

# ---- 演習 C3 ----
s = sp.symbols("s", positive=True)                      # s=1/n
lim = sp.limit((sp.exp(lam * (sp.exp(-s) - 1) / s) - sp.exp(-lam)) / s, s, 0)
assert sp.simplify(lim - lam * sp.exp(-lam) / 2) == 0
pois = sum(exp(-2.0) * 2.0 ** k / gamma(k + 1) * exp(-k / 3) for k in range(60))
assert close(pois, exp(2 * (exp(-1 / 3) - 1)))
gl = 1 - x + x ** 2 / 2
assert [sp.diff(gl, x, k).subs(x, 0) for k in range(3)] == [sp.diff(sp.exp(-x), x, k).subs(x, 0) for k in range(3)]
assert sp.integrate(1 / x, (x, 0, 1)) == sp.oo
assert sp.simplify(sp.diff(1 / x, x).subs(x, mu) ** 2 - 1 / mu ** 4) == 0
assert sp.simplify(sp.diff(sp.exp(x ** 4), x).subs(x, mu) - 4 * mu ** 3 * sp.exp(mu ** 4)) == 0
assert sp.limit(x ** 4 - n * (x - mu) ** 2 / 2, x, sp.oo) == sp.oo

# ---- 図（右）の値：同じ u の平均の差は約 0.5/sqrt(n)、独立なら 2/sqrt(pi) に近い ----
e = [sim.exact_gap(k) for k in (10, 100, 1000)]
assert abs(e[2][0] - 2 / sqrt(pi)) < 1e-4 and abs(e[2][1] * sqrt(1000) - 0.5) < 1e-3
uu = (np.arange(10 ** 6) + 0.5) / 10 ** 6
assert abs(np.mean(np.abs((stats.binom.ppf(uu, 10, 0.5) - 5) / (sqrt(10) / 2) - stats.norm.ppf(uu))) - e[0][1]) < 1e-5

print("check_ch04: ok")
