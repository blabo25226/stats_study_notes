"""第5章「積分と収束定理」の本文と解答に出る数値・有限の反例・恒等式を assert で確かめる。

使い方: python verify/check_ch05.py   （不一致があれば AssertionError で非0終了）

乱数は使わない。有限個の点からなる測度空間は分数で厳密に、積分は SymPy か数値積分（SciPy）で調べる。
極限の主張は有限の n でしか調べられないので、収束定理の証明の代わりにはならない。
"""
from fractions import Fraction as F
from itertools import product
from math import exp, factorial, floor, inf, lgamma, log, pi, sin, sqrt

import numpy as np
import sympy as sp
from scipy import integrate, special, stats


def quad(f, a, b, pts=()):
    """区分点で分けて積分する"""
    p = [a, *pts, b]
    return sum(integrate.quad(f, l, u, limit=400, epsabs=1e-12, epsrel=1e-11)[0] for l, u in zip(p, p[1:]))


def close(a, b, tol=1e-8):
    return abs(a - b) <= tol * max(1, abs(a), abs(b))


# ---- 命題「表し方によらないこと」：4点の空間（質量 0 と inf を含む）で総当たり ----
mul = lambda a, b: F(0) if a == 0 or b == 0 else a * b
subsets = [frozenset(i for i in range(4) if m >> i & 1) for m in range(16)]
for mass in [(F(1), F(2), F(1, 2), F(3)), (F(0), inf, F(1), F(2))]:
    mu = lambda A: sum((mass[i] for i in A), F(0))
    for B in product(subsets, repeat=2):
        for b in product([F(0), F(1), F(3, 2)], repeat=2):
            phi = [sum(bj for bj, Bj in zip(b, B) if x in Bj) for x in range(4)]
            std = sum((mul(a, mu({x for x in range(4) if phi[x] == a})) for a in set(phi)), F(0))
            assert std == sum((mul(bj, mu(Bj)) for bj, Bj in zip(b, B)), F(0))
            # 点ごとの和とも一致（計数測度と密度）
            assert std == sum((mul(phi[x], mass[x]) for x in range(4)), F(0))
assert 1 * 2 + 2 * 1 == 2 + 2 == 4  # 1_[0,2]+1_[1,3]

# ---- マルコフの不等式、ファトゥの補題：3点の空間で総当たり ----
w = [F(1, 2), F(1, 3), F(1, 6)]
E3 = lambda f: sum(p * v for p, v in zip(w, f))
for f in product(range(4), repeat=3):
    for a in (1, 2, 3):
        assert sum(p for p, v in zip(w, f) if v >= a) <= E3(f) / a
    for g in product(range(4), repeat=3):  # f,g を交互にとる列：liminf は最小
        assert E3([min(u, v) for u, v in zip(f, g)]) <= min(E3(f), E3(g))

# ---- 3つの失敗様式と、その直後の例 ----
for n in range(1, 40):
    assert n * F(1, n) == 1 and F(1, n) * n == 1
    x = F(1, n) - F(1, 2 * n * (n + 1))  # [1/(n+1), 1/n) の点
    assert max(m if x < F(1, m) else 0 for m in range(1, 200)) == n
    x = n - F(1, 2)
    assert max(F(1, m) if x <= m else 0 for m in range(1, 200)) == F(1, n)
    assert n * (F(1, n) - F(1, n + 1)) == F(1, n + 1)
    y = (F(1, (n + 1) ** 2) + F(1, n ** 2)) / 2  # 幅を 1/n^2 にした例
    assert max(m if y < F(1, m * m) else 0 for m in range(1, 200)) == n
for K in (1, 2, 5, 50):
    lhs = sum(k * (F(1, k * k) - F(1, (k + 1) ** 2)) for k in range(1, K + 1))
    assert lhs == sum(F(1, k * k) for k in range(1, K + 1)) - F(K, (K + 1) ** 2)
for n in range(2, 40):  # 項別積分の反例：f_n = h_n - h_{n-1}
    a, b = F(1, n), F(1, n - 1)
    assert a * 1 - (b - a) * (n - 1) == 0 and a * 1 + (b - a) * (n - 1) == F(2, n)

# ---- 図（単調収束定理）：E_n の端点 3.658 と 5.00 ----
f_ = lambda x: 0.5 + 2.1 * exp(-(x - 3) ** 2 / 2.56)
fn_ = lambda x: (1 - 0.12 * x) * f_(x)
phi_ = lambda x: 1.7 if 1.9 < x <= 4.1 else 0.5
assert abs(fn_(3.658) - 0.75 * 1.7) < 2e-3 and abs(fn_(5.00) - 0.375) < 2e-3
for x in np.linspace(0, 6, 1201):
    assert phi_(x) <= f_(x) + 1e-12 and fn_(x) <= f_(x)
    if min(abs(x - c) for c in (1.9, 3.658, 4.1, 5.00)) > 0.01:
        assert (fn_(x) >= 0.75 * phi_(x)) == (x < 3.658 or 4.1 < x < 5.00)

# ---- 第4章の冒頭の式と、打ち切り ----
for n in (1, 3, 6):
    # f(x)=1/sqrt(x)（(0,1] の上、値は有限）：{f>=a} の長さは min(1, a^-2)。打ち切りなしの和 = 2^-n * sum_k 長さ{f>=k/2^n}
    h = 2.0 ** -n
    k = np.arange(1, 2 * 10 ** 6)
    s_free = h * np.minimum(1.0, (k * h) ** -2.0).sum()
    s_cut = h * np.minimum(1.0, (k[k <= n * 2 ** n] * h) ** -2.0).sum()
    assert s_cut <= s_free <= 2 and 2 - s_free <= h + 4e-5  # 積分は 2、誤差は幅 h 以下（和の打ち切りは n=6 で約 3.2e-5）

# ---- 優収束定理は十分条件：打ち消し合いで積分だけ収束する列 ----
for n in (2, 5, 100):
    assert n * F(1, n) - n * (F(2, n) - F(1, n)) == 0 and n * F(1, n) + n * (F(2, n) - F(1, n)) == 2 and F(2, n) <= 1

# ---- リーマン積分との関係 ----
for n in (1, 5, 20, 40):
    assert close(2 ** n * 3 ** (1 - n), 3 * (2 / 3) ** n, 1e-12)
assert close(quad(lambda u: -log(1 - u), 0, 1), 1)  # 分位関数の例
X = sp.symbols("x", positive=True)
b_ = sp.symbols("b", positive=True)
assert sp.simplify(sp.diff(-sp.cos(X) / X, X) - (sp.sin(X) / X + sp.cos(X) / X ** 2)) == 0
partial = 0
for k in range(1, 200):
    v = quad(lambda x: abs(sin(x)) / x if x else 1.0, (k - 1) * pi, k * pi)
    assert v >= 2 / (k * pi)
    partial += v
assert partial > 2 / pi * sum(1 / k for k in range(1, 200)) > 3.7
# 奇数の区間だけの和（正の部分）と偶数の区間だけの和（負の部分）の下界も増え続ける
assert sum(2 / (k * pi) for k in range(1, 10 ** 5, 2)) > 3.5 and sum(2 / (k * pi) for k in range(2, 10 ** 5, 2)) > 3.5
Si = lambda R: special.sici(R)[0]
for R in (1, pi, 10, 100, 1000):
    assert abs(Si(R) - pi / 2) <= 2 / R
assert round(Si(pi), 3) == 1.852 and round(Si(pi) - pi / 2, 3) == 0.281 and round(2 / pi, 3) == 0.637

# 図 sin x/x の後：正の部分を先取りする E_n。面積の和が n を超えるまで区間を選べ、積分は Si(2n pi)+n を超える
for n in (1, 2):
    area, j = 0.0, n
    while area <= n:
        area += Si((2 * j + 1) * pi) - Si(2 * j * pi)  # f>0 の区間 [2j pi,(2j+1) pi]
        j += 1
        assert j < 10 ** 5
    assert area > n and Si(2 * n * pi) + area > n + 1.4

# ---- 例題：極限 1, pi/2, 1/2 ----
for n in (2, 3, 10, 100):
    for x in np.linspace(0, 60, 400):
        assert (1 + x / n) ** n >= 1 + x ** 2 / 4 - 1e-9
from math import cos
v1 = [quad(lambda x: (1 + x / n) ** (-n) * cos(x / n), 0, 400, (1, 5, 20, 80)) for n in (50, 400)]
assert abs(v1[1] - 1) < 0.01 and abs(v1[1] - 1) < abs(v1[0] - 1)
v2 = quad(lambda x: np.sinc(x / 500 / pi) / (1 + x * x), 0, 2000, (1, 10, 100))
assert abs(v2 - pi / 2) < 0.01 and close(quad(lambda x: 1 / (1 + x * x / 4), 0, inf), pi)
for n in (1, 10, 100):
    assert close(quad(lambda x: n * x * exp(-n * x * x), 0, 1, (0.05, 0.3)), (1 - exp(-n)) / 2)
    assert close(n * (1 / sqrt(n)) * exp(-1), sqrt(n) * exp(-1))

# ---- 積分記号下の微分 ----
T = sp.symbols("theta", positive=True)
for k in range(6):
    assert sp.simplify(sp.integrate(X ** k * sp.exp(-T * X), (X, 0, sp.oo)) - sp.factorial(k) / T ** (k + 1)) == 0
th = sp.symbols("theta", real=True)
f1 = th ** 3 / X ** 2 * sp.exp(-th ** 2 / X)
assert sp.simplify(sp.diff(sp.exp(-th ** 2 / X), X) * th - f1) == 0
assert sp.limit(sp.diff(f1, th), th, 0) == 0 and sp.diff(th * sp.exp(-th ** 2), th).subs(th, 0) == 1
for t in (0.05, 0.5, 2.0):
    assert close(quad(lambda x: t ** 3 / x ** 2 * exp(-t * t / x) if x else 0.0, 0, 1, (t * t / 10, t * t) if t < 1 else ()), t * exp(-t * t), 1e-6)
p_u = 1 / T  # 一様分布 U(0,theta) の密度（0<x<theta）：∂p の積分とスコアの平均はどちらも -1/theta
assert sp.simplify(sp.integrate(sp.diff(p_u, T), (X, 0, T)) + 1 / T) == 0
assert sp.simplify(sp.integrate(sp.diff(sp.log(p_u), T) * p_u, (X, 0, T)) + 1 / T) == 0
for t0 in (0.1, 1.0, 3.0):  # 熱方程式の級数の優関数
    for n in range(1, 60):
        assert n * n * exp(-n * n * t0) <= 2 / t0 * exp(-n * n * t0 / 2) + 1e-300 <= 2 / t0 * exp(-n * t0 / 2) + 2e-300
for t0 in (0.3, 2.0):  # 指数分布の優関数 g1, g2
    for t in np.linspace(t0 / 2, 2 * t0, 30)[1:-1]:
        x = np.linspace(0, 60 / t0, 500)
        assert np.all(abs(1 - t * x) * np.exp(-t * x) <= (1 + 2 * t0 * x) * np.exp(-t0 * x / 2) + 1e-15)
        assert np.all(abs(t * x ** 2 - 2 * x) * np.exp(-t * x) <= (2 * x + 2 * t0 * x ** 2) * np.exp(-t0 * x / 2) + 1e-15)

# ---- 演習A ----
assert 3 * 2 + 2 * 3 + 0 == 12 and 3 + 2 + 1 == 6 and (3 + 1) + 2 * (2 + 1) + 12 == 22
assert close(quad(lambda s: 2 / (1 + s * s), 0, inf), pi)
for al in (0.3, 0.5, 0.8):
    v = quad(lambda x: x ** (-al) / (1 + x), 0, 1) + quad(lambda x: x ** (al - 1) / (1 + x), 0, 1)  # 後半は x->1/x
    assert close(v, pi / sin(pi * al), 1e-6)
for n in (1, 4, 25):
    for x in np.linspace(1e-4, 2, 500):
        assert (sqrt(n) if x < 1 / n else 0) <= (x ** -0.5 if x < 1 else 0)
for n in (10, 100):  # 例の関数の下の和・上の和（左端の2乗、右端の e^x）
    low = sum(F(i, n) ** 2 * F(1, n) for i in range(n))
    up = sum(exp((i + 1) / n) / n for i in range(n))
    assert low < F(1, 3) and up >= 1
assert F(4, 64) == F(1, 16) and F(1, 5) * 10 == 2
e1 = 2.7183  # 付表 e^{1.00}
s2 = round(e1 ** 2, 4); s4 = round(s2 ** 2, 2); s5 = round(s4 * e1, 1)
assert (s2, s4, s5, round(1 / s5, 4)) == (7.3892, 54.60, 148.4, 0.0067) and round(exp(-5), 4) == 0.0067

# ---- 演習B ----
g1 = lambda n: quad(lambda x: (1 - x / n) ** n * exp(x / 2), 0, n, (min(5, n / 2),))
g2 = lambda n: quad(lambda x: (1 + x / n) ** n * exp(-2 * x), 0, n, (min(5, n / 2),))
g3 = lambda n: quad(lambda x: exp(n * log(1 - x / n) + x) if x < n else 0.0, 0, n, (min(5, n / 2), n / 2 + 1))
assert abs(g1(400) - 2) < 0.03 and abs(g1(400) - 2) < abs(g1(40) - 2)
assert abs(g2(400) - 1) < 0.01 and g3(100) > 10 and g3(400) > 1.9 * g3(100)
z2 = pi ** 2 / 6
assert close(quad(lambda x: x / np.expm1(x) if x else 1.0, 0, 200, (1, 10)), z2)
assert close(quad(lambda x: x * exp(-x) / (1 + exp(-x)), 0, 200, (1, 10)), z2 / 2)
assert abs(sum((-1) ** (n - 1) / n ** 2 for n in range(1, 20001)) - z2 / 2) < 1e-8
for vals in product(range(5), repeat=3):  # B4(1)：分母2の値で floor の不等式
    y = [F(v, 2) for v in vals]
    S = sum(sum(p for p, u in zip(w, y) if u >= n) for n in range(1, 5))
    assert S == E3([floor(u) for u in y]) <= E3(y) <= 1 + S
tail = [1 / (n * (1 + log(n))) for n in range(1, 2001)]
assert tail[0] == 1 and all(a > b for a, b in zip(tail, tail[1:]))
u = sp.symbols("u", positive=True)
assert sp.simplify(sp.diff(sp.log(1 + sp.log(X)), X) - 1 / (X * (1 + sp.log(X)))) == 0
for k in (1, 2, 3):
    assert close(quad(lambda z: exp(k * z) * stats.norm.pdf(z), -12, 16, (0, k)), exp(k * k / 2), 1e-7)
for t in (0.2, 1.0):
    for z in np.linspace(3 / t, 3 / t + 3, 50):
        assert exp(z) >= z ** 3 / 6 and t * exp(z) - z * z / 2 >= 0
for t, c in ((1.0, 1.0), (0.5, 3.0), (2.0, 0.2)):
    v = quad(lambda x: x * t * exp(-t * x), 0, c) + c * exp(-t * c)
    assert close(v, (1 - exp(-t * c)) / t) and close(quad(lambda x: exp(-t * x), 0, c), v)
assert round(1 / e1, 4) == 0.3679 and round(1 - 0.3679, 3) == 0.632 == round(1 - exp(-1), 3)
for n in (1, 5, 50):
    assert close(quad(lambda x: (n + 1) * x ** n * x, 0, 1), (n + 1) / (n + 2))
    h = lambda x: cos(3 * x)
    assert close(quad(lambda x: (n + 1) * x ** n * h(x), 0, 1), quad(lambda s: h(s ** (1 / (n + 1))), 0, 1), 1e-7)

# ---- 演習C1：F(t)=pi/2-arctan t、(3)の評価 ----
for t in (0.3, 1.0, 4.0):
    v = quad(lambda x: exp(-t * x) * np.sinc(x / pi), 0, 120, tuple(range(3, 120, 3)))
    assert close(v, pi / 2 - np.arctan(t), 1e-7)
    assert close(quad(lambda x: exp(-t * x) * sin(x), 0, 120, tuple(range(3, 120, 3))), 1 / (1 + t * t), 1e-7)
for t in (0.0, 0.1, 1.0):
    for R, R2 in ((1, 4), (2, 9), (5, 30), (3.2, 6.1)):
        assert abs(quad(lambda x: exp(-t * x) * sin(x) / x, R, R2)) <= 2 / R

# ---- 演習C2 ----
p = T * sp.exp(-T * X)
assert sp.simplify(sp.diff(p, T) - (1 - T * X) * sp.exp(-T * X)) == 0
assert sp.simplify(sp.diff(p, T, 2) - (T * X ** 2 - 2 * X) * sp.exp(-T * X)) == 0
U, V = sp.diff(sp.log(p), T), sp.diff(sp.log(p), T, 2)
Eth = lambda g: sp.integrate(sp.expand(g) * p, (X, 0, sp.oo))
assert sp.simplify(Eth(U)) == 0 and sp.simplify(Eth(U ** 2) - 1 / T ** 2) == 0 and sp.simplify(Eth(V) + 1 / T ** 2) == 0
q1, q2 = th ** 2, 1 - th ** 2
assert sp.simplify(sp.diff(sp.log(q2), th) + 2 * th / q2) == 0
assert sp.simplify(sp.diff(sp.log(q2), th, 2) + 2 * (1 + th ** 2) / q2 ** 2) == 0
assert sp.diff(sp.log(q2), th).subs(th, 0) == 0 and sp.diff(sp.log(q2), th, 2).subs(th, 0) == -2
assert sp.diff(q1, th, 2) == 2 and sp.diff(q1, th).subs(th, 0) == 0
# theta != 0 では台が動かず、2つの表現は一致する
I1 = sum(sp.diff(sp.log(q), th) ** 2 * q for q in (q1, q2))
I2 = -sum(sp.diff(sp.log(q), th, 2) * q for q in (q1, q2))
assert sp.simplify(I1 - I2) == 0

# 台が動いても p=0 の点で 2階微分が 0 なら一致する：q(u)=630u^4(1-u)^4、p(x;theta)=q(x-theta)
q = 630 * X ** 4 * (1 - X) ** 4
assert sp.integrate(sp.expand(q), (X, 0, 1)) == 1
assert all(sp.diff(q, X, k).subs(X, e) == 0 for k in (0, 1, 2) for e in (0, 1))
assert sp.integrate(sp.cancel(sp.diff(q, X) ** 2 / q), (X, 0, 1)) == 48
assert sp.integrate(sp.cancel(-(sp.diff(q, X, 2) * q - sp.diff(q, X) ** 2) / q), (X, 0, 1)) == 48

# ---- 演習C4：スターリングの公式 ----
def hn(t, n):
    s = t / sqrt(n)
    return exp(n * np.log1p(s) - sqrt(n) * t) if s > -1 else 0.0


for n in (1, 2, 5, 30):
    v = quad(lambda t: hn(t, n), -sqrt(n), 60, (0, 2, 10))
    assert close(v, factorial(n) / (n ** (n + 0.5) * exp(-n)), 1e-7)
    for t in np.linspace(-6, 12, 300):
        g = exp(-t * t / 2) if t <= 0 else (1 + t) * exp(-t)
        assert hn(t, n) <= g + 1e-14
for t in (-2.0, -0.5, 1.0, 3.0):
    for n in (100, 10 ** 4, 10 ** 6):
        assert n > 4 * t * t and abs(log(hn(t, n)) + t * t / 2) <= 2 * abs(t) ** 3 / sqrt(n) + 1e-6
ratio = lambda n: exp(lgamma(n + 1) - (n + 0.5) * log(n) + n) / sqrt(2 * pi)
assert factorial(10) == 3628800 and round(ratio(10), 4) == 1.0084 and round(ratio(100), 4) == 1.0008

# ---- 演習C5 ----
t_, y_ = sp.symbols("t y", positive=True)
x_ = sp.symbols("x", real=True)
K = sp.exp(-x_ ** 2 / (4 * t_)) / sp.sqrt(4 * sp.pi * t_)
assert sp.simplify(sp.diff(K, x_) + x_ / (2 * t_) * K) == 0
assert sp.simplify(sp.diff(K, x_, 2) - (x_ ** 2 / (4 * t_ ** 2) - 1 / (2 * t_)) * K) == 0
assert sp.simplify(sp.diff(K, t_) - sp.diff(K, x_, 2)) == 0
Kf = lambda t, x: np.exp(-x * x / (4 * t)) / np.sqrt(4 * pi * t)
t0, R = 0.7, 1.5
c0 = exp(R * R / (8 * t0)) / sqrt(2 * pi * t0)
y = np.linspace(-15, 15, 601)
for t in np.linspace(t0 / 2, 2 * t0, 12)[1:-1]:
    for x in np.linspace(-R, R, 9):
        env = c0 * np.exp(-y * y / (16 * t0))
        assert np.all(Kf(t, x - y) <= env)
        assert np.all(abs(x - y) / (2 * t) * Kf(t, x - y) <= (abs(y) + R) / t0 * env)
        assert np.all(abs((x - y) ** 2 / (4 * t * t) - 1 / (2 * t)) * Kf(t, x - y) <= ((abs(y) + R) ** 2 / t0 ** 2 + 1 / t0) * env)
for t, x in ((0.3, 0.4), (2.0, -1.0)):
    v = quad(lambda y: float(Kf(t, x - y)), 0, 30, (1, 5))
    assert close(v, stats.norm.cdf(x / sqrt(2 * t)))

# ---- 演習D1：t 分布と標準正規分布 ----
def d(nu, cuts=(.25, .5, 1, 1.5, 2, 3, 5, 10, 40)):
    f = lambda x: abs(stats.t.pdf(x, nu) - stats.norm.pdf(x))
    return quad(f, 0, inf, cuts)  # 対称なので 2*(1/2)


table = {5: (0.0609, 0.3046), 10: (0.0311, 0.3108), 20: (0.0157, 0.3137), 50: (0.00631, 0.3154),
         100: (0.00316, 0.3159), 400: (0.000791, 0.3163)}
for nu, (a, b) in table.items():
    v = d(nu)
    assert abs(v - d(nu, (.1, .4, .74, 1.2, 1.7, 2.3, 4, 7, 20, 60))) < 1e-9  # 分割を変えても同じ
    assert float(f"{v:.3g}") == a and round(nu * v, 4) == b, (nu, v, nu * v)
a = sqrt(1 + sqrt(2))
L = 0.5 * (a ** 3 + a) * stats.norm.pdf(a)
assert round(L, 4) == 0.3165
assert close(quad(lambda x: abs(x ** 4 - 2 * x * x - 1) * stats.norm.pdf(x), 0, 12, (a, 4)) / 4, L)
ph = sp.exp(-x_ ** 2 / 2)
assert sp.simplify(sp.diff(-(x_ ** 3 + x_) * ph, x_) - (x_ ** 4 - 2 * x_ ** 2 - 1) * ph) == 0
for nu in (1000, 4000):  # 展開の1次の係数
    for x in (0.0, 1.0, 2.0):
        r = nu * (stats.t.pdf(x, nu) / stats.norm.pdf(x) - 1)
        assert abs(r - (x ** 4 - 2 * x * x - 1) / 4) < 20 / nu
for nu in (2, 3, 10, 100):
    for x in np.linspace(-30, 30, 200):
        assert (1 + x * x / nu) ** (-(nu + 1) / 2) <= 1 / (1 + x * x / 2) + 1e-15

print("check_ch05: すべて一致")
