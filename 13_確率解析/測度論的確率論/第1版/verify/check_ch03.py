"""PR2 第3章「条件付き期待値」の本文と解答に出る数値・有限の反例・恒等式を assert で確かめる。

使い方: python verify/check_ch03.py   （不一致があれば AssertionError で非0終了）

乱数は使わない（乱数の実験は sim_ch03.py）。有限の確率空間は分数で厳密に、積分は SymPy か数値積分で調べる。
一般の主張は特別な場合しか調べていないので、証明の代わりにはならない。
"""
from fractions import Fraction as F
from itertools import product
from math import comb, cos, e, erf, exp, factorial, gamma, log, pi, sin, sqrt, tanh

import numpy as np
import sympy as sp
from scipy import integrate

import sim_ch03 as sim

H = F(1, 2)


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1, abs(b))


def ce(P, X, key):
    """有限空間での E[X|key]（key の値による分割）。P: 点->確率、X, key: 点->値"""
    m, s = {}, {}
    for w, p in P.items():
        k = key(w)
        m[k] = m.get(k, 0) + p
        s[k] = s.get(k, 0) + p * X(w)
    return {w: s[key(w)] / m[key(w)] for w in P}


def E(P, X):
    return sum(p * X(w) for w, p in P.items())


# ---- 3.1 さいころ、図の区間平均 ----
die = {w: F(1, 6) for w in range(1, 7)}
W = ce(die, lambda w: w, lambda w: w % 2)
assert W[1] == 3 and W[2] == 4 and sum(die[w] * W[w] for w in (1, 3, 5)) == F(3, 2)
x, y, t, h, r, d = sp.symbols("x y t h r d", positive=True)
R = sp.Rational
avg = lambda a, b: sp.integrate(4 * x ** 2, (x, a, b)) / (b - a)
assert [avg(R(j, 4), R(j + 1, 4)) for j in range(4)] == [R(1, 12), R(7, 12), R(19, 12), R(37, 12)]
assert [avg(0, R(1, 2)), avg(R(1, 2), 1)] == [R(1, 3), R(7, 3)]
assert abs(4 * 0.62915 ** 2 - 19 / 12) < 1e-4

# ---- 反例：塔性 ----
three = {w: F(1, 3) for w in (1, 2, 3)}
G, Hh = (lambda w: w == 1), (lambda w: w == 3)
XG = ce(three, lambda w: int(w == 1), G)
XH = ce(three, lambda w: int(w == 1), Hh)
assert XG == {1: 1, 2: 0, 3: 0} and XH == {1: H, 2: H, 3: 0}
assert ce(three, XG.get, Hh) == {1: H, 2: H, 3: 0} and ce(three, XH.get, G) == {1: H, 2: F(1, 4), 3: F(1, 4)}

# ---- 反例：取り出し ----
assert sp.integrate(2 * r ** -3, (r, 1, sp.oo)) == 1 and sp.integrate(r * 2 * r ** -3, (r, 1, sp.oo)) == 2
assert sp.integrate(r ** 2 * 2 * r ** -3, (r, 1, sp.oo)) == sp.oo

# ---- イェンセンの凹の例、L^p の p<1 ----
assert sqrt((1 + 9) / 2) > (1 + 3) / 2 and 0.5 < 1 / sqrt(2)

# ---- 凸関数を有理点の支持直線の上限で表す（数値） ----
qs = np.arange(-300, 301) / 100
for phi, slope in ((lambda u: u ** 2, lambda q: 2 * q), (np.exp, np.exp), (np.abs, lambda q: np.where(q >= 0, 1.0, -1.0))):
    for s in (0.123, -1.777, 1.005):
        val = np.max(phi(qs) + slope(qs) * (s - qs))
        assert val <= phi(s) + 1e-12 and phi(s) - val < 1e-3

# ---- 独立性補題の例：(S+xi)^2 の条件付き平均 ----
walk = {w: F(1, 16) for w in product((-1, 1), repeat=4)}
c1 = ce(walk, lambda w: sum(w) ** 2, lambda w: w[:3])
assert all(c1[w] == sum(w[:3]) ** 2 + 1 for w in walk)

# ---- 例題3.1：個数がランダムな和（有限の例で厳密に） ----
Nlaw = {0: F(1, 4), 1: F(1, 4), 2: F(1, 3), 3: F(1, 6)}
B = {1: F(1, 2), 2: F(1, 3), 5: F(1, 6)}
mu = sum(b * p for b, p in B.items())
s2 = sum(b * b * p for b, p in B.items()) - mu ** 2
sp3 = {(n,) + bs: Nlaw[n] * B[bs[0]] * B[bs[1]] * B[bs[2]] for n in Nlaw for bs in product(B, repeat=3)}
S = lambda w: sum(w[1:1 + w[0]])
m1, m2 = ce(sp3, S, lambda w: w[0]), ce(sp3, lambda w: S(w) ** 2, lambda w: w[0])
assert all(m1[w] == mu * w[0] and m2[w] - m1[w] ** 2 == s2 * w[0] for w in sp3)
EN = sum(n * p for n, p in Nlaw.items())
VN = sum(n * n * p for n, p in Nlaw.items()) - EN ** 2
VS = E(sp3, lambda w: S(w) ** 2) - E(sp3, S) ** 2
assert E(sp3, S) == mu * EN and VS == s2 * EN + mu ** 2 * VN

# (3) N がポアソン分布のときのファノ因子：S の分布を畳み込みで作り、平均と分散を直接計算する
def fano_poisson_sum(nu, law, nmax=40):
    step = np.zeros(max(law) + 1)
    for b_, p_ in law.items():
        step[b_] = float(p_)
    pmf, cur = np.zeros(max(law) * nmax + 1), np.array([1.0])
    for n in range(nmax + 1):
        pmf[:cur.size] += exp(-nu) * nu ** n / factorial(n) * cur
        cur = np.convolve(cur, step)
    k_ = np.arange(pmf.size)
    mean_ = (k_ * pmf).sum()
    return ((k_ - mean_) ** 2 * pmf).sum() / mean_


EB1, EB2 = float(mu), float(s2 + mu ** 2)
for nu in (0.6, 3.0):
    assert close(fano_poisson_sum(nu, B), EB2 / EB1) and close(fano_poisson_sum(nu, {1: 1}), 1)


# 分解と釣り合った定常状態（バーストの率 k、1分子の分解の率 1）：マスター方程式を打ち切って解く
def fano_stationary(k, law, nmax=120):
    Q = np.zeros((nmax + 1, nmax + 1))
    for n in range(nmax + 1):
        moves = [(min(n + b_, nmax), k * float(p_)) for b_, p_ in law.items()] + ([(n - 1, float(n))] if n else [])
        for to, rate in moves:
            Q[to, n] += rate
            Q[n, n] -= rate
    A0 = np.vstack([Q, np.ones(nmax + 1)])
    pmf = np.linalg.lstsq(A0, np.append(np.zeros(nmax + 1), 1.0), rcond=None)[0]
    k_ = np.arange(nmax + 1)
    mean_ = k_ @ pmf
    return (k_ - mean_) ** 2 @ pmf / mean_


assert close(fano_stationary(2.0, B), 1 + (EB2 - EB1) / (2 * EB1), 1e-7) and close(fano_stationary(2.0, {1: 1}), 1, 1e-7)

# ---- 収束定理の仮定を外す列：X_n=±n 1_{(0,1/n)} の平均は ±1 ----
assert all(n * F(1, n) == 1 for n in range(1, 50))

# ---- 例：密度 e^{-y}, 0<x<y ----
fx = sp.integrate(sp.exp(-y), (y, x, sp.oo))
assert sp.simplify(sp.integrate(y * sp.exp(-y), (y, x, sp.oo)) / fx - (x + 1)) == 0
assert sp.simplify(sp.integrate(x * sp.exp(-y), (x, 0, y)) / (y * sp.exp(-y)) - y / 2) == 0

# ---- 例題3.2：ボレル・コルモゴロフ ----
a = 1 / (1 + h)
PB = 1 - (1 - h) / 2 - sp.integrate(1 - (1 + h) * x, (x, 0, a))
EB = R(1, 2) - (1 - h) / 3 - sp.integrate(x * (1 - (1 + h) * x), (x, 0, a))
assert sp.simplify(PB - h * (2 + h) / (2 * (1 + h))) == 0
assert sp.simplify(EB - h * (4 + 5 * h + 2 * h ** 2) / (6 * (1 + h) ** 2)) == 0
ratio = (4 + 5 * h + 2 * h ** 2) / (3 * (1 + h) * (2 + h))
assert sp.simplify(EB / PB - ratio) == 0 and sp.limit(ratio, h, 0) == R(2, 3)
for hv in (0.05, 0.3, 0.9):  # 切り口から直接
    sec = lambda u: min(1, (1 + hv) * u) - (1 - hv) * u
    p = integrate.quad(sec, 0, 1, points=[1 / (1 + hv)])[0]
    q = integrate.quad(lambda u: u * sec(u), 0, 1, points=[1 / (1 + hv)])[0]
    assert close(q / p, float(ratio.subs(h, hv)))
    band = lambda u: min(1, u + hv) - max(0, u - hv)
    pts = sorted({hv, 1 - hv})
    p = integrate.quad(band, 0, 1, points=pts)[0]
    assert close(p, 2 * hv - hv ** 2) and close(integrate.quad(lambda u: u * band(u), 0, 1, points=pts)[0] / p, 0.5)
# E[X|D=d]、E[X|R=r]
for dv in (-0.7, -0.1, 0, 0.4):
    lo, hi = max(0, -dv), min(1, 1 - dv)
    assert close((lo + hi) / 2, (1 - dv) / 2)
for rv in (0.3, 1, 2.5):
    b = min(1, 1 / rv)
    assert close((b ** 3 / 3) / (b ** 2 / 2), 2 / 3 * min(1, 1 / rv))
# 同じ2つを、(X,D) と (X,R) の同時密度を x について格子の上で積分した値と比べる
xs = (np.arange(1_000_000) + 0.5) / 1_000_000
for dv in (-0.7, -0.1, 0.0, 0.4):
    fj = ((xs + dv > 0) & (xs + dv < 1)).astype(float)
    assert abs((xs * fj).sum() / fj.sum() - (1 - dv) / 2) < 1e-5
for rv in (0.3, 1.0, 2.5):
    fj = xs * ((rv * xs > 0) & (rv * xs < 1))
    assert abs((xs * fj).sum() / fj.sum() - 2 / 3 * min(1, 1 / rv)) < 1e-5
# (4) A_h、B_h の下での X の密度（切り口の長さ/確率）は、x を止めて h->0 とすると 1 と 2x に近づく
for u in (0.05, 0.4, 0.97):
    for hv in (1e-2, 1e-3, 1e-4):
        cutA = min(1, u + hv) - max(0, u - hv)
        cutB = min(1, (1 + hv) * u) - (1 - hv) * u
        assert abs(cutA / (2 * hv - hv ** 2) - 1) < 2 * hv
        assert abs(cutB / (hv * (2 + hv) / (2 * (1 + hv))) - 2 * u) < 2 * hv
# 塔性での検算：E[E[X|D]]=E[E[X|R]]=1/2（D の密度 1-|d|、R の密度 min(1,1/r)^2/2）
assert close(integrate.quad(lambda v: (1 - v) / 2 * (1 - abs(v)), -1, 1, points=[0])[0], 0.5)
fr = lambda v: min(1, 1 / v) ** 2 / 2
assert close(integrate.quad(fr, 0, 1)[0] + integrate.quad(fr, 1, np.inf)[0], 1)
gr = lambda v: 2 / 3 * min(1, 1 / v) * fr(v)
assert close(integrate.quad(gr, 0, 1)[0] + integrate.quad(gr, 1, np.inf)[0], 0.5)

# ---- 区間平均による予測の誤差の式 ----
for m in (3, 4, 8, 16, 64):
    bm = sim.bin_mean(m)
    ex = [m * integrate.quad(lambda u: sin(2 * pi * u), j / m, (j + 1) / m)[0] for j in range(m)]
    assert np.allclose(bm, ex)
    assert close(0.25 + 0.5 - np.mean(bm ** 2), float(sim.mse_bin(m)))
    assert close(sum(sin((2 * j + 1) * pi / m) ** 2 for j in range(m)), m / 2)
cov = integrate.quad(lambda u: (u - 0.5) * sin(2 * pi * u), 0, 1)[0]
assert close(cov, -1 / (2 * pi)) and close(cov ** 2 * 12, 3 / pi ** 2) and close(cov * 12, -6 / pi)
assert close(sim.MSE_LIN, 0.25 + 0.5 - 3 / pi ** 2)

# ---- 演習A1 ----
Xq = lambda w: w * w
gg, hk, kk = (lambda w: (w + 1) // 2), (lambda w: w <= 4), (lambda w: w % 2)
g1, h1, k1 = ce(die, Xq, gg), ce(die, Xq, hk), ce(die, Xq, kk)
assert list(g1.values()) == [F(5, 2)] * 2 + [F(25, 2)] * 2 + [F(61, 2)] * 2
assert list(h1.values()) == [F(15, 2)] * 4 + [F(61, 2)] * 2
assert ce(die, g1.get, hk) == h1 and set(ce(die, g1.get, kk).values()) == {F(91, 6)} == {E(die, Xq)}
assert k1[1] == F(35, 3) and k1[2] == F(56, 3)
e1, e2 = E(die, lambda w: (Xq(w) - g1[w]) ** 2), E(die, lambda w: (Xq(w) - h1[w]) ** 2)
assert (e1, e2) == (F(179, 12), F(379, 12)) and e2 - e1 == E(die, lambda w: (g1[w] - h1[w]) ** 2) == F(50, 3)

# ---- 演習A2 ----
assert sp.integrate(x, (x, 0, R(1, 3))) == R(1, 18) == R(1, 6) / 3
assert sp.integrate(x, (x, R(1, 3), 1)) == R(4, 9) == R(2, 3) * R(2, 3)

# ---- 演習A3 ----
f = 8 * x * y
fX, fY = sp.integrate(f, (y, 0, x)), sp.integrate(f, (x, y, 1))
assert sp.expand(fX - 4 * x ** 3) == 0 and sp.expand(fY - 4 * y * (1 - y ** 2)) == 0
assert sp.simplify(sp.integrate(y * f, (y, 0, x)) / fX - 2 * x / 3) == 0
assert sp.simplify(sp.integrate(x * f, (x, y, 1)) / fY - 2 * (1 + y + y ** 2) / (3 * (1 + y))) == 0
assert sp.simplify(sp.integrate(y ** 2 * f, (y, 0, x)) / fX - x ** 2 / 2) == 0
EX, EX2 = sp.integrate(x * fX, (x, 0, 1)), sp.integrate(x ** 2 * fX, (x, 0, 1))
EY, EY2 = sp.integrate(y * fY, (y, 0, 1)), sp.integrate(y ** 2 * fY, (y, 0, 1))
assert (EX, EX2, EY, EY2) == (R(4, 5), R(2, 3), R(8, 15), R(1, 3))
assert EY2 - EY ** 2 == R(11, 225) == EX2 / 18 + R(4, 9) * (EX2 - EX ** 2)

# ---- 演習A4 ----
ey = lambda g_: sp.simplify(sp.integrate(g_ * sp.exp(-y), (y, 0, sp.oo)))
assert sp.expand(ey((x + y) ** 2) - (x ** 2 + 2 * x + 2)) == 0
assert sp.simplify(ey(sp.exp(-x * y)) - 1 / (1 + x)) == 0
assert sp.simplify(sp.integrate(x * sp.exp(-y), (y, 0, x)) + sp.integrate(y * sp.exp(-y), (y, x, sp.oo)) - x - sp.exp(-x)) == 0

# ---- 演習B1：E[X_1|S_n]=S_n/n、逆向きの列（有限の例） ----
law = {0: F(1, 2), 1: F(1, 3), 4: F(1, 6)}
P4 = {w: law[w[0]] * law[w[1]] * law[w[2]] * law[w[3]] for w in product(law, repeat=4)}
c = ce(P4, lambda w: w[0], lambda w: sum(w))
assert all(c[w] == F(sum(w), 4) for w in P4)
c = ce(P4, lambda w: w[0], lambda w: (w[0] + w[1], w[0] + w[1] + w[2], sum(w)))
assert all(c[w] == F(w[0] + w[1], 2) for w in P4)
c = ce(P4, lambda w: F(w[0] + w[1], 2), lambda w: (sum(w[:3]), sum(w)))
assert all(c[w] == F(sum(w[:3]), 3) for w in P4)

# ---- 演習B2 ----
for n, lam in ((2, 0.7), (5, 1.3)):
    pt = [exp(-n * lam) * (n * lam) ** k / factorial(k) for k in range(80)]
    rho = 1 - 1 / n
    m1_ = sum(p * rho ** k for k, p in enumerate(pt))
    m2_ = sum(p * rho ** (2 * k) for k, p in enumerate(pt))
    assert close(m1_, exp(-lam)) and close(m2_ - m1_ ** 2, exp(-2 * lam) * (exp(lam / n) - 1))
    assert close(exp(-lam) * (1 - exp(-lam)), exp(-2 * lam) * (exp(lam) - 1))
    for k in (0, 1, 4):
        num = exp(-lam) * exp(-(n - 1) * lam) * ((n - 1) * lam) ** k / factorial(k)
        assert close(num / pt[k], rho ** k)

# ---- 演習B3(2)、C3(2)：排他的論理和 ----
xor = {(u, v, u ^ v): F(1, 4) for u, v in product((0, 1), repeat=2)}
assert all(v == w[2] for w, v in ce(xor, lambda w: w[2], lambda w: w[:2]).items())
assert set(ce(xor, lambda w: w[2], lambda w: w[0]).values()) == {H}
c12 = ce(xor, lambda w: w[0] * w[1], lambda w: w[2])
assert all(v == H * (w[2] == 0) for w, v in c12.items())

# ---- 演習B4 ----
th, cc = 0.8, 1.7
dens = lambda v: th * exp(-th * v)
q = lambda g_, a_, b_: integrate.quad(lambda v: g_(v) * dens(v), a_, b_)[0]
pc = exp(-th * cc)
assert close(q(lambda v: v, cc, np.inf) / pc, cc + 1 / th)
assert close(q(lambda v: v * v, cc, np.inf) / pc, cc ** 2 + 2 * cc / th + 2 / th ** 2)
varW = q(lambda v: v * v, 0, cc) + pc * (cc + 1 / th) ** 2 - (1 / th) ** 2
assert close(varW, (1 - pc) / th ** 2)
assert close(q(lambda v: v, 0, cc) / (1 - pc), 1 / th - cc * pc / (1 - pc))

# ---- 演習B7 ----
ta, si = 1.4, 0.9
bb, vv = ta ** 2 / (ta ** 2 + si ** 2), ta ** 2 + si ** 2
for xx, yy in ((0.3, 1.1), (-2, 0.4)):
    assert close(xx ** 2 / ta ** 2 + (yy - xx) ** 2 / si ** 2, (xx - bb * yy) ** 2 / (bb * si ** 2) + yy ** 2 / vv)
assert close(bb * si ** 2, ta ** 2 * (1 - bb)) and close(1 / ta ** 2 + 1 / si ** 2, 1 / (bb * si ** 2))
npdf = lambda u, s_: exp(-u * u / 2 / s_ ** 2) / (s_ * sqrt(2 * pi))
half = integrate.quad(lambda v: v * npdf(v, sqrt(vv)), 0, np.inf)[0]
assert close(half, sqrt(vv / (2 * pi)))
assert close(bb * 2 * half, ta ** 2 * sqrt(2 / (pi * vv)))
assert close(ta ** 2 - (bb * 2 * half) ** 2, ta ** 2 * (1 - 2 * bb / pi))

# ---- 演習B8 ----
al, be = 2.3, 1.6
marg = lambda n: be ** al / gamma(al) / factorial(n) * gamma(al + n) / (be + 1) ** (al + n)
ps = [marg(n) for n in range(80)]
assert close(sum(ps), 1) and close(sum(n * p for n, p in enumerate(ps)), al / be)
assert close(sum(n * n * p for n, p in enumerate(ps)) - (al / be) ** 2, al / be + al / be ** 2)
for n in (0, 3):
    num = integrate.quad(lambda u: u * u ** (al + n - 1) * exp(-(be + 1) * u), 0, np.inf)[0]
    den = integrate.quad(lambda u: u ** (al + n - 1) * exp(-(be + 1) * u), 0, np.inf)[0]
    assert close(num / den, (al + n) / (be + 1), 1e-7)
    assert close((al + n) / (be + 1), be / (be + 1) * al / be + n / (be + 1))

# ---- 演習C1(4) ----
n_ = sp.Symbol("n", positive=True, integer=True)
lhs = sp.integrate(x / r, (x, 0, t)) * (t / r) ** (n_ - 1)
rhs = (n_ + 1) / (2 * n_) * sp.integrate(n_ * x ** n_ / r ** n_, (x, 0, t))
assert sp.simplify(lhs - rhs) == 0 and sp.simplify(1 / n_ + (n_ - 1) / (2 * n_) - (n_ + 1) / (2 * n_)) == 0

# ---- 演習C2：有限部分の計算 ----
assert all(F(n * n) * F(1, n) * F(1, n * n) == F(1, n) and F(1, n) * F(1, n * n) == F(1, n ** 3) for n in range(1, 50))

# ---- 演習C4 ----
for mm in (0.5, 0.8, 0.95):
    a_ = (2 * mm - 1) / (1 - mm)
    assert a_ >= 0 and close((a_ + 1) / (a_ + 2), mm) and close(1 / (a_ + 2), 1 - mm)
w_ = lambda u: 1 + sin(5 * u) / 2
mw = integrate.quad(lambda u: u * w_(u), 0, 1)[0] / integrate.quad(w_, 0, 1)[0]
grid = (np.arange(400000) + 0.5) / 400000
wv = 1 + np.sin(5 * grid) / 2
for hv in (1e-2, 1e-4):
    sec = np.minimum(1, grid + hv * wv) - np.maximum(0, grid - hv * wv)
    ind = (grid + hv * wv < 1)
    assert abs((grid * sec).sum() / sec.sum() - mw) < 3 * hv
    assert abs((grid * wv * ind).sum() / (wv * ind).sum() - mw) < 3 * hv
assert close(integrate.quad(lambda u: cos(u) / 2, -pi / 2, pi / 2)[0], 1)

# ---- 演習D1：カルマンフィルタの1ステップ ----
aa, c0, m0, p0, q0, r0 = 0.9, 1.5, 0.4, 0.7, 0.3, 0.8
mm_, pm = aa * m0, aa * aa * p0 + q0
K_ = c0 * pm / (c0 ** 2 * pm + r0)
for yy in (-1.0, 2.0):
    post = lambda u: npdf(u - mm_, sqrt(pm)) * npdf(yy - c0 * u, sqrt(r0))
    z0 = integrate.quad(post, -15, 15)[0]
    mean = integrate.quad(lambda u: u * post(u), -15, 15)[0] / z0
    var = integrate.quad(lambda u: (u - mean) ** 2 * post(u), -15, 15)[0] / z0
    assert close(mean, mm_ + K_ * (yy - c0 * mm_), 1e-7) and close(var, pm * r0 / (c0 ** 2 * pm + r0), 1e-7)
assert close(pm * r0 / (c0 ** 2 * pm + r0), (1 - K_ * c0) * pm)
ph = 1.0
for _ in range(60):
    s_ = ph + 1
    ph = s_ / (s_ + 1)
assert close(ph, (sqrt(5) - 1) / 2) and close(ph + 1, (1 + sqrt(5)) / 2)
# 分散の漸化式の n->oo での値：q>0 なら2次方程式の正の解、q=0 なら 0（|a|<=1）か r(a^2-1)/(a^2c^2)（|a|>1）
for a1, c1_, q1, r1 in ((0.8, 1.5, 0.3, 0.7), (1.5, 1.0, 0.5, 1.0), (-1.2, 0.6, 2.0, 0.4), (1.0, 1.0, 1.0, 1.0),
                        (0.8, 1.0, 0.0, 1.0), (1.5, 0.7, 0.0, 1.3)):
    qa, qb, qc = a1 ** 2 * c1_ ** 2, c1_ ** 2 * q1 + r1 - a1 ** 2 * r1, -q1 * r1
    lim = (-qb + sqrt(qb ** 2 - 4 * qa * qc)) / (2 * qa)
    if q1 == 0:
        assert close(lim, max(0.0, r1 * (a1 ** 2 - 1) / qa))
    for start in (0.01, 5.0):
        seq = [start]
        for _ in range(400):
            s_ = a1 ** 2 * seq[-1] + q1
            seq.append(s_ * r1 / (c1_ ** 2 * s_ + r1))
        df = np.diff(seq)
        assert (np.all(df >= -1e-12) or np.all(df <= 1e-12)) and max(seq[1:]) < r1 / c1_ ** 2 and abs(seq[-1] - lim) < 1e-9
ph = 1.0  # a=c=r=1、q=0 では 1/p_n=1/p_0+n
for _ in range(1000):
    ph = ph / (ph + 1)
assert close(1 / ph, 1001)
# 雑音が ±1 のとき
fy = lambda v: (npdf(v - 1, 1) + npdf(v + 1, 1)) / 2
ngm = 1 - integrate.quad(lambda v: tanh(v) ** 2 * fy(v), -12, 12)[0]
yy = 0.6
num = ((yy - 1) * npdf(yy - 1, 1) + (yy + 1) * npdf(yy + 1, 1)) / (npdf(yy - 1, 1) + npdf(yy + 1, 1))
assert close(num, yy - tanh(yy)) and ngm < 0.5
print(f"D1(3) MSE of E[X|Y] with noise +-1: {ngm:.4f}")
assert abs(ngm - 0.450) < 5e-4

# ---- 演習D2：積分観測 ----
ta2, th, T_ = 1.3, 0.8, 2.5
Kf = lambda s_, u: ta2 * exp(-th * abs(s_ - u))
cf = lambda u: ta2 / th * (2 - exp(-th * u) - exp(-th * (T_ - u)))
for u in (0.0, 0.6, 1.25):
    assert close(integrate.quad(lambda s_: Kf(s_, u), 0, T_, points=[u])[0], cf(u))
v_ = 2 * ta2 / th ** 2 * (th * T_ - 1 + exp(-th * T_))
assert close(integrate.quad(cf, 0, T_)[0], v_)
assert max((cf(u), -abs(u - T_ / 2)) for u in np.linspace(0, T_, 101))[1] == 0
A_ = 200.0  # theta*T が大きいとき、分散の減少の割合は約 2/(theta T)
ratio_big = (2 - 2 * exp(-A_ / 2)) ** 2 / (2 * (A_ - 1 + exp(-A_)))
assert abs(ratio_big / (2 / A_) - 1) < 0.01

# (4) 時間の積分と条件付き期待値の交換：X_t=exp(Z_1+Z_2 t)（Z は 0,1 の値をとる）を離散化し、重み付き平均の式で比べる
ts = (np.arange(400) + 0.5) / 400
paths = np.array([np.exp(z1 + z2 * ts) for z1, z2 in product((0, 1), repeat=2)])
ints = paths.mean(axis=1)
for yv in (0.5, 2.0, 4.0):
    wt = np.exp(-(yv - ints) ** 2 / 2)
    assert close((wt @ paths / wt.sum()).mean(), wt @ ints / wt.sum())

print("check_ch03: ok")
