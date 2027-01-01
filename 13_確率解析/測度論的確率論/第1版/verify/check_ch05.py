"""PR2 第5章「大数の法則」の本文と解答に出る数値・有限の反例・恒等式を assert で確かめる。

使い方: python verify/check_ch05.py   （不一致があれば AssertionError で非0終了）

乱数による実験は sim_ch05.py。ここで乱数を使うのは、決定論的な不等式と恒等式に入れる数列を作るときだけである。
特別な場合しか調べていないので、証明の代わりにはならない。
"""
from fractions import Fraction as F
from itertools import product
from math import atan, comb, cos, e, floor, log, log2, pi, sqrt

import numpy as np
import sympy as sp
from scipy import integrate, optimize

import sim_ch05 as sim


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1, abs(b))


quad = lambda f, a, b: integrate.quad(f, a, b, limit=400)[0]
rng = np.random.default_rng(0)
x, u, v, a, b, lam, th, n_ = sp.symbols("x u v a b lambda theta n", positive=True)

# ---- 5.1 弱法則 ----
die = [F(k) for k in range(1, 7)]
mu = sum(die) / 6
var = sum(d * d for d in die) / 6 - mu ** 2
assert mu == F(7, 2) and var == F(35, 12)
assert close(float(var) / 0.01, 291.7, 2e-4) and float(var) / (0.01 * 10000) < 0.03
assert sp.integrate(2 * x ** -2, (x, 1, sp.oo)) == 2 and sp.integrate(2 / x, (x, 1, sp.oo)) == sp.oo
# 切断した変数の2次モーメント <= int_0^n 2tP(|X|>t)dt（密度 2x^-3 と |コーシー| の場合）
for N in (3.0, 50.0):
    assert quad(lambda t: t * t * 2 * t ** -3, 1, N) <= quad(lambda t: 2 * t * min(1, t ** -2), 0, N) + 1e-9
    assert quad(lambda t: t * t * 2 / pi / (1 + t * t), 0, N) <= quad(lambda t: 2 * t * (1 - 2 / pi * atan(t)), 0, N)
# 例：P(|X|>t)=e/(t log t)
assert close(e / (e * log(e)), 1)
s = sp.symbols("s", positive=True)
assert sp.simplify(sp.diff(sp.log(sp.log(x)), x) - 1 / (x * sp.log(x))) == 0
# コーシー：t P(|X|>t) -> 2/pi、和の分布（畳み込みを数値で）
assert close(1e6 * 2 / pi * atan(1e-6), 2 / pi, 1e-9)
assert close(1 - 2 / pi * atan(1), 0.5)
cau = lambda y, c=1.0: c / (pi * (c * c + y * y))
for w in (0.0, 0.7, 3.0):                      # 尺度 1/2 の2つの和は尺度1
    c = quad(lambda t: cau(t, .5) * cau(w - t, .5), -np.inf, 0) + quad(lambda t: cau(t, .5) * cau(w - t, .5), 0, np.inf)
    assert close(c, cau(w), 1e-7)
for t in (0.3, 1.0, 2.5):                      # 特性関数 e^{-|t|}
    val = 2 * integrate.quad(lambda y: cau(y), 0, np.inf, weight="cos", wvar=t)[0]
    assert close(val, np.exp(-t), 1e-6)

# ---- 5.2 4次モーメント ----
for n in (1, 2, 3, 5):                         # 項の個数：n + 3n(n-1)
    cnt = sum(1 for idx in product(range(n), repeat=4) if all(idx.count(i) > 1 for i in idx))
    assert cnt == n + 3 * n * (n - 1) <= 3 * n * n
for m in (2, 3, 4):                            # 対ごとに独立な +-1 の和 T
    n, tot4, law = 2 ** m - 1, 0, {}
    for eps in product((1, -1), repeat=m):
        T = sum(int(np.prod([eps[i] for i in range(m) if S >> i & 1])) for S in range(1, 2 ** m))
        law[T] = law.get(T, 0) + F(1, 2 ** m)
        tot4 += F(T ** 4, 2 ** m)
    assert law == {n: F(1, n + 1), -1: F(n, n + 1)} and tot4 == n * (n * n - n + 1)
assert 15 * (225 - 15 + 1) > 3 * 15 ** 2

# ---- 5.3 強法則 ----
tail2 = lambda m: pi ** 2 / 6 - sum(1 / k ** 2 for k in range(1, m))
assert all(tail2(m) <= 1 / m ** 2 + 1 / m <= 2 / m for m in range(1, 200))
for X in ([0, .3, 1, 2.5, 7], [100.0, .01, 3]):  # 補題 sumvar（k は 20万で打ち切り、左辺は小さめになる）
    X = np.array(X)
    k = np.arange(1, 200001)
    lhs = sum((np.where(xx <= k, xx * xx, 0) / k ** 2.0).sum() for xx in X) / len(X)
    assert lhs <= 2 * X.mean()
for al in (1.05, 1.5, 3.0):
    kj = [floor(al ** j) for j in range(1, 400) if al ** j < 1e15]
    assert all(2 * kk >= al ** (j + 1) for j, kk in enumerate(kj))
    for i in (1, 2, 7, 100):
        assert sum(1 / kk ** 2 for kk in kj if kk >= i) <= 4 / (1 - al ** -2) / i ** 2
    assert close(kj[-1] / kj[-2], al, 1e-6)
S = np.cumsum(rng.exponential(size=9000))        # 段階4の挟みうち
kj = [floor(1.3 ** j) for j in range(1, 35)]
for n in range(1, 4000):
    j = max(i for i, kk in enumerate(kj) if kk <= n)
    assert S[kj[j] - 1] / kj[j + 1] <= S[n - 1] / n <= S[kj[j + 1] - 1] / kj[j]
assert sum(j ** -4 for j in range(100, 20000)) * 10000 ** 1.5 > 0.3     # j^2>=i=10^4 では i^{-3/2} の大きさ
# 例題 5.1
D = lambda l, t: log(l / t) + t / l - 1
for l, t in ((1, 2), (3, .5), (2, 2)):
    val = quad(lambda y: l * np.exp(-l * y) * (log(l / t) - (l - t) * y), 0, np.inf)
    assert close(val, D(l, t), 1e-7) and D(l, t) >= 0
g = lambda y: y / 2 + 2 * log(4) - 2 - 2 * log(y)
assert close(g(4), 0) and min(g(y) for y in np.linspace(.01, 60, 5000)) > -1e-6

# ---- 5.4 最大不等式 ----
law, hit = {0: 1.0}, 0.0                        # +-1 の和、n=100、lambda=20 の具体例（正確な確率を漸化式で）
for _ in range(100):
    new = {}
    for s0, w0 in law.items():
        for s1 in (s0 - 1, s0 + 1):
            if abs(s1) >= 20:
                hit += w0 / 2
            else:
                new[s1] = new.get(s1, 0) + w0 / 2
    law = new
assert close(hit + sum(law.values()), 1) and hit <= 100 / 20 ** 2 == .25
assert close(sum(range(1, 101)) / 400, 12.625)
pts = []
for x1, x2 in product((-1, 0, 1), repeat=2):
    x3 = next(c for c in (-1, 0, 1) if (c - x1 - x2) % 3 == 0)
    pts.append((x1, x2, x3))
for i, j in ((0, 1), (0, 2), (1, 2)):
    assert all(sum(1 for p in pts if (p[i], p[j]) == q) == 1 for q in product((-1, 0, 1), repeat=2))
mx = [max(abs(p[0]), abs(p[0] + p[1]), abs(sum(p))) for p in pts]
assert F(sum(m >= 2 for m in mx), 9) == F(2, 3) > F(3 * 2, 3) / 4 == F(1, 2)
assert sum(F((p[0] + p[1]) * p[2], 9) for p in pts if abs(p[0] + p[1]) >= 2) == F(-4, 9)
for n in (3, 6):                                # 独立なら成り立つ（全数）。演習 C1(1) の逆向きの評価も
    M = [max(abs(sum(p[:k])) for k in range(1, n + 1)) for p in product((-1, 0, 1), repeat=n)]
    V = F(2 * n, 3)
    for l in (1, 2, 3, 4):
        assert F(sum(m >= l for m in M), 3 ** n) <= V / l ** 2
        assert F(sum(m <= l for m in M), 3 ** n) * V <= (l + 1) ** 2
for n in (1, 2, 5):                             # C_n/n^2 の3条件
    assert 1 - 2 / pi * atan(n * n) <= 2 / (pi * n * n) + 1e-15
    assert quad(lambda y: y * y * cau(y), -n * n, n * n) / n ** 4 <= 2 / (pi * n * n)
xs = rng.normal(size=300)                       # クロネッカーの補題の恒等式
bs = np.cumsum(rng.random(300)) + .1
r = np.concatenate([[0], np.cumsum(xs / bs)])
db = np.diff(np.concatenate([[0], bs]))
assert close(xs.sum(), bs[-1] * r[-1] - (db * r[:-1]).sum(), 1e-9)
f = lambda k: k / log(k)
assert close(f(2), f(4)) and all(max(f(k) for k in range(2, n + 1)) <= f(n) * (1 + 1e-12) for n in range(4, 400))
assert all(sum(f(k) for k in range(2, n + 1)) / n ** 2 <= 1 / log(n) for n in range(4, 400))
assert 1 / (2 * log(2)) < 1 and 1 / (3 * log(3)) < 1                                    # 確率として意味をもつ

# ---- 5.5 グリベンコ・カンテリ：分点の不等式を、跳びのある F で ----
atoms, w = np.array([0., 1., 2., 5.]), np.array([.1, .55, .05, .3])
Fx = lambda t: w[atoms <= t + 1e-12].sum()
Fl = lambda t: w[atoms < t - 1e-12].sum()
for trial in range(20):
    smp = rng.choice(atoms, size=30, p=w)
    Gx, Gl = (lambda t: (smp <= t + 1e-12).mean()), (lambda t: (smp < t - 1e-12).mean())
    sup = max(abs(Gx(t) - Fx(t)) for t in np.concatenate([atoms, atoms - .5]))
    for m in (2, 4, 7):
        q = [next(t for t in atoms if Fx(t) >= j / m - 1e-12) for j in range(1, m)]
        assert all(Fl(t) <= (j + 1) / m + 1e-12 and (j + 1) / m <= Fx(t) + 1e-12 for j, t in enumerate(q))
        assert sup <= max(max(abs(Gx(t) - Fx(t)), abs(Gl(t) - Fl(t))) for t in q) + 1 / m + 1e-12
assert close(2.3026 * 1.6021, 3.689, 1e-4) and 737 < 3.689 / .005 < 738 and 2 * np.exp(-2 * 738 * .0025) <= .05

# ---- 5.6 モンテカルロ ----
z = rng.normal(size=50)
assert close(((z - z.mean()) ** 2).sum(), ((z - .3) ** 2).sum() - 50 * (z.mean() - .3) ** 2)
assert close(1 / sqrt(.05), 4.47, 1e-3)
assert sp.integrate(x ** sp.Rational(-3, 4), (x, 0, 1)) == 4 and sp.integrate(x ** sp.Rational(-3, 2), (x, 0, 1)) == sp.oo
assert close(1 - (1 - 1e-7) ** 1e7, 1 - 1 / e, 1e-6)
# E|X-4|^p（X=U^{-3/4}）は p<4/3 で有限、p=4/3 で無限大。-log u で置換し、積分の上端を延ばす
tail = lambda p_, lo, hi: quad(lambda t: (1 - 4 * np.exp(-.75 * t)) ** p_ * np.exp((.75 * p_ - 1) * t), lo, hi)
assert tail(1.3, 800, 1600) < 1e-6 and close(tail(4 / 3, 400, 800), 400, 1e-3)
direct = integrate.quad(cos, 0, 1, weight="alg", wvar=(-.5, 0))[0]
assert close(direct, sim.TH, 1e-10) and 0 < sim.S2 <= .25 and 2 * cos(1) >= 1
assert close(.25 / (.0001 * 50000), .05) and close(1.96 ** 2 * .25 / .0001, 9604)
assert all(cos(t) >= 1 - t * t / 2 >= .5 for t in np.linspace(0, 1, 50))

# ---- 演習 A ----
assert sp.integrate(1 / (2 * x), (x, 1, sp.oo)) == sp.oo and 2 * sp.integrate(1 / (2 * x ** 2), (x, 1, sp.oo)) == 1
for rho in (F(1, 2), F(-2, 3), F(9, 10)):
    for n in (2, 5, 40):
        V = sum(rho ** abs(i - j) for i in range(n) for j in range(n)) / n ** 2
        assert V <= (1 + abs(rho)) / (1 - abs(rho)) / n
        Ve = sum(F(1) if i == j else abs(rho) for i in range(n) for j in range(n)) / n ** 2
        assert Ve == abs(rho) + (1 - abs(rho)) / n
assert close(1 / (sqrt(2) * log(2)), 1.02, 1e-3)
assert close(2.3026 * .3010, .6931, 1e-4) and close(1 / (1.4142 * .6931), 1.02, 1e-3)
assert close(sqrt(.16 * .84 / 10000), .0037, 1e-4) and close(sqrt(.1344), .3666, 1e-4)
assert close((1 - 1e-4) / (1e-4 * .01), 999900)
zz = np.repeat([1., 0.], [1600, 8400])           # 0と1の標本では、不偏分散は n/(n-1) p(1-p)
assert close(zz.var(ddof=1), 10000 / 9999 * .16 * .84) and round(sqrt(zz.var(ddof=1) / 10000), 4) == .0037

# ---- 演習 B ----
assert F(3, 2) * F(3, 5) == F(9, 10) and (F(3, 2) + F(3, 5)) / 2 == F(21, 20)
gf = lambda f_: .5 * log(1 + .5 * f_) + .5 * log(1 - .4 * f_)
assert close(optimize.minimize_scalar(lambda t: -gf(t), bounds=(0, 1), method="bounded").x, .25, 1e-4)
assert close(2 * gf(.25), log(1.0125)) and gf(1) < 0 < gf(.25)
# B2(3)：率1の指数寿命では P(T<=a)/E[min(T,a)]=1（既知の事実と一致）
for A in (.5, 2.0):
    assert close((1 - np.exp(-A)) / quad(lambda t: np.exp(-t), 0, A), 1)
for n in (3, 8):                                # B3(3)、B4(3)：全数で
    for y in product((0, 1), repeat=n):
        med = min(t for t in (0, 1) if sum(yy <= t for yy in y) / n >= .5)
        assert (med == 0) == (sum(1 - 2 * yy for yy in y) >= 0)
        runs = len([s_ for s_ in "".join(map(str, y)).split("0") if s_])
        assert runs == y[0] + sum(1 for i in range(n - 1) if (y[i], y[i + 1]) == (0, 1))
for av, bv in ((.25, 0), (.25, .5), (.75, .6), (.75, .75), (.75, .9)):       # B5
    m1 = integrate.quad(lambda t: 1.0, 0, 1, weight="alg", wvar=(-av, 0))[0]
    m2 = integrate.quad(lambda t: 1 / (1 - bv), 0, 1, weight="alg", wvar=(bv - 2 * av, 0))[0]
    assert close(m1, 1 / (1 - av), 1e-8)
    assert close(m2 - m1 ** 2, 1 / ((1 - bv) * (1 + bv - 2 * av)) - 1 / (1 - av) ** 2, 1e-6)
assert close(1 / ((1 - .75) * (1 + .75 - 1.5)) - 16, 0)
assert sp.expand((1 - a) ** 2 - (1 - b) * (1 + b - 2 * a) - (b - a) ** 2) == 0
Bn = lambda f_, n, t: sum(f_(k / n) * comb(n, k) * t ** k * (1 - t) ** (n - k) for k in range(n + 1))
for n in (4, 25, 100):                          # B6：L=1、M=1/2
    f_ = lambda t: abs(t - .5)
    err = max(abs(Bn(f_, n, t) - f_(t)) for t in np.linspace(0, 1, 41))
    assert err <= 1 / (2 * sqrt(n)) and all(err <= d + .5 / (2 * n * d * d) for d in (.05, .1, .3))

# ---- 演習 C ----
P_gt = lambda t: F(1, 2 ** (next(k for k in range(1, 99) if 2 ** k > t) - 1))
P_ge = lambda t: F(1, 2 ** (next(k for k in range(1, 99) if 2 ** k >= t) - 1))
for t in [F(2) + F(k, 7) for k in range(400)] + [F(2 ** k) for k in range(1, 30)]:
    assert P_gt(t) <= 2 / t and P_ge(t) >= 1 / t and P_gt(t) == F(1, 2 ** floor(log2(float(t)) + 1e-12))
for n in (2, 10, 1000, 10 ** 6):
    bn = n * log2(n)
    ks = [k for k in range(1, 80) if 2 ** k <= bn * (1 + 1e-12)]
    assert sum(2 ** k for k in ks) <= 2 * bn and len(ks) == floor(log2(bn) + 1e-12)
for p in (1.2, 1.5, 1.9):                       # C3 の2つの評価（和は有限で打ち切り、残りを積分で足す）
    s_, r_ = 2 / p, 1 / p
    for wv in (.4, 1.0, 3.7, 60.0):
        m, top = max(int(np.ceil(wv)), 1), 200000
        k = np.arange(m, top + 1, dtype=float)
        assert (k ** -s_).sum() + top ** (1 - s_) / (s_ - 1) <= s_ / (s_ - 1) * wv ** (1 - s_) * (1 + 1e-9)
        k = np.arange(1, int(np.ceil(wv)), dtype=float)
        assert (k ** -r_).sum() <= wv ** (1 - r_) / (1 - r_)
yy = np.concatenate([[0], np.geomspace(1e-8, 1e12, 4000)])                              # C4(5)
assert np.all(np.log1p(yy) <= 4 * yy ** .25)
Qf = lambda t: 2 * quad(lambda y: -.5 * (np.log1p((y - t) ** 2) + np.log1p((y + t) ** 2)) * cau(y), 0, np.inf)
assert Qf(0.0) > Qf(.3) > Qf(1.0) and close(Qf(0.0), -log(4), 1e-6)
print("check_ch05: ok")
