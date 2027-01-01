"""第9章「符号つき測度とラドン・ニコディムの定理」の本文と解答に出る数値・有限の反例・恒等式を assert で確かめる。

使い方: python verify/check_ch09.py   （不一致があれば AssertionError で非0終了）

乱数は使わない（この章に乱数の実験はない）。有限集合の上の測度は分数で総当たりし、連続な分布は
SymPy か数値積分で調べる。非可算個の点、σ有限でない測度、極限についての主張は、
有限の範囲でしか調べられないので、証明の代わりにはならない。
PR1 の外の結果（角谷の定理の主張の形など）と、反例 9.19・9.28 のような非可算の空間の例は、ここでは確かめていない。
"""
from fractions import Fraction as F
from itertools import combinations, product
from math import e, exp, factorial, inf, log, pi, sqrt

import numpy as np
import sympy as sp
from scipy import integrate, optimize
from scipy.stats import norm

x, t, th, th0, a, b, c = sp.symbols("x t theta theta_0 a b c", positive=True)
R = sp.Rational


def close(u, v, tol=1e-9):
    return abs(u - v) <= tol * max(1, abs(u), abs(v))


def quad(f, l, u, pts=()):
    p = [l, *pts, u]
    return sum(integrate.quad(f, s, r, limit=400, epsabs=1e-12, epsrel=1e-11)[0] for s, r in zip(p, p[1:]))


def subsets(xs):
    xs = list(xs)
    return [frozenset(s) for k in range(len(xs) + 1) for s in combinations(xs, k)]


val = lambda w, A: sum((w[i] for i in A), F(0))

# ---- 9.1, 9.2 節：有限集合でハーン分解・ジョルダン分解を総当たり ----
warn = {1: F(3), 2: F(-1)}                       # warnbox：ν(X)=2>=0 だが正集合でない。|ν(X)|=2, |ν|(X)=4
assert val(warn, warn) == 2 and min(val(warn, B) for B in subsets(warn)) == -1
assert sum(abs(v) for v in warn.values()) == 4


def hahn_all(w):
    """定義どおりに、正集合と負集合への分割をすべて挙げる"""
    X = frozenset(w)
    return [P for P in subsets(X)
            if all(val(w, B) >= 0 for B in subsets(P)) and all(val(w, B) <= 0 for B in subsets(X - P))]


for vals in product((-2, 0, 1, 3), repeat=4):
    w = dict(enumerate(map(F, vals)))
    H = hahn_all(w)
    assert H                                     # 存在
    for P in H:                                  # 違いは零集合だけ、ν^+ は分解によらず、(b) の上限の式と一致
        assert all(w[i] == 0 for i in P ^ H[0])
        for A in subsets(w):
            nup, num = val(w, A & P), -val(w, A - P)
            assert nup == max(val(w, B) for B in subsets(A)) and num == -min(val(w, B) for B in subsets(A))
            assert val(w, A) == nup - num and abs(val(w, A)) <= nup + num


def partitions(xs):
    """集合の分割をすべて挙げる"""
    if not xs:
        yield []
        return
    for p in partitions(xs[1:]):
        yield [[xs[0]], *p]
        for i in range(len(p)):
            yield [*p[:i], [xs[0], *p[i]], *p[i + 1:]]


# 全変動は、有限分割についての Σ|ν(A_k)| の最大値（勉強ノートの定義）と一致する
for vals in product((-2, 0, 1, 3), repeat=4):
    w = dict(enumerate(map(F, vals)))
    assert max(sum(abs(val(w, B)) for B in p) for p in partitions(list(w))) == sum(abs(v) for v in w.values())

# 補題 9.4 の手順（t_n/2 以上の部分を取り除く）を有限集合で動かすと負集合が残る
for vals in product((-3, -1, 0, 2), repeat=4):
    w = dict(enumerate(map(F, vals)))
    D = frozenset(w)
    if val(w, D) > 0:
        continue
    A = D
    while True:
        tn = max(val(w, B) for B in subsets(A))
        if tn == 0:
            break
        A -= next(B for B in subsets(A) if val(w, B) >= min(F(1), tn / 2))
    assert all(val(w, B) <= 0 for B in subsets(A)) and val(w, A) <= val(w, D)

# 図 9.1：N(0,1) と N(2,1) の全変動距離は、X^+={x<=1} で 2Φ(1)-1
tv = norm.cdf(1) - norm.cdf(1, 2)
assert close(tv, 0.5 * quad(lambda s: abs(norm.pdf(s) - norm.pdf(s, 2)), -12, 14, (1,))) and close(tv, 2 * norm.cdf(1) - 1)

# ---- 9.3 節：反例 9.14。1/x は (1/(n+1),1/n] で有限、(0,h) で発散 ----
n = sp.symbols("n", positive=True, integer=True)
assert sp.simplify(sp.integrate(1 / x, (x, 1 / (n + 1), 1 / n)) - sp.log((n + 1) / n)) == 0
assert sp.integrate(1 / x, (x, 0, R(1, 100))) == sp.oo

# ---- 9.4 節：フォン・ノイマンの証明を有限集合で段階ごとに確かめる ----
G = (F(0), F(1, 3), F(1), F(4))
for m in product(G, repeat=3):
    for v in product(G, repeat=3):
        idx = range(3)
        rho = [m[i] + v[i] for i in idx]
        g = [v[i] / rho[i] if rho[i] else F(0) for i in idx]
        assert all(0 <= s <= 1 for s in g)
        Z = {i for i in idx if g[i] == 1}
        assert sum(m[i] for i in Z) == 0
        f = [F(0) if i in Z else g[i] / (1 - g[i]) for i in idx]
        for h in product((F(-1), F(0), F(2)), repeat=3):
            assert sum(h[i] * v[i] for i in idx) == sum(h[i] * g[i] * rho[i] for i in idx)          # 式(riesz)
            assert sum(h[i] * (1 - g[i]) * v[i] for i in idx) == sum(h[i] * g[i] * m[i] for i in idx)  # 式(key)
        for A in subsets(idx):
            assert val(v, A) == sum(f[i] * m[i] for i in A) + val(v, A & Z)                         # 式(vn)
            for k in (0, 1, 4):
                assert sum((1 - g[i] ** (k + 1)) * v[i] for i in A) == sum(
                    sum(g[i] ** j for j in range(1, k + 2)) * m[i] for i in A)                       # 式(geom)
# 図 9.2
m4, v4 = (4, 3, 2, 0), (1, 3, 0, 2)
g4 = [F(q, p + q) for p, q in zip(m4, v4)]
assert g4 == [F(1, 5), F(1, 2), 0, 1] and [s / (1 - s) for s in g4[:3]] == [F(1, 4), 1, 0]

# ---- 9.6 節：指数分布の、標準正規分布に関する密度 ----
s = sp.symbols("s", real=True)
r = sp.exp(-s ** 2 / 2) / sp.sqrt(2 * sp.pi)
assert sp.simplify(sp.sqrt(2 * sp.pi) * sp.exp(s ** 2 / 2 - s) * r - sp.exp(-s)) == 0
# 連鎖律を有限集合で：ν<<μ<<κ
for k3, m3, v3 in product(product((F(0), F(1), F(3)), repeat=3), repeat=3):
    if any(k3[i] == 0 < m3[i] or m3[i] == 0 < v3[i] for i in range(3)):
        continue
    d = lambda p, q, i, junk: p[i] / q[i] if q[i] else junk      # 基準が 0 の点の値は何でもよい
    for i in range(3):
        if k3[i]:
            assert d(v3, k3, i, F(9)) == d(v3, m3, i, F(7)) * d(m3, k3, i, F(5))

# 反例 9.22：区間 (0,1), (1,2) の上で一定の密度。κ=λ、ν=λ|(0,2)、μ=λ|(0,1)
kap, nu22, mu22 = (F(1), F(1)), (F(1), F(1)), (F(1), F(0))
assert not all(nu22[i] == 0 for i in range(2) if mu22[i] == 0)      # ν<<μ でない
ac = [nu22[i] / mu22[i] if mu22[i] else F(0) for i in range(2)]     # 絶対連続な部分の密度（μ-零集合では 0）
assert [ac[i] * mu22[i] / kap[i] for i in range(2)] == [1, 0] and [nu22[i] / kap[i] for i in range(2)] == [1, 1]

# ---- 9.7 節 ----
# 尤度比の不変性：有限集合で、2つの支配測度による比が一致する
for m3, k3, p3, q3 in product(product((F(0), F(1), F(2)), repeat=2), repeat=4):
    if any((m3[i] == 0 or k3[i] == 0) and p3[i] + q3[i] > 0 for i in range(2)):
        continue
    for i in range(2):
        if p3[i] + q3[i]:                        # 交差積で比を比べる
            assert (p3[i] / m3[i]) * (q3[i] / k3[i]) == (q3[i] / m3[i]) * (p3[i] / k3[i])
# 警告の枠：max_θ θe^{-θx}=1/(ex) は θ=1/x。x=θ での値 1+1/(ex) はそれより大きい
assert sp.solve(sp.diff(th * sp.exp(-th * x), th), th) == [1 / x]
assert sp.simplify((th * sp.exp(-th * x)).subs(th, 1 / x) - 1 / (sp.E * x)) == 0
# 例題 9.1
mass = sp.integrate(th * sp.exp(-th * x), (x, 0, c)) + sp.exp(-th * c)
assert sp.simplify(mass - 1) == 0
p1 = lambda q: (q * sp.exp(-q * x), sp.exp(-q * c))
k1 = lambda q: (q * sp.exp(-(q - 1) * x), sp.exp(-(q - 1) * c))
for i in range(2):
    assert sp.simplify(p1(th)[i] - k1(th)[i] * p1(1)[i]) == 0
    assert sp.simplify(p1(th)[i] / p1(th0)[i] - k1(th)[i] / k1(th0)[i]) == 0
xs = np.array([0.3, 1.1, 2.0, 2.0, 0.7])         # c=2、D=3
D = (xs < 2).sum()
nll = lambda q: -(D * log(q) - q * xs.sum())
assert close(optimize.minimize_scalar(nll, bounds=(1e-3, 20), method="bounded", options={"xatol": 1e-10}).x, D / xs.sum(), 1e-6)
# 右打ち切り：C=min(C',c)、C'~Exp(β)。各部分の確率を同時密度の直接の積分と比べる
q, be, cc = 0.5, 0.2, 4.0
ev = quad(lambda s: q * exp(-(q + be) * s), 0, cc)
dr = quad(lambda s: be * exp(-(q + be) * s), 0, cc)
assert close(ev + dr + exp(-(q + be) * cc), 1)
joint = lambda v, u: q * exp(-q * u) * be * exp(-be * v)           # T=u、C'=v の同時密度
ev2 = integrate.dblquad(joint, 0, cc, lambda u: u, lambda u: inf, epsabs=1e-11)[0]          # T<=min(C',c)
dr2 = sum(integrate.dblquad(joint, l, r, 0, lambda u: min(u, cc), epsabs=1e-11)[0] for l, r in ((0, cc), (cc, 90)))
assert close(ev, ev2, 1e-8) and close(dr, dr2, 1e-8)               # dr2 は C'<=c, C'<T（u>90 は 1e-19 以下）
# 離散の場合の総当たり。S=0 で d=1 の点では、0^0=1 と読む（Python の Fraction も 0**0=1）
fT, fC = {1: F(1, 2), 2: F(1, 2)}, {1: F(1, 3), 2: F(1, 3), inf: F(1, 3)}
for tt, d in product((1, 2), (0, 1)):
    pr = sum(fT[i] * fC[j] for i in fT for j in fC if min(i, j) == tt and int(i <= j) == d)
    ST, Gm = sum(v for i, v in fT.items() if i > tt), sum(v for j, v in fC.items() if j >= tt)
    base = 1 if d else fC[tt]                                      # 基準 m の点 (tt,d) の質量
    assert pr == (fT[tt] * Gm) ** d * F(ST) ** (1 - d) * base
# 命題 9.25 の (H1) を外した例：C=θT は率 1 の指数分布（θ<1）
assert sp.simplify(sp.exp(-th * (c / th)) - sp.exp(-c)) == 0

# ---- 9.8 節：有限集合で g(n)=Λ(1_{n})/μ({n}) が Λ を表し、ノルムが ||g||_{p'} になる ----
w = np.array([0.5, 1.0, 2.5])
lam = np.array([1.0, -2.0, 0.5])                 # Λ(1_{i})
g = lam / w
for p in (1.5, 2, 3):
    pc = p / (p - 1)
    ng = (w * abs(g) ** pc).sum() ** (1 / pc)
    f = np.sign(g) * abs(g) ** (pc - 1)
    assert close((f * lam).sum() / (w * abs(f) ** p).sum() ** (1 / p), ng)
    for f in product((-2.0, 0.0, 1.0, 3.0), repeat=3):
        f = np.array(f)
        assert abs((f * lam).sum()) <= ng * (w * abs(f) ** p).sum() ** (1 / p) + 1e-12

# ---- 演習 A1 ----
nu = {1: F(2), 2: F(-3), 3: F(0), 4: F(1)}
assert set(hahn_all(nu)) == {frozenset({1, 4}), frozenset({1, 3, 4})}
assert val(nu, nu) == 0 and sum(map(abs, nu.values())) == 6
mu = {1: 4, 2: 1, 3: 2, 4: 0}
assert [abs(nu[i]) / mu[i] for i in (1, 2, 3)] == [F(1, 2), 3, 0]

# ---- 演習 A2 ----
# (ア) dν/dμ=2·1_(0,1)：(0,z] の測度を比べる。(イ) dν/dμ=e^x/2
for z in (0.3, 1.0, 1.6):
    assert close(min(z, 1), quad(lambda v: 2 * (v < 1) * 0.5, 0, z, (1,) if z > 1 else ()))
assert sp.simplify(sp.exp(x) / 2 * 2 * sp.exp(-2 * x) - sp.exp(-x)) == 0
assert sp.simplify(2 * sp.exp(-x) * sp.exp(-x) - 2 * sp.exp(-2 * x)) == 0
# (ウ)
for k in range(12):
    assert close(exp(-1) / factorial(k) / 2 ** (-k - 1), 2 ** (k + 1) / (e * factorial(k)))
assert close(sum(2.0 ** (-k - 1) for k in range(60)), 1)

# ---- 演習 A3 ----
gA3 = 2 * x / (1 + 2 * x)
assert sp.simplify(gA3 / (1 - gA3) - 2 * x) == 0
assert sp.integrate(2 * x, (x, 1, 2)) == 3 and sp.integrate(2 * x, (x, 2, 3)) + 3 == 8
assert sp.simplify(x * (1 - gA3) * 2 * x - x * gA3) == 0

# ---- 演習 A4 ----
rA4 = a / b * sp.exp((b - a) * x)
assert sp.simplify(sp.integrate(sp.simplify(rA4 * b * sp.exp(-b * x)), (x, 0, sp.oo)) - 1) == 0
assert sp.simplify(rA4 * rA4.subs({a: b, b: a}, simultaneous=True) - 1) == 0
assert sp.simplify(rA4 * (b / c * sp.exp((c - b) * x)) - a / c * sp.exp((c - a) * x)) == 0
for av, bv in ((1, 1.5), (2, 1), (3, 5)):
    assert close(quad(lambda u: av ** 2 / bv * exp(-(2 * av - bv) * u), 0, inf), av ** 2 / (bv * (2 * av - bv)), 1e-8)

# ---- 演習 B1 ----
L = log(2)
half = 0.5 * quad(lambda u: abs(exp(-u) - 2 * exp(-2 * u)), 0, 60, (L,))
assert close(half, 0.25) and close(1 - quad(lambda u: min(exp(-u), 2 * exp(-2 * u)), 0, 60, (L,)), 0.25)
assert close(exp(-L) - exp(-2 * L), 0.25)

# ---- 演習 B2：カントール集合の 2^n 個の閉区間（長さ 3^{-n}、増加 2^{-n}）----


def cantor_F(u, depth=60):
    """カントール関数（分数で計算）"""
    out, w2 = F(0), F(1, 2)
    for _ in range(depth):
        if u == 1:
            return out + 2 * w2
        k = int(3 * u)
        if k == 1:
            return out + w2
        out, u, w2 = out + (w2 if k == 2 else 0), 3 * u - k, w2 / 2
    return out


iv = [(F(0), F(1))]
for k in range(1, 7):
    iv = [z for l, u in iv for z in ((l, l + (u - l) / 3), (u - (u - l) / 3, u))]
    inc = [cantor_F(u) - cantor_F(l) for l, u in iv]
    assert sum(u - l for l, u in iv) == F(2, 3) ** k and all(abs(d - F(1, 2 ** k)) < F(1, 2 ** 50) for d in inc)

# ---- 演習 B3 ----
for q in (-1.0, 0.4, 2.0):
    assert close(quad(lambda u: norm.pdf(u - q), 0, 40) + norm.cdf(-q), 1)
    for y in (0.2, 1.7):
        assert close(norm.pdf(y - q) / norm.pdf(y), exp(q * y - q * q / 2))
    assert close(norm.cdf(-q) / norm.cdf(0), 2 * norm.cdf(-q))
ys, n0 = np.array([0.4, 1.3, 2.1]), 4            # m=3、0 と記録された人が 4 人
nl = lambda q: 0.5 * ((ys - q) ** 2).sum() - n0 * norm.logcdf(-q)
h = optimize.minimize_scalar(nl, bounds=(-6, 6), method="bounded", options={"xatol": 1e-11}).x
assert close(h, ys.mean() - n0 / 3 * norm.pdf(h) / norm.cdf(-h), 1e-5) and h < ys.mean()

hz = lambda q: exp(norm.logpdf(q) - norm.logcdf(-q))                # φ(θ)/Φ(-θ)
for q in np.linspace(-6, 6, 49):
    num = (hz(q + 1e-5) - hz(q - 1e-5)) / 2e-5
    assert hz(q) > q and abs(num - hz(q) * (hz(q) - q)) < 1e-6 and num > 0      # h'=h(h-θ)>0
    l2 = -(nl(q + 1e-3) - 2 * nl(q) + nl(q - 1e-3)) / 1e-6
    assert abs(l2 - (-3 - n0 * hz(q) * (hz(q) - q))) < 1e-3 and l2 < -3 + 1e-3  # l''=-m-(n-m)h'<-m

# ---- 演習 B4 ----
q1, q0 = th * sp.exp(-(th + b) * t), b * sp.exp(-(th + b) * t)
P1 = sp.integrate(q1, (t, 0, sp.oo))
assert sp.simplify(P1 - th / (th + b)) == 0 and sp.simplify(P1 + sp.integrate(q0, (t, 0, sp.oo)) - 1) == 0
marg = (th + b) * sp.exp(-(th + b) * t)
assert sp.simplify(q1 - marg * th / (th + b)) == 0 and sp.simplify(q0 - marg * b / (th + b)) == 0
# (2)：点 (c,0) の確率 e^{-(θ+β)c} は、残りの部分の確率を 1 から引いたものに等しい
assert sp.simplify(1 - sp.integrate(q1 + q0, (t, 0, c)) - sp.exp(-(th + b) * c)) == 0
assert close(1 - ev2 - dr2, exp(-(0.5 + 0.2) * 4.0), 1e-8)         # 上の θ=0.5、β=0.2、c=4 の場合

# ---- 演習 B5 ----
assert sp.expand((x ** 2 + (1 - x) ** 2) / 2 - (x ** 2 - x + R(1, 2))) == 0
assert sp.expand((x - R(1, 2)) ** 2 + R(1, 4) - (x ** 2 - x + R(1, 2))) == 0
for v in (R(1, 10), R(1, 4), R(2, 5)):           # A={V<=v}=[1/2-v,1/2+v] で積分が等しい
    lo, hi = R(1, 2) - v, R(1, 2) + v
    assert sp.integrate(x ** 2, (x, lo, hi)) == sp.integrate(x ** 2 - x + R(1, 2), (x, lo, hi))
    W = (x ** R(-1, 2) + (1 - x) ** R(-1, 2)) / 2
    assert close(float(sp.integrate(x ** R(-1, 2), (x, lo, hi))), quad(sp.lambdify(x, W), float(lo), float(hi)))
assert sp.integrate(x ** R(-1, 2), (x, 0, 1)) == 2 and sp.integrate(1 / x, (x, 0, 1)) == sp.oo

# ---- 演習 B6 (2)：区間 (0,z] の値で、導関数と、P_{θ0} の P_θ に関する分解を確かめる ----
unif = lambda hi, l, r: max(F(0), min(r, hi) - max(l, F(0))) / hi     # (0,hi) の一様分布の (l,r] の値
tq, tq0 = F(6, 5), F(3)
for z in (F(1, 2), F(6, 5), F(2), F(3)):
    assert unif(tq, 0, z) == tq0 / tq * unif(tq0, 0, min(z, tq))      # dP_θ/dP_θ0=(θ0/θ)1_(0,θ)
    acp, sgp = tq / tq0 * unif(tq, 0, z), unif(tq0, tq, max(z, tq))
    assert unif(tq0, 0, z) == acp + sgp
assert unif(tq0, tq, tq0) == 1 - tq / tq0 and unif(tq, tq, tq0) == 0

# ---- 演習 C1 ----
KL = lambda u, v: log(u / v) + v / u - 1
for u, v in ((1, 2), (2, 1), (3, 0.7), (0.4, 0.5)):
    assert close(quad(lambda s: u * exp(-u * s) * (log(u / v) + (v - u) * s), 0, inf), KL(u, v), 1e-8)
    assert KL(u, v) > 0 and not close(KL(u, v), KL(v, u))
    cut = (0, 0.5, 1.5, inf)                     # (3) 粗くすると減る
    P, Q = ([exp(-k * l) - exp(-k * r) for l, r in zip(cut, cut[1:])] for k in (u, v))
    assert 0 < sum(i * log(i / j) for i, j in zip(P, Q)) < KL(u, v)
u = sp.symbols("u", positive=True)
psi = u - 1 / u - 2 * sp.log(u)
assert psi.subs(u, 1) == 0 and sp.simplify(sp.diff(psi, u) - (1 - 1 / u) ** 2) == 0
ph = u * sp.log(u)                                # φ''=1/u>0 で狭義凸、停留点は 1/e だけ、最小値 -1/e
assert sp.simplify(sp.diff(ph, u, 2) - 1 / u) == 0 and sp.solve(sp.diff(ph, u), u) == [sp.exp(-1)]
assert sp.simplify(ph.subs(u, sp.exp(-1)) + sp.exp(-1)) == 0

# ---- 演習 C2 (4)：線形計画で、大きさ α の検定の検出力の最大値を求める ----
# 区間 (0,1/2), (1/2,1), (1,3/2)。P0 の確率 (1/2,1/2,0)、P1 の確率 (0,1/2,1/2)
for al in (0.01, 0.2, 0.5, 0.7, 0.95):
    s = optimize.linprog([0, -0.5, -0.5], A_ub=[[0.5, 0.5, 0]], b_ub=[al], bounds=[(0, 1)] * 3)
    assert close(-s.fun, min(0.5 + al, 1), 1e-8)
# (3) の k と γ の決め方を、(4) の分布で動かす。大きさが α になり、検出力が min(1/2+α,1) になる
P0c, P1c = (F(1, 2), F(1, 2), F(0)), (F(0), F(1, 2), F(1, 2))
for al in (F(1, 100), F(1, 5), F(1, 2), F(7, 10), F(19, 20)):
    Rr = [P1c[i] / P0c[i] for i in range(2)]                        # P0(Z)=0 なので Z の点は除く
    bet = lambda k: sum(P0c[i] for i in range(2) if Rr[i] > k)
    k = min(z for z in (F(0), F(1)) if bet(z) <= al)                # β は 0 と 1 でだけ跳ぶ
    atom = sum(P0c[i] for i in range(2) if Rr[i] == k)
    gam = (al - bet(k)) / atom if atom else F(0)
    st = [F(1) if P1c[i] > k * P0c[i] else F(0) if P1c[i] < k * P0c[i] else gam for i in range(3)]
    assert 0 <= gam <= 1 and sum(p * z for p, z in zip(P0c, st)) == al
    assert sum(p * z for p, z in zip(P1c, st)) == min(F(1, 2) + al, 1)
    assert (k, gam) == ((1, 2 * al) if al < F(1, 2) else (0, 2 * al - 1))   # α=1/2 では k=0、γ=0 が選ばれる
# (1)：4 点の空間で、尤度比検定が、格子の上のどの検定より検出力が小さくない（P1<<P0 でない）
p0, p1_ = (F(1, 2), F(1, 4), F(1, 4), F(0)), (F(1, 8), F(1, 4), F(1, 2), F(1, 8))
grid = [tuple(map(lambda k: F(k, 4), v)) for v in product(range(5), repeat=4)]
Eo = lambda f, p: sum(i * j for i, j in zip(f, p))
for k in (F(0), F(1, 4), F(1), F(2), F(5)):
    for gam in (F(0), F(1, 2), F(1)):
        st = tuple(F(1) if p1_[i] > k * p0[i] else F(0) if p1_[i] < k * p0[i] else gam for i in range(4))
        assert all(Eo(f, p1_) <= Eo(st, p1_) for f in grid if Eo(f, p0) <= Eo(st, p0))
assert max(Eo(f, p1_) for f in grid if Eo(f, p0) == 0) == F(1, 8)      # (2) 特異な部分の質量

# ---- 演習 C4 (4)：g_θ(τ)h から作った u_θ(τ) が dP_θ/dP_* になる（h=0、k=0 の点を含む有限の例）----
tau = (0, 0, 1, 1, 2)
hh = (F(1, 2), F(1, 3), F(1), F(0), F(2))
raw = {0: (F(1), F(2), F(0)), 1: (F(3), F(1), F(0)), 2: (F(0), F(5), F(0))}
Pth = {}
for q, gq in raw.items():
    tot = sum(gq[tau[i]] * hh[i] for i in range(5))
    raw[q] = tuple(z / tot for z in gq)
    Pth[q] = [raw[q][tau[i]] * hh[i] for i in range(5)]
wt = {0: F(1, 2), 1: F(1, 2)}                    # 番号 0 と 1 だけで P_* を作る
Ps = [sum(wt[q] * Pth[q][i] for q in wt) for i in range(5)]
kk = [sum(wt[q] * raw[q][y] for q in wt) for y in range(3)]
for q in raw:
    uq = [raw[q][y] / kk[y] if kk[y] else F(0) for y in range(3)]
    assert all(uq[tau[i]] * Ps[i] == Pth[q][i] for i in range(5))

# ---- 演習 D1 ----
for ai in (0.3, 1.0, 2.5):                       # H(N(a,1),N(0,1))=e^{-a^2/8}
    assert close(quad(lambda s: sqrt(norm.pdf(s, ai) * norm.pdf(s)), -15, 18, (0,)), exp(-ai ** 2 / 8))
bb = sp.symbols("b_i", positive=True)
Hi = sp.sqrt(1 + bb) / (1 + bb / 2)
assert sp.simplify(Hi ** 2 - (1 - (bb / (2 + bb)) ** 2)) == 0
for bv in (-0.5, 0.3, 4.0):
    assert close(quad(lambda s: sqrt(exp(-s) * (1 + bv) * exp(-(1 + bv) * s)), 0, inf), sqrt(1 + bv) / (1 + bv / 2), 1e-8)
# (1),(2)：有限集合で 2-2H=Σ(√p-√q)^2、積の H は積
P, Q = np.array([0.2, 0.5, 0.3]), np.array([0.6, 0.4, 0.0])
P_, Q_ = np.array([0.7, 0.3]), np.array([0.1, 0.9])
H = lambda p, q: np.sqrt(p * q).sum()
assert close(2 - 2 * H(P, Q), ((np.sqrt(P) - np.sqrt(Q)) ** 2).sum())
assert close(H(np.outer(P, P_), np.outer(Q, Q_)), H(P, Q) * H(P_, Q_))
# (3)：h_n と、Q(R_n>=1)<=h_n、P(R_n<1)<=h_n を、2 点の分布の n 個の積（二項分布）で確かめる
pp, qq = 0.6, 0.5
from math import comb  # noqa: E402
for N in (1, 5, 40, 200):
    k = np.arange(N + 1)
    Rn = (pp / qq) ** k * ((1 - pp) / (1 - qq)) ** (N - k)
    qn = np.array([comb(N, int(i)) for i in k], float) * qq ** k * (1 - qq) ** (N - k)
    hn = (sqrt(pp * qq) + sqrt((1 - pp) * (1 - qq))) ** N
    assert close((np.sqrt(Rn) * qn).sum(), hn, 1e-8)
    assert qn[Rn >= 1].sum() <= hn and (Rn * qn)[Rn < 1].sum() <= hn

# (4)：有限個の観測で誤る確率の最小値は Φ(-A/2)>0（A^2=Σa_i^2、事前確率は 1/2 ずつ）
for A in (0.5, 2.0, 5.0):
    assert close(0.5 * quad(lambda z: min(norm.pdf(z), norm.pdf(z, A)), -15, 20, (A / 2,)), norm.cdf(-A / 2), 1e-8)
# (5)：指数分布で b_i=i^{-s}。log h_N の、N を 10 倍したときの減り方。s<=1/2 では 0 に近づかず、s>1/2 では小さくなる
#      （有限の N の計算なので、条件 Σb_i^2<∞ の証明の代わりにはならない）
for s_, conv in ((0.4, False), (0.5, False), (0.8, True), (1.0, True)):
    bi = np.arange(1, 10 ** 6 + 1, dtype=float) ** -s_
    cum = np.cumsum(0.5 * np.log1p(-(bi / (2 + bi)) ** 2))
    dec = [cum[10 ** j - 1] - cum[10 ** (j + 1) - 1] for j in (3, 4, 5)]
    assert (dec[2] < 0.6 * dec[1] < 0.36 * dec[0]) if conv else dec[2] > 0.95 * dec[0]

print("ch09: all checks passed")
