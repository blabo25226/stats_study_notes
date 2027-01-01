"""関数解析I 第1章「距離空間」の検算。

目的    : 本文と解答に現れる数値、有限個で確かめられる反例、恒等式を再計算し、assert で判定する。
使い方  : python verify/check_ch01.py    （不一致なら非0で終了する）
乱数    : numpy.random.default_rng(20261224)。三角不等式などを無作為な点で調べる項目だけに使う。
許容誤差: 有理数の計算は誤差0。浮動小数点の計算は各項目に書く。
注意    : ここで調べるのは有限個の場合だけで、定理の証明の代わりにはならない。
"""
import math
import platform
from fractions import Fraction as F

import numpy as np
import sympy as sp

rng = np.random.default_rng(20261224)
TOL = 1e-10
done = []


def ok(name):
    done.append(name)
    print(f"ok  {name}")


# ---------------------------------------------------------------- 1.1 節
# f_n = max(0,1-nx)：最大値 1、面積 1/(2n)
x, y, t = sp.symbols("x y t", real=True)
for n in (1, 2, 5, 11):
    assert sp.integrate(1 - n * x, (x, 0, sp.Rational(1, n))) == sp.Rational(1, 2 * n)
ok("1.1 三角形関数の面積 1/(2n)")

# |x-y|^2 は三角不等式を満たさない
assert (0 - 2) ** 2 == 4 > (0 - 1) ** 2 + (1 - 2) ** 2 == 2
ok("1.1 差の2乗は距離でない")

# (1.1) の2つの不等式を平面の無作為な4点で
P = rng.normal(size=(2000, 4, 2))
d = lambda a, b: np.linalg.norm(a - b, axis=-1)
a, a2, b, b2 = (P[:, i] for i in range(4))
assert np.all(abs(d(a, b) - d(a2, b)) <= d(a, a2) + 1e-12)
assert np.all(abs(d(a, b) - d(a2, b2)) <= d(a, a2) + d(b, b2) + 1e-12)
ok("1.1 式(1.1)")

# ---------------------------------------------------------------- 1.2 節
# 反例 arctan：n は通常の距離で発散し、rho ではコーシー列
rho = lambda u, v: abs(math.atan(u) - math.atan(v))
assert rho(10**6, 10**7) < 1e-6 and abs(10**6 - 10**7) > 1e6
ok("1.2 arctan の距離でのコーシー列")


# 反例 C[0,1] と d_1：面積と距離
def ramp_area(n):
    # 斜面の三角形 + 高さ1の部分
    return F(1, 2) * F(1, n) + (F(1, 2) - F(1, n))


def ramp(n, u):
    return min(F(1), max(F(0), n * (u - F(1, 2))))


for n in range(2, 12):
    assert ramp_area(n) == F(1, 2) - F(1, 2 * n)
    for m in range(n, 14):
        assert all(ramp(m, F(k, 60)) >= ramp(n, F(k, 60)) for k in range(61))
        dist = ramp_area(m) - ramp_area(n)  # f_m >= f_n なので差の積分
        assert dist == F(1, 2) * (F(1, n) - F(1, m)) and dist <= F(1, 2 * n)
ok("1.2 d_1 のコーシー列の距離")

# 完備化の埋め込み phi_x(z)=d(x,z)-d(x0,z) が等長であること（有限距離空間で全数）
pts = rng.normal(size=(12, 3))
D = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
phi = D - D[0]
assert np.allclose(np.max(abs(phi[:, None] - phi[None]), axis=-1), D, atol=TOL)
assert np.all(np.max(abs(phi), axis=1) <= D[:, 0] + TOL)
ok("1.2 有界関数の空間への等長埋め込み")

# ---------------------------------------------------------------- 1.3 節
T = lambda u: (u + 2 / u) / 2
x1 = T(F(1)); x2 = T(x1); x3 = T(x2)
assert (x1, x2, x3) == (F(3, 2), F(17, 12), F(577, 408))
assert abs(x3 - x2) == F(1, 408)
assert round(1 / 408, 4) == 0.0025
assert abs(float(x3) - math.sqrt(2)) <= 1 / 408
assert 2.05e-6 < abs(float(x3) - math.sqrt(2)) < 2.15e-6
assert T(F(1)) == T(F(2)) == F(3, 2)
g = np.linspace(1, 2, 2001)
dT = 0.5 - 1 / g**2
assert abs(dT.min() + 0.5) < TOL and abs(dT.max() - 0.25) < TOL
assert np.all((T(g) >= math.sqrt(2) - 1e-12) & (T(g) <= 1.5 + 1e-12))
ok("例題1.1 sqrt2 の反復と誤差評価")

# 反例：sqrt(1+x^2) の反復は sqrt(x0^2+n)。図の座標もここで確かめる
z = 0.3
fig = [1.04403, 1.44568, 1.75784, 2.02237, 2.25610, 2.46779]
for n, v in enumerate(fig, 1):
    z = math.sqrt(1 + z * z)
    assert abs(z - math.sqrt(0.09 + n)) < TOL and abs(z - v) < 6e-6
z = 0.3
for v in (1.15, 1.575, 1.7875, 1.89375):
    z = 1 + z / 2
    assert abs(z - v) < TOL
ok("反例と図1.2 の反復")

# 例題 ODE：Phi^n 1 = sum t^k/k!、不等式(1.6)
u = sp.Integer(1)
for n in range(1, 6):
    u = 1 + sp.integrate(u, (t, 0, t))
    assert sp.expand(u - sum(t**k / sp.factorial(k) for k in range(n + 1))) == 0
ua, va = sp.Integer(1), sp.Integer(0)  # d_infty(u,v)=1, L=1
for k in range(1, 6):
    ua, va = 1 + sp.integrate(ua, (t, 0, t)), 1 + sp.integrate(va, (t, 0, t))
    assert sp.expand(ua - va - t**k / sp.factorial(k)) == 0
tt = sp.symbols("tt", positive=True)
assert sp.simplify(sp.diff(tt**2 / 4, tt) - sp.sqrt(tt**2 / 4)) == 0
ok("例題1.2 逐次近似と一意でない例")


# ---------------------------------------------------------------- 1.4 節
def tent(n, u):
    lo, hi = F(1, n + 1), F(1, n)
    c, h = (lo + hi) / 2, (hi - lo) / 2
    return max(F(0), 1 - abs(u - c) / h)


for n in range(1, 9):
    for m in range(1, 9):
        if n != m:
            c = (F(1, n + 1) + F(1, n)) / 2
            assert tent(n, c) == 1 and tent(m, c) == 0
            nodes = [w for k in (n, m) for w in (F(1, k + 1), (F(1, k + 1) + F(1, k)) / 2, F(1, k))]
            assert max(abs(tent(n, w) - tent(m, w)) for w in nodes) == 1  # 折れ線なので節点で最大
ok("反例1.19 閉単位球の中の距離1の列")

# ---------------------------------------------------------------- 1.5 節
# 例題1.3 の完備でない例：n 個の点を除いた区間に、どの点からも l/(4(n+1)) 以上離れた点がある
q = []
for den in range(1, 40):
    for num in range(-2 * den, 2 * den + 1):
        if math.gcd(num, den) == 1:
            q.append(F(num, den))
for lo, hi in ((F(0), F(1)), (F(1, 3), F(2, 5))):
    prev = 0
    for n in (10, 100, 1000):
        ins = sorted([lo, hi] + [w for w in q[:n] if lo < w < hi])
        gap, c = max((ins[i + 1] - ins[i], (ins[i + 1] + ins[i]) / 2) for i in range(len(ins) - 1))
        dist = min(abs(c - w) for w in q[:n])
        ell = hi - lo
        assert gap >= ell / (n + 1) and dist >= ell / (2 * (n + 1))
        assert n * n * dist > prev
        prev = n * n * dist
ok("例題1.3 有理数上の族が局所有界でない")

assert sum(F(1, 2**n) for n in range(1, 60)) < 1
ok("1.5 稠密開集合の長さの合計")

# ---------------------------------------------------------------- 1.6 節
for n in range(1, 5):
    for m in range(1, 5):
        val = sp.integrate((sp.sin(n * x) - sp.sin(m * x)) ** 2, (x, 0, 2 * sp.pi))
        assert val == (0 if n == m else 2 * sp.pi)
ok("反例1.34 正弦関数の2乗積分")

for k in range(0, 5):  # 多項式 z^k に e^{i theta} を掛けて積分すると 0
    assert sp.integrate(sp.exp(sp.I * (k + 1) * x), (x, 0, 2 * sp.pi)).simplify() == 0
ok("定理1.35 (H5) を外した例")

# (H2) を外した例：1次式 a+bx の2階差分は 0、x^2 では 1/2。g=x-1/8 で距離はちょうど 1/8
aa, bb = sp.symbols("aa bb")
dd2 = lambda e: sp.expand(e.subs(x, 0) - 2 * e.subs(x, sp.Rational(1, 2)) + e.subs(x, 1))
assert dd2(aa + bb * x) == 0 and dd2(x**2) == sp.Rational(1, 2)
assert max(abs(F(k, 200) ** 2 - F(k, 200) + F(1, 8)) for k in range(201)) == F(1, 8)
ok("定理1.35 (H2) を外した例")

# ---------------------------------------------------------------- 1.7 節
f_S = lambda S, u: sum(max(0.0, 1 - 2 * abs(u - n)) for n in S)
grid = np.linspace(0, 6, 1201)
for S1, S2 in (({1, 3}, {1, 4}), ({2}, {2, 5}), (set(), {1, 2, 3})):
    assert abs(max(abs(f_S(S1, u) - f_S(S2, u)) for u in grid) - 1) < 1e-9
ok("反例1.39 山を並べた関数の距離")

# 命題1.42 の距離を (0,1) で：境界へ向かう列は rho のコーシー列でなくなる
h = lambda u: 1 / min(u, 1 - u)
r2 = lambda u, v: abs(u - v) + abs(h(u) - h(v))
assert r2(1e-3, 1e-4) > 1000 and abs(1e-3 - 1e-4) < 1e-3
ok("命題1.42 境界を遠ざける距離")

# ---------------------------------------------------------------- 演習
# A1
p_ = lambda s: s / (1 + s)
s = rng.exponential(3, size=(5000, 2))
assert np.all(p_(s.sum(1)) <= p_(s[:, 0]) + p_(s[:, 1]) + 1e-12)
ok("演習1.1")

# A2
assert 3 * 4**4 == 768 < 1000 <= 3 * 4**5 == 3072
xs = 1.0
for _ in range(200):
    xs = 1 + math.sin(xs) / 4
assert abs(xs - 1 - math.sin(xs) / 4) < 1e-14 and abs(math.sin(1) / 4) <= 0.25
v = 1.0
for n in range(1, 8):
    v = 1 + math.sin(v) / 4
    assert abs(v - xs) <= 1 / (3 * 4**n)
ok("演習1.2")

# A3：eps=1/10 の球11個で {1/n} と 0 を覆う
centers = [F(0)] + [F(1, k) for k in range(1, 11)]
assert len(centers) == 11
assert all(min(abs(F(1, n) - c) for c in centers) < F(1, 10) for n in range(1, 2000))
ok("演習1.3")

# A4
for n in range(2, 400):
    assert (1 - 1 / n) ** n <= math.exp(-1)
assert 1 - math.exp(-1) > 0.5
ok("演習1.4")

# B1
lam = sp.symbols("lam")
sol = 3 * x / (3 - lam)
assert sp.simplify(x + lam * x * sp.integrate(y * sol.subs(x, y), (y, 0, 1)) - sol) == 0
for L in (F(5, 2), F(-5, 2), F(1)):
    c = F(0)
    for _ in range(300):
        c = F(float(1 + L * c / 3)).limit_denominator(10**12)
    assert abs(float(c) - float(F(3) / (3 - L))) < 1e-6
c = 0.0
for _ in range(50):
    c = 1 + 3.2 * c / 3
assert c > 100  # |lambda|>3 では発散
ok("演習1.6")

# B2：f_n(x)=x/(1+nx) は n について減少し、最大値は 1/(n+1)
fd = lambda n, u: u / (1 + n * u)
for n in range(1, 30):
    vals = [fd(n, F(k, 50)) for k in range(51)]
    assert max(vals) == vals[-1] == F(1, n + 1)
    assert all(fd(n + 1, F(k, 50)) <= vals[k] for k in range(51))
ok("演習1.7")

# B3
u = 1.0
for n in range(1, 1001):
    u = math.sin(u)
    if n in (10, 100, 1000):  # 解答に書いた丸め値
        assert abs(u - {10: 0.463, 100: 0.169, 1000: 0.0546}[n]) <= {10: 5e-4, 100: 5e-4, 1000: 5e-5}[n]
u = 1.0
for _ in range(200000):
    u = math.sin(u)
assert 0 < u < 0.005 and math.sin(1e-4) / 1e-4 > 0.99999999
ok("演習1.8")

# B4
nn = sp.symbols("n", integer=True, positive=True)
for n in (2, 3, 7):
    fn = 1 - (1 - x) ** n
    assert sp.integrate(sp.diff(fn, x), (x, 0, 1)) == 1
    assert sp.integrate(sp.diff(fn, x) ** 2, (x, 0, 1)) == sp.Rational(n**2, 2 * n - 1)
    g_ = np.linspace(0, 1, 1001)
    w = np.sqrt((g_ - 0.5) ** 2 + 1 / n**2)
    assert np.all((w - abs(g_ - 0.5) >= 0) & (w - abs(g_ - 0.5) <= 1 / n + 1e-15))
    assert np.max(abs(g_ - 0.5) / w) <= 1 and w[0] <= math.sqrt(0.5) + 1e-15 < 1
    energy = sp.integrate(t**2 / (t**2 + sp.Rational(1, n**2)), (t, -sp.Rational(1, 2), sp.Rational(1, 2)))
    assert sp.simplify(energy - (1 - sp.Rational(2, n) * sp.atan(sp.Rational(n, 2)))) == 0 and float(energy) < 1
ok("演習1.9")

# B5：min{1,a+b} <= min{1,a}+min{1,b}
s = rng.exponential(0.7, size=(5000, 2))
assert np.all(np.minimum(1, s.sum(1)) <= np.minimum(1, s).sum(1) + 1e-12)
# {0,1} の列（先頭12成分で全数）：最初の m 成分が一致すれば距離は 2^{-m} 以下
for m in range(1, 6):
    for w in range(2**12):
        bits = [(w >> k) & 1 for k in range(12)]
        assert sum(F(b, 2 ** (k + 1)) for k, b in enumerate(bits) if k >= m) <= F(1, 2**m)
ok("演習1.10")

# B6：n sqrt(p_i) = n' sqrt(p_j) は i=j, n=n' に限る（小さい範囲で全数）
primes = [p for p in range(2, 60) if all(p % k for k in range(2, p))]
seen = {}
for p in primes:
    for n in range(1, 60):
        for p2 in primes:
            if p2 != p:
                w = n * n * p2
                assert not (w % p == 0 and math.isqrt(w // p) ** 2 == w // p)
a_, b_ = F(11, 10), F(6, 5)  # 区間がつながり始める番号
N0 = math.ceil(a_ / (b_ - a_))
assert all(n * b_ >= (n + 1) * a_ for n in range(N0, N0 + 50)) and (N0 - 1) * b_ < N0 * a_
assert N0 == 11 and (10 * b_, 11 * a_, 11 * b_, 12 * a_) == (12, F(121, 10), F(66, 5), F(66, 5))
ok("演習1.11")


# C2：のこぎり波を加えた折れ線の傾き
def psi(s):
    s = s % 2
    return min(s, 2 - s)


eps, n = 0.1, 5
nodes = np.linspace(0, 1, 151)  # 傾きは6以下なので、小区間での変動は 6/150 < eps/2
f0 = lambda u: np.sin(6 * u)
M = np.max(abs(np.diff(f0(nodes)) / np.diff(nodes)))
m = math.ceil(4 * (M + n) / eps) + 1
br = np.unique(np.concatenate([nodes, np.arange(0, m + 1) / m]))
gv = np.interp(br, nodes, f0(nodes)) + eps / 4 * np.array([psi(m * u) for u in br])
gaps = np.diff(br)
keep = gaps > 1e-9
slopes = abs(np.diff(gv)[keep] / gaps[keep])
assert slopes.min() > n
fine = np.linspace(0, 1, 40001)
osc = max(np.ptp(f0(np.linspace(nodes[i], nodes[i + 1], 50))) for i in range(150))
assert osc < eps / 2  # 解答が要求する分割の細かさ
gf = np.interp(fine, nodes, f0(nodes)) + eps / 4 * np.array([psi(m * u) for u in fine])
assert np.max(abs(gf - f0(fine))) < eps
assert F(41, 4) == F(1025, 100) > 10 >= F(40, 4)  # 解答の検算：f=0, eps=1, n=10, m=41
ok("演習1.13")

# C3：(4) の2つ目の解 t^2/4 と、遅れつき近似 u_n（u0=0 なら零解のまま、u0=0.25 なら真の解に近づく）
for tval in np.linspace(0, 2, 21):
    assert abs(min(math.sqrt(tval**2 / 4), 1) - tval / 2) < 1e-15


def delayed(u0, n, T0=2.0, sub=40):
    N = n * sub
    dt = T0 / N
    w = np.empty(N + 1)
    w[: sub + 1] = u0
    acc = u0
    for i in range(sub, N):
        j = i - sub
        acc += dt * 0.5 * (min(math.sqrt(abs(w[j])), 1) + min(math.sqrt(abs(w[j + 1])), 1))
        w[i + 1] = acc
    return w


assert np.all(delayed(0.0, 20) == 0)
# u'=sqrt(u), u(0)=u0 の解は (sqrt(u0)+t/2)^2。リプシッツ条件が成り立つ範囲で誤差が h に比例して減る
e = [abs(delayed(0.25, n, T0=1.0)[-1] - 1.0) for n in (20, 40, 80)]
assert e[0] > e[1] > e[2] and 1.7 < e[0] / e[1] < 2.3 and 1.7 < e[1] / e[2] < 2.3
ok("演習1.14")

print(f"\nすべて一致: {len(done)} 項目  (Python {platform.python_version()}, NumPy {np.__version__}, SymPy {sp.__version__})")
