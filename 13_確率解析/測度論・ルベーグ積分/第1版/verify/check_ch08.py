"""第8章「L^p空間」の本文と解答に出る数値・有限の反例・恒等式を assert で確かめる。

使い方: python verify/check_ch08.py   （不一致があれば AssertionError で非0終了）

乱数は使わない（この章に乱数の実験はない）。値が有限個の関数の積分は分数か重み付きの和で、
そのほかは SymPy か数値積分で調べる。不等式は決まった格子の上で総当たりする。
極限・上限・稠密性は有限の範囲でしか調べられないので、証明の代わりにはならない。
"""
from fractions import Fraction as F
from itertools import product
from math import comb, e, exp, factorial, inf, log, pi, sqrt

import numpy as np
import sympy as sp
from scipy import integrate

x, y, t = sp.symbols("x y t", positive=True)
R = sp.Rational


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1, abs(a), abs(b))


def quad(f, a, b, pts=()):
    p = [a, *pts, b]
    return sum(integrate.quad(f, l, u, limit=400, epsabs=1e-12, epsrel=1e-11)[0] for l, u in zip(p, p[1:]))


def norm(v, w, p):
    """重み w の有限空間での ||v||_p"""
    v, w = np.abs(np.asarray(v, float)), np.asarray(w, float)
    return v[w > 0].max() if p == inf else float((w * v ** p).sum() ** (1 / p))


conj = lambda p: inf if p == 1 else 1 if p == inf else p / (p - 1)
W = np.array([0.2, 0.5, 1.3])                    # 総質量 2 の 3 点空間（確率測度でない）
VALS = [np.array(v, float) for v in product((-2, -0.5, 0, 1, 3), repeat=3)]
PS = (1, 1.5, 2, 3, 7, inf)

# ---- 8.1 節：x^{-1/2} が L^p((0,1)) に入るのは p<2 ----
for p in (1, R(3, 2), R(19, 10)):
    assert sp.integrate(x ** (-R(p) / 2), (x, 0, 1)) == 1 / (1 - R(p) / 2)
assert sp.limit(sp.integrate(1 / x, (x, y, 1)), y, 0, "+") == sp.oo

# ---- 定理 8.4 イェンセン：3 点の確率空間で総当たり。等号は定数のときだけ ----
Q = np.array([0.2, 0.3, 0.5])
for phi, grid in ((np.exp, (-2, 0, 1, 3)), (np.square, (-2, 0, 1, 3)), (lambda s: -np.sqrt(s), (0, 1, 4, 9)),
                  (lambda s: -np.log(s), (0.5, 1, 4, 9)), (lambda s: 1 / s, (0.5, 1, 4, 9))):
    for v in product(grid, repeat=3):
        v = np.array(v, float)
        gap = (Q * phi(v)).sum() - phi((Q * v).sum())
        assert gap >= -1e-12 and (abs(gap) < 1e-12) == (np.ptp(v) == 0)
# 反例 8.5：(1) 2^2>2、(2) sqrt(2)>1
assert (2 * 1) ** 2 == 4 and 2 * 1 ** 2 == 2
assert sqrt((0 + 4) / 2) > (sqrt(0) + sqrt(4)) / 2 == 1
# 正規標本の E[S]/sigma = sqrt(2/(n-1)) Γ(n/2)/Γ((n-1)/2) < 1（本文の E[S]<sigma の確認）
for n in (2, 3, 10, 50):
    assert sp.N(sp.sqrt(R(2, n - 1)) * sp.gamma(R(n, 2)) / sp.gamma(R(n - 1, 2))) < 1

# ---- 補題 8.6 ヤング：等号は a^p=b^{p'} だけ。図 8.1 の面積 ----
for p in (1.2, 2, 3, 6):
    q = conj(p)
    for a, b in product(np.linspace(0, 2, 21), repeat=2):
        assert a ** p / p + b ** q / q - a * b >= -1e-12
        b0 = a ** (p - 1)                          # a^p=b0^{p'}
        assert close(a ** p / p + b0 ** q / q, a * b0)
        if abs(a ** p - b ** q) > 1e-6:
            assert a ** p / p + b ** q / q - a * b > 0
assert sp.integrate(x ** 2, (x, 0, t)) == t ** 3 / 3 and sp.integrate(sp.sqrt(y), (y, 0, t)) == t ** R(3, 2) / R(3, 2)
assert close(sqrt(0.8), 0.8944, 1e-4)

# ---- 定理 8.7 ヘルダー、定理 8.9 ミンコフスキー：総当たりと等号条件 ----
for p in PS:
    q = conj(p)
    for f in VALS[::3]:
        for g in VALS[::4]:
            lhs, rhs = (W * np.abs(f * g)).sum(), norm(f, W, p) * norm(g, W, q)
            assert lhs <= rhs + 1e-10
            eq = abs(lhs - rhs) < 1e-10
            if 1 < p < inf:
                u, v = np.abs(f) ** p, np.abs(g) ** q      # A u = B v となる (A,B)≠0 があるか
                prop = not u.any() or not v.any() or np.allclose(u / u.sum(), v / v.sum(), atol=1e-12)
                assert eq == prop
            elif p == 1:
                assert eq == all(abs(abs(b) - norm(g, W, inf)) < 1e-12 for a, b in zip(f, g) if a)
            l2, r2 = norm(f + g, W, p), norm(f, W, p) + norm(g, W, p)
            assert l2 <= r2 + 1e-10
            eq = abs(l2 - r2) < 1e-10
            if 1 < p < inf:
                nf, ng = norm(f, W, 2), norm(g, W, 2)
                assert eq == (nf == 0 or ng == 0 or np.allclose(f * ng, g * nf, atol=1e-12))
            elif p == 1:
                assert eq == bool(np.all(f * g >= 0))
# 反例 8.8：a <= a^{1/p+1/r} が壊れる a
for s in (1.1, 1.5, 2.0):
    assert 0.5 > 0.5 ** s
for s in (0.2, 0.5, 0.9):
    assert 2 > 2 ** s
# 反例 8.10：p=1/2。比例しない等号の例、中央値
assert F(1, 2) ** 2 == F(1, 4) and 1 > F(1, 4) + F(1, 4)
H = [0.5, 0.5]
assert norm([1, 0], H, 1) + norm([0, 1], H, 1) == norm([1, 1], H, 1)
assert norm([2, 1], H, inf) == norm([1, 1], H, inf) + norm([1, 0], H, inf)
assert all(F(1, 2) * abs(0 - c) + F(1, 2) * abs(1 - c) == F(1, 2) for c in (F(k, 10) for k in range(11)))

# ---- 定理 8.11：証明の Σ2^-k<=1 ----
assert sum(F(1, 2 ** k) for k in range(1, 60)) == 1 - F(1, 2 ** 59)

# ---- 反例 0.1 の列（ε=1/2、有理数は分母の順に 40 個）を分数で計算 ----
# ||f_n-f_m||^2=|U_n|-|U_m|<=ε2^-m と、8.8 節の例の ||1-f_n||^2=1-|U_n| が 1-ε 以上で減っていくこと
def union_len(iv):
    tot, end = F(0), F(-1)
    for l, u in sorted(iv):
        tot += max(F(0), u - max(l, end))
        end = max(end, u)
    return tot


rat = list(dict.fromkeys(F(k, d) for d in range(1, 13) for k in range(d + 1)))[:40]
eps = F(1, 2)
In = [(max(F(0), q - eps / 2 ** (n + 1)), min(F(1), q + eps / 2 ** (n + 1))) for n, q in enumerate(rat, 1)]
Un = [union_len(In[:n]) for n in range(1, 41)]  # Un[n-1]=|I_1∪…∪I_n|
assert all(0 <= Un[n - 1] - Un[m - 1] <= eps / 2 ** m for m in range(1, 41) for n in range(m, 41))
assert all(1 - a >= 1 - b >= 1 - eps for a, b in zip(Un, Un[1:]))

# ---- 定理 8.14：1 次元の h（図 8.2 の右の成分）。|1_E-h|^p の積分は隙間の長さ以下 ----
K, V, E = (7.2, 8.1), (6.5, 8.8), (6.8, 8.5)
dK = lambda s: max(K[0] - s, 0, s - K[1])
dVc = lambda s: max(min(s - V[0], V[1] - s), 0)
h = lambda s: dVc(s) / (dVc(s) + dK(s))
assert all(h(s) == 1 for s in np.linspace(*K, 11)) and h(6.5) == h(8.8) == h(5) == 0
assert all(0 <= h(s) <= 1 for s in np.linspace(5, 10, 501))
for p in (1, 2, 3):
    err = quad(lambda s: abs((E[0] < s < E[1]) - h(s)) ** p, 6, 9, (6.5, 6.8, 7.2, 8.1, 8.5, 8.8))
    assert 0 < err < (V[1] - V[0]) - (K[1] - K[0])
assert min(max(abs(1 - c), abs(c)) for c in np.linspace(-2, 3, 5001)) >= 0.5  # 反例 8.15(1)

# ---- 定理 8.16 包含：総当たり。等号は |f| が定数のときだけ ----
mu = W.sum()
assert close(mu, 2)
for p, q in ((1, 2), (1.5, 3), (2, 7), (1, inf), (3, inf)):
    for f in VALS:
        l, r_ = norm(f, W, p), mu ** (1 / p - (0 if q == inf else 1 / q)) * norm(f, W, q)
        assert l <= r_ + 1e-10 and (abs(l - r_) < 1e-10) == (np.ptp(np.abs(f)) == 0)
# 反例 8.17
assert sp.integrate(x ** R(-1, 2), (x, 0, 1)) == 2 and sp.integrate(x ** -2, (x, 1, sp.oo)) == 1
assert sp.integrate(1 / x, (x, 1, sp.oo)) == sp.oo
a = [F(1, k ** 2) for k in range(1, 40)]
assert sum(v ** 3 for v in a) <= sum(a) ** 3  # l^1⊂l^3
# 図 8.3：境界 a=1/p の上では、どちらの積分も発散
for p in (1, 2, 5):
    assert sp.limit(sp.integrate(x ** (-R(1, p) * p), (x, y, 1)), y, 0, "+") == sp.oo

# ---- 8.8 節：中線定理からの不等式（3 点空間、M は 1 次元）、群の平均、分散の分解 ----
g3 = np.array([1.0, 2.0, -1.0])
f3 = np.array([3.0, -0.5, 1.0])
ip = lambda u, v: float((W * u * v).sum())
c0 = ip(f3, g3) / ip(g3, g3)
d2 = ip(f3 - c0 * g3, f3 - c0 * g3)
assert close(ip(f3 - c0 * g3, g3), 0) and close(ip(f3, f3), d2 + c0 ** 2 * ip(g3, g3))
for u, v in product(np.linspace(-2, 2, 9), repeat=2):
    lhs = ip((u - v) * g3, (u - v) * g3)
    assert lhs <= 2 * (ip(f3 - u * g3, f3 - u * g3) - d2) + 2 * (ip(f3 - v * g3, f3 - v * g3) - d2) + 1e-10
pr = [F(1, 6)] * 6
Y = [F(v) for v in (1, 4, 2, 7, 3, 1)]
grp = [(0, 1), (2, 3, 4), (5,)]
hat = [None] * 6
for G in grp:
    for i in G:
        hat[i] = sum(pr[j] * Y[j] for j in G) / sum(pr[j] for j in G)
EY = sum(p * v for p, v in zip(pr, Y))
var = lambda Z: sum(p * v * v for p, v in zip(pr, Z)) - sum(p * v for p, v in zip(pr, Z)) ** 2
assert var(Y) == var(hat) + sum(p * (a - b) ** 2 for p, a, b in zip(pr, Y, hat))
# 例題 8.1
f = x ** 2
I = lambda g, a=0, b=1: sp.integrate(sp.expand(g), (x, a, b))
assert I(f) == R(1, 3) and I((f - R(1, 3)) ** 2) == R(4, 45) == R(64, 720)
m1, m2 = 2 * I(f, 0, R(1, 2)), 2 * I(f, R(1, 2), 1)
assert (m1, m2) == (R(1, 12), R(7, 12))
assert I((f - m1) ** 2, 0, R(1, 2)) + I((f - m2) ** 2, R(1, 2), 1) == R(1, 5) - R(25, 144) == R(19, 720)
r = f - x + R(1, 6)
assert I(r) == 0 and I(x * r) == 0 and I(r ** 2) == I(f * r) == R(1, 180) == R(4, 720)

# ---- 命題 8.21：ノルムを達成する f ----
for g in VALS[1::7]:
    if not g.any():
        continue
    for p in (1.5, 2, 3):
        q = conj(p)
        ff = np.sign(g) * np.abs(g) ** (q - 1)
        assert close((W * ff * g).sum() / norm(ff, W, p), norm(g, W, q))
    assert close((W * np.sign(g) * g).sum() / norm(np.sign(g), W, inf), norm(g, W, 1))
    i = int(np.argmax(np.abs(g)))
    ff = np.zeros(3)
    ff[i] = np.sign(g[i]) / W[i]
    assert close(norm(ff, W, 1), 1) and close((W * ff * g).sum(), norm(g, W, inf))
# 反例 8.22：f_n=max(1-nx,0) と g=x^{-1/2} の積分は 0 に近づく（4/(3 sqrt n)）
for n in (1, 10, 1000):
    assert close(quad(lambda s: max(1 - n * s ** 2, 0) * 2, 0, 1 / sqrt(n)), 4 / (3 * sqrt(n)))  # x=s^2

# ==== 演習 ====
# A1
for p in (1, 2, R(5, 2)):
    assert sp.simplify(sp.integrate(x ** (-R(p) / 3), (x, 0, 1)) - 3 / (3 - R(p))) == 0
assert sp.limit(sp.integrate(1 / x, (x, y, 1)), y, 0, "+") == sp.oo  # p=3
for p in (2, 3, R(3, 2)):
    assert close(quad(lambda s: (1 + s) ** (-float(p)), 0, inf), 1 / (float(p) - 1), 1e-7)
# A2
hm, gm, am = 1 / (F(1, 2) * (1 + F(1, 4))), exp(0.5 * log(4)), F(5, 2)
assert hm == F(8, 5) and close(gm, 2) and hm < 2 < am
assert all(abs(log(v)) <= v + 1 / v for v in np.logspace(-6, 6, 200))
# A3
val = quad(lambda s: sqrt(s * (1 + s ** 3)), 0, 1)
assert val < sqrt(10) / 4 and close(sqrt(5 / 8), sqrt(10) / 4)
assert sp.integrate(x * x ** 2, (x, 0, 1)) == R(1, 4)
hold = lambda c: float(R(1, 4)) ** (1 / 3) * (1 / (1.5 * c + 1)) ** (2 / 3) - 1 / (c + 2)
assert close(hold(2), 0) and all(hold(c) > 1e-6 for c in (0, 0.5, 1, 1.5, 2.5, 3, 6))
# A4
for m, V_ in ((0, 1), (2, F(9, 4))):
    s = sqrt(V_)
    assert close(0.5 * (s ** 4 + s ** 4) / float(V_) ** 2, 1)
assert all((n ** (1 / 3 - 1 / p) < 1) == (p < 3) for n in (10, 10 ** 6) for p in (1, 2, 2.9, 3.1, 10))
# B1
for p, q, r_ in ((1, 2, 3), (1.5, 2, 7), (1, 3, inf), (2, 5, inf)):
    ir = 0 if r_ == inf else 1 / r_
    th = (1 / q - ir) / (1 / p - ir)
    assert 0 < th < 1
    for v in VALS:
        assert norm(v, W, q) <= norm(v, W, p) ** th * norm(v, W, r_) ** (1 - th) + 1e-10
# B2
for v in VALS[1::9]:
    assert close(norm(v, W, 400), norm(v, W, inf), 5e-3)
assert all(close(quad(lambda s, n=n: s ** n * exp(-s), 0, 80, (n, 3 * n)), factorial(n), 1e-7) for n in range(1, 12))
assert factorial(170) ** (1 / 170) > 60 > factorial(60) ** (1 / 60)
# B3(3)：0 と h の中点で |1_{(h,1+h)}-1_{(0,1)}|=1。(4)：E=(0,1)、|h|<1 で |E△(E+h)|=2|h|<2=2|E|
for hh in (F(1, 10), F(-3, 10), F(9, 10)):
    s = hh / 2
    assert abs((hh < s < 1 + hh) - (0 < s < 1)) == 1
    pts = sorted({F(0), F(1), hh, 1 + hh})
    sym = sum(v - u for u, v in zip(pts, pts[1:]) if (0 < (u + v) / 2 < 1) != (hh < (u + v) / 2 < 1 + hh))
    assert sym == 2 * abs(hh) < 2
# B4
Zs, pz = [-1, 0, 1], F(1, 3)
EY4 = sum(pz * z ** 2 for z in Zs)
assert EY4 == F(2, 3) and sum(pz * z ** 3 for z in Zs) == 0
assert 1 + sum(pz * F(z) ** 4 for z in Zs) - EY4 ** 2 == F(11, 9)
def b4(zv, prb, cond):  # 条件付き平均 cond のとき、2 つの射影の差 E[(Y2-Y1)^2]
    ez = sum(p * z for p, z in zip(prb, zv)); ey = sum(p * c for p, c in zip(prb, cond))
    vz = sum(p * (z - ez) ** 2 for p, z in zip(prb, zv))
    b = sum(p * (z - ez) * c for p, z, c in zip(prb, zv, cond)) / vz
    return sum(p * (c - ey - b * (z - ez)) ** 2 for p, z, c in zip(prb, zv, cond))
P3 = [F(1, 2), F(1, 3), F(1, 6)]
assert b4([0, 1, 3], P3, [F(2 + 5 * z) for z in (0, 1, 3)]) == 0 and b4([0, 1, 3], P3, [F(z * z) for z in (0, 1, 3)]) > 0
# B5
for n in (4, 100):
    assert close(sqrt(n) / n, 1 / sqrt(n)) and close(sqrt(n) ** 2 / n, 1)
# B6(2)：c1_(a,b] と c'1_(a',b'] の差のノルムの評価
for (c, a_, b_), (c2, a2, b2) in product([(2.0, 0.0, 1.0)], [(1.9, 0.1, 1.05), (2.1, -0.2, 0.9), (2.0, 0.05, 1.3)]):
    for p in (1, 2, 4):
        pts = sorted({a_, b_, a2, b2})
        d = sum((v - u) * abs(c * (a_ < (u + v) / 2 <= b_) - c2 * (a2 < (u + v) / 2 <= b2)) ** p
                for u, v in zip(pts, pts[1:])) ** (1 / p)
        assert d <= abs(c - c2) * (b_ - a_) ** (1 / p) + abs(c2) * (abs(a_ - a2) + abs(b_ - b2)) ** (1 / p) + 1e-12
# C1(1)：3 点×4 点の離散版。C1(2)(3)：f=1_(0,1)、k=(-1/2,1/2) の一様密度なら L^1 誤差は δ/2（δ<=1）
wT = np.array([0.3, 1.0, 0.4, 0.7])
for s in range(1, 60):
    Fm = np.array([[(s * (i + 2) * (j + 3) ** 2) % 7 for j in range(4)] for i in range(3)], float)
    for p in (1, 1.7, 2, 4):
        assert norm(Fm @ wT, W, p) <= sum(wT[j] * norm(Fm[:, j], W, p) for j in range(4)) + 1e-10
for de in (1.0, 0.5, 0.1):
    conv = lambda s: max(0.0, min(s + de / 2, 1) - max(s - de / 2, 0)) / de
    e1 = quad(lambda s: abs(conv(s) - (0 < s < 1)), -1, 2, sorted({-de / 2, 0, de / 2, 1 - de / 2, 1, 1 + de / 2}))
    assert close(e1, de / 2, 1e-8)
# C2
for p in (0.2, 0.5, 0.9):
    for a_, b_ in product(np.linspace(-3, 3, 25), repeat=2):
        assert abs(a_ + b_) ** p <= abs(a_) ** p + abs(b_) ** p + 1e-12
    for n in (3, 50):
        assert close(n ** p / n, n ** (p - 1)) and n ** (p - 1) < 1
assert all(F(1, 2 ** k) + F(2, 2 ** k) == 3 * F(1, 2 ** k) for k in range(1, 9))
# C4：(1) P_n の縮小性と直交、(3) c∈(0,1)、(4) 二項分布の平均と分散、分散の和の上界 2^n/N
fine = np.array([(7 * i * i + 3 * i) % 11 - 4 for i in range(64)], float)
for n in range(0, 7):
    Pf = np.repeat(fine.reshape(2 ** n, -1).mean(axis=1), 64 // 2 ** n)
    for p in (1, 1.5, 2, 5):
        assert norm(Pf, np.full(64, 1 / 64), p) <= norm(fine, np.full(64, 1 / 64), p) + 1e-12
    assert close(((fine - Pf) * Pf).mean(), 0, 1e-9)
for n in range(0, 30):
    c = F(2 ** n, 3) - (2 ** n // 3)
    assert c in (F(1, 3), F(2, 3)) and max(c, 1 - c) == F(2, 3) >= F(1, 2)
N, q_ = 7, F(2, 9)
pm = [comb(N, k) * q_ ** k * (1 - q_) ** (N - k) for k in range(N + 1)]
assert sum(k * v for k, v in enumerate(pm)) == N * q_
assert sum((k - N * q_) ** 2 * v for k, v in enumerate(pm)) == N * q_ * (1 - q_)
qj = [F(1, 8), F(3, 8), F(1, 4), F(1, 4)]  # n=2
assert sum(F(1, 4) * F(16, N) * q * (1 - q) for q in qj) <= F(4, N) and sum(F(1, 4) * F(16, N) * q for q in qj) == F(4, N)
# (4) 8 等分の上で一定な密度について、標本の入る区間を全列挙し、期待2乗誤差を分数で計算する
dens = [F(v) for v in (0, 1, 2, 1, 3, 0, 1, 0)]
assert sum(dens) / 8 == 1
for N, n in product((1, 2, 3), (0, 1, 2, 3)):
    w = 8 // 2 ** n                                # 1 つの I_{n,j} に入る小区間の数
    qn = [sum(dens[j * w:(j + 1) * w]) / 8 for j in range(2 ** n)]
    bias2 = sum(F(1, 8) * (2 ** n * qn[i // w] - dens[i]) ** 2 for i in range(8))
    mise = F(0)
    for cells in product(range(8), repeat=N):
        pr_ = F(1)
        for i in cells:
            pr_ *= dens[i] / 8
        if pr_:
            cnt = [sum(i // w == j for i in cells) for j in range(2 ** n)]
            mise += pr_ * sum(F(1, 8) * (F(2 ** n * cnt[i // w], N) - dens[i]) ** 2 for i in range(8))
    assert mise == bias2 + sum(F(2 ** n, N) * q * (1 - q) for q in qn) <= bias2 + F(2 ** n, N)
for N in (1, 5, 100, 10 ** 6):
    n = max(k for k in range(60) if 4 ** k <= N)  # 2^n<=sqrt(N)
    assert 2 ** n / N <= 1 / sqrt(N) + 1e-15

print("check_ch08: すべて一致")
