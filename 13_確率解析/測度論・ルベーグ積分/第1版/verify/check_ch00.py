"""第0章「なぜリーマン積分では足りないか」の本文と解答に出る数値・例・恒等式を assert で確かめる。

使い方: python verify/check_ch00.py   （不一致があれば AssertionError で非0終了）

乱数は使わない（この章に乱数の実験はない）。長方形の関数と硬貨投げは分数で厳密に、そのほかは SymPy で調べる。
極限・上限は有限の範囲でしか調べられないので、証明の代わりにはならない。
"""
from fractions import Fraction as F
from itertools import product
from math import comb, isqrt

import sympy as sp

x, y, h, t, th, c, a, u = sp.symbols("x y h t theta c a u", positive=True)
n = sp.symbols("n", positive=True, integer=True)


def rationals(m):
    """[0,1] の有理数を、重複なしに分母の小さい順に m 個並べる。"""
    out, seen, q = [], set(), 1
    while len(out) < m:
        for p in range(q + 1):
            r = F(p, q)
            if r not in seen:
                seen.add(r)
                out.append(r)
        q += 1
    return out[:m]


# ---- 0.1：f_n=1_{q1..qn} の上の和は、点を短い小区間で覆えば eps 以下 ----
for m, eps in ((5, F(1, 10)), (30, F(1, 100))):
    q = rationals(m)
    w = eps / m
    pts = sorted({F(0), F(1), *(max(F(0), r - w / 2) for r in q), *(min(F(1), r + w / 2) for r in q)})
    upper = sum(r - l for l, r in zip(pts, pts[1:]) if any(l <= z <= r for z in q))
    assert 0 <= upper <= eps

# ---- 0.2：3 つの列（高さ, 左端, 右端）。面積はいつも 1、点を止めると 0 に近づく ----
seqs = {
    "集中": lambda k: (F(k), F(0), F(1, k)),        # (0,1/k)
    "逃走": lambda k: (F(1), F(k), F(k + 1)),        # [k,k+1]
    "希薄化": lambda k: (F(1, k), F(0), F(k)),       # [0,k]
}


def val(name, k, z):
    H, l, r = seqs[name](k)
    inside = l < z < r if name == "集中" else l <= z <= r
    return H if inside else F(0)


assert all(H * (r - l) == 1 for g in seqs.values() for k in range(1, 500) for H, l, r in [g(k)])
# 図 0.1 の点と値（n=1,2,4）
fig = {"集中": (F(2, 5), (1, 2, 0)), "逃走": (F(12, 5), (0, 1, 0)), "希薄化": (F(7, 10), (1, F(1, 2), F(1, 4)))}
for name, (z, vs) in fig.items():
    assert tuple(val(name, k, z) for k in (1, 2, 4)) == vs
for z in (F(-1), F(0), F(1, 7), F(1), F(5, 2), F(9)):
    for k in range(1, 300):
        assert not (z <= 0 or k >= 1 / z) or val("集中", k, z) == 0
        assert not k > z or val("逃走", k, z) == 0
        assert val("希薄化", k, z) <= F(1, k)
# x^n：積分は 1/(n+1)、極限との差は 1 に近い値をとる
assert sp.integrate(x ** n, (x, 0, 1)).equals(1 / (n + 1))
assert all(sp.limit(x ** k, x, 1, "-") == 1 for k in (1, 5, 40))

# ---- 反例 0.1：f_n は有限個の区間の指示関数。|f_n-f_m|^2 の積分 <= eps 2^-m、f_n の積分 <= eps ----
eps = F(1, 2)
Q = rationals(40)
I = [(max(F(0), r - eps / 2 ** (k + 2)), min(F(1), r + eps / 2 ** (k + 2))) for k, r in enumerate(Q)]


def length(iv):
    tot, end = F(0), F(0)
    for l, r in sorted(iv):
        l = max(l, end)
        if r > l:
            tot += r - l
            end = r
    return tot


L = [length(I[:k]) for k in range(len(I) + 1)]
assert all(r - l <= eps / 2 ** (k + 1) for k, (l, r) in enumerate(I))
for m in range(len(L)):
    for k in range(m, len(L)):
        assert 0 <= L[k] - L[m] <= eps / 2 ** m
assert L[-1] <= eps < 1
# どの小区間（20 等分）も、ある I_k と長さが正の共通部分をもつ：内部に有理数があるため
QQ = rationals(400)
for j in range(20):
    lo, hi = F(j, 20), F(j + 1, 20)
    k = next(i for i, r in enumerate(QQ) if lo < r < hi)
    w = eps / 2 ** (k + 2)
    assert min(hi, QQ[k] + w) - max(lo, QQ[k] - w) > 0

# ---- 0.4：4 次モーメント (3n^2-2n)/16 と、偏差の確率の上界 3k^4/(16 n^2) ----
for m in range(1, 60):
    m4 = sum(comb(m, s) * (F(s) - F(m, 2)) ** 4 for s in range(m + 1)) / 2 ** m
    assert m4 == F(3 * m * m - 2 * m, 16) <= F(3 * m * m, 16)
    for k in (1, 2, 3, 5):
        p = F(sum(comb(m, s) for s in range(m + 1) if abs(F(s, m) - F(1, 2)) >= F(1, k)), 2 ** m)
        assert p <= F(3 * k ** 4, 16 * m * m)
# 有限回の結果を延ばす 2 通り：割合は 1/2 にも 1 にも近づく
for head in product((0, 1), repeat=6):
    M = 10 ** 5
    assert abs(F(sum(head) + M // 2, 6 + M) - F(1, 2)) < F(1, 10 ** 4)
    assert 1 - F(sum(head) + M, 6 + M) < F(1, 10 ** 4)

# ---- 0.5：min(T,c)、カントール分布 ----
dens = th * sp.exp(-th * x)
assert sp.simplify(sp.integrate(dens, (x, 0, c)) + sp.exp(-th * c) - 1) == 0
assert sp.simplify(sp.integrate(x * dens, (x, 0, c)) + c * sp.exp(-th * c) - (1 - sp.exp(-th * c)) / th) == 0
for m in range(1, 9):
    left = sorted(sum(F(2 * w, 3 ** (i + 1)) for i, w in enumerate(ws)) for ws in product((0, 1), repeat=m))
    W = F(1, 3 ** m)
    assert len(left) == 2 ** m and all(l + W < r for l, r in zip(left, left[1:]))  # 互いに交わらない
    assert len(left) * W == F(2, 3) ** m and left[-1] + W == 1
k = sp.symbols("k", integer=True, positive=True)
assert sp.simplify(sp.summation(2 / sp.Integer(3) ** k, (k, n + 1, sp.oo)) - sp.Integer(3) ** (-n)) == 0

# ---- 0.6：条件付けの 2 通りの近似 ----
numA = sp.integrate(x * x, (x, 0, h)) + sp.integrate(h * x, (x, h, 1))
denA = sp.integrate(x, (x, 0, h)) + sp.integrate(h, (x, h, 1))
assert sp.expand(numA - (h / 2 - h ** 3 / 6)) == 0 and sp.expand(denA - (h - h ** 2 / 2)) == 0
assert sp.limit(numA / denA, h, 0) == sp.Rational(1, 2)
assert sp.simplify(sp.integrate(h * x * x, (x, 0, 1)) / sp.integrate(h * x, (x, 0, 1))) == sp.Rational(2, 3)
for hh in (F(1, 5), F(1, 50)):  # 切り口の長さ：y の範囲 (max(0,x-h),x] と ((1-h)x,x]
    for i in range(1, 100):
        z = F(i, 100)
        assert z - max(F(0), z - hh) == min(z, hh) and z - (1 - hh) * z == hh * z

# 差 X-Y=v（0<=v<1）で条件付けた密度は (v,1) 上で一定、比 Y/X=r（0<r<=1）では同時密度が x なので x に比例する
v = sp.symbols("v", nonnegative=True)
meanD = sp.simplify(sp.integrate(x, (x, v, 1)) / sp.integrate(1, (x, v, 1)))
assert sp.simplify(meanD - (1 + v) / 2) == 0 and meanD.subs(v, 0) == sp.Rational(1, 2)
r_ = sp.symbols("r_", positive=True)
jac = sp.Matrix([x, r_ * x]).jacobian([x, r_]).det()  # (x,r) -> (x,y)=(x,rx)
assert sp.simplify(jac - x) == 0
assert sp.integrate(x * jac, (x, 0, 1)) / sp.integrate(jac, (x, 0, 1)) == sp.Rational(2, 3)
assert sp.simplify(jac / sp.integrate(jac, (x, 0, 1)) - 2 * x) == 0

# ---- 0.7：正規分布のモーメント、V_n、Q_n、左端・右端の和 ----
phi = sp.exp(-u ** 2 / 2) / sp.sqrt(2 * sp.pi)
mom = lambda g: 2 * sp.integrate(g * phi, (u, 0, sp.oo))
assert sp.simplify(mom(u) - sp.sqrt(2 / sp.pi)) == 0 and mom(u ** 2) == 1 and mom(u ** 4) == 3
EV = n * mom(u) / sp.sqrt(n)
VV = n * (mom(u ** 2) - mom(u) ** 2) / n
assert sp.simplify(EV - sp.sqrt(2 * n / sp.pi)) == 0
assert sp.simplify(VV - (1 - 2 / sp.pi)) == 0 and 0 < VV < 1
assert sp.simplify(n * (mom(u ** 4) - mom(u ** 2) ** 2) / n ** 2 - 2 / n) == 0
w = [F(0), F(3, 7), F(-2, 5), F(1, 3), F(5, 4), F(-1, 6), F(2, 9)]  # 任意の値で成り立つ恒等式
d = [r - l for l, r in zip(w, w[1:])]
Ln, Rn, Qn = sum(l * e for l, e in zip(w, d)), sum(r * e for r, e in zip(w[1:], d)), sum(e * e for e in d)
assert Ln == (w[-1] ** 2 - Qn) / 2 and Rn == (w[-1] ** 2 + Qn) / 2
assert sum(abs(r - l) for l, r in zip(w[::2], w[2::2])) <= sum(map(abs, d))  # 分点を増やすと V は減らない

# ---- 0.8：値域を分けた和。y_{j-1} を掛けた和と y_j を掛けた和の差は「区切りの幅×全体の長さ」以下 ----
# f(x)=x^2（[0,1]）、区切り y_j=(j/N)^2 なら、値が (y_{j-1},y_j] に入る x の集合の長さは 1/N
for N in (1, 5, 50):
    ys = [F(j, N) ** 2 for j in range(N + 1)]
    lo = sum(ys[j - 1] * F(1, N) for j in range(1, N + 1))
    hi = sum(ys[j] * F(1, N) for j in range(1, N + 1))
    width = max(q - p for p, q in zip(ys, ys[1:]))
    assert lo <= F(1, 3) <= hi and hi - lo <= width

# ---- 図 0.3：色を付けた区間の端で、f の値が 1 と 1.6 になる ----
g = lambda z: 2.4 * sp.exp(-(z - 2.5) ** 2 / 1.6)
for z, v in ((1.3165, 1.0), (3.6835, 1.0), (1.6946, 1.6), (3.3054, 1.6)):
    assert abs(float(g(z)) - v) < 1e-3

# ---- 演習 0.1 ----
assert sp.integrate((n + 1) * x ** n, (x, 0, 1)).equals(1)
s = sp.symbols("s", real=True)
assert sp.integrate(1 / (1 + s ** 2), (s, -sp.oo, sp.oo)) == sp.pi
assert sp.simplify(sp.integrate(sp.exp(-x / n) / n, (x, 0, sp.oo))) == 1
for m in range(2, 200):  # (1+h)^m >= m(m-1)/2 h^2
    for hh in (F(1, 100), F(1, 3), F(4)):
        z = 1 / (1 + hh)
        assert (m + 1) * z ** m <= F(2 * (m + 1), m * (m - 1)) / hh ** 2
assert all(isqrt(m * m) * F(1, m * m) == F(1, m) for m in range(1, 50))  # (エ) n=m^2 で面積 1/m

# ---- 演習 0.2 ----
EX = a * a + sp.integrate(x, (x, a, 1))
assert sp.expand(EX - (1 + a ** 2) / 2) == 0 and EX.subs(a, 1) == 1 and sp.limit(EX, a, 0) == sp.Rational(1, 2)

# ---- 演習 0.3：上の和は 1/2 以上、n 等分では (n+1)/(2n) ----
for P in ([F(0), F(1)], [F(0), F(1, 9), F(2, 3), F(1)], [F(0), F(1, 100), F(1, 2), F(5, 6), F(1)]):
    assert sum(r * (r - l) for l, r in zip(P, P[1:])) >= F(1, 2)
for m in range(1, 60):
    assert sum(F(i, m) * F(1, m) for i in range(1, m + 1)) == F(m + 1, 2 * m)

print("check_ch00: すべて一致")
