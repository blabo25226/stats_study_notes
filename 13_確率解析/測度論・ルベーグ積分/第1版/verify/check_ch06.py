"""第6章「積測度とフビニの定理・トネリの定理」の本文と解答に出る数値・有限の反例・恒等式を assert で確かめる。

使い方: python verify/check_ch06.py   （不一致があれば AssertionError で非0終了）

乱数は使わない（乱数の実験は sim_ch06.py）。有限個の点からなる測度空間は分数で厳密に、
積分は SymPy か数値積分（SciPy）で調べる。無限和と極限は有限の範囲でしか調べられないので、証明の代わりにはならない。
"""
from fractions import Fraction as F
from itertools import product
from math import atan, comb, e, exp, floor, gamma, inf, lgamma, log, log2, pi, sin, sqrt

import numpy as np
import sympy as sp
from scipy import integrate, special, stats


def quad(f, a, b, pts=()):
    p = [a, *pts, b]
    return sum(integrate.quad(f, l, u, limit=400, epsabs=1e-12, epsrel=1e-11)[0] for l, u in zip(p, p[1:]))


def close(a, b, tol=1e-8):
    return abs(a - b) <= tol * max(1, abs(a), abs(b))


x, y, r, w, a_, b_, th = sp.symbols("x y r w a b theta", positive=True)
mul = lambda u, v: 0 if u == 0 or v == 0 else u * v  # 0*inf=0

# ---- 積σ加法族の個数（分割 2 個と 3 個）：可測長方形 22 個、積σ加法族 64 個 ----
cells = list(product(range(2), range(3)))
subs = lambda n: [frozenset(i for i in range(n) if m >> i & 1) for m in range(2 ** n)]
rects = {frozenset(product(A, B)) for A in subs(2) for B in subs(3)}
assert len(rects) == 22 == (2 ** 2 - 1) * (2 ** 3 - 1) + 1
gen = set(rects)
while True:  # 補集合と和集合で閉じるまで広げる
    new = {frozenset(cells) - A for A in gen} | {A | B for A in gen for B in rects}
    if new <= gen:
        break
    gen |= new
assert len(gen) == 64
assert frozenset({(0, 0), (1, 1)}) in gen - rects
assert all(A & B in rects for A in rects for B in rects)  # π-系

# ---- 積測度・トネリ・フビニ：有限集合で総当たり（質量 0 を含む） ----
mu, nu = [F(1, 2), F(0)], [F(2), F(1, 3), F(1)]
for E in gen:
    s1 = sum(mu[i] * sum(nu[j] for j in range(3) if (i, j) in E) for i in range(2))
    s2 = sum(nu[j] * sum(mu[i] for i in range(2) if (i, j) in E) for j in range(3))
    assert s1 == s2 == sum(mu[i] * nu[j] for i, j in E)

# ---- 図の集合：面積 1/3 ----
assert sp.integrate(sp.sqrt(x) - x ** 2, (x, 0, 1)) == sp.Rational(1, 3)
assert abs(sqrt(0.4) - 0.632) < 1e-3 and abs(sqrt(0.4) - 0.16 - 0.472) < 1e-3
assert 0.75 ** 2 == 0.5625 and abs(sqrt(0.75) - 0.866) < 1e-3

# ---- 対角線の反例：π_c の長方形の値は c によらない ----
# λ(A)∈{0,正}、#(B)∈{0,有限,inf} の場合分け。λ(A∩B)<=λ(A)、B が有限なら λ(A∩B)=0
for lam, cnt, c in product([0.0, 0.3], [0, 2, inf], [0, 1, 5]):
    second = 0.0 if lam == 0 or cnt < inf else lam
    assert mul(lam, cnt) + c * second == mul(lam, cnt)

# ---- 例題 ----
assert sp.simplify(sp.integrate(y * sp.exp(y ** 2), (y, 0, 1)) - (sp.E - 1) / 2) == 0
assert close(integrate.dblquad(lambda v, u: exp(v * v), 0, 1, lambda u: u, 1)[0], (e - 1) / 2)
assert close(quad(lambda t: exp(-t) * (1 - np.cos(t)) / t if t > 1e-6 else t / 2, 0, inf, (1, 10)), log(2) / 2)
for v in (0.2, 0.7, 1.0):
    assert close(quad(lambda t: exp(-t) * sin(t * v), 0, 60, (5, 20)), v / (1 + v * v))
assert sp.integrate(y / (1 + y ** 2), (y, 0, 1)) == sp.log(2) / 2

# ---- 可積分でない反例 ----
f = (x ** 2 - y ** 2) / (x ** 2 + y ** 2) ** 2
assert sp.simplify(sp.diff(y / (x ** 2 + y ** 2), y) - f) == 0
assert sp.simplify(f.subs({x: y, y: x}, simultaneous=True) + f) == 0
assert sp.integrate(1 / (1 + x ** 2), (x, 0, 1)) == sp.pi / 4
assert sp.simplify((y / (x ** 2 + y ** 2)).subs(y, x) - 1 / (2 * x)) == 0
fn = lambda u, v: (u * u - v * v) / (u * u + v * v) ** 2
for a0, b0 in [(0.1, 0.1), (0.1, 0.2), (0.3, 0.1), (0.01, 0.05)]:  # 角を除いた積分を、3つの長方形で直接計算
    dq = lambda x0, x1, y0, y1: integrate.dblquad(lambda v, u: fn(u, v), x0, x1, y0, y1, epsabs=1e-10)[0]
    val = dq(0, a0, b0, 1) + dq(a0, 1, 0, b0) + dq(a0, 1, b0, 1)
    assert close(val, pi / 4 - atan(a0 / b0), 1e-7), (a0, b0, val)


def midpoint(m, n):
    u, v = (np.arange(m) + 0.5) / m, (np.arange(n) + 0.5) / n
    return sum(fn(ui, v).sum() for ui in u) / (m * n)


for (m, n), s in {(400, 400): "0.000", (100, 200): "0.712", (400, 800): "0.712", (1600, 3200): "0.712",
                  (400, 40000): "0.785"}.items():
    assert f"{abs(midpoint(m, n)):.3f}" == s
assert close(midpoint(200, 100), -midpoint(100, 200))
# 裾：{|f|>t} の面積 = (1/(2t))∫_0^{π/2}|cos2θ|dθ = 1/(2t)（t>=1 なら単位円の中に入る）
assert close(quad(lambda t: abs(np.cos(2 * t)), 0, pi / 2, (pi / 4,)), 1)
assert close(stats.cauchy.ppf(0.75, scale=pi / 4), pi / 4)

# ---- 裾確率の図と公式 ----
val, pr = [1, 2, 4], [F(1, 2), F(1, 4), F(1, 4)]
assert sum(v * p for v, p in zip(val, pr)) == 2 == 1 * 1 + 1 * F(1, 2) + 2 * F(1, 4)
for p in (0.5, 1, 2, 3.3):  # 率 1.7 の指数分布の p 次モーメント
    assert close(quad(lambda t: p * t ** (p - 1) * exp(-1.7 * t), 0, inf, (1e-3, 1, 5)), gamma(p + 1) / 1.7 ** p, 1e-6)

# ---- 畳み込み：指数分布どうし ----
t = sp.symbols("t", positive=True)
assert sp.simplify(sp.integrate(th * sp.exp(-th * (w - t)) * th * sp.exp(-th * t), (t, 0, w)) - th ** 2 * w * sp.exp(-th * w)) == 0
assert sp.integrate(th ** 2 * w ** 2 * sp.exp(-th * w), (w, 0, sp.oo)) == 2 / th

# ---- 極座標、1対1でない例 ----
rr, ph = sp.symbols("rr ph", real=True)
P = sp.Matrix([rr * sp.cos(ph), rr * sp.sin(ph)])
assert sp.simplify(P.jacobian([rr, ph]).det() - rr) == 0
assert close(2 * pi * quad(lambda s: s * exp(-s * s), 0, inf), pi)
assert close(quad(lambda s: 2 * abs(s), -1, 1, (0,)), 2, 1e-12)
# Φ(x)=x^3 は x=0 で (H2) をみたさないが、f(y)=y^2 で両辺とも 2/3
z = sp.symbols("z", real=True)
assert sp.integrate(z ** 2, (z, -1, 1)) == sp.integrate((z ** 3) ** 2 * sp.diff(z ** 3, z), (z, -1, 1)) == sp.Rational(2, 3)

# ---- 3つの測度の積：(F1⊗F2)⊗F3 と F1⊗(F2⊗F3) が、直方体の生成する族に等しい（{0,1}^3 で総当たり） ----


def sigma(family, whole):  # 有限集合の上で生成される σ加法族（補集合と和集合で閉じるまで広げる）
    out = set(family) | {frozenset(), whole}
    while True:
        more = {whole - A for A in out} | {A | B for A in out for B in family}
        if more <= out:
            return out
        out |= more


two = subs(2)
pairs = sigma({frozenset(product(A, B)) for A in two for B in two}, frozenset(product(range(2), repeat=2)))
cube = frozenset(product(range(2), repeat=3))
boxes = sigma({frozenset(product(A, B, C)) for A in two for B in two for C in two}, cube)
assert sigma({frozenset((*q, k) for q in Q for k in C) for Q in pairs for C in two}, cube) == boxes
assert sigma({frozenset((k, *q) for q in Q for k in C) for Q in pairs for C in two}, cube) == boxes

# ---- A1 ----
assert sp.integrate(x - x ** 2, (x, 0, 1)) == sp.Rational(1, 6) == sp.integrate(sp.sqrt(y) - y, (y, 0, 1))
# floor(log2(1/x)) = k となるのは 2^{-k-1} < x <= 2^{-k}。Σ k 2^{-k-1} = 1
assert floor(log2(1 / 0.3)) == 1 and floor(log2(1 / 0.25)) == 2
assert abs(sum(k * 2.0 ** (-k - 1) for k in range(1, 200)) - 1) < 1e-12

# ---- A2 ----
aa = lambda m, n: 1 if n == m else (-1 if n == m + 1 else 0)
M = 60
assert all(sum(aa(m, n) for n in range(1, M + 3)) == 0 for m in range(1, M))
assert [sum(aa(m, n) for m in range(1, M + 3)) for n in range(1, 6)] == [1, 0, 0, 0, 0]
bb = lambda m, n: F(aa(m, n), 2 ** m)
cols = [sum(bb(m, n) for m in range(1, n + 1)) for n in range(1, M)]
assert cols[0] == F(1, 2) and cols[1:] == [-F(1, 2 ** n) for n in range(2, M)] and abs(float(sum(cols))) < 1e-15
assert abs(sum(2 * 2.0 ** -m for m in range(1, 60)) - 2) < 1e-15

# ---- A3 ----
assert sp.integrate((1 + t) ** -3, (t, 0, sp.oo)) == sp.Rational(1, 2)
assert sp.integrate(sp.apart(2 * t / (1 + t) ** 3), (t, 0, sp.oo)) == 1
assert sp.integrate((1 + t) ** -3, (t, 0, 1)) == sp.Rational(3, 8)
assert close(quad(lambda s: s * s * 3 * (1 + s) ** -4, 0, inf) - 0.25, 0.75, 1e-7)  # 密度からの検算

# ---- A4 ----
assert sp.integrate(1 / (1 + y ** 2), (y, 1, sp.oo)) == sp.pi / 4
assert close(quad(lambda s: exp(-s) * np.sinc(s / pi), 0, 50, (5, 20)), pi / 4)
for v in (0.3, 0.8):
    assert close(quad(lambda u: u * v / (u * u + v * v) ** 2, 0, 1, (0.1, 0.3)), 1 / (2 * v) - v / (2 * (1 + v * v)))

# ---- B1 ----
for a0, b0 in [(1, 2), (0.3, 5)]:
    g0 = lambda s: (exp(-a0 * s) - exp(-b0 * s)) / s if s > 1e-9 else b0 - a0
    assert close(quad(g0, 0, inf, (0.1, 1, 10)), log(b0 / a0), 1e-7)
for p0, q0 in [(0, 1), (-0.5, 2)]:
    assert close(quad(lambda s: (s ** q0 - s ** p0) / log(s), 0, 1, (1e-6, 1e-2, 0.5)), log((q0 + 1) / (p0 + 1)), 1e-6)

# ---- B2 ----
assert close(quad(lambda s: exp(-s * s), 0, inf), sqrt(pi) / 2)
for v in (0.4, 2.0):
    assert close(quad(lambda s: v * exp(-v * v * s * s), 0, inf), sqrt(pi) / 2)
assert close(quad(lambda s: exp(-(s - 1.3) ** 2 / (2 * 0.7)), -30, 30, (0, 1.3, 3)), sqrt(2 * pi * 0.7))

# ---- B3：f=g=|x|^{-1/2} 1_{0<|x|<1} ----
assert close(2 * quad(lambda s: s ** -0.5, 0, 1), 4, 1e-7)
for eps in (1e-2, 1e-4):
    assert close(2 * quad(lambda s: 1 / s, eps, 1), 2 * log(1 / eps))  # eps→0 で発散

# ---- B4 ----
al, be = sp.symbols("alpha beta", positive=True)
assert sp.simplify(sp.integrate((1 - sp.exp(-al * t)) * be * sp.exp(-be * t), (t, 0, sp.oo)) - al / (al + be)) == 0
assert sum(F(1, 4) for s0, t0 in product((0, 1), repeat=2) if s0 < t0) == F(1, 4)
for q in ([F(1, 2), F(1, 2)], [F(1, 6), F(1, 3), F(1, 2)]):
    lt = sum(q[i] * q[j] for i in range(len(q)) for j in range(len(q)) if i < j)
    eq = sum(v * v for v in q)
    assert lt + eq / 2 == F(1, 2)
    # C2(3)(4)：E[F(S)] = (1+Σp^2)/2 = P(S'<=S)
    cdf = [sum(q[:i + 1]) for i in range(len(q))]
    assert sum(u * v for u, v in zip(q, cdf)) == (1 + eq) / 2 == lt + eq

# ---- B6：負の二項分布 ----
for A, B in [(2.5, 1.5), (0.7, 0.4)]:
    rho = lambda s: exp(A * log(B) - lgamma(A) + (A - 1) * log(s) - B * s)
    pm = lambda n: exp(lgamma(n + A) - lgamma(A) - lgamma(n + 1)) * (B / (B + 1)) ** A * (1 / (B + 1)) ** n
    for n in (0, 1, 4):
        assert close(quad(lambda s: rho(s) * exp(-s) * s ** n / gamma(n + 1), 0, inf, (1e-3, 0.1, 1, 5)), pm(n), 1e-6)
    ns = np.arange(0, 400)
    pv = np.array([pm(int(n)) for n in ns])
    m1 = (ns * pv).sum()
    assert close(pv.sum(), 1) and close(m1, A / B) and close((ns ** 2 * pv).sum() - m1 ** 2, A / B + A / B ** 2, 1e-7)

# ---- C1 ----
Psi = sp.Matrix([w * r, w * (1 - r)])
assert sp.simplify(Psi.jacobian([w, r]).det() + w) == 0
joint = (w * r) ** (a_ - 1) * (w * (1 - r)) ** (b_ - 1) * w
for sub in ({a_: sp.Rational(3, 2), b_: 2, w: 1.7, r: 0.3}, {a_: 3, b_: sp.Rational(1, 2), w: 0.4, r: 0.8}):
    assert close(float(joint.subs(sub)), float((w ** (a_ + b_ - 1) * r ** (a_ - 1) * (1 - r) ** (b_ - 1)).subs(sub)))
for A, B in [(0.5, 0.5), (2.5, 1.2)]:
    assert close(special.beta(A, B), gamma(A) * gamma(B) / gamma(A + B))
assert close(quad(lambda s: s ** 1.5 * (1 - s) ** 0.2, 0, 1), gamma(2.5) * gamma(1.2) / gamma(3.7), 1e-7)
for s in (0.3, 2.0):
    assert close(stats.gamma.pdf(s, 0.5, scale=2), exp(-s / 2) / sqrt(2 * pi * s)) and close(stats.chi2.pdf(s, 2), 0.5 * exp(-s / 2))
    # 標準正規の2乗の和の密度を畳み込みで直接計算（v = s sin^2 u と置く）
    conv = quad(lambda u: exp(-s / 2) / (2 * pi) * 2, 0, pi / 2)
    assert close(conv, 0.5 * exp(-s / 2))
assert close(stats.beta.pdf(0.3, 0.5, 0.5), 1 / (pi * sqrt(0.3 * 0.7)))
A, B = 1.3, 0.4
for s in (0.5, 3.0):
    assert close(quad(lambda u: A * exp(-A * (s - u)) * B * exp(-B * u), 0, s), A * B / (A - B) * (exp(-B * s) - exp(-A * s)))
assert sp.limit(al * be / (al - be) * (sp.exp(-be * 2) - sp.exp(-al * 2)), be, al) == 2 * al ** 2 * sp.exp(-2 * al)

# (4) 独立でないこと：同時密度 αβ w e^{-w(αr+β(1-r))} の交差比は、独立なら 1、α≠β なら e^{-(w1-w2)(α-β)(r1-r2)}
jd = lambda W, Q, A, B: A * B * W * exp(-W * (A * Q + B * (1 - Q)))
cross = lambda A, B: jd(1, 0.2, A, B) * jd(2, 0.7, A, B) / (jd(1, 0.7, A, B) * jd(2, 0.2, A, B))
assert close(cross(1.3, 1.3), 1) and close(cross(1.3, 2.9), exp(-(1 - 2) * (1.3 - 2.9) * (0.2 - 0.7))) and cross(1.3, 2.9) > 2

# ---- C2：部分積分を、整数点に跳びをもつ F,G で厳密に確かめる ----
for jf, jg in product(product((0, 1, 2), repeat=4), product((0, 1, 3), repeat=4)):
    Fv, Gv = np.concatenate([[1], 1 + np.cumsum(jf)]), np.concatenate([[-2], -2 + np.cumsum(jg)])  # 点 0..4 での値
    lhs = Fv[4] * Gv[4] - Fv[0] * Gv[0]
    assert lhs == sum(Fv[k] * jg[k - 1] for k in range(1, 5)) + sum(Gv[k - 1] * jf[k - 1] for k in range(1, 5))

# ---- C3：ヘフディングの公式を、整数値の同時分布で厳密に確かめる ----
for q in ([[F(1, 4), F(1, 8), F(0)], [F(1, 8), F(1, 8), F(1, 8)], [F(0), F(1, 8), F(1, 8)]],
          [[F(0), F(1, 4), F(0)], [F(1, 4), F(0), F(1, 4)], [F(0), F(1, 4), F(0)]]):
    Es = sum(i * q[i][j] for i in range(3) for j in range(3))
    Et = sum(j * q[i][j] for i in range(3) for j in range(3))
    cov = sum(i * j * q[i][j] for i in range(3) for j in range(3)) - Es * Et
    H = lambda s, u: (sum(q[i][j] for i in range(3) for j in range(3) if i > s and j > u)
                      - sum(q[i][j] for i in range(3) for j in range(3) if i > s)
                      * sum(q[i][j] for i in range(3) for j in range(3) if j > u))
    assert cov == sum(H(s, u) for s in range(-1, 3) for u in range(-1, 3))  # H は [s,s+1)×[u,u+1) の上で一定
assert cov == 0 and H(0, 0) != 0  # 2つ目の分布：無相関だが独立でない（H の符号が変わる）

# ---- C4 ----
om = lambda d: pi ** (d / 2) / gamma(d / 2 + 1)
for d, v in {1: 2, 2: pi, 3: 4 * pi / 3, 4: pi ** 2 / 2}.items():
    assert close(om(d), v)
assert close(gamma(1.5), sqrt(pi) / 2) and close(gamma(2.5), 3 * sqrt(pi) / 4)
for d in (2, 3, 5):
    assert close(om(d), quad(lambda s: om(d - 1) * (1 - s * s) ** ((d - 1) / 2), -1, 1))  # 切片からの検算
    assert close(d * om(d) * quad(lambda s: exp(-s * s) * s ** (d - 1), 0, inf), pi ** (d / 2))
    for s in (0.7, 4.0):
        assert close(stats.chi2.pdf(s, d), s ** (d / 2 - 1) * exp(-s / 2) / (2 ** (d / 2) * gamma(d / 2)))
    assert close(quad(lambda s: 1 - s ** d, 0, 1), d / (d + 1)) and close(quad(lambda s: s * d * s ** (d - 1), 0, 1), d / (d + 1))

print("check_ch06: すべて一致")
