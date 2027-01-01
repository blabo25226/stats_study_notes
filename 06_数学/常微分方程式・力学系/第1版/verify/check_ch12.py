"""第12章の式・数値・有限の例の検算（乱数は固定シードの行列・点の抽出だけ）。不一致なら非0で終了。"""
from fractions import Fraction as F

import mpmath as mp
import numpy as np
import sympy as sp

rng = np.random.default_rng(12)


def T(x):
    return 1 - abs(2 * x - 1)


def D(x):
    return (2 * x) % 1


# ---- テント写像と2倍写像（分数で厳密に） ----
for n in range(1, 8):
    for k in range(2 ** n):
        a, b = F(k, 2 ** n), F(k + 1, 2 ** n)
        u, v, m = a, b, (a + b) / 2
        for _ in range(n):
            u, v, m = T(u), T(v), T(m)
        assert {u, v} == {0, 1} and m == F(1, 2)
    for k in range(2 ** n - 1):
        x = y = F(k, 2 ** n - 1)
        for _ in range(n):
            y = D(y)
        assert y == x
for x in [F(i, 97) for i in range(97)]:
    assert T(T(x)) == T(D(x))  # テント写像は2倍写像の因子
fix2 = sorted({x for x in [F(i, 60) for i in range(61)] if T(T(x)) == x})
assert fix2 == [0, F(2, 5), F(2, 3), F(4, 5)]
assert T(F(2, 5)) == F(4, 5) and T(F(4, 5)) == F(2, 5)
for y in [F(i, 50) for i in range(51)]:
    assert T(y / 2) == y and T(1 - y / 2) == y  # テントの逆像 [0,y/2] と [1-y/2,1]
# 倍精度で2倍写像を反復すると0になる
x = 0.1
for _ in range(1100):
    x = (2 * x) % 1
assert x == 0.0

# ---- 共役と L の周期点 ----
s = sp.symbols("x", real=True)
h = sp.sin(sp.pi * s / 2) ** 2
L = lambda v: 4 * v * (1 - v)
for branch in (2 * s, 2 - 2 * s):
    assert sp.expand((L(h) - h.subs(s, branch)).rewrite(sp.exp)).simplify() == 0
p1, p2 = sp.sin(sp.pi / 5) ** 2, sp.sin(2 * sp.pi / 5) ** 2
assert sp.nsimplify(sp.N(p1 + p2, 50), tolerance=1e-40) == sp.Rational(5, 4)
assert sp.nsimplify(sp.N(p1 * p2, 50), tolerance=1e-40) == sp.Rational(5, 16)
assert abs(sp.N((4 - 8 * p1) * (4 - 8 * p2) + 4, 50)) < 1e-40
assert abs(sp.N(L(p1) - p2, 50)) < 1e-40 and abs(sp.N(L(p2) - p1, 50)) < 1e-40
assert L(sp.Rational(3, 4)) == sp.Rational(3, 4)

# ---- バンクスの定理の添字 ----
for m in range(1, 30):
    for k in range(200):
        j = k // m + 1
        assert 1 <= j * m - k <= m

# ---- 不変密度と指数 ----
y = sp.symbols("y", positive=True)
assert sp.simplify(sp.diff(2 / sp.pi * sp.asin(sp.sqrt(y)), y) - 1 / (sp.pi * sp.sqrt(y * (1 - y)))) == 0
mp.mp.dps = 30
J = mp.quad(lambda t: mp.log(mp.sin(t)), [0, mp.pi / 2])
assert abs(J + mp.pi / 2 * mp.log(2)) < 1e-20
I = mp.quad(lambda u: mp.log(abs(4 * mp.cos(mp.pi * u))), [0, 0.5, 1])
assert abs(I - mp.log(2)) < 1e-12
assert abs((mp.log(4) + mp.log(2)) / 2 - mp.log(4)) > 0.3  # 反例 12: 一致しない

# ---- 3次式の根の補題 ----
r, u, w = sp.symbols("r u w")
a, b, c = u - r, w - r * u, -r * w
z = sp.symbols("z")
assert sp.expand((z - r) * (z ** 2 + u * z + w) - (z ** 3 + a * z ** 2 + b * z + c)) == 0
assert sp.expand(a * b - c - u * (w - r * u + r ** 2)) == 0
for _ in range(20000):
    A, B, C = rng.uniform(-5, 5, 3)
    roots = np.roots([1, A, B, C])
    assert (roots.real.max() < 0) == (A > 0 and C > 0 and A * B > C)
    if A > 0 and C > 0 and A * B < C:
        assert (roots.real > 0).sum() == 2

# ---- ローレンツ系 ----
X, Y, Z, sg, rh, bt = sp.symbols("X Y Z sigma rho beta")
f = sp.Matrix([sg * (Y - X), X * (rh - Z) - Y, X * Y - bt * Z])
state = sp.Matrix([X, Y, Z])
Df = f.jacobian(state)
grad = lambda V: sp.Matrix([V]).jacobian(state)
V1 = X ** 2 / sg + Y ** 2 + Z ** 2
assert sp.expand(sp.simplify(grad(V1).dot(f) - (-2 * X ** 2 + 2 * (1 + rh) * X * Y - 2 * Y ** 2 - 2 * bt * Z ** 2))) == 0
assert sp.expand(-2 * ((X - (1 + rh) / 2 * Y) ** 2 + (1 - (1 + rh) ** 2 / 4) * Y ** 2 + bt * Z ** 2)
                 - (-2 * X ** 2 + 2 * (1 + rh) * X * Y - 2 * Y ** 2 - 2 * bt * Z ** 2)) == 0
V2 = X ** 2 + Y ** 2 + (Z - sg - rh) ** 2
W = Z - sg - rh
M0 = bt * (sg + rh) ** 2
assert sp.expand(grad(V2).dot(f) - (-2 * sg * X ** 2 - 2 * Y ** 2 - bt * W ** 2 - bt * Z ** 2 + M0)) == 0
assert sp.expand(Df.trace() + sg + 1 + bt) == 0
V3 = Y ** 2 / 2 + (Z - rh) ** 2 / 2
assert sp.expand(grad(V3).dot(f) - (-Y ** 2 - bt * Z ** 2 + bt * rh * Z)) == 0
assert sp.expand(grad(X ** 2).dot(f) - 2 * sg * (X * Y - X ** 2)) == 0
q = sp.symbols("q")  # q = s = sqrt(beta(rho-1))
for sign in (1, -1):
    Jc = Df.subs({X: sign * q, Y: sign * q, Z: rh - 1})
    assert Jc == sp.Matrix([[-sg, sg, 0], [1, -1, -sign * q], [sign * q, sign * q, -bt]])
    cp = Jc.charpoly(z).as_expr().subs(q, sp.sqrt(bt * (rh - 1)))
    target = z ** 3 + (sg + bt + 1) * z ** 2 + bt * (sg + rh) * z + 2 * sg * bt * (rh - 1)
    assert sp.simplify(sp.expand(cp - target)) == 0
assert sp.expand((sg + bt + 1) * bt * (sg + rh) - 2 * sg * bt * (rh - 1)
                 - bt * (sg * (sg + bt + 3) - rh * (sg - bt - 1))) == 0
num = {sg: 10, bt: sp.Rational(8, 3)}
rhoH = (sg * (sg + bt + 3) / (sg - bt - 1)).subs(num)
assert rhoH == sp.Rational(470, 19)
coef = lambda rv: (sp.Rational(41, 3), sp.Rational(8, 3) * (10 + rv), 2 * 10 * sp.Rational(8, 3) * (rv - 1))
a15, b15, c15 = coef(15)
assert (b15, c15, a15 * b15) == (sp.Rational(200, 3), sp.Rational(2240, 3), sp.Rational(8200, 9)) and a15 * b15 > c15
a28, b28, c28 = coef(28)
assert (b28, c28, a28 * b28) == (sp.Rational(304, 3), 1440, sp.Rational(12464, 9)) and a28 * b28 < c28

# ---- 演習12.6（rho<1）の行列 ----
J0 = Df.subs({X: 0, Y: 0, Z: 0})
assert (Df - J0).expand() == sp.Matrix([[0, 0, 0], [-Z, 0, -X], [Y, X, 0]])
assert sp.expand((sg + 1) ** 2 - 4 * sg * (1 - rh) - ((sg - 1) ** 2 + 4 * sg * rh)) == 0

# ---- 反例: 不安定な周期軌道 ----
x1, x2, t = sp.symbols("x1 x2 t", real=True)
g = (x1 ** 2 + x2 ** 2 - 1) * (4 - x1 ** 2 - x2 ** 2)
fp = sp.Matrix([-x2 + x1 * g, x1 + x2 * g])
Jp = fp.jacobian([x1, x2]).subs({x1: sp.cos(t), x2: sp.sin(t)})
Yv = sp.exp(6 * t) * sp.Matrix([sp.cos(t), sp.sin(t)])
assert sp.simplify(Yv.diff(t) - Jp * Yv) == sp.zeros(2, 1)

# ---- 反例: 正則でない解 ----
sv = sp.symbols("s", positive=True)
gs = sv * sp.sin(sp.log(1 + sv))
assert sp.simplify(gs.diff(sv).subs(sv, 0)) == 0
tt = np.linspace(0, 1e6, 100001)
gp = np.sin(np.log1p(tt)) + tt * np.cos(np.log1p(tt)) / (1 + tt)
assert np.abs(gp).max() <= 2
# g(t)/t は +1 と -1 に何度でも近づく
for k in (1, 3, 5):
    for target, angle in ((1, np.pi / 2), (-1, 3 * np.pi / 2)):
        t0 = np.expm1(angle + 2 * np.pi * k)
        assert abs(np.sin(np.log1p(t0)) - target) < 1e-9

# ---- アダマールの不等式 ----
for _ in range(1000):
    M = rng.standard_normal((3, 3))
    assert abs(np.linalg.det(M)) <= np.prod(np.linalg.norm(M, axis=0)) * (1 + 1e-12)

# ---- 無相関 ----
th = (np.arange(2 ** 12) + 0.5) / 2 ** 12  # 三角多項式の積分は等間隔点の和で厳密
X0 = np.sin(np.pi * th) ** 2
assert abs(X0.mean() - 0.5) < 1e-12 and abs(X0.var() - 0.125) < 1e-12
for n in range(1, 10):
    Xn = np.sin(2 ** n * np.pi * th) ** 2
    assert abs(((X0 - 0.5) * (Xn - 0.5)).mean()) < 1e-10
    y_ = X0.copy()
    if n <= 4:
        for _ in range(n):
            y_ = 4 * y_ * (1 - y_)
        assert np.allclose(y_, Xn, atol=1e-9)

# ---- 演習12.4（ゆがんだテント） ----
aa, yy = sp.symbols("a y", positive=True)
assert sp.expand(aa * yy + (1 - aa) * yy - yy) == 0
lam = -aa * sp.log(aa) - (1 - aa) * sp.log(1 - aa)
assert sp.simplify(sp.expand_log(lam.diff(aa) - (sp.log(1 - aa) - sp.log(aa)), force=True)) == 0
assert lam.subs(aa, sp.Rational(1, 2)).simplify() == sp.log(2)


# ---- 演習12.5 ----
def phi(p, tv):
    c_, s_ = np.cos(tv), np.sin(tv)
    d = 1 + p @ p * (np.exp(2 * tv) - 1)
    return np.exp(tv) / np.sqrt(d) * np.array([c_ * p[0] - s_ * p[1], s_ * p[0] + c_ * p[1]])


def fpl(p):
    r2 = p @ p
    return np.array([p[0] * (1 - r2) - p[1], p[1] * (1 - r2) + p[0]])


for _ in range(20):
    p, v = rng.uniform(-2, 2, 2), rng.standard_normal(2)
    tv, e = rng.uniform(0, 2), 1e-6
    assert np.allclose((phi(p, tv + e) - phi(p, tv - e)) / (2 * e), fpl(phi(p, tv)), atol=1e-5)
    d = 1 + p @ p * (np.exp(2 * tv) - 1)
    w_ = v - (np.exp(2 * tv) - 1) * (p @ v) / d * p
    R = np.array([[np.cos(tv), -np.sin(tv)], [np.sin(tv), np.cos(tv)]])
    formula = np.exp(tv) / np.sqrt(d) * R @ w_
    assert np.allclose((phi(p + e * v, tv) - phi(p - e * v, tv)) / (2 * e), formula, atol=1e-5)
    assert np.allclose(phi(p, 0), p)
vec = sp.Matrix([x1 * (1 - x1 ** 2 - x2 ** 2) - x2, x2 * (1 - x1 ** 2 - x2 ** 2) + x1])
assert sp.expand(vec.jacobian([x1, x2]).trace() - (2 - 4 * (x1 ** 2 + x2 ** 2))) == 0

print("check_ch12: all assertions passed")
