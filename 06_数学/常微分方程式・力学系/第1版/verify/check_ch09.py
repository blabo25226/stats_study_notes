"""第9章の数値・恒等式・有限の反例の検算。不一致なら非0で終わる。乱数は使わない（代表点は固定の格子）。"""
import itertools
import math
import sys

import numpy as np
import sympy as sp
from scipy.integrate import quad, solve_ivp

x, y, u, v, a, b, s, r, th, al = sp.symbols("x y u v a b s r theta alpha", real=True)
R = sp.Rational


def jac(f, vs):
    return sp.Matrix(f).jacobian(vs)


def div(f, vs):
    return sum(sp.diff(fi, vi) for fi, vi in zip(f, vs))


def zero(e):
    assert sp.simplify(e) == 0, e


# ---- トグル（例題9.1、演習B2）----
F = al / (1 + v**2)
tog = [F - u, F.subs(v, u) - v]
zero(div(tog, [u, v]) + 2)
a3 = R(10, 3)
for pt in [(3, R(1, 3)), (R(1, 3), 3)]:
    for c in tog:
        zero(c.subs(al, a3).subs({u: pt[0], v: pt[1]}))
    ev = jac(tog, [u, v]).subs(al, a3).subs({u: pt[0], v: pt[1]}).eigenvals()
    assert set(ev) == {R(-2, 5), R(-8, 5)}, ev
# 対角線の固有値 -1 ± 2s^2/(1+s^2)
J = jac(tog, [u, v]).subs({u: s, v: s, al: s * (1 + s**2)})
q = 2 * s**2 / (1 + s**2)
assert sp.simplify(J.charpoly().as_expr().subs(sp.Symbol("lambda"), -1 + q)) == 0
assert sp.simplify(J.charpoly().as_expr().subs(sp.Symbol("lambda"), -1 - q)) == 0
# 演習B2 (3): d の微分の因数分解
zero((F - u) - (F.subs(v, u) - v) - (u - v) * (al * (u + v) / ((1 + u**2) * (1 + v**2)) - 1))
# 平衡点の個数
for av, n in [(1.0, 1), (1.99, 1), (2.01, 3), (10 / 3, 3), (8.0, 3)]:
    # u(1+F(u)^2)=alpha を多項式にした式の正の根
    p = sp.Poly(sp.together(u * (1 + (R(av).limit_denominator(10**6) / (1 + u**2)) ** 2)
                            - R(av).limit_denominator(10**6)).as_numer_denom()[0], u)
    roots = {round(float(z), 8) for z in sp.real_roots(p) if float(z) > 0}
    assert len(roots) == n, (av, roots)

# ---- 反例 9.5、9.6 ----
assert max(-1.0**3, -1 - (-1)) <= 0 and sp.diff(x**3, x).subs(x, 0) == 0 and (-1) * 1 <= 0

# ---- 保存系（定理9.period、演習A2、C3）----
U = x**4 / 4 - x**2 / 2
zero(U.subs(x, sp.sqrt(2)))
assert sp.diff(U, x).subs(x, sp.sqrt(2)) != 0 and sp.diff(U, x).subs(x, 0) == 0


def T_xx4(A):
    # x = A sin(t) と置いた周期の積分
    return 2 * quad(lambda t: 2 * A * math.cos(t) / math.sqrt(2 * (A**4 - (A * math.sin(t))**4)), 0, math.pi / 2)[0]


for A in [0.5, 2.0, 3.0]:
    assert abs(T_xx4(A) - T_xx4(1.0) / A) < 1e-9


def T_well(E):
    a2, b2 = 1 - math.sqrt(1 + 4 * E), 1 + math.sqrt(1 + 4 * E)
    return 2 * math.sqrt(2) * quad(lambda t: 1 / math.sqrt(a2 * math.cos(t)**2 + b2 * math.sin(t)**2),
                                   0, math.pi / 2, limit=200)[0]


# 時間積分と公式の一致
for E in [-0.2, -0.05]:
    x0 = math.sqrt(1 - math.sqrt(1 + 4 * E))

    def ev(t, z):
        return z[1]
    ev.direction = -1
    sol = solve_ivp(lambda t, z: [z[1], z[0] - z[0]**3], (0, 40), [x0, 0], events=ev,
                    rtol=1e-12, atol=1e-13)
    te = [t for t in sol.t_events[0] if t > 0.1]
    assert abs(2 * te[0] - T_well(E)) < 1e-6 or abs(te[0] - T_well(E)) < 1e-6, (E, te[:2], T_well(E))
assert abs(T_well(-0.25 + 1e-10) - math.sqrt(2) * math.pi) < 1e-4
assert T_well(-1e-8) > -2 * math.log(math.sqrt(1 - math.sqrt(1 - 4e-8))) and T_well(-1e-8) > T_well(-1e-4) > T_well(-0.1)
E_ = sp.symbols("E")
a2 = 1 - sp.sqrt(1 + 4 * E_)
b2 = 1 + sp.sqrt(1 + 4 * E_)
zero(2 * (E_ - U) - (x**2 - a2) * (b2 - x**2) / 2)

# ---- デュラック ----
ring = [x * (1 - x**2 - y**2) - y, y * (1 - x**2 - y**2) + x]
zero(div(ring, [x, y]) - (2 - 4 * (x**2 + y**2)))
h = (r**2 - 1) ** 2  # r>1 の部分
zero(sp.diff(r * (r * h), r) / r - (2 * h + r * sp.diff(h, r)))
assert all((2 * h + r * sp.diff(h, r)).subs(r, t) > 0 for t in [R(11, 10), 2, 5])
c_a, c_b, c_c, c_d, c_e, c_g = sp.symbols("a b c d e g", positive=True)
comp = [x * (c_a - c_b * x - c_c * y), y * (c_d - c_e * x - c_g * y)]
zero(div([comp[0] / (x * y), comp[1] / (x * y)], [x, y]) - (-c_b / y - c_g / x))

# ---- 反例 9.circle ----
w = 1 - x**2 - y**2
circ = [x * w**3 - y * w**2, y * w**3 + x * w**2]
rr = x**2 + y**2
zero((x * circ[0] + y * circ[1]) - rr * w**3)
zero((x * circ[1] - y * circ[0]) - rr * w**2)
W = sp.symbols("W")
zero(W**2 / (-2 * (1 - W) * W**3) - (-1 / (2 * (1 - W) * W)))

# ---- 湧き出し：反例9.many ----
pts = list(itertools.product([-1, 0, 1], repeat=2))
assert len(pts) == 9 and all(p - p**3 == 0 and q_ - q_**3 == 0 for p, q_ in pts)
assert jac([x - x**3, y - y**3], [x, y]).subs({x: 0, y: 0}) == sp.eye(2)

# ---- セルコフ（例題9.sel）----
sel = [-x + a * y + x**2 * y, b - a * y - x**2 * y]
eq = {x: b, y: b / (a + b**2)}
for c in sel:
    zero(c.subs(eq, simultaneous=True))
Js = jac(sel, [x, y]).subs(eq, simultaneous=True)
B = a + b**2
zero(Js.det() - B)
zero(Js.trace() + (B**2 - B + 2 * a) / B)
zero(sel[0] + sel[1] - (b - x))
zero(sel[1].subs(y, b / a) + x**2 * b / a)
for av in [0.01, 0.08, 0.12]:
    bm, bp = (1 - math.sqrt(1 - 8 * av)) / 2, (1 + math.sqrt(1 - 8 * av)) / 2
    b1, b2_ = math.sqrt(bm - av), math.sqrt(bp - av)
    for bv, sign in [(0.9 * b1, -1), ((b1 + b2_) / 2, 1), (1.1 * b2_, -1)]:
        assert np.sign(float(Js.trace().subs({a: av, b: bv}))) == sign

# ---- 演習 ----
A1 = [x * (2 - x - y), y * (3 - 2 * x - y)]
sols = {(sx[x], sx[y]) for sx in sp.solve(A1, [x, y], dict=True)}
assert sols == {(0, 0), (2, 0), (0, 3), (1, 1)}
zero(A1[0].subs(x, 4) - 4 * (-2 - y))
zero(A1[1].subs(y, 4) - 4 * (-1 - 2 * x))
A3 = [-x + y**2, -y + x**2]
assert {(sx[x], sx[y]) for sx in sp.solve(A3, [x, y], dict=True) if sx[x].is_real and sx[y].is_real} == {(0, 0), (1, 1)}
zero(div(A3, [x, y]) + 2)
bru = [a - (b + 1) * x + x**2 * y, b * x - x**2 * y]
Jb = jac(bru, [x, y]).subs({x: a, y: b / a}, simultaneous=True)
zero(Jb.det() - a**2)
zero(Jb.trace() - (b - 1 - a**2))
zero(bru[0] + bru[1] - (a - x))
zero(bru[1].subs(y, b * (b + 1) / a) - x * (b - x * b * (b + 1) / a))
zero(bru[0].subs(x, a / (b + 1)) - (a / (b + 1))**2 * y)
B3 = [y, -x - y * (1 + x**2)]
zero(div(B3, [x, y]) + 1 + x**2)
zero(x * B3[0] + y * B3[1] + y**2 * (1 + x**2))
q4 = x**2 + 2 * y**2
B4 = [x - y - x * q4, x + y - y * q4]
zero(x * B4[0] + y * B4[1] - (x**2 + y**2) * (1 - q4))
zero(x * B4[1] - y * B4[0] - (x**2 + y**2))


def b4(t, z):
    X, Y = z
    Q = X * X + 2 * Y * Y
    return [X - Y - X * Q, X + Y - Y * Q]


sol = solve_ivp(b4, (0, 60), [1.7, 0.3], rtol=1e-10, atol=1e-12, t_eval=np.linspace(30, 60, 3000))
rad = np.hypot(*sol.y)
assert rad.min() >= 1 / math.sqrt(2) - 1e-6 and rad.max() <= 1 + 1e-6
# ---- (c)の例：8の字が omega 極限集合 ----
H = y**2 / 2 + x**4 / 4 - x**2 / 2
eight = [y, x - x**3 - y * H]
zero(sp.diff(H, x) * eight[0] + sp.diff(H, y) * eight[1] + y**2 * H)


def f8(t, z):
    X, V = z
    return [V, X - X**3 - V * (V * V / 2 + X**4 / 4 - X * X / 2)]


sol = solve_ivp(f8, (0, 100), [0.0, 1.0], rtol=1e-11, atol=1e-13, t_eval=np.linspace(0, 100, 10001))
X, V = sol.y
Hs = V * V / 2 + X**4 / 4 - X * X / 2
assert np.all(Hs > 0) and np.all(np.diff(Hs) <= 1e-10) and Hs[-1] < 1e-2
late = sol.t > 30
assert X[late].max() > math.sqrt(2) and X[late].min() < -math.sqrt(2)

# ---- 3次元のトーラス上の流れ ----
X3, Y3, Z3 = sp.symbols("X Y Z", real=True)
rho = sp.sqrt(X3**2 + Y3**2)
g3 = [-al * Z3 * X3 / rho - Y3, -al * Z3 * Y3 / rho + X3, al * (rho - 2)]
tor = (rho - 2)**2 + Z3**2
zero(sum(sp.diff(tor, w_) * gi for w_, gi in zip((X3, Y3, Z3), g3)))

print("check_ch09: all assertions passed")
sys.exit(0)
