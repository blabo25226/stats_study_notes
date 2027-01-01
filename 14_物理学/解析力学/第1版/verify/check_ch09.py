"""第9章（ハミルトン形式）の本文と解答の式・数値の検算。

使い方: python check_ch09.py   （不一致があれば AssertionError で非0終了。乱数は種を固定）
証明の代わりにはならない。式の計算、反例、代入した数値だけを確かめる。
"""
import math

import numpy as np
import sympy as sp
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq

count = 0


def ok(name, cond):
    global count
    assert bool(cond), f"NG: {name}"
    count += 1
    print(f"ok  {name}")


def zero(name, expr):
    ok(name, sp.simplify(sp.expand_trig(sp.expand(expr))) == 0 or sp.simplify(expr) == 0)


def near(name, a, b, rel=1e-2):
    ok(f"{name}: {a:.6g} ~ {b:.6g}", abs(a - b) <= rel * abs(b))


t = sp.symbols("t", real=True)
m, g, l, k, c, M = sp.symbols("m g l k c M", positive=True)
x, y, v, p, r, th = sp.symbols("x y v p r theta", real=True)

# ---- 9.1 針金の上のビーズ ----
mu = m * (1 + x**2 / l**2)
L = mu * v**2 / 2 - m * g * x**2 / (2 * l)
H = p**2 / (2 * mu) + m * g * x**2 / (2 * l)
zero("針金 H=pv-L", (p * v - L).subs(v, p / mu) - H)
zero("針金 dH/dx=-dL/dx", sp.diff(H, x) + sp.diff(L, x).subs(v, p / mu))
acc = -((x / l**2) * v**2 + (g / l) * x) / (1 + x**2 / l**2)
zero("針金 加速度", sp.diff(mu * v, x) * v + mu * acc - sp.diff(L, x))
E = sp.symbols("E", positive=True)
xs, ps = sp.sqrt(2 * E) * sp.sin(t), sp.sqrt(1 + 2 * E * sp.sin(t) ** 2) * sp.sqrt(2 * E) * sp.cos(t)
zero("図の等高線", H.subs({m: 1, g: 1, l: 1}).subs({p: ps, x: xs}) - E)
near("針金 H", 0.020 * 9.8 * 0.10, 0.0196)
near("針金 底の p", math.sqrt(2 * 0.020 * 0.0196), 0.028)
near("針金 底の速さ", 0.028 / 0.020, 1.4)
arc = sp.sqrt(1 + x**2 / l**2)  # x が 1 増える間に針金に沿って進む長さ
zero("針金 p = 倍率 x 針金に沿った運動量", mu * v - arc * (m * arc * v))

# ---- 命題9.2(3)、反例9.3 ----
rng = np.random.default_rng(20261224)
G = rng.normal(size=(3, 3)); MM = G @ G.T + np.eye(3); a = rng.normal(size=3); U0 = 0.7
P = rng.normal(size=3); vv = np.linalg.solve(MM, P - a)
ok("2次の L の H", abs(P @ vv - (vv @ MM @ vv / 2 + a @ vv - U0) - ((P - a) @ np.linalg.solve(MM, P - a) / 2 + U0)) < 1e-12)
v1, v2 = sp.symbols("v1 v2", real=True); kk = sp.symbols("k", integer=True)
LL = sp.exp(v1) * sp.cos(v2)
p1, p2 = sp.diff(LL, v1), sp.diff(LL, v2)
zero("反例 det", sp.hessian(LL, (v1, v2)).det() + sp.exp(2 * v1))
zero("反例 同じ p (1)", p1.subs(v2, v2 + 2 * sp.pi * kk) - p1)
zero("反例 同じ p (2)", p2.subs(v2, v2 + 2 * sp.pi * kk) - p2)
zero("反例 枝の値", p1 * v1 + p2 * (v2 + 2 * sp.pi * kk) - LL - (p1 * (v1 - 1) + p2 * (v2 + 2 * sp.pi * kk)))

# ---- 手で引くばね ----
V0, xi = sp.symbols("V0 xi", real=True)
Lx = m * v**2 / 2 - k * (V0 * t - x) ** 2 / 2
Hx = (p * v - Lx).subs(v, p / m)
Lxi = m * (v + V0) ** 2 / 2 - k * xi**2 / 2
Hxi = (p * v - Lxi).subs(v, p / m - V0)
zero("ばね H'=H-V0 p", Hxi.subs(xi, x - V0 * t) - (Hx - V0 * p))
zero("ばね H'の形", Hxi - (p**2 / (2 * m) - V0 * p + k * xi**2 / 2))
om = 10.0
s = solve_ivp(lambda tt, z: [z[1], 100 * (0.5 * tt - z[0])], (0, math.pi / om), [0, 0], rtol=1e-11, atol=1e-13)
near("ばね 自然長に戻った時の p", s.y[1, -1], 1.0, 1e-6)
near("ばね その時の xi=0", 1 + s.y[0, -1] - 0.5 * math.pi / om, 1.0, 1e-6)
near("ばね その時の H", s.y[1, -1] ** 2 / 2 + 50 * (0.5 * math.pi / om - s.y[0, -1]) ** 2, 0.50, 1e-6)
s = solve_ivp(lambda tt, z: [z[1], 100 * (0.5 * tt - z[0]), 100 * (0.5 * tt - z[0]) * 0.5], (0, 2 * math.pi / om), [0, 0, 0],
              rtol=1e-11, atol=1e-13, dense_output=True)
near("ばね 半周期までの手の仕事", s.sol(math.pi / om)[2], 0.50, 1e-6)
ok("ばね 1周期後は p=0", abs(s.y[1, -1]) < 1e-8)
ok("ばね 半周期まで伸びている", all(0.5 * tt - s.sol(tt)[0] > 0 for tt in np.linspace(0.01, 0.99, 50) * math.pi / om))
zero("ばね xi=0 での p", sp.prod([p - rt for rt in sp.solve(Hxi.subs(xi, 0), p)]) - p * (p - 2 * m * V0))
zero("ばね H' と第4章の h'", Hxi.subs(p, m * (v + V0)) - (m * v**2 / 2 + k * xi**2 / 2 - m * V0**2 / 2))

# ---- 中心力・荷電粒子・相対論的粒子 ----
near("ばね 楕円の面積", math.pi * math.sqrt(2 * 0.5 / 100) * math.sqrt(2 * 0.5), 0.314)
near("円板 0.40m", 0.040**2 / (2 * 0.10 * 0.40**2), 0.050)
near("円板 0.20m", 0.040**2 / (2 * 0.10 * 0.20**2), 0.20)
near("円板 手の仕事", 0.10 * (2.0**2 - 1.0**2) / 2, 0.20 - 0.050)  # PH1 例題3.2 の速さ 1.0 -> 2.0 m/s
E_eps = sp.symbols("e", positive=True)
zero("ばね 楕円の面積を E で微分すると周期", sp.diff(sp.pi * sp.sqrt(2 * E_eps / k) * sp.sqrt(2 * m * E_eps), E_eps) - 2 * sp.pi * sp.sqrt(m / k))
qe, B, mp = 1.60e-19, 0.50, 1.67e-27
near("qB x 1m", qe * B, 8.0e-20)
near("比 48倍", qe * B / (mp * 1e6), 48)
vx, vy, vz = sp.symbols("vx vy vz", real=True); V = sp.Matrix([vx, vy, vz])
n2 = V.dot(V); gam = 1 / sp.sqrt(1 - n2 / c**2)
Lr = -m * c**2 * sp.sqrt(1 - n2 / c**2)
Hs = sp.hessian(Lr, (vx, vy, vz)) - m * (gam * sp.eye(3) + gam**3 * V * V.T / c**2)
ok("相対論 ヘッセ行列", sp.simplify(Hs) == sp.zeros(3, 3))
Hr = sp.sqrt(m**2 * c**4 + p**2 * c**2)
g1 = 1 / sp.sqrt(1 - v**2 / c**2)
ok("相対論 H", sp.simplify((m * g1 * v * v + m * c**2 / g1) - m * g1 * c**2) == 0
   and sp.simplify(m**2 * c**4 + (m * g1 * v) ** 2 * c**2 - (m * g1 * c**2) ** 2) == 0)
zero("相対論 低速の展開", sp.series(Hr, p, 0, 6).removeO() - (m * c**2 + p**2 / (2 * m) - p**4 / (8 * m**3 * c**2)))
near("電子 mc^2", 9.11e-31 * 9e16, 8.2e-14)
near("p=mc の速さ", 1 / math.sqrt(2), 0.71); near("p=3mc の速さ", 3 / math.sqrt(10), 0.95)

# ---- ラウス関数（球面振り子） ----
J, thd, phd = sp.symbols("J thetadot phidot", real=True)
Ls = m * l**2 / 2 * (thd**2 + sp.sin(th) ** 2 * phd**2) + m * g * l * sp.cos(th)
W = J / (m * l**2 * sp.sin(th) ** 2)
Rs = Ls.subs(phd, W) - J * W
zero("球面振り子 R", Rs - (m * l**2 * thd**2 / 2 - (J**2 / (2 * m * l**2 * sp.sin(th) ** 2) - m * g * l * sp.cos(th))))
zero("球面振り子 dR/dtheta=dL/dtheta", sp.diff(Rs, th) - sp.diff(Ls, th).subs(phd, W))
wrong = sp.diff(Ls.subs(phd, W), th)  # L に代入しただけの式の力
zero("球面振り子 誤った式", wrong + J**2 * sp.cos(th) / (m * l**2 * sp.sin(th) ** 3) + m * g * l * sp.sin(th))
wf = sp.lambdify(th, wrong.subs({m: 1, g: 1, l: 1, J: sp.sqrt(sp.Rational(1, 5))}))
ok("球面振り子 誤った式は90度以下でいつも負", all(wf(math.radians(d)) < 0 for d in np.linspace(0.5, 90, 180)))

# ---- 特異な例 ----
kap = sp.symbols("kappa", positive=True)
X, Y = sp.Function("X")(t), sp.Function("Y")(t)
EL = lambda Lag, Z_: sp.diff(sp.diff(Lag, sp.diff(Z_, t)), t) - sp.diff(Lag, Z_)
Utest = {"2次": k * (x**2 + 3 * y**2) / 2 + k * x * y, "一般": sp.sin(x) * sp.exp(y) + x**3 * y}  # 具体的な U で、U の項と符号まで見る
for nm, U_ in Utest.items():
    on = {x: X, y: Y}
    Ld_ = kap * X * sp.diff(Y, t) - U_.subs(on)
    zero(f"ドリフト x 式（{nm}）", EL(Ld_, X) + (kap * sp.diff(Y, t) - sp.diff(U_, x).subs(on)))
    zero(f"ドリフト y 式（{nm}）", EL(Ld_, Y) - (kap * sp.diff(X, t) + sp.diff(U_, y).subs(on)))
    Lm = m * (sp.diff(X, t) ** 2 + sp.diff(Y, t) ** 2) / 2 + Ld_
    zero(f"m を残した式 x（{nm}）", EL(Lm, X) - (m * sp.diff(X, t, 2) + sp.diff(U_, x).subs(on) - kap * sp.diff(Y, t)))
    zero(f"m を残した式 y（{nm}）", EL(Lm, Y) - (m * sp.diff(Y, t, 2) + sp.diff(U_, y).subs(on) + kap * sp.diff(X, t)))
near("E/B", 1.0e3 / 0.50, 2.0e3)

# ---- A1 ----
near("A1 p", math.sqrt(2 * 0.05 * 0.49), 0.2214, 1e-3); near("A1 速さ", 0.22136 / 0.10, math.sqrt(4.9), 1e-3)
# ---- A2 ----
pp = sp.symbols("pp", positive=True)
zero("A2(a)", (pp * v - v**4 / 4).subs(v, pp ** sp.Rational(1, 3)) - sp.Rational(3, 4) * pp ** sp.Rational(4, 3))
zero("A2(b)", (p * v + sp.sqrt(1 - v**2)).subs(v, p / sp.sqrt(1 + p**2)) - sp.sqrt(1 + p**2))
q1, q2, sg = sp.symbols("q1 q2 s", real=True)
zero("A2(c) 停留値", (q1 * v1 + q2 * v2 - v1 * v2).subs({v1: q2, v2: q1}) - q1 * q2)
zero("A2(e)", (q1 * v1 + q2 * v2 - v1 * v2).subs({v1: sg, v2: -sg}) - (sg * (q1 - q2) + sg**2))
# ---- A3 ----
rho = mp * 1e6 / (qe * B); near("A3 半径", rho, 2.1e-2)
wc = qe * B / mp
s = solve_ivp(lambda tt, z: [z[2], z[3], wc * z[3], -wc * z[2]], (0, math.pi / 2 / wc), [0, 0, 1e6, 0], rtol=1e-11, atol=1e-12)
xe, ye, ue, we = s.y[:, -1]
near("A3 位置 x", xe, rho, 1e-6); near("A3 位置 y", ye, -rho, 1e-6)
ok("A3 p=0", abs(mp * we + qe * B * xe) < 1e-6 * mp * 1e6 and abs(ue) < 1)
near("A3 p'x", mp * ue - qe * B / 2 * ye, 8.35e-22, 1e-4); near("A3 p'y", mp * we + qe * B / 2 * xe, -8.35e-22, 1e-4)
near("A3 H", (qe * B * xe) ** 2 / 2 / mp, 8.35e-16, 1e-4)
# ---- A4 ----
b, T, Pc, ep = sp.symbols("b T P epsilon", positive=True)
zero("A4(1)", (Pc * b - Pc**2 * T / (2 * m)).subs(Pc, m * b / T) - m * b**2 / (2 * T))
zero("A4(2)", sp.integrate(sp.expand(m / 2 * (b / T + ep * sp.pi / T * sp.cos(sp.pi * t / T)) ** 2), (t, 0, T)) - (m * b**2 / (2 * T) + m * sp.pi**2 * ep**2 / (4 * T)))
# ---- B1 ----
Mm = sp.Matrix([[M + m, m * l * sp.cos(th)], [m * l * sp.cos(th), m * l**2]])
px, pt = sp.symbols("p_x p_theta", real=True); Pv = sp.Matrix([px, pt])
zero("B1 det", Mm.det() - m * l**2 * (M + m * sp.sin(th) ** 2))
HB = (m * l**2 * px**2 - 2 * m * l * sp.cos(th) * px * pt + (M + m) * pt**2) / (2 * m * l**2 * (M + m * sp.sin(th) ** 2))
zero("B1 H", (Pv.T * Mm.inv() * Pv)[0] / 2 - HB)
xdB = -m * l * sp.cos(th) * thd / (M + m)  # p_x = 0 での台車の速度
zero("B1 theta=0 での水平の速さは M/(M+m) 倍", xdB.subs(th, 0) + l * thd - l * thd * M / (M + m))
zero("B1 theta=0 での運動エネルギーは M/(M+m) 倍", ((M + m) * xdB**2 / 2 + m * l * xdB * thd * sp.cos(th) + m * l**2 * thd**2 / 2).subs(th, 0) - m * l**2 * thd**2 / 2 * M / (M + m))
near("B1 周期", 2 * math.pi / math.sqrt(0.5 * 9.8 / 0.15), 1.099, 1e-3); near("B1 固定", 2 * math.pi / math.sqrt(19.6), 1.419, 1e-3)
# ---- B2 ----
a0 = sp.symbols("a0", real=True)
L1, L2 = m * (v + a0 * t) ** 2 / 2, m * v**2 / 2 - m * a0 * x
F = m * a0 * t * x + m * a0**2 * t**3 / 6
zero("B2 F", L1 - L2 - (sp.diff(F, x) * v + sp.diff(F, t)))
H1 = (p * v - L1).subs(v, p / m - a0 * t); zero("B2 H1", H1 - (p**2 / (2 * m) - a0 * t * p))
zero("B2 H1=H2-F_t", H1.subs(p, m * (v + a0 * t)) - (m * v**2 / 2 + m * a0 * x - sp.diff(F, t)))
# ---- B3 ----
F0 = sp.symbols("F0", positive=True); tp = sp.symbols("tp", positive=True)
xB = c / F0 * (sp.sqrt(m**2 * c**2 + F0**2 * tp**2) - m * c)
zero("B3 v", sp.diff(xB, tp) - c * F0 * tp / sp.sqrt(m**2 * c**2 + F0**2 * tp**2))
zero("B3 H 一定", sp.sqrt(m**2 * c**4 + F0**2 * tp**2 * c**2) - F0 * xB - m * c**2)
zero("B3 短時間", sp.limit(xB / tp**2, tp, 0) - F0 / (2 * m))
zero("B3 長時間", sp.limit(xB - c * tp, tp, sp.oo) + m * c**2 / F0)
near("B3 時刻", 9.11e-31 * 3e8 / 1.6e-13, 1.708e-9, 1e-3); near("B3 距離", 9.11e-31 * 9e16 / 1.6e-13 * (math.sqrt(2) - 1), 0.2123, 1e-3)
near("B3 約1.4倍", 1.0 / (1 / math.sqrt(2)), 1.4, 2e-2)
# ---- B4 ----
rp = sp.symbols("rp", positive=True); Jp = sp.symbols("Jp", positive=True)
Ueff = Jp**2 / (2 * m * rp**2) + k * rp**2 / 2; r0 = (Jp**2 / (m * k)) ** sp.Rational(1, 4)
zero("図 有効ポテンシャル（r0 と k r0^2/2 を単位）", Ueff.subs(rp, r0 * x) / (k * r0**2 / 2) - (x**2 + 1 / x**2))
near("図 往復の端", (1.618**2 + 1 / 1.618**2 + 0.618**2 + 1 / 0.618**2) / 2, 3, 1e-3)
zero("B4 つり合い", sp.diff(Ueff, rp).subs(rp, r0)); zero("B4 4k", sp.diff(Ueff, rp, 2).subs(rp, r0) - 4 * k)
near("B4 r0", (0.040**2 / 0.25) ** 0.25, 0.2828, 1e-3); near("B4 角速度", 0.040 / 0.10 / math.sqrt(6.4e-3), 5.0, 1e-6)
# ---- B5 ----
lam, eps = sp.symbols("lambda epsilon", positive=True)
Ux = m * sp.diff(X, t, 2) - (kap * sp.diff(Y, t) - k * X); Uy = m * sp.diff(Y, t, 2) + kap * sp.diff(X, t) + k * Y
Z = X + sp.I * Y
zero("B5 複素の式", Ux + sp.I * Uy - (m * sp.diff(Z, t, 2) + sp.I * kap * sp.diff(Z, t) + k * Z))
LB = m * (sp.diff(X, t) ** 2 + sp.diff(Y, t) ** 2) / 2 + kap * X * sp.diff(Y, t) - k * (X**2 + Y**2) / 2
zero("B5 x の EL", sp.diff(sp.diff(LB, sp.diff(X, t)), t) - sp.diff(LB, X) - Ux)
zero("B5 y の EL", sp.diff(sp.diff(LB, sp.diff(Y, t)), t) - sp.diff(LB, Y) - Uy)
for sgn, target in ((1, eps * (1 - eps)), (-1, -(1 + eps))):  # 単位 kappa/m
    root = (-1 + sgn * sp.sqrt(1 + 4 * eps)) / 2
    order = 3 if sgn == 1 else 2
    zero(f"B5 lambda {sgn:+d}", sp.series(root, eps, 0, order).removeO() - sp.expand(target))
near("B5 1%", 0.01 / ((-1 + math.sqrt(1.04)) / 2) - 1, 0.0099, 2e-2)
for mm in (1e-2, 1e-3, 1e-4):  # kappa=k=1, z0=1, w=1
    lp, lm = (-1 + math.sqrt(1 + 4 * mm)) / (2 * mm), (-1 - math.sqrt(1 + 4 * mm)) / (2 * mm)
    cm = (1 - 1j * lp) / (1j * (lm - lp)); tt = np.linspace(0, 5, 20001)
    d = np.max(abs((1 - cm) * np.exp(1j * lp * tt) + cm * np.exp(1j * lm * tt) - np.exp(1j * tt)))
    ok(f"B5 位置の差 {d:.2e} は O(m)、速い速度 {abs(lm*cm):.3f} は残る", d < 10 * mm and abs(abs(lm * cm) - math.sqrt(2)) < 5 * mm)
# ---- C1 ----
w, A = sp.symbols("omega A", positive=True); et, ze, etd = sp.symbols("eta zeta etadot", real=True)
zero("C1(2)", ze * etd - ze**2 / (2 * m) - (m * etd**2 / 2 - (ze - m * etd) ** 2 / (2 * m)))
q_, p_ = A * sp.sin(w * t), m * w * A * sp.cos(w * t)
SH = sp.integrate(sp.simplify(p_ * sp.diff(q_, t) - p_**2 / (2 * m) - m * w**2 * q_**2 / 2), (t, 0, T))
zero("C1(5)", SH - m * w * A**2 * sp.sin(2 * w * T) / 4)
v0 = sp.symbols("v0", positive=True)
zero("C1(5) 極限", sp.limit(m * v0**2 * sp.sin(2 * w * T) / (4 * w), w, 0) - m * v0**2 * T / 2)
# ---- C2 ----
qq, BB, E0, py, dl, yc, rh = sp.symbols("q B E_0 p_y delta y_c rho", positive=True)
H2 = (px**2 + (py - qq * BB * x) ** 2) / (2 * m) - qq * E0 * x
wcs = qq * BB / m; xc = py / (qq * BB) + m * E0 / (qq * BB**2); Cc = -E0 * py / BB - m * E0**2 / (2 * BB**2)
zero("C2(2)", H2 - (px**2 / (2 * m) + m * wcs**2 * (x - xc) ** 2 / 2 + Cc))
xt = xc + rh * sp.cos(wcs * t + dl); yt = yc - E0 * t / BB - rh * sp.sin(wcs * t + dl)
zero("C2 運動 x", m * sp.diff(xt, t, 2) - qq * (E0 + BB * sp.diff(yt, t))); zero("C2 運動 y", m * sp.diff(yt, t, 2) + qq * BB * sp.diff(xt, t))
zero("C2 p_y", m * sp.diff(yt, t) + qq * BB * xt - py)
chi = sp.Function("chi")(x, y); P1, P2 = sp.symbols("P1 P2", real=True)
Hg = H2.subs({px: P1 - qq * sp.diff(chi, x), py: P2 - qq * sp.diff(chi, y)}, simultaneous=True)
xd, yd = px / m, (py - qq * BB * x) / m
back = {P1: px + qq * sp.diff(chi, x), P2: py + qq * sp.diff(chi, y)}
for nm, var, pd in (("x", x, -sp.diff(H2, x)), ("y", y, sp.Integer(0))):
    ppd = pd + qq * (sp.diff(chi, var, x) * xd + sp.diff(chi, var, y) * yd)
    zero(f"C2(5) p'_{nm}", ppd + sp.diff(Hg, var).subs(back, simultaneous=True))
# ---- C3 ----
u1, s1 = sp.symbols("u1", real=True), sp.symbols("s1", positive=True)
Lt = -m * c * sp.sqrt(c**2 * s1**2 - u1**2)
pX, pT = sp.diff(Lt, u1), sp.diff(Lt, s1)
zero("C3(4)", pT**2 - m**2 * c**4 - pX**2 * c**2); zero("C3(2) 同次", u1 * pX + s1 * pT - Lt)
zero("C3(2) det", sp.hessian(Lt, (u1, s1)).det())
Q, D = sp.symbols("Q D", positive=True)  # Q=|q'|, D=E-U
R_ = (m * Q**2 / (2 * s1) + D * s1).subs(s1, Q * sp.sqrt(m / (2 * D)))
zero("C3(5)", R_ - sp.sqrt(2 * m * D) * Q)
# ---- D1 ----
hf = lambda u: 0.75 * u**4 - 0.5 * u**2
vs = 1 / math.sqrt(3)
near("D1 p*", vs - vs**3, 2 / (3 * math.sqrt(3)), 1e-12)
near("D1 q_end", math.sqrt(2 * (0.25 - hf(vs))), math.sqrt(2 / 3), 1e-12)
# v=1-s^2 と置いて端の特異性を除く
Tq = quad(lambda s_: (3 * (1 - s_**2) ** 2 - 1) * 2 * s_ / math.sqrt(2 * (0.25 - hf(1 - s_**2))) if s_ > 1e-9 else 2 * 2 / math.sqrt(4), 0, math.sqrt(1 - vs))[0]
near("D1 時刻", Tq, 0.8949, 2e-4)
u = -2 / math.sqrt(3); near("D1 p を保つ枝", u**3 - u, -(vs - vs**3), 1e-12); near("D1 そこでの h", hf(u) + 1 / 3, 1.0, 1e-12)
# h を保つ枝: hf(u)=-1/12 は (u^2-1/3)^2=0
zero("D1 h を保つ枝", sp.Rational(3, 4) * v**4 - v**2 / 2 + sp.Rational(1, 12) - sp.Rational(3, 4) * (v**2 - sp.Rational(1, 3)) ** 2)
h0 = hf(1.5); near("D1 h", h0, 2.67, 2e-3); near("D1 跳ぶ場所", math.sqrt(2 * (h0 - 0.25)), 2.20, 1e-3)
quarter = quad(lambda u_: (3 * u_**2 - 1) / math.sqrt(2 * (h0 - hf(u_))), 1, 1.5, points=[1.5], limit=200)[0]
# 直接の時間発展: (3v^2-1) dv/dt=-q, dq/dt=v を v=1 まで
ev = lambda tt, z: z[1] - 1; ev.terminal = True
s = solve_ivp(lambda tt, z: [z[1], -z[0] / (3 * z[1] ** 2 - 1)], (0, 20), [0, 1.5], events=ev, rtol=1e-11, atol=1e-12)
print("   4分の1周期", quarter, s.t[-1], "周期", 4 * s.t[-1])
near("D1 4分の1周期 求積と時間発展", quarter, s.t[-1], 1e-5)
near("D1 周期", 4 * s.t[-1], 6.46, 2e-3)
print(f"すべて一致（{count} 項目）")
