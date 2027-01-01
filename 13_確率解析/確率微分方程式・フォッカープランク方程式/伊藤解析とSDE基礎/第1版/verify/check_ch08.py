"""第8章の本文と解答の恒等式・数値を確かめる。不一致なら非0で終わる。"""
import math
import sys

import numpy as np
import sympy as sp
from scipy.integrate import quad

fails = []


def check(name, cond):
    print(("OK  " if cond else "NG  ") + name)
    if not cond:
        fails.append(name)


def zero(e):
    return sp.simplify(e) == 0


x, y, z, t, a, th, s, mu, l, r, R = sp.symbols("x y z t a theta s mu l r R")

# OU: 平均2乗の式、後退方程式、前進方程式
u = x**2 * sp.exp(-2 * th * t) + s**2 / (2 * th) * (1 - sp.exp(-2 * th * t))
check("OU backward", zero(sp.diff(u, t) - (-th * x * sp.diff(u, x) + s**2 / 2 * sp.diff(u, x, 2))))
m = x * sp.exp(-th * t)
v = s**2 / (2 * th) * (1 - sp.exp(-2 * th * t))
p = sp.exp(-(y - m)**2 / (2 * v)) / sp.sqrt(2 * sp.pi * v)
check("OU forward", zero((sp.diff(p, t) - th * sp.diff(y * p, y) - s**2 / 2 * sp.diff(p, y, 2)) / p))
ps = sp.exp(-th * y**2 / s**2)
check("OU zero flux", zero(-th * y * ps - sp.diff(s**2 * ps, y) / 2))

# 区間のブラウン運動
ui = (y - l) * (r - y) / s**2
check("interval mean", zero(s**2 / 2 * sp.diff(ui, y, 2) + 1) and zero(ui.subs(y, l)) and zero(ui.subs(y, r)))
# ドリフトのある (-1,1)
ud = (1 - y) / mu - 2 / mu * (sp.exp(-2 * mu * y) - sp.exp(-2 * mu)) / (sp.exp(2 * mu) - sp.exp(-2 * mu))
check("drift ODE", zero(sp.diff(ud, y, 2) / 2 + mu * sp.diff(ud, y) + 1))
check("drift boundary", zero(ud.subs(y, 1)) and zero(sp.simplify(ud.subs(y, -1))))
# 尺度関数を使う第3章の結果との一致
phi = lambda z_: math.exp(-2 * 0.7 * z_)
x0 = 0.3
pb = (phi(x0) - phi(-1)) / (phi(1) - phi(-1))
check("drift vs ch03", abs((-1 + 2 * pb - x0) / 0.7 - float(ud.subs({mu: 0.7, y: x0}))) < 1e-12)
for mm in (1, 2):
    f = sp.lambdify(y, ud.subs(mu, mm), "math")
    check(f"drift positive mu={mm}", all(f(k / 20) > 0 for k in range(-19, 20)))
# 球
for d in (1, 2, 3, 5):
    ys = sp.symbols(f"y0:{d}")
    ub = (R**2 - sum(q**2 for q in ys)) / d
    check(f"ball d={d}", zero(sum(sp.diff(ub, q, 2) for q in ys) / 2 + 1))

# 回転の例: L r^2 = 0
y1, y2 = sp.symbols("y1 y2")
J = sp.Matrix([-y2, y1])
amat = J * J.T
r2 = y1**2 + y2**2
Y = [y1, y2]
Lr = sum(-Y[i] / 2 * sp.diff(r2, Y[i]) for i in range(2)) + sum(amat[i, j] * sp.diff(r2, Y[i], Y[j]) for i in range(2) for j in range(2)) / 2
check("rotation L r^2 = 0", zero(Lr))

# A1
pp = sp.symbols("p", positive=True)
yy = sp.symbols("yy", positive=True)
c = pp * mu + pp * (pp - 1) * s**2 / 2
check("A1 generator", zero(mu * yy * sp.diff(yy**pp, yy) + s**2 * yy**2 / 2 * sp.diff(yy**pp, yy, 2) - c * yy**pp))
# A2
check("A2", (0 + 1) * (3 - 0) / 4 == 0.75 and (0 + 1) / 4 == 0.25)
# B1
ub1 = 2 * sp.log(y) - 2 * sp.log(4) / 3 * (y - 1)
check("B1 ODE", zero(y**2 / 2 * sp.diff(ub1, y, 2) + 1) and zero(ub1.subs(y, 1)) and zero(sp.expand_log(ub1.subs(y, 4), force=True)))
check("B1 value", zero(sp.expand_log(ub1.subs(y, 2) - sp.Rational(2, 3) * sp.log(2), force=True)))
check("B1 table", round(0.3010 * 2.3026, 4) == 0.6931 and round(2 * 0.6931 / 3, 3) == 0.462 and abs(2 * math.log(2) / 3 - 0.462) < 5e-4)
# C1
vv = y**4 / 3 - 2 * a**2 * y**2 + sp.Rational(5, 3) * a**4
uu = a**2 - y**2
check("C1 v", zero(sp.diff(vv, y, 2) + 4 * uu) and zero(vv.subs(y, a)) and zero(vv.subs(y, -a)))
F = vv + 2 * t * uu + t**2
check("C1 F", zero(sp.diff(F, t) + sp.diff(F, y, 2) / 2))
check("C1 var", zero(vv.subs(y, 0) - (uu.subs(y, 0))**2 - sp.Rational(2, 3) * a**4))

# C2: Green 関数
g = lambda q: math.exp(-q * q) * (1 + math.sin(3 * q))


def G(n, x_, y_):
    return 2 * (min(x_, y_) + n) * (1 - max(x_, y_)) / (n + 1)


for n in (3, 10):
    w = lambda x_: quad(lambda q: G(n, x_, q) * g(q), -n, 1, points=[x_], limit=200)[0]
    h = 1e-3
    for x_ in (-1.0, 0.0, 0.5):
        d2 = (w(x_ + h) - 2 * w(x_) + w(x_ - h)) / h**2
        check(f"C2 green ODE n={n} x={x_}", abs(d2 / 2 + g(x_)) < 1e-4)
    check(f"C2 green boundary n={n}", abs(w(-n)) < 1e-10 and abs(w(1.0)) < 1e-10)
    check(f"C2 green bound n={n}", all(G(n, 0, q) <= 2 + 1e-12 for q in np.linspace(-n, 1, 500)))

# 出る時刻の平均の有限性の上界（b=0.5, a=1 の区間）
lam, B, mlo, Mhi = 1.0, 0.5, -1.0, 1.0
gam = 2 * (B + 1) / lam  # 本文の beta
C = (math.exp(gam * Mhi) - math.exp(gam * mlo)) / (gam * math.exp(gam * mlo))
exact = max(float(ud.subs({mu: 0.5, y: k / 10})) for k in range(-9, 10))
check("lemma bound holds", exact <= C)

# 指数時刻の例: f=cos（有界な滑らかな関数）で λR f = f(0)+R(f''/2)
lm = 1.7
lhs = quad(lambda s_: lm * math.exp(-lm * s_) * math.exp(-s_ / 2), 0, np.inf)[0]
rhs = 1 + quad(lambda s_: math.exp(-lm * s_) * (-0.5) * math.exp(-s_ / 2), 0, np.inf)[0]
check("exp time identity", abs(lhs - rhs) < 1e-9)

# 反例（台の条件を外す）: X=1/|z+W'|（3次元）, f(y)=y。1/|y| は調和で |grad|^2=X^4、E X_1 < x
q = sp.symbols("q1 q2 q3")
inv = 1 / sp.sqrt(sum(qq**2 for qq in q))
check("1/R harmonic", zero(sum(sp.diff(inv, qq, 2) for qq in q)))
check("1/R diffusion coefficient", zero(sum(sp.diff(inv, qq)**2 for qq in q) - inv**4))
for x_ in (0.5, 1.0, 3.0):
    rr = 1 / x_
    # |z+W_1| (|z|=rr) の密度は (ρ/rr)(φ(ρ-rr)-φ(ρ+rr))。E[1/ρ] を直接積分する
    phi1 = lambda q_: math.exp(-q_ * q_ / 2) / math.sqrt(2 * math.pi)
    ex = quad(lambda p_: (phi1(p_ - rr) - phi1(p_ + rr)) / rr, 0, np.inf)[0]
    check(f"E 1/R_1 < x (x={x_})", ex < x_ - 1e-4 and abs(ex - x_ * math.erf(rr / math.sqrt(2))) < 1e-9)

# 図8.2の説明: 左端の近くでは μ=0 より長く、中央と右寄りでは短い。最大点は左へ移る
udf = {mm: sp.lambdify(y, ud.subs(mu, mm), "math") for mm in (1, 2)}
grid = np.linspace(-0.999, 0.999, 1999)
peaks = []
for mm, f in udf.items():
    check(f"fig: longer near left end mu={mm}", f(-0.99) > 1 - 0.99**2 and f(-0.9) > 1 - 0.9**2)
    check(f"fig: shorter at center/right mu={mm}", all(f(k / 20) < 1 - (k / 20)**2 for k in range(0, 20)))
    peaks.append(grid[int(np.argmax([f(g_) for g_ in grid]))])
check("fig: peak moves left", peaks[1] < peaks[0] < -0.2)

# (H2) E τ_D<∞ を外す例: τ=∞ の道に h(0)=c を入れると u(x) に戻る
cc = sp.symbols("c")
check("infinite exit reading", zero(x * 1 + cc * (1 - x) - (cc + (1 - cc) * x)))

sys.exit(1 if fails else 0)
