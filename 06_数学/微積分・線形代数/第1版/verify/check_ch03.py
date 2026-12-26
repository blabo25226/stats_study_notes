"""第3章の本文と解答の数値・恒等式・反例を確かめる。不一致なら非0で終わる。乱数は使わない。
数値は計算機で再計算する（sympy・numpy）。手計算の結果は assert で照合する。
"""
import math
import numpy as np
import sympy as sp

x, y, t, h, k, u, v, s = sp.symbols("x y t h k u v s", real=True)


def check(name, cond):
    assert cond, name
    print("ok:", name)


# 3.2 cex: x^2 y/(x^4+y^2) の方向微分は a^2/b（非線形）、f(t,t^2)=1/2
f1 = x**2 * y / (x**4 + y**2)
check("f(t,t^2)=1/2", sp.simplify(f1.subs({x: t, y: t**2})) == sp.Rational(1, 2))
check("D_(1,1)=1, D_(1,2)=1/2, D_(2,3)=4/3",
      sp.limit(f1.subs({x: t, y: t}) / t, t, 0) == 1
      and sp.limit(f1.subs({x: t, y: 2 * t}) / t, t, 0) == sp.Rational(1, 2)
      and sp.limit(f1.subs({x: 2 * t, y: 3 * t}) / t, t, 0) == sp.Rational(4, 3))

# 3.2 ex: sqrt|xy| の h=(t,t) 比
check("sqrt|xy| ratio 1/sqrt2", abs(math.sqrt(1e-6 * 1e-6) / (math.sqrt(2) * 1e-6) - 1 / math.sqrt(2)) < 1e-12)

# 3.3 cex: xy/(x^2+y^2) の偏微分が y=2x で 6/(25x)
f2 = x * y / (x**2 + y**2)
fx2 = sp.simplify(sp.diff(f2, x))
check("d_x f on y=2x equals 6/(25x)", sp.simplify(fx2.subs(y, 2 * x) - sp.Rational(6, 25) / x) == 0)

# 3.5 ex: f(x,y)=x^2 + xy の Df=(2a+b,a)
check("Df of x^2+xy", sp.diff(x**2 + x * y, x) == 2 * x + y and sp.diff(x**2 + x * y, y) == x)

# 3.7 cex(Schwarz): f=xy(x^2-y^2)/(x^2+y^2)
f3 = x * y * (x**2 - y**2) / (x**2 + y**2)
check("d_x f(0,y) = -y", sp.simplify(sp.diff(f3, x).subs(x, 0) + y) == 0)
check("d_y f(x,0) = x", sp.simplify(sp.diff(f3, y).subs(y, 0) - x) == 0)
dyx = sp.diff(sp.diff(f3, x), y)
check("d_y d_x f on x=0 is -1", sp.simplify(dyx.subs(x, 0) + 1) == 0)
check("d_y d_x f on y=x tends to 0", sp.limit(dyx.subs({x: t, y: t}), t, 0) == 0)
dxy = sp.diff(sp.diff(f3, y), x)
check("d_x d_y f on y=0 is 1", sp.simplify(dxy.subs(y, 0) - 1) == 0)

# 3.8 ex: r^2 sin(1/r) の d_x f(x,0)
f4 = (x**2) * sp.sin(1 / sp.Abs(x))
num = [float(sp.diff(f4, x).subs(x, sp.Rational(1, 10**j) * (1 if j % 2 else -1))) for j in range(2, 6)]
check("d_x f oscillates (sign changes)", min(num) < -0.5 and max(num) > 0.5)

# 3.9 chain ex
F = sp.Matrix([x * y, x + y**2]); G = sp.Matrix([u**2, u - v])
comp = G.subs({u: F[0], v: F[1]})
J = comp.jacobian([x, y]).subs({x: 1, y: 2})
chain = (G.jacobian([u, v]).subs({u: 2, v: 5}) * F.jacobian([x, y]).subs({x: 1, y: 2}))
check("chain rule example", J == chain and J == sp.Matrix([[8, 4], [1, -3]]))

# 3.10 cex(chain): |t| の 0 での左右の差商は -1 と 1（全微分可能でない）。v^2-u^2 との合成は 0
check("|t| one-sided quotients differ",
      sp.limit(sp.Abs(t) / t, t, 0, "+") == 1 and sp.limit(sp.Abs(t) / t, t, 0, "-") == -1)
for t_ in [-0.3, 0.2]:
    check(f"g(f(t))=0 at t={t_}", abs(abs(t_) ** 2 - t_ ** 2) < 1e-15)

# 3.12 taylor example f=x^2 y at (1,1)
hh1, hh2, tt = sp.symbols("h1 h2 tt", real=True)
Hz = sp.Matrix([[2 * (1 + tt * hh1) * 0 + 2 * (1 + tt * hh2), 2 * (1 + tt * hh1)], [2 * (1 + tt * hh1), 0]])
quad = (Hz * sp.Matrix([hh1, hh2])).dot(sp.Matrix([hh1, hh2]))
integ = sp.integrate((1 - tt) * quad, (tt, 0, 1))
check("Taylor integral form for x^2 y", sp.expand(integ + 2 * hh1 + hh2 - ((1 + hh1)**2 * (1 + hh2) - 1)) == 0)

# 3.15 ex ineq: operator norm of [[0,a],[b,0]] = max(|a|,|b|)
worst = 0.0
for a_ in np.linspace(-1, 1, 21):
    for b_ in np.linspace(-1, 1, 21):
        M = np.array([[0, a_], [b_, 0]])
        worst = max(worst, abs(np.linalg.norm(M, 2) - max(abs(a_), abs(b_))))
check("operator norm max rule (grid)", worst < 1e-12)

# 3.16 inverse fn cex: e^x(cos y, sin y): det = e^{2x}; f(0,0)=f(0,2π)=(1,0)
F5 = sp.Matrix([sp.exp(x) * sp.cos(y), sp.exp(x) * sp.sin(y)])
check("det = exp(2x)", sp.simplify(F5.jacobian([x, y]).det() - sp.exp(2 * x)) == 0)
check("f(0,2pi)=f(0,0)", sp.simplify(F5.subs({x: 0, y: 2 * sp.pi}) - F5.subs({x: 0, y: 0})) == sp.zeros(2, 1))

# 3.16 cex x/2 + x^2 sin(1/x): f'(x_n)=-1/2, f'(y_n)=3/2
fp = lambda z: 0.5 + 2 * z * math.sin(1 / z) - math.cos(1 / z)
for n in range(1, 6):
    xn = 1 / (2 * math.pi * n)
    yn = 1 / (2 * math.pi * n + math.pi)
    check(f"f'(x_{n})=-1/2", abs(fp(xn) + 0.5) < 1e-9)
    check(f"f'(y_{n})=3/2", abs(fp(yn) - 1.5) < 1e-9)

# 3.17 cex: x^3 の逆 x^{1/3} の 0 での差商は発散する
quot = [(10.0 ** -k_) ** (1 / 3) / 10.0 ** -k_ for k_ in (3, 6, 9)]
check("cube-root difference quotient diverges", quot[0] < quot[1] < quot[2] and quot[2] > 1e5)

# 3.18 IFT circle: phi' = -x/sqrt(1-x^2)
xx = sp.symbols("xx")
phi = sp.sqrt(1 - xx**2)
check("circle derivative", sp.simplify(sp.diff(phi, xx) + xx / phi) == 0)

# 3.18 folium phi'(3/2)=-1, and F_x=F_y=9/4
F6 = x**3 + y**3 - 3 * x * y
p0 = sp.Rational(3, 2)
check("folium F_x=F_y=9/4", sp.diff(F6, x).subs({x: p0, y: p0}) == sp.Rational(9, 4) and sp.diff(F6, y).subs({x: p0, y: p0}) == sp.Rational(9, 4))
check("folium phi'(3/2)=-1", -sp.diff(F6, x).subs({x: p0, y: p0}) / sp.diff(F6, y).subs({x: p0, y: p0}) == -1)

# 3.31 cubic M example: theta'(0)=z^3/3
th, e, z = sp.symbols("theta epsilon z", real=True)
Psi = (1 - e) * (-3 * th - th**3) + e * (z - th)**3
check("E[(X-theta)^3]=-3theta-theta^3", sp.expand(sp.Rational(1, 2) * ((-1 - th)**3 + (1 - th)**3) - (-3 * th - th**3)) == 0)
dth = -sp.diff(Psi, e).subs({th: 0, e: 0}) / sp.diff(Psi, th).subs({th: 0, e: 0})
check("theta'(0)=z^3/3", sp.simplify(dth - z**3 / 3) == 0)
# 直接の根: z=2 のとき theta ≈ 8e/3
for eps in [1e-3, 1e-4]:
    from scipy.optimize import brentq
    g = lambda q: (1 - eps) * (-3 * q - q**3) + eps * (2 - q)**3
    root = brentq(g, -0.1, 0.1)
    check(f"root slope at eps={eps}", abs(root / eps - 8 / 3) < 0.01)

# 3.32 logistic?? (平衡点) x*(mu)=sqrt(mu): derivative 1/2 at mu=1
check("x*'(1)=1/2", sp.simplify(sp.diff(sp.sqrt(sp.Symbol('m')), sp.Symbol('m')).subs(sp.Symbol('m'), 1) - sp.Rational(1, 2)) == 0)

# B3 exercise: F=x^3+xy+y^3-3, phi'(1)=-1, phi''(1)=-5/2
F7 = x**3 + x * y + y**3 - 3
fx7, fy7 = sp.diff(F7, x).subs({x: 1, y: 1}), sp.diff(F7, y).subs({x: 1, y: 1})
p1 = -fx7 / fy7
Fxx, Fxy, Fyy = sp.diff(F7, x, 2).subs({x: 1, y: 1}), sp.diff(F7, x, y).subs({x: 1, y: 1}), sp.diff(F7, y, 2).subs({x: 1, y: 1})
p2 = -(Fxx + 2 * Fxy * p1 + Fyy * p1**2) / fy7
check("B3 phi'(1)=-1", p1 == -1)
check("B3 phi''(1)=-5/2", p2 == sp.Rational(-5, 2))

# B4: T(x,y)=(0.2x+0.1y+1, -0.1x+0.3y-2). fixed point and error bound
M = sp.Matrix([[sp.Rational(1, 5), sp.Rational(1, 10)], [-sp.Rational(1, 10), sp.Rational(3, 10)]])
b = sp.Matrix([1, -2])
xs = (sp.eye(2) - M).solve(b)
check("B4 fixed point", xs == sp.Matrix([sp.Rational(50, 57), -sp.Rational(170, 57)]))
q = 0.4
T = lambda p: M * p + b
p = sp.zeros(2, 1)
ps = [p]
for _ in range(3):
    p = T(p); ps.append(p)
err3 = max(abs(float(c)) for c in (ps[3] - xs))
bound = q**3 / (1 - q) * max(abs(float(c)) for c in (ps[1] - ps[0]))
check("B4 error bound (K3)", err3 <= bound)
check("B4 q = max row sum", max(sum(abs(M[i, j]) for j in range(2)) for i in range(2)) == sp.Rational(2, 5))

# C2: Phi'(1,2)=I, Phi(x,y)=(y,x) branch derivative
Dxy = sp.Matrix([[-1, -1], [-2, -1]])
Duv_a = sp.Matrix([[1, 1], [2, 1]])
Duv_b = sp.Matrix([[1, 1], [1, 2]])
check("C2 branch 1 derivative = I", sp.simplify(-Duv_a.inv() * Dxy) == sp.eye(2))
check("C2 branch 2 derivative = swap", sp.simplify(-Duv_b.inv() * Dxy) == sp.Matrix([[0, 1], [1, 0]]))

# C3: f(x)=x+sin x; s - sin s ~ s^3/6, so s/(s - sin s) -> infinity
for s_ in [1e-2, 1e-3]:
    check(f"C3 quotient s/(s-sin s) ~ 6/s^2 at {s_}", abs((s_ / (s_ - math.sin(s_))) / (6 / s_**2) - 1) < 1e-3)

# A4: principal square root inverse
w = (1 + 2j) ** 2
check("A4 inverse formula", abs((math.sqrt((abs(w) + w.real) / 2) + 1j * w.imag / (2 * math.sqrt((abs(w) + w.real) / 2))) - (1 + 2j)) < 1e-12)

# 3.11 numerics: contraction ratio <= q and error bound (same computation as fig_ch03.py)
def fmap(p_):
    x_, y_ = p_
    return np.array([x_ + y_**2 / 2, y_ + x_**2 / 4])
w_ = np.array([0.08, 0.04]); q_ = 0.2
xs_ = np.zeros(2)
for _ in range(60):
    xs_ = xs_ - np.linalg.solve(np.array([[1, xs_[1]], [xs_[0] / 2, 1]]), fmap(xs_) - w_)
xc = np.zeros(2); ec = [np.linalg.norm(xc - xs_)]
x1n = np.linalg.norm(w_)
for n_ in range(1, 6):
    xc = xc + w_ - fmap(xc); ec.append(np.linalg.norm(xc - xs_))
ok = all(ec[n_] <= q_ * ec[n_ - 1] + 1e-13 for n_ in range(1, 6) if ec[n_ - 1] > 1e-12)
ok = ok and all(ec[n_] <= q_**n_ / (1 - q_) * x1n + 1e-13 for n_ in range(1, 6))
check("contraction criteria (ratio and bound)", ok)

# 本文の数値表（3.11節）：縮小写像の誤差、比、ニュートン法の誤差
xn_ = np.zeros(2); en_ = [np.linalg.norm(xn_ - xs_)]
for _ in range(3):
    xn_ = xn_ - np.linalg.solve(np.array([[1, xn_[1]], [xn_[0] / 2, 1]]), fmap(xn_) - w_)
    en_.append(np.linalg.norm(xn_ - xs_))
for n_, (c_, r_, m_) in enumerate([(0.0881, None, 0.0881), (0.00174, 0.020, 0.00174),
                                    (0.0000683, 0.039, 0.00000123), (0.00000269, 0.039, 3.8e-13)]):
    check(f"table row {n_}", abs(ec[n_] / c_ - 1) < 0.01 and abs(en_[n_] / m_ - 1) < 0.05
          and (r_ is None or abs(ec[n_] / ec[n_ - 1] - r_) < 0.0005))
check("example |w| and invariance", abs(x1n - 0.0894) < 5e-5 and x1n <= (1 - q_) * 0.2 and 0.2 * 0.2 + 0.16 <= 0.2 + 1e-15)

# A1
fA1 = x * y**2 / (x**2 + y**2)
check("A1 d_x f on y=2x = 12/25", sp.simplify(sp.diff(fA1, x).subs(y, 2 * x) - sp.Rational(12, 25)) == 0)
check("A1 f(t,t)=t/2", sp.simplify(fA1.subs({x: t, y: t}) - t / 2) == 0)
# A2
FA = sp.Matrix([x**2 + y, x * y]); GA = sp.Matrix([u * v, u - v**2])
check("A2 D(g o f)(1,1)", GA.subs({u: FA[0], v: FA[1]}, simultaneous=True).jacobian([x, y]).subs({x: 1, y: 1})
      == sp.Matrix([[4, 3], [0, -1]]))
# A3
fA3 = x**3 * y**2 + x * y**3
at = {x: 1, y: 2}
HA = sp.hessian(fA3, (x, y)).subs(at)
check("A3 value, gradient, Hessian", fA3.subs(at) == 12 and sp.diff(fA3, x).subs(at) == 20
      and sp.diff(fA3, y).subs(at) == 16 and HA == sp.Matrix([[24, 24], [24, 14]]))
rem = sp.Poly(sp.expand(fA3.subs({x: 1 + h, y: 2 + k}, simultaneous=True)
                        - (12 + 20 * h + 16 * k + 12 * h**2 + 24 * h * k + 7 * k**2)), h, k)
check("A3 remainder starts at degree 3", min(sum(m) for m in rem.monoms()) >= 3)
# A4
for u_, v_ in [(-3.0, 0.5), (-3.0, -0.5), (2.0, 0.0), (0.0, 1.0), (1.0, -4.0)]:
    rho = math.hypot(u_, v_); a_ = math.sqrt((rho + u_) / 2); b_ = v_ / (2 * a_)
    check(f"A4 h({u_},{v_})", a_ > 0 and abs(a_**2 - b_**2 - u_) < 1e-9 and abs(2 * a_ * b_ - v_) < 1e-9)
# B1: 原点の近くの2本の枝
xs1 = sp.symbols("xs1", real=True)
check("B1 F(x,tx)=x^2 G", sp.expand(F6.subs(y, t * x) - x**2 * (x * (1 + t**3) - 3 * t)) == 0)
G1 = x * (1 + t**3) - 3 * t
check("B1 tau'(0)=1/3", (-sp.diff(G1, x) / sp.diff(G1, t)).subs({x: 0, t: 0}) == sp.Rational(1, 3))
for x_ in [0.01, -0.01]:
    roots = sorted(np.roots([1, 0, -3 * x_, x_**3]), key=lambda r_: abs(r_))
    nreal = sum(abs(r_.imag) < 1e-12 for r_ in roots)
    check(f"B1 number of zeros at x={x_}", nreal == (3 if x_ > 0 else 1))
    small = [r_.real for r_ in roots if abs(r_.imag) < 1e-12 and abs(r_) <= abs(x_)]
    check(f"B1 branch y~x^2/3 at x={x_}", len(small) == 1 and abs(small[0] / (x_**2 / 3) - 1) < 0.01)
# B2
check("B2 cubic", sp.expand(Psi.subs(z, 2) + (th**3 - 6 * e * th**2 + (3 + 9 * e) * th - 8 * e)) == 0)
for eps in [-0.1, -0.01, 0.01, 0.1]:
    rr = [r_.real for r_ in np.roots([1, -6 * eps, 3 + 9 * eps, -8 * eps]) if abs(r_.imag) < 1e-12]
    check(f"B2 unique real root, bound at eps={eps}", len(rr) == 1 and abs(rr[0]) <= 4 * abs(eps))
# B4 の数値
check("B4 iterates", ps[1] == sp.Matrix([1, -2]) and ps[2] == sp.Matrix([1, -sp.Rational(27, 10)])
      and ps[3] == sp.Matrix([sp.Rational(93, 100), -sp.Rational(291, 100)]))
diff3 = [abs(float(c_)) for c_ in (ps[3] - xs)]
check("B4 0.213, 0.0528, 0.0725", abs(bound - 0.213) < 5e-4 and abs(diff3[0] - 0.0528) < 5e-5 and abs(diff3[1] - 0.0725) < 5e-5)
# D1
fD = x**3 - sp.Symbol("mu") * x
mu_ = sp.Symbol("mu", positive=True)
dfD = sp.diff(x**3 - mu_ * x, x)
check("D1 stability signs", sp.simplify(dfD.subs(x, 0) + mu_) == 0 and sp.simplify(dfD.subs(x, sp.sqrt(mu_)) - 2 * mu_) == 0)

# 反例（テイラー）：f''の式と、部分積分の式
fT = t**3 * sp.sin(1 / t)
f2T = 6 * t * sp.sin(1 / t) - 4 * sp.cos(1 / t) - sp.sin(1 / t) / t
check("Taylor cex f''", sp.simplify(sp.diff(fT, t, 2) - f2T) == 0)
from scipy.integrate import quad
ff = lambda a_: a_**3 * math.sin(1 / a_)
f1p = lambda a_: 3 * a_**2 * math.sin(1 / a_) - a_ * math.cos(1 / a_)
f2p = lambda a_: 6 * a_ * math.sin(1 / a_) - 4 * math.cos(1 / a_) - math.sin(1 / a_) / a_
hT, eT = 0.5, 0.01
val = quad(lambda a_: (hT - a_) * f2p(a_), eT, hT, limit=500)[0]
check("Taylor cex integration by parts", abs(val - (ff(hT) - ff(eT) - (hT - eT) * f1p(eT))) < 1e-7)

# 反例（平均値の不等式）：偏角
for e_ in [0.1, 0.9]:
    d_ = math.atan2(e_, -1) - math.atan2(-e_, -1)
    check(f"arg cex e={e_}", abs(d_ - (2 * math.pi - 2 * math.atan(e_))) < 1e-12 and d_ > 1.5 * math.pi > 2 * e_)

# 3.11節の枠: 不動点での Dg_w の作用素ノルム max(|x2*|, |x1*|/2) と、表の比 0.039
lim = max(abs(xs_[1]), abs(xs_[0]) / 2)
Dg = np.array([[0, -xs_[1]], [-xs_[0] / 2, 0]])
check("norm of Dg_w(x*) ~ 0.04", abs(np.linalg.norm(Dg, 2) - lim) < 1e-12 and abs(lim - 0.04) < 0.001
      and abs(ec[5] / ec[4] - lim) < 0.002)

# 図3.3の説明: ニュートン法の n=4,5 の誤差は倍精度の丸めの水準
xr_ = np.zeros(2); er_ = []
for _ in range(5):
    xr_ = xr_ - np.linalg.solve(np.array([[1, xr_[1]], [xr_[0] / 2, 1]]), fmap(xr_) - w_)
    er_.append(np.linalg.norm(xr_ - xs_))
check("Newton n=4,5 at rounding level", er_[3] < 1e-16 and er_[4] < 1e-16)

print("ALL CHECKS PASSED")
