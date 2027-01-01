"""第1章の数値・恒等式・有限の反例の検算。不一致なら AssertionError で非0終了する。乱数は使わない。"""
from fractions import Fraction as F

import numpy as np
import sympy as sp
from scipy.integrate import quad
from scipy.linalg import expm


def rho(t):
    return np.where(t > 0, np.exp(-1.0 / np.where(t > 0, t, 1.0)), 0.0)


def chi(r2):
    a, b = rho(1 - r2), rho(r2 - 0.25)
    return a / (a + b)


# ---- 定理1.4: 試験関数 (1-|y|^2+q(y))chi_r の最大値と Lf(0)（d=2, 3階と4階） ----
y1, y2 = sp.symbols("y1 y2")
rng_coeffs = {(3, 0): F(7), (2, 1): F(-5), (0, 4): F(9), (2, 2): F(-3)}
c0, a11, a22 = F(2), F(3), F(5)
for t in [F(1), F(20)]:
    q = sum(t * c * y1 ** i * y2 ** j / (sp.factorial(i) * sp.factorial(j)) for (i, j), c in rng_coeffs.items())
    g = 1 - y1 ** 2 - y2 ** 2 + q
    M = float(sum(abs(t * c / (sp.factorial(i) * sp.factorial(j))) for (i, j), c in rng_coeffs.items()))
    r = min(1.0, 1.0 / M)
    xs = np.linspace(-r, r, 801)
    X, Y = np.meshgrid(xs, xs)
    gf = sp.lambdify((y1, y2), g, "numpy")
    fvals = gf(X, Y) * chi((X ** 2 + Y ** 2) / r ** 2)
    assert fvals.max() <= 1 + 1e-12 and abs(gf(0.0, 0.0) - 1) < 1e-15
    D = lambda i, j: sp.diff(g, y1, i, y2, j).subs({y1: 0, y2: 0})
    Lf = c0 * D(0, 0) + (a11 / 2) * D(2, 0) + (a22 / 2) * D(0, 2) + sum(c * D(i, j) for (i, j), c in rng_coeffs.items())
    assert Lf == c0 - (a11 + a22) + t * sum(c ** 2 for c in rng_coeffs.values())

# 演習B1: f=(1-y^2+y^3)chi
y = np.linspace(-1, 1, 200001)
f = (1 - y ** 2 + y ** 3) * chi(y ** 2)
assert f.max() <= 1 + 1e-12 and abs(f[100000] - 1) < 1e-12
h = 1e-2
g = lambda s: 1 - s ** 2 + s ** 3
assert abs((g(2 * h) - 2 * g(h) + 2 * g(-h) - g(-2 * h)) / (2 * h ** 3) - 6) < 1e-8

# ---- 遅れの例 b=-y, tau=1: 共分散 ----
# X_t = W_t - int_0^v W_r dr (v=max(t-1,0)), 0<=t<=2
def K(s, t):
    vs, vt = max(s - 1, 0.0), max(t - 1, 0.0)
    a = min(s, t)
    b = quad(lambda r: min(s, r), 0, vt, points=[min(s, vt)])[0] if vt > 0 else 0.0
    c = quad(lambda r: min(t, r), 0, vs, points=[min(t, vs)])[0] if vs > 0 else 0.0
    m, n = min(vs, vt), max(vs, vt)
    d = m * m * n / 2 - m ** 3 / 6  # int_0^m int_0^n min(q,r)
    return a - b - c + d


assert abs(K(0.5, 1) - 0.5) < 1e-10 and abs(K(1, 1) - 1) < 1e-10 and abs(K(1, 2) - 0.5) < 1e-10
assert abs(K(0.5, 2) - 0.125) < 1e-10 and abs(K(2, 2) - 4 / 3) < 1e-10
assert abs(K(0.5, 2) * K(1, 1) - K(0.5, 1) * K(1, 2)) > 0.1
assert abs(-K(1, 2) / K(2, 2) + 3 / 8) < 1e-10
for t in [1.2, 1.5, 1.9, 2.0]:
    v = t - 1
    assert abs(K(t, t) - (t - v ** 2 + v ** 3 / 3)) < 1e-10
    assert abs(K(t - 1, t) - (v - v ** 2 / 2)) < 1e-10
    assert abs((1 - 2 * v + v ** 2) - (1 - 2 * K(t - 1, t))) < 1e-10

# 独立な確認: ブラウン運動の格子の共分散行列から同じ値が出るか
n = 2000
dt = 2.0 / n
W = np.tril(np.ones((n, n))) * np.sqrt(dt)  # W_{k dt} = sum dW
delay = n // 2
X = W.copy()
integ = np.cumsum(W, axis=0) * dt
X[delay:] = W[delay:] - integ[: n - delay]
idx = lambda t: int(round(t / dt)) - 1
for s, t, val in [(0.5, 2, 0.125), (1, 2, 0.5), (2, 2, 4 / 3)]:
    assert abs(X[idx(s)] @ X[idx(t)] - val) < 5e-3

# 演習A3: phi=1 の平均と分散
assert -1 + 1 / 2 == -0.5 and F(2) - 1 + F(1, 3) == F(4, 3)

# 演習B2: 積分ブラウン運動
KY = lambda s, t: F(s * s * t, 2) - F(s ** 3, 6)
assert (KY(1, 3), KY(2, 2), KY(1, 2), KY(2, 3)) == (F(4, 3), F(8, 3), F(5, 6), F(14, 3))
assert KY(1, 3) * KY(2, 2) == F(32, 9) and KY(1, 2) * KY(2, 3) == F(35, 9)

# ---- 切り替え（演習C1） ----
al, be, v0, v1 = 0.7, 1.9, -1.0, 2.0
lam = al + be
Q = np.array([[-al, al], [be, -be]])
vbar = v0 + (v1 - v0) * al / lam
for hh in [0.3, 1.7]:
    for i, vi in enumerate([v0, v1]):
        num = quad(lambda r: (expm(Q * r) @ np.array([v0, v1]))[i], 0, hh)[0]
        assert abs(num - (vbar * hh + (vi - vbar) * (1 - np.exp(-lam * hh)) / lam)) < 1e-9
t = 2.0
for q in [0.2, 1.0, 1.8]:
    num = quad(lambda s: al * np.exp(-al * s) * be * np.exp(-be * q) * np.exp(-al * (t - s - q)), 0, t - q)[0]
    assert abs(num - al * be * (t - q) * np.exp(-be * q - al * (t - q))) < 1e-10 and num > 0

# ---- バースト ----
k, de, beta, x, tt = 1.3, 0.8, 0.6, 2.0, 1.5
mean = x * np.exp(-de * tt) + quad(lambda s: k * beta * np.exp(-de * (tt - s)), 0, tt)[0]
assert abs(mean - (x * np.exp(-de * tt) + k * beta / de * (1 - np.exp(-de * tt)))) < 1e-10
var_inf = quad(lambda u: k * 2 * beta ** 2 * np.exp(-2 * de * u), 0, np.inf)[0]
assert abs(var_inf - k * beta ** 2 / de) < 1e-10
# 演習A4: int_0^1 z e^{-z/beta}/beta dz
num = quad(lambda z: z * np.exp(-z / beta) / beta, 0, 1)[0]
assert abs(num - (beta - (beta + 1) * np.exp(-1 / beta))) < 1e-12

# 例1.2: t sin(1/t) の変動
tk = 2 / ((2 * np.arange(0, 100000) + 1) * np.pi)
S = tk * np.sin(1 / tk)
assert np.allclose(np.abs(np.diff(S)), tk[:-1] + tk[1:])
assert np.sum(np.abs(np.diff(S[:100000]))) > np.sum(np.abs(np.diff(S[:1000]))) + 2

# ---- 表B ----
q_, v_, z1, z2, m, beta_, g1, g2, k1, k2 = sp.symbols("q v z1 z2 m beta g1 g2 c1 c2", positive=True)
U = sp.Function("U")(q_)
p = sp.exp(-beta_ * (U + m * v_ ** 2 / 2 + z1 ** 2 / (2 * k1) + z2 ** 2 / (2 * k2)))
kT = 1 / beta_
adj = -sp.diff(v_ * p, q_) - sp.diff((-sp.diff(U, q_) + z1 + z2) / m * p, v_)
for z, gm, c in [(z1, g1, k1), (z2, g2, k2)]:
    adj += -sp.diff((-gm * z - c * v_) * p, z) + kT * gm * c * sp.diff(p, z, 2)
assert sp.simplify(adj / p) == 0  # 行9: 定常密度

# 行18: phi_t + L phi = 0, psi_t = L* psi なら q=phi*psi は b+a(log phi)' の前進方程式
s, x_ = sp.symbols("s x")
phi, psi, bb, aa = sp.Function("phi")(s, x_), sp.Function("psi")(s, x_), sp.Function("b")(x_), sp.Function("a")(x_)
phi_t = -(bb * sp.diff(phi, x_) + aa * sp.diff(phi, x_, 2) / 2)
psi_t = -sp.diff(bb * psi, x_) + sp.diff(aa * psi, x_, 2) / 2
prod = phi * psi
lhs = psi * phi_t + phi * psi_t
rhs = -sp.diff((bb + aa * sp.diff(phi, x_) / phi) * prod, x_) + sp.diff(aa * prod, x_, 2) / 2
assert sp.simplify(sp.expand((lhs - rhs).doit())) == 0

# 行13: 粘着と歪の条件（伊藤・田中の公式の dt, dL の係数）
mu, fp, fm, fpp, al_ = sp.symbols("mu fp fm fpp alpha")
sticky_boundary = fp / 2 * 2 * mu  # f'(0+) * (1/2) dl, dl = 2 mu 1_{X=0} dt
assert sp.solve(sticky_boundary - fpp / 2, fpp) == [2 * mu * fp]  # mu f' = f''/2
skew = (fp + fm) / 2 * (2 * al_ - 1) + (fp - fm) / 2
assert sp.expand(skew - (al_ * fp - (1 - al_) * fm)) == 0

# 行12: 半平面 y>0 の部分積分の境界項（非等方な a）。J·nu = (1/2) d_x{p (a nu)_tan} の形を数値で確認
A = np.array([[2.0, 0.6], [0.6, 1.0]])
xx, yy = sp.symbols("xx yy")
pp = sp.exp(-(xx - sp.Rational(3, 10)) ** 2 - (yy + sp.Rational(1, 5)) ** 2)
ff = sp.exp(-(xx + sp.Rational(1, 2)) ** 2 / 2 - (yy - sp.Rational(2, 5)) ** 2) * (1 + yy)
b1, b2 = -xx / 3, sp.Rational(1, 4) - yy / 2
a_ = sp.Matrix([[2, sp.Rational(3, 5)], [sp.Rational(3, 5), 1]])
V = [xx, yy]
Lf = b1 * ff.diff(xx) + b2 * ff.diff(yy) + sum(a_[i, j] * ff.diff(V[i], V[j]) for i in range(2) for j in range(2)) / 2
Lstar = -(b1 * pp).diff(xx) - (b2 * pp).diff(yy) + sum((a_[i, j] * pp).diff(V[i], V[j]) for i in range(2) for j in range(2)) / 2
J = [b1 * pp - (a_[0, 0] * pp).diff(xx) / 2 - (a_[0, 1] * pp).diff(yy) / 2,
     b2 * pp - (a_[1, 0] * pp).diff(xx) / 2 - (a_[1, 1] * pp).diff(yy) / 2]
# 外向き法線 nu=(0,-1)
Jnu = -J[1]
grad_a_nu = -(ff.diff(xx) * a_[0, 1] + ff.diff(yy) * a_[1, 1])
xs_ = np.linspace(-7, 7, 1401)
ys_ = np.linspace(0, 7, 1401)
XX, YY = np.meshgrid(xs_, ys_)
ev = lambda e: sp.lambdify((xx, yy), e, "numpy")
from scipy.integrate import simpson

dbl = lambda e: simpson(simpson(ev(e)(XX, YY), x=xs_, axis=1), x=ys_)
line = lambda e: simpson(ev(e)(xs_, np.zeros_like(xs_)) * np.ones_like(xs_), x=xs_)
left = dbl(pp * Lf)
right = dbl(ff * Lstar) + line(ff * Jnu) + line(pp * grad_a_nu) / 2
assert abs(left - right) < 1e-6, (left, right)
# 壁で d_y f = 0 の f に対し、(1/2)∮p ∇f·(a nu) = -(1/2)∮ f d_x{p (a nu)_x}
ff0 = sp.exp(-(xx + sp.Rational(1, 2)) ** 2 / 2 - yy ** 2)
g0 = -(ff0.diff(xx) * a_[0, 1] + ff0.diff(yy) * a_[1, 1])
assert abs(line(pp * g0) / 2 - (-line(ff0 * (pp * (-a_[0, 1])).diff(xx)) / 2)) < 1e-8

# 定理1.7の後の例: 確率を保つが Af(0)=f'(0)-c f(0)
cc = 1.7
lam_ = lambda y: cc * float(chi(np.array((2 * y) ** 2)))
bump = lambda x: float((1 + x) * chi(np.array((x / 4) ** 2)))  # f(0)=1, f'(0)=1
for tt_ in [1e-2, 1e-3]:
    Lam = lambda s: quad(lam_, 0, s)[0]
    Pf = np.exp(-Lam(tt_)) * bump(tt_) + quad(lambda s: lam_(s) * np.exp(-Lam(s)) * bump(1 / s + tt_ - s), 1e-12, tt_)[0]
    assert abs((Pf - bump(0.0)) / tt_ - (1 - cc)) < 3 * tt_ * (1 + cc) ** 2

# 演習A1(5): K(s,t)=s/N+c e^{-(t-s)}(1-e^{-2s})/2 はマルコフの条件をみたさない
for N in [2, 5, 100]:
    c_ = 1 - 1 / N
    KN = lambda s, t: s / N + c_ / 2 * np.exp(-(t - s)) * (1 - np.exp(-2 * s))
    for s_, t_ in [(0.3, 1.0), (1.0, 2.0)]:
        quadv = quad(lambda r: c_ * np.exp(-(s_ - r)) * np.exp(-(t_ - r)), 0, s_)[0] + s_ / N
        assert abs(KN(s_, t_) - quadv) < 1e-10
        assert abs(s_ * KN(t_, t_) - t_ * KN(s_, t_)) > 1e-4
        assert abs((s_ * KN(t_, t_) - t_ * KN(s_, t_)) - c_ * np.exp(-t_) * (s_ * np.sinh(t_) - t_ * np.sinh(s_))) < 1e-10

print("check_ch01: OK")
