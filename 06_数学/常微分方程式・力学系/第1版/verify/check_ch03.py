"""第3章の数値・恒等式・反例・演習の値の検算。不一致なら例外で非0終了する。乱数は固定シードだけを使う。

合否の基準（実行の前に固定）：
  記号計算の恒等式は sympy で差が 0。
  常微分方程式の数値解は solve_ivp（rtol=1e-11, atol=1e-13）で、等式は 1e-6、
  中心差分で作る導関数は 1e-5 の誤差まで。不等式は 1e-9 の丸めまで認める。
"""
import math

import numpy as np
import sympy as sp
from scipy.integrate import quad, solve_ivp
from scipy.linalg import expm

t, s, a, b, r, x, y, z = sp.symbols("t s a b r x y z", real=True)


def zero(e):
    assert sp.simplify(e) == 0, sp.simplify(e)


def close(u, v, tol=1e-6):
    u, v = np.asarray(u, float), np.asarray(v, float)
    assert np.allclose(u, v, rtol=tol, atol=tol), (u, v)


def solve(f, t0, t1, y0, **kw):
    sol = solve_ivp(f, (t0, t1), np.atleast_1d(np.asarray(y0, float)), method="DOP853",
                    rtol=1e-11, atol=1e-13, dense_output=True, **kw)
    assert sol.success, sol.message
    return sol


def deriv(fun, p, h=1e-6):
    return (fun(p + h) - fun(p - h)) / (2 * h)


def sqrt_family(tt, lo, hi):
    if tt < lo:
        return -(lo - tt) ** 2 / 4
    if tt > hi:
        return (tt - hi) ** 2 / 4
    return 0.0


# 命題3.1、反例の2次の解
for lo, hi in [(0, 0), (-1.0, 2.0), (-math.inf, 0.5), (-0.5, math.inf)]:
    for tt in np.linspace(-4, 4, 41):
        d = deriv(lambda q: sqrt_family(q, lo, hi), tt)
        close(d, math.sqrt(abs(sqrt_family(tt, lo, hi))), 1e-5)
for x0 in (1.0, 0.5):
    zero(sp.diff(x0 / (1 - x0 * t), t) - (x0 / (1 - x0 * t)) ** 2)

# 反例3.6（beta = -1）
for tt in np.linspace(0, 2, 201):
    integral = quad(lambda q: -(q - 1), 0, tt)[0]
    assert tt - 1 <= 1 + integral + 1e-9
assert 2 - 1 > math.exp(-2)
# 反例3.7（alpha が減少）
u = (2 * sp.exp(-2 * t) + sp.exp(t)) / 3
zero(u - sp.exp(-2 * t) - sp.integrate(u.subs(t, s), (s, 0, t)))
assert float(u.subs(t, 1)) > math.e / 3 > 0.9 and math.exp(-1) < 0.4
# 定理3.5(b) の恒等式 I_k = B^k/k!（beta = 2s, k = 3）
s1, s2, s3 = sp.symbols("s1 s2 s3")
I3 = sp.integrate(8 * s1 * s2 * s3, (s3, 0, s2), (s2, 0, s1), (s1, 0, t))
zero(I3 - (t ** 2) ** 3 / 6)

# 例題3.2
h = r / (1 + r) ** 2
assert sp.solve(sp.diff(h, r), r) == [1]
assert h.subs(r, 1) == sp.Rational(1, 4)
xk = sp.Integer(1)
for k in range(1, 6):
    xk = 1 + sp.integrate(xk.subs(t, s), (s, 0, t))
    zero(xk - sum(t ** j / sp.factorial(j) for j in range(k + 1)))

# 例3.16
x0 = sp.symbols("x0")
sol = x0 / sp.sqrt(1 + 2 * x0 ** 2 * t)
zero(sp.diff(sol, t) + sol ** 3)
for k in range(1, 6):
    xx = 2 * math.pi * k + math.pi / 2
    close(xx ** 2 * math.sin(xx), xx ** 2, 1e-9)

# 不連続な右辺の反例：x>0 の側で x'=1 なら x(t)=t>0 となり、そこで f=-1
assert (lambda q: -1 if q >= 0 else 1)(0.1) == -1

# 反例3.21
for tt in [0.5, 1.0, 1.5, 2.5, 3.0]:
    close(deriv(lambda q: q * q / 4, tt), math.sqrt(tt * tt / 4), 1e-5)
    ub = lambda q: -(2 - q) ** 2 / 4 if q <= 2 else (q - 2) ** 2 / 4
    close(deriv(ub, tt), math.sqrt(abs(ub(tt))), 1e-5)
    assert deriv(lambda q: q * q / 16, tt) - math.sqrt(tt * tt / 16) < 0
assert -(2 ** 2) / 4 == -1 and (3 - 2) ** 2 / 4 == 0.25
# 反例3.23
v = lambda q: (1 - q) ** 2 if q <= 1 else -(q - 1) ** 2
for tt in [0.2, 0.8, 1.3, 2.0]:
    close(deriv(v, tt), -2 * math.sqrt(abs(v(tt))), 1e-5)
assert v(0) == 1 and v(2) == -1
# 例3.24
ric = solve(lambda q, w: q - w ** 2, 0, 8, 0.0)
for tt in np.linspace(0, 8, 81):
    w = ric.sol(tt)[0]
    assert -1e-9 <= w <= tt * tt / 2 + 1e-9

# 定理3.25 の評価
L, eps, dy = 1.0, 0.05, 0.02
base = solve(lambda q, w: np.sin(w), 0, 3, 0.4)
pert = solve(lambda q, w: np.sin(w) + eps * np.cos(5 * q), 0, 3, 0.4 + dy)
for tt in np.linspace(0, 3, 61):
    assert abs(pert.sol(tt)[0] - base.sol(tt)[0]) <= (dy + eps * tt) * math.exp(L * tt) + 1e-9


# 定理3.27、系3.28：変分方程式と中心差分
def pend(q, w, mu):
    return [w[1], -math.sin(w[0]) - mu * w[1]]


def var(q, w):
    mu = 0.3
    X, V = w[0], w[1]
    A = np.array([[0, 1], [-math.cos(X), -mu]])
    Y = w[2:6].reshape(2, 2)
    Zm = w[6:8]
    dZ = A @ Zm + np.array([0, -V])
    return np.concatenate([pend(q, w[:2], mu), (A @ Y).ravel(), dZ])


y0 = np.array([1.2, -0.4])
full = solve(var, 0, 3, np.concatenate([y0, np.eye(2).ravel(), [0, 0]]))
end = full.y[:, -1]
h0 = 1e-5
for j in range(2):
    e = np.eye(2)[j] * h0
    fp = solve(lambda q, w: pend(q, w, 0.3), 0, 3, y0 + e).y[:, -1]
    fm = solve(lambda q, w: pend(q, w, 0.3), 0, 3, y0 - e).y[:, -1]
    close(end[2:6].reshape(2, 2)[:, j], (fp - fm) / (2 * h0), 1e-5)
fp = solve(lambda q, w: pend(q, w, 0.3 + h0), 0, 3, y0).y[:, -1]
fm = solve(lambda q, w: pend(q, w, 0.3 - h0), 0, 3, y0).y[:, -1]
close(end[6:8], (fp - fm) / (2 * h0), 1e-5)
# 定理3.31（divf = -0.3）
close(np.linalg.det(end[2:6].reshape(2, 2)), math.exp(-0.3 * 3))
# |x| の流れは 0 で微分できない
right = (lambda d: d * math.exp(1.0) / d)(1e-6)
left = (lambda d: (-d) * math.exp(-1.0) / (-d))(1e-6)
assert abs(right - left) > 1
# x^2 の流れと体積
phi = lambda T, X: X / (1 - T * X)
zero(phi(t, phi(s, x)) - phi(t + s, x))
zero(sp.diff(phi(t, x), x) - (1 - t * x) ** -2)
zero(sp.diff(sp.log((1 - t * x) ** -2), t) - 2 * phi(t, x))
# 系3.34（初期時刻）：x' = t + x
t0, yy = sp.symbols("t0 y")
ph = -t - 1 + (yy + t0 + 1) * sp.exp(t - t0)
zero(sp.diff(ph, t) - t - ph)
zero(ph.subs(t, t0) - yy)
zero(sp.diff(ph, t0) + sp.diff(ph, yy) * (t0 + yy))

# 演習A1
h = r / (2 + r) ** 2
assert sp.solve(sp.diff(h, r), r) == [2] and h.subs(r, 2) == sp.Rational(1, 8)
xa = 2 / (1 - 2 * t)
zero(sp.diff(xa, t) - xa ** 2)
assert xa.subs(t, sp.Rational(2, 5)) == 10
# 演習A2
rng = np.random.default_rng(3)
for _ in range(2000):
    tt, X, V, g = rng.uniform(-30, 30), rng.uniform(-30, 30), rng.uniform(-30, 30), rng.uniform(0, 5)
    val = math.hypot(V, -math.sin(X) - g * V + math.cos(tt))
    assert val <= 2 + (1 + g) * math.hypot(X, V) + 1e-9
# 演習A3
g, lam = sp.symbols("g lam", positive=True)
A = sp.Matrix([[0, 1], [1, -g]])
zero((A - lam * sp.eye(2)).det() - (lam ** 2 + g * lam - 1))
lp = (-g + sp.sqrt(g ** 2 + 4)) / 2
for comp in A * sp.Matrix([1, lp]) - lp * sp.Matrix([1, lp]):
    zero(comp)
close(np.linalg.det(expm(np.array([[0, 1], [1, -0.7]]) * 2)), math.exp(-1.4))
# 演習B1
for hi in (2.0, 3.5, math.inf):
    def w(q, hi=hi):
        if q <= 2:
            return -(2 - q) ** 2 / 4
        return (q - hi) ** 2 / 4 if q > hi else 0.0
    assert w(0) == -1
    for tt in np.linspace(-3, 6, 37):
        close(deriv(w, tt), math.sqrt(abs(w(tt))), 1e-5)
# 演習B2
zero(x * (y - x ** 3) + y * (-x - y ** 3) + x ** 4 + y ** 4)
# 演習B3
Z = (sp.exp(t) + sp.sin(t) - sp.cos(t)) / 2
zero(sp.diff(Z, t) - Z - sp.cos(t))
zero(Z.subs(t, 0))
for tt in np.linspace(0, 6, 61):
    assert abs(float(Z.subs(t, tt))) <= math.exp(tt) - 1 + 1e-9
for mu in (-1.5, 0.3, 2.0):
    sm = solve(lambda q, w: np.sin(w) + mu * math.cos(q), 0, 4, 0.0)
    for tt in np.linspace(0, 4, 41):
        assert abs(sm.sol(tt)[0]) <= abs(mu) * (math.exp(tt) - 1) + 1e-9
m = 1e-4
sp_, sm_ = (solve(lambda q, w: np.sin(w) + q_ * math.cos(q), 0, 3, 0.0).y[0, -1] for q_ in (m, -m))
close((sp_ - sm_) / (2 * m), float(Z.subs(t, 3)), 1e-5)
# 演習B4
assert abs(min(1 / math.sqrt(2), 1 / (2 / math.sqrt(2))) - 1 / math.sqrt(2)) < 1e-12


def big(q, w):
    return w[0] - 1e6


big.terminal = True
bl = solve(lambda q, w: q ** 2 + w ** 2, 0, 3, 0.0, events=big)
tplus = bl.t_events[0][0]
assert 1 / math.sqrt(2) < tplus <= 1 + math.pi / 2
assert bl.sol(1.0)[0] >= 1 / 3
for tt in np.linspace(1, tplus - 1e-3, 50):
    assert bl.sol(tt)[0] >= math.tan(tt - 1) - 1e-7
# 演習C1
kappa = lambda q: 2 + math.sin(3 * q)
for X0 in (0.1, 2.0, 7.0):
    lg = solve(lambda q, w: w * (1 - w / kappa(q)), 0, 20, X0)
    vals = lg.sol(np.linspace(0, 20, 401))[0]
    assert vals.min() >= min(X0, 1.0) - 1e-9 and vals.max() <= max(X0, 3.0) + 1e-9
back = (-sp.Rational(2, 3) * t) ** sp.Rational(3, 2)
for tt in (-0.1, -1.0, -5.0):
    close(float(sp.diff(back, t).subs(t, tt)), -float(back.subs(t, tt)) ** (1 / 3), 1e-9)
# 演習C2
for e_ in (1e-3, 1e-6):
    # u = e^q とおくと du/(u log(1/u)) = dq/(-q)
    val = quad(lambda q: 1 / (-q), math.log(e_), -1)[0]
    close(val, math.log(math.log(1 / e_)), 1e-8)
# 演習C3（SIR）
sir = solve(lambda q, w: [-2 * w[0] * w[1], 2 * w[0] * w[1] - 0.5 * w[1], 0.5 * w[1]], 0, 50, [0.99, 0.01, 0.0])
grid = sir.sol(np.linspace(0, 50, 501))
assert grid.min() >= -1e-9
close(grid.sum(axis=0), np.ones(501), 1e-8)
# 演習C4
sig, rho, beta = sp.symbols("sigma rho beta", positive=True)
F = [sig * (y - x), x * (rho - z) - y, x * y - beta * z]
W = z - sig - rho
V = x ** 2 + y ** 2 + W ** 2
dV = sum(sp.diff(V, q) * f for q, f in zip((x, y, z), F))
zero(sp.expand(dV - (-2 * sig * x ** 2 - 2 * y ** 2 - 2 * beta * z * W)))
zero(sp.expand(-2 * beta * z * W - (-beta * W ** 2 + beta * (sig + rho) ** 2) + beta * (W + sig + rho) ** 2))
zero(sum(sp.diff(f, q) for q, f in zip((x, y, z), F)) + sig + 1 + beta)
S_, R_, B_ = 10.0, 28.0, 8 / 3
c = min(2 * S_, 2, B_)
lz = solve(lambda q, w: [S_ * (w[1] - w[0]), w[0] * (R_ - w[2]) - w[1], w[0] * w[1] - B_ * w[2]], 0, 15, [1, 1, 1])
X, Y_, Zz = lz.sol(np.linspace(0, 15, 1501))
Vv = X ** 2 + Y_ ** 2 + (Zz - S_ - R_) ** 2
tg = np.linspace(0, 15, 1501)
bound = Vv[0] * np.exp(-c * tg) + B_ * (S_ + R_) ** 2 / c * (1 - np.exp(-c * tg))
assert np.all(Vv <= bound + 1e-6)

# 例題3.1：u = exp(t^2) は u = 1 + int 2 s u を等号でみたす
zero(1 + sp.integrate(2 * s * sp.exp(s ** 2), (s, 0, t)) - sp.exp(t ** 2))
# 例題3.3：b ごとの解は [0,1] で [0,1/4] に値をとる
for b in (0.0, 0.3, 0.7):
    for tt in np.linspace(0, 1, 101):
        val = sqrt_family(tt, 0.0, b)
        assert 0 <= val <= 0.25
        close(deriv(lambda q: sqrt_family(q, 0.0, b), tt), math.sqrt(abs(val)), 1e-5)

print("check_ch03: OK")
