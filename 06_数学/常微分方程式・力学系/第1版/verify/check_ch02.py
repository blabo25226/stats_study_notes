"""第2章（変数係数線形方程式と級数解）の本文と解答の主張を確かめる。

記号計算（sympy）と数値積分（scipy）を使う。乱数は係数の例を作るためだけに使い、シードは固定する。
不一致があれば assert で非0終了する。
"""
from fractions import Fraction
from math import factorial, gamma

import numpy as np
import sympy as sp
from scipy.integrate import quad, solve_ivp
from scipy.special import jv

x = sp.symbols("x", real=True)
rng = np.random.default_rng(202612)
N_TERMS = 60


def ode(f, span, y0, t_eval=None):
    s = solve_ivp(f, span, np.asarray(y0, dtype=complex), rtol=1e-11, atol=1e-13, t_eval=t_eval)
    assert s.success
    return s.y


def series(a, t):
    return sum(c * t**n for n, c in enumerate(a))


def mul(a, b, n):
    return [sum(a[k] * b[n_ - k] for k in range(n_ + 1)) for n_ in range(n)]


# ---------- 2.2 解の空間とロンスキアン ----------
# x^2 y'' - 4x y' + 6y = 0 の解 alpha x^2 + beta x^3（x>=0）、alpha x^2 + delta x^3（x<0）
al, be, de = sp.symbols("al be de")
for piece in (al * x**2 + be * x**3, al * x**2 + de * x**3):
    assert sp.expand(x**2 * piece.diff(x, 2) - 4 * x * piece.diff(x) + 6 * piece) == 0
    assert piece.subs(x, 0) == 0 and piece.diff(x).subs(x, 0) == 0 and piece.diff(x, 2).subs(x, 0) == 2 * al


def wr(u, du, v, dv, t):
    return u(t) * dv(t) - du(t) * v(t)


for t in np.linspace(-2, 2, 41):
    assert abs(wr(lambda s: s**2, lambda s: 2 * s, lambda s: s * abs(s), lambda s: 2 * abs(s), t)) < 1e-12
    assert abs(wr(lambda s: s**3, lambda s: 3 * s**2, lambda s: abs(s) ** 3, lambda s: 3 * s * abs(s), t)) < 1e-12
assert np.linalg.det([[1, 1], [1, -1]]) != 0            # x^2, x|x| の独立性（x=±1）
assert np.linalg.det([[1, 1], [-1, 1]]) != 0            # x^3, |x|^3

# (Pu')' + q u = 0、複素数値の q。D = P(uv'-u'v) は定数
P = lambda t: 2 + np.sin(t)
q = lambda t: 1 + 1j * t
rhs = lambda t, Y: [Y[1] / P(t), -q(t) * Y[0], Y[3] / P(t), -q(t) * Y[2]]
Y = ode(rhs, (0, 3), [1, 0.3, 0.2j, 1], t_eval=np.linspace(0, 3, 31))
D = Y[0] * Y[3] - Y[1] * Y[2]                            # Y[1]=Pu', Y[3]=Pv'
assert np.max(np.abs(D - D[0])) < 1e-8
# 「同じ方程式」を外す: u=sin x, v=x
assert sp.simplify(sp.sin(x) * 1 - sp.cos(x) * x - (sp.sin(x) - x * sp.cos(x))) == 0
assert sp.diff(sp.sin(x) - x * sp.cos(x), x) != 0

# アーベルの公式（3階、数値）
p2, p1, p0 = (lambda t: np.cos(t)), (lambda t: t), (lambda t: 1.0)
A = lambda t: np.array([[0, 1, 0], [0, 0, 1], [-p0(t), -p1(t), -p2(t)]])
Y = ode(lambda t, z: (A(t) @ z.reshape(3, 3)).ravel(), (0, 2), np.eye(3).ravel())[:, -1].reshape(3, 3)
assert abs(np.linalg.det(Y) - np.exp(-np.sin(2))) < 1e-8

# ---------- 2.3 階数を下げる方法と定数変化法 ----------
for t in (0.3, 1.2):
    assert abs(quad(lambda s: 1 / np.cos(s) ** 2, 0, t)[0] - np.tan(t)) < 1e-9
g = lambda t: np.exp(-t) * t
Y = ode(lambda t, z: [z[1], -z[0] + g(t)], (0.5, 2.5), [0, 0])[:, -1]
assert abs(Y[0] - quad(lambda s: np.sin(2.5 - s) * g(s), 0.5, 2.5)[0]) < 1e-8

# 演習 A1
y2 = x * sp.exp(x)
assert sp.simplify(x**2 * y2.diff(x, 2) - x * (x + 2) * y2.diff(x) + (x + 2) * y2) == 0
assert sp.simplify(x * y2.diff(x) - y2 - x**2 * sp.exp(x)) == 0
# 演習 A2
xp = sp.symbols("xp", positive=True)
y = sp.exp(xp) * (xp - 1 - sp.log(xp))
assert sp.simplify(y.diff(xp, 2) - 2 * y.diff(xp) + y - sp.exp(xp) / xp**2) == 0
assert y.subs(xp, 1) == 0 and sp.simplify(y.diff(xp).subs(xp, 1)) == 0


# ---------- 2.4 通常点 ----------
def ordinary(pc, qc, a0, a1, n):
    a = [a0, a1]
    for m in range(n - 2):
        s = sum((k + 1) * a[k + 1] * pc[m - k] + a[k] * qc[m - k] for k in range(m + 1))
        a.append(-s / ((m + 2) * (m + 1)))
    return a


# p=2x/(1+x^2) → arctan
pc = [0 if n % 2 == 0 else 2 * (-1) ** (n // 2) for n in range(30)]
a = ordinary(pc, [0] * 30, Fraction(0), Fraction(1), 28)
assert all(a[n] == (0 if n % 2 == 0 else Fraction((-1) ** (n // 2), n)) for n in range(28))

# 一般の p, q: 級数と数値積分の比較、優級数 |a_n| <= B_n
pfun, qfun = (lambda t: 1 / (1 - t / 2)), (lambda t: np.cos(t))
pc = [0.5**n for n in range(80)]
qc = [0 if n % 2 else (-1) ** (n // 2) / factorial(n) for n in range(80)]
a = ordinary(pc, qc, 1.0, -0.5, 80)
Y = ode(lambda t, z: [z[1], -pfun(t) * z[1] - qfun(t) * z[0]], (0, 0.8), [1.0, -0.5])[:, -1]
assert abs(series(a, 0.8) - Y[0]) < 1e-8
rho = 1.5
M = max(max(abs(pc[n]), abs(qc[n])) * rho**n for n in range(80))
B = [abs(a[0]), abs(a[1])]
for n in range(70):
    Sn = sum(((k + 1) * B[k + 1] + B[k]) * rho**k for k in range(n + 1))
    B.append(M * rho ** (-n) * Sn / ((n + 2) * (n + 1)))
    assert abs(B[n + 2] - ((n / rho + M) * B[n + 1] / (n + 2) + M * B[n] / ((n + 2) * (n + 1)))) < 1e-9 * (1 + B[n + 2])
    assert abs(a[n + 2]) <= B[n + 2] * (1 + 1e-12)

# エルミート、ルジャンドル
def parity(lam, start, ratio, n):
    a = [Fraction(0)] * n
    a[start] = Fraction(1)
    for m in range(start, n - 2, 2):
        a[m + 2] = ratio(m, lam) * a[m]
    return a


herm = lambda m, lam: Fraction(m - lam, (m + 2) * (m + 1))
leg = lambda m, lam: Fraction(m * (m + 1) - lam, (m + 2) * (m + 1))
a = parity(3, 1, herm, 12)
assert a[1] == 1 and a[3] == Fraction(-1, 3) and not any(a[5:])
for m in range(7):
    a = parity(m, m % 2, herm, 16)
    poly = sum(sp.Rational(c.numerator, c.denominator) * x**k for k, c in enumerate(a))
    assert sp.degree(poly, x) == m
    assert sp.expand(poly.diff(x, 2) - x * poly.diff(x) + m * poly) == 0
    other = parity(m, 1 - m % 2, herm, 40)
    tail = [other[k] for k in range(1 - m % 2, 40, 2) if k > m]
    assert all(c * tail[0] > 0 for c in tail)            # 演習 C1: 符号がそろい、終わらない
    a = parity(m * (m + 1), m % 2, leg, 16)
    poly = sum(sp.Rational(c.numerator, c.denominator) * x**k for k, c in enumerate(a))
    assert sp.expand((1 - x**2) * poly.diff(x, 2) - 2 * x * poly.diff(x) + m * (m + 1) * poly) == 0
    assert sp.simplify(poly / poly.subs(x, 1) - sp.legendre(m, x)) == 0

# 反例: q = exp(-1/x^2)
qf = lambda t: np.exp(-1 / t**2) if t != 0 else 0.0
Y = ode(lambda t, z: [z[1], -qf(t) * z[0]], (0, 2), [1, 0])[:, -1]
assert Y[0].real < 0.9 and Y[1].real < -0.1


# ---------- 2.5, 2.6 確定特異点 ----------
def F(r, b0, c0):
    return r * (r - 1) + b0 * r + c0


def frob(b, c, r, n, free=0):
    a = [1.0]
    for m in range(1, n):
        s = sum(((r + k) * b[m - k] + c[m - k]) * a[k] for k in range(m))
        f = F(r + m, b[0], c[0])
        if abs(f) < 1e-12:
            assert abs(s) < 1e-10
            a.append(free)
        else:
            a.append(-s / f)
    return a


def L_res(b, c, y, dy, ddy, t):
    return t**2 * ddy + t * series(b, t) * dy + series(c, t) * y


def ev(a, r, t):
    y = sum(a[n] * t ** (n + r) for n in range(len(a)))
    dy = sum(a[n] * (n + r) * t ** (n + r - 1) for n in range(len(a)))
    ddy = sum(a[n] * (n + r) * (n + r - 1) * t ** (n + r - 2) for n in range(len(a)))
    return y, dy, ddy


def bessel_bc(nu, n=N_TERMS):
    b = [1.0] + [0.0] * (n - 1)
    c = [-nu**2, 0.0, 1.0] + [0.0] * (n - 3)
    return b, c


# J_nu と scipy の比較、W(y+, y-) = -2 nu / x
for nu in (1 / 3, 0.2, 1.7):
    b, c = bessel_bc(nu)
    ap, am = frob(b, c, nu, 40), frob(b, c, -nu, 40)
    for t in (0.5, 2.0):
        yp, dyp, _ = ev(ap, nu, t)
        ym, dym, _ = ev(am, -nu, t)
        assert abs(yp / (2**nu * gamma(nu + 1)) - jv(nu, t)) < 1e-10
        assert abs(ym / (2 ** (-nu) * gamma(1 - nu)) - jv(-nu, t)) < 1e-10
        assert abs(yp * dym - dyp * ym + 2 * nu / t) < 1e-9

# nu = 3/2 と 1/2
b, c = bessel_bc(1.5)
a = frob(b, c, -1.5, 40)
assert a[1] == 0 and abs(a[2] - 0.5) < 1e-14 and a[3] == 0 and abs(a[4] + 0.125) < 1e-14
for t in (0.7, 3.0):
    assert abs(series(a, t) - (np.cos(t) + t * np.sin(t))) < 1e-10
for j in range(1, 12):
    cj = Fraction((-1) ** j * (1 - 2 * j), factorial(2 * j))
    cp = Fraction((-1) ** (j - 1) * (3 - 2 * j), factorial(2 * j - 2))
    assert cj == -cp / (2 * j * (2 * j - 3))
for sol in (sp.sin(xp) / sp.sqrt(xp), sp.cos(xp) / sp.sqrt(xp)):
    assert sp.simplify(xp**2 * sol.diff(xp, 2) + xp * sol.diff(xp) + (xp**2 - sp.Rational(1, 4)) * sol) == 0
s_, c_ = sp.sin(xp) / sp.sqrt(xp), sp.cos(xp) / sp.sqrt(xp)
assert sp.simplify(s_ * c_.diff(xp) - s_.diff(xp) * c_ + 1 / xp) == 0

# 反例: nu=1, r=-1 では n=2 で 0*a2 = -a0
assert F(-1, 1, -1) == 0 and F(0, 1, -1) == -1 and F(-1 + 2, 1, -1) == 0

# J_0 の第2の解
J0 = sum((-1) ** m * x ** (2 * m) / (4**m * sp.factorial(m) ** 2) for m in range(5))
h = sp.series(1 / J0**2, x, 0, 6).removeO()
assert h == 1 + x**2 / 2 + sp.Rational(5, 32) * x**4
H = sp.integrate((h - 1) / x, x)
assert sp.expand(H - x**2 / 4 - sp.Rational(5, 128) * x**4) == 0
kk = sp.expand(sp.series(J0 * H, x, 0, 6).removeO())
assert kk == x**2 / 4 - sp.Rational(3, 128) * x**4


# 定理 thm:02-log: 乱数の多項式 b, c で N=0,1,2,3 の解を作り、残差を見る
def log_solution(b, c, r1, N, n):
    r2 = r1 - N
    g = frob(b, c, r1, n)
    d = [(2 * m + 2 * r1 - 1) * g[m] + sum(b[m - j] * g[j] for j in range(m + 1)) for m in range(n)]
    assert abs(d[0] - N) < 1e-9
    k = [1.0 if N else 0.0]
    C = None if N else 1.0
    for m in range(1, n):
        s = sum(((r2 + j) * b[m - j] + c[m - j]) * k[j] for j in range(m))
        if N and m == N:
            C = -s / d[0]
            k.append(0.0)
        else:
            forcing = -C * d[m - N] if m >= N else 0.0
            k.append((forcing - s) / F(r2 + m, b[0], c[0]))
    return g, k, C


for N in (0, 1, 2, 3):
    for _ in range(3):
        r1 = float(rng.uniform(-0.5, 1.5))
        r2 = r1 - N
        b0, c0 = 1 - r1 - r2, r1 * r2
        b = [b0] + list(rng.uniform(-1, 1, 3)) + [0.0] * 60
        c = [c0] + list(rng.uniform(-1, 1, 3)) + [0.0] * 60
        g, k, C = log_solution(b, c, r1, N, 50)
        for t in (0.2, 0.7):
            y, dy, ddy = ev(g, r1, t)
            z, dz, ddz = ev(k, r2, t)
            y2 = C * y * np.log(t) + z
            dy2 = C * (dy * np.log(t) + y / t) + dz
            ddy2 = C * (ddy * np.log(t) + 2 * dy / t - y / t**2) + ddz
            scale = 1 + abs(t**2 * ddy2) + abs(y2)
            assert abs(L_res(b, c, y2, dy2, ddy2, t)) / scale < 1e-8
            assert abs(L_res(b, c, y, dy, ddy, t)) / (1 + abs(y)) < 1e-8
        if N:
            formula = -sum(((r2 + j) * b[N - j] + c[N - j]) * k[j] for j in range(N)) / N
            assert abs(formula - C) < 1e-10

# 演習 C2
for nu, N, want in ((0.5, 1, 0.0), (1.0, 2, -0.5), (1.5, 3, 0.0)):
    b, c = bessel_bc(nu)
    _, _, C = log_solution(b, c, nu, N, 12)
    assert abs(C - want) < 1e-12
for N in (1, 3, 5):                                     # (4) b, c が偶関数で N が奇数
    r1 = 0.3
    r2 = r1 - N
    b = [1 - r1 - r2, 0, rng.uniform(), 0, rng.uniform()] + [0.0] * 30
    c = [r1 * r2, 0, rng.uniform(), 0, rng.uniform()] + [0.0] * 30
    _, _, C = log_solution(b, c, r1, N, 14)
    assert abs(C) < 1e-10

# 定理 thm:02-log の同値は N>=1 に限る: N=0 (J_0) では C=1 でも x^{r2}×(定数項1のべき級数) の解がある
b, c = bessel_bc(0.0)
g, _, C = log_solution(b, c, 0.0, 0, 12)
assert C == 1.0 and g[0] == 1.0
# 反例 cex:02-bessel1: 指数 1 では F(1+n)=n(n+2) が 0 にならない
assert all(F(1 + n, 1, -1) == n * (n + 2) for n in range(1, 30))
# アーベルの公式で (H1) を外す例: x^2, x^3
w = sp.expand(xp**2 * sp.diff(xp**3, xp) - sp.diff(xp**2, xp) * xp**3)
assert w == xp**4
for f in (xp**2, xp**3):
    assert sp.expand(xp**2 * f.diff(xp, 2) - 4 * xp * f.diff(xp) + 6 * f) == 0

# 演習 B1
for nu in (0.3, 1.25):
    b, c = bessel_bc(nu)
    for r in (nu, -nu):
        a = frob(b, c, r, 20)
        assert a[1] == 0 and all(abs(m * (m + 2 * r) * a[m] + a[m - 2]) < 1e-12 for m in range(2, 20))

# 演習 B3
b = [0.0] * 30
c = [0.0, -1.0] + [0.0] * 28
g, k, C = log_solution(b, c, 1.0, 1, 20)
assert all(abs(g[n] - 1 / (factorial(n) * factorial(n + 1))) < 1e-15 for n in range(10))
assert abs(C - 1) < 1e-14 and k[1] == 0 and abs(k[2] + 0.75) < 1e-14

# 演習 B4
b = [0.5] + [0.0] * 30
c = [0.0, 0.5] + [0.0] * 29
a0, a1 = frob(b, c, 0.0, 30), frob(b, c, 0.5, 30)
for n in range(10):
    assert abs(a0[n] - (-2) ** n / factorial(2 * n)) < 1e-14
    assert abs(a1[n] - (-2) ** n / factorial(2 * n + 1)) < 1e-14
for sol in (sp.cos(sp.sqrt(2 * xp)), sp.sin(sp.sqrt(2 * xp)), sp.cosh(sp.sqrt(2 * xp))):
    sign = -1 if sol.has(sp.cosh) else 1
    z = sol if sign == 1 else sol.subs(xp, -sp.symbols("m"))
    var = xp if sign == 1 else sp.symbols("m")
    if sign == -1:
        z = sp.cosh(sp.sqrt(2 * var))
        res = 2 * (-var) * z.diff(var, 2) - z.diff(var) + z   # x=-m, d/dx=-d/dm
    else:
        res = 2 * var * z.diff(var, 2) + z.diff(var) + z
    assert abs(sp.N(res.subs(var, sp.Rational(7, 5)))) < 1e-12

# 演習 B2
a = [1.0, 0.0, 0.0]
for n in range(1, 40):
    a.append(a[n - 1] / ((n + 2) * (n + 1)))
assert abs(a[3] - 1 / 6) < 1e-15 and abs(a[6] - 1 / 180) < 1e-15 and a[4] == a[5] == 0
Y = ode(lambda t, z: [z[1], t * z[0]], (0, 2), [1, 0])[:, -1]
assert abs(series(a, 2.0) - Y[0]) < 1e-8 and series(a, 2.0) >= 1 + 8 / 6 and min(a) >= 0

# 演習 A3: t=x-1 への書き換え
t, lam = sp.symbols("t lam")
u = sp.Function("u")(t)
orig = -t * (t + 2) * u.diff(t, 2) - 2 * (t + 1) * u.diff(t) + lam * u
new = t**2 * u.diff(t, 2) + t * (2 * (t + 1) / (t + 2)) * u.diff(t) - lam * t / (t + 2) * u
assert sp.simplify(orig * (-t / (t + 2)) - new) == 0

# 補題 lem:02-recip
g_, beta = 2 - x + x**3, 1 + 2 * x
hs = sp.series(1 / g_, x, 0, 8).removeO()
assert sp.series(hs * g_, x, 0, 8).removeO() == 1
es = sp.series(sp.exp(-sp.integrate(beta, x)), x, 0, 8).removeO()
e = [es.coeff(x, n) for n in range(8)]
bc = [beta.coeff(x, n) if n else beta.subs(x, 0) for n in range(8)]
assert all(n * e[n] == -sum(bc[n - 1 - j] * e[j] for j in range(n)) for n in range(1, 8))

# ---------- 2.7 不確定特異点と発散級数 ----------
y = sp.exp(-1 / x)
assert sp.simplify(x**2 * y.diff(x) - y) == 0
a = [1]
for n in range(12):
    a.append((n + 1) * a[n])
assert a == [factorial(n) for n in range(13)]
for n in range(10):                                      # x^n の係数
    assert n * (n - 1) * a[n] + 3 * n * a[n] - (n + 1) * a[n + 1] + a[n] == 0


def yint(t, k=0):
    return quad(lambda s: factorial(k) * s**k * np.exp(-s) / (1 - t * s) ** (k + 1), 0, np.inf,
                epsabs=1e-14, epsrel=1e-13)[0]


for t in (-0.05, -0.1, -0.7, -3.0):
    res = t**2 * yint(t, 2) + (3 * t - 1) * yint(t, 1) + yint(t)
    assert abs(res) < 1e-8
    for m in (1, 4, 8):
        assert abs(yint(t) - sum(factorial(n) * t**n for n in range(m))) <= factorial(m) * abs(t) ** m + 1e-10
terms = [factorial(n) / 10**n for n in range(20)]
assert min(terms) == terms[9] and abs(terms[9] - terms[10]) < 1e-18 and abs(terms[9] - 3.6e-4) < 1e-5
u_ = sp.symbols("u_")
T = sp.symbols("T")
f = T / (1 - x * T) ** 2
assert sp.simplify(f.diff(T) - f - (x * T**2 + (x - 1) * T + 1) / (1 - x * T) ** 3) == 0
uu = 1 - x * T
brace = 2 * x**2 * T**2 / uu**3 + (3 * x - 1) * T / uu**2 + 1 / uu
assert sp.simplify(brace - (x * T**2 + (x - 1) * T + 1) / uu**3) == 0

# ---------- 雑音の囲み（CIR の尺度関数） ----------
b0, kap, sig = sp.symbols("b0 kap sig", positive=True)
sprime = xp ** (-b0) * sp.exp(2 * kap * xp / sig**2)
theta = b0 * sig**2 / (2 * kap)
assert sp.simplify(sig**2 / 2 * xp * sprime.diff(xp) + kap * (theta - xp) * sprime) == 0

print("check_ch02: all assertions passed")
