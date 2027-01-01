"""第5章の本文と解答の数値・恒等式・反例を確かめる。不一致なら非0で終わる。"""
import itertools
import math

import numpy as np
import sympy as sp
from scipy import integrate, special

x, y, r, th, ph, t = sp.symbols("x y r theta phi t", real=True)


def close(a, b, tol=1e-7):
    assert abs(a - b) <= tol * max(1.0, abs(b)), (a, b)


def quad(f, a, b):
    return integrate.quad(f, a, b, limit=200, epsabs=1e-12, epsrel=1e-12)[0]


# 5.1 反復積分 pi/4 と -pi/4、Frullani
f = (x**2 - y**2) / (x**2 + y**2) ** 2
assert sp.simplify(sp.diff(y / (x**2 + y**2), y) - f) == 0
close(quad(lambda s: 1 / (1 + s * s), 0, 1), math.pi / 4)
close(quad(lambda s: integrate.quad(lambda u: (u*u - s*s) / (u*u + s*s) ** 2, 0, 1,
                                    points=[s], limit=200)[0], 0.05, 1),
      quad(lambda s: -1 / (1 + s * s), 0.05, 1), 1e-6)
close(quad(lambda s: (math.exp(-2*s) - math.exp(-5*s)) / s if s else 3.0, 0, 60), math.log(2.5))

# 5.2 対称でない打ち切り
for k in [10**3, 10**5]:
    close(0.5 * math.log((1 + 4*k*k) / (1 + k*k)), math.log(2), 1e-5)

# 5.3 Gamma の微分、反例
for s in [0.7, 2.3]:
    v = quad(lambda u: u**(s-1) * math.log(u) * math.exp(-u), 0, 1) + \
        quad(lambda u: u**(s-1) * math.log(u) * math.exp(-u), 1, 80)
    close(v, special.gamma(s) * special.digamma(s), 1e-6)
theta = sp.symbols("theta_", positive=True)
g = sp.diff(t**3 * sp.exp(-t**2 * x), t)
assert sp.simplify(g.subs(t, x**sp.Rational(-1, 2)).subs(x, theta) - sp.exp(-1) / theta) == 0
assert g.subs(t, 0) == 0

# 5.6 X^3 の密度、順序統計量の全確率
close(2 * quad(lambda u: u**(-2/3) / 6, 0, 1), 1.0)

# 球座標のヤコビアン
Phi = sp.Matrix([r*sp.sin(th)*sp.cos(ph), r*sp.sin(th)*sp.sin(ph), r*sp.cos(th)])
assert sp.simplify(Phi.jacobian([r, th, ph]).det() - r**2 * sp.sin(th)) == 0

# 球の体積と漸化式、n=5 で最大
V = lambda n: math.pi**(n/2) / math.gamma(n/2 + 1)
close(V(1), 2); close(V(2), math.pi); close(V(3), 4*math.pi/3)
for n in range(1, 30):
    close(V(n+2), 2*math.pi*V(n)/(n+2))
    close(n * V(n), 2*math.pi**(n/2)/math.gamma(n/2))
assert max(range(1, 40), key=V) == 5

# ガウス積分と非対称行列の反例
A = np.array([[2.0, 1.0], [1.0, 2.0]])
v = integrate.dblquad(lambda b, a: math.exp(-(a*a + a*b + b*b)), -9, 9, -9, 9)[0]
close(v, 2*math.pi/math.sqrt(3))
close(v, 2*math.pi/math.sqrt(np.linalg.det(A)))
N = np.array([[1.0, 1.0], [-1.0, 1.0]])
close(np.linalg.det(N), 2.0)
w = integrate.dblquad(lambda b, a: math.exp(-0.5*np.array([a, b]) @ N @ np.array([a, b])), -9, 9, -9, 9)[0]
close(w, 2*math.pi)
assert abs(w - 2*math.pi/math.sqrt(2)) > 1
b = np.array([0.3, -0.7])
u = integrate.dblquad(lambda q, p: math.exp(-0.5*np.array([p, q]) @ A @ np.array([p, q]) + b @ np.array([p, q])),
                      -10, 10, -10, 10)[0]
close(u, 2*math.pi/math.sqrt(3)*math.exp(0.5*b @ np.linalg.solve(A, b)))

# f''>0 と置換後の g'' の上界
s = np.linspace(1e-3, 1, 5000)
assert np.all(0.75*s**-2.5*np.cos(s) + s**-1.5*np.sin(s) - s**-0.5*np.cos(s) > 0)
assert np.all(0.75*s**-2.5*np.cos(s) + s**-1.5*np.sin(s) - s**-0.5*np.cos(s) <= 2*s**-2.5)
assert np.max(np.abs(2*(-2*np.sin(s**2) - 4*s**2*np.cos(s**2)))) <= 12

# 演習 A1, A2, A3, B1, B2, B3, B5
close(quad(lambda a: integrate.quad(lambda q: math.exp(q*q), a, 1)[0], 0, 1), (math.e - 1)/2)
assert abs(np.linalg.det(np.array([[1, 2], [1, -1]])) + 3) < 1e-12
close(quad(lambda q: 1/(3*math.sqrt(q)), 0, 1) + quad(lambda q: 1/(6*math.sqrt(q)), 1, 4), 1.0)
for c in [0.0, 1.0, 2.5]:
    close(quad(lambda a: math.exp(-a*a/2)*math.cos(c*a), -12, 12), math.sqrt(2*math.pi)*math.exp(-c*c/2))
close(quad(lambda q: math.exp(-q/2)/(4*math.pi*q)*2*math.pi*q, 0, 200), 1.0)
# B2: モーメントで照合 E[U^2]=E[(X^2-Y^2)^2]=4、密度側は int r^2/2 q
close(quad(lambda q: q**2/2 * math.exp(-q/2)/(4*math.pi*q)*2*math.pi*q, 0, 300), 4.0)
i1 = quad(lambda q: (math.exp(-q) - math.exp(-2*q))/q if q else 1.0, 0, 1)
i2 = quad(lambda a: (math.exp(-2*a) - math.exp(-a))/a, 1, 80)
assert i1 > 0 > i2
close(quad(lambda q: abs(math.exp(-q) - 2*math.exp(-2*q)), 0, math.log(2)) , 0.25)
close(quad(lambda q: abs(math.exp(-q) - 2*math.exp(-2*q)), math.log(2), 80), 0.25)
for c in [0.5, 3.0]:
    close(quad(lambda a: math.exp(-a)*math.sin(c*a)/a if a else c, 0, 80), math.atan(c))

# C1
for n, p in itertools.product([1, 2, 3], [4.5, 6.0]):
    close(quad(lambda q: (1+q)**(-p)*q**(n-1), 0, np.inf), special.beta(n, p-n))

# C2: 期待値と分散の公式を、固定行列の厳密な2次形式モーメントと log det の数値微分で照合
rng = np.random.default_rng(0)
M = rng.standard_normal((3, 3)); A3 = M @ M.T + np.eye(3)
B3 = rng.standard_normal((3, 3)); B3 = B3 + B3.T
S = np.linalg.inv(A3)
ld = lambda s_: np.linalg.slogdet(A3 + s_*B3)[1]
h = 1e-4
close(-2*(-0.5*(ld(h)-ld(-h))/(2*h)), np.trace(S @ B3), 1e-5)
close(4*(-0.5*(ld(h)-2*ld(0)+ld(-h))/h**2), 2*np.trace(S @ B3 @ S @ B3), 1e-4)

# C3: 偏角の回数
alpha = np.linspace(0.001, 2*math.pi - 0.001, 1000)
cnt = sum(((alpha + 2*math.pi*k > 0) & (alpha + 2*math.pi*k < 5*math.pi)).astype(int) for k in range(4))
assert np.all(cnt[alpha < math.pi] == 3) and np.all(cnt[alpha >= math.pi] == 2)
close(3*math.pi/2 + 2*math.pi/2, 5*math.pi/2)

# 5.9節の級数（置換後の項別積分）と、置換後の積分の一致
ser = sum(2*(-1)**m / (math.factorial(2*m)*(4*m+1)) for m in range(12))
close(ser, quad(lambda u: 2*math.cos(u*u), 0, 1), 1e-12)

# V_n の最大: 比 2π/(n+2) の大小と V_5 > V_6
assert all((2*math.pi/(k+2) > 1) == (k <= 4) for k in range(1, 40))
assert 8*math.pi**2/15 > math.pi**3/6

print("check_ch05: all assertions passed")
