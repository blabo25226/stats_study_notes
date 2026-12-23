"""B5 (M7 functional analysis design) sanity checks.
1. Ground-state transform: phi^{-1} L (phi g) = (1/beta) g'' - V g,
   L = (1/beta) d^2 - U' d, phi = exp(beta U/2), V = (beta/4) U'^2 - (1/2) U''.
2. OU generator L = (s^2/2) d^2 - th x d : Hermite eigenfunctions, eigenvalues -n th.
3. Karhunen-Loeve for Brownian motion on [0,1]: sum of eigenvalues = 1/2,
   and eigen-equation for K(s,t)=min(s,t).
4. Stochastic convolution variance for heat eq. with space-time white noise:
   sum_k (1-exp(-2 lam_k t))/(2 lam_k), lam_k = k^2 (d=1) converges.
5. Deficiency: -i u' = i u  -> u = exp(-x) in L2(0,inf).
6. Legendre transform of |x|^p/p is |y|^q/q (numeric check).
"""
import sympy as sp
import numpy as np

x, beta, th, s, t = sp.symbols('x beta theta sigma t', positive=True)
U = sp.Function('U')(x)
g = sp.Function('g')(x)

# 1
phi = sp.exp(beta * U / 2)
L = lambda f: sp.diff(f, x, 2) / beta - sp.diff(U, x) * sp.diff(f, x)
lhs = sp.simplify(L(phi * g) / phi)
V = beta / 4 * sp.diff(U, x) ** 2 - sp.diff(U, x, 2) / 2
rhs = sp.diff(g, x, 2) / beta - V * g
print('1 ground-state transform residual:', sp.simplify(lhs - rhs))

# 2
xx = sp.symbols('xx', real=True)
ok = True
for n in range(6):
    # stationary variance v = s^2/(2 th); eigenfunction He_n(x/sqrt(v))
    v = s ** 2 / (2 * th)
    z = xx / sp.sqrt(v)
    He = sp.simplify(2 ** (-sp.Rational(n, 2)) * sp.hermite(n, z / sp.sqrt(2)))
    Lf = s ** 2 / 2 * sp.diff(He, xx, 2) - th * xx * sp.diff(He, xx)
    res = sp.simplify(Lf + n * th * He)
    ok = ok and (res == 0)
print('2 OU eigenvalues -n*theta with Hermite He_n:', ok)

# Gaussian Poincare constant check for f = x (n=1): Var = v, Dirichlet form = (s^2/2)*1
v = s ** 2 / (2 * th)
print('2b Var/Dirichlet for f=x (should be 1/theta):', sp.simplify(v / (s ** 2 / 2)))

# 3
n = sp.symbols('n', integer=True, positive=True)
lam = 1 / ((n - sp.Rational(1, 2)) ** 2 * sp.pi ** 2)
print('3 sum of KL eigenvalues:', sp.summation(lam, (n, 1, sp.oo)))
u, w = sp.symbols('u w', positive=True)
for k in range(1, 4):
    om = (k - sp.Rational(1, 2)) * sp.pi
    e = sp.sin(om * u)
    integ = sp.integrate(u * e, (u, 0, w)) + w * sp.integrate(e, (u, w, 1))
    print('3 KL eigen-eq residual k=%d:' % k, sp.simplify(integ - sp.sin(om * w) / om ** 2))

# 4
tt = 1.0
for d in (1, 2):
    for N in (10 ** 3, 10 ** 4, 10 ** 5):
        k = np.arange(1, N + 1, dtype=float)
        lamk = k ** (2.0 / d)  # Weyl: lam_k ~ k^{2/d}
        val = np.sum((1 - np.exp(-2 * lamk * tt)) / (2 * lamk))
        print('4 d=%d N=%d partial sum=%.5f' % (d, N, val))

# 5
X = sp.symbols('X', positive=True)
print('5 ||exp(-x)||^2 on (0,inf):', sp.integrate(sp.exp(-2 * X), (X, 0, sp.oo)))

# 6
p = 3.0
q = p / (p - 1)
ys = np.linspace(-2, 2, 9)
grid = np.linspace(-20, 20, 400001)
err = 0.0
for y in ys:
    conj = np.max(grid * y - np.abs(grid) ** p / p)
    err = max(err, abs(conj - abs(y) ** q / q))
print('6 max error of Legendre transform |x|^p/p -> |y|^q/q:', err)
