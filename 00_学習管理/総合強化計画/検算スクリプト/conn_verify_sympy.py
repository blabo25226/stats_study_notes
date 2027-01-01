# -*- coding: utf-8 -*-
# SymPy checks for the SDE / generator / FP connection note.
import sympy as sp

x, y = sp.symbols('x y', real=True)
D, theta, k, gam, kap, sig, om = sp.symbols('D theta k gamma kappa sigma omega', positive=True)
results = []


def check(name, expr):
    e = sp.simplify(sp.expand(expr))
    results.append((name, e == 0, e))


# 1. ground-state transform, 1D, general U, general D
U = sp.Function('U')(x)
psi = sp.Function('psi')(x)
f = sp.exp(U / (2 * D)) * psi
Lf = D * sp.diff(f, x, 2) - sp.diff(U, x) * sp.diff(f, x)
V = sp.diff(U, x) ** 2 / (4 * D) - sp.diff(U, x, 2) / 2
check('1a ground-state transform (function side)',
      sp.exp(-U / (2 * D)) * (-Lf) - (-D * sp.diff(psi, x, 2) + V * psi))
p = sp.exp(-U / (2 * D)) * psi
Lsp = D * sp.diff(p, x, 2) + sp.diff(sp.diff(U, x) * p, x)
check('1b ground-state transform (density side)',
      sp.exp(U / (2 * D)) * (-Lsp) - (-D * sp.diff(psi, x, 2) + V * psi))

# 2. general reversible 1D: L = (1/(2 pi)) (pi a f')'
a = sp.Function('a')(x)
pi_ = sp.Function('pi', positive=True)(x)
g = psi / sp.sqrt(pi_)
Lg = sp.diff(pi_ * a * sp.diff(g, x), x) / (2 * pi_)
Vgen = sp.diff(a * sp.diff(sp.sqrt(pi_), x), x) / (2 * sp.sqrt(pi_))
check('2 general reversible transform',
      sp.sqrt(pi_) * (-Lg) - (-sp.diff(a * sp.diff(psi, x), x) / 2 + Vgen * psi))

# 3. OU <-> harmonic oscillator
for n in range(0, 5):
    z = x * sp.sqrt(theta / D)
    He = 2 ** (-sp.Rational(n, 2)) * sp.hermite(n, z / sp.sqrt(2))
    LHe = D * sp.diff(He, x, 2) - theta * x * sp.diff(He, x)
    check('3a OU eigenfunction n=%d (L He_n = -n theta He_n)' % n, LHe + n * theta * He)
    psin = He * sp.exp(-theta * x ** 2 / (4 * D))
    Vou = theta ** 2 * x ** 2 / (4 * D) - theta / 2
    Hpsi = -D * sp.diff(psin, x, 2) + Vou * psin
    check('3b Schrodinger side n=%d (H psi_n = n theta psi_n)' % n, Hpsi - n * theta * psin)

# 4. 1D stationary solution with constant flux
Phi = sp.Function('Phi')(x)
S = sp.Function('S')(x)
C, J0 = sp.symbols('C J0')
b1 = a * sp.diff(Phi, x) / 2
p1 = sp.exp(Phi) / a * (C - 2 * J0 * S)
flux = b1 * p1 - sp.diff(a * p1, x) / 2
flux = flux.subs(sp.Derivative(S, x), sp.exp(-Phi))
check('4 1D stationary formula: flux == J0', flux - J0)

# 5. gene-expression diffusion approximation b = k - gamma x, a = k + gamma x
bg = k - gam * x
ag = k + gam * x
pg = (k + gam * x) ** (4 * k / gam - 1) * sp.exp(-2 * x)
check('5a gene expression: zero flux', (bg * pg - sp.diff(ag * pg, x) / 2) / pg)
# moments with numeric parameters
kv, gv = sp.Rational(3), sp.Rational(1, 2)
pgn = pg.subs({k: kv, gam: gv})
lo = -kv / gv
Z = sp.integrate(pgn, (x, lo, sp.oo))
m1 = sp.integrate(x * pgn, (x, lo, sp.oo)) / Z
m2 = sp.integrate(x ** 2 * pgn, (x, lo, sp.oo)) / Z
results.append(('5b gene expression mean == k/gamma', sp.simplify(m1 - kv / gv) == 0, sp.simplify(m1)))
results.append(('5c gene expression var == k/gamma', sp.simplify(m2 - m1 ** 2 - kv / gv) == 0, sp.simplify(m2 - m1 ** 2)))

# 6. CIR stationary density
bc = kap * (theta - x)
ac = sig ** 2 * x
pc = x ** (2 * kap * theta / sig ** 2 - 1) * sp.exp(-2 * kap * x / sig ** 2)
check('6 CIR: zero flux', (bc * pc - sp.diff(ac * pc, x) / 2) / pc)

# 7. 2D decomposition L f = (1/(2 pi)) div(pi a grad f) + (J_pi/pi) . grad f
X = (x, y)
a11 = sp.Function('a11')(x, y)
a12 = sp.Function('a12')(x, y)
a22 = sp.Function('a22')(x, y)
A = sp.Matrix([[a11, a12], [a12, a22]])
P = sp.Function('P', positive=True)(x, y)
B = sp.Matrix([sp.Function('b1')(x, y), sp.Function('b2')(x, y)])
F = sp.Function('f')(x, y)
gradF = sp.Matrix([sp.diff(F, v) for v in X])
LF = (B.T * gradF)[0] + sp.Rational(1, 2) * sum(A[i, j] * sp.diff(F, X[i], X[j]) for i in range(2) for j in range(2))
divaP = sp.Matrix([sum(sp.diff(A[i, j] * P, X[j]) for j in range(2)) for i in range(2)])
J = B * P - divaP / 2
aG = A * gradF
SF = sum(sp.diff(P * aG[i], X[i]) for i in range(2)) / (2 * P)
AF = (J.T * gradF)[0] / P
check('7 2D decomposition L = S + A', LF - SF - AF)

# 8. time reversal identity  L*(f p) - f L* p = p * barL f
def Lstar(q):
    return -sum(sp.diff(B[i] * q, X[i]) for i in range(2)) + sp.Rational(1, 2) * sum(
        sp.diff(A[i, j] * q, X[i], X[j]) for i in range(2) for j in range(2))


barb = -B + divaP / P
barLF = (barb.T * gradF)[0] + sp.Rational(1, 2) * sum(A[i, j] * sp.diff(F, X[i], X[j]) for i in range(2) for j in range(2))
check('8 time reversal identity', Lstar(F * P) - F * Lstar(P) - P * barLF)

# 9. Gamma_2 for L = Laplacian - grad U . grad in 2D
U2 = sp.Function('U')(x, y)


def Lg2(h):
    return sum(sp.diff(h, v, 2) for v in X) - sum(sp.diff(U2, v) * sp.diff(h, v) for v in X)


def Gam(h1, h2):
    return sp.Rational(1, 2) * (Lg2(h1 * h2) - h1 * Lg2(h2) - h2 * Lg2(h1))


G1 = Gam(F, F)
check('9a Gamma(f) = |grad f|^2', G1 - sum(sp.diff(F, v) ** 2 for v in X))
G2 = sp.Rational(1, 2) * (Lg2(G1) - 2 * Gam(F, Lg2(F)))
HS = sum(sp.diff(F, X[i], X[j]) ** 2 for i in range(2) for j in range(2))
HessU = sum(sp.diff(U2, X[i], X[j]) * sp.diff(F, X[i]) * sp.diff(F, X[j]) for i in range(2) for j in range(2))
check('9b Gamma_2(f) = |Hess f|^2 + grad f^T Hess U grad f', G2 - HS - HessU)

# 10. MFPT formula (reflecting at l, absorbing at r):  T' = -(1/D) e^{U/D} G,  G' = e^{-U/D}
Gf = sp.Function('G')(x)
Tp = -sp.exp(U / D) * Gf / D
Tpp = sp.diff(Tp, x).subs(sp.Derivative(Gf, x), sp.exp(-U / D))
check('10 MFPT: D T\'\' - U\' T\' = -1', D * Tpp - sp.diff(U, x) * Tp + 1)

# 11. rotational OU in 2D: b = -(I + om R) x, a = 2 I, pi = N(0, I)
R = sp.Matrix([[0, -1], [1, 0]])
xv = sp.Matrix([x, y])
brot = -(sp.eye(2) + om * R) * xv
pig = sp.exp(-(x ** 2 + y ** 2) / 2) / (2 * sp.pi)
Jrot = brot * pig - sp.Matrix([sp.diff(2 * pig, x), sp.diff(2 * pig, y)]) / 2
check('11a rotational OU: div J_pi = 0', sp.diff(Jrot[0], x) + sp.diff(Jrot[1], y))
check('11b rotational OU: J_pi = -om R x pi', (Jrot + om * R * xv * pig).norm() ** 2)
ep = sp.integrate(sp.integrate(sp.simplify(2 * (Jrot.T * Jrot)[0] / (2 * pig)), (x, -sp.oo, sp.oo)), (y, -sp.oo, sp.oo))
results.append(('11c rotational OU: entropy production rate == 2 om^2', sp.simplify(ep - 2 * om ** 2) == 0, sp.simplify(ep)))

# 12. diffusion chain rule  L log h = L h / h - Gamma(h)/h^2, 1D general a, b
h = sp.Function('h', positive=True)(x)
bb = sp.Function('b')(x)


def L1(q):
    return bb * sp.diff(q, x) + a * sp.diff(q, x, 2) / 2


check('12 chain rule L log h', L1(sp.log(h)) - L1(h) / h + (a * sp.diff(h, x) ** 2 / 2) / h ** 2)

# 13. elastic (Robin) boundary: backward f'(0) = c f(0)  <->  forward p'(0) = c p(0) for L = (1/2) d^2/dx^2 on [0, oo)
c0 = sp.symbols('c0', positive=True)
ftest = sp.exp(-x) * (1 + (1 + c0) * x)          # f(0)=1, f'(0) = c0
ptest = sp.exp(-2 * x) * (1 + (2 + c0) * x)      # p(0)=1, p'(0) = c0
lhs = sp.integrate(sp.diff(ftest, x, 2) / 2 * ptest, (x, 0, sp.oo))
rhs = sp.integrate(ftest * sp.diff(ptest, x, 2) / 2, (x, 0, sp.oo))
results.append(('13 Robin pair: int (Lf) p == int f (L* p)', sp.simplify(lhs - rhs) == 0, sp.simplify(lhs - rhs)))

ok = True
for name, flag, e in results:
    print(('OK   ' if flag else 'FAIL ') + name + ('' if flag else '   residual: %s' % e))
    ok = ok and flag
print('ALL OK' if ok else 'SOME FAILED')
