import sympy as sp

x, y, v = sp.symbols('x y v', real=True)
res = {}

# 1. Ito-Stratonovich conversion (2D, 2 noises): generator V0 + 1/2 sum V_k^2
f = sp.Function('f')(x, y)
s = [[sp.Function('s%d%d' % (i, j))(x, y) for j in range(2)] for i in range(2)]
bt = [sp.Function('bt%d' % i)(x, y) for i in range(2)]
X = [x, y]
def V(k, g):
    return sum(s[i][k] * sp.diff(g, X[i]) for i in range(2))
Lstrat = sum(bt[i] * sp.diff(f, X[i]) for i in range(2)) + sp.Rational(1, 2) * sum(V(k, V(k, f)) for k in range(2))
a = [[sum(s[i][k] * s[j][k] for k in range(2)) for j in range(2)] for i in range(2)]
bito = [bt[i] + sp.Rational(1, 2) * sum(s[k][j] * sp.diff(s[i][j], X[k]) for j in range(2) for k in range(2)) for i in range(2)]
Lito = sum(bito[i] * sp.diff(f, X[i]) for i in range(2)) + sp.Rational(1, 2) * sum(a[i][j] * sp.diff(f, X[i], X[j]) for i in range(2) for j in range(2))
res['1 Ito-Strat multi-d'] = sp.simplify(sp.expand(Lstrat - Lito)) == 0

# 2. L = d/dm d/ds with s' = exp(-int 2b/a), m' = 2/(a s')
b1 = sp.Function('b')(x); a1 = sp.Function('a')(x); g = sp.Function('g')(x)
I = sp.Function('I')(x)  # I' = 2b/a
sprime = sp.exp(-I); mprime = 2 / (a1 * sprime)
expr = (1 / mprime) * sp.diff(sp.diff(g, x) / sprime, x)
expr = expr.subs(sp.Derivative(I, x), 2 * b1 / a1).doit()
res['2 L = d/dm d/ds'] = sp.simplify(expr - (b1 * sp.diff(g, x) + a1 / 2 * sp.diff(g, x, 2))) == 0

# 3. ground state transform: L = Lap - grad Phi . grad  (1D)
Phi = sp.Function('Phi')(x)
Lop = lambda h: sp.diff(h, x, 2) - sp.diff(Phi, x) * sp.diff(h, x)
H = -sp.exp(-Phi / 2) * Lop(sp.exp(Phi / 2) * g)
VS = sp.diff(Phi, x) ** 2 / 4 - sp.diff(Phi, x, 2) / 2
res['3 ground-state transform'] = sp.simplify(H - (-sp.diff(g, x, 2) + VS * g)) == 0

# 4. generalized detailed balance for Kramers equation (x even, v odd)
m, gam, kT = sp.symbols('m gamma kT', positive=True)
U = sp.Function('U')(x)
ps = sp.exp(-(m * v ** 2 / 2 + U) / kT)
bx = v; bv = -gam * v / m - sp.diff(U, x) / m
avv = 2 * gam * kT / m ** 2
lhs_x = (bx.subs(v, -v)) * ps            # eps_x = +1
rhs_x = -bx * ps
lhs_v = -(bv.subs(v, -v)) * ps           # eps_v = -1
rhs_v = -bv * ps + sp.diff(avv * ps, v)
res['4 Kramers generalized DB'] = (sp.simplify(lhs_x - rhs_x) == 0) and (sp.simplify(lhs_v - rhs_v) == 0)
# stationarity of ps for Kramers FP
FP = -sp.diff(bx * ps, x) - sp.diff(bv * ps, v) + sp.Rational(1, 2) * sp.diff(avv * ps, v, 2)
res['4b Kramers stationarity'] = sp.simplify(FP) == 0

# 5. state-dependent D: Ito drift -D U'/kT + D', a = 2D -> zero-flux with Boltzmann
D = sp.Function('D')(x)
pB = sp.exp(-U / kT)
J = (-D * sp.diff(U, x) / kT + sp.diff(D, x)) * pB - sp.Rational(1, 2) * sp.diff(2 * D * pB, x)
res['5 isothermal drift gives Boltzmann'] = sp.simplify(J) == 0
Jnaive = (-D * sp.diff(U, x) / kT) * pB - sp.Rational(1, 2) * sp.diff(2 * D * pB, x)
res['5b naive Ito drift flux (should be nonzero)'] = sp.simplify(Jnaive / pB)

# 6. Doob h-transform: h^{-1} L(h f) = L f + a h'/h f'  when L h = 0  (1D, check identity up to (Lh/h) f)
h = sp.Function('h')(x)
L1 = lambda u: b1 * sp.diff(u, x) + a1 / 2 * sp.diff(u, x, 2)
res['6 h-transform'] = sp.simplify(L1(h * g) / h - (L1(g) + a1 * sp.diff(h, x) / h * sp.diff(g, x)) - L1(h) / h * g) == 0

# 7. CLE of birth-death: b = k - gam x, a = k + gam x -> shifted Gamma, mean & var = k/gam
k, g2 = sp.symbols('k g', positive=True)
z = sp.symbols('z', positive=True)   # z = k + g x
pz = z ** (4 * k / g2 - 1) * sp.exp(-2 * z / g2)   # density in z up to const: x = (z-k)/g
bz = k - g2 * (z - k) / g2
# zero-flux check in x: b p - 1/2 d/dx (a p), with d/dx = g d/dz
flux = (2 * k - z) * pz - sp.Rational(1, 2) * g2 * sp.diff(z * pz, z)
res['7 CLE stationary zero flux'] = sp.simplify(flux) == 0
Z0 = sp.integrate(pz, (z, 0, sp.oo), conds='none')
mz = sp.simplify(sp.integrate(z * pz, (z, 0, sp.oo), conds='none') / Z0)
vz = sp.simplify(sp.integrate(z ** 2 * pz, (z, 0, sp.oo), conds='none') / Z0 - mz ** 2)
res['7b mean x'] = sp.simplify((mz - k) / g2)
res['7c var x'] = sp.simplify(vz / g2 ** 2)

# 8. Stratonovich / anti-Ito FP forms in 1D
sg = sp.Function('sigma')(x); p = sp.Function('p')(x); bt1 = sp.Function('bt')(x)
ito = lambda drift: -sp.diff(drift * p, x) + sp.Rational(1, 2) * sp.diff(sg ** 2 * p, x, 2)
strat = -sp.diff(bt1 * p, x) + sp.Rational(1, 2) * sp.diff(sg * sp.diff(sg * p, x), x)
anti = -sp.diff(bt1 * p, x) + sp.Rational(1, 2) * sp.diff(sg ** 2 * sp.diff(p, x), x)
res['8 Strat FP'] = sp.simplify(ito(bt1 + sg * sp.diff(sg, x) / 2) - strat) == 0
res['8b anti-Ito FP'] = sp.simplify(ito(bt1 + sg * sp.diff(sg, x)) - anti) == 0

# 9. inverse Bessel-3: X = 1/R, dR = dt/R + dW -> dX = -X^2 dW (drift zero)
R = sp.symbols('R', positive=True)
drift = sp.diff(1 / R, R) * (1 / R) + sp.Rational(1, 2) * sp.diff(1 / R, R, 2)
res['9 inverse Bessel drift'] = sp.simplify(drift)

for kk, vv in res.items():
    print(kk, '->', vv)
