import sympy as sp

x, y, v, z, w, t = sp.symbols('x y v z w t', real=True)
m, gam, T, tau, al, sig, c, D = sp.symbols('m gamma T tau alpha sigma c D', positive=True)
U = sp.Function('U')(x)
g = sp.Function('g', positive=True)(x)      # gamma(x)
Tx = sp.Function('Tx', positive=True)(x)    # T(x)

print('--- (a) Klein-Kramers: exp(-H/T) stationary?')
rho = sp.exp(-(m*v**2/2 + U)/T)
for name, G in [('const gamma', gam), ('gamma(x)', g)]:
    KK = (-v*sp.diff(rho, x) + sp.diff((sp.diff(U, x)/m + G*v/m)*rho, v)
          + G*T/m**2*sp.diff(rho, v, 2))
    print('  ', name, '->', sp.simplify(KK/rho))

print('--- (b) Markov embedding of GLE (exponential kernel)')
rho3 = sp.exp(-(m*v**2/2 + U + tau*z**2/(2*gam))/T)
FP3 = (-v*sp.diff(rho3, x) - sp.diff(((-sp.diff(U, x) + z)/m)*rho3, v)
       - sp.diff((-z/tau - gam*v/tau)*rho3, z) + (gam*T/tau**2)*sp.diff(rho3, z, 2))
print('   residual ->', sp.simplify(FP3/rho3))

print('--- (c) Smoluchowski-Kramers multiscale expansion with gamma(x)')
u0 = sp.Function('u0')(x)
F = -sp.diff(U, x)
A1, A2 = sp.symbols('A1 A2')
for name, TT in [('T const', T), ('T(x)', Tx)]:
    L0 = lambda f: g*(-w*sp.diff(f, w) + TT*sp.diff(f, w, 2))
    L1 = lambda f: w*sp.diff(f, x) + F*sp.diff(f, w)
    u1 = w/g*sp.diff(u0, x)
    print('  ', name, 'cell residual:', sp.simplify(L0(u1) + L1(u0)))
    expr = sp.expand(L1(u1))
    P = sp.Poly(expr, w)
    mom = {0: 1, 1: 0, 2: TT}
    avg = sum(coef*mom[mon[0]] for mon, coef in P.terms())
    avg = avg.subs(sp.diff(u0, x, 2), A2).subs(sp.diff(u0, x), A1)
    drift = sp.simplify(sp.expand(avg).coeff(A1))
    diffc = sp.simplify(sp.expand(avg).coeff(A2))
    print('     drift - (F/g - T g\'/g^2) =', sp.simplify(drift - (F/g - TT*sp.diff(g, x)/g**2)))
    print('     diff  - T/g             =', sp.simplify(diffc - TT/g))

print('--- (c2) stationary flux of the limiting FP')
p = sp.exp(-U/T)
drift = F/g - T*sp.diff(g, x)/g**2
print('   T const, Boltzmann flux:', sp.simplify((drift*p - sp.diff(T/g*p, x))/p))
drift_naive = F/g
print('   naive Ito (no extra drift) flux/p:', sp.simplify((drift_naive*p - sp.diff(T/g*p, x))/p))
Phi = sp.Function('Phi')(x)
Fx = -Tx*sp.diff(Phi, x)                     # U' = T(x) Phi'
pT = sp.exp(-Phi)/Tx
driftT = Fx/g - Tx*sp.diff(g, x)/g**2
print('   T(x): p=(1/T)exp(-int U\'/T) flux:', sp.simplify((driftT*pT - sp.diff(Tx/g*pT, x))/pT))
pB = sp.exp(-Phi)                            # "local Boltzmann" exp(-int U'/T) without 1/T
print('   T(x): exp(-int U\'/T) flux/p   :', sp.simplify((driftT*pB - sp.diff(Tx/g*pB, x))/pB))

print('--- (d) alpha-convention stationary density')
Psi = sp.Function('Psi')(x)
G = sp.Function('G', positive=True)(x)
f = sp.diff(Psi, x)*G**2/2                   # Psi' = 2 f / G^2
pa = G**(-2*(1 - al))*sp.exp(Psi)
flux = (f + al*G*sp.diff(G, x))*pa - sp.diff(G**2*pa, x)/2
print('   flux ->', sp.simplify(flux/pa))
fHL = sp.Rational(1, 2) - x
GHL = sig*x*(1 - x)
cond = sp.factor(fHL - (1 - al)*GHL*sp.diff(GHL, x))
print('   Horsthemke-Lefever extremum condition:', cond)
xs = sp.solve(sp.Eq(x*(1 - x), 1/(2*(1 - al)*sig**2)), x)
print('   extra extrema:', xs)

print('--- (e) 2D non-gradient example')
b1 = -D*x - c*x*(1 - y**2)
b2 = -D*y + c*y*(1 - x**2)
p2 = sp.exp(-(x**2 + y**2)/2)
res = -sp.diff(b1*p2, x) - sp.diff(b2*p2, y) + D*(sp.diff(p2, x, 2) + sp.diff(p2, y, 2))
print('   L* p residual ->', sp.simplify(res/p2))
Jac = sp.Matrix([[sp.diff(b1, x), sp.diff(b1, y)], [sp.diff(b2, x), sp.diff(b2, y)]]).subs({x: 0, y: 0})
print('   Jacobian eigenvalues at origin:', Jac.eigenvals())
phi = (x**2 + y**2)/2
print('   b.grad(phi) =', sp.factor(sp.expand(b1*sp.diff(phi, x) + b2*sp.diff(phi, y))))
LV = sp.expand(b1*2*x + b2*2*y + 4*D)
print('   L(x^2+y^2) =', LV)

print('--- (f) drift of exp(-Delta s_tot)')
pf = sp.Function('p', positive=True)(x, t)
Ff = sp.Function('F')(x, t)
Dd = T/gam
px, pxx, pt = sp.diff(pf, x), sp.diff(pf, x, 2), sp.diff(pf, t)
A = (pt/pf + (px/pf)*(Ff/gam) + Dd*(pxx/pf - px**2/pf**2) - Ff**2/(gam*T)
     - Dd*sp.diff(Ff, x)/T + Dd*(px/pf - Ff/T)**2)
FPrhs = -sp.diff(Ff*pf, x)/gam + Dd*pxx
print('   drift/e^Y - 2*(FP rhs)/p, after p_t=FP rhs:', sp.simplify(A.subs(pt, FPrhs) - 2*FPrhs/pf))

print('--- (g) FDT identity  L1* p0 = -beta L0*(A p0) with gamma(x)')
Aobs = sp.Function('A')(x)
p0 = sp.exp(-U/T)
L0s = lambda q: sp.diff((sp.diff(U, x)*q + T*sp.diff(q, x))/g, x)
L1s = lambda q: -sp.diff(sp.diff(Aobs, x)*q/g, x)
print('   residual ->', sp.simplify((L1s(p0) + L0s(Aobs*p0)/T)/p0))

print('--- (h) Kramers intermediate-friction factor limits')
wb = sp.symbols('omega_b', positive=True)
r = sp.symbols('r', positive=True)   # r = gamma/m
lam = sp.sqrt(r**2/4 + wb**2) - r/2
print('   lam_+ * r / wb^2 as r->oo:', sp.limit(lam*r/wb**2, r, sp.oo), ';  lam_+/wb as r->0:', sp.limit(lam/wb, r, 0))
print('   root check:', sp.simplify(lam**2 + r*lam - wb**2))

print('--- (i) OU / Onsager: L = M C symmetric iff reversible; then L = sigma sigma^T / 2')
import numpy as np
from scipy.linalg import solve_continuous_lyapunov, expm
rng = np.random.default_rng(0)
S = rng.standard_normal((3, 3)); Dm = S @ S.T + np.eye(3)          # D = sigma sigma^T / 2
Phm = rng.standard_normal((3, 3)); Phm = Phm @ Phm.T + np.eye(3)   # phi = x^T Phm x / 2
M_rev = Dm @ Phm                                                    # b = -D grad phi
C = solve_continuous_lyapunov(M_rev, 2*Dm)
print('   reversible: |C - Phm^-1| =', np.abs(C - np.linalg.inv(Phm)).max(),
      ' |MC-(MC)^T| =', np.abs(M_rev @ C - (M_rev @ C).T).max(),
      ' |MC - D| =', np.abs(M_rev @ C - Dm).max())
Q = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 0.]])
M_irr = (Dm + Q) @ Phm
C2 = solve_continuous_lyapunov(M_irr, 2*Dm)
print('   irreversible: |C2 - Phm^-1| =', np.abs(C2 - np.linalg.inv(Phm)).max(),
      ' |MC-(MC)^T| =', np.abs(M_irr @ C2 - (M_irr @ C2).T).max())
K1 = expm(-M_irr*0.7) @ C2
print('   irreversible: asym of <a(t)a(0)^T> =', np.abs(K1 - K1.T).max())
