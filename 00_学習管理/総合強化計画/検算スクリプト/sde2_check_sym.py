# -*- coding: utf-8 -*-
"""Symbolic checks for the note '特殊な確率微分方程式の体系2'."""
import sympy as sp

t, T, x, a, b, c = sp.symbols('t T x a b c', real=True)
res = {}

# (B1) linear BSDE  -dY = (aY + bZ + c)dt - Z dW, Y_T = W_T  <->  u_t + u_xx/2 + a u + b u_x + c = 0
u = sp.exp(a*(T-t))*x + b*(T-t)*sp.exp(a*(T-t)) + c*(sp.exp(a*(T-t))-1)/a
pde = sp.diff(u, t) + sp.diff(u, x, 2)/2 + a*u + b*sp.diff(u, x) + c
res['B1 linear BSDE PDE residual'] = sp.simplify(pde)
res['B1 terminal'] = sp.simplify(u.subs(t, T) - x)

# (B2) Hopf-Cole: v = exp(u):  (v_t + v_xx/2)/v = u_t + u_xx/2 + u_x^2/2
uf = sp.Function('u')(t, x)
v = sp.exp(uf)
lhs = (sp.diff(v, t) + sp.diff(v, x, 2)/2)/v
rhs = sp.diff(uf, t) + sp.diff(uf, x, 2)/2 + sp.diff(uf, x)**2/2
res['B2 Hopf-Cole identity'] = sp.simplify(lhs - rhs)

# (B3) coupled FBSDE counterexample dX = Y dt, dY = -X dt, X_0 = x0, Y_T = -X_T
x0, cc, TT = sp.symbols('x0 cc TT', real=True)
X = x0*sp.cos(TT) + cc*sp.sin(TT)
Y = -x0*sp.sin(TT) + cc*sp.cos(TT)
eq = sp.expand(Y + X)
res['B3 coefficient of cc at T=3pi/4'] = sp.simplify(eq.coeff(cc).subs(TT, 3*sp.pi/4))
res['B3 remaining term at T=3pi/4 (x0=1)'] = sp.simplify(eq.subs(cc, 0).subs({TT: 3*sp.pi/4, x0: 1}))

# (D1) Kubo oscillator: Stratonovich -> Ito correction (1/2) sum_j sigma_j d_j sigma_i
q, p, s = sp.symbols('q p sigma', real=True)
sig = sp.Matrix([s*p, -s*q])
z = sp.Matrix([q, p])
corr = sp.Matrix([sum(sig[j]*sp.diff(sig[i], z[j]) for j in range(2))/2 for i in range(2)])
res['D1 Kubo Ito correction'] = list(corr)

# (D2) symplecticity: (J S)^T J + J (J S) = 0 for symmetric S (n = 2)
n = 2
S = sp.Matrix(2*n, 2*n, lambda i, j: sp.Symbol('s%d%d' % (min(i, j), max(i, j))))
J = sp.Matrix(sp.BlockMatrix([[sp.zeros(n), sp.eye(n)], [-sp.eye(n), sp.zeros(n)]]))
res['D2 (JS)^T J + J J S'] = sp.simplify((J*S).T*J + J*(J*S)) == sp.zeros(2*n)

# (D3) Klein-Kramers stationary density: p = exp(-beta (U + m v^2/2))
vv, m, g, kT = sp.symbols('v m gamma kT', positive=True)
U = sp.Function('U')(x)
P = sp.exp(-(U + m*vv**2/2)/kT)
kk = -vv*sp.diff(P, x) + sp.diff((g*vv + sp.diff(U, x))*P, vv)/m + g*kT/m**2*sp.diff(P, vv, 2)
res['D3 Klein-Kramers stationary residual'] = sp.simplify(kk/P)

# (F1) BM on sphere S^{n-1}: Ito correction of dX = (I - X X^T) o dB, n = 3
xs = sp.symbols('x1:4', real=True)
nn = 3
sg = sp.Matrix(nn, nn, lambda i, k: (1 if i == k else 0) - xs[i]*xs[k])
corrF = [sp.expand(sum(sg[j, k]*sp.diff(sg[i, k], xs[j]) for j in range(nn) for k in range(nn))/2) for i in range(nn)]
r2 = sum(xi**2 for xi in xs)
res['F1 sphere correction / x_i at |x|=1'] = [sp.simplify((ci/xi).subs(xs[2]**2, 1 - xs[0]**2 - xs[1]**2)) for ci, xi in zip(corrF, xs)]

# (F2) Laplace-Beltrami on S^2 in (theta, phi): drift -1/2 g^{jk} Gamma^i_{jk}
th, ph = sp.symbols('theta phi', positive=True)
co = [th, ph]
gm = sp.diag(1, sp.sin(th)**2)
gi = gm.inv()
def Gam(i, j, k):
    return sum(gi[i, l]*(sp.diff(gm[l, j], co[k]) + sp.diff(gm[l, k], co[j]) - sp.diff(gm[j, k], co[l])) for l in range(2))/2
drift = [sp.simplify(-sum(gi[j, k]*Gam(i, j, k) for j in range(2) for k in range(2))/2) for i in range(2)]
res['F2 S^2 Ito drift (theta, phi)'] = drift

# (G1) regime switching dX = (s I - d X) dt + sigma dW, I in {0,1}, rates kon, koff: stationary variance
sr, d, kon, koff, sgm = sp.symbols('s d k_on k_off sigma', positive=True)
EI, EX, EXI, EX2 = sp.symbols('EI EX EXI EX2')
eqs = [kon*(1-EI) - koff*EI,
       sr*EI - d*EX,
       sr*EI - d*EXI + kon*EX - (kon+koff)*EXI,
       2*sr*EXI - 2*d*EX2 + sgm**2]
sol = sp.solve(eqs, [EI, EX, EXI, EX2], dict=True)[0]
var = sp.simplify(sol[EX2] - sol[EX]**2)
pi_on = kon/(kon+koff)
claim = sgm**2/(2*d) + (sr/d)**2*pi_on*(1-pi_on)*d/(d+kon+koff)
res['G1 variance formula residual'] = sp.simplify(var - claim)

# (K1) scalar Kalman-Bucy stationary Riccati 2 a P + b^2 - c^2 P^2 / r = 0
aa, bb, ccc, r = sp.symbols('a b c r', positive=True)
Pst = (aa*r + sp.sqrt(aa**2*r**2 + bb**2*ccc**2*r))/ccc**2
res['K1 Riccati residual'] = sp.simplify(2*aa*Pst + bb**2 - ccc**2*Pst**2/r)

# (L1) time reversal for OU: p_t = N(0, v_t); q(t,x) = p(T-t,x) solves FP with drift -b + sigma^2 d_x log p
thh, v0 = sp.symbols('theta_ou v0', positive=True)
vt = v0*sp.exp(-2*thh*t) + sgm**2/(2*thh)*(1-sp.exp(-2*thh*t))
pt = sp.exp(-x**2/(2*vt))/sp.sqrt(2*sp.pi*vt)
fp_fwd = sp.simplify((sp.diff(pt, t) - (sp.diff(thh*x*pt, x) + sgm**2/2*sp.diff(pt, x, 2)))/pt)
res['L1 forward FP residual (OU)'] = fp_fwd
tau = sp.symbols('tau', positive=True)
qq = pt.subs(t, T - tau)
bbar = (thh*x + sgm**2*sp.diff(sp.log(pt), x)).subs(t, T - tau)
rev = sp.simplify((sp.diff(qq, tau) - (-sp.diff(bbar*qq, x) + sgm**2/2*sp.diff(qq, x, 2)))/qq)
res['L1 reverse FP residual (OU)'] = rev

# (L2) probability flow ODE, 1D with sigma(x): FP == continuity eq with velocity b - (1/2) d_x(sigma^2) - (1/2) sigma^2 d_x log p
pf = sp.Function('p')(x)
bf = sp.Function('b')(x)
sf = sp.Function('sigma')(x)
fp_rhs = -sp.diff(bf*pf, x) + sp.diff(sf**2*pf, x, 2)/2
vel = bf - sp.diff(sf**2, x)/2 - sf**2*sp.diff(sp.log(pf), x)/2
res['L2 probability-flow identity'] = sp.simplify(fp_rhs + sp.diff(vel*pf, x))

# (M1) resetting: stationary density, MFPT
D, rr, xr = sp.symbols('D r x_r', positive=True)
al = sp.sqrt(rr/D)
y = sp.symbols('y', real=True)
pr_right = al/2*sp.exp(-al*(y - xr))
pr_left = al/2*sp.exp(al*(y - xr))
res['M1 bulk residual right'] = sp.simplify(D*sp.diff(pr_right, y, 2) - rr*pr_right)
res['M1 jump condition D*[p\'] + r'] = sp.simplify(D*(sp.diff(pr_right, y) - sp.diff(pr_left, y)).subs(y, xr) + rr)
res['M1 normalisation'] = sp.simplify(sp.integrate(pr_right, (y, xr, sp.oo)) + sp.integrate(pr_left, (y, -sp.oo, xr)))
A, B = sp.symbols('A B')
Tm = A + B*sp.exp(-al*y)            # bounded solution of D T'' - r T + r T(x_r) = -1, T(0) = 0
Txr = Tm.subs(y, xr)
solAB = sp.solve([Tm.subs(y, 0), sp.simplify(D*sp.diff(Tm, y, 2) - rr*Tm + rr*Txr + 1).subs(y, 1) ,], [A, B], dict=True)[0]
Tsol = Tm.subs(solAB)
res['M1 MFPT ODE residual'] = sp.simplify(D*sp.diff(Tsol, y, 2) - rr*Tsol + rr*Tsol.subs(y, xr) + 1)
res['M1 MFPT at x_r minus (exp(al x_r)-1)/r'] = sp.simplify(Tsol.subs(y, xr) - (sp.exp(al*xr) - 1)/rr)
zz = sp.symbols('z', positive=True)
res['M1 optimal z (z/2 = 1 - exp(-z))'] = sp.nsolve(zz/2 - 1 + sp.exp(-zz), zz, 1.5)

# (M2) QSD of BM with drift -mu killed at 0: p = x exp(-mu x), L* p = mu p' + p''/2 = -(mu^2/2) p
mu = sp.symbols('mu', positive=True)
pq = y*sp.exp(-mu*y)
res['M2 QSD eigen residual'] = sp.simplify(mu*sp.diff(pq, y) + sp.diff(pq, y, 2)/2 + mu**2/2*pq)

# (N1) Kolmogorov diffusion dX = V dt, dV = dW: covariance of (X_t, V_t)
ss = sp.symbols('s', positive=True)
tt = sp.symbols('t', positive=True)
res['N1 Var X, Cov, Var V'] = [sp.integrate((tt-ss)**2, (ss, 0, tt)), sp.integrate((tt-ss), (ss, 0, tt)), tt]

# (A1) Kuramoto linearisation around uniform state: growth rate of first Fourier mode
K, Dk, eps = sp.symbols('K D_k epsilon', positive=True)
thv, phv = sp.symbols('theta_v phi_v', real=True)
eta = sp.cos(thv)
force = K*sp.integrate(sp.sin(phv - thv)*eps*sp.cos(phv), (phv, 0, 2*sp.pi))
rhs = -sp.diff(force/(2*sp.pi), thv) + Dk*eps*sp.diff(eta, thv, 2)
res['A1 Kuramoto growth rate'] = sp.simplify(rhs/(eps*eta))

for k_, v_ in res.items():
    print(k_, '=>', v_)
