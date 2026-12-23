# -*- coding: utf-8 -*-
"""SDE application index: symbolic checks (sympy)."""
import sympy as sp

print("=== A. telegraph model: mean and Fano factor ===")
kon, koff, s, d = sp.symbols('k_on k_off s delta', positive=True)
g, m, gm, m2 = sp.symbols('g m gm m2')
# g = E[G], m = E[n], gm = E[G n], m2 = E[n^2]; G in {0,1}
eqs = [
    sp.Eq(kon*(1-g) - koff*g, 0),
    sp.Eq(s*g - d*m, 0),
    # d/dt E[G n] = kon*(E[n]-E[Gn]) - koff*E[Gn] + s*E[G] - d*E[Gn]   (G^2=G)
    sp.Eq(kon*(m-gm) - koff*gm + s*g - d*gm, 0),
    # d/dt E[n^2] = 2 s E[G n] + s E[G] - 2 d E[n^2] + d E[n]
    sp.Eq(2*s*gm + s*g - 2*d*m2 + d*m, 0),
]
_u = [g, m, gm, m2]
_A, _rhs = sp.linear_eq_to_matrix(eqs, _u)
sol = dict(zip(_u, _A.LUsolve(_rhs)))  # 線形系なので直接解く
mean = sp.simplify(sol[m])
var = sp.simplify(sol[m2] - sol[m]**2)
fano = sp.simplify(var/mean)
print("mean =", mean)
print("Fano-1 =", sp.factor(sp.simplify(fano-1)))
claim = s*koff/((kon+koff)*(kon+koff+d))
print("Fano claim ok:", sp.simplify(fano-1-claim) == 0)

print("=== B. window averages of sigma*W ===")
u, v, D_, sig = sp.symbols('u v Delta sigma', positive=True)
def cov_avg(i, j):
    # Cov(A_i, A_j), A_i = (1/Delta) int_{(i-1)Delta}^{i Delta} sigma W_s ds, i<=j
    if i == j:
        a0, a1 = (i-1)*D_, i*D_
        # 2 * int_{a0}^{a1} int_{a0}^{t} s ds dt
        val = 2*sp.integrate(sp.integrate(u, (u, a0, v)), (v, a0, a1))
    else:
        a0, a1 = (i-1)*D_, i*D_
        b0, b1 = (j-1)*D_, j*D_
        val = sp.integrate(sp.integrate(u, (u, a0, a1)), (v, b0, b1))
    return sig**2*val/D_**2
def var_diff(i, j):
    return sp.simplify(cov_avg(i, i) + cov_avg(j, j) - 2*cov_avg(i, j))
print("Var(A2-A1) =", var_diff(1, 2))
print("Var(A3-A1) =", var_diff(1, 3), " claim sigma^2(2Delta-Delta/3)=", sp.simplify(sig**2*(2*D_-D_/3)))
c = sp.simplify(cov_avg(2, 3) - cov_avg(2, 2) - cov_avg(1, 3) + cov_avg(1, 2))
print("Cov(A2-A1, A3-A2) =", c)

print("=== C. position-dependent friction: stationary density ===")
x, kT = sp.symbols('x k_BT', positive=True)
U = sp.Function('U')(x)
gam = sp.Function('gamma')(x)
b = -sp.diff(U, x)/gam + kT*sp.diff(1/gam, x)
a = 2*kT/gam
p = sp.exp(-U/kT)
J = b*p - sp.Rational(1, 2)*sp.diff(a*p, x)
print("current for Boltzmann density (should be 0):", sp.simplify(J))
# Ito without the correction term
b0 = -sp.diff(U, x)/gam
J0 = b0*p - sp.Rational(1, 2)*sp.diff(a*p, x)
print("current without correction:", sp.simplify(J0/p))

print("=== D. Wright-Fisher: fixation and Beta stationary ===")
N, sel, uu, vv = sp.symbols('N s u v', positive=True)
fix = (1-sp.exp(-4*N*sel*x))/(1-sp.exp(-4*N*sel))
Lfix = sel*x*(1-x)*sp.diff(fix, x) + x*(1-x)/(4*N)*sp.diff(fix, x, 2)
print("L u =", sp.simplify(Lfix))
bm = vv*(1-x) - uu*x
am = x*(1-x)/(2*N)
pb = x**(4*N*vv-1)*(1-x)**(4*N*uu-1)
Jb = bm*pb - sp.Rational(1, 2)*sp.diff(am*pb, x)
print("current for Beta(4Nv,4Nu):", sp.simplify(Jb))

print("=== E. Feller branching diffusion: extinction ===")
r, sd2 = sp.symbols('r sigma_d2', positive=True)
ue = sp.exp(-2*r*x/sd2)
print("L u =", sp.simplify(r*x*sp.diff(ue, x) + sd2*x/2*sp.diff(ue, x, 2)))

print("=== F. FP -> Schroedinger ===")
Dc = sp.symbols('D', positive=True)
psi = sp.Function('psi')(x)
pp = sp.exp(-U/(2*Dc))*psi
rhs = sp.diff(sp.diff(U, x)*pp, x) + Dc*sp.diff(pp, x, 2)
Vs = sp.diff(U, x)**2/(4*Dc) - sp.diff(U, x, 2)/2
claimF = sp.exp(-U/(2*Dc))*(Dc*sp.diff(psi, x, 2) - Vs*psi)
print("diff:", sp.simplify(rhs-claimF))

print("=== G. bursty production: gamma stationary ===")
k, bb, y = sp.symbols('k b y', positive=True)
al = k/d
pg = x**(al-1)*sp.exp(-x/bb)
# stationary: 0 = d/dx(delta x p) + k int_0^x (1/b) e^{-(x-y)/b} p(y) dy - k p
# e^{-(x-y)/b} e^{-y/b} = e^{-x/b} は y によらないので外へ出し、int_0^x y^{al-1} dy = x^al/al (al>0) を使う
assert sp.simplify(sp.exp(-(x-y)/bb)*sp.exp(-y/bb) - sp.exp(-x/bb)) == 0
integ = sp.exp(-x/bb)/bb * x**al/al
res = sp.diff(d*x*pg, x) + k*integ - k*pg
print("residual:", sp.simplify(res))

print("=== H. ruin: exponential claims ===")
lam, mm, cc, th, R = sp.symbols('lambda m c theta R', positive=True)
# Lundberg: lam*(M(R)-1) = c R, M(R)=1/(1-mR)
Rex = sp.solve(sp.Eq(lam*(1/(1-mm*R)-1), cc*R), R)
print("exact adjustment coefficient:", [sp.simplify(z) for z in Rex])
Rd = 2*(cc-lam*mm)/(lam*2*mm**2)
print("diffusion exponent:", sp.simplify(Rd), " ratio diff/exact:", sp.simplify(Rd/(1/mm-lam/cc)))

print("=== I. Gompertz log transform ===")
al2, be2, s2 = sp.symbols('alpha beta sigma', positive=True)
# dX=(alpha-beta log X)X dt + sigma X dW ; Y=log X: drift = b/X - a/(2X^2)
X = sp.symbols('X', positive=True)
driftY = (al2-be2*sp.log(X))*X/X - (s2*X)**2/(2*X**2)
print("drift of log X:", sp.simplify(driftY))

print("=== J. Lyapunov for LNA / LIM (scalar sanity) ===")
lam2, q = sp.symbols('lambda q', positive=True)
C0 = q/(2*lam2)
print("B C + C B^T + Q =", sp.simplify(-lam2*C0 - C0*lam2 + q))
