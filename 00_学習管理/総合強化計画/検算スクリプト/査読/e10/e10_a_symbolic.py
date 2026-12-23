# -*- coding: utf-8 -*-
"""E10-A: symbolic checks for PH0 roadmap and math-physics index."""
import sympy as sp
x, y, t, s, p, v = sp.symbols('x y t s p v', real=True)
g, m, k, kT, D, eps, w, kap, tau = sp.symbols('gamma m k T D epsilon omega kappa tau', positive=True)
U = sp.Function('U')(x)
beta = 1/kT


def ok(name, expr):
    r = sp.simplify(expr)
    print(('OK  ' if r == 0 else 'NG  ') + name + ('' if r == 0 else '  residual=' + str(r)))


# --- FP / Langevin
rho = sp.exp(-(p**2/(2*m)+U)/kT)
ok('underdamped FP stationary', -p/m*sp.diff(rho, x)+sp.diff(U, x)*sp.diff(rho, p)
   + g/m*sp.diff(p*rho, p)+g*kT*sp.diff(rho, p, 2))
Dx = sp.Function('D')(x)
cur = lambda b, q: b*q-sp.diff(Dx*q, x)
B = sp.exp(-U/kT)
ok('Ito with D-prime: Boltzmann', cur(-Dx*sp.diff(U, x)/kT+sp.diff(Dx, x), B))
ok('Ito w/o D-prime: B/D', cur(-Dx*sp.diff(U, x)/kT, B/Dx))
S = sp.sqrt(2*Dx)
ok('Strat: ito correction = D-prime/2', S*sp.diff(S, x)/2-sp.diff(Dx, x)/2)
ok('Strat: B/sqrt(D)', cur(-Dx*sp.diff(U, x)/kT+sp.diff(Dx, x)/2, B/sp.sqrt(Dx)))
q = sp.Function('q')(x)
ok('FP form d_x[D(bU p + p)]', -cur(-Dx*sp.diff(U, x)/kT+sp.diff(Dx, x), q)-Dx*(sp.diff(U, x)*q/kT+sp.diff(q, x)))
G = sp.Function('g')(x)
ok('position-dep friction (index F2)', (-sp.diff(U, x)/G+kT*sp.diff(1/G, x))*B-sp.diff(kT/G*B, x))
# --- Schroedinger
psi = sp.Function('psi')(x)
h = sp.exp(-U/(2*kT))
lhs = D*sp.diff(sp.diff(U, x)/kT*h*psi+sp.diff(h*psi, x), x)/h
V = D*((sp.diff(U, x)/kT)**2/4-sp.diff(U, x, 2)/kT/2)
ok('FP->Schroedinger', lhs-(D*sp.diff(psi, x, 2)-V*psi))
A = lambda f: sp.diff(f, x)+sp.diff(U, x)/(2*kT)*f
Ad = lambda f: -sp.diff(f, x)+sp.diff(U, x)/(2*kT)*f
ok('H = D A^+ A', D*Ad(A(psi))-(-D*sp.diff(psi, x, 2)+V*psi))
# --- generator in Sturm-Liouville form: which p, w gives -Lf = lambda f ?
f = sp.Function('f')(x)
Lf = -sp.diff(U, x)/g*sp.diff(f, x)+kT/g*sp.diff(f, x, 2)
ok('L f = D e^{bU}(e^{-bU} f\')\' ', Lf-kT/g/B*sp.diff(B*sp.diff(f, x), x))
Uh = k*x**2/2
f1 = x
Bh = sp.exp(-Uh/kT)
print('SL eigenvalue for f=x, p=w=e^{-bU}      :', sp.simplify(-sp.diff(Bh*sp.diff(f1, x), x)/(Bh*f1)), ' (doc: k/gamma)')
print('SL eigenvalue for f=x, p=D e^{-bU}      :', sp.simplify(-sp.diff(kT/g*Bh*sp.diff(f1, x), x)/(Bh*f1)))
# --- HJ
b, a = sp.symbols('b a', positive=True)
ok('HJ V\'=-2b/a', b*(-2*b/a)+a*(-2*b/a)**2/2)
r = sp.exp(-2*U/eps)
ok('dX=-U\'dt+sqrt(eps)dW: exp(-2U/eps)', -sp.diff(U, x)*r-eps/2*sp.diff(r, x))
ok('nondim: exp(-u/eps) for sqrt(2eps)', -sp.diff(U, x)*sp.exp(-U/eps)-eps*sp.diff(sp.exp(-U/eps), x))
# --- MSD
c = kT/m*sp.exp(-g*s/m)
ok('MSD', sp.integrate(2*(t-s)*c, (s, 0, t))-2*kT/g*(t-m/g*(1-sp.exp(-g*t/m))))
ok('Green-Kubo D', sp.integrate(c, (s, 0, sp.oo))-kT/g)
# --- oscillator
chi = 1/(k-m*w**2-sp.I*g*w)
imchi = g*w/((k-m*w**2)**2+g**2*w**2)
ok('Im chi', sp.im(sp.expand_complex(chi))-imchi)
ok('resonance freq', sp.diff((k-m*w**2)**2+g**2*w**2, w).subs(w, sp.sqrt(k/m)*sp.sqrt(1-2*(g/(2*sp.sqrt(m*k)))**2)))
wd = sp.sqrt(k/m-g**2/(4*m**2))
ok('poles', sp.expand((k-m*w**2-sp.I*g*w).subs(w, -sp.I*g/(2*m)+wd)))
ok('FDT S=2kT/w chi\'\'', 2*g*kT*imchi/(g*w)-2*kT/w*imchi)
# --- EM / Euler
hh = sp.symbols('h', positive=True)
sv = sp.symbols('sv')
ok('EM stationary variance', sp.solve(sp.Eq(sv, (1-k*hh)**2*sv+2*D*hh), sv)[0]-D/k/(1-k*hh/2))
M = sp.Matrix([[1, hh], [-w**2*hh, 1]])
E = lambda z: w**2*z[0]**2+z[1]**2
z = sp.Matrix([x, v])
ok('explicit Euler energy factor', E(M*z)-(1+hh**2*w**2)*E(z))
Vv = sp.Matrix([[1-hh**2*w**2/2, hh], [-w**2*hh*(1-hh**2*w**2/4), 1-hh**2*w**2/2]])
print('Verlet det, trace:', sp.simplify(Vv.det()), sp.simplify(Vv.trace()), '-> |trace|<2 iff h*omega<2')
# --- thermo
be, e0, n, R, T, a0, b0, Vol = sp.symbols('beta e n R T a b V', positive=True)
lnZ = sp.log(1+sp.exp(-be*e0))
ok('2-level C', be**2*sp.diff(lnZ, be, 2)-(be*e0)**2*sp.exp(be*e0)/(1+sp.exp(be*e0))**2)
P = n*R*T/(Vol-n*b0)-a0*n**2/Vol**2
ok('vdW dU/dV', T*sp.diff(P, T)-P-a0*n**2/Vol**2)
N = sp.symbols('N', positive=True)
lz = -sp.Rational(3, 2)*N*sp.log(be)
ok('ideal gas rel fluct', sp.sqrt(sp.diff(lz, be, 2))/(-sp.diff(lz, be))-sp.sqrt(2/(3*N)))
# --- telegraph
kon, koff, sm, d = sp.symbols('kon koff sm d', positive=True)
g1, m1, gm, m2 = sp.symbols('g1 m1 gm m2')
so = sp.solve([kon*(1-g1)-koff*g1, sm*g1-d*m1, kon*(m1-gm)-koff*gm+sm*g1-d*gm, 2*sm*gm+sm*g1-2*d*m2+d*m1], [g1, m1, gm, m2], dict=True)[0]
ok('telegraph mean', so[m1]-sm/d*kon/(kon+koff))
ok('telegraph Fano', (so[m2]-so[m1]**2)/so[m1]-1-sm*koff/((kon+koff)*(kon+koff+d)))
# --- cycle
print('3-cycle eig:', (k*sp.Matrix([[-1, 0, 1], [1, -1, 0], [0, 1, -1]])).eigenvals())
# --- morphogen
j0, kd = sp.symbols('j0 kd', positive=True)
lam = sp.sqrt(D/kd)
cc = j0*lam/D*sp.exp(-x/lam)
ok('morphogen eq', D*sp.diff(cc, x, 2)-kd*cc)
ok('morphogen flux', (-D*sp.diff(cc, x)).subs(x, 0)-j0)
# --- rotating OU
x1, x2, om = sp.symbols('x1 x2 Omega', real=True)
ps = sp.exp(-(x1**2+x2**2)/(2*D))/(2*sp.pi*D)
bb = [-x1-om*x2, -x2+om*x1]
J = [bb[0]*ps-D*sp.diff(ps, x1), bb[1]*ps-D*sp.diff(ps, x2)]
ok('rot OU J1', J[0]+om*x2*ps)
ok('rot OU div J', sp.diff(J[0], x1)+sp.diff(J[1], x2))
ok('rot OU EP = 2 w^2', sp.integrate(sp.integrate(sp.simplify((J[0]**2+J[1]**2)/(D*ps)), (x1, -sp.oo, sp.oo)), (x2, -sp.oo, sp.oo))-2*om**2)
# --- LV invariant
uu, vv, al = sp.symbols('u v alpha', positive=True)
I = al*uu+vv-sp.log(uu**al*vv)
ok('LV invariant', sp.diff(I, uu)*uu*(1-vv)+sp.diff(I, vv)*al*vv*(uu-1))
# --- Cole-Hopf
nu = sp.symbols('nu', positive=True)
ph = 2+sp.exp(nu*t+x)+3*sp.exp(4*nu*t-2*x)
bu = -2*nu*sp.diff(sp.log(ph), x)
ok('Cole-Hopf', sp.diff(bu, t)+bu*sp.diff(bu, x)-nu*sp.diff(bu, x, 2))
# --- Landau
Tc, mm, bL = sp.symbols('T_c m_ b_L', positive=True)
aL, dT = sp.symbols('a_L dT', positive=True)
fL = -aL*dT*mm**2+bL*mm**4
ok('Landau order parameter', sp.diff(fL, mm).subs(mm, sp.sqrt(aL*dT/(2*bL))))
print('Landau curvature below Tc:', sp.simplify(sp.diff(fL, mm, 2).subs(mm, sp.sqrt(aL*dT/(2*bL)))))
# --- transfer matrix
J_, h_ = sp.symbols('J h_', real=True)
Tm = sp.Matrix([[sp.exp(be*J_), sp.exp(-be*J_)], [sp.exp(-be*J_), sp.exp(be*J_)]])
print('transfer eig h=0:', [sp.simplify(e.rewrite(sp.exp)) for e in Tm.eigenvals()])
# --- damped oscillator Green function: jump of derivative = 1/m & ODE
wd_ = sp.symbols('w_d', positive=True)
Gf = sp.exp(-g*t/(2*m))*sp.sin(wd_*t)/(m*wd_)
kk = m*(wd_**2+g**2/(4*m**2))
ok('osc Green ODE', m*sp.diff(Gf, t, 2)+g*sp.diff(Gf, t)+kk*Gf)
ok('osc Green jump', m*sp.diff(Gf, t).subs(t, 0)-1)
# --- Ito change of variables
phi = sp.Function('phi')(x)
a_ = sp.Function('a')(x)
b_ = sp.Function('b')(x)
F = sp.Function('F')
fy = F(phi)
gen = b_*sp.diff(fy, x)+a_/2*sp.diff(fy, x, 2)
Yv = sp.symbols('Yv')
F1 = sp.exp(3*phi)
gen1 = b_*sp.diff(F1, x)+a_/2*sp.diff(F1, x, 2)
bt = b_*sp.diff(phi, x)+a_/2*sp.diff(phi, x, 2)
at = a_*sp.diff(phi, x)**2
ok('Ito drift transform (test F=e^{3y})', gen1-(bt*3*F1+at/2*9*F1))
# --- relativity
c0, mr = sp.symbols('c m_r', positive=True)
gl = 1/sp.sqrt(1-v**2/c0**2)
Lr = -mr*c0**2*sp.sqrt(1-v**2/c0**2)
ok('rel p', sp.diff(Lr, v)-gl*mr*v)
ok('rel E', v*sp.diff(Lr, v)-Lr-gl*mr*c0**2)
# --- inertia tensor
xs = sp.symbols('X1:4')
C = sp.Matrix(3, 3, lambda i, j: xs[i]*xs[j])
I3 = sp.Matrix(3, 3, lambda i, j: sum(q_**2 for q_ in xs)*(1 if i == j else 0)-xs[i]*xs[j])
print('I=(trC)1-C:', sp.simplify(I3-(C.trace()*sp.eye(3)-C)) == sp.zeros(3))
# --- conjugate / Lifson etc handled numerically
