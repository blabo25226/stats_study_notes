# Symbolic checks for the LDP / Freidlin-Wentzell note (convention A: dX = b dt + sqrt(eps) sigma dW)
import sympy as sp

print("=== (1) Legendre transform: L(x,v) = 1/2 (v-b)^T a^{-1} (v-b)  <->  H(x,p) = b.p + 1/2 p^T a p  (2D, general SPD a)")
b1, b2, p1, p2, v1, v2 = sp.symbols('b1 b2 p1 p2 v1 v2', real=True)
a11, a12, a22 = sp.symbols('a11 a12 a22', real=True)
a = sp.Matrix([[a11, a12], [a12, a22]])
b = sp.Matrix([b1, b2]); p = sp.Matrix([p1, p2]); v = sp.Matrix([v1, v2])
ainv = a.inv()
L = sp.Rational(1, 2)*((v-b).T*ainv*(v-b))[0]
# sup_v (p.v - L): stationary point v* = b + a p
vstar = b + a*p
grad = sp.Matrix([sp.diff((p.T*v)[0]-L, vi) for vi in (v1, v2)])
print(" gradient at v*=b+ap :", sp.simplify(grad.subs({v1: vstar[0], v2: vstar[1]})).T)
Hval = sp.simplify(((p.T*v)[0]-L).subs({v1: vstar[0], v2: vstar[1]}))
H = (b.T*p)[0] + sp.Rational(1, 2)*(p.T*a*p)[0]
print(" H - (b.p + 1/2 p a p) =", sp.simplify(Hval-H))

print("=== (2) H(x,p) = eps * exp(-p.x/eps) L_eps exp(p.x/eps), L_eps = b.grad + (eps/2) a:grad^2 (1D with x-dependent b, a)")
x, eps, pp = sp.symbols('x eps p', positive=True)
bf = sp.Function('b')(x); af = sp.Function('a')(x)
f = sp.exp(pp*x/eps)
Lf = bf*sp.diff(f, x) + eps/2*af*sp.diff(f, x, 2)
print(" eps e^{-px/eps} L e^{px/eps} =", sp.simplify(eps*Lf/f))

print("=== (3) Completing the square with b = -(1/2) a grad(Phi) + ell, ell.grad(Phi) = 0 (2D)")
g1, g2, l1, w1, w2 = sp.symbols('g1 g2 l1 w1 w2', real=True)   # g = grad Phi, w = phi'
g = sp.Matrix([g1, g2])
# choose ell orthogonal to g: ell = l1 * (g2, -g1)
ell = l1*sp.Matrix([g2, -g1])
bb = -sp.Rational(1, 2)*a*g + ell
w = sp.Matrix([w1, w2])
lhs = ((w-bb).T*ainv*(w-bb))[0]
rhs = ((w-sp.Rational(1, 2)*a*g-ell).T*ainv*(w-sp.Rational(1, 2)*a*g-ell))[0] + 2*(w.T*g)[0]
print(" lhs - rhs =", sp.simplify(lhs-rhs))
print(" H(x, grad Phi) =", sp.simplify((bb.T*g)[0] + sp.Rational(1, 2)*(g.T*a*g)[0]))
print(" d/dt Phi along x'=b : b.g + 1/2 g a g =", sp.simplify((bb.T*g)[0] + sp.Rational(1, 2)*(g.T*a*g)[0]))

print("=== (4) 1D stationary density p = C/a * exp((2/eps) int b/a) solves 0 = -(b p)' + (eps/2)(a p)''")
xx = sp.symbols('x', real=True)
e = sp.symbols('eps', positive=True)
bx = xx - xx**3
ax = 1 + xx**2            # an explicit state-dependent a>0
Phi = -2*sp.integrate(bx/ax, xx)
pss = sp.exp(-Phi/e)/ax
res = -sp.diff(bx*pss, xx) + e/2*sp.diff(ax*pss, xx, 2)
print(" residual =", sp.simplify(res/pss))
print(" V(x) = -2 int b/a =", sp.simplify(Phi))
# HJ check
print(" H(x,V') =", sp.simplify(bx*sp.diff(Phi, xx) + sp.Rational(1, 2)*ax*sp.diff(Phi, xx)**2))

print("=== (5) Non-gradient example b = -(I + c J) grad U, a = I: exp(-2U/eps) exactly stationary, current = ell p")
X, Y, c = sp.symbols('x y c', real=True)
U = (X**2-1)**2/4 + Y**2/2 + sp.Rational(1, 5)*X*Y   # generic smooth U
Ux, Uy = sp.diff(U, X), sp.diff(U, Y)
# J = [[0,-1],[1,0]]:  J grad U = (-Uy, Ux)
bX = -Ux - c*(-Uy); bY = -Uy - c*(Ux)
pst = sp.exp(-2*U/e)
res = -sp.diff(bX*pst, X) - sp.diff(bY*pst, Y) + e/2*(sp.diff(pst, X, 2) + sp.diff(pst, Y, 2))
print(" FP residual =", sp.simplify(res/pst))
V = 2*U
lX = bX + sp.Rational(1, 2)*sp.diff(V, X); lY = bY + sp.Rational(1, 2)*sp.diff(V, Y)
print(" ell.gradV =", sp.simplify(lX*sp.diff(V, X) + lY*sp.diff(V, Y)), " div ell =", sp.simplify(sp.diff(lX, X) + sp.diff(lY, Y)))
JX = bX*pst - e/2*sp.diff(pst, X); JY = bY*pst - e/2*sp.diff(pst, Y)
print(" J - ell p =", sp.simplify((JX - lX*pst)/pst), sp.simplify((JY - lY*pst)/pst))

print("=== (6) Linear system b = Bx, constant a: V = 1/2 x^T Sigma^{-1} x with B Sigma + Sigma B^T + a = 0")
Bm = sp.Matrix([[-1, 3], [0, -2]])       # non-normal, Hurwitz
am = sp.Matrix([[1, sp.Rational(1, 2)], [sp.Rational(1, 2), 2]])
s11, s12, s22 = sp.symbols('s11 s12 s22')
S = sp.Matrix([[s11, s12], [s12, s22]])
sol = sp.solve(list(Bm*S + S*Bm.T + am), [s11, s12, s22], dict=True)[0]
S = S.subs(sol)
print(" Sigma =", S, " eig>0:", [sp.N(ev) for ev in S.eigenvals()])
xv = sp.Matrix([X, Y])
Vl = sp.Rational(1, 2)*(xv.T*S.inv()*xv)[0]
gV = sp.Matrix([sp.diff(Vl, X), sp.diff(Vl, Y)])
print(" H(x,gradV) =", sp.simplify(((Bm*xv).T*gV)[0] + sp.Rational(1, 2)*(gV.T*am*gV)[0]))
ellv = Bm*xv + sp.Rational(1, 2)*am*gV
print(" ell.gradV =", sp.simplify((ellv.T*gV)[0]), " div ell =", sp.simplify(sp.diff(ellv[0], X) + sp.diff(ellv[1], Y)))
print(" is b a gradient field wrt a?  ell =", sp.simplify(ellv.T))

print("=== (7) Transport equation (a = I): (b + gradV).gradK + (div b + 1/2 Lap V) K = 0; check with p = K e^{-V/eps} order eps^0")
Kf = sp.Function('K')(X, Y); Vf = sp.Function('V')(X, Y)
b1f = sp.Function('b1')(X, Y); b2f = sp.Function('b2')(X, Y)
pw = Kf*sp.exp(-Vf/e)
FP = -sp.diff(b1f*pw, X) - sp.diff(b2f*pw, Y) + e/2*(sp.diff(pw, X, 2) + sp.diff(pw, Y, 2))
expr = sp.expand(sp.simplify(FP/sp.exp(-Vf/e)))
coef_m1 = sp.simplify(expr.coeff(e, -1))
coef_0 = sp.simplify(expr.coeff(e, 0))
HJ = Kf*(b1f*sp.diff(Vf, X) + b2f*sp.diff(Vf, Y) + sp.Rational(1, 2)*(sp.diff(Vf, X)**2 + sp.diff(Vf, Y)**2))
print(" order eps^-1 minus K*H(x,gradV):", sp.simplify(coef_m1 - HJ))
transport = -((b1f + sp.diff(Vf, X))*sp.diff(Kf, X) + (b2f + sp.diff(Vf, Y))*sp.diff(Kf, Y)
              + (sp.diff(b1f, X) + sp.diff(b2f, Y) + sp.Rational(1, 2)*(sp.diff(Vf, X, 2) + sp.diff(Vf, Y, 2)))*Kf)
print(" order eps^0 minus (-transport lhs):", sp.simplify(coef_0 - transport))

print("=== (8) geometric action: min over speed lam>0 of (1/(2 lam)) |lam g' - b|^2 = |g'||b| - <g',b>")
lam, A, Bn, Cc = sp.symbols('lam A B C', positive=True)   # A=|g'|^2, B=|b|^2, C=<g',b>
cost = (lam**2*A - 2*lam*Cc + Bn)/(2*lam)
lam_star = sp.solve(sp.diff(cost, lam), lam)
print(" lam* =", lam_star, " min cost =", sp.simplify(cost.subs(lam, lam_star[0])), " (= sqrt(A B) - C)")

print("=== (9) SIS extinction exponents: exact vs chemical Langevin (FP)")
R, s = sp.symbols('R s', positive=True)
xs = 1 - 1/R
S_exact = sp.simplify(sp.integrate(sp.log(R*(1-xx)), (xx, 0, xs)))
S_cle = sp.simplify(sp.integrate(2*(R*(1-xx)-1)/(R*(1-xx)+1), (xx, 0, xs)))
print(" S_exact =", S_exact, "  vs  log R - 1 + 1/R :", sp.simplify(S_exact - (sp.log(R) - 1 + 1/R)))
print(" S_CLE   =", S_cle, "  vs  2(1-1/R) - (4/R) log((R+1)/2):", sp.simplify(S_cle - (2*(1-1/R) - 4/R*sp.log((R+1)/2))))
d = sp.symbols('delta', positive=True)
print(" series S_exact at R=1+d:", sp.series((sp.log(R) - 1 + 1/R).subs(R, 1+d), d, 0, 6))
print(" series S_CLE   at R=1+d:", sp.series((2*(1-1/R) - 4/R*sp.log((R+1)/2)).subs(R, 1+d), d, 0, 6))
for Rv in [1.2, 1.5, 2, 3, 5, 10]:
    se = float((sp.log(R) - 1 + 1/R).subs(R, Rv)); sc = float((2*(1-1/R) - 4/R*sp.log((R+1)/2)).subs(R, Rv))
    print("  R0=%5.2f  S_exact=%.6f  S_CLE=%.6f  diff=%.6f  ratio=%.4f" % (Rv, se, sc, se-sc, sc/se))

print("=== (10) birth-death HJ: lam(e^p-1) + mu(e^-p-1) = 0 roots")
lm, mu, q = sp.symbols('lambda mu p', positive=True)
print(" roots:", sp.solve(lm*(sp.exp(q)-1) + mu*(sp.exp(-q)-1), q))
print(" 2 atanh(u) with u=(mu-lam)/(mu+lam) minus log(mu/lam):",
      sp.simplify(sp.expand_log(2*sp.atanh((mu-lm)/(mu+lm)).rewrite(sp.log) - sp.log(mu/lm), force=True)))
