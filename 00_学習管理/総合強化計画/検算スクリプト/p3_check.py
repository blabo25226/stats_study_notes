import numpy as np
import sympy as sp

print("=== 1. FP -> Schrodinger similarity transform ===")
x, beta, D = sp.symbols('x beta D', positive=True)
U = sp.Function('U')(x)
psi = sp.Function('psi')(x)
p = sp.exp(-beta*U/2)*psi
lhs = D*sp.diff(beta*sp.diff(U, x)*p + sp.diff(p, x), x)
Vs = beta**2*sp.diff(U, x)**2/4 - beta*sp.diff(U, x, 2)/2
rhs = sp.exp(-beta*U/2)*D*(sp.diff(psi, x, 2) - Vs*psi)
print("diff =", sp.simplify(lhs - rhs))

print("=== 2. FW Hamilton-Jacobi: gradient system, a=1, V=2U ===")
V = 2*U
b = -sp.diff(U, x)
print("H(x,V') =", sp.simplify(b*sp.diff(V, x) + sp.Rational(1, 2)*sp.diff(V, x)**2))

print("=== 3. Kramers eq stationary density ===")
q, pp, m, g, kT = sp.symbols('q p m gamma kT', positive=True)
Uq = sp.Function('U')(q)
rho = sp.exp(-(pp**2/(2*m) + Uq)/kT)
res = -(pp/m)*sp.diff(rho, q) + sp.diff((sp.diff(Uq, q) + g*pp/m)*rho, pp) + g*kT*sp.diff(rho, pp, 2)
print("residual =", sp.simplify(res))

print("=== 4. <n|x^4|n> = (3/4)(2n^2+2n+1) (hbar=m=omega=1) ===")
N = 40
a = np.diag(np.sqrt(np.arange(1, N)), 1)
X = (a + a.T)/np.sqrt(2)
X4 = np.linalg.matrix_power(X, 4)
for n in range(5):
    print(n, X4[n, n], 0.75*(2*n*n + 2*n + 1))

print("=== 5. FTCS advection-diffusion: stable iff c^2 <= 2r <= 1 ===")
th = np.linspace(0, 2*np.pi, 2001)
bad = 0
tot = 0
for c in np.linspace(0.02, 1.5, 75):
    for r in np.linspace(0.01, 0.8, 80):
        G = 1 - 1j*c*np.sin(th) - 4*r*np.sin(th/2)**2
        stable = np.max(np.abs(G)) <= 1 + 1e-12
        pred = (c*c <= 2*r + 1e-12) and (2*r <= 1 + 1e-12)
        tot += 1
        if stable != pred:
            bad += 1
print("mismatches:", bad, "of", tot)

print("=== 6. Taylor dispersion coefficient ===")
r, aR, Um, Dm = sp.symbols('r a U D', positive=True)
up = Um*(1 - 2*r**2/aR**2)          # u - mean, Poiseuille u = 2U(1-r^2/a^2)
# (D/r)(r g')' = up, g'(0)=0  (c1 = g(r) * dC/dx)
gp = sp.integrate(up*r, (r, 0, r))/(Dm*r)
gfun = sp.integrate(gp, (r, 0, r))
gbar = 2/aR**2*sp.integrate(gfun*r, (r, 0, aR))
flux = 2/aR**2*sp.integrate(up*(gfun - gbar)*r, (r, 0, aR))   # mean(u' c1)/ (dC/dx)
print("D_eff - D =", sp.simplify(-flux), " expected a^2 U^2/(48 D)")

print("=== 7. Blasius f''(0) for 2f''' + f f'' = 0 ===")
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
def shoot(s):
    sol = solve_ivp(lambda t, y: [y[1], y[2], -0.5*y[0]*y[2]], [0, 12], [0, 0, s], rtol=1e-10, atol=1e-12)
    return sol.y[1, -1] - 1
print("f''(0) =", brentq(shoot, 0.2, 0.5))

print("=== 8. CME-WKB vs FP momentum ===")
wp, d = sp.symbols('w delta', positive=True)
wplus = wp*(1 + d); wminus = wp*(1 - d)
p_cme = sp.log(wminus/wplus)
p_fp = -2*(wplus - wminus)/(wplus + wminus)
print("p_cme - p_fp series:", sp.series(sp.simplify(p_cme - p_fp), d, 0, 6))

print("=== 9. Doob / ground-state transform ===")
psi0 = sp.Function('psi0')(x)
f = sp.Function('f')(x)
Vq = sp.Function('V')(x)
E0 = sp.Symbol('E0')
Hop = lambda u: -sp.Rational(1, 2)*sp.diff(u, x, 2) + Vq*u
Lf = -(Hop(psi0*f) - E0*psi0*f)/psi0
target = sp.Rational(1, 2)*sp.diff(f, x, 2) + sp.diff(sp.log(psi0), x)*sp.diff(f, x)
resid = sp.simplify(Lf - target)
# impose eigen equation: psi0'' = 2 (V - E0) psi0
resid = sp.simplify(resid.subs(sp.diff(psi0, x, 2), 2*(Vq - E0)*psi0))
print("residual =", resid)

print("=== 10. Verlet stability for harmonic oscillator (h*omega < 2) ===")
for hw in [0.5, 1.9, 1.999, 2.001, 2.1]:
    # velocity Verlet one-step matrix for q'' = -q, step h
    h = hw
    M = np.array([[1 - h*h/2, h], [-h*(1 - h*h/4), 1 - h*h/2]])
    print(hw, np.abs(np.linalg.eigvals(M)), "det", np.linalg.det(M))

print("=== 11. HO classical action satisfies HJ ===")
q0, q1, T, w, mm = sp.symbols('q0 q1 T omega m', positive=True)
S = mm*w/(2*sp.sin(w*T))*((q0**2 + q1**2)*sp.cos(w*T) - 2*q0*q1)
print("HJ residual =", sp.simplify(sp.diff(S, T) + sp.diff(S, q1)**2/(2*mm) + mm*w**2*q1**2/2))

print("=== 12. constants ===")
print("Ising Tc =", 2/np.log(1 + np.sqrt(2)), " RB free-free Ra_c =", 27*np.pi**4/4)

print("=== 13. explicit Euler energy growth for HO: factor (1+h^2 w^2) per step ===")
h = 0.1
A = np.array([[1, h], [-h, 1]])
v = np.array([1.0, 0.0])
v1 = A @ v
print((v1 @ v1)/(v @ v), 1 + h*h)

print("=== 14. decomposition b = -(1/2) a gradV + l, H = l . gradV (2D symbolic) ===")
x1, x2 = sp.symbols('x1 x2')
Vf = sp.Function('V')(x1, x2)
a11, a12, a22, l1, l2 = [sp.Function(n)(x1, x2) for n in ['a11', 'a12', 'a22', 'l1', 'l2']]
A2 = sp.Matrix([[a11, a12], [a12, a22]])
gV = sp.Matrix([sp.diff(Vf, x1), sp.diff(Vf, x2)])
lv = sp.Matrix([l1, l2])
bv = -A2*gV/2 + lv
Hval = (bv.T*gV)[0] + ((gV.T*A2*gV)[0])/2
print("H - l.gradV =", sp.simplify(Hval - (lv.T*gV)[0]))
