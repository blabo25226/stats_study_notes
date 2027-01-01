# -*- coding: utf-8 -*-
"""PH0 roadmap: symbolic checks of formulas quoted in the subject cards."""
import sympy as sp

x, p, t, s = sp.symbols('x p t s', real=True)
m, gam, kT, D0, k, h, eps, om = sp.symbols('m gamma kT D0 k h epsilon omega', positive=True)
beta = 1 / kT

# 1. Kramers (underdamped FP) equation: Maxwell-Boltzmann density is stationary
U = sp.Function('U')(x)
rho = sp.exp(-beta * (p**2 / (2 * m) + U))
rhs = (-(p / m) * sp.diff(rho, x) + sp.diff(U, x) * sp.diff(rho, p)
       + (gam / m) * sp.diff(p * rho, p) + gam * kT * sp.diff(rho, p, 2))
print("1. Kramers eq stationary residual:", sp.simplify(rhs / rho))

# 2. FP -> Schroedinger transform: p = exp(-phi/2) psi, phi = beta U
phi = sp.Function('phi')(x)
psi = sp.Function('psi')(x)
pp = sp.exp(-phi / 2) * psi
Lstar = D0 * sp.diff(sp.diff(phi, x) * pp + sp.diff(pp, x), x)
Hpsi = -D0 * sp.diff(psi, x, 2) + D0 * (sp.diff(phi, x)**2 / 4 - sp.diff(phi, x, 2) / 2) * psi
print("2. FP->Schroedinger residual:", sp.simplify(Lstar * sp.exp(phi / 2) + Hpsi))

# 3. position-dependent diffusion D(x): stationary densities for Ito / Stratonovich / anti-Ito
Dx = sp.Function('D')(x)
pe = sp.exp(-beta * U)
# anti-Ito (isothermal): Ito drift = -D beta U' + D'
b_iso = -Dx * beta * sp.diff(U, x) + sp.diff(Dx, x)
J_iso = b_iso * pe - sp.diff(Dx * pe, x)
print("3a. anti-Ito: current of exp(-beta U):", sp.simplify(J_iso))
# plain Ito drift = -D beta U': candidate stationary density exp(-beta U)/D
p_ito = pe / Dx
J_ito = (-Dx * beta * sp.diff(U, x)) * p_ito - sp.diff(Dx * p_ito, x)
print("3b. Ito: current of exp(-beta U)/D:", sp.simplify(J_ito))
# Stratonovich: Ito drift = -D beta U' + D'/2 : candidate exp(-beta U)/sqrt(D)
p_str = pe / sp.sqrt(Dx)
J_str = (-Dx * beta * sp.diff(U, x) + sp.diff(Dx, x) / 2) * p_str - sp.diff(Dx * p_str, x)
print("3c. Stratonovich: current of exp(-beta U)/sqrt(D):", sp.simplify(J_str))

# 4. MSD of the Langevin particle with stationary velocity: 2 int_0^t (t-s) C(s) ds
tau = m / gam
C = (kT / m) * sp.exp(-s / tau)
msd = 2 * sp.integrate((t - s) * C, (s, 0, t))
target = 2 * (kT / gam) * (t - tau * (1 - sp.exp(-t / tau)))
print("4. MSD residual:", sp.simplify(msd - target))
print("   short-time:", sp.series(target, t, 0, 3))

# 5. Euler-Maruyama stationary variance for dX = -k X dt + sqrt(2 D0) dW
var = sp.symbols('var', positive=True)
sol = sp.solve(sp.Eq(var, (1 - k * h)**2 * var + 2 * D0 * h), var)[0]
print("5. EM stationary variance / (D0/k):", sp.simplify(sol / (D0 / k)))

# 6. explicit Euler for harmonic oscillator: energy amplification per step
xx, vv = sp.symbols('xx vv', real=True)
x1 = xx + h * vv
v1 = vv - h * om**2 * xx
E0 = (vv**2 + om**2 * xx**2) / 2
E1 = (v1**2 + om**2 * x1**2) / 2
print("6. Euler energy ratio:", sp.simplify(E1 / E0))

# 7. Schottky heat capacity of a two-level system (in units of kB)
b, e0 = sp.symbols('b e0', positive=True)   # b = beta
Z = 1 + sp.exp(-b * e0)
E = -sp.diff(sp.log(Z), b)
VarE = sp.diff(sp.log(Z), b, 2)
C_over_kB = sp.simplify(b**2 * VarE)
target7 = (b * e0)**2 * sp.exp(b * e0) / (sp.exp(b * e0) + 1)**2
print("7. Schottky residual:", sp.simplify(C_over_kB - target7))

# 8. van der Waals: (dU/dV)_T = T (dp/dT)_V - p = a n^2 / V^2
T, V, n, R, a, bb = sp.symbols('T V n R a b_vdw', positive=True)
pv = n * R * T / (V - n * bb) - a * n**2 / V**2
print("8. vdW (dU/dV)_T:", sp.simplify(T * sp.diff(pv, T) - pv))

# 9. telegraph model: mean and Fano factor of mRNA from moment equations
kon, koff, sr, d = sp.symbols('k_on k_off s_r d', positive=True)
g, n1, gn, n2 = sp.symbols('g n1 gn n2')
eqs = [
    sp.Eq(kon * (1 - g) - koff * g, 0),                       # d<g>/dt
    sp.Eq(sr * g - d * n1, 0),                                # d<n>/dt
    sp.Eq(kon * (n1 - gn) - koff * gn + sr * g - d * gn, 0),  # d<g n>/dt (g^2=g)
    sp.Eq(2 * sr * gn + sr * g - 2 * d * n2 + d * n1, 0),     # d<n^2>/dt
]
solm = sp.solve(eqs, [g, n1, gn, n2], dict=True)[0]
mean = sp.simplify(solm[n1])
fano = sp.simplify((solm[n2] - solm[n1]**2) / solm[n1])
target9 = 1 + sr * koff / ((kon + koff) * (kon + koff + d))
print("9. telegraph mean:", mean, "; Fano residual:", sp.simplify(fano - target9))

# 10. 3-state unidirectional cycle: eigenvalues of the rate matrix
kk = sp.symbols('kk', positive=True)
W = kk * sp.Matrix([[-1, 0, 1], [1, -1, 0], [0, 1, -1]])
print("10. cycle eigenvalues:", W.eigenvals())

# 11. forced damped oscillator: mean absorbed power = gamma <v^2> = (1/2) F^2 omega Im chi
F = sp.symbols('F', positive=True)
chi = 1 / (k - m * om**2 - sp.I * gam * om)
P1 = sp.Rational(1, 2) * F**2 * om * sp.im(chi)
P2 = gam * om**2 * F**2 * sp.Abs(chi)**2 / 2
print("11. power residual:", sp.simplify(P1 - P2))

# 12. OU operator eigenvalues via Schroedinger potential: U = k x^2/2, gamma: D0 = kT/gamma
phi_h = beta * k * x**2 / 2
Vs = sp.expand(D0 * (sp.diff(phi_h, x)**2 / 4 - sp.diff(phi_h, x, 2) / 2))
print("12. V_s for harmonic U:", Vs, " -> levels n*D0*k/kT = n*k/gamma")
