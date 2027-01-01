import sympy as sp

x, t, s = sp.symbols("x t s", real=True)
kT, g, D = sp.symbols("kT gamma D", positive=True)

# ---------- 1. van der Waals: Cp - Cv = T V alpha^2 / kappa_T ----------
T, V, R, a, b = sp.symbols("T V R a b", positive=True)
p = R * T / (V - b) - a / V**2
dpdT = sp.diff(p, T)
dpdV = sp.diff(p, V)
# Cp - Cv = -T (dp/dT)^2 / (dp/dV)   (equivalent to T V alpha^2/kappa_T)
lhs = sp.simplify(-T * dpdT**2 / dpdV)
rhs = R / (1 - 2 * a * (V - b) ** 2 / (R * T * V**3))
print("vdW Cp-Cv check (should be 0):", sp.simplify(lhs - rhs))

# ---------- 2. Smoluchowski -> Schroedinger-type potential ----------
Uf = sp.Function("U")(x)
psi = sp.Function("psi")(x)
beta = 1 / kT
Dd = kT / g
pp = sp.exp(-beta * Uf / 2) * psi
Lp = sp.diff(sp.diff(Uf, x) / g * pp, x) + Dd * sp.diff(pp, x, 2)
Vs = sp.diff(Uf, x) ** 2 / (4 * g * kT) - sp.diff(Uf, x, 2) / (2 * g)
target = sp.exp(-beta * Uf / 2) * (Dd * sp.diff(psi, x, 2) - Vs * psi)
print("Schroedinger transform check (should be 0):", sp.simplify(sp.expand(Lp - target)))

# ---------- 3. three conventions for position-dependent D(x)=kT/gamma(x) ----------
Dx = sp.Function("D")(x)
gam = kT / Dx
def flux(drift, dens):
    return drift * dens - sp.diff(Dx * dens, x)
drift_ito = -sp.diff(Uf, x) / gam
drift_str = drift_ito + sp.diff(Dx, x) / 2
drift_anti = drift_ito + sp.diff(Dx, x)
print("Ito   p=exp(-bU)/D      flux:", sp.simplify(flux(drift_ito, sp.exp(-beta * Uf) / Dx)))
print("Strat p=exp(-bU)/sqrtD  flux:", sp.simplify(flux(drift_str, sp.exp(-beta * Uf) / sp.sqrt(Dx))))
print("anti  p=exp(-bU)        flux:", sp.simplify(flux(drift_anti, sp.exp(-beta * Uf))))

# ---------- 4. FP approximation of birth-death: a=k-gx, b^2=k+gx ----------
k, gd = sp.symbols("k g", positive=True)
pfp = (k + gd * x) ** (4 * k / gd - 1) * sp.exp(-2 * x)
J = (k - gd * x) * pfp - sp.Rational(1, 2) * sp.diff((k + gd * x) * pfp, x)
print("birth-death FP stationary zero flux (should be 0):", sp.simplify(J / pfp))

# ---------- 5. MSD of underdamped free particle ----------
m = sp.symbols("m", positive=True)
taup = m / g
Cv = kT / m * sp.exp(-s / taup)
msd = sp.simplify(2 * sp.integrate((t - s) * Cv, (s, 0, t)))
target = 2 * kT / g * (t - taup * (1 - sp.exp(-t / taup)))
print("MSD check (should be 0):", sp.simplify(msd - target))
print("short-time MSD:", sp.series(target, t, 0, 3))

# ---------- 6. dragged harmonic trap mean work ----------
kap, v = sp.symbols("kappa v", positive=True)
tau = g / kap
ymean = -v * tau * (1 - sp.exp(-s / tau))
W = sp.simplify(sp.integrate(-kap * v * ymean, (s, 0, t)))
print("dragged trap <W> check (should be 0):", sp.simplify(W - g * v**2 * (t - tau * (1 - sp.exp(-t / tau)))))

# ---------- 7. Euler-Maruyama OU stationary variance ----------
th, dt = sp.symbols("theta dt", positive=True)
var = 2 * D * dt / (1 - (1 - th * dt) ** 2)
print("EM OU var / (D/theta):", sp.simplify(var / (D / th)))

# ---------- 8. one-sided PSD normalisation ----------
f, fc = sp.symbols("f f_c", positive=True)
integral = sp.integrate(kT / (sp.pi**2 * g * (fc**2 + f**2)), (f, 0, sp.oo))
print("PSD integral with fc=kappa/(2 pi gamma):", sp.simplify(integral.subs(fc, kap / (2 * sp.pi * g))), " expected kT/kappa")

# ---------- 9. <U'^2> = kT <U''> for a concrete U (equilibrium mean heat = 0) ----------
Uc = x**4 / 4 + x**2 / 2
w = sp.exp(-Uc / kT)
val = sp.integrate((sp.diff(Uc, x) ** 2 - kT * sp.diff(Uc, x, 2)) * w, (x, -sp.oo, sp.oo))
print("<U'^2 - kT U''> (should be 0):", sp.simplify(val.subs(kT, sp.Rational(1, 2))).evalf())

# ---------- 10. numbers ----------
kB = 1.380649e-23
import math
print("kBT(300K) J:", kB * 300, " pN nm:", kB * 300 * 1e21, " meV:", kB * 300 / 1.602176634e-19 * 1e3)
print("D bead r0=0.5um eta=1e-3:", kB * 300 / (6 * math.pi * 1e-3 * 0.5e-6) * 1e12, "um^2/s")
print("Smoluchowski 4 pi D r0 (D=1e-10, r0=1e-9) in 1/(M s):", 4 * math.pi * 1e-10 * 1e-9 * 6.02214076e23 * 1e3)
eps0, e, NA = 8.8541878128e-12, 1.602176634e-19, 6.02214076e23
lamD = math.sqrt(78.4 * eps0 * kB * 298.15 / (2 * NA * e**2 * 1000 * 1.0))
print("Debye length at I=1 M (nm):", lamD * 1e9, " at 0.15 M:", lamD * 1e9 / math.sqrt(0.15))
print("kT/e at 37C mV:", kB * 310.15 / e * 1e3, " x ln10:", kB * 310.15 / e * 1e3 * math.log(10))
print("E. coli Re:", 1e3 * 30e-6 * 1e-6 / 1e-3, " 1nM in 1fL molecules:", 1e-9 * 1e-15 * NA)
print("2D Ising kTc/J:", 2 / math.log(1 + math.sqrt(2)), " zeta(3/2):", float(sp.zeta(sp.Rational(3, 2))))
