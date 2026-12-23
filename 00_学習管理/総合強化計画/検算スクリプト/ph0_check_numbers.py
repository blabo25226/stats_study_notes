# -*- coding: utf-8 -*-
"""PH0 roadmap: numerical estimates check (SI units)."""
import math

kB = 1.380649e-23      # J/K (exact, SI 2019)
e = 1.602176634e-19    # C (exact)
eps0 = 8.8541878128e-12  # F/m
NA = 6.02214076e23

for T in (298.15, 310.15):
    kT = kB * T
    print(f"T={T} K: kBT = {kT:.4e} J = {kT*1e21:.3f} pN nm = {kT/e*1e3:.2f} meV ; kBT/e = {kT/e*1e3:.2f} mV")

T = 298.15
kT = kB * T
eps_r = 78.4  # water at 25 C
lB = e**2 / (4 * math.pi * eps0 * eps_r * kT)
print(f"Bjerrum length (water, 25C) = {lB*1e9:.3f} nm")

for c_molar in (0.1, 0.15, 0.001):
    c0 = c_molar * 1e3 * NA  # number density of each ion species (1/m^3)
    lam = math.sqrt(eps0 * eps_r * kT / (2 * c0 * e**2))
    print(f"Debye length 1:1 electrolyte {c_molar} M: {lam*1e9:.3f} nm")

eta = 1.0e-3  # Pa s (water ~20C); 0.89e-3 at 25C
for R in (1e-6, 2.5e-9):
    gam = 6 * math.pi * eta * R
    D = kT / gam
    print(f"R={R:.1e} m: gamma={gam:.3e} kg/s, D={D:.3e} m^2/s = {D*1e12:.3f} um^2/s")

# bacterium coasting (Purcell)
R = 1e-6
rho = 1e3
v = 30e-6
m = 4 / 3 * math.pi * R**3 * rho
gam = 6 * math.pi * eta * R
tau = m / gam
print(f"bacterium: m={m:.2e} kg, tau=m/gamma={tau:.2e} s, coasting distance v*tau={v*tau:.2e} m")
print(f"Reynolds number = {rho*v*R/eta:.1e} (L=R), {rho*v*2*R/eta:.1e} (L=2R)")
# thermal velocity of the bead and comparison of time scales
vth = math.sqrt(kT / m)
print(f"thermal speed sqrt(kT/m) = {vth:.2e} m/s")

# diffusion times t = L^2/(2D) (1D)
for L, D in ((1e-6, 10e-12), (10e-6, 10e-12), (1.0, 10e-12)):
    t = L**2 / (2 * D)
    print(f"L={L:.0e} m, D={D:.0e} m^2/s: t=L^2/2D = {t:.3e} s = {t/3.156e7:.3e} yr")

# relative energy fluctuation of ideal monatomic gas: sqrt(2/(3N))
for N in (1e2, 6e23):
    print(f"N={N:.0e}: sqrt(2/(3N)) = {math.sqrt(2/(3*N)):.2e}")

# overdamped criterion for optical-trap bead: k=1e-6 N/m (1 pN/um), R=0.5um silica
R = 0.5e-6
m = 4 / 3 * math.pi * R**3 * 2.0e3
gam = 6 * math.pi * eta * R
k = 1e-6
print(f"trap bead: m/gamma={m/gam:.2e} s, gamma/k={gam/k:.2e} s, mk/gamma^2={m*k/gam**2:.2e}")
