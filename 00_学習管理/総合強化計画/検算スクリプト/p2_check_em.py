import numpy as np

e = 1.602176634e-19
kB = 1.380649e-23
NA = 6.02214076e23
c = 299792458.0
mu0 = 1.25663706212e-6
eps0 = 1 / (mu0 * c**2)
print("eps0", eps0, "Z0", np.sqrt(mu0 / eps0))

print("=== Debye / Bjerrum (water 25C, eps_r=78.4) ===")
T = 298.15
er = 78.4
lB = e**2 / (4 * np.pi * eps0 * er * kB * T)
print("Bjerrum nm", lB * 1e9)
for I in [1.0, 0.15, 0.1, 0.01, 0.001]:
    n = I * 1e3 * NA  # per m^3, each species of 1:1 salt
    kappa2 = 2 * n * e**2 / (eps0 * er * kB * T)
    print("I", I, "Debye length nm", 1e9 / np.sqrt(kappa2))
print("kBT/e mV at 25C", kB * 298.15 / e * 1e3, "37C", kB * 310.15 / e * 1e3)
print("ln10*kBT/e mV at 25C", np.log(10) * kB * 298.15 / e * 1e3, "37C", np.log(10) * kB * 310.15 / e * 1e3)

print("=== skin depth copper ===")
sig = 5.96e7
for f in [50, 60, 1e6]:
    print(f, np.sqrt(2 / (mu0 * sig * 2 * np.pi * f)))

print("=== sunlight ===")
I0 = 1361.0
print("E0 V/m", np.sqrt(2 * I0 / (eps0 * c)), "pressure Pa", I0 / c)

print("=== membrane ===")
print("C/A uF/cm^2 (er=3,d=3nm)", eps0 * 3 / 3e-9 * 1e6 / 1e4)
R = 10e-6
Q = 1e-2 * 4 * np.pi * R**2 * 0.07
print("ions to charge", Q / e, "K+ ions inside", 0.14 * 1e3 * NA * 4 / 3 * np.pi * R**3)

print("=== image charge on grounded sphere ===")
Rs, a, q = 1.0, 2.5, 1.0
qi, b = -q * Rs / a, Rs**2 / a
th = np.linspace(0, np.pi, 7)
pts = np.stack([Rs * np.cos(th), Rs * np.sin(th)], axis=1)
phi = q / np.hypot(pts[:, 0] - a, pts[:, 1]) + qi / np.hypot(pts[:, 0] - b, pts[:, 1])
print("max |phi| on sphere", np.max(np.abs(phi)))

print("=== induced charge on plane integrates to -q ===")
d = 1.0
s = np.linspace(0, 2000, 4000001)
sigma = -q * d / (2 * np.pi * (s**2 + d**2) ** 1.5)
print(np.trapz(sigma * 2 * np.pi * s, s))

print("=== Lorentz boost invariants ===")
rng = np.random.default_rng(20261223)
E = rng.normal(size=3)
B = rng.normal(size=3) / c
v = np.array([0.6 * c, 0, 0])
g = 1 / np.sqrt(1 - 0.36)
n = v / np.linalg.norm(v)
Epar = np.dot(E, n) * n
Bpar = np.dot(B, n) * n
Ep = Epar + g * ((E - Epar) + np.cross(v, B))
Bp = Bpar + g * ((B - Bpar) - np.cross(v, E) / c**2)
print("E.B", np.dot(E, B), np.dot(Ep, Bp))
print("E2-c2B2", E @ E - c**2 * B @ B, Ep @ Ep - c**2 * Bp @ Bp)

print("=== Gouy-Chapman: psi'' = sinh(psi) (x in units of Debye length) ===")
psi0 = 4.0
x = np.linspace(0, 5, 5001)
psi = 4 * np.arctanh(np.tanh(psi0 / 4) * np.exp(-x))
d2 = (psi[2:] - 2 * psi[1:-1] + psi[:-2]) / (x[1] - x[0]) ** 2
print("max residual", np.max(np.abs(d2 - np.sinh(psi[1:-1]))))
# surface charge relation: sigma = sqrt(8 eps kT n) sinh(psi0/2)  <->  -psi'(0) = 2 sinh(psi0/2)
print("-psi'(0)", -(psi[1] - psi[0]) / (x[1] - x[0]), "2 sinh(psi0/2)", 2 * np.sinh(psi0 / 2))

print("=== Jacobi spectral radius on N x N interior grid ===")
N = 20  # intervals
m = N - 1
T1 = 2 * np.eye(m) - np.eye(m, k=1) - np.eye(m, k=-1)
A = np.kron(np.eye(m), T1) + np.kron(T1, np.eye(m))
Jm = np.eye(m * m) - A / 4
print("rho_J", np.max(np.abs(np.linalg.eigvalsh(Jm))), "cos(pi/N)", np.cos(np.pi / N))

print("=== dielectric sphere / cond sphere checks ===")
# dielectric sphere in uniform field: inside phi=-E_in r cos, outside phi=-E0 r cos + p cos/r^2 (scaled)
er2, E0, Rr = 5.0, 1.0, 1.0
Ein = 3 * E0 / (er2 + 2)
pcoef = (er2 - 1) / (er2 + 2) * Rr**3 * E0
print("phi continuity", -Ein * Rr, -E0 * Rr + pcoef / Rr**2)
print("D_r continuity", er2 * Ein, E0 + 2 * pcoef / Rr**3)

print("=== Bjerrum/Born ===")
aion = 0.1e-9
print("Born energy (water, a=0.1nm) in kBT(298K)", e**2 / (8 * np.pi * eps0 * aion) * (1 - 1 / er) / (kB * T))
