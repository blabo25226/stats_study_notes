import numpy as np
from scipy.special import ellipk
from scipy.integrate import solve_ivp
from scipy.linalg import eigh

print("=== 1. pendulum period series ===")
for th0 in [0.2, 0.5, 1.0]:
    k = np.sin(th0 / 2)
    exact = 4 * ellipk(k**2) / (2 * np.pi)  # T/T0
    ser = 1 + th0**2 / 16 + 11 * th0**4 / 3072
    print(th0, exact, ser, exact - ser)

print("=== 2. Mathieu: x'' + w0^2 (1 + h cos(Om t)) x = 0 ===")
def monodromy(w0, h, Om, lam=0.0):
    T = 2 * np.pi / Om
    def f(t, y):
        return [y[1], -2 * lam * y[1] - w0**2 * (1 + h * np.cos(Om * t)) * y[0]]
    cols = []
    for y0 in ([1, 0], [0, 1]):
        s = solve_ivp(f, [0, T], y0, rtol=1e-11, atol=1e-13)
        cols.append(s.y[:, -1])
    return np.array(cols).T, T
w0, h = 1.0, 0.02
M, T = monodromy(w0, h, 2 * w0)
mu = np.max(np.abs(np.linalg.eigvals(M)))
print("growth rate numeric", np.log(mu) / T, "theory h w0/4 =", h * w0 / 4)
for eps in [0.5 * h * w0 * 0.9, 0.5 * h * w0 * 1.1]:
    M, T = monodromy(w0, h, 2 * w0 + eps)
    mu = np.max(np.abs(np.linalg.eigvals(M)))
    s_th2 = 0.25 * ((h * w0 / 2) ** 2 - eps**2)
    print("eps", eps, "numeric s", np.log(mu) / T, "theory s^2", s_th2)
# damping threshold h > 4 lam / w0  (x'' + 2 lam x' + ...)
lam = 0.004
for hh in [0.9 * 4 * lam / w0, 1.1 * 4 * lam / w0]:
    M, T = monodromy(w0, hh, 2 * w0, lam)
    mu = np.max(np.abs(np.linalg.eigvals(M)))
    print("damped h", hh, "max|mu|", mu)

print("=== 3. Kapitza: phi'' = (g/l + (a Om^2/l) cos(Om t)) phi (inverted) ===")
g, l, a = 9.8, 1.0, 0.05
Omc = np.sqrt(2 * g * l) / a
for Om in [0.9 * Omc, 1.1 * Omc]:
    T = 2 * np.pi / Om
    def f(t, y):
        return [y[1], (g / l + (a * Om**2 / l) * np.cos(Om * t)) * y[0]]
    cols = []
    for y0 in ([1, 0], [0, 1]):
        s = solve_ivp(f, [0, T], y0, rtol=1e-11, atol=1e-13)
        cols.append(s.y[:, -1])
    M = np.array(cols).T
    print("Om/Omc", Om / Omc, "tr M", np.trace(M), "det", np.linalg.det(M))

print("=== 4. Duffing frequency shift ===")
w0, eps, A = 1.0, 0.1, 0.5
s = solve_ivp(lambda t, y: [y[1], -w0**2 * y[0] - eps * y[0] ** 3], [0, 200], [A, 0],
              rtol=1e-11, atol=1e-13, dense_output=True,
              events=lambda t, y: y[1])
te = s.t_events[0]
Tnum = (te[-1] - te[1]) / ((len(te) - 2) / 2)
print("omega numeric", 2 * np.pi / Tnum, "theory", w0 * (1 + 3 * eps * A**2 / (8 * w0**2)))

print("=== 5. RK4 |R(i th)|^2 ===")
for th in [0.3, 1.0, 2.0]:
    z = 1j * th
    R = 1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24
    print(th, abs(R) ** 2, 1 - th**6 / 72 + th**8 / 576)

print("=== 6. symplectic Euler invariant ===")
w, hstep = 1.0, 0.1
q, p = 1.0, 0.0
vals_m, vals_p, H = [], [], []
for n in range(2000):
    p = p - hstep * w**2 * q
    q = q + hstep * p
    H.append(0.5 * (p**2 + w**2 * q**2))
    vals_m.append(0.5 * (p**2 + w**2 * q**2) - 0.5 * hstep * w**2 * p * q)
    vals_p.append(0.5 * (p**2 + w**2 * q**2) + 0.5 * hstep * w**2 * p * q)
print("H range", min(H), max(H))
print("H - (h w^2/2) p q range", min(vals_m), max(vals_m))
print("H + (h w^2/2) p q range", min(vals_p), max(vals_p))

print("=== 7. N-chain eigenfrequencies ===")
N, k, m = 8, 1.0, 1.0
K = 2 * k * np.eye(N) - k * np.eye(N, k=1) - k * np.eye(N, k=-1)
lam, V = eigh(K, m * np.eye(N))
n = np.arange(1, N + 1)
print(np.max(np.abs(np.sqrt(lam) - 2 * np.sqrt(k / m) * np.sin(n * np.pi / (2 * (N + 1))))))
# CO2-like triatomic m, M, m
mO, mC = 16.0, 12.0
K3 = k * np.array([[1, -1, 0], [-1, 2, -1], [0, -1, 1.0]])
lam3, _ = eigh(K3, np.diag([mO, mC, mO]))
print("triatomic w^2", lam3, "theory", 0, k / mO, k * (1 / mO + 2 / mC))

print("=== 8. van der Pol period, mu=10, 20 ===")
for mu in [10.0, 20.0]:
    s = solve_ivp(lambda t, y: [y[1], mu * (1 - y[0] ** 2) * y[1] - y[0]], [0, 30 * mu], [2.0, 0.0],
                  method="Radau", rtol=1e-9, atol=1e-11,
                  events=lambda t, y: y[0])
    te = s.t_events[0]
    Tn = te[-1] - te[-3]
    print(mu, Tn, (3 - 2 * np.log(2)) * mu, (3 - 2 * np.log(2)) * mu + 3 * 2.33811 * mu ** (-1 / 3))

print("=== 9. numbers ===")
kB = 1.380649e-23
print("kBT(300K) J", kB * 300, "meV", kB * 300 / 1.602176634e-19 * 1e3)
eta, arad, rho = 1.0e-3, 0.5e-6, 1000.0
gam = 6 * np.pi * eta * arad
mass = 4 / 3 * np.pi * arad**3 * rho
print("gamma", gam, "m", mass, "m/gamma", mass / gam, "D", kB * 300 / gam)

print("=== 10. leapfrog wave: C=1 exactness, C>1 blowup ===")
def run(C, steps=400, J=200):
    x = np.linspace(0, 1, J + 1)
    u0 = np.exp(-((x - 0.5) / 0.05) ** 2)
    u_prev = u0.copy()
    u = u0.copy()
    u[1:-1] = u0[1:-1] + 0.5 * C**2 * (u0[2:] - 2 * u0[1:-1] + u0[:-2])
    for n in range(steps - 1):
        un = np.zeros_like(u)
        un[1:-1] = 2 * u[1:-1] - u_prev[1:-1] + C**2 * (u[2:] - 2 * u[1:-1] + u[:-2])
        u_prev, u = u, un
    return np.max(np.abs(u))
for C in [0.5, 1.0, 1.02]:
    print("C", C, "max|u|", run(C))
