# -*- coding: utf-8 -*-
"""SPDE note: Monte Carlo checks for du = u_xx dt + dW on (0,pi), Dirichlet."""
import numpy as np

pi = np.pi
rng = np.random.default_rng(20261223)

# ---------- (a) exact OU sampling of Fourier modes: Hoelder exponents ----------
N = 1024
R = 200
dt = 1e-4
nsteps = 4000
k = np.arange(1, N + 1, dtype=float)
lam = k ** 2
a = np.exp(-lam * dt)
s = np.sqrt(-np.expm1(-2 * lam * dt) / (2 * lam))
x = rng.standard_normal((R, N)) / np.sqrt(2 * lam)      # stationary start
emid = np.sqrt(2 / pi) * np.sin(k * pi / 2)
umid = np.empty((R, nsteps + 1))
umid[:, 0] = x @ emid
# spatial grid around the midpoint
J = 64
d0 = pi / 256
xg = pi / 2 + d0 * np.arange(-J, J + 1)
E = np.sqrt(2 / pi) * np.sin(np.outer(k, xg))          # N x (2J+1)
snaps = []
for n in range(1, nsteps + 1):
    x = a * x + s * rng.standard_normal((R, N))
    umid[:, n] = x @ emid
    if n % 200 == 0:
        snaps.append(x @ E)
print("(a) temporal structure function at x=pi/2 (stationary, N=%d modes, R=%d)" % (N, R))
print("var u(t,pi/2): sim=%.5f  truncated theory=%.5f  pi/8=%.5f"
      % (umid.var(), np.sum(emid ** 2 / (2 * lam)), pi / 8))
lags = [1, 2, 4, 8, 16, 32, 64, 128, 256]
hs, S = [], []
for L in lags:
    h = L * dt
    emp = np.mean((umid[:, L:] - umid[:, :-L]) ** 2)
    th = np.sum(emid ** 2 * (-np.expm1(-lam * h)) / lam)
    hs.append(h); S.append(emp)
    print(f"h={h:.1e} sim={emp:.6f} theory(sum)={th:.6f} sqrt(h/pi)={np.sqrt(h/pi):.6f}")
sl = np.polyfit(np.log(hs), np.log(S), 1)[0]
print(f"log-log slope of E|du|^2 in h = {sl:.4f}  (expected 1/2 -> Hoelder exponent 1/4)")

print("(a') spatial structure function around x=pi/2")
U = np.concatenate(snaps, axis=0)                       # (R*nsnap) x (2J+1)
ds, Sx = [], []
for m in [1, 2, 4, 8, 16, 32, 64]:
    delta = 2 * m * d0
    emp = np.mean((U[:, J + m] - U[:, J - m]) ** 2)
    th = delta / 2 - delta ** 2 / (2 * pi)
    ds.append(delta); Sx.append(emp)
    print(f"delta={delta:.4f} sim={emp:.6f} closed form delta/2-delta^2/(2pi)={th:.6f}")
sl = np.polyfit(np.log(ds[:5]), np.log(Sx[:5]), 1)[0]
print(f"log-log slope of E|du|^2 in delta (small lags) = {sl:.4f}  (expected 1 -> Hoelder exponent 1/2)")
# spatial quadratic variation of one snapshot over [pi/2 - J d0, pi/2 + J d0]
qv = np.sum(np.diff(U, axis=1) ** 2, axis=1)
print(f"spatial quadratic variation over length {2*J*d0:.4f}: mean={qv.mean():.5f} sd={qv.std():.5f} "
      f"expected about (1/2)*length={J*d0:.5f}")
# temporal quartic variation at midpoint over [0,T]
T = nsteps * dt
q4 = np.sum(np.diff(umid, axis=1) ** 4, axis=1)
print(f"temporal quartic variation (dt={dt}): mean={q4.mean():.5f} expected 3*T/pi={3*T/pi:.5f}")

# ---------- (b) explicit finite differences with noise sqrt(dt/dx) ----------
M = 32
dx = pi / M
dtf = 0.2 * dx ** 2
Rf = 4000
Tburn, Tacc = 5.0, 5.0
nb, na = int(Tburn / dtf), int(Tacc / dtf)
u = np.zeros((Rf, M + 1))
acc = np.zeros(M + 1)
cnt = 0
c1 = dtf / dx ** 2
c2 = np.sqrt(dtf / dx)
for n in range(nb + na):
    lap = u[:, 2:] - 2 * u[:, 1:-1] + u[:, :-2]
    u[:, 1:-1] += c1 * lap + c2 * rng.standard_normal((Rf, M - 1))
    if n >= nb and (n - nb) % 20 == 0:
        acc += np.mean(u ** 2, axis=0)
        cnt += 1
var_sim = acc / cnt
j = np.arange(1, M)
mu = (4 / dx ** 2) * np.sin(j * dx / 2) ** 2
i = np.arange(0, M + 1)
V = np.sqrt(2 / M) * np.sin(np.outer(i, j) * pi / M)   # (M+1) x (M-1)
var_fd = (V ** 2) @ (1 / (dx * mu * (2 - mu * dtf)))
var_semi = (V ** 2) @ (1 / (dx * mu * 2))
xs = i * dx
var_exact = xs * (pi - xs) / (2 * pi)
print("(b) explicit FD, M=%d, dt=0.2 dx^2, noise increment sqrt(dt/dx)*N(0,1)" % M)
for ii in [M // 8, M // 4, M // 2]:
    print(f"x={xs[ii]:.4f} sim={var_sim[ii]:.5f} fully-discrete formula={var_fd[ii]:.5f} "
          f"semi-discrete={var_semi[ii]:.5f} continuum x(pi-x)/(2pi)={var_exact[ii]:.5f}")
print("max mu*dt =", np.max(mu) * dtf, "(stability requires < 2)")
