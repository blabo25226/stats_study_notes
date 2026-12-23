# -*- coding: utf-8 -*-
"""SPDE note: deterministic checks of formulas and constants."""
import numpy as np
import sympy as sp
from scipy import integrate

pi = np.pi
print("=== 1. stationary covariance sum vs Green function / 2 ===")
K = 200000
k = np.arange(1, K + 1)
for (x, y) in [(0.7, 0.7), (0.7, 2.1), (pi / 2, pi / 2), (1.0, 3.0)]:
    s = np.sum((2 / pi) * np.sin(k * x) * np.sin(k * y) / (2.0 * k ** 2))
    g = min(x, y) * (pi - max(x, y)) / (2 * pi)
    print(f"x={x:.3f} y={y:.3f} sum={s:.6f} closed={g:.6f}")
print("trace sum 1/(2k^2) =", np.sum(1 / (2.0 * k ** 2)), " pi^2/12 =", pi ** 2 / 12)

print("=== 2. int_0^inf (1-exp(-y^2))/y^2 dy = sqrt(pi) ===")
yy = sp.symbols('y', positive=True)
print(sp.integrate((1 - sp.exp(-yy ** 2)) / yy ** 2, (yy, 0, sp.oo)), " sqrt(pi)=", np.sqrt(pi))

print("=== 3. sum_k (1-exp(-k^2 h))/k^2 vs sqrt(pi h) - h/2 ===")
K = 2000000
k = np.arange(1, K + 1, dtype=float)
for h in [1e-1, 1e-2, 1e-3, 1e-4]:
    s = np.sum(-np.expm1(-k ** 2 * h) / k ** 2)
    print(f"h={h:.0e} sum={s:.6f} sqrt(pi h)={np.sqrt(pi*h):.6f} sqrt(pi h)-h/2={np.sqrt(pi*h)-h/2:.6f}")
print("midpoint x=pi/2 (odd k only, weight 2/pi) vs sqrt(h/pi):")
kodd = k[::2]
for h in [1e-2, 1e-3, 1e-4]:
    s = (2 / pi) * np.sum(-np.expm1(-kodd ** 2 * h) / kodd ** 2)
    print(f"h={h:.0e} sum={s:.6f} sqrt(h/pi)={np.sqrt(h/pi):.6f}")

print("=== 4. d=2 square (0,pi)^2: sum_{|n|<=R} 1/(2|n|^2) grows like (pi/4) log R ===")
prev = None
for R in [50, 100, 200, 400, 800, 1600]:
    n = np.arange(1, R + 1, dtype=float)
    N2 = n[:, None] ** 2 + n[None, :] ** 2
    s = np.sum(1.0 / (2 * N2[N2 <= R ** 2]))
    if prev is not None:
        print(f"R={R} sum={s:.5f} increment={s-prev:.5f} (pi/4)log2={(pi/4)*np.log(2):.5f}")
    else:
        print(f"R={R} sum={s:.5f}")
    prev = s
print("d=1 partial sums of 1/(2k^2) converge; d=3 cube partial sums grow ~ linearly in R:")
prev = None
for R in [20, 40, 80, 160]:
    n = np.arange(1, R + 1, dtype=float)
    N3 = n[:, None, None] ** 2 + n[None, :, None] ** 2 + n[None, None, :] ** 2
    s = np.sum(1.0 / (2 * N3[N3 <= R ** 2]))
    msg = "" if prev is None else f" increment/dR={(s-prev)/(R/2):.5f} (pi/4={pi/4:.5f})"
    print(f"R={R} sum={s:.4f}" + msg)
    prev = s

print("=== 5. Weyl law on the square (0,pi)^2: lambda_k ~ 4k/pi ===")
n = np.arange(1, 400, dtype=float)
lam = np.sort((n[:, None] ** 2 + n[None, :] ** 2).ravel())
for kk in [100, 1000, 10000, 50000]:
    print(f"k={kk} lambda_k={lam[kk-1]:.1f} 4k/pi={4*kk/pi:.1f} ratio={lam[kk-1]/(4*kk/pi):.4f}")

print("=== 6. stationary variance of time-stepping schemes for dx=-lam x dt + dB ===")
def stat_var(mult, noise_gain, dt, nit=200000):
    v = 0.0
    for _ in range(nit):
        v = mult ** 2 * v + noise_gain ** 2 * dt
    return v
for lam_, dt in [(1.0, 0.1), (10.0, 0.05), (100.0, 0.015)]:
    z = lam_ * dt
    ve = stat_var(1 - z, 1.0, dt)
    vi = stat_var(1 / (1 + z), 1 / (1 + z), dt)
    vc = stat_var((1 - z / 2) / (1 + z / 2), 1 / (1 + z / 2), dt)
    print(f"lam={lam_} dt={dt}: exact={1/(2*lam_):.6f} | explicit={ve:.6f} formula={1/(lam_*(2-z)):.6f}"
          f" | implicit={vi:.6f} formula={1/(lam_*(2+z)):.6f} | CN={vc:.6f}")

print("=== 7. Dirichlet heat kernel on (0,pi): G_2t(y,y) <= (8 pi t)^(-1/2) ===")
k = np.arange(1, 20001, dtype=float)
for t in [1e-3, 1e-2, 1e-1]:
    ys = np.linspace(0.01, pi - 0.01, 400)
    Gmax = max(np.sum((2 / pi) * np.sin(k * y) ** 2 * np.exp(-2 * k ** 2 * t)) for y in ys)
    print(f"t={t:.0e} sup_y G_2t(y,y)={Gmax:.5f} bound={(8*pi*t)**-0.5:.5f}")
lam_s, r_s = sp.symbols('lambda r', positive=True)
print("int_0^inf (8 pi r)^(-1/2) exp(-lam r) dr =",
      sp.simplify(sp.integrate((8 * sp.pi * r_s) ** sp.Rational(-1, 2) * sp.exp(-lam_s * r_s), (r_s, 0, sp.oo))))

print("=== 8. strong error of linear-implicit Euler (same noise), summed over modes ===")
def mse_implicit(dt, K=4000000):
    k = np.arange(1, K + 1, dtype=float)
    lam = k ** 2
    a = np.exp(-lam * dt)
    r = 1 / (1 + lam * dt)
    Pxx = 1 / (2 * lam)
    Pyy = r ** 2 * dt / (1 - r ** 2)
    c = -np.expm1(-lam * dt) / lam
    Pxy = r * c / (1 - a * r)
    return np.sum(Pxx + Pyy - 2 * Pxy)
prev = None
for j in range(4, 15, 2):
    dt = 2.0 ** (-j)
    m = mse_implicit(dt)
    msg = "" if prev is None else f" slope(log2 MSE)={(np.log2(m)-np.log2(prev))/(-2):.4f}"
    print(f"dt=2^-{j} MSE={m:.6e} MSE/sqrt(dt)={m/np.sqrt(dt):.5f}" + msg)
    prev = m
print("variance defect of implicit Euler: sum_k [1/(2 lam)-1/(lam(2+lam dt))] vs pi sqrt(dt)/(4 sqrt2)")
k = np.arange(1, 4000001, dtype=float)
for dt in [1e-2, 1e-3, 1e-4]:
    lam = k ** 2
    d = np.sum(1 / (2 * lam) - 1 / (lam * (2 + lam * dt)))
    print(f"dt={dt:.0e} defect={d:.6f} formula={pi*np.sqrt(dt)/(4*np.sqrt(2)):.6f}")

print("=== 9. spectral truncation: sum_{k>N} 1/(2k^2) vs 1/(2N) ===")
for N in [16, 64, 256, 1024]:
    kk = np.arange(N + 1, 5000001, dtype=float)
    print(f"N={N} tail={np.sum(1/(2*kk**2)):.6e} 1/(2N)={1/(2*N):.6e}")

print("=== 10. discrete Green function: (-A_h)^{-1}_{ij} = dx * G(x_i,x_j) ===")
M = 16
dx = pi / M
A = (np.diag(-2 * np.ones(M - 1)) + np.diag(np.ones(M - 2), 1) + np.diag(np.ones(M - 2), -1)) / dx ** 2
Ginv = np.linalg.inv(-A)
xs = dx * np.arange(1, M)
G = np.minimum.outer(xs, xs) * (pi - np.maximum.outer(xs, xs)) / pi
print("max abs diff:", np.max(np.abs(Ginv - dx * G)))
print("semi-discrete stationary var at midpoint:", (Ginv / (2 * dx))[M // 2 - 1, M // 2 - 1], " pi/8=", pi / 8)

print("=== 11. Cole-Hopf (smooth, no Ito term) ===")
t, x, nu, lam2, c = sp.symbols('t x nu lambda c', positive=True)
h = sp.Function('h')(t, x)
Z = sp.exp(c * h)
expr = sp.diff(Z, t) - nu * sp.diff(Z, x, 2) - c * Z * (sp.diff(h, t) - nu * sp.diff(h, x, 2) - (lam2 / 2) * sp.diff(h, x) ** 2)
print("residual with c=lambda/(2nu):", sp.simplify(expr.subs(c, lam2 / (2 * nu))))

print("=== 12. d=2 torus: sum_{0<|k|<=N} 1/|k|^2 ~ 2 pi log N ===")
prev = None
for N in [100, 200, 400, 800, 1600]:
    kk = np.arange(-N, N + 1, dtype=float)
    K2 = kk[:, None] ** 2 + kk[None, :] ** 2
    mask = (K2 > 0) & (K2 <= N ** 2)
    s = np.sum(1 / K2[mask])
    msg = "" if prev is None else f" increment={s-prev:.5f} 2pi log2={2*pi*np.log(2):.5f}"
    print(f"N={N} sum={s:.5f}" + msg)
    prev = s

print("=== 13. wave mode variance: int_0^t sin^2(w s)/w^2 ds ===")
w, s_, tt = sp.symbols('omega s t', positive=True)
print(sp.simplify(sp.integrate(sp.sin(w * s_) ** 2 / w ** 2, (s_, 0, tt))))

print("=== 14. whole-line SHE variance: int_0^t (8 pi s)^(-1/2) ds = sqrt(t/(2 pi)) ===")
for T in [0.5, 2.0]:
    val, _ = integrate.quad(lambda s: (8 * pi * s) ** -0.5, 0, T)
    print(f"t={T} quad={val:.6f} formula={np.sqrt(T/(2*pi)):.6f}")
# also check int G_s(x)^2 dx = (8 pi s)^(-1/2) for heat kernel of d/dt = Laplacian
s0 = 0.37
val, _ = integrate.quad(lambda z: ((4 * pi * s0) ** -0.5 * np.exp(-z ** 2 / (4 * s0))) ** 2, -50, 50)
print(f"int G_s^2 dx={val:.6f} (8 pi s)^(-1/2)={(8*pi*s0)**-0.5:.6f}")

print("=== 15. theta-scaling: du = theta u_xx dt + sigma dW ===")
theta, sigma = 0.3, 1.7
k = np.arange(1, 4000001, dtype=float)
kodd = k[::2]
for h in [1e-3, 1e-4]:
    s = sigma ** 2 * (2 / pi) * np.sum(-np.expm1(-theta * kodd ** 2 * h) / (theta * kodd ** 2))
    print(f"h={h:.0e} temporal incr var at pi/2={s:.6f} sigma^2 sqrt(h/(pi theta))={sigma**2*np.sqrt(h/(pi*theta)):.6f}")
