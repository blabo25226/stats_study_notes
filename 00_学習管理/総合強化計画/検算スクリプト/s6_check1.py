# -*- coding: utf-8 -*-
"""S6 check 1: integrated observation (2/3 factor, MA(1) rho=1/4, exposure delta<Delta),
naive AR(1) fit on integrated OU (theta and sigma^2 both ~2/3), microstructure noise RV divergence."""
import numpy as np

rng = np.random.default_rng(20261223)

# ---------- (A) Brownian motion, integrated observation ----------
sigma = 1.3
T = 6000.0
Delta = 0.1
m = 40                       # fine steps per Delta
n = int(round(T / Delta))
dt = Delta / m
dW = rng.normal(0.0, np.sqrt(dt), size=n * m)
X = sigma * np.concatenate([[0.0], np.cumsum(dW)])      # X on fine grid, length n*m+1


def window_avg(X, m, k):
    """average over the last k fine steps of each block of m (trapezoid)."""
    out = np.empty((len(X) - 1) // m)
    for i in range(len(out)):
        seg = X[(i + 1) * m - k:(i + 1) * m + 1]
        out[i] = (seg[:-1] + seg[1:]).sum() * 0.5 / k
    return out


print("== (A) integrated BM ==")
for frac in [1.0, 0.5, 0.2]:
    k = int(round(frac * m))
    Y = window_avg(X, m, k)
    dY = np.diff(Y)
    rv = (dY ** 2).sum() / (sigma ** 2 * Delta * len(dY))
    rho1 = np.corrcoef(dY[:-1], dY[1:])[0, 1]
    rho2 = np.corrcoef(dY[:-2], dY[2:])[0, 1]
    th_rv = 1 - frac / 3
    th_rho = frac / (6 - 2 * frac)
    lr = ((dY ** 2).sum() + 2 * (dY[:-1] * dY[1:]).sum()) / (sigma ** 2 * Delta * len(dY))
    print(f"delta/Delta={frac:.1f}: RV ratio={rv:.4f} (theory {th_rv:.4f}), "
          f"rho1={rho1:.4f} (theory {th_rho:.4f}), rho2={rho2:.4f} (theory 0), "
          f"RV+2*lag1 ratio={lr:.4f} (theory 1)")

# ---------- (B) OU, integrated observation, naive AR(1) ----------
print("== (B) integrated OU, naive AR(1) ==")
theta, sig = 1.0, 1.0
for Delta in [0.05, 0.2]:
    T = 4000.0
    n = int(round(T / Delta))
    m = 50
    dt = Delta / m
    a = np.exp(-theta * dt)
    sd = sig * np.sqrt((1 - a * a) / (2 * theta))
    N = n * m
    eps = rng.normal(0.0, sd, size=N)
    X = np.empty(N + 1)
    X[0] = rng.normal(0.0, sig / np.sqrt(2 * theta))
    # exact OU recursion on fine grid
    from scipy.signal import lfilter
    X[1:] = lfilter([1.0], [1.0, -a], eps, zi=[a * X[0]])[0]
    Xb = X[:-1].reshape(n, m)
    Xe = X[1:].reshape(n, m)
    Y = (Xb + Xe).sum(axis=1) * 0.5 / m
    # naive AR(1)/Euler least squares
    phi = (Y[:-1] * Y[1:]).sum() / (Y[:-1] ** 2).sum()
    th_naive_euler = (1 - phi) / Delta
    th_naive_exact = -np.log(phi) / Delta
    res = Y[1:] - phi * Y[:-1]
    s2_naive = (res ** 2).mean() / Delta
    x = theta * Delta
    varY = (2 / x ** 2) * (x - 1 + np.exp(-x))
    cov1 = (1 - np.exp(-x)) ** 2 / x ** 2
    phi_th = cov1 / varY
    s2_th = (sig ** 2 / (2 * theta)) * varY * (1 - phi_th ** 2) / Delta
    # IV estimator gamma(2)/gamma(1)
    g1 = (Y[:-1] * Y[1:]).mean()
    g2 = (Y[:-2] * Y[2:]).mean()
    th_iv = -np.log(g2 / g1) / Delta
    print(f"Delta={Delta}: phi={phi:.5f} (theory {phi_th:.5f}); naive theta(Euler)={th_naive_euler:.4f}, "
          f"naive theta(log)={th_naive_exact:.4f}, theory -log(phi)/Delta={-np.log(phi_th)/Delta:.4f}, 2/3*theta={2*theta/3:.4f}")
    print(f"          naive sigma^2={s2_naive:.4f} (theory {s2_th:.4f}, 2/3*sigma^2={2*sig**2/3:.4f}); IV theta={th_iv:.4f} (true {theta})")

# ---------- (C) microstructure noise ----------
print("== (C) additive noise: RV diverges like 2 n omega^2 ==")
sigma, omega, T = 1.0, 0.05, 1.0
for n in [100, 1000, 10000, 100000]:
    reps = 200
    rv = np.empty(reps)
    r1 = np.empty(reps)
    for r in range(reps):
        Xp = sigma * np.cumsum(rng.normal(0, np.sqrt(T / n), size=n))
        Z = Xp + rng.normal(0, omega, size=n)
        d = np.diff(Z)
        rv[r] = (d ** 2).sum()
        r1[r] = np.corrcoef(d[:-1], d[1:])[0, 1]
    th = sigma ** 2 * T * (n - 1) / n + 2 * (n - 1) * omega ** 2
    rho_th = -omega ** 2 / (sigma ** 2 * T / n + 2 * omega ** 2)
    print(f"n={n:6d}: mean RV={rv.mean():.4f} (theory {th:.4f}); RV/(2n)={rv.mean()/(2*n):.5f} (omega^2={omega**2:.5f}); "
          f"lag1 corr={r1.mean():.4f} (theory {rho_th:.4f})")
