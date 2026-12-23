# -*- coding: utf-8 -*-
# Refined numerical checks: (a) double-well gap on a finer grid, (b) integral fluctuation theorem with short horizon.
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy import integrate

rng = np.random.default_rng(7)

print('--- (a) double well, fine grid: lambda_1 - lambda_0, 1/T(-1->0), 2 k_Kr ---')
Uf = lambda z: z ** 4 / 4 - z ** 2 / 2
for Dv in [0.10, 0.05, 0.035, 0.025]:
    N = 80000
    xs = np.linspace(-2.6, 2.6, N)
    hgrid = xs[1] - xs[0]
    Up = xs ** 3 - xs
    Upp = 3 * xs ** 2 - 1
    Vv = Up ** 2 / (4 * Dv) - Upp / 2
    ev = eigh_tridiagonal(2 * Dv / hgrid ** 2 + Vv, -Dv / hgrid ** 2 * np.ones(N - 1),
                          select='i', select_range=(0, 2), eigvals_only=True)
    kr = np.sqrt(2.0) / (2 * np.pi) * np.exp(-0.25 / Dv)
    inner = lambda yy: integrate.quad(lambda z: np.exp(-(Uf(z) + 0.25) / Dv), -8, yy, epsabs=1e-13, epsrel=1e-11)[0]
    Tm = integrate.quad(lambda yy: np.exp((Uf(yy) + 0.25) / Dv) * inner(yy), -1, 0, epsabs=1e-13, epsrel=1e-10)[0] / Dv
    print('D=%.3f  lam0=%.1e  lam1-lam0=%.5e  1/T=%.5e  2k_Kr=%.5e  (lam1-lam0)/(2k_Kr)=%.4f  lam2=%.4f'
          % (Dv, ev[0], ev[1] - ev[0], 1.0 / Tm, 2 * kr, (ev[1] - ev[0]) / (2 * kr), ev[2]))

print('--- (b) integral fluctuation theorem, rotational OU, short horizon ---')
om = 0.7
Rm = np.array([[0.0, -1.0], [1.0, 0.0]])
Bm = -(np.eye(2) + om * Rm)
M = 400000
dt = 2e-3
T = 0.5
Xc = rng.standard_normal((M, 2))
X0 = Xc.copy()
strat = np.zeros(M)
for n in range(int(T / dt)):
    dW = np.sqrt(dt) * rng.standard_normal((M, 2))
    Xn = Xc + (Xc @ Bm.T) * dt + np.sqrt(2.0) * dW
    mid = 0.5 * (Xc + Xn)
    strat += np.sum((mid @ Bm.T) * (Xn - Xc), axis=1)
    Xc = Xn
ds = 0.5 * (np.sum(Xc ** 2, axis=1) - np.sum(X0 ** 2, axis=1)) + strat
w = np.exp(-ds)
print('T=%.1f  mean Delta s = %.4f (theory %.4f)   E[exp(-Delta s)] = %.4f +- %.4f (theory 1)'
      % (T, ds.mean(), 2 * om ** 2 * T, w.mean(), w.std() / np.sqrt(M)))
