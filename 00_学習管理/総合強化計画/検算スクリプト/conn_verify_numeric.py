# -*- coding: utf-8 -*-
# Numerical checks for the SDE / generator / FP connection note.
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.special import erf
from scipy import integrate

rng = np.random.default_rng(20261223)

# ---------------------------------------------------------------
# 1. Double well: smallest nonzero eigenvalue of -L vs 2 * Kramers rate
#    dX = -U'(X) dt + sqrt(2 D) dW,  U = x^4/4 - x^2/2
#    H = -D d^2/dx^2 + V,  V = U'^2/(4D) - U''/2
# ---------------------------------------------------------------
print('--- 1. double well: lambda_1 vs 2 k_Kramers ---')
for Dv in [0.10, 0.05, 0.035, 0.025]:
    N = 6000
    xs = np.linspace(-3.0, 3.0, N)
    hgrid = xs[1] - xs[0]
    Up = xs ** 3 - xs
    Upp = 3 * xs ** 2 - 1
    Vv = Up ** 2 / (4 * Dv) - Upp / 2
    diag = 2 * Dv / hgrid ** 2 + Vv
    off = -Dv / hgrid ** 2 * np.ones(N - 1)
    ev = eigh_tridiagonal(diag, off, select='i', select_range=(0, 3), eigvals_only=True)
    kr = np.sqrt(2.0 * 1.0) / (2 * np.pi) * np.exp(-0.25 / Dv)
    # exact MFPT from x=-1 to x=0 (reflecting at -inf): T = (1/D) int_{-1}^0 e^{U/D} int_{-inf}^y e^{-U/D}
    Uf = lambda z: z ** 4 / 4 - z ** 2 / 2
    inner = lambda yy: integrate.quad(lambda z: np.exp(-(Uf(z) + 0.25) / Dv), -8, yy)[0]
    Tm = integrate.quad(lambda yy: np.exp((Uf(yy) + 0.25) / Dv) * inner(yy), -1, 0)[0] / Dv * np.exp(0.0)
    # note: the shifts +0.25 and -0.25 cancel: e^{(U+1/4)/D} e^{-(U+1/4)/D}
    print('D=%.3f  lambda0=%.2e  lambda1=%.6e  2k_Kr=%.6e  ratio=%.4f  lambda2=%.4f   1/(2 T(-1->0))=%.6e'
          % (Dv, ev[0], ev[1], 2 * kr, ev[1] / (2 * kr), ev[2], 1.0 / (2 * Tm)))

# ---------------------------------------------------------------
# 2. OU <-> harmonic oscillator: eigenvalues n*theta, independent of D
# ---------------------------------------------------------------
print('--- 2. OU spectrum (theta=1.5) ---')
th = 1.5
for Dv in [0.3, 1.0]:
    N = 4000
    Lbox = 12 * np.sqrt(Dv / th)
    xs = np.linspace(-Lbox, Lbox, N)
    hgrid = xs[1] - xs[0]
    Vv = th ** 2 * xs ** 2 / (4 * Dv) - th / 2
    ev = eigh_tridiagonal(2 * Dv / hgrid ** 2 + Vv, -Dv / hgrid ** 2 * np.ones(N - 1),
                          select='i', select_range=(0, 4), eigvals_only=True)
    print('D=%.1f  eigenvalues/theta =' % Dv, np.round(ev / th, 4))

# ---------------------------------------------------------------
# 3. E_x[1/|B_t|] for 3D BM = erf(r/sqrt(2t))/r  (strict local martingale)
# ---------------------------------------------------------------
print('--- 3. E[1/|B_t|], 3D BM started at |x|=1 ---')
x0 = np.array([1.0, 0.0, 0.0])
for tv in [0.5, 1.0, 4.0]:
    Z = rng.standard_normal((2_000_000, 3)) * np.sqrt(tv) + x0
    est = np.mean(1.0 / np.linalg.norm(Z, axis=1))
    print('t=%.1f  MC=%.4f  formula=%.4f  (value at t=0 is 1)' % (tv, est, erf(1.0 / np.sqrt(2 * tv))))

# ---------------------------------------------------------------
# 4. Explosion: dX = X^3 dt + dW, X_0 = 0.  Mass P(zeta > t) < 1.
#    (Euler scheme with blow-up detection; qualitative check only.)
# ---------------------------------------------------------------
print('--- 4. explosion dX = X^3 dt + dW ---')
M = 20000
dt = 1e-4
X = np.zeros(M)
alive = np.ones(M, dtype=bool)
tcur = 0.0
report = {1.0, 2.0, 4.0}
nsteps = int(4.0 / dt)
for n in range(1, nsteps + 1):
    idx = alive
    Xi = X[idx]
    # tamed drift step is NOT used: we want to detect blow-up
    Xi = Xi + Xi ** 3 * dt + np.sqrt(dt) * rng.standard_normal(Xi.size)
    X[idx] = Xi
    alive[idx] = np.abs(Xi) < 50.0
    tcur = n * dt
    for r in list(report):
        if abs(tcur - r) < dt / 2:
            print('t=%.1f  fraction not exploded = %.4f' % (r, alive.mean()))
            report.discard(r)

# ---------------------------------------------------------------
# 5. Entropy production of the rotational OU process
#    dX = -(I + om R) X dt + sqrt(2) dW, stationary N(0, I); e_p = 2 om^2
#    Delta s_tot = log pi(X_0)/pi(X_T) + int b(X) o dX   (a = 2I, D = 1)
# ---------------------------------------------------------------
print('--- 5. entropy production, rotational OU ---')
om = 0.7
Rm = np.array([[0.0, -1.0], [1.0, 0.0]])
Bm = -(np.eye(2) + om * Rm)
M = 20000
dt = 2e-3
T = 5.0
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
print('mean entropy production rate = %.4f +- %.4f   theory 2 om^2 = %.4f'
      % (ds.mean() / T, ds.std() / np.sqrt(M) / T, 2 * om ** 2))
print('integral fluctuation theorem  E[exp(-Delta s_tot)] = %.4f (theory 1)' % np.mean(np.exp(-ds)))
