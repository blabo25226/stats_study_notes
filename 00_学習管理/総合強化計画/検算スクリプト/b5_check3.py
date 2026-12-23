"""B5 check 3: Lifson-Jackson effective diffusivity, slope estimator (removes the
constant offset caused by the initial condition).
dX = sin(X) dt + sqrt(2) dW  (U = cos x, beta = D = 1).  Theory: 1/I0(1)^2.
Slope: (Var(T) - Var(T/2)) / (2 * T/2).  Start at the well bottom x = pi.
"""
import numpy as np
from scipy.special import i0

rng = np.random.default_rng(20261223)
dt, nstep, npath = 5e-3, 40000, 20000
X = np.full(npath, np.pi)
half = nstep // 2
sq = np.sqrt(2 * dt)
for i in range(nstep):
    X += np.sin(X) * dt + sq * rng.standard_normal(npath)
    if i + 1 == half:
        Xh = X.copy()
T = dt * nstep
v1, v2 = np.var(Xh), np.var(X)
slope = (v2 - v1) / (2 * (T / 2))
# bootstrap SE of the slope estimator
B = 400
idx = rng.integers(0, npath, size=(B, npath))
bs = (np.var(X[idx], axis=1) - np.var(Xh[idx], axis=1)) / T
print('theory        = %.5f' % (1 / i0(1.0) ** 2))
print('slope est     = %.5f +- %.5f (bootstrap SE)' % (slope, bs.std()))
print('naive Var/2T  = %.5f' % (v2 / (2 * T)))
print('Var(T/2)=%.3f Var(T)=%.3f intercept=%.3f' % (v1, v2, 2 * v1 - v2))
