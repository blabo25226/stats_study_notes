"""B5 check 2.
(a) Kramers: overdamped Langevin dX = -U'(X) dt + sqrt(2/beta) dW (gamma=1),
    U = x^4/4 - x^2/2. Smallest nonzero eigenvalue of -L vs
    2k, k = sqrt(U''(1)|U''(0)|)/(2 pi) * exp(-beta*dU), dU = 1/4.
    Uses the ground-state transform: -L ~ D(-d^2 + W), W=(beta^2/4)U'^2-(beta/2)U''.
(b) Lifson-Jackson: D_eff = D/(<e^{bU}><e^{-bU}>) for U=cos x equals D/I0(beta)^2,
    compared with an Euler-Maruyama simulation (fixed seed).
(c) Tikhonov: sup_s s/(s^2+alpha) = 1/(2 sqrt(alpha)).
(d) Dirichlet kernel L1 norm ~ (4/pi^2) log n + const.
"""
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.special import i0

# (a)
for beta in (12.0, 16.0, 20.0):
    D = 1.0 / beta
    R, N = 3.5, 6000
    x = np.linspace(-R, R, N + 2)[1:-1]
    h = x[1] - x[0]
    Up = x ** 3 - x
    Upp = 3 * x ** 2 - 1
    W = beta ** 2 / 4 * Up ** 2 - beta / 2 * Upp
    d = D * (2.0 / h ** 2 + W)
    e = -D / h ** 2 * np.ones(N - 1)
    ev = eigh_tridiagonal(d, e, select='i', select_range=(0, 2))[0]
    k = np.sqrt(2.0 * 1.0) / (2 * np.pi) * np.exp(-beta * 0.25)
    print('(a) beta=%4.1f  lam0=%.2e  lam1=%.6e  2k=%.6e  ratio=%.4f  lam2=%.4f'
          % (beta, ev[0], ev[1], 2 * k, ev[1] / (2 * k), ev[2]))

# (b)
rng = np.random.default_rng(20261223)
beta, D = 1.0, 1.0
dt, nstep, npath = 2e-3, 100000, 4000
X = np.zeros(npath)
for _ in range(nstep):
    # drift = -D*beta*U'(x) = D*beta*sin x for U = cos x
    X += D * beta * np.sin(X) * dt + np.sqrt(2 * D * dt) * rng.standard_normal(npath)
T = dt * nstep
est = np.var(X) / (2 * T)
se = est * np.sqrt(2.0 / (npath - 1))
print('(b) D_eff theory=%.5f  simulation=%.5f +- %.5f' % (D / i0(beta) ** 2, est, se))

# (c)
for alpha in (1e-2, 1e-4):
    s = np.logspace(-6, 2, 2000001)
    print('(c) alpha=%g  sup=%.6f  1/(2 sqrt(alpha))=%.6f' % (alpha, np.max(s / (s ** 2 + alpha)), 0.5 / np.sqrt(alpha)))

# (d)
t = (np.arange(2000000) + 0.5) * (2 * np.pi / 2000000)
for n in (10, 100, 1000):
    Dn = np.sin((n + 0.5) * t) / np.sin(t / 2)
    Ln = np.mean(np.abs(Dn))  # (1/2pi) int |D_n|
    print('(d) n=%d  L_n=%.5f  L_n-(4/pi^2)log n=%.5f' % (n, Ln, Ln - 4 / np.pi ** 2 * np.log(n)))
