# A1 audit: Fokker-Planck note -- numeric checks (master equation vs diffusion approximation)
import numpy as np
from scipy import stats
from scipy.linalg import expm

rng = np.random.default_rng(20261223)

print('=== Example 1: birth-death CME (truncated) stationary moments ===')
k, g = 20.0, 1.0
N = 200
Q = np.zeros((N + 1, N + 1))
for n in range(N + 1):
    if n < N:
        Q[n, n + 1] = k
    if n > 0:
        Q[n, n - 1] = g * n
    Q[n, n] = -Q[n].sum()
# stationary: pi Q = 0
w, v = np.linalg.eig(Q.T)
i = np.argmin(np.abs(w))
pi = np.real(v[:, i]); pi = pi / pi.sum()
ns = np.arange(N + 1)
mean = (pi * ns).sum(); var = (pi * ns ** 2).sum() - mean ** 2
print('  CME: mean = %.6f, var = %.6f (Poisson(k/gamma)=%.1f)' % (mean, var, k / g))
print('  FP (natural domain): mean = k/gamma = %.1f, var = k/gamma = %.1f (shifted Gamma(4k/g, rate 2))' % (k / g, k / g))
gam = stats.gamma(a=4 * k / g, scale=0.5, loc=-k / g)
print('  shifted gamma: mean = %.6f, var = %.6f, P(X<0) = %.3e' % (gam.mean(), gam.var(), gam.cdf(0.0)))

print('=== Example 1: Euler-Maruyama of dX=(k-gX)dt+sqrt(k+gX)dW ===')
M, dt, T = 200000, 1e-3, 8.0
X = np.full(M, 0.0)
for _ in range(int(T / dt)):
    b2 = np.maximum(k + g * X, 0.0)
    X = X + (k - g * X) * dt + np.sqrt(b2 * dt) * rng.standard_normal(M)
print('  t=%.1f: mean = %.4f, var = %.4f (target %.1f, %.1f)' % (T, X.mean(), X.var(), k / g, k / g))

print('=== Example 2: kinesin: X_t = d (N+ - N-) ===')
d, kp, km, t = 8.0, 100.0, 5.0, 2.0
Np = rng.poisson(kp * t, size=2_000_000)
Nm = rng.poisson(km * t, size=2_000_000)
Xk = d * (Np - Nm)
print('  sim mean = %.3f  (d(k+-k-)t = %.3f)' % (Xk.mean(), d * (kp - km) * t))
print('  sim var  = %.3f  (d^2(k++k-)t = %.3f)' % (Xk.var(), d ** 2 * (kp + km) * t))
print('  wrong alt d^2(k+-k-)t = %.3f ; b^2 t/2 = %.3f' % (d ** 2 * (kp - km) * t, d ** 2 * (kp + km) * t / 2))
a_hat = Xk.mean() / t; b2_hat = Xk.var() / t
print('  recovered k+ = %.3f, k- = %.3f' % ((a_hat / d + b2_hat / d ** 2) / 2, (b2_hat / d ** 2 - a_hat / d) / 2))

print('=== literal reading check: constant b ===')
print('  with constant b, "variance growth rate" b^2 is the same at every x, but (b^2/2) p_xx != 0:')
xs = np.linspace(-3, 3, 7)
pdf = stats.norm.pdf(xs)
pxx = (xs ** 2 - 1) * pdf
print('  x      :', xs)
print('  p_xx/2 :', np.round(pxx / 2, 4))
