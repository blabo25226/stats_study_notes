import numpy as np
import time

rng = np.random.default_rng(12345)


def U(x):
    return x**4/4 - x**2/2


def dU(x):
    return x**3 - x


def trap(yv, xv):
    return np.sum((yv[1:] + yv[:-1])*np.diff(xv))/2


def mfpt_exact(eps, x0=-1.0, b=1.0, a=-4.0, n=1600001):
    """tau = (1/D) int_{x0}^{b} dy e^{U(y)/eps} int_{a}^{y} dz e^{-U(z)/eps}, gamma=1, D=eps."""
    xs = np.linspace(a, b, n)
    Um = U(-1.0)
    e_minus = np.exp(-(U(xs) - Um)/eps)
    inner = np.concatenate([[0.0], np.cumsum((e_minus[1:] + e_minus[:-1])*np.diff(xs)/2)])
    mask = xs >= x0 - 1e-12
    integrand = np.exp((U(xs[mask]) - Um)/eps)*inner[mask]
    return trap(integrand, xs[mask])/eps


print('=== overdamped: exact double integral vs Kramers (gamma=1, U=x^4/4-x^2/2, dU=1/4)')
print(' eps   beta*dU   tau_exact(b=+1)   tau_Kramers   ratio   tau_exact(b=0)/tau_Kramers')
for eps in [0.2, 0.1, 0.05, 0.025, 0.0125]:
    tK = 2*np.pi/np.sqrt(2.0*1.0)*np.exp(0.25/eps)
    te = mfpt_exact(eps)
    te0 = mfpt_exact(eps, b=0.0)
    print(f' {eps:<7g}{0.25/eps:<9.3g}{te:<18.6g}{tK:<14.6g}{te/tK:<8.4f}{te0/tK:.4f}')

print('=== overdamped Euler-Maruyama MFPT, eps=0.1, x0=-1 -> b=1')
t0 = time.time()
eps = 0.1
N = 4000
dt = 2e-3
xpos = -np.ones(N)
tt = np.zeros(N)
alive = np.arange(N)
k = 0
while alive.size > 0:
    xa = xpos[alive]
    xa = xa - dU(xa)*dt + np.sqrt(2*eps*dt)*rng.standard_normal(alive.size)
    xpos[alive] = xa
    k += 1
    done = xa >= 1.0
    tt[alive[done]] = k*dt
    alive = alive[~done]
print(f'   sim mean = {tt.mean():.3f} +- {tt.std()/np.sqrt(N):.3f},  exact = {mfpt_exact(eps):.3f},'
      f'  std/mean = {tt.std()/tt.mean():.3f} (exponential law -> 1)   [{time.time()-t0:.1f}s]')

print('=== underdamped (m=1), kT=0.05, BAOAB, x0=-1 -> b=1')
for gam in [1.0, 5.0]:
    t0 = time.time()
    eps = 0.05
    m = 1.0
    N = 1000
    dt = 0.02
    c1 = np.exp(-gam*dt/m)
    c2 = np.sqrt(eps/m*(1 - c1**2))
    xpos = -np.ones(N)
    vel = np.sqrt(eps/m)*rng.standard_normal(N)
    tt = np.zeros(N)
    alive = np.arange(N)
    k = 0
    while alive.size > 0:
        xa = xpos[alive]
        va = vel[alive]
        va = va - dU(xa)/m*dt/2
        xa = xa + va*dt/2
        va = c1*va + c2*rng.standard_normal(alive.size)
        xa = xa + va*dt/2
        va = va - dU(xa)/m*dt/2
        xpos[alive] = xa
        vel[alive] = va
        k += 1
        done = xa >= 1.0
        tt[alive[done]] = k*dt
        alive = alive[~done]
    w0, wb = np.sqrt(2.0/m), np.sqrt(1.0/m)
    lam = np.sqrt((gam/m)**2/4 + wb**2) - gam/(2*m)
    k_kr = w0/(2*np.pi)*lam/wb*np.exp(-0.25/eps)
    k_tst = w0/(2*np.pi)*np.exp(-0.25/eps)
    k_od = np.sqrt(2.0*1.0)/(2*np.pi*gam)*np.exp(-0.25/eps)
    print(f'   gamma={gam}: sim tau = {tt.mean():.1f} +- {tt.std()/np.sqrt(N):.1f};  1/k_Kramers = {1/k_kr:.1f},'
          f'  1/k_TST = {1/k_tst:.1f},  1/k_overdamped = {1/k_od:.1f}   [{time.time()-t0:.1f}s]')
