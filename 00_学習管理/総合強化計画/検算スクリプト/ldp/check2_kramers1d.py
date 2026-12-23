# Kramers / Eyring-Kramers check in convention A: dX = -grad U(X) dt + sqrt(eps) dW
# (a) 1D exact MFPT (double integral) vs Kramers asymptotics, U = x^4/4 - x^2/2
# (b) smallest nonzero eigenvalue of generator vs 2/T
# (c) 1D Euler-Maruyama simulation
# (d) 2D Euler-Maruyama simulation, U = x^4/4 - x^2/2 + (1+x^2) y^2 / 2  (entropic prefactor sqrt(1/2)... see below)
import sys
import numpy as np
from scipy import integrate
import scipy.sparse as sps
import scipy.sparse.linalg as spla
import time

def U(x):  return x**4/4 - x**2/2
def dU(x): return x**3 - x

m, z = -1.0, 0.0
dUb = U(z) - U(m)          # 1/4
Upp_m, Upp_z = 2.0, 1.0    # U''(-1) = 2, |U''(0)| = 1

def mfpt_exact(x0, c, eps):
    # T(x0) = (2/eps) int_{x0}^{c} e^{2U(y)/eps} int_{-inf}^{y} e^{-2U(w)/eps} dw dy
    k = 2.0/eps
    def inner(y):
        pts = [-1.0] if y > -1.0 else None
        val, _ = integrate.quad(lambda w: np.exp(-k*(U(w)-U(m))), -6.0, y, limit=500, points=pts, epsabs=0, epsrel=1e-11)
        return val
    def outer(y):
        return np.exp(k*(U(y)-U(m)))*inner(y)
    val, _ = integrate.quad(outer, x0, c, limit=500, points=[0.0] if x0 < 0 < c else None, epsabs=0, epsrel=1e-9)
    return k*val

def kramers(eps):
    return 2*np.pi/np.sqrt(Upp_m*Upp_z)*np.exp(2*dUb/eps)

print("(a) eps | exact T(-1->+1) | Kramers | ratio | exact T(-1->0) | ratio to Kramers/2 | T(-1.5->1)/T(-1->1) | T(-0.5->1)/T(-1->1)")
for eps in [0.5, 0.25, 0.16, 0.125, 0.1, 0.08, 0.05, 0.04, 0.025]:
    Tf = mfpt_exact(-1.0, 1.0, eps); Th = mfpt_exact(-1.0, 0.0, eps); K = kramers(eps)
    Ta = mfpt_exact(-1.5, 1.0, eps); Tb = mfpt_exact(-0.5, 1.0, eps)
    print("  %.3f  %.6g  %.6g  %.4f  %.6g  %.4f  %.5f  %.5f" % (eps, Tf, K, Tf/K, Th, Th/(K/2), Ta/Tf, Tb/Tf))

print("(a') (ratio-1)/eps  -> first correction coefficient (conv A); Laplace prediction 3/4")
for eps in [0.05, 0.04, 0.025, 0.0125]:
    Tf = mfpt_exact(-1.0, 1.0, eps); K = kramers(eps)
    print("  eps=%.4f  (T/K - 1)/eps = %.4f" % (eps, (Tf/K-1)/eps))
sys.stdout.flush()

# (b) eigenvalue: L f = -U' f' + (eps/2) f'' ; reversible finite-volume discretisation, symmetrised, all in log form
def small_eigs(eps, Lbox=2.6, n=5201):
    x = np.linspace(-Lbox, Lbox, n); h = x[1]-x[0]
    Ux = U(x); Um = U(0.5*(x[1:]+x[:-1]))
    # (L f)_i = (eps/2)/(w_i h^2) [ wm_i (f_{i+1}-f_i) - wm_{i-1} (f_i-f_{i-1}) ],  w = exp(-2U/eps)
    off = (eps/2)/h**2 * np.exp(-(2/eps)*(Um - 0.5*(Ux[1:]+Ux[:-1])))
    r_up = (eps/2)/h**2 * np.exp(-(2/eps)*(Um - Ux[:-1]))     # rate i -> i+1
    r_dn = (eps/2)/h**2 * np.exp(-(2/eps)*(Um - Ux[1:]))      # rate i+1 -> i
    diag = np.zeros(n); diag[:-1] += r_up; diag[1:] += r_dn
    S = sps.diags([-off, diag, -off], [-1, 0, 1], format='csc')   # = -W^{1/2} L W^{-1/2} >= 0
    vals = spla.eigsh(S, k=3, sigma=-1e-3, which='LM', return_eigenvectors=False)
    return np.sort(vals)

print("(b) eps | lambda_1 (FD) | 2/T_exact(-1->1) | 2/Kramers | lambda_1*Kramers/2 | lambda_2")
for eps in [0.25, 0.16, 0.125, 0.1, 0.08, 0.05]:
    ev = small_eigs(eps)
    Tf = mfpt_exact(-1.0, 1.0, eps)
    print("  %.3f  %.6g  %.6g  %.6g  %.4f  %.4g   (lambda_0=%.1e)" % (eps, ev[1], 2/Tf, 2/kramers(eps), ev[1]*kramers(eps)/2, ev[2], ev[0]))
sys.stdout.flush()

# (c) 1D simulation
def simulate(eps, x0=-1.0, target=1.0, npaths=3000, dt=2e-3, seed=1, mid=None):
    rng = np.random.default_rng(seed)
    x = np.full(npaths, x0); t = np.zeros(npaths); alive = np.ones(npaths, dtype=bool)
    tmid = np.full(npaths, np.nan)
    s = np.sqrt(eps*dt); step = 0
    while alive.any():
        idx = np.nonzero(alive)[0]
        xi = x[idx]
        xi = xi - dU(xi)*dt + s*rng.standard_normal(idx.size)
        x[idx] = xi; step += 1
        if mid is not None:
            newmid = idx[(xi >= mid) & np.isnan(tmid[idx])]
            tmid[newmid] = step*dt
        done = idx[xi >= target]
        t[done] = step*dt; alive[done] = False
    return t, tmid

print("(c) eps | sim mean T(-1->+1) +- se | exact | Kramers | sim mean T(-1->0) +- se | exact | sim std/mean")
for eps, npth in [(0.25, 3000), (0.16, 3000), (0.125, 3000)]:
    t0 = time.time()
    t, tm = simulate(eps, npaths=npth, mid=0.0)
    Tf = mfpt_exact(-1.0, 1.0, eps); Th = mfpt_exact(-1.0, 0.0, eps)
    print("  %.3f  %.2f +- %.2f  %.2f  %.2f | %.2f +- %.2f  %.2f | cv=%.3f  [%.0fs]" % (
        eps, t.mean(), t.std(ddof=1)/np.sqrt(npth), Tf, kramers(eps),
        tm.mean(), tm.std(ddof=1)/np.sqrt(npth), Th, t.std(ddof=1)/t.mean(), time.time()-t0))
    sys.stdout.flush()

# (d) 2D: U(x,y) = x^4/4 - x^2/2 + (1+x^2) y^2/2 ; minima (+-1,0): Hess = diag(2,2); saddle (0,0): Hess = diag(-1,1)
# Eyring-Kramers (conv A): T ~ (2 pi/|lam-|) sqrt(|det H(z)|/det H(m)) exp(2 dU/eps) = (2 pi/1) sqrt(1/4) e^{1/(2 eps)} = pi e^{1/(2 eps)}
# (1D formula ignoring the transverse direction would give 2 pi/sqrt(2) = 4.443 instead of pi = 3.142)
def simulate2d(eps, npaths=2000, dt=2e-3, seed=7):
    rng = np.random.default_rng(seed)
    x = np.full(npaths, -1.0); y = np.zeros(npaths); t = np.zeros(npaths); alive = np.ones(npaths, dtype=bool)
    s = np.sqrt(eps*dt); step = 0
    while alive.any():
        idx = np.nonzero(alive)[0]
        xi = x[idx]; yi = y[idx]
        fx = -(xi**3 - xi + xi*yi**2); fy = -(1+xi**2)*yi
        xi = xi + fx*dt + s*rng.standard_normal(idx.size)
        yi = yi + fy*dt + s*rng.standard_normal(idx.size)
        x[idx] = xi; y[idx] = yi; step += 1
        done = idx[xi >= 1.0]
        t[done] = step*dt; alive[done] = False
    return t

print("(d) 2D eps | sim mean T +- se | pi e^{1/(2eps)} | ratio | (2pi/sqrt2) e^{1/(2eps)} [wrong 1D prefactor] | ratio")
for eps, npth in [(0.16, 2000), (0.125, 2000), (0.1, 2000)]:
    t0 = time.time()
    t = simulate2d(eps, npaths=npth)
    EK = np.pi*np.exp(0.5/eps); W1 = 2*np.pi/np.sqrt(2)*np.exp(0.5/eps)
    print("  %.3f  %.2f +- %.2f  %.2f  %.4f  %.2f  %.4f  [%.0fs]" % (eps, t.mean(), t.std(ddof=1)/np.sqrt(npth), EK, t.mean()/EK, W1, t.mean()/W1, time.time()-t0))
    sys.stdout.flush()
