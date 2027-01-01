import numpy as np
from math import erf, sqrt, pi, exp

rng = np.random.default_rng(20261223)

# ---- A. Kramers MFPT: dX = -U'(X) dt + sqrt(2 eps) dW, U = x^4/4 - x^2/2
U = lambda x: x ** 4 / 4 - x ** 2 / 2
def mfpt(eps, c, x0=-1.0, lo=-4.0, n=40001):
    z = np.linspace(lo, c, n)
    w = np.exp(-(U(z) - U(-1.0)) / eps)
    inner = np.concatenate([[0.0], np.cumsum((w[1:] + w[:-1]) / 2 * np.diff(z))])
    integrand = np.exp((U(z) - U(-1.0)) / eps) * inner / eps
    mask = z >= x0
    zz = z[mask]; ii = integrand[mask]
    return np.sum((ii[1:] + ii[:-1]) / 2 * np.diff(zz))
for eps in [0.05, 0.03, 0.02]:
    kr = 2 * pi / sqrt(2.0 * 1.0) * exp(0.25 / eps)   # U''(-1)=2, |U''(0)|=1, dU=1/4
    print('A eps=%.3f  T(c=1)/Kramers=%.4f  T(c=0)/Kramers=%.4f' % (eps, mfpt(eps, 1.0) / kr, mfpt(eps, 0.0) / kr))

# ---- B. Scharfetter-Gummel: discrete zero-flux state is exactly exp(-Phi) at nodes; positivity & mass
def B(zv):
    zv = np.asarray(zv, dtype=float)
    out = np.ones_like(zv)
    nz = np.abs(zv) > 1e-12
    out[nz] = zv[nz] / np.expm1(zv[nz])
    return out
xg = np.linspace(-3, 3, 61); hg = xg[1] - xg[0]
Phi = (xg ** 4 / 4 - xg ** 2 / 2) / 0.1          # rough grid, strong drift (cell Peclet > 2)
dPhi = np.diff(Phi)
pe = np.exp(-Phi)
J = (B(dPhi) * pe[:-1] - B(-dPhi) * pe[1:]) / hg
print('B max|J| at exact Boltzmann (SG):', np.max(np.abs(J)) / np.max(pe), ' max|dPhi|=', np.max(np.abs(dPhi)))
# central-difference flux at the same state (should NOT vanish)
bmid = -(dPhi / hg)
Jc = bmid * (pe[:-1] + pe[1:]) / 2 - (pe[1:] - pe[:-1]) / hg
print('B max|J| central:', np.max(np.abs(Jc)) / np.max(pe))
# explicit time stepping with SG from a delta: positivity and mass
p = np.zeros_like(xg); p[45] = 1.0 / hg
dt = 0.2 * hg ** 2 / (1.0 * max(1.0, np.max(B(-np.abs(dPhi)) + 0 * dPhi)) * np.max(B(-np.abs(dPhi))))
mn = 0.0
for _ in range(20000):
    Jf = (B(dPhi) * p[:-1] - B(-dPhi) * p[1:]) / hg
    dp = np.zeros_like(p); dp[:-1] -= Jf / hg; dp[1:] += Jf / hg
    p = p + dt * dp; mn = min(mn, p.min())
print('B explicit SG: dt=%.2e min p=%.3e mass=%.12f' % (dt, mn, p.sum() * hg))
# same with central flux
p = np.zeros_like(xg); p[45] = 1.0 / hg; mn = 0.0
for _ in range(20000):
    Jf = bmid * (p[:-1] + p[1:]) / 2 - (p[1:] - p[:-1]) / hg
    dp = np.zeros_like(p); dp[:-1] -= Jf / hg; dp[1:] += Jf / hg
    p = p + dt * dp; mn = min(mn, p.min())
    if not np.isfinite(p).all():
        break
print('B explicit central: min p=%.3e mass=%.6f' % (mn, p.sum() * hg))

# ---- C. strong / weak orders for GBM dX = mu X dt + s X dW
mu, s, T, M = 0.5, 1.0, 1.0, 200000
Nf = 2 ** 9
dWf = rng.normal(0, sqrt(T / Nf), size=(M, Nf))
XT = np.exp((mu - s ** 2 / 2) * T + s * dWf.sum(axis=1))
errs_em, errs_mil, werr, hs = [], [], [], []
for lev in [3, 4, 5, 6, 7]:
    N = 2 ** lev; h = T / N
    dW = dWf.reshape(M, N, Nf // N).sum(axis=2)
    Xe = np.ones(M); Xm = np.ones(M)
    for n in range(N):
        Xe = Xe + mu * Xe * h + s * Xe * dW[:, n]
        Xm = Xm + mu * Xm * h + s * Xm * dW[:, n] + 0.5 * s ** 2 * Xm * (dW[:, n] ** 2 - h)
    errs_em.append(np.mean(np.abs(Xe - XT))); errs_mil.append(np.mean(np.abs(Xm - XT)))
    werr.append(abs((1 + mu * h) ** N - exp(mu * T)))   # exact E of EM for GBM
    hs.append(h)
lh = np.log(hs)
print('C strong order EM   =', np.polyfit(lh, np.log(errs_em), 1)[0])
print('C strong order Mil  =', np.polyfit(lh, np.log(errs_mil), 1)[0])
print('C weak order EM (exact mean) =', np.polyfit(lh, np.log(werr), 1)[0])

# ---- D. Heun converges to Stratonovich: dX = s X dW (Ito mean 1, Strat mean exp(s^2 T/2))
s = 1.0; N = 200; h = T / N; M2 = 400000
X = np.ones(M2)
for n in range(N):
    dW = rng.normal(0, sqrt(h), M2)
    Xp = X + s * X * dW
    X = X + 0.5 * s * (X + Xp) * dW
se = X.std() / sqrt(M2)
print('D Heun mean = %.4f +- %.4f ; Strat exp(s^2T/2) = %.4f ; Ito = 1' % (X.mean(), 2 * se, exp(0.5)))

# ---- E. strict local martingale 1/|x+B_t| in 3D, |x|=1
M3 = 2000000
for t in [0.5, 1.0, 4.0]:
    Z = rng.normal(0, sqrt(t), size=(M3, 3)); Z[:, 0] += 1.0
    val = 1.0 / np.linalg.norm(Z, axis=1)
    print('E t=%.1f  MC E[1/|B|]=%.4f +- %.4f  erf formula=%.4f' % (t, val.mean(), 2 * val.std() / sqrt(M3), erf(1 / sqrt(2 * t))))

# ---- F. EM mean-square stability region on dX = lam X dt + mu X dW
lam, mu_ = -3.0, 2.0   # 2 lam + mu^2 = -2 < 0 : SDE is MS-stable
for h in [0.1, 0.25, 0.4]:
    print('F h=%.2f  EM MS factor (1+lam h)^2 + mu^2 h = %.3f' % (h, (1 + lam * h) ** 2 + mu_ ** 2 * h))
