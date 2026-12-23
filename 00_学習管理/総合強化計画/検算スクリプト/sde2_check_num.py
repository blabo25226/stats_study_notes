# -*- coding: utf-8 -*-
"""Numerical checks for the note '特殊な確率微分方程式の体系2'."""
import numpy as np
from scipy import integrate, optimize, special

rng = np.random.default_rng(20261223)

# ---- (A) Dawson mean-field double well: dX = (X - X^3 - th (X - E X)) dt + sig dW
def mean_map(m, th, sig):
    xs = np.linspace(-6, 6, 20001)
    Ueff = xs**4/4 - xs**2/2 + th*xs**2/2 - th*m*xs
    w = np.exp(-2*(Ueff - Ueff.min())/sig**2)
    return np.trapz(xs*w, xs)/np.trapz(w, xs)

def slope0(sig, th=1.0):
    xs = np.linspace(-6, 6, 20001)
    Ueff = xs**4/4 - xs**2/2 + th*xs**2/2
    w = np.exp(-2*(Ueff - Ueff.min())/sig**2)
    var = np.trapz(xs**2*w, xs)/np.trapz(w, xs)
    return 2*th/sig**2*var

sig_c = optimize.brentq(lambda s: slope0(s) - 1, 0.3, 3.0)
print('A Dawson theta=1: sigma_c =', sig_c)
for sig in (0.7*sig_c, 1.3*sig_c):
    ms = np.linspace(0, 1.5, 3001)
    g = np.array([mean_map(m, 1.0, sig) - m for m in ms[::10]])
    signchg = np.sum(np.sign(g[1:-1]) != np.sign(g[2:]))
    print('  sigma = %.3f: sign changes of F(m)-m on (0,1.5] = %d, slope at 0 = %.3f' % (sig, signchg, slope0(sig)))

# ---- (A) Kuramoto self-consistency r = I1(K r / D) / I0(K r / D), K_c = 2D
Dn = 0.5
for K in (0.9, 1.1, 2.0):
    f = lambda r: special.iv(1, K*r/Dn)/special.iv(0, K*r/Dn) - r
    rs = np.linspace(1e-4, 1, 2000)
    vals = np.array([f(r) for r in rs])
    idx = np.where(np.sign(vals[:-1]) != np.sign(vals[1:]))[0]
    root = optimize.brentq(f, rs[idx[0]], rs[idx[0]+1]) if len(idx) else None
    print('A Kuramoto D=0.5, K=%.1f (K_c=1.0): nonzero root r =' % K, root)

# ---- (D) Kubo oscillator: dq = a p dt + s p o dW, dp = -a q dt - s q o dW ; H = (q^2+p^2)/2 conserved
a_, s_, Tend = 1.0, 1.0, 10.0
for h in (1e-2, 1e-3):
    n = int(Tend/h)
    dW = rng.normal(0, np.sqrt(h), size=(2000, n))
    q = np.ones(2000); p = np.zeros(2000)
    qm = np.ones(2000); pm = np.zeros(2000)
    for k in range(n):
        w = dW[:, k]
        q, p = q + (a_*p - s_**2*q/2)*h + s_*p*w, p + (-a_*q - s_**2*p/2)*h - s_*q*w
        al = (a_*h + s_*w)/2            # implicit midpoint = Cayley transform
        den = 1 + al**2
        qm, pm = ((1-al**2)*qm + 2*al*pm)/den, ((1-al**2)*pm - 2*al*qm)/den
    Hem = (q**2+p**2)/2; Hmp = (qm**2+pm**2)/2
    print('D Kubo h=%.0e: EM mean H=%.4f sd=%.4f (theory mean %.4f); midpoint max|H-0.5|=%.2e'
          % (h, Hem.mean(), Hem.std(), 0.5*np.exp(Tend*h*(a_**2+s_**4/4)), np.abs(Hmp-0.5).max()))

# ---- (E) Skorokhod reflection of BM: E[l_1] = sqrt(2/pi); reflected BM with drift -mu: stationary mean sig^2/(2 mu)
h = 1e-3; n = 1000; M = 20000
W = np.cumsum(rng.normal(0, np.sqrt(h), size=(M, n)), axis=1)
ell = np.maximum.accumulate(np.maximum(-W, 0), axis=1)
print('E Skorokhod: E[l_1] = %.4f (theory %.4f); E[(W+l)_1] = %.4f' % (ell[:, -1].mean(), np.sqrt(2/np.pi), (W[:, -1]+ell[:, -1]).mean()))
mu_, sg_ = 1.0, 1.0
Tlong = 20.0; n = int(Tlong/h); M = 4000
incr = -mu_*h + sg_*rng.normal(0, np.sqrt(h), size=(M, n))
Wd = np.cumsum(incr, axis=1)
Xr = Wd + np.maximum.accumulate(np.maximum(-Wd, 0), axis=1)
print('E reflected BM drift -1: mean at T=20: %.4f (theory %.4f, discretisation bias expected)' % (Xr[:, -1].mean(), sg_**2/(2*mu_)))

# ---- (G) regime switching dX = (s I - d X) dt + sigma dW
s_r, d_r, kon, koff, sgm = 4.0, 1.0, 0.3, 0.6, 0.5
h = 2e-3; n = int(60/h); M = 4000
X = np.zeros(M); I = (rng.random(M) < kon/(kon+koff)).astype(float)
for k in range(n):
    X += (s_r*I - d_r*X)*h + sgm*np.sqrt(h)*rng.normal(size=M)
    u = rng.random(M)
    flip = np.where(I > 0.5, u < koff*h, u < kon*h)
    I = np.where(flip, 1-I, I)
pi_on = kon/(kon+koff)
var_th = sgm**2/(2*d_r) + (s_r/d_r)**2*pi_on*(1-pi_on)*d_r/(d_r+kon+koff)
print('G switching: mean %.4f (theory %.4f), var %.4f (theory %.4f)' % (X.mean(), s_r*pi_on/d_r, X.var(), var_th))

# ---- (K) scalar Kalman-Bucy: dX = -a X dt + b dW, dY = c X dt + sqrt(r) dV
a_k, b_k, c_k, r_k = 1.0, 1.0, 2.0, 0.5
A = -a_k
P_inf = (A*r_k + np.sqrt(A**2*r_k**2 + b_k**2*c_k**2*r_k))/c_k**2
h = 1e-3; n = int(10/h); M = 5000
X = rng.normal(0, np.sqrt(b_k**2/(2*a_k)), size=M); mhat = np.zeros(M); P = b_k**2/(2*a_k)
for k in range(n):
    dY = c_k*X*h + np.sqrt(r_k*h)*rng.normal(size=M)
    X = X + A*X*h + b_k*np.sqrt(h)*rng.normal(size=M)
    mhat = mhat + A*mhat*h + P*c_k/r_k*(dY - c_k*mhat*h)
    P = P + (2*A*P + b_k**2 - c_k**2*P**2/r_k)*h
print('K Kalman-Bucy: empirical E(X-m)^2 = %.4f, Riccati P(T) = %.4f, P_inf formula = %.4f' % (((X-mhat)**2).mean(), P, P_inf))

# ---- (L) time reversal of OU: forward dX = -th X dt + sg dW, X_0 ~ N(0, v0)
th, sg, v0, TT = 1.0, 1.0, 4.0, 1.0
v = lambda t: v0*np.exp(-2*th*t) + sg**2/(2*th)*(1-np.exp(-2*th*t))
h = 1e-3; n = int(TT/h); M = 100000
Xb = rng.normal(0, np.sqrt(v(TT)), size=M)
for k in range(n):
    tau = k*h
    drift = th*Xb - sg**2*Xb/v(TT - tau)
    Xb = Xb + drift*h + sg*np.sqrt(h)*rng.normal(size=M)
print('L reverse OU: final variance %.4f (target v0 = %.4f); start variance %.4f' % (Xb.var(), v0, v(TT)))

# ---- (B) linear BSDE: Y_0 = E[xi Gamma_T + c int Gamma ds], xi = W_T ; closed form b T e^{aT} + c (e^{aT}-1)/a
a_b, b_b, c_b, Tb = 0.3, 0.7, 0.5, 1.0
h = 1e-3; n = int(Tb/h); M = 200000
Wt = np.zeros(M); G = np.ones(M); intG = np.zeros(M)
for k in range(n):
    dw = rng.normal(0, np.sqrt(h), size=M)
    intG += G*h
    G *= np.exp((a_b - b_b**2/2)*h + b_b*dw)
    Wt += dw
est = (Wt*G + c_b*intG)
print('B linear BSDE: MC Y_0 = %.4f +- %.4f, closed form %.4f' % (est.mean(), est.std()/np.sqrt(M), b_b*Tb*np.exp(a_b*Tb) + c_b*(np.exp(a_b*Tb)-1)/a_b))

# ---- (F) BM on S^2 via Ito SDE dX = (I - X X^T) dB - X dt : |X| = 1, E[X_3(t)] = exp(-t)
h = 1e-3; n = int(1.0/h); M = 20000
Xs = np.tile(np.array([0.0, 0.0, 1.0]), (M, 1))
for k in range(n):
    dB = rng.normal(0, np.sqrt(h), size=(M, 3))
    Xs = Xs + dB - Xs*np.sum(Xs*dB, axis=1, keepdims=True) - Xs*h
print('F sphere BM (no projection): mean |X| = %.4f, sd |X| = %.4f, E[X_3(1)] = %.4f (theory %.4f)'
      % (np.linalg.norm(Xs, axis=1).mean(), np.linalg.norm(Xs, axis=1).std(), Xs[:, 2].mean(), np.exp(-1.0)))

# ---- (M) resetting MFPT: D = 1, r = 1, x_r = 1 : T = (e^{1} - 1)/1
Dm, rm, xr = 1.0, 1.0, 1.0
h = 5e-4; M = 8000; nmax = int(40/h)
Xm = np.full(M, xr); alive = np.ones(M, bool); tau = np.full(M, np.nan)
for k in range(nmax):
    idx = np.where(alive)[0]
    if len(idx) == 0:
        break
    xn = Xm[idx] + np.sqrt(2*Dm*h)*rng.normal(size=len(idx))
    hit = xn <= 0
    tau[idx[hit]] = (k+1)*h
    alive[idx[hit]] = False
    reset = rng.random(len(idx)) < rm*h
    xn = np.where(reset, xr, xn)
    Xm[idx] = xn
print('M resetting MFPT: MC %.4f +- %.4f (theory %.4f; positive discretisation bias expected), unfinished = %d'
      % (np.nanmean(tau), np.nanstd(tau)/np.sqrt(M), (np.exp(np.sqrt(rm/Dm)*xr)-1)/rm, alive.sum()))
