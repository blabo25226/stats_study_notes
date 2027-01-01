# -*- coding: utf-8 -*-
# Monte Carlo checks for the SDE catalogue.
import sys, traceback
import numpy as np
from scipy import stats, integrate

rng = np.random.default_rng(20261223)

def hdr(s):
    print("\n== " + s, flush=True)

def run(f):
    try:
        f()
    except Exception:
        print("FAILED:", f.__name__)
        traceback.print_exc(file=sys.stdout)

def c_logistic():
    hdr("A. stochastic logistic (sigma X dW): explicit solution and stationary gamma")
    r, K, sig, x0 = 1.0, 10.0, 0.5, 2.0
    # pathwise: explicit formula vs Milstein on the same Brownian path
    dt, n = 1e-4, 50000
    for rep in range(3):
        dW = rng.normal(0, np.sqrt(dt), n)
        W = np.concatenate([[0], np.cumsum(dW)])
        tt = np.arange(n+1)*dt
        Phi = np.exp((r-sig**2/2)*tt+sig*W)
        I = np.concatenate([[0], np.cumsum((Phi[1:]+Phi[:-1])/2*dt)])
        Xex = x0*Phi/(1+(r*x0/K)*I)
        X = x0
        for i in range(n):
            X = X+r*X*(1-X/K)*dt+sig*X*dW[i]+0.5*sig**2*X*(dW[i]**2-dt)
        print("  path %d: explicit X_T=%.6f  Milstein X_T=%.6f" % (rep, Xex[-1], X))
    # stationary law via log-EM
    N, T, dt = 40000, 40.0, 2e-3
    Y = np.full(N, np.log(x0))
    for _ in range(int(T/dt)):
        Y += (r*(1-np.exp(Y)/K)-sig**2/2)*dt+sig*np.sqrt(dt)*rng.normal(size=N)
    X = np.exp(Y)
    shape, rate = 2*r/sig**2-1, 2*r/(sig**2*K)
    print("  sim mean/var: %.4f %.4f   gamma mean/var: %.4f %.4f   K(1-s^2/2r)=%.4f"
          % (X.mean(), X.var(), shape/rate, shape/rate**2, K*(1-sig**2/(2*r))))
    print("  KS vs Gamma(shape=%.2f, rate=%.3f): stat=%.4f" % (shape, rate, stats.kstest(X, 'gamma', args=(shape, 0, 1/rate)).statistic))
    # extinction regime 2r < sigma^2
    r2, sig2 = 0.3, 1.0
    Y = np.full(N, np.log(x0))
    for _ in range(int(60.0/dt)):
        Y += (r2*(1-np.exp(Y)/K)-sig2**2/2)*dt+sig2*np.sqrt(dt)*rng.normal(size=N)
    print("  2r<sigma^2 (r=0.3,sigma=1): median X_60=%.3e, P(X_60>0.01)=%.4f" % (np.median(np.exp(Y)), (np.exp(Y) > 0.01).mean()))

def c_cir():
    hdr("B. CIR: full-truncation Euler vs noncentral chi-square")
    for (ka, the, si) in [(1.0, 1.0, 1.0), (1.0, 0.2, 1.0)]:
        x0, T, dt, N = 0.3, 0.7, 5e-4, 200000
        X = np.full(N, x0)
        for _ in range(int(round(T/dt))):
            Xp = np.maximum(X, 0)
            X = X+ka*(the-Xp)*dt+si*np.sqrt(Xp*dt)*rng.normal(size=N)
        X = np.maximum(X, 0)
        c = si**2*(1-np.exp(-ka*T))/(4*ka); d = 4*ka*the/si**2; lam = x0*np.exp(-ka*T)/c
        print("  2kt/s^2=%.2f  sim mean/var: %.5f %.5f  exact: %.5f %.5f  KS=%.4f"
              % (2*ka*the/si**2, X.mean(), X.var(), c*(d+lam), c*c*2*(d+2*lam),
                 stats.kstest(X/c, 'ncx2', args=(d, lam)).statistic))

def c_wf():
    hdr("C. discrete Wright-Fisher chain vs diffusion formulas (time unit = M generations)")
    M = 400
    th1, th2, al = 0.6, 1.4, 1.0
    u, v, s = th2/(2*M), th1/(2*M), al/M
    N = 20000
    X = np.full(N, 0.3)
    for _ in range(12*M):
        p = X*(1+s)/(1+s*X)
        p = p*(1-u)+(1-p)*v
        X = rng.binomial(M, p)/M
    dens = lambda z: z**(th1-1)*(1-z)**(th2-1)*np.exp(2*al*z)
    Z = integrate.quad(dens, 0, 1)[0]
    m1 = integrate.quad(lambda z: z*dens(z), 0, 1)[0]/Z
    m2 = integrate.quad(lambda z: z*z*dens(z), 0, 1)[0]/Z
    p01 = integrate.quad(dens, 0, 0.1)[0]/Z
    print("  mutation+selection: sim mean/var/P(X<=0.1): %.4f %.4f %.4f   Wright density: %.4f %.4f %.4f"
          % (X.mean(), X.var(), (X <= 0.1).mean(), m1, m2-m1**2, p01))
    # neutral with mutation: Beta(th1, th2)
    X = np.full(N, 0.3)
    for _ in range(12*M):
        p = X*(1-u)+(1-X)*v
        X = rng.binomial(M, p)/M
    print("  neutral+mutation: sim mean/var: %.4f %.4f   Beta: %.4f %.4f"
          % (X.mean(), X.var(), th1/(th1+th2), th1*th2/((th1+th2)**2*(th1+th2+1))))
    # fixation with selection only
    for x0 in [0.1, 0.3]:
        X = np.full(N, x0)
        tabs = np.zeros(N)
        gen = 0
        while True:
            act = (X > 0) & (X < 1)
            if not act.any() or gen > 60*M:
                break
            p = X[act]*(1+s)/(1+s*X[act])
            X[act] = rng.binomial(M, p)/M
            gen += 1
            tabs[act] = gen
        kim = (1-np.exp(-2*al*x0))/(1-np.exp(-2*al))
        print("  selection only x0=%.1f: fixation freq %.4f  Kimura %.4f" % (x0, (X == 1).mean(), kim))
    # neutral absorption time
    x0 = 0.3
    X = np.full(N, x0); tabs = np.zeros(N); gen = 0
    while True:
        act = (X > 0) & (X < 1)
        if not act.any() or gen > 60*M:
            break
        X[act] = rng.binomial(M, X[act])/M
        gen += 1
        tabs[act] = gen
    print("  neutral: mean absorption time /M = %.4f   formula -2[x ln x+(1-x)ln(1-x)] = %.4f ; fixation freq %.4f (x0=%.1f)"
          % (tabs.mean()/M, -2*(x0*np.log(x0)+(1-x0)*np.log(1-x0)), (X == 1).mean(), x0))

def c_ou_fpt():
    hdr("D. OU first passage to the mean: closed form vs simulation (exact transitions, discrete monitoring)")
    ka, si, x0 = 1.0, 1.0, 1.0
    dt, N = 5e-4, 20000
    e = np.exp(-ka*dt); sd = np.sqrt(si**2*(1-e*e)/(2*ka))
    X = np.full(N, x0); hit = np.full(N, np.inf)
    nsteps = int(2.0/dt)
    for i in range(nsteps):
        act = np.isinf(hit)
        X[act] = X[act]*e+sd*rng.normal(size=act.sum())
        newhit = act & (X <= 0)
        hit[newhit] = (i+1)*dt
    c = x0*np.sqrt(2*ka)/si
    for tt in [0.25, 0.5, 1.0, 2.0]:
        print("  P(tau<=%.2f): sim %.4f   formula %.4f" % (tt, (hit <= tt).mean(), 2*(1-stats.norm.cdf(c/np.sqrt(np.exp(2*ka*tt)-1)))))

def c_demog():
    hdr("E. demographic logistic (sigma sqrt X dW): extinction time (r=1,K=2,sigma=1)")
    r, K, sig = 1.0, 2.0, 1.0
    dt, N = 1e-3, 4000
    for x0 in [0.5, 2.0]:
        X = np.full(N, x0); tau = np.full(N, np.nan); tnow = 0.0
        act = np.ones(N, bool)
        while act.any() and tnow < 3000:
            Xa = X[act]
            Xa = Xa+r*Xa*(1-Xa/K)*dt+sig*np.sqrt(Xa*dt)*rng.normal(size=Xa.size)
            tnow += dt
            dead = Xa <= 0
            idx = np.where(act)[0]
            X[idx] = np.maximum(Xa, 0)
            tau[idx[dead]] = tnow
            act[idx[dead]] = False
        print("  x0=%.1f: extinct fraction %.4f, mean extinction time %.4f (se %.4f)"
              % (x0, np.isfinite(tau).mean(), np.nanmean(tau), np.nanstd(tau)/np.sqrt(np.isfinite(tau).sum())))

def c_gbm_osc():
    hdr("F. GBM (0<mu<sigma^2/2) and undamped oscillator energy")
    mu, sig, T, N = 0.1, 1.0, 40.0, 400000
    W = rng.normal(0, np.sqrt(T), N)
    X = np.exp((mu-sig**2/2)*T+sig*W)
    print("  GBM mu=0.1,sigma=1,T=40: exact mean e^{mu T}=%.3f, sample mean=%.3f, median=%.3e, P(X_T<1e-3)=%.4f"
          % (np.exp(mu*T), X.mean(), np.median(X), (X < 1e-3).mean()))
    # undamped oscillator with additive noise, exact one-step linear update via symplectic Euler vs EM
    w, s, dt, n, Np = 2.0, 0.7, 1e-2, 2000, 20000
    x = np.ones(Np); v = np.zeros(Np); xe = np.ones(Np); ve = np.zeros(Np)
    for _ in range(n):
        dW = np.sqrt(dt)*rng.normal(size=Np)
        v = v-w*w*x*dt+s*dW; x = x+v*dt          # symplectic Euler
        xe, ve = xe+ve*dt, ve-w*w*xe*dt+s*dW     # explicit EM
    E0 = 0.5*w*w
    Tt = n*dt
    print("  oscillator T=%.0f: E[H] theory %.4f ; symplectic Euler %.4f ; EM %.4f ; EM prediction (1+w^2dt^2)^n E0 + ... = %.4f"
          % (Tt, E0+s*s*Tt/2, (0.5*(v*v+w*w*x*x)).mean(), (0.5*(ve*ve+w*w*xe*xe)).mean(),
             E0*(1+w*w*dt*dt)**n+s*s*dt/2*((1+w*w*dt*dt)**n-1)/(w*w*dt*dt)))

for f in [c_logistic, c_cir, c_wf, c_ou_fpt, c_demog, c_gbm_osc]:
    run(f)
