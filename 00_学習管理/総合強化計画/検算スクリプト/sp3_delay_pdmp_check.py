# -*- coding: utf-8 -*-
"""Check 3: delay SDE, PDMP, time change.
(a) dX = -b X_{t-tau} dt + sigma dW : stationary variance sigma^2 (1+sin(b tau)) / (2 b cos(b tau)),
    K(tau) = sigma^2/(2b); small-delay approximation sigma^2/(2b(1-b tau))
(b) characteristic roots lambda + b exp(-lambda tau) = 0 via Lambert W; boundary b tau = pi/2
(c) telegraph PDMP: stationary Beta(kon/d, koff/d) for y = x d/s
(d) inverse stable subordinator: E[E_t] = t^beta/Gamma(1+beta)  (Monte Carlo via E_t =d (t/S_1)^beta)
"""
import numpy as np
from scipy import special

rng = np.random.default_rng(2)

print("=== (a) delay OU ===")
b, sig = 1.0, 1.0
dt = 0.005
M = 4000
for tau in [0.25, 0.5, 1.0, 1.2]:
    lag = int(round(tau / dt))
    Tburn, Tsamp = 150.0, 50.0
    nb, ns = int(Tburn / dt), int(Tsamp / dt)
    buf = np.zeros((lag + 1, M))  # ring buffer, buf[idx] = X at current time, buf[(idx+1)%(lag+1)] = X at t - tau
    idx = 0
    acc0 = 0.0; acct = 0.0; cnt = 0
    for step in range(nb + ns):
        xnow = buf[idx]
        xdel = buf[(idx + 1) % (lag + 1)]
        xnew = xnow - b * xdel * dt + sig * np.sqrt(dt) * rng.standard_normal(M)
        idx = (idx + 1) % (lag + 1)
        buf[idx] = xnew
        if step >= nb and step % 200 == 0:
            xd = buf[(idx + 1) % (lag + 1)]
            acc0 += np.mean(xnew ** 2); acct += np.mean(xnew * xd); cnt += 1
    exact = sig ** 2 * (1 + np.sin(b * tau)) / (2 * b * np.cos(b * tau))
    small = sig ** 2 / (2 * b * (1 - b * tau)) if b * tau < 1 else float('inf')
    print("tau=%.2f  Var sim=%.4f  exact=%.4f  small-delay=%.4f  |  K(tau) sim=%.4f  theory=%.4f"
          % (tau, acc0 / cnt, exact, small, acct / cnt, sig ** 2 / (2 * b)))

print("=== (b) characteristic roots (principal branch, b=1) ===")
for tau in [0.2, 1 / np.e, 1.0, np.pi / 2, 1.7]:
    lam = special.lambertw(-b * tau, 0) / tau
    print("tau=%.4f  lambda_0 = %.5f %+.5fi" % (tau, lam.real, lam.imag))

print("=== (c) telegraph PDMP -> Beta ===")
kon, koff, d, s = 0.6, 1.7, 1.0, 1.0
Mc, T = 20000, 40.0
y = np.zeros(Mc)
for i in range(Mc):
    t = 0.0; x = 0.0; on = rng.random() < kon / (kon + koff)
    while True:
        rate = koff if on else kon
        w = rng.exponential(1 / rate)
        h = min(w, T - t)
        target = s / d if on else 0.0
        x = target + (x - target) * np.exp(-d * h)
        t += h
        if t >= T:
            break
        on = not on
    y[i] = x * d / s
a_, b_ = kon / d, koff / d
print("mean: sim=%.4f  Beta=%.4f" % (y.mean(), a_ / (a_ + b_)))
print("var : sim=%.4f  Beta=%.4f" % (y.var(), a_ * b_ / ((a_ + b_) ** 2 * (a_ + b_ + 1))))
from scipy import stats
ks = stats.kstest(y, 'beta', args=(a_, b_))
print("KS vs Beta(kon/d, koff/d): stat=%.4f p=%.3f" % (ks.statistic, ks.pvalue))

print("=== (d) inverse stable subordinator mean ===")
# S_1 positive beta-stable with E exp(-u S_1) = exp(-u^beta): Kanter / Chambers-Mallows-Stuck representation
def pos_stable(beta, size):
    U = rng.uniform(0, np.pi, size)
    E = rng.exponential(1.0, size)
    return (np.sin(beta * U) / np.sin(U) ** (1 / beta)) * (np.sin((1 - beta) * U) / E) ** ((1 - beta) / beta)
for beta in [0.5, 0.8]:
    S = pos_stable(beta, 2_000_000)
    # sanity: Laplace transform at u=1
    print("beta=%.1f  E exp(-S_1)=%.5f (theory %.5f)" % (beta, np.exp(-S).mean(), np.exp(-1.0)))
    for t in [0.5, 2.0]:
        Et = (t / S) ** beta   # E_t =d (t/S_1)^beta by self-similarity
        print("   t=%.1f  E[E_t] sim=%.4f  t^beta/Gamma(1+beta)=%.4f" % (t, Et.mean(), t ** beta / special.gamma(1 + beta)))
