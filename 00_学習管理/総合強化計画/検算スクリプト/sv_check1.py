import numpy as np
from math import log, sqrt, exp, pi, erf

def Phi(x):
    return 0.5 * (1 + erf(x / sqrt(2)))

# A. Schoenfeld required events (1:1 allocation)
for hr, zb in [(0.7, 1.2816), (0.75, 0.8416)]:
    d = 4 * (1.96 + zb) ** 2 / log(hr) ** 2
    print("Schoenfeld HR", hr, "zb", zb, "events", round(d, 1))

# B. Inverse Gaussian first passage: X_t = mu t + sigma W_t, barrier a>0
def ig_pdf(t, a, mu, s):
    return a / (s * np.sqrt(2 * pi * t ** 3)) * np.exp(-(a - mu * t) ** 2 / (2 * s * s * t))

def ig_cdf(t, a, mu, s):
    return Phi((mu * t - a) / (s * sqrt(t))) + exp(2 * mu * a / s ** 2) * Phi((-a - mu * t) / (s * sqrt(t)))

a, mu, s = 2.0, 0.8, 1.3
tt = np.linspace(1e-6, 60, 2_000_001)
f = ig_pdf(tt, a, mu, s)
F_num = np.concatenate([[0], np.cumsum((f[1:] + f[:-1]) / 2 * np.diff(tt))])
for t in [1.0, 3.0, 10.0]:
    i = np.searchsorted(tt, t)
    print("IG cdf t", t, "num", round(F_num[i], 6), "formula", round(ig_cdf(t, a, mu, s), 6))
i = np.searchsorted(tt, 40.0)
print("IG hazard at t=40", f[i] / (1 - F_num[i]), "limit mu^2/(2s^2)", mu ** 2 / (2 * s * s),
      "with -3/(2t) corr", mu ** 2 / (2 * s * s) + 1.5 / 40)
# hazard mode check: hazard at small/medium t
for t in [0.5, 1, 2, 4, 8]:
    i = np.searchsorted(tt, t)
    print("  hazard t", t, round(f[i] / (1 - F_num[i]), 4))
# defective case mu<0
mu2 = -0.5
print("defective P(T<inf)", exp(2 * mu2 * a / s ** 2), "cdf(1e6)", ig_cdf(1e6, a, mu2, s))

# C. OU first passage to 0: dX=-th X dt + sg dW, X0=x0
th, sg, x0 = 0.7, 1.1, 1.5
def ou_surv(t):
    sc = sg ** 2 * (np.exp(2 * th * t) - 1) / (2 * th)
    return 2 * Phi(x0 / sqrt(sc)) - 1
for t in [6.0, 8.0]:
    h = (log(ou_surv(t)) - log(ou_surv(t + 1e-4))) / 1e-4
    print("OU hazard t", t, h, "theta", th)
rng = np.random.default_rng(20261223)
n, dt, T = 200_000, 0.002, 2.0
x = np.full(n, x0); alive = np.ones(n, bool)
e = np.exp(-th * dt); sd = sg * sqrt((1 - e * e) / (2 * th))
for k in range(int(T / dt)):
    xn = x * e + sd * rng.standard_normal(n)
    # Brownian-bridge crossing correction (approx with local variance sg^2 dt)
    pc = np.where((x > 0) & (xn > 0), np.exp(-2 * x * xn / (sg ** 2 * dt)), 1.0)
    alive &= ~((xn <= 0) | (rng.random(n) < pc))
    x = xn
print("OU surv t=2 MC(bridge-corrected)", alive.mean(), "formula", ou_surv(2.0))

# D. quadratic hazard on OU: k(x)=c x^2/2, dX=(a0+a1 X)dt+sg dW ; Riccati vs MC
a0, a1, sg, c, m0, g0 = 0.3, -0.6, 0.9, 0.8, 1.0, 0.25
T, dt = 4.0, 0.001
m, g, logS = m0, g0, 0.0
for k in range(int(T / dt)):
    hz = 0.5 * c * (m * m + g)
    dm = a0 + a1 * m - c * g * m
    dg = 2 * a1 * g + sg ** 2 - c * g * g
    logS -= hz * dt; m += dm * dt; g += dg * dt
print("Riccati S(4)", exp(logS), "m", m, "gamma", g, "hazard", 0.5 * c * (m * m + g))
n, dt = 200_000, 0.004
x = m0 + sqrt(g0) * rng.standard_normal(n); H = np.zeros(n)
for k in range(int(T / dt)):
    xn = x + (a0 + a1 * x) * dt + sg * sqrt(dt) * rng.standard_normal(n)
    H += 0.25 * c * (x * x + xn * xn) * dt
    x = xn
w = np.exp(-H)
print("MC S(4)", w.mean(), "+-", w.std() / sqrt(n), "cond mean", (w * x).sum() / w.sum(),
      "cond var", (w * x * x).sum() / w.sum() - ((w * x).sum() / w.sum()) ** 2)
print("limit hazard a0=0 case: (sqrt(th^2+c sg^2)-th)/2 =", (sqrt(a1 ** 2 + c * sg ** 2) + a1) / 2)

# E. competing risks constants
l1, l2, t = 0.1, 0.2, 5.0
print("CIF1", l1 / (l1 + l2) * (1 - exp(-(l1 + l2) * t)), "1-exp(-L1)", 1 - exp(-l1 * t))

# F. frailty population HR limits (conditional HR r)
r, thv = 2.0, 1.0
for L in [0.1, 1, 10, 1000]:
    gam = r * (1 + thv * L) / (1 + thv * r * L)
    ig = r * sqrt(1 + 2 * thv * L) / sqrt(1 + 2 * thv * r * L)
    print("Lambda0", L, "gamma popHR", round(gam, 4), "IG popHR", round(ig, 4), "sqrt r", round(sqrt(r), 4))

# G. KM bias sign with constant extension after last obs (n small)
n, R, t0 = 8, 400_000, 1.5
Tm = rng.exponential(1.0, (R, n)); C = rng.exponential(1.0, (R, n))
Y = np.minimum(Tm, C); D = (Tm <= C)
o = np.argsort(Y, axis=1); Ys = np.take_along_axis(Y, o, 1); Ds = np.take_along_axis(D, o, 1)
atrisk = n - np.arange(n)
fac = np.where(Ds & (Ys <= t0), 1 - 1 / atrisk, 1.0)
km = fac.prod(axis=1)
print("E[KM(1.5)] const-ext", km.mean(), "+-", km.std() / sqrt(R), "S", exp(-t0))
last_cens_before = (~Ds[:, -1]) & (Ys[:, -1] <= t0)
km0 = np.where(last_cens_before, 0.0, km)
print("E[KM(1.5)] Efron(0 after last censored)", km0.mean(), "P(Y(t0)=0)", (Ys[:, -1] <= t0).mean(),
      "bound (1-S)P(Y=0)", (1 - exp(-t0)) * (Ys[:, -1] <= t0).mean())
