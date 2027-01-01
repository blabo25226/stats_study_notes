# -*- coding: utf-8 -*-
"""Check 1: Levy / jump formulas.
(a) normalising constant of the symmetric alpha-stable Levy measure (d=1), two formulas
(b) Cauchy noise + quartic potential: stationary density 1/(pi(1-x^2+x^4))
(c) bursty gene expression  dX = -gamma X dt + dJ  (rate k, Exp(mean b) jumps): Gamma(k/gamma, scale b)
"""
import numpy as np
import mpmath as mp
mp.mp.dps = 30
from scipy import stats

print("=== (a) c_{1,alpha}:  int (1-cos z) c |z|^{-1-alpha} dz = 1 ===")
for al in [0.5, 1.0, 1.5, 1.9]:
    a = mp.mpf(al)
    I1 = mp.quad(lambda z: 2 * mp.sin(z / 2) ** 2 * z ** (-1 - a), [0, 0.01, 0.1, 0.5, 1])
    I2 = 1 / a  # int_1^inf z^{-1-a} dz
    I3 = mp.quadosc(lambda z: mp.cos(z) * z ** (-1 - a), [1, mp.inf], omega=1)
    I = 2 * (I1 + I2 - I3)
    closed = mp.pi / (mp.gamma(1 + a) * mp.sin(mp.pi * a / 2))
    c1 = mp.gamma(1 + a) * mp.sin(mp.pi * a / 2) / mp.pi
    cd = 2 ** a * mp.gamma((1 + a) / 2) / (mp.sqrt(mp.pi) * abs(mp.gamma(-a / 2)))
    print("alpha=%.2f  integral=%.8f  closed=%.8f  c1=%.8f  c_{d=1}=%.8f  c1*integral=%.8f"
          % (al, I, closed, c1, cd, c1 * I))

print("=== (b) Cauchy + quartic: char. function ===")
p = lambda x: 1 / (mp.pi * (1 - x ** 2 + x ** 4))
print("normalisation:", mp.quad(p, [-mp.inf, -1, 0, 1, mp.inf]))
for k in [0.3, 1.0, 2.5]:
    num = 2 * mp.quadosc(lambda x: mp.cos(k * x) * p(x), [0, mp.inf], omega=k)
    th = mp.e ** (-k / 2) * (mp.cos(mp.sqrt(3) * k / 2) + mp.sin(mp.sqrt(3) * k / 2) / mp.sqrt(3))
    print("k=%.2f  numeric=%.8f  formula=%.8f" % (k, num, th))
# direct real-space check of stationarity: d/dx(x^3 p) - (-Delta)^{1/2} p = 0
# (-Delta)^{1/2} p(x) = (1/pi) PV int (p(x)-p(x+z))/z^2 dz
def fraclap_half(x):
    f = lambda z: (2 * p(x) - p(x + z) - p(x - z)) / z ** 2
    return mp.quad(f, [0, 0.5, 1, 5, mp.inf]) / mp.pi
for x in [0.0, 0.7, 1.5]:
    xx = mp.mpf(x)
    drift = mp.diff(lambda y: y ** 3 * p(y), xx)
    print("x=%.2f  d/dx(x^3 p)=%.8f  (-Delta)^{1/2}p=%.8f  residual=%.2e"
          % (x, drift, fraclap_half(xx), drift - fraclap_half(xx)))

print("=== (c) bursty gene expression: Gamma(k/gamma, b) ===")
rng = np.random.default_rng(1)
k, gam, b = 3.0, 1.0, 2.0
M = 4000  # independent cells
T = 15.0   # >> 1/gamma
x = np.zeros(M)
# exact simulation: number of bursts N~Poisson(kT), times uniform, sizes Exp(b); X_T = sum size*exp(-gam (T-t))
N = rng.poisson(k * T, size=M)
for i in range(M):
    t = rng.uniform(0, T, size=N[i])
    s = rng.exponential(b, size=N[i])
    x[i] = np.sum(s * np.exp(-gam * (T - t)))
print("mean: sim=%.4f  theory k b/gamma=%.4f" % (x.mean(), k * b / gam))
print("var : sim=%.4f  theory k b^2/gamma=%.4f" % (x.var(), k * b ** 2 / gam))
ks = stats.kstest(x, 'gamma', args=(k / gam, 0, b))
print("KS vs Gamma(shape=k/gamma, scale=b): stat=%.4f p=%.3f" % (ks.statistic, ks.pvalue))
