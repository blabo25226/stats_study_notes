"""R3: GEE 表の K=10 を100万回で再計算、DL/HKSJ、Bayes 5回、HKSJ の正確性、表の MC 標準誤差。"""
import numpy as np
from scipy import stats
rng = np.random.default_rng(5151); m = 20; z = stats.norm.ppf(.975)
def gee(K, reps):
    k = K//2; tq = stats.t.ppf(.975, K-2); c = np.zeros(6); tot = 0
    for _ in range(reps):
        y = rng.binomial(m, rng.beta(5.7, 13.3, (2, 100000, k)))/m; ph = y.mean(2); V = (((y-ph[..., None])**2).sum(2)/(k*ph*(1-ph))**2).sum(0)
        L = np.log(ph/(1-ph)); d = abs(L[1]-L[0]); f = k/(k-1); c += [(d > q*np.sqrt(V*g)).sum() for g in (1, f, f*f) for q in (z, tq)]; tot += 100000
    return (c/tot).round(4)
for K in (6, 10, 20, 40): print(K, gee(K, 10 if K < 40 else 6))
print("MC標準誤差(4万回): p=.176", (.176*.824/4e4)**.5, "p=.05", (.05*.95/4e4)**.5)
R = 100000
for K in (3, 5, 10):
    s2 = np.exp(rng.normal(np.log(.05), .8, (R, K))); y = rng.normal(0, np.sqrt(.05+s2)); w = 1/s2; mu = (w*y).sum(1)/w.sum(1); Q = (w*(y-mu[:, None])**2).sum(1)
    tau = np.maximum(0, (Q-(K-1))/(w.sum(1)-(w**2).sum(1)/w.sum(1))); w = 1/(s2+tau[:, None]); M = (w*y).sum(1)/w.sum(1); v = 1/w.sum(1); q = (w*(y-M[:, None])**2).sum(1)/(K-1)
    w0 = 1/(s2+.05); M0 = (w0*y).sum(1)/w0.sum(1); q0 = (w0*(y-M0[:, None])**2).sum(1)/(K-1)
    print("meta", K, "DL", (abs(M) > z*np.sqrt(v)).mean(), "HKSJ", (abs(M) > stats.t.ppf(.975, K-1)*np.sqrt(v*q)).mean(), "重み既知HKSJ", (abs(M0) > stats.t.ppf(.975, K-1)*np.sqrt(q0/w0.sum(1))).mean())
Z = np.cumsum(rng.normal(size=(1000000, 5)), 1)/np.sqrt(np.arange(1, 6)); print("Bayes 5回 片側", (Z > z).any(1).mean())
