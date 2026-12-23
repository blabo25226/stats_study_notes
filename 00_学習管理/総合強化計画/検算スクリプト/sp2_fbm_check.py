# -*- coding: utf-8 -*-
"""Check 2: fractional Brownian motion.
(a) Gaussian-Markov criterion R(s,u)R(t,t)=R(s,t)R(t,u) fails for H != 1/2
(b) quadratic variation ~ n^{1-2H}, 1/H-variation -> E|Z|^{1/H} T
(c) left-point Riemann sums of int B dB: H=0.7 -> B_T^2/2 ; H=0.3 mean = (1 - n^{1-2H})/2
(d) fGn autocovariance asymptotics and sum over Z
(e) Laplace representation of the fractional kernel
"""
import numpy as np
from scipy import special, integrate

def R(s, t, H):
    return 0.5 * (s ** (2 * H) + t ** (2 * H) - abs(t - s) ** (2 * H))

print("=== (a) Markov criterion (s,t,u)=(1,2,3) ===")
for H in [0.3, 0.5, 0.7]:
    print("H=%.1f  R(1,3)R(2,2)-R(1,2)R(2,3) = %.6f" % (H, R(1, 3, H) * R(2, 2, H) - R(1, 2, H) * R(2, 3, H)))

rng = np.random.default_rng(0)
def fbm_paths(H, n, M, T=1.0):
    t = np.arange(1, n + 1) * T / n
    C = 0.5 * (t[:, None] ** (2 * H) + t[None, :] ** (2 * H) - np.abs(t[:, None] - t[None, :]) ** (2 * H))
    L = np.linalg.cholesky(C + 1e-13 * np.eye(n))
    B = rng.standard_normal((M, n)) @ L.T
    return np.hstack([np.zeros((M, 1)), B])

print("=== (b),(c) variations and Riemann sums (T=1) ===")
for H in [0.3, 0.7]:
    p = 1.0 / H
    cp = 2 ** (p / 2) * special.gamma((p + 1) / 2) / np.sqrt(np.pi)  # E|Z|^p
    for n in [64, 256, 1024]:
        B = fbm_paths(H, n, 2000)
        dB = np.diff(B, axis=1)
        qv = (dB ** 2).sum(axis=1)
        pv = (np.abs(dB) ** p).sum(axis=1)
        left = (B[:, :-1] * dB).sum(axis=1)
        err = np.abs(left - 0.5 * B[:, -1] ** 2)
        print("H=%.1f n=%4d  E[QV]=%.4f (n^{1-2H}=%.4f)  sd[QV]/E[QV]=%.3f  E[1/H-var]=%.4f (c_p=%.4f)  "
              "E[left sum]=%.4f (theory %.4f)  E|left - B_T^2/2|=%.4f"
              % (H, n, qv.mean(), n ** (1 - 2 * H), qv.std() / qv.mean(), pv.mean(), cp,
                 left.mean(), 0.5 * (1 - n ** (1 - 2 * H)), err.mean()))

print("=== (d) fGn autocovariance ===")
for H in [0.3, 0.7]:
    rho = lambda k: 0.5 * ((k + 1.0) ** (2 * H) - 2 * k ** (2 * H) + abs(k - 1.0) ** (2 * H))
    k = 1000.0
    print("H=%.1f  rho(1000)/(H(2H-1) 1000^{2H-2}) = %.6f" % (H, rho(k) / (H * (2 * H - 1) * k ** (2 * H - 2))))
    for N in [10, 1000, 100000]:
        s = 1 + 2 * sum(rho(float(j)) for j in range(1, N + 1))
        print("   sum_{|k|<=%d} rho(k) = %.6f   ((N+1)^{2H}-N^{2H} = %.6f)" % (N, s, (N + 1.0) ** (2 * H) - float(N) ** (2 * H)))

print("=== (e) Laplace representation of K(t)=t^{a-1}/Gamma(a), a=H+1/2<1 ===")
for a, t in [(0.6, 0.7), (0.9, 2.0)]:
    val, _ = integrate.quad(lambda x: np.exp(-x * t) * x ** (-a), 0, np.inf)
    lhs = val / (special.gamma(a) * special.gamma(1 - a))
    print("a=%.1f t=%.1f  integral repr=%.8f  t^{a-1}/Gamma(a)=%.8f" % (a, t, lhs, t ** (a - 1) / special.gamma(a)))

print("=== (f) Skorokhod-Ito formula sanity: E[B_t^2]=t^{2H} = H int_0^t 2 s^{2H-1} ds  (trivial) ===")
