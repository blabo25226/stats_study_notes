# -*- coding: utf-8 -*-
"""SPDE note: (i) covariance series (float fix), (ii) invariant measure of stochastic Allen-Cahn in d=1.

du = (u_xx + u - u^3) dt + dW on (0,pi), Dirichlet.  Claim: nu(du) ~ exp(-2 int V(u) dx) mu(du),
V(u) = u^4/4 - u^2/2, mu = N(0, (-2A)^{-1}) (= law of Brownian bridge / sqrt 2).
"""
import numpy as np

pi = np.pi
rng = np.random.default_rng(7)

print("=== (i) sum_k e_k(x) e_k(y) / (2 k^2) vs min(x,y)(pi-max(x,y))/(2 pi) ===")
k = np.arange(1, 2000001, dtype=float)
for (x, y) in [(0.7, 0.7), (0.7, 2.1), (pi / 2, pi / 2), (1.0, 3.0)]:
    s = np.sum((2 / pi) * np.sin(k * x) * np.sin(k * y) / (2.0 * k ** 2))
    g = min(x, y) * (pi - max(x, y)) / (2 * pi)
    print(f"x={x:.3f} y={y:.3f} sum={s:.6f} closed={g:.6f}")
print("trace: sum 1/(2k^2) =", np.sum(1 / (2.0 * k ** 2)), " pi^2/12 =", pi ** 2 / 12)

print("=== (ii) stochastic Allen-Cahn: SPDE long-time average vs Gibbs reweighting ===")
N = 32                      # Galerkin modes
Mg = 96                     # quadrature grid (midpoint rule)
xg = (np.arange(Mg) + 0.5) * pi / Mg
dxg = pi / Mg
kk = np.arange(1, N + 1, dtype=float)
lam = kk ** 2
E = np.sqrt(2 / pi) * np.sin(np.outer(kk, xg))      # N x Mg
emid = np.sqrt(2 / pi) * np.sin(kk * pi / 2)

def V(u):
    return u ** 4 / 4 - u ** 2 / 2

def f(u):
    return u - u ** 3

# --- Gibbs side: importance sampling from mu (truncated to N modes, same quadrature) ---
S = 400000
xs = rng.standard_normal((S, N)) / np.sqrt(2 * lam)
U = xs @ E
logw2 = -2.0 * np.sum(V(U), axis=1) * dxg       # claimed weight exp(-2 int V)
logw1 = -1.0 * np.sum(V(U), axis=1) * dxg       # wrong weight exp(-int V) for comparison
umid2 = (xs @ emid) ** 2
l2 = np.sum(U ** 2, axis=1) * dxg
def wmean(q, logw):
    w = np.exp(logw - logw.max())
    return np.sum(w * q) / np.sum(w), (np.sum(w) ** 2) / np.sum(w ** 2)
g_mid, ess = wmean(umid2, logw2)
g_l2, _ = wmean(l2, logw2)
b_mid, _ = wmean(umid2, logw1)
b_l2, _ = wmean(l2, logw1)
print(f"Gaussian reference mu:   E u(pi/2)^2={umid2.mean():.4f}  E||u||^2={l2.mean():.4f}")
print(f"Gibbs exp(-2 int V) mu:  E u(pi/2)^2={g_mid:.4f}  E||u||^2={g_l2:.4f}  (ESS={ess:.0f})")
print(f"wrong  exp(-1 int V) mu: E u(pi/2)^2={b_mid:.4f}  E||u||^2={b_l2:.4f}")

# --- dynamics side: spectral Galerkin + exponential Euler ---
for dt in [1e-2, 5e-3]:
    R = 1500
    a = np.exp(-lam * dt)
    phi = -np.expm1(-lam * dt) / lam
    s = np.sqrt(-np.expm1(-2 * lam * dt) / (2 * lam))
    x = rng.standard_normal((R, N)) / np.sqrt(2 * lam)
    nb, na = int(6.0 / dt), int(14.0 / dt)
    acc_mid = acc_l2 = 0.0
    cnt = 0
    blocks = []
    for n in range(nb + na):
        u = x @ E
        F = (f(u) @ E.T) * dxg
        x = a * x + phi * F + s * rng.standard_normal((R, N))
        if n >= nb and (n - nb) % 10 == 0:
            u = x @ E
            blocks.append(((x @ emid) ** 2).mean())
            acc_mid += ((x @ emid) ** 2).mean()
            acc_l2 += (np.sum(u ** 2, axis=1) * dxg).mean()
            cnt += 1
    blocks = np.array(blocks)
    # crude standard error from 14 time-blocks of length 1
    nbk = 14
    bm = blocks[: (len(blocks) // nbk) * nbk].reshape(nbk, -1).mean(axis=1)
    print(f"SPDE exp-Euler dt={dt}: E u(pi/2)^2={acc_mid/cnt:.4f} (block s.e. {bm.std(ddof=1)/np.sqrt(nbk):.4f})"
          f"  E||u||^2={acc_l2/cnt:.4f}")
