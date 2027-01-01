# -*- coding: utf-8 -*-
"""E10-B: MFPT formula, Kramers ratios, lambda_1 of the double well, Lifson-Jackson."""
import numpy as np
from scipy import integrate, sparse
from scipy.sparse.linalg import eigsh

U = lambda x: x**4/4-x**2/2
kK = lambda T: np.sqrt(2.0)/(2*np.pi)*np.exp(-0.25/T)


def mfpt(c, T, n=400001):
    z = np.linspace(-5.0, c, n)
    inner = integrate.cumulative_simpson(np.exp(-(U(z)+0.25)/T), x=z, initial=0.0)
    m = z >= -1-1e-12
    return integrate.simpson(np.exp((U(z[m])+0.25)/T)*inner[m], x=z[m])/T


def mfpt_fd(c, T, n=40001):
    """independent: solve L tau = -1 as a birth-death chain (flux form), reflecting at -4."""
    z = np.linspace(-4.0, c, n)
    h = z[1]-z[0]
    mid = 0.5*(z[1:]+z[:-1])
    # up rate i->i+1 = D/h^2 exp(-(U(mid)-U(z_i))/T)
    up = T/h**2*np.exp(-(U(mid)-U(z[:-1]))/T)
    dn = T/h**2*np.exp(-(U(mid)-U(z[1:]))/T)
    # mean time from i to i+1: t_i = 1/up_i + dn_{i-1}/up_i t_{i-1}
    ti = np.zeros(n-1)
    prev = 0.0
    for i in range(n-1):
        prev = (1.0+(dn[i-1]*prev if i > 0 else 0.0))/up[i]
        ti[i] = prev
    i0 = int(round((-1+4)/h))
    return ti[i0:].sum()


def lam1(T, n=6001, Lx=3.2):
    """-L* symmetrised (detailed-balance finite volume); smallest nonzero eigenvalue."""
    z = np.linspace(-Lx, Lx, n)
    h = z[1]-z[0]
    mid = 0.5*(z[1:]+z[:-1])
    up = T/h**2*np.exp(-(U(mid)-U(z[:-1]))/T)
    dn = T/h**2*np.exp(-(U(mid)-U(z[1:]))/T)
    diag = np.zeros(n)
    diag[:-1] += up
    diag[1:] += dn
    # antisymmetric sector via half line with absorbing at 0 (z=0 is a grid point): lambda_1
    c = n//2
    d = diag[:c]
    off = -np.sqrt(up[:c-1]*dn[:c-1])
    A = sparse.diags([off, d, off], [-1, 0, 1], format='csc')
    w = eigsh(A, k=1, sigma=0, which='LM', return_eigenvectors=False)
    return w[0]


print('beta dU | T(-1->1)*k | (indep FD) | T(-1->0)*2k | lambda1/(2k)')
for bd in (2, 2.5, 4, 5, 8, 10, 15, 20, 30):
    T = 0.25/bd
    fd = mfpt_fd(1.0, T)*kK(T) if bd in (2, 4, 10) else float('nan')
    print(f'{bd:5} | {mfpt(1.0,T)*kK(T):.4f} | {fd:.4f} | {mfpt(0.0,T)*2*kK(T):.4f} | {lam1(T)/(2*kK(T)):.4f}')

print('Lifson-Jackson: D_eff/D = 1/(<e^{bU}><e^{-bU}>), U=cos x')
for A in (0.5, 1.5):
    s = np.linspace(0, 2*np.pi, 20001)
    f = 1/(integrate.simpson(np.exp(A*np.cos(s)), x=s)*integrate.simpson(np.exp(-A*np.cos(s)), x=s)/(4*np.pi**2))
    # independent: lattice walk with periodic rates, D_eff via MFPT over M periods from reflecting wall
    M = 60
    n = 400*M
    z = np.linspace(0, 2*np.pi*M, n+1)
    h = z[1]-z[0]
    mid = 0.5*(z[1:]+z[:-1])
    up = np.exp(-A*(np.cos(mid)-np.cos(z[:-1])))/h**2
    dn = np.exp(-A*(np.cos(mid)-np.cos(z[1:])))/h**2
    prev, tot = 0.0, 0.0
    for i in range(n):
        prev = (1+(dn[i-1]*prev if i else 0))/up[i]
        tot += prev
    print(f'A={A}: formula {f:.5f}, L^2/(2 tau) {z[-1]**2/2/tot:.5f}')
