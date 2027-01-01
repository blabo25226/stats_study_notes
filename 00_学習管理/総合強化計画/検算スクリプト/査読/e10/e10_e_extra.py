# -*- coding: utf-8 -*-
"""E10-E: remaining checks."""
import numpy as np
from scipy.integrate import solve_ivp, solve_bvp, quad
rng = np.random.default_rng(7)

# EM with drift -x^3: moments blow up for large h, fine for small h
for h in (.02, 1.0):
    z = np.zeros(20000)
    with np.errstate(all='ignore'):
        for _ in range(int(20/h)):
            z = z-z**3*h+np.sqrt(2*h)*rng.standard_normal(z.size)
        print('EM cubic h', h, 'non-finite fraction', np.mean(~np.isfinite(z)), 'E x^2 (finite)', np.mean(z[np.isfinite(z)]**2) if np.isfinite(z).any() else None)
Zq = quad(lambda x: np.exp(-x**4/4), -9, 9)[0]
print('exact E x^2', quad(lambda x: x*x*np.exp(-x**4/4), -9, 9)[0]/Zq)

# Hill coefficient of a two-site cooperative binding: max of d ln(th/(1-th))/d ln c
lc = np.linspace(-12, 12, 200001)
for om in (1, 10, 1e3, 1e6):
    c = np.exp(lc)
    th = (c+om*c*c)/(1+2*c+om*c*c)
    print('Hill slope max omega', om, np.max(np.gradient(np.log(th/(1-th)), lc)))
# two-site only-both-bound promoter output
    pb = om*c*c/(1+2*c+om*c*c)
    print('   P(both bound) log-slope max', np.max(np.gradient(np.log(pb/(1-pb)), lc)))

# boundary layer eps y''+y'+y=0, y(0)=0,y(1)=1: outer e^{1-x}, layer thickness eps
for ep in (.02, .01):
    r1, r2 = np.roots([ep, 1, 1])
    f = lambda x: (np.exp(r1*x)-np.exp(r2*x))/(np.exp(r1)-np.exp(r2))
    print('layer eps', ep, 'fast rate*eps', min(r1, r2)*ep, ' y(.5)', f(.5), 'outer', np.exp(.5))

# adiabatic invariant E/omega: omega 1->2 slowly
for Tt in (5., 200.):
    w = lambda t: 1.5+.5*np.tanh(8*(t/Tt-.5))
    s = solve_ivp(lambda t, y: [y[1], -w(t)**2*y[0]], [0, Tt], [1, 0], rtol=1e-10, atol=1e-12)
    E = lambda t, y: (y[1]**2+w(t)**2*y[0]**2)/2
    print('adiabatic T', Tt, 'J_end/J_0', E(Tt, s.y[:, -1])/w(Tt)/(E(0, s.y[:, 0])/w(0)), 'E ratio', E(Tt, s.y[:, -1])/E(0, s.y[:, 0]))

# 1D Ising ring N=10 brute force vs transfer matrix, h != 0
from itertools import product
N, b, h = 10, .8, .3
Z = sum(np.exp(b*(sum(s[i]*s[(i+1) % N] for i in range(N))+h*sum(s))) for s in product((-1, 1), repeat=N))
T = np.array([[np.exp(b*(1+h)), np.exp(-b)], [np.exp(-b), np.exp(b*(1-h))]])
print('Ising ring', Z, np.trace(np.linalg.matrix_power(T, N)))

# WKB/Bohr-Sommerfeld for harmonic oscillator, tunnelling exponent
print('BS: oint p dq for E=hbar w(n+1/2), n=3:', 2*quad(lambda x: np.sqrt(max(2*(3.5-x*x/2), 0)), -np.sqrt(7), np.sqrt(7))[0], 2*np.pi*3.5)
k_, kap, a = 1., 2., np.array([2., 3.])
Tr = 1/(1+((k_**2+kap**2)/(2*k_*kap))**2*np.sinh(kap*a)**2)
print('square barrier d ln T/da', np.log(Tr[1]/Tr[0]), 'expected -2kappa', -2*kap)

# general master-equation EP (index F1): nonneg and d S accounting for random rates
W = rng.random((4, 4))*(1-np.eye(4))       # W[n,m]: m->n
L = W-np.diag(W.sum(0))
w, v = np.linalg.eig(L)
p = np.real(v[:, np.argmin(abs(w))])
p /= p.sum()
F = W*p[None, :]
ep = .5*sum((F[n, m]-F[m, n])*np.log(F[n, m]/F[m, n]) for n in range(4) for m in range(4) if n != m)
print('EP random 4-state', ep, ' = sum F ln(F/F^T)', sum(F[n, m]*np.log(F[n, m]/F[m, n]) for n in range(4) for m in range(4) if n != m))
# identifiability remark: harmonic u, (l,U0)->(c l,c^2 U0) leaves U and gamma unchanged but changes eps
print('harmonic: eps changes by', 1/2**2, 'while U(x) is unchanged for c=2')
