# -*- coding: utf-8 -*-
"""Check of the algebra in the non-existence proof (Lotka-Volterra with environmental noise)
and of the non-existence for controllable unstable linear SDEs."""
import sympy as sp, numpy as np
x, y, al, be, ga, de, s1, s2 = sp.symbols("x y alpha beta gamma delta sigma1 sigma2", positive=True)
def L(f):
    return x*(al-be*y)*sp.diff(f, x)+y*(-ga+de*x)*sp.diff(f, y)+sp.Rational(1, 2)*(s1**2*x**2*sp.diff(f, x, 2)+s2**2*y**2*sp.diff(f, y, 2))
print("L log x =", sp.expand(L(sp.log(x))), "; L log y =", sp.expand(L(sp.log(y))))
Z = de*x+be*y
print("L Z =", sp.expand(L(Z)))
Ex, Ey = (ga+s2**2/2)/de, (al-s1**2/2)/be
print("E[LZ] under a stationary law =", sp.factor(sp.expand(al*de*Ex-be*ga*Ey)))

# unstable + controllable: occupation of a fixed ball tends to 0
A = np.array([[0., 1.], [-1., 0.]]); D = np.diag([0., 1.])   # marginal (undamped oscillator)
from scipy.linalg import expm
S = np.zeros((2, 2)); h = 0.01; E = expm(A*h); q = sum(expm(A*u)@D@expm(A*u).T for u in (np.arange(20)+.5)*h/20)*h/20
for n in range(1, 100001):
    S = E@S@E.T+q
    if n in (1000, 10000, 100000):
        print(" t=%6.0f  S eigenvalues" % (n*h), np.linalg.eigvalsh(S))
