# -*- coding: utf-8 -*-
"""設計書S7の査読用の検算（記号計算と、直した箇所の再確認）。実行: python -u s7_review_sym.py"""
import sys
import numpy as np, sympy as sp
from math import *
from mpmath import hyp1f1
from scipy import integrate
sys.stdout.reconfigure(encoding="utf-8")

print("[D21 peaks] characteristic-function inversion (1F1) instead of quantile mixture")
t = np.linspace(0, 24, 2401); dt = t[1] - t[0]
for kon, koff in ((.05, .1), (.3, .6), (3, 6)):
    cf = np.array([complex(hyp1f1(kon, kon + koff, 4j * u)) for u in t]) * np.exp(-t * t * .125 / 2)
    xs = np.linspace(-1, 5, 1201)
    W = np.ones_like(t); W[0] = W[-1] = .5
    d = np.array([(np.exp(-1j * t * x) * cf * W).real.sum() * dt / pi for x in xs])
    print("  ", (kon, koff), "peaks", [round(xs[i], 3) for i in range(1, 1200) if d[i] > d[i - 1] and d[i] > d[i + 1] and d[i] > 1e-3])

print("[weak form counterexample] dX = X dt + dL (Cauchy), f=sin: E|X_t cos X_t| truncated at M (diverges like log M)")
# X_t = X0 e^t + Cauchy(scale c=e^t-1); take t=1, X0=0
c = e - 1
for M in (1e1, 1e2, 1e3, 1e4):
    x = np.linspace(0, M, int(M * 40) + 1); y = x * np.abs(np.cos(x)) * c / (pi * (c * c + x * x)); print("   M=%g  %.3f" % (M, 2 * np.trapz(y, x)))

print("[gamma small jumps] sigma(eps)/eps for Levy measure a e^{-z}/z")
for a in (.25, 1, 4):
    ep = 1e-4; print("   a=%g ratio %.4f sqrt(a/2)=%.4f" % (a, sqrt(a * integrate.quad(lambda z: z * exp(-z), 0, ep)[0]) / ep, sqrt(a / 2)))

print("[symbolic]")
# GLE stationary density with 2 auxiliary variables and anharmonic U
Q, v, z1, z2, m, kT, g1, g2, c1, c2 = sp.symbols("q v z1 z2 m T g1 g2 c1 c2", positive=True)
U = Q ** 4 / 4 - Q ** 2 / 2
rho = sp.exp(-(U + m * v ** 2 / 2 + z1 ** 2 / 2 / c1 + z2 ** 2 / 2 / c2) / kT)
fp = -sp.diff(v * rho, Q) - sp.diff((-sp.diff(U, Q) + z1 + z2) / m * rho, v)
for z, g, c in ((z1, g1, c1), (z2, g2, c2)):
    fp += -sp.diff((-g * z - c * v) * rho, z) + g * c * kT * sp.diff(rho, z, 2)
print("   GLE FP residual:", sp.simplify(fp / rho))
# sticky: 1_{X=0}dt = dl/(2mu), pi = p0 delta0 + (1-p0) dx on [0,1], f'(1)=0, mu f'(0)=f''(0)/2
x, mu, A2, A3 = sp.symbols("x mu A2 A3", real=True)
A1 = A2 / mu                      # mu f'(0) = f''(0)/2 with f=A1 x + A2 x^2 + A3 x^3
f = A1 * x + A2 * x ** 2 + A3 * x ** 3
sol = sp.solve(sp.diff(f, x).subs(x, 1), A3)[0]; f = f.subs(A3, sol)
p0 = 1 / (1 + 2 * mu)
print("   sticky int Lf dpi:", sp.simplify(p0 * sp.diff(f, x, 2).subs(x, 0) / 2 + (1 - p0) * sp.integrate(sp.diff(f, x, 2) / 2, (x, 0, 1))))
# delay variance: K'(s)=-bK(tau-s), K'(0+)=-1/2 (sigma=1)
s, b, tau = sp.symbols("s b tau", positive=True)
K0 = (1 + sp.sin(b * tau)) / (2 * b * sp.cos(b * tau))
K = K0 * sp.cos(b * s) - sp.sin(b * s) / (2 * b)
print("   delay residual:", sp.simplify(sp.expand_trig(sp.diff(K, s) + b * K.subs(s, tau - s))), " K(tau)-1/(2b):", sp.simplify(sp.expand_trig(K.subs(s, tau) - 1 / (2 * b))))
# Kubo Ito EM, FBSDE, bracket of integrated observation
xx, yy = sp.symbols("x y"); S = sp.Function("S")(xx); B = sp.Function("B")(xx); H = sp.Function("H")(xx)
V1 = sp.Matrix([S, 0]); V0 = sp.Matrix([B - S * sp.diff(S, xx) / 2, H]); X = sp.Matrix([xx, yy])
br = lambda P, R: R.jacobian(X) * P - P.jacobian(X) * R
b1 = br(V1, V0); b2 = br(V1, b1)
print("   [V1,V0]_y =", b1[1], "; [V1,[V1,V0]]_y =", sp.simplify(b2[1]))
# rough-path drift direction: V1=d_x, V2=x d_y, [V1,V2]
w1 = sp.Matrix([1, 0]); w2 = sp.Matrix([0, xx]); print("   [V1,V2] =", br(w1, w2).T)
# reset expansion, Mertons fraction
g, al, r, sg, pi_ = sp.symbols("g a r s p", positive=True)
print("   Merton fraction:", sp.solve(sp.diff(r + pi_ * (al - r) - g * pi_ ** 2 * sg ** 2 / 2, pi_), pi_))
# two-state fast switching effective intensity by Poisson equation
kn, kf, S0 = sp.symbols("k_on k_off S", positive=True)
P1 = kn / (kn + kf); f1, f0 = S0 * (1 - P1), -S0 * P1
h1, h0 = sp.symbols("h1 h0")
so = sp.solve([kf * (h0 - h1) + f1, P1 * h1 + (1 - P1) * h0], [h1, h0])
print("   effective intensity:", sp.factor(2 * (P1 * f1 * so[h1] + (1 - P1) * f0 * so[h0])), " (target 2 S^2 pi(1-pi)/k)")
