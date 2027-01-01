# -*- coding: utf-8 -*-
"""E10-D: Monte Carlo / ODE: Jarzynski, non-martingale remark, infimum law of S_tot, Wong-Zakai, EM bias, Fano."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
rng = np.random.default_rng(20261223)

# --- Jarzynski: k(t)=1+2t/tf, beta=gamma=1. E[W]=int (kdot/2) Var dt ; Var' = -2 k Var + 2


def EW(tf):
    s = solve_ivp(lambda t, y: [2-2*(1+2*t/tf)*y[0], y[0]/tf], [0, tf], [1., 0.], rtol=1e-10, atol=1e-12)
    return s.y[1, -1]


print('E[W] by tf:', {tf: round(EW(tf), 4) for tf in (.25, .5, 1., 2., 4.)}, ' dF', np.log(3)/2)
print('tf giving E[W]=0.707:', brentq(lambda tf: EW(tf)-.707, .05, 20))
n, N, tf = 1000, 200000, 1.0
h = tf/n
x = rng.standard_normal(N)
W = np.zeros(N)
Wh = None
for i in range(n):
    k0, k1 = 1+2*i*h, 1+2*(i+1)*h
    W += (k1-k0)*x*x/2
    a = np.exp(-k1*h)
    x = a*x+np.sqrt((1-a*a)/k1)*rng.standard_normal(N)
    if i == n//2-1:
        Wh = W.copy()
        xh = x.copy()
eW = np.exp(-W)
print('MC tf=1: E[e^-W]', eW.mean(), '+-', eW.std()/N**.5, ' 3^-1/2', 3**-.5, ' E[W]', W.mean())
Mh = np.exp(-Wh+.5*np.log(2))
Mf = np.exp(-W+.5*np.log(3))
print('M_half mean', Mh.mean(), ' M_full mean', Mf.mean())
for lo, hi in ((0, .3), (1.5, 9)):
    s = (abs(xh) > lo) & (abs(xh) < hi)
    print(f'  E[M_full | |x_half| in ({lo},{hi})] / E[M_half | same] =', Mf[s].mean()/Mh[s].mean())

# --- S_tot martingale & infimum: drifted BM on ring: S_tot = v X/D, X=v t+sqrt(2D)W  (stationary uniform)
N, h, n, v, D = 20000, .002, 5000, 1., .7
X = np.zeros(N)
inf = np.zeros(N)
for i in range(n):
    X += v*h+np.sqrt(2*D*h)*rng.standard_normal(N)
    np.minimum(inf, v*X/D, out=inf)
print('E[e^-S(T=10)] heavy-tailed; check P(inf<=-s) vs e^-s:', [(s, float((inf <= -s).mean()), round(np.exp(-s), 4)) for s in (.5, 1., 2.)])

# --- Wong-Zakai: dx/dt = -x + (1+.5 sin x) xi with OU noise, corr time tc ; compare E[X] with Strat vs Ito
N, T = 20000, 1.0
f = lambda z: 1+.5*np.sin(z)
fp = lambda z: .5*np.cos(z)


def sde(corr):
    h = .002
    z = np.full(N, .5)
    for _ in range(int(T/h)):
        z = z+(-z+corr*f(z)*fp(z))*h+f(z)*np.sqrt(h)*rng.standard_normal(N)
    return z.mean(), z.std()/N**.5


tc, h = .004, .0004
z = np.full(N, .5)
xi = rng.standard_normal(N)/np.sqrt(2*tc)
a = np.exp(-h/tc)
for _ in range(int(T/h)):
    xn = a*xi+np.sqrt((1-a*a)/(2*tc))*rng.standard_normal(N)
    k1 = -z+f(z)*xi
    zp = z+h*k1
    z = z+h/2*(k1-zp+f(zp)*xn)
    xi = xn
print('Wong-Zakai: coloured', z.mean(), '+-', z.std()/N**.5, ' Strat', sde(.5), ' Ito', sde(0.))

# --- EM bias
N, k, D, h = 100000, 1., 1., .5
z = np.zeros(N)
for _ in range(200):
    z = z-k*z*h+np.sqrt(2*D*h)*rng.standard_normal(N)
print('EM var h=.5', z.var(), ' formula', D/k/(1-k*h/2))

# --- rotating OU: entropy production from path: S = int J/(D p) o dX ; rate should be 2 w^2
N, h, n, om, D = 4000, .002, 2500, 1.3, .7
x = np.sqrt(D)*rng.standard_normal((2, N))
S = np.zeros(N)
for _ in range(n):
    dx = np.array([-x[0]-om*x[1], -x[1]+om*x[0]])*h+np.sqrt(2*D*h)*rng.standard_normal((2, N))
    xm = x+dx/2
    S += (om/D)*(-xm[1]*dx[0]+xm[0]*dx[1])
    x = x+dx
print('rot OU EP rate', S.mean()/(n*h), '+-', S.std()/N**.5/(n*h), ' 2w^2', 2*om**2)

# --- telegraph Fano by integrating the truncated master equation
kon, koff, s, d, K = .6, 1.5, 12., 1., 80
Q = np.zeros((2*K, 2*K))
for m in range(K):
    for g in (0, 1):
        i = 2*m+g
        tr = [(2*m+1-g, kon if g == 0 else koff)]
        if g and m+1 < K:
            tr.append((2*(m+1)+g, s))
        if m:
            tr.append((2*(m-1)+g, d*m))
        for j, r in tr:
            Q[i, j] += r
            Q[i, i] -= r
A = np.vstack([Q.T, np.ones(2*K)])
p = np.linalg.lstsq(A, np.r_[np.zeros(2*K), 1.], rcond=None)[0]
mm = np.repeat(np.arange(K), 2)
mu = p@mm
print('telegraph CME: mean', mu, s/d*kon/(kon+koff), ' Fano', (p@mm**2-mu**2)/mu, 1+s*koff/((kon+koff)*(kon+koff+d)))
