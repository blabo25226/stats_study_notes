# -*- coding: utf-8 -*-
"""E10-C: numbers, KK, pendulum, WKB, spectra, Green functions, van der Pol, FKPP, time budget."""
import numpy as np
from scipy import integrate, special, linalg
from scipy.integrate import quad, solve_ivp

kB, e, NA, eps0, hbar = 1.380649e-23, 1.602176634e-19, 6.02214076e23, 8.8541878128e-12, 1.0546e-34
T = 298.15
kT = kB*T
eta = 1e-3
print('kT', kT, 'J', kT/e*1e3, 'meV', ' RT kJ/mol', kT*NA/1e3)
print('Debye 0.1M nm', np.sqrt(78.4*eps0*kT/(2*0.1*1e3*NA*e**2))*1e9)
R = 1e-6
gam = 6*np.pi*eta*R
m = 4/3*np.pi*R**3*1e3
print('m/gamma', m/gam, ' coast', 30e-6*m/gam, ' Re', 1e3*30e-6*1e-6/1e-3)
print('D(1um)', kT/gam*1e12, ' D(2.5nm)', kT/(6*np.pi*eta*2.5e-9)*1e12, ' sqrt(2D 1s), diam 1um', np.sqrt(2*kT/(6*np.pi*eta*0.5e-6))*1e6)
print('L^2/2D: ', 1/(20), 's ;', 1e12/20/3.15576e7, 'yr')
print('rel fluct', np.sqrt(2/300), np.sqrt(2/(3*6e23)), ' CV', 10**-.5, 1000**-.5)
print('2D Ising Tc', 2/np.log(1+np.sqrt(2)))

# KK
k, mm, g = 1., 1., .5
c1 = lambda w: (k-mm*w*w)/((k-mm*w*w)**2+g*g*w*w)
c2 = lambda w: g*w/((k-mm*w*w)**2+g*g*w*w)


def pv(f, w0, L=4000.):
    h = lambda u: (f(w0+u)-f(w0-u))/u
    return quad(h, 1e-9, 5, limit=500)[0]+quad(h, 5, L, limit=500)[0]


print('KK1', c1(.7), pv(c2, .7)/np.pi, ' KK2', c2(.7), -pv(c1, .7)/np.pi)
# absorbed power by ODE, F=1.3, w=.8
F, w = 1.3, .8
Tm = 2*np.pi/w
s = solve_ivp(lambda t, y: [y[1], (F*np.cos(w*t)-g*y[1]-k*y[0])/mm], [0, 60*Tm], [0, 0], rtol=1e-10, atol=1e-12, dense_output=True)
tt = np.linspace(50*Tm, 60*Tm, 40001)
yy = s.sol(tt)
print('power input', integrate.simpson(F*np.cos(w*tt)*yy[1], x=tt)/(10*Tm), ' dissip', integrate.simpson(g*yy[1]**2, x=tt)/(10*Tm), ' formula', F*F*w*c2(w)/2)
# pendulum period
th0 = 2.0
s = solve_ivp(lambda t, y: [y[1], -np.sin(y[0])], [0, 20], [th0, 0], rtol=1e-11, atol=1e-12, events=lambda t, y: y[1])
print('pendulum', s.t_events[0][2]-s.t_events[0][0], 4*special.ellipk(np.sin(th0/2)**2))
# quartic period ~ sqrt(m/c)/A
per = lambda A, c, mq: 4*np.sqrt(mq/2)*quad(lambda u: 1/np.sqrt(c*A**4*(1-u**4))*A, 0, 1)[0]
print('quartic T*A/sqrt(m/c)', [per(A, c, q)*A/np.sqrt(q/c) for A, c, q in ((1, 1, 1), (2, 1, 1), (3, 2, 5))])
# van der Pol amplitude
s = solve_ivp(lambda t, y: [y[1], .05*(1-y[0]**2)*y[1]-y[0]], [0, 400], [.5, 0], rtol=1e-9, atol=1e-10, dense_output=True)
tt = np.linspace(0, 400, 40001)
A = 2/np.sqrt(1+(4/.25-1)*np.exp(-.05*tt))
yy = s.sol(tt)
print('vdP amp error vs averaged eq', np.max(np.abs(np.hypot(*yy)-A)), ' final', np.hypot(*yy)[-1])
# OU spectrum
kap, D = 1.3, .7
for W in (0., 1.1):
    print('OU S', 2*quad(lambda t: D/kap*np.exp(-kap*t)*np.cos(W*t), 0, 60, limit=400)[0], 2*D/(W*W+kap*kap))
# inverse Gaussian for drifted BM: density vs invgauss(mean a/mu, shape a^2/s^2)
a, mu, sg = 1.7, .6, 1.1
f = lambda t: a/(sg*np.sqrt(2*np.pi*t**3))*np.exp(-(a-mu*t)**2/(2*sg*sg*t))
M, lam = a/mu, a*a/sg**2
ig = lambda t: np.sqrt(lam/(2*np.pi*t**3))*np.exp(-lam*(t-M)**2/(2*M*M*t))
print('IG', f(.9), ig(.9), 'mean', quad(lambda t: t*f(t), 0, np.inf)[0], M)
# resolvent expansion & MFPT = int G_D : -D u''=1 on (0,1)
xx = .3
ex = xx*(1-xx)/(2*D)
print('MFPT from eigen expansion', sum(2*np.sin(n*np.pi*xx)*(1-np.cos(n*np.pi))/(n*np.pi)/(D*n*n*np.pi**2) for n in range(1, 4000)), ex)
# asymmetric drift: G of L vs L* transposed
n = 200
h = 1/(n+1)
b = 2.0
L = (np.diag(np.full(n, -2*D/h**2))+np.diag(np.full(n-1, D/h**2+b/2/h), 1)+np.diag(np.full(n-1, D/h**2-b/2/h), -1))
Gd = np.linalg.inv(-L)/h
print('G(x,y) vs G(y,x) with drift', Gd[50, 120], Gd[120, 50], ' L* inverse', (np.linalg.inv(-L.T)/h)[120, 50])
# FKPP critical length: D=1,r=1 -> l=pi
for l in (3.0, 3.3):
    n = 400
    h = l/(n+1)
    A_ = np.diag(np.full(n, -2/h**2+1))+np.diag(np.full(n-1, 1/h**2), 1)+np.diag(np.full(n-1, 1/h**2), -1)
    print('KPP l', l, 'growth', np.linalg.eigvalsh(A_)[-1])
# telegraph dispersion long wave: s=-D q^2, D=c^2 tau
c, ta, q = 1.5, .4, .01
print('telegraph', (-1/ta+np.sqrt(1/ta**2-4*c*c*q*q))/2, -c*c*ta*q*q)
# broken DB but real distinct eigenvalues (counterexample)
W = lambda kp, km, r: None
Q = np.array([[0, 1.0, .2], [.3, 0, 2.0], [.5, .1, 0]])
Q = Q-np.diag(Q.sum(1))
print('cycle products', Q[0, 1]*Q[1, 2]*Q[2, 0], Q[0, 2]*Q[2, 1]*Q[1, 0], 'eig', np.linalg.eigvals(Q))
Q2 = np.array([[0, 1.0, 3.0], [1.1, 0, .2], [3.0, .2, 0]])
Q2 = Q2-np.diag(Q2.sum(1))
print('cycle products', Q2[0, 1]*Q2[1, 2]*Q2[2, 0], Q2[0, 2]*Q2[2, 1]*Q2[1, 0], 'eig', np.linalg.eigvals(Q2))
# relative entropy decay for Q (broken DB)
pi = linalg.null_space(Q.T)[:, 0]
pi = pi/pi.sum()
p0 = np.array([.9, .05, .05])
kl = [float(np.sum(pp*np.log(pp/pi))) for pp in (p0@linalg.expm(Q*t) for t in np.linspace(0, 5, 200))]
print('KL monotone without DB:', bool(np.all(np.diff(kl) <= 1e-14)))
# 3-cycle EP
kp, km = 2., .5
print('EP 3-cycle', 3*(kp/3-km/3)*np.log(kp/km), (kp-km)*np.log(kp/km))
# Verlet stability
for hw in (1.9, 2.1):
    x_, v_ = 1., 0.
    mx = 0
    for _ in range(300):
        v_ -= hw/2*x_
        x_ += hw*v_
        v_ -= hw/2*x_
        mx = max(mx, x_*x_+v_*v_)
    print('Verlet h*w', hw, 'max energy ratio over 300 steps', mx)
# time budgets of roadmap section 2.3
main = {'PH1f+intro': (40, 50), 'PH4': (50, 70), 'PH3': (60, 80), 'PH5f': (70, 90), 'PH7f': (60, 80)}
lo = 40+60+70+60
hi = 50+80+90+80
print('shortest path without PH4:', lo, hi, ' with 3/10 of PH4:', lo+15, hi+21)
print('main total', 40+50+60+70+70+100+70, 50+70+80+90+90+130+90, ' sub', 15+80+25+90+50+65+40, 20+100+30+120+70+70+60)
