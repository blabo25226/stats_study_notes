import numpy as np
from math import log, exp, pi, sqrt
from scipy.integrate import quad, solve_ivp

print("== SIS ==")
for R in (1.5, 2, 5):
    ex = quad(lambda y: log(R*(1-y)), 0, 1-1/R, epsabs=1e-14)[0]
    cl = quad(lambda y: 2*(R*(1-y)-1)/(R*(1-y)+1), 0, 1-1/R, epsabs=1e-14)[0]
    print(R, "%.7f %.7f %.7f  e100=%.4g e400=%.4g" % (ex, cl, ex-cl, exp(100*(ex-cl)), exp(400*(ex-cl))))

print("== burst: y=gamma x/alpha ==")
pe = lambda y, B: np.log(y*(1+B)/(B*(1+y)))
pc = lambda y, B: 2*(y-B)/(y+B*(1+2*B))
print("B threshold", 1/(exp(2)-1))
for B in (0.01, 0.05, 0.1, 0.15, 0.157, 0.16, 0.2, 0.5, 1, 5, 20):
    lo = np.linspace(1e-4, 1-1e-4, 20001)*B
    hi = B*np.logspace(1e-4, 7, 200001)
    d_lo = pc(lo, B)-pe(lo, B)
    d_hi = pc(hi, B)-pe(hi, B)
    neg = np.where(d_hi < -1e-9)[0]
    msg = "none" if len(neg) == 0 else "p flips at y/B=%.3f" % (hi[neg[0]]/B)
    # V_exact - V_CLE sign on the high side
    dV = np.concatenate([[0], np.cumsum(-(d_hi[1:]+d_hi[:-1])/2*np.diff(hi))])
    pos = np.where(dV > 1e-6)[0]
    msgV = "none" if len(pos) == 0 else "V flips at y/B=%.3f" % (hi[pos[0]]/B)
    print("B=%.3f low: min(pCLE-pex)=%.2e | high: %s ; %s" % (B, d_lo.min(), msg, msgV))
B = 5
print("V mean->1, B=5:", -quad(lambda y: pe(y, B), 1, 5)[0]*-1, quad(lambda y: pc(y, B), 5, 1)[0])

print("== Maier-Stein transverse Riccati ==")
def rhs(x, w, al):
    return [(-2*al*x*x*(1-x*x)+(1+x*x)*w[0]-0.5*w[0]**2)/(-0.5*(x-x**3))]
def blow(x, w, al): return w[0]+1e3
blow.terminal = True
for al in (1, 3, 3.9, 3.99, 4, 4.01, 4.1, 5, 10):
    # regular solution near x=-1: w = 4 + c s, from first-order matching
    # s*w' = -2w'... : numerically determine c via linear balance
    s = 1e-6
    # expand: lhs s*c ; rhs = -4 al s + (2-2s)(4+cs) - (16+8cs)/2 -> c = -4al+2c-8-4c
    c = (-4*al-8)/3
    sol = solve_ivp(rhs, (-1+s, -1e-3), [4+c*s], args=(al,), events=blow, rtol=1e-11, atol=1e-13, method="LSODA")
    print("alpha", al, "end x=%.4f w=%.5g" % (sol.t[-1], sol.y[0, -1]))

print("== energy diffusion integral, kT=0.05 ==")
kT = 0.05
U = lambda x: x**4/4-x**2/2+0.25
def turning(E):
    return sqrt(1-2*sqrt(E)), sqrt(1+2*sqrt(E))
def action(E):
    a, b = turning(E); c, r = (a+b)/2, (b-a)/2
    return 2*quad(lambda t: sqrt(max(2*(E-U(c+r*np.sin(t))), 0))*r*np.cos(t), -pi/2, pi/2, limit=200)[0]
Eb = 0.25
Es = Eb*np.linspace(0, 1, 401)[1:]**1.0
Es[-1] = Eb*(1-1e-12)
I = np.array([action(E) for E in Es])
print("I(Eb)=", I[-1])
from scipy.interpolate import PchipInterpolator
E0 = np.concatenate([[0], Es]); I0 = np.concatenate([[0], I])
If = PchipInterpolator(E0, I0)
# inner = int e^{-bE'} I'(E') dE' = e^{-bE}I + b int e^{-bE'} I dE'
g = np.linspace(0, Eb, 40001)
Ig = If(g); w = np.exp(-g/kT)*Ig
cum = np.concatenate([[0], np.cumsum((w[1:]+w[:-1])/2*np.diff(g))])
inner = np.exp(-g/kT)*Ig+cum/kT
f = np.empty_like(g); f[1:] = np.exp(g[1:]/kT)*inner[1:]/Ig[1:]; f[0] = 1.0
val = np.sum((f[1:]+f[:-1])/2*np.diff(g))/kT
weak = lambda gam: kT/(gam*4/3)*2*pi/sqrt(2)*exp(0.25/kT)
print("ratio exact-integral / weak formula:", val/(kT/(4/3)*2*pi/sqrt(2)*exp(5)))
print("weak formula tau gamma=.02,.005,.002:", weak(.02), weak(.005), weak(.002))
