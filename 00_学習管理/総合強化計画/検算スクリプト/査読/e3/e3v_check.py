# -*- coding: utf-8 -*-
"""E3 third-party check (independent of the reviewer's scripts)."""
import numpy as np
from scipy.integrate import quad
from scipy.stats import gamma as Gam, norm

print("== fix1: one-sided Lipschitz without continuity: Euler polygons chatter, no solution")
b = lambda x: 1.0 if x <= 0 else -1.0
rng = np.random.default_rng(0)
xs = rng.uniform(-3, 3, (20000, 2))
print(" max (x-y)(b(x)-b(y)) =", max((x-y)*(b(x)-b(y)) for x, y in xs),
      " max x b(x) =", max(x*b(x) for x in xs[:, 0]))

print("== fix2: CIR q<1 : S(0+) finite, M finite, exact chain keeps the gamma law")
kap, th, sig = 1.0, 0.2, 1.0
q = 2*kap*th/sig**2
s = lambda x: x**(-q)*np.exp(2*kap*x/sig**2)
print(" q=", q, " int_0^1 s =", quad(s, 0, 1)[0],
      " M =", quad(lambda x: 2/sig**2*x**(q-1)*np.exp(-2*kap*x/sig**2), 0, np.inf)[0])
n = 10**6
X = Gam.rvs(q, scale=sig**2/(2*kap), size=n, random_state=rng)
dt = 0.7
c = sig**2*(1-np.exp(-kap*dt))/(4*kap)
Y = c*rng.noncentral_chisquare(4*kap*th/sig**2, X*np.exp(-kap*dt)/c)
for x in (0.01, 0.1, 0.5, 1.0):
    print("  P(X<=%g): gamma %.4f  after exact step %.4f" % (x, Gam.cdf(x, q, scale=sig**2/(2*kap)), (Y <= x).mean()))
print("  M=inf with a reflecting end: |B| -> P(|B_t|<=1), t=1,1e2,1e4:",
      [round(2*norm.cdf(1/np.sqrt(t))-1, 4) for t in (1, 1e2, 1e4)])
print("  reflecting at 0, absorbed at 1 (BM, M finite): survival decays like exp(-pi^2 t/8) -> no stationary law on I")

print("== fix4: mean extinction time, r=sigma=1")
def Eext(x, K):
    # E = int_0^x s(y) int_y^inf m(z) dz dy ; swap the order of integration
    xi = lambda z: 2*(z - z*z/(2*K))
    zz = np.concatenate([np.logspace(-12, -3, 4000), np.linspace(1e-3, K+12*np.sqrt(K)+20, 400001)[1:]])
    sy = np.exp(-xi(zz)); sy[zz > x] = 0
    Sint = np.concatenate([[0], np.cumsum((sy[1:]+sy[:-1])/2*np.diff(zz))]) + zz[0]
    f = 2/zz*np.exp(xi(zz))*Sint
    return np.sum((f[1:]+f[:-1])/2*np.diff(zz)) + 2*zz[0]
print("  K=2: x=1 -> %.3f, x=2 -> %.3f" % (Eext(1, 2), Eext(2, 2)))
for K in (2, 5, 10, 20, 40, 80, 160):
    v = Eext(K, K)
    lap = np.sqrt(np.pi*K)/K
    print("  K=%d  E e^{-K}=%.4f  Laplace %.4f ratio %.4f  log E/K=%.4f" % (K, v*np.exp(-K), lap, v*np.exp(-K)/lap, np.log(v)/K))

print("== fix5: C_N on the 2D torus; zero mode removed / mass term / side L")
def CN(N, m=0.0, L=2*np.pi):
    k = np.arange(-N, N+1); a, bb = np.meshgrid(k, k)
    r2 = (a*a+bb*bb).astype(float)
    sel = (r2 <= N*N) & ((r2 > 0) | (m > 0))
    return np.sum(1/(2*((2*np.pi/L)**2*r2[sel]+m)))/L**2
for lab, kw in (("no zero mode", {}), ("mass 1", {"m": 1.0}), ("side 5", {"L": 5.0})):
    print("  %-13s C_2N-C_N (N=1000) = %.6f  theory %.6f" % (lab, CN(2000, **kw)-CN(1000, **kw), np.log(2)/(4*np.pi)))

print("== CEV gamma=2: E[X_t] via BM killed at 0")
for x, t in ((1, 1), (2, .5), (.5, 3)):
    r = 1/x
    dens = lambda y: (norm.pdf((y-r)/np.sqrt(t))-norm.pdf((y+r)/np.sqrt(t)))/np.sqrt(t)*y/r  # BES3 density
    print("  ", quad(lambda y: dens(y)/y, 0, np.inf)[0], x*(2*norm.cdf(1/(x*np.sqrt(t)))-1))

print("== WF: diploid fitness 1,1+s,1+2s versus 1,1+s/2,1+s : Delta x / (s x(1-x))")
s_ = 1e-6
for lab, h1, h2 in (("1,1+s,1+2s", 1, 2), ("1,1+s/2,1+s", .5, 1)):
    x = .3; wAA, wAa, waa = 1+h2*s_, 1+h1*s_, 1
    wb = x*x*wAA+2*x*(1-x)*wAa+(1-x)**2*waa
    print("  ", lab, ((x*x*wAA+x*(1-x)*wAa)/wb-x)/(s_*x*(1-x)))

print("== entropy production 2D OU, omega=1.3: a-form and D=a/2 form")
w = 1.3; A = np.array([[-1, w], [-w, -1]]); a = 2*np.eye(2); S = np.eye(2)
Q = -(A@S+a/2)
print("   2 int J a^-1 J/p =", -2*np.trace(Q@np.linalg.inv(a)@Q@np.linalg.inv(S)), " int J D^-1 J/p =", -np.trace(Q@np.linalg.inv(a/2)@Q@np.linalg.inv(S)), " 2w^2 =", 2*w*w)
