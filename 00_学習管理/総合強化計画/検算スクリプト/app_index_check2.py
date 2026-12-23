# -*- coding: utf-8 -*-
"""SDE application index: numerical checks (numpy/scipy)."""
import numpy as np
from scipy import integrate, special

print("=== K. Kramers rate vs exact MFPT (overdamped, double well) ===")
# gamma dX = -U'(X) dt + sqrt(2 gamma kT) dW,  U = x^4/4 - x^2/2, minima +-1, barrier at 0, dU = 1/4
gamma = 1.0
def U(x): return x**4/4 - x**2/2
Upp_min = 2.0   # U''(+-1)
Upp_max = 1.0   # |U''(0)|
for kT in [0.05, 0.03, 0.02]:
    D = kT/gamma
    # MFPT from x0=-1 to target xt, reflecting at -infinity:
    # T = (1/D) int_{x0}^{xt} dy e^{U(y)/kT} int_{-inf}^{y} e^{-U(z)/kT} dz
    def inner(y):
        val, _ = integrate.quad(lambda z: np.exp(-(U(z)-U(-1.0))/kT), -6, y, limit=400)
        return val
    def mfpt(xt):
        val, _ = integrate.quad(lambda y: np.exp((U(y)-U(-1.0))/kT)*inner(y), -1.0, xt, limit=400)
        return val/D
    T_top = mfpt(0.0)
    T_well = mfpt(1.0)
    k_kr = np.sqrt(Upp_min*Upp_max)/(2*np.pi*gamma)*np.exp(-0.25/kT)
    print(f"kT={kT}: 1/k_Kramers={1/k_kr:.4e}  MFPT(to other well)={T_well:.4e}  MFPT(to barrier top)={T_top:.4e}"
          f"  ratio well={T_well*k_kr:.4f} top={T_top*k_kr:.4f}")

print("=== J2. SIS extinction exponent: exact (WKB of master eq.) vs Fokker-Planck ===")
# birth rate N*R0*x*(1-x), death rate N*x (time in units of recovery), x*=1-1/R0
for R0 in [1.2, 1.5, 2.0, 4.0]:
    xs = 1-1/R0
    lam = lambda x: R0*x*(1-x)
    mu = lambda x: x
    S_ex, _ = integrate.quad(lambda x: np.log(lam(x)/mu(x)), 0, xs)
    S_fp, _ = integrate.quad(lambda x: 2*(lam(x)-mu(x))/(lam(x)+mu(x)), 1e-12, xs)
    closed = np.log(R0) + 1/R0 - 1
    print(f"R0={R0}: exact={S_ex:.5f} (closed {closed:.5f})  FP={S_fp:.5f}  FP/exact={S_fp/S_ex:.4f}")

print("=== X. Siegert formula vs direct quadrature of MFPT for OU ===")
# dV = -(V-mu)/tau dt + s dW, threshold th, reset vr
tau, mu, s, th, vr = 1.0, 0.5, 0.7, 1.0, 0.0
lo = (vr-mu)/(s*np.sqrt(tau)); hi = (th-mu)/(s*np.sqrt(tau))
T_siegert = tau*np.sqrt(np.pi)*integrate.quad(lambda u: np.exp(u*u)*(1+special.erf(u)), lo, hi)[0]
def inner2(y):
    return integrate.quad(lambda z: np.exp(-(z-mu)**2/(s*s*tau)), -np.inf, y)[0]
T_direct = (2/s**2)*integrate.quad(lambda y: np.exp((y-mu)**2/(s*s*tau))*inner2(y), vr, th)[0]
print("Siegert:", T_siegert, " direct:", T_direct)

print("=== I2. inverse Gaussian first passage: mean, variance, defect ===")
x0, m, sg = 2.0, 0.8, 1.3   # X = x0 - m t + sg W, hit 0
f = lambda t: x0/(sg*np.sqrt(2*np.pi*t**3))*np.exp(-(x0-m*t)**2/(2*sg*sg*t))
mass = integrate.quad(f, 0, np.inf)[0]
mean = integrate.quad(lambda t: t*f(t), 0, np.inf)[0]
var = integrate.quad(lambda t: t*t*f(t), 0, np.inf)[0]-mean**2
print("mass", mass, " mean", mean, "claim", x0/m, " var", var, "claim", x0*sg**2/m**3)
# drift away from barrier
f2 = lambda t: x0/(sg*np.sqrt(2*np.pi*t**3))*np.exp(-(x0+m*t)**2/(2*sg*sg*t))
print("defective mass", integrate.quad(f2, 0, np.inf)[0], "claim", np.exp(-2*x0*m/sg**2))
# hazard limit
S = lambda t: integrate.quad(f, t, np.inf)[0]
for t in [20.0, 40.0]:
    print("hazard at", t, f(t)/S(t), " limit claim", m*m/(2*sg*sg))

print("=== Z. scale invariance of FPT law ===")
c = 3.7
f3 = lambda t: (c*x0)/((c*sg)*np.sqrt(2*np.pi*t**3))*np.exp(-((c*x0)-(c*m)*t)**2/(2*(c*sg)**2*t))
print("max diff:", max(abs(f(t)-f3(t)) for t in np.linspace(0.1, 10, 50)))

print("=== T. integrated OU variance (Taylor dispersion formula) ===")
TL, su = 0.7, 1.9
t = 2.3
# Var(int_0^t U ds), stationary OU with variance su^2 and correlation time TL
num = integrate.dblquad(lambda a, b: su**2*np.exp(-abs(a-b)/TL), 0, t, 0, t)[0]
print(num, 2*su**2*TL*(t-TL*(1-np.exp(-t/TL))))
