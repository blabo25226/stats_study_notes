# SV2/SV4 check 2: inverse Gaussian FPT, defective case, hazard limit, QSD, OU FPT to mean, CIR survival, gamma frailty
import numpy as np
import sympy as sp
from scipy import integrate, stats, optimize

# ---------- (A) IG density / survival / hazard ----------
def f_ig(t, c, mu, s):
    return c / np.sqrt(2 * np.pi * s**2 * t**3) * np.exp(-(c - mu * t) ** 2 / (2 * s**2 * t))
def S_ig(t, c, mu, s):
    return stats.norm.cdf((c - mu * t) / (s * np.sqrt(t))) - np.exp(2 * mu * c / s**2) * stats.norm.cdf((-c - mu * t) / (s * np.sqrt(t)))

for (c, mu, s) in [(2.0, 1.0, 1.0), (1.5, 0.4, 1.3), (1.0, -0.5, 1.0), (2.0, -0.3, 0.8)]:
    tot = integrate.quad(f_ig, 0, np.inf, args=(c, mu, s))[0]
    theo = 1.0 if mu >= 0 else np.exp(2 * mu * c / s**2)
    t1 = 1.7
    part = integrate.quad(f_ig, 0, t1, args=(c, mu, s))[0]
    print("(A) c=%.1f mu=%+.1f s=%.1f: int f = %.6f (theory %.6f); 1-S(1.7)=%.6f vs int_0^1.7 f=%.6f" % (c, mu, s, tot, theo, 1 - S_ig(t1, c, mu, s), part))
    if mu > 0:
        mean = integrate.quad(lambda t: t * f_ig(t, c, mu, s), 0, np.inf)[0]
        print("     mean = %.5f (theory c/mu = %.5f)" % (mean, c / mu))

# hazard shape and limit
c, mu, s = 2.0, 1.0, 1.0
ts = np.linspace(0.01, 60, 6000)
h = f_ig(ts, c, mu, s) / S_ig(ts, c, mu, s)
imax = np.argmax(h)
dh = np.diff(h)
nsign = np.sum(np.diff(np.sign(dh[np.abs(dh) > 1e-14])) != 0)
print("(A) hazard: argmax t=%.3f, h_max=%.5f, h(30)=%.5f, h(60)=%.5f, limit mu^2/(2s^2)=%.5f, #sign changes of h' = %d" % (ts[imax], h[imax], h[2999], h[-1], mu**2 / (2 * s**2), nsign))

# mu<0: conditional on T<inf equals IG with drift |mu|
c, mu, s = 1.0, -0.5, 1.0
t = np.array([0.3, 1.0, 4.0])
print("(A) defective: f_mu/exp(2mu c/s^2) - f_|mu| =", f_ig(t, c, mu, s) / np.exp(2 * mu * c / s**2) - f_ig(t, c, -mu, s))

# ---------- (A2) Monte Carlo with Brownian-bridge crossing correction (exact in law on grid) ----------
rng = np.random.default_rng(7)
def sim_fpt(c, mu, s, tmax, dt, npath):
    x = np.zeros(npath)
    alive = np.ones(npath, bool)
    T = np.full(npath, np.inf)
    nstep = int(round(tmax / dt))
    for k in range(nstep):
        idx = np.where(alive)[0]
        if idx.size == 0:
            break
        xn = x[idx] + mu * dt + s * np.sqrt(dt) * rng.standard_normal(idx.size)
        cross = xn >= c
        pb = np.exp(-2 * (c - x[idx]) * (c - xn) / (s**2 * dt))
        cross |= (~cross) & (rng.random(idx.size) < pb)
        T[idx[cross]] = (k + 1) * dt
        alive[idx[cross]] = False
        x[idx] = xn
    return T
for (c, mu, s) in [(2.0, 1.0, 1.0), (1.0, -0.5, 1.0)]:
    T = sim_fpt(c, mu, s, 8.0, 0.01, 200000)
    for tt in [1.0, 3.0, 8.0]:
        print("(A2) c=%.1f mu=%+.1f: P(T<=%.0f) MC=%.4f, formula=%.4f" % (c, mu, tt, np.mean(T <= tt), 1 - S_ig(tt, c, mu, s)))

# ---------- (B) QSD: psi(y) = (mu/s^2)^2 y exp(-mu y/s^2) solves (s^2/2)psi'' + mu psi' + theta psi = 0 ----------
y, m_, s_, th = sp.symbols('y mu sigma theta', positive=True)
psi = (m_ / s_**2) ** 2 * y * sp.exp(-m_ * y / s_**2)
res = sp.simplify(s_**2 / 2 * sp.diff(psi, y, 2) + m_ * sp.diff(psi, y) + m_**2 / (2 * s_**2) * psi)
print("(B) QSD residual:", res, "; int psi =", sp.integrate(psi, (y, 0, sp.oo)), "; flux (s^2/2) psi'(0) =", sp.simplify(s_**2 / 2 * sp.diff(psi, y).subs(y, 0)))

# ---------- (C) OU first passage to the mean: F(t,x)=2(1-Phi(x/sqrt(tau))) solves backward eq ----------
t_, x_, k_ = sp.symbols('t x kappa', positive=True)
tau = s_**2 * (sp.exp(2 * k_ * t_) - 1) / (2 * k_)
Phi = lambda z: (1 + sp.erf(z / sp.sqrt(2))) / 2
# OU started at x, X_t = e^{-kt}(x + B(tau)); in terms of x: hit 0
F = 2 * (1 - Phi(x_ / sp.sqrt(tau)))
resid = sp.diff(F, t_) - (-k_ * x_ * sp.diff(F, x_) + s_**2 / 2 * sp.diff(F, x_, 2))
print("(C) OU FPT-to-mean backward PDE residual:", sp.simplify(resid))
num = resid.subs({t_: 0.7, x_: 1.3, k_: 0.9, s_: 1.4})
print("    numeric residual:", sp.N(num))
# hazard limit -> kappa
Fn = sp.lambdify((t_, x_, k_, s_), F, 'mpmath')
import mpmath as mpm
mpm.mp.dps = 40
for tt in [2, 5, 10]:
    S1 = 1 - Fn(mpm.mpf(tt), 1.0, 0.9, 1.4); S2 = 1 - Fn(mpm.mpf(tt) + mpm.mpf('1e-6'), 1.0, 0.9, 1.4)
    print("    OU hazard at t=%d: %.6f (limit kappa=0.9)" % (tt, float(-(mpm.log(S2) - mpm.log(S1)) / mpm.mpf('1e-6'))))

# ---------- (D) CIR: S(t|x) = exp(-C(t) - B(t) x), Riccati B' = 1 - kB - (s^2/2)B^2, C' = k*theta*B ----------
kk, thh, sg = sp.symbols('kappa theta sigma', positive=True)
g = sp.sqrt(kk**2 + 2 * sg**2)
den = (g + kk) * (sp.exp(g * t_) - 1) + 2 * g
B = 2 * (sp.exp(g * t_) - 1) / den
Aexp = (2 * g * sp.exp((kk + g) * t_ / 2) / den) ** (2 * kk * thh / sg**2)
C = -sp.log(Aexp)
vals = {kk: 0.8, thh: 0.5, sg: 0.6, t_: 1.3}
r1 = (sp.diff(B, t_) - (1 - kk * B - sg**2 / 2 * B**2)).subs(vals)
r2 = (sp.diff(C, t_) - kk * thh * B).subs(vals)
print("(D) CIR Riccati residuals (numeric):", sp.N(r1), sp.N(r2), "; B(0)=", B.subs(t_, 0), " C(0)=", sp.simplify(C.subs(t_, 0)))
# Monte Carlo check of S(t|x)
def cir_mc(x0, k, th, sig, T, dt, npath):
    x = np.full(npath, x0); I = np.zeros(npath)
    for _ in range(int(round(T / dt))):
        xn = x + k * (th - x) * dt + sig * np.sqrt(np.maximum(x, 0) * dt) * rng.standard_normal(npath)
        xn = np.maximum(xn, 0)
        I += 0.5 * (x + xn) * dt
        x = xn
    return np.mean(np.exp(-I))
mc = cir_mc(0.7, 0.8, 0.5, 0.6, 1.3, 0.002, 100000)
form = float(sp.N((Aexp * sp.exp(-B * 0.7)).subs(vals)))
print("    CIR survival MC=%.4f, formula=%.4f" % (mc, form))

# ---------- (E) gamma frailty ----------
theta, r = 1.5, 2.0
A = lambda t: t**1.5
W = rng.gamma(1 / theta, theta, 400000)
E1 = rng.exponential(1.0, W.size)
T = (E1 / W) ** (1 / 1.5)
for tt in [0.5, 1.0, 2.0]:
    print("(E) frailty S(%.1f): MC=%.4f, (1+theta A)^(-1/theta)=%.4f ; E[W|T>t] MC=%.4f, 1/(1+theta A)=%.4f ; marginal HR(t) for r=2: %.4f"
          % (tt, np.mean(T > tt), (1 + theta * A(tt)) ** (-1 / theta), W[T > tt].mean(), 1 / (1 + theta * A(tt)), r * (1 + theta * A(tt)) / (1 + theta * r * A(tt))))
