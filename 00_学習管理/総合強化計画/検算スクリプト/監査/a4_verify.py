import math
import numpy as np, sympy as sp
from scipy import stats as st
from scipy.optimize import minimize_scalar
rng = np.random.default_rng(20261224)

print("== A4-1 random censoring: exact information")
# one subject: T~Exp(lam), C~Exp(mu). score = delta/lam - Y ; Y~Exp(lam+mu) indep of delta
lam, mu = sp.symbols('lambda mu', positive=True)
q = lam/(lam+mu)
var = q*(1-q)/lam**2 + 1/(lam+mu)**2     # Var(delta)/lam^2 + Var(Y), independent
print(" Var(score_1) =", sp.simplify(var), "; E[delta]/lam^2 =", sp.simplify(q/lam**2),
      "; diff =", sp.simplify(var-q/lam**2))
for n in (50, 500):
    R = 20000
    T = rng.exponential(1/2., (R, n)); C = rng.exponential(1/3., (R, n))   # lam=2, mu=3, q=0.4
    d = (T <= C).sum(1); tot = np.minimum(T, C).sum(1)
    lh = d/tot
    print(" n", n, "Var(log lamhat)", np.log(lh[d > 0]).var(), "1/E[d]", 1/(n*.4),
          "d range", d.min(), d.max(), "sd(d/lam^2)/mean", d.std()/d.mean())

print("== A4-2 g(x)=x+x^2 sin(1/x): derivative at intermediate points vs definition")
g = lambda x: x+x*x*np.sin(1/x)
gp = lambda x: 1+2*x*np.sin(1/x)-np.cos(1/x)
for n in (1e4, 1e8, 1e12):
    t = rng.normal(size=200000)/math.sqrt(n)
    print(" n", n, "sd of g/t (->0)", np.std(g(t)/t), " sd of g'(t) (not ->0)", np.std(gp(t)))

print("== A4-3 geometric P(X>k)=2^-k: attainable n P(X>u) along n=2^m are powers of 2 only")
m = 40; n = 2**m
print(" ", [n*2.0**(-k) for k in range(m-3, m+4)])
for lm in (1., 10.):  # Poisson: ratio P(X>k)/P(X>=k)
    print(" Poisson", lm, [st.poisson.sf(k, lm)/st.poisson.sf(k-1, lm) for k in (20, 40, 80, 160)])

print("== A4-4 F(u)=exp(1-1/u): simulated normalized minimum vs 1-exp(-e^y)")
for ln in (10, 100, 1000):   # log n, use minimum of n uniforms ~ E/n
    E = rng.exponential(size=400000)
    logU = np.log(E)-ln
    X = 1/(1-logU)
    b = 1/(1+ln); a = b*b
    Y = (X-b)/a
    print(" log n", ln, "KS to min-Gumbel", st.kstest(Y, lambda y: 1-np.exp(-np.exp(y))).statistic)
u = 1e-3
print(" F(tu)/F(u) for t=0.5,2 at u=1e-2:", [math.exp(1/1e-2*(1-1/t)) for t in (.5, 2)])
# regular variation index 2: n^{1/2} X_(1), F=c u^2, c=3
E = rng.exponential(size=400000)
print(" Weibull check KS", st.kstest(np.sqrt(E/3), lambda t: 1-np.exp(-3*t**2)).statistic)
# index 1 with f(0+)=0 : F(u)=u/log(e/u)
f = sp.symbols('u', positive=True)
F = f/(1-sp.log(f))
print(" F=u/(1-log u): f(0+)=", sp.limit(sp.diff(F, f), f, 0, '+'), " F(tu)/F(u)->", sp.limit((F.subs(f, 2*f)/F), f, 0, '+'), "(t=2)")

print("== A4-5 lognormal tail / Weibull k=1/2 / normal")
for x in (1e1, 1e2, 1e3, 1e4, 1e6):
    s = -st.norm.logsf(math.log(x))
    print(" x", x, "LN -log sf/x", s/x, " /log x", s/math.log(x), " (log x)^2/2 ratio", s/(math.log(x)**2/2))
# LN in Gumbel domain: b=exp(z_n), a=b/z_n
for ln in (10, 100, 1000):
    z = st.norm.isf(math.exp(-ln)) if ln < 700 else math.sqrt(2*ln-math.log(2*ln)-math.log(2*math.pi))
    # refine z s.t. logsf(z)=-ln
    for _ in range(50):
        z -= (st.norm.logsf(z)+ln)/(-math.exp(st.norm.logpdf(z)-st.norm.logsf(z)))
    print(" log n", ln, [math.exp(ln+st.norm.logsf(z+math.log1p(y/z))) for y in (-1, 0, 1, 2)], "vs e^-y", [math.exp(-y) for y in (-1, 0, 1, 2)])

print("== A4-6 min over h>=0 of K(h)-hc, N(0,1)")
for c in (-1., 0., 1., 2.):
    r = minimize_scalar(lambda h: h*h/2-h*c, bounds=(0, 10), method='bounded', options=dict(xatol=1e-10))
    print(" c", c, "argmin h>=0", round(r.x, 6), "bound", math.exp(r.fun), "P(X>=c)", st.norm.sf(c), "K'(h)=c =>", c)
print(" Bin(10,.5), c=11: K'(h)<10 for all h, inf bound:", [math.exp(10*math.log(.5+.5*math.exp(h))-11*h) for h in (5, 10, 20)])
print(" Exp(1), c=0.5: h=1-1/c=", 1-1/.5, "value M e^{-hc}", 1/(1-(-1))*math.exp(.5), "P", math.exp(-.5))

print("== A4-7 quantile")
def quant(cdf, p, lo, hi):
    for _ in range(100):
        mid = (lo+hi)/2
        if cdf(mid) >= p: hi = mid
        else: lo = mid
    return hi
def cdfY(y):      # g(x)=x (x<1/2), x+1 (x>=1/2), X~U(0,1)
    return min(max(y, 0), .5) + min(max(y-1.5, 0), .5)
print(" inf{y:P(g(X)<=y)>=1/2} =", quant(cdfY, .5, -1, 3), " g(F^-1(1/2)) = 1.5")
def cdfL(y):      # left-continuous version g(x)=x (x<=1/2), x+1 (x>1/2): same law, g(1/2)=1/2
    return cdfY(y)
print(" left-continuous version: g(1/2)=0.5 -> agrees")
u = rng.random(10**6)
print(" np check exp: ", np.quantile(np.exp(st.norm.ppf(u)), .3), math.exp(st.norm.ppf(.3)))
