"""A7 independent verification (written without reusing a7_check.py)."""
import numpy as np, sympy as sp
from scipy import stats, optimize, integrate
from fractions import Fraction as Fr

print("== A7-1 geometric")
def tail(p, c, t):            # P(c X_p > t), X_p failures
    return (1-p)**(np.floor(t/c)+1)
for lam in (0.5, 3.0):
    for p in (1e-2, 1e-4):
        print(lam, p, "P(lam p X>1)=%.5f" % tail(p, lam*p, 1), "e^-1=%.5f e^(-1/lam)=%.5f" % (np.exp(-1), np.exp(-1/lam)),
              "| P(pX/lam>1)=%.5f e^-lam=%.5f" % (tail(p, p/lam, 1), np.exp(-lam)),
              "| succ prob lam*p: P(lam p X>1)=%.5f" % tail(lam*p, lam*p, 1))
p = 0.01
print("exercise p=.01 P(pX>1)=", tail(p, p, 1.0), (1-p)**101)

print("== A7-2 regression to the mean")
xs = [Fr(-2), Fr(-1), Fr(1), Fr(2)]; ys = [Fr(-2), Fr(1), Fr(-1), Fr(2)]
print("rho", sum(a*b for a, b in zip(xs, ys))/sum(a*a for a in xs))
psi2 = 0.25; rho = 1/(1+psi2)
for x in (0.5, 1.0, 1.5, 3.0):
    num = stats.norm.pdf(x, 1, psi2**.5)-stats.norm.pdf(x, -1, psi2**.5)
    den = stats.norm.pdf(x, 1, psi2**.5)+stats.norm.pdf(x, -1, psi2**.5)
    print("theta=+-1, psi2=.25, x=%.1f  E[Y|X=x]=%.4f tanh=%.4f  rho x=%.4f" % (x, num/den, np.tanh(x/psi2), rho*x))
# interval selection A=(0.3,0.7)
f = lambda x: .5*(stats.norm.pdf(x, 1, .5)+stats.norm.pdf(x, -1, .5))
Z = integrate.quad(f, .3, .7)[0]
EX = integrate.quad(lambda x: x*f(x), .3, .7)[0]/Z
EY = integrate.quad(lambda x: np.tanh(4*x)*f(x), .3, .7)[0]/Z
print("A=(.3,.7): E[Y-X|A]=%.4f formula %.4f" % (EY-EX, -(1-rho)*EX))
# tail selection general inequality
Z = integrate.quad(f, .3, 12)[0]
print("A=(.3,inf): E[Y-X|A]=%.4f" % (integrate.quad(lambda x: (np.tanh(4*x)-x)*f(x), .3, 12)[0]/Z))

print("== A7-3 Cauchy, symbolic: geodesic concavity")
t, x = sp.symbols('t x', real=True)
h = t-sp.log(sp.exp(2*t)+x**2)
print("d2/dt2 =", sp.simplify(sp.diff(h, t, 2)+4*x**2*sp.exp(2*t)/(sp.exp(2*t)+x**2)**2), "(0 means = -4x^2e^{2t}/(e^{2t}+x^2)^2)")
a, b, c, u, y = sp.symbols('a b c u y', real=True)
d = (1+b*c)/a
z = u+sp.I*y
w = (a*z+b)/(c*z+d); wx = (a*x+b)/(c*x+d)
im = sp.simplify(sp.im(sp.expand_complex(w)))
lhs = im/sp.simplify((sp.re(sp.expand_complex(w))-wx)**2+im**2)
rng = np.random.default_rng(7)
F = sp.lambdify((a, b, c, u, y, x), lhs-(c*x+d)**2*y/((u-x)**2+y**2))
print("Mobius covariance max err", max(abs(F(*(rng.normal(size=4)), abs(rng.normal())+.3, rng.normal())) for _ in range(200)))
# n=2 : ridge
def ll(m, g, xx): return np.sum(np.log(g)-np.log((xx-m)**2+g*g))
xx = np.array([-1., 1.])
print("n=2 on semicircle:", [round(ll(np.cos(s), np.sin(s), xx), 12) for s in (.3, 1., 1.57, 2.5)], "off:", ll(0, .8, xx), ll(.5, 1.2, xx))
# count critical points of joint likelihood by eliminating: for EACH mu, gamma-score has a unique root; scan profile
def prof(xx, N=6001):
    lo, hi = xx.min()-1, xx.max()+1
    k = len(xx)
    sinh = np.unique(np.concatenate([xi+np.r_[-np.geomspace(1e-6, hi-lo, 1500), 0, np.geomspace(1e-6, hi-lo, 1500)] for xi in xx]))
    ms = sinh[(sinh >= lo) & (sinh <= hi)]
    lg = np.full(len(ms), 0.); lo_ = np.full(len(ms), -40.); hi_ = np.full(len(ms), 20.)
    D = (xx[None, :]-ms[:, None])**2
    for _ in range(80):    # bisection in log gamma: sum g^2/(d+g^2) = n/2, increasing in g
        mid = (lo_+hi_)/2; g2 = np.exp(2*mid)
        s = (g2[:, None]/(D+g2[:, None])).sum(1) > k/2
        hi_ = np.where(s, mid, hi_); lo_ = np.where(s, lo_, mid)
    g = np.exp((lo_+hi_)/2)
    S = ((xx[None, :]-ms[:, None])/(D+g[:, None]**2)).sum(1)   # d/dmu profile
    sg = np.sign(S); sg = sg[sg != 0]
    return int(np.sum(sg[1:] != sg[:-1]))
T = 400; joint = []; loc = 0; ex = None
for i in range(T):
    n = int(rng.integers(3, 9)); s = rng.standard_cauchy(n)
    joint.append(prof(s))
    # location only gamma=1 : real roots of the score polynomial
    P = np.poly1d([0.])
    for i1 in range(n):
        q = np.poly1d([-1., s[i1]])
        for j in range(n):
            if j != i1: q = q*np.poly1d([1, -2*s[j], s[j]**2+1])
        P = P+q
    g = np.unique(np.concatenate([si+np.linspace(-3, 3, 1201) for si in s]))
    sc = np.sum((s[:, None]-g)/((s[:, None]-g)**2+1), 0)
    k = int(np.sum(np.sign(sc[1:]) != np.sign(sc[:-1])))
    if k > 1: loc += 1
print("joint: #stationary points of profile, counts", np.unique(joint, return_counts=True), " location-only(gamma=1) >1 root:", loc, "/", T)
s = np.array([-5., 0., 5.])
print("sample (-5,0,5): joint count", prof(s))
g = np.linspace(-7, 7, 140001)
sc = np.sum((s[:, None]-g)/((s[:, None]-g)**2+1), 0); idx = np.where(np.sign(sc[1:]) != np.sign(sc[:-1]))[0]
print("   location only roots", g[idx])
r = optimize.minimize(lambda v: -ll(v[0], np.exp(v[1]), s), [1., 1.], tol=1e-12); print("   joint MLE", r.x[0], np.exp(r.x[1]))
# concavity fails in (mu,gamma)
print("   d2l/dmu2 at (0,0.1), x=5:", sum(2*((si-0)**2-.01)/((si)**2+.01)**2 for si in s))

print("== A7-4 collapsibility")
w0 = [Fr(1, 2)]*2; p0 = [Fr(1, 10), Fr(4, 10)]; p1 = [Fr(2, 10), Fr(8, 10)]
m = lambda q: sum(a*b for a, b in zip(w0, q))
print("RR", m(p1)/m(p0), " RD", m(p1)-m(p0), "avg RD", m([b-a for a, b in zip(p0, p1)]))
p0 = [Fr(5, 10), Fr(2, 10)]; p1 = [Fr(8, 10), Fr(5, 10)]
RR = [b/a for a, b in zip(p0, p1)]
print("note example: RR strata", RR, "marg", m(p1)/m(p0), "weighted avg", sum(a*b*c for a, b, c in zip(w0, p0, RR))/m(p0), "OR marg", (m(p1)/(1-m(p1)))/(m(p0)/(1-m(p0))))

print("== A7-6 truncated exponential family")
sm = np.array([1.2, 1.5, 3., 6.])
def nl(al): return -(stats.gamma.logpdf(sm, al)-stats.gamma.logsf(1., al)).sum()
mle = optimize.minimize_scalar(nl, bounds=(.05, 20), method='bounded', options=dict(xatol=1e-10)).x
def tm(g, al): return integrate.quad(lambda v: g(v)*stats.gamma.pdf(v, al), 1, 80, limit=300)[0]/stats.gamma.sf(1., al)
mom = optimize.brentq(lambda al: tm(lambda v: v, al)-sm.mean(), .05, 20)
print("MLE", mle, "moment", mom, " E[logX|X>1] at MLE", tm(np.log, mle), "mean log", np.log(sm).mean())
# truncated normal mean known 0, variance unknown on (0,inf): T=x^2
x3 = np.array([.5, 1., 3.]); print("half normal sigma: MLE", np.sqrt((x3**2).mean()), "mean-matching", x3.mean()*np.sqrt(np.pi/2))

print("== A7-7 Laplace prior")
def pm(yb):
    f = lambda m: np.exp(-2*(m-yb)**2-2*abs(m))
    q = lambda g: integrate.quad(g, -10, 0, epsabs=1e-13)[0]+integrate.quad(g, 0, 10, epsabs=1e-13)[0]
    return q(lambda m: m*f(m))/q(f)
print({yb: round(pm(yb), 5) for yb in (0., .01, .3, .5, -.3)})

print("== A7-8 LRT value")
L2, L3 = np.log(2), np.log(3)
print(2*(20*np.log(4/3)+10*np.log(2/3)), 2*(20*(2*L2-L3)+10*(L2-L3)), stats.chi2.ppf(.95, 1))

print("== A7-5 Scheffe")
for nu in (5, 50, 500):
    print("int|t_nu-phi| nu=%d" % nu, 2*integrate.quad(lambda v: abs(stats.t.pdf(v, nu)-stats.norm.pdf(v)), 0, 60, limit=400)[0])
