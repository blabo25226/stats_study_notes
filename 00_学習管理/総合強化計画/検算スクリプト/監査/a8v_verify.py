# Independent verification of A8 candidates (written from the notes, not from a8_check.py)
from fractions import Fraction as Fr
import numpy as np, sympy as sp
from scipy import integrate, optimize, stats
rng = np.random.default_rng(20261224)

print("== A8-1 self-normalised IS ==")
Phi, phi = stats.norm.cdf, stats.norm.pdf
true = Phi(2) - Phi(1)
for name, lo, hi in (("U(1,2)", 1, 2), ("U(0,3)", 0, 3), ("U(-8,8)", -8, 8)):
    y = rng.uniform(lo, hi, 10**6)
    h = ((y >= 1) & (y <= 2)).astype(float); w = phi(y) * (hi - lo)
    lim = true / (Phi(hi) - Phi(lo))
    print(name, "plain", (h*w).mean(), "SN", (h*w).sum()/w.sum(), "limit int hf/int_{g>0} f", lim, "true", true)
e2 = integrate.quad(lambda u: phi(u)**2, 1, 2)[0]
print("example1 n*Var exact", e2 - true**2, "ratio", true*(1-true)/(e2-true**2))

print("== A8-2 Cauchy scoring ==")
u = sp.symbols('u', real=True)
F = u*(1 - 4/(1+u**2))
print("n=1 F'(0)", sp.diff(F, u).subs(u, 0), "F(1)", F.subs(u, 1), "F(F(u))-u roots", sp.solve(sp.together(F.subs(u, F) - u), u))
def step(th, x):
    d = x - th
    return th + 4/len(x)*np.sum(d/(1+d*d))
def ll(th, x): return -np.sum(np.log1p((x-th)**2))
def obs(th, x):
    d2 = (x-th)**2
    return np.sum(2*(1-d2)/(1+d2)**2)
x = np.array([-.1, 0., .1]); th = .05; tr = [th]
for _ in range(1000): th = step(th, x); tr.append(th)
print("data(-.1,0,.1): J", obs(0, x), "1-J/(n/2)", 1-obs(0, x)/1.5, "tail", tr[-4:], "ll start/end", ll(tr[0], x), ll(tr[-1], x))
# direction check: S and step always have same sign (trivially); check likelihood decreases
for n in (3, 5, 10, 20, 50):
    N, cyc, slow, dec = 3000, 0, 0, 0
    for _ in range(N):
        x = rng.standard_cauchy(n); th = np.median(x); went_down = False
        for k in range(2000):
            new = step(th, x)
            if ll(new, x) < ll(th, x) - 1e-9: went_down = True
            d = abs(new-th); th = new
            if d < 1e-10: break
        dec += went_down
        if d >= 1e-6: cyc += 1
        elif d >= 1e-10: slow += 1
    print("n", n, "not converged (step>=1e-6 after 2000)", cyc/N, "slow", slow/N, "likelihood decreased at least once", dec/N)
# exact MLE repelling probability: J(mle) > n
for n in (3, 5, 10, 20):
    c = 0; N = 1500
    for _ in range(N):
        x = rng.standard_cauchy(n)
        cand = [optimize.minimize_scalar(lambda t: -ll(t, x), bounds=(xi-1, xi+1), method='bounded', options={'xatol': 1e-10}).x for xi in x]
        m = max(cand, key=lambda t: ll(t, x)); c += obs(m, x) > n
    print("n", n, "P(J(mle)>n)", c/N)

print("== A8-3 histogram, exact arithmetic ==")
data = [Fr(5, 100), Fr(1, 10), Fr(1, 5), Fr(1, 4), Fr(4, 5), Fr(9, 10)]
def L(m, data=data):
    c = [0]*m
    for d in data: c[int(d*m)] += 1
    n = len(data)
    return c, sum(k*np.log(k*m/n) for k in c if k)
vals = {}
for m in range(1, 13):
    c, l = L(m); vals[m] = l; print(m, c, round(l, 4), "AIC", round(-2*l+2*(m-1), 4))
print("refinement violations", [(m, k) for m in range(1, 13) for k in range(2, 12) if m*k <= 144 and L(m*k)[1] < L(m)[1]-1e-12])
# is it an artefact of the tiny sample?  n=200 uniform-ish data
for n in (50, 200, 2000):
    z = rng.beta(2, 5, n)
    l = [sum(k*np.log(k*m/n) for k in np.bincount(np.minimum((z*m).astype(int), m-1), minlength=m) if k) for m in range(1, 41)]
    print("beta(2,5) n", n, "fraction of m->m+1 decreases (m<40)", np.mean(np.diff(l) < 0))

print("== A8-4 Poisson obs info ==")
lam, n, xb = sp.symbols('lambda n xbar', positive=True)
l = n*xb*sp.log(lam) - n*lam
print("obs at mle", sp.simplify(-sp.diff(l, lam, 2).subs(lam, xb)), "note I", (n/lam).subs(lam, xb), "n*I", (n*n/lam).subs(lam, xb))

print("== A8-5 2-state chain ==")
P = sp.Matrix([[sp.Rational(2, 3), sp.Rational(1, 3)], [1, 0]]); print("eig", P.eigenvals())
r = sp.Rational(-1, 3); print("neff/n", 1/(1+2*r/(1-r)))
# exact Var of mean via covariances, any h on 2 states has rho_k=(-1/3)^k
for N in (10, 100, 2000):
    v = 3/16/N*(1+2*sum((1-k/N)*(-1/3)**k for k in range(1, N)))
    print("N", N, "Var(MCMC)/Var(iid)", v/(3/16/N))
# note's Gibbs: rho_k = rho^{2k} >=0 so OK
R = sp.symbols('rho', positive=True)
print("gibbs neff/n", sp.simplify(1/(1+2*R**2/(1-R**2))))

print("== A8-6 ==")
for s2 in (.9, .75, .6, .51):
    v = integrate.quad(lambda y: phi(y)**2/stats.norm.pdf(y, scale=s2**.5), -40, 40, limit=400)[0]
    print("s2", s2, "int f^2/g", v, "formula", s2/np.sqrt(2*s2-1), "sup f/g unbounded", s2 < 1)
print("s2=.5: f^2/g const:", [phi(t)**2/stats.norm.pdf(t, scale=.5**.5) for t in (0, 3, 6)])

print("== A8-7 ==")
p = sp.symbols('p', positive=True); q = (1-2*p)/(2*(1-p))
print("dq/dp", sp.factor(sp.diff(q, p)), [(float(t), round(float(q.subs(p, t)), 4)) for t in (.01, .1, .1915, .25, .4)])

print("== A8-8 Gibbs ==")
def gibbs(kind, T=40000):
    # uniform on two unit squares; kind 'x' shares x-range; 'diag' none
    x = y = .5; up = 0
    for _ in range(T):
        if kind == 'x':
            y = rng.random() + 2*(rng.random() < .5); x = rng.random()
        else:
            y = rng.random() + 2*(x > 1.5); x = rng.random() + 2*(y > 1.5)
        up += y > 1.5
    return up/T
print("share x-range", gibbs('x'), " diagonal", gibbs('diag'))

print("== A8-9 permutation mean difference ==")
def ks(a, m, B=20000):
    N = len(a); D = np.empty(B)
    for b in range(B):
        i = rng.permutation(N); D[b] = a[i[:m]].mean() - a[i[m:]].mean()
    s = np.sqrt(a.var(ddof=1)*(1/m+1/(N-m)))
    g = a - a.mean()
    return stats.kstest(D/s, 'norm').statistic, (g**2).max()/(g**2).sum()
print("exponential N=400 (KS, max ratio)", ks(rng.exponential(size=400), 200))
print("Cauchy      N=400", ks(rng.standard_cauchy(400), 200))
a = np.zeros(400); a[0] = 1
print("one outlier N=400 (=binary K=1)", ks(a, 200))
b = np.zeros(400); b[:120] = 1
print("binary K=120", ks(b, 200))
# identity: mean diff is linear in treated mean
z = rng.exponential(size=20); A = z[:8].mean(); print("identity", A - z[8:].mean(), 20/12*(A - z.mean()))
