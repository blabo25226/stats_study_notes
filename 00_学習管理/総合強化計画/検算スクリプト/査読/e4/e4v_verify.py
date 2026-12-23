import numpy as np, sympy as sp
from scipy.optimize import brentq
from scipy.stats import norm
rng = np.random.default_rng(20261224)

print("== fix2: binomial variance of dN/Y and Greenwood factor")
Y, d = sp.symbols('Y d', positive=True)
q = d/Y
nl = sp.simplify(q*(1-q)/Y - d*(Y-d)/Y**3)
gw = sp.simplify(q*(1-q)/Y/(1-q)**2 - d/(Y*(Y-d)))
print(nl, gw)

print("== fix3: marginal HR, binary X")
def HR(A, r, w1, p=.5):
    S = lambda a: (1-p)*np.exp(-a)+p*np.exp(-w1*a)
    D = lambda a: (1-p)*np.exp(-a)+p*w1*np.exp(-w1*a)
    return r*(D(r*A)/S(r*A))/(D(A)/S(A))
A = np.linspace(0, 12, 200001)
h = HR(A, 1.5, 20.)
i = h.argmin(); print("min", h[i], "at A", A[i], "HR(0)", h[0], "HR(12)", h[-1], "max", h.max())
h = HR(A, 1/1.5, 20.); print("r<1: max", h.max(), "min", h.min(), "end", h[-1])
# survival curves themselves do not cross when r>1
# general W with ess inf w0>0: m(a)->w0 so HR->r

print("== fix1: birth-death mean of sqrt(Om)(X/Om - xbar)")
for Om in (1e2, 1e4, 1e6): print(Om, Om**.25*np.exp(-1))

print("== toggle: number of fixed points and Schwarzian")
u, n, al = sp.symbols('u n alpha', positive=True)
f = al/(1+u**n)
f1 = sp.diff(f, u); S = sp.diff(f, u, 3)/f1 - sp.Rational(3, 2)*(sp.diff(f, u, 2)/f1)**2
print("Schwarzian + (n^2-1)/(2u^2) =", sp.simplify(S+(n**2-1)/(2*u**2)))
def count(nh, a):
    ff = lambda x: a/(1+x**nh)
    x = np.concatenate([np.geomspace(1e-9, 1e-2, 40000), np.linspace(1e-2, a, 400000)[1:]])
    g = ff(ff(x))-x
    return int(np.sum(np.sign(g[:-1]) != np.sign(g[1:])))
for nh in (1.1, 1.5, 2, 2.5, 3, 5, 8):
    ac = nh*(nh-1)**(-(nh+1)/nh)
    print(nh, round(ac, 4), [count(nh, ac*c) for c in (.5, .97, 1.03, 1.5, 3)])

print("== Poisson counterexample")
k, m = sp.symbols('k m', positive=True)
print(sp.simplify(sp.summation(k*(k-1)*sp.exp(-m)*m**k/sp.factorial(k), (k, 0, sp.oo))))

print("== (H) OU hazard t=5, kappa=.9, x=1")
def oh(t, x, kap, s, e=1e-5):
    S = lambda t: 2*norm.cdf(x/np.sqrt(s*s*np.expm1(2*kap*t)/(2*kap)))-1
    return -(np.log(S(t+e))-np.log(S(t-e)))/(2*e)
print("sigma=1:", oh(5, 1, .9, 1.), " sigma=1.4:", oh(5, 1, .9, 1.4))

print("== (E) log-rank and Hall-Wellner")
def logrank(R, n1, n2, c):
    n = n1+n2
    T = rng.exponential(1, (R, n)); C = rng.exponential(1/c, (R, n))
    X = np.minimum(T, C); D = T <= C
    o = np.argsort(X, 1); D = np.take_along_axis(D, o, 1); G = o < n1
    Yt = n-np.arange(n); Y1 = G[:, ::-1].cumsum(1)[:, ::-1]
    Z = (D*(G-Y1/Yt)).sum(1); V = (D*Y1*(Yt-Y1)/Yt**2).sum(1)
    return Z, V
Z = []; V = []
for _ in range(10):
    z, v = logrank(40000, 20, 30, .3); Z.append(z); V.append(v)
Z = np.concatenate(Z); V = np.concatenate(V)
print("Var Z", Z.var(), "+-", np.std((Z-Z.mean())**2)/np.sqrt(Z.size), " E V", V.mean())
# Hall-Wellner coverage, n=300, tau=1.5, cens .3; critical value from simulated bridge on [0, K(tau)]
nn = 300; tau = 1.5; c = .3
sig2 = (np.exp((1+c)*tau)-1)/(1+c); K = sig2/(1+sig2)
grid = 2000; W = np.cumsum(rng.standard_normal((20000, grid)), 1)/np.sqrt(grid)
tt = np.arange(1, grid+1)/grid; B = W-W[:, -1:]*tt
crit = np.quantile(np.abs(B[:, tt <= K]).max(1), .95)
print("K", K, "crit", crit)
R = 8000; T = rng.exponential(1, (R, nn)); C = rng.exponential(1/c, (R, nn))
X = np.minimum(T, C); D = T <= C; o = np.argsort(X, 1); X = np.take_along_axis(X, o, 1); D = np.take_along_axis(D, o, 1)
Yt = nn-np.arange(nn)
KM = np.cumprod(1-D/Yt, 1); s2 = nn*np.cumsum(D/(Yt*np.maximum(Yt-1, 1)), 1)
KMl = np.hstack([np.ones((R, 1)), KM[:, :-1]]); s2l = np.hstack([np.zeros((R, 1)), s2[:, :-1]])
ok = X <= tau; St = np.exp(-X)
e1 = np.abs(KM-St)/(KM*(1+s2)); e2 = np.abs(KMl-St)/(KMl*(1+s2l))
sup = np.sqrt(nn)*np.maximum(np.where(ok, e1, 0), np.where(ok, e2, 0)).max(1)
print("HW coverage", (sup <= crit).mean())
