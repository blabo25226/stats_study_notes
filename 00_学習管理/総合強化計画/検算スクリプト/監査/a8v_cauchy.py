# A8-2: Fisher scoring for the Cauchy location parameter, vectorised over samples
# usage: python a8v_cauchy.py [n ...]   (default: 3 5 10 20 50; run each n in its own process to save time)
import sys
import numpy as np, sympy as sp
NS = tuple(int(a) for a in sys.argv[1:]) or (3, 5, 10, 20, 50)
rng = np.random.default_rng(20261224)
def step(th, x):
    d = x - th[:, None]
    return th + 4/x.shape[1]*np.sum(d/(1+d*d), axis=1)
def ll(th, x): return -np.sum(np.log1p((x-th[:, None])**2), axis=1)
def obs(th, x):
    d2 = (x-th[:, None])**2
    return np.sum(2*(1-d2)/(1+d2)**2, axis=1)

u = sp.symbols('u', real=True)
F = u*(1-4/(1+u**2))
print("n=1: F'(0) =", sp.diff(F, u).subs(u, 0), " F(1) =", F.subs(u, 1), " F(-1) =", F.subs(u, -1))

x = np.array([[-.1, 0., .1]]); th = np.array([.05]); l0 = ll(th, x)[0]; tr = []
for _ in range(2000): th = step(th, x); tr.append(th[0])
print("data (-.1,0,.1): J(0) =", obs(np.zeros(1), x)[0], " rate 1-J/(n/2) =", 1-obs(np.zeros(1), x)[0]/1.5,
      " last iterates", tr[-4:], " loglik start/end", l0, ll(th, x)[0])

N, K = 20000, 1000
for n in NS:
    rng = np.random.default_rng([20261224, n])
    x = rng.standard_cauchy((N, n)); th = np.median(x, axis=1); l = ll(th, x)
    down = np.zeros(N, bool)
    for k in range(K):
        new = step(th, x); ln = ll(new, x)
        down |= ln < l - 1e-9
        d = np.abs(new-th); th, l = new, ln
    # global MLE by starting damped Newton-free search: local grid around each observation
    best = np.full(N, -np.inf); mle = np.zeros(N)
    for off in np.linspace(-1, 1, 81):
        for i in range(n):
            t = x[:, i]+off; v = ll(t, x); w = v > best
            best[w], mle[w] = v[w], t[w]
    for h in np.geomspace(.025, 1e-7, 40):       # shrinking pattern search
        for s in (-h, h):
            t = mle+s; v = ll(t, x); w = v > best
            best[w], mle[w] = v[w], t[w]
    print(f"n={n:3d} last step>1e-6 after {K}: {np.mean(d > 1e-6):.4f}  >1e-2: {np.mean(d > 1e-2):.4f}"
          f"  loglik fell at some step: {down.mean():.4f}  P(J(MLE)>n): {np.mean(obs(mle, x) > n):.4f}")
