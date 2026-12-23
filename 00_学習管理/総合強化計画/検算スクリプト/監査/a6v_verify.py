import itertools as it
import numpy as np
import sympy as sp
from scipy import stats, special, optimize, integrate

rng = np.random.default_rng(20261224)

print("== A6-1 Hodges-Lehmann sign, asymmetric F (exponential) ==")
D = 1.5
X = rng.exponential(size=1500); Y = rng.exponential(size=1500) + D   # G(x)=F(x-D)
print("check G(x)=F(x-D) at 2.5:", (Y <= 2.5).mean(), 1 - np.exp(-(2.5 - D)))
print("med(X-Y)", np.median(X[:, None] - Y[None]), "med(Y-X)", np.median(Y[:, None] - X[None]))

print("== A6-2 ARE sign/signed-rank = f(0)^2/(3 (int f^2)^2) ==")
for nm, d in [("normal", stats.norm), ("laplace", stats.laplace), ("logistic", stats.logistic),
              ("t3", stats.t(3)), ("t2", stats.t(2)), ("cauchy", stats.cauchy), ("uniform", stats.uniform(-1, 2))]:
    I = 2 * integrate.quad(lambda x: d.pdf(x) ** 2, 0, np.inf if nm != "uniform" else 1)[0]
    print(nm, d.pdf(0) ** 2 / (3 * I ** 2))
def st(Z):
    n = Z.shape[1]
    r = np.argsort(np.argsort(abs(Z), 1), 1) + 1
    return (Z > 0).sum(1), (r * (Z > 0)).sum(1)
# exact randomised size-5% one-sided tests, small n=20
n = 20
pt = stats.binom.pmf(np.arange(n + 1), n, .5)
pw = np.array([1.0])
for j in range(1, n + 1):
    q = np.zeros(len(pw) + j); q[:len(pw)] += pw / 2; q[j:] += pw / 2; pw = q
def phi(pmf, a=.05):
    out = np.zeros(len(pmf)); s = 0
    for k in range(len(pmf) - 1, -1, -1):
        if s + pmf[k] <= a: out[k] = 1; s += pmf[k]
        else: out[k] = (a - s) / pmf[k]; break
    return out
ft, fw = phi(pt), phi(pw)
for nm, g in [("laplace", lambda s: rng.laplace(size=s)), ("normal", lambda s: rng.normal(size=s))]:
    for d in (.2, .4):
        T, W = st(g((200000, n)) + d)
        print(nm, "n=20 shift", d, "sign", ft[T].mean().round(4), "signed-rank", fw[W].mean().round(4))

print("== A6-3 gamma ==")
b0, b1, k, y, x = sp.symbols('b0 b1 k y x', positive=True)
mu = sp.exp(b0 + b1 * x)
l = k * sp.log(k) - sp.loggamma(k) + (k - 1) * sp.log(y) - k * sp.log(mu) - k * y / mu
c = sp.simplify(sp.diff(l, b1, k)); print("cross deriv", c, " E ->", sp.simplify(c.subs(y, mu)))
Xg = np.c_[np.ones(60), rng.normal(size=60)]; bt = np.array([.3, .5]); yg = rng.gamma(2.5, np.exp(Xg @ bt) / 2.5)
f = lambda p: -np.sum(np.exp(p[2]) * p[2] - special.gammaln(np.exp(p[2])) + (np.exp(p[2]) - 1) * np.log(yg)
                      - np.exp(p[2]) * (Xg @ p[:2]) - np.exp(p[2]) * yg * np.exp(-Xg @ p[:2]))
r = optimize.minimize(f, [0, 0, 0], method="Nelder-Mead", options=dict(xatol=1e-10, fatol=1e-12, maxiter=9999, maxfev=9999)).x
bh = optimize.fsolve(lambda b: Xg.T @ (yg * np.exp(-Xg @ b) - 1), [0, 0]); m = np.exp(Xg @ bh)
kh = optimize.brentq(lambda k: np.sum(np.log(k) + 1 - special.psi(k) + np.log(yg / m) - yg / m), .01, 100)
m0 = np.exp(Xg @ bt)
k0 = optimize.brentq(lambda k: np.sum(np.log(k) + 1 - special.psi(k) + np.log(yg / m0) - yg / m0), .01, 100)
print("joint", r[:2], np.exp(r[2]), "two-step", bh, kh, " k-hat with TRUE mu fixed", k0)

print("== A6-4 Cook ==")
x5 = np.array([1, 2, 3, 4, 10.]); y5 = np.array([2, 3, 5, 5, 6.])
def cook(x, y):
    X = np.c_[np.ones(len(x)), x]; H = X @ np.linalg.inv(X.T @ X) @ X.T; e = y - H @ y; h = np.diag(H)
    s2 = e @ e / (len(x) - 2); r = e / np.sqrt(s2 * (1 - h)); D = r ** 2 / 2 * h / (1 - h)
    # direct definition by deletion
    b = np.linalg.lstsq(X, y, rcond=None)[0]; Dd = []
    for i in range(len(x)):
        bi = np.linalg.lstsq(np.delete(X, i, 0), np.delete(y, i), rcond=None)[0]; Dd.append((b - bi) @ X.T @ X @ (b - bi) / 2 / s2)
    return r, h, D, np.array(Dd)
for a in cook(x5, y5): print(np.round(a, 4))
x10 = np.r_[np.arange(9) / 10, 20.]
base = rng.normal(size=9)
for last in np.linspace(-60, 60, 2401):
    rr, h, DD, Dd = cook(x10, np.r_[base, last])
    if .3 < abs(rr[-1]) < .5: print("leverage only: r", rr[-1], "h", h[-1], "D", DD[-1], Dd[-1], "largest |r|", abs(rr).max()); break
mx = 0
for _ in range(20000):
    nn = rng.integers(5, 12); rr, h, DD, _d = (lambda x, y: cook(x, y))(rng.normal(size=nn), rng.standard_t(1, size=nn)) if _ < 3000 else (np.zeros(1), np.ones(1), np.zeros(1), 0)
    if _ < 3000: mx = max(mx, DD[h < 2 / nn].max())
print("max D among points with below-average leverage (bound 1):", mx)

print("== A6-6 canonical: joint (beta,phi) cross derivative ==")
e_, ph, Y_ = sp.symbols('eta phi y'); bf = sp.Function('b')
lg = (Y_ * e_ - bf(e_)) / ph
print("d2/deta2", sp.diff(lg, e_, 2), "| d2/deta dphi", sp.simplify(sp.diff(lg, e_, ph)))

print("== A6-8 Kendall covariances with x fixed ==")
n = 5; P = list(it.permutations(range(n))); pairs = list(it.combinations(range(n), 2))
A = np.array([[np.sign(p[j] - p[i]) for i, j in pairs] for p in P]); C = A.T @ A / len(P)
from collections import Counter
print("share1 values", Counter(round(C[a, b], 4) for a in range(10) for b in range(10) if len(set(pairs[a]) & set(pairs[b])) == 1))
print("share0 values", Counter(round(C[a, b], 4) for a in range(10) for b in range(10) if not set(pairs[a]) & set(pairs[b])))
print("Var(C-D)", C.sum(), n * (n - 1) * (2 * n + 5) / 18, "count", n * (n - 1) * (n - 2))

print("== A6-9 tau_b ==")
a = np.array([1, 2, 2, 3, 4]); c = np.array([1, 1, 2, 3, 3])
prs = list(it.combinations(range(5), 2)); s = [np.sign(a[i] - a[j]) * np.sign(c[i] - c[j]) for i, j in prs]
nx = sum(a[i] != a[j] for i, j in prs); ny = sum(c[i] != c[j] for i, j in prs)
print("tau_b", sum(s) / np.sqrt(nx * ny), stats.kendalltau(a, c)[0], "gamma", sum(s) / sum(abs(v) for v in s), "untied pairs x,y", nx, ny)

print("== A6-10 contrast ==")
cc = np.array([-7, -3, 1, 9.]); d = np.array([0, 10, 20, 40.]); m = np.array([5, 5.4, 6, 7.2])
Z = cc @ m / np.sqrt(4 * (cc @ cc) / 10); b = (d - d.mean()) @ m / ((d - d.mean()) ** 2).sum(); res = m - m.mean() - b * (d - d.mean())
print("Z", Z, "lack-of-fit chi2_2", 10 * (res @ res) / 4, "p", stats.chi2.sf(10 * (res @ res) / 4, 2))
m2 = np.array([5, 5, 5, 7.]); print("(5,5,5,7) Z", cc @ m2 / np.sqrt(56))
