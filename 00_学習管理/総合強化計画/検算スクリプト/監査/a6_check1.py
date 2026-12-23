import itertools
import math
import numpy as np
from scipy import stats

print("== rank-sum example 2: m=n=8, U=56 exact two-sided p ==")
m = n = 8
N = m + n
cnt = 0
tot = 0
for S in itertools.combinations(range(1, N + 1), m):
    tot += 1
    U = sum(S) - m * (m + 1) // 2
    if U >= 56:
        cnt += 1
print(cnt, tot, 2 * cnt / tot)

print("== KS n=5 D=0.58 ==")
print("sf", stats.kstwo.sf(0.58, 5), "crit 5%", stats.kstwo.ppf(0.95, 5))

print("== hypergeom tail P(a>=12), N=100,K=30,n=20 ==")
print(stats.hypergeom.sf(11, 100, 30, 20))

print("== sign test 2P(T<=11), Bin(36,.5) ==")
print(2 * stats.binom.cdf(11, 36, 0.5))

print("== size of |T|>2.136 under t18 ==")
print(2 * stats.t.sf(2.1358, 18))

print("== signed-rank n=8: #subsets with sum<=5 ==")
c = 0
for r in range(0, 9):
    for S in itertools.combinations(range(1, 9), r):
        if sum(S) <= 5:
            c += 1
print(c, 2 * c / 256)

print("== Var(tau), Var(r_s) n=5 brute force; counts ==")
n = 5
taus = []
rss = []
inv_le2 = 0
d2_le4 = 0
for p in itertools.permutations(range(1, n + 1)):
    inv = sum(1 for i in range(n) for j in range(i + 1, n) if p[i] > p[j])
    tau = (n * (n - 1) / 2 - 2 * inv) / (n * (n - 1) / 2)
    d2 = sum((i + 1 - p[i]) ** 2 for i in range(n))
    rs = 1 - 6 * d2 / (n * (n * n - 1))
    taus.append(tau)
    rss.append(rs)
    if inv <= 2:
        inv_le2 += 1
    if d2 <= 4:
        d2_le4 += 1
print("var tau", np.var(taus), 2 * (2 * n + 5) / (9 * n * (n - 1)))
print("var rs", np.var(rss), 1 / (n - 1))
print("inv<=2", inv_le2, "d2<=4", d2_le4)

print("== tie-corrected variance rank-sum: brute force ==")
vals = [1, 2, 2, 2, 3, 4, 4, 5, 6]
ranks = stats.rankdata(vals)
N = len(vals)
m = 4
n = N - m
sums = [sum(ranks[list(S)]) for S in itertools.combinations(range(N), m)]
_, counts = np.unique(vals, return_counts=True)
tie = sum(t**3 - t for t in counts)
print(np.var(sums), m * n / 12 * ((N + 1) - tie / (N * (N - 1))))

print("== tie-corrected variance signed-rank: brute force ==")
absd = [1, 1, 2, 3, 3, 3, 4]
r = stats.rankdata(absd)
nn = len(r)
ws = []
for signs in itertools.product([0, 1], repeat=nn):
    ws.append(sum(ri * s for ri, s in zip(r, signs)))
_, counts = np.unique(absd, return_counts=True)
tie = sum(t**3 - t for t in counts)
print(np.var(ws), nn * (nn + 1) * (2 * nn + 1) / 24 - tie / 48)

print("== exp(1.768) ==", math.exp(1.768))

print("== leave-one-out sigma and Cook identity ==")
rng = np.random.default_rng(0)
nobs, p1 = 12, 3
X = np.column_stack([np.ones(nobs), rng.normal(size=(nobs, p1 - 1))])
y = rng.normal(size=nobs)
XtXi = np.linalg.inv(X.T @ X)
H = X @ XtXi @ X.T
beta = XtXi @ X.T @ y
e = y - X @ beta
s2 = e @ e / (nobs - p1)
i = 4
Xi = np.delete(X, i, 0)
yi = np.delete(y, i)
bi = np.linalg.lstsq(Xi, yi, rcond=None)[0]
ei = yi - Xi @ bi
s2i = ei @ ei / (nobs - p1 - 1)
print(s2i, ((nobs - p1) * s2 - e[i] ** 2 / (1 - H[i, i])) / (nobs - p1 - 1))
D = (beta - bi) @ X.T @ X @ (beta - bi) / (p1 * s2)
ri2 = e[i] ** 2 / (s2 * (1 - H[i, i]))
print(D, ri2 / p1 * H[i, i] / (1 - H[i, i]))

print("== permutation example: Var(D) brute force ==")
z = [1, 2, 3, 6, 7, 9]
Ds = []
for S in itertools.combinations(range(6), 3):
    u = [z[k] for k in S]
    v = [z[k] for k in range(6) if k not in S]
    Ds.append(np.mean(u) - np.mean(v))
print(np.var(Ds), 296 / 45)

print("== Simes area ==")
# P(p(1)<=0.025 or p(2)<=0.05) for independent uniforms
print(1 - (0.975**2 - 0.025**2))

print("== NB: r mu (r+y)/(r+mu)^2 hessian check via sympy ==")
import sympy as sp
b, x, yv, rr, t = sp.symbols('b x y r t', positive=True)
mu = t * sp.exp(x * b)
ell = -(yv + rr) * sp.log(rr + mu) + yv * sp.log(mu)
print(sp.simplify(sp.diff(ell, b) - x * rr * (yv - mu) / (rr + mu)))
print(sp.simplify(sp.diff(ell, b, 2) + rr * mu * (rr + yv) / (rr + mu) ** 2 * x**2))

print("== Gamma shape score ==")
k, muv = sp.symbols('k mu', positive=True)
ellg = k * sp.log(k) - sp.loggamma(k) + (k - 1) * sp.log(yv) - k * sp.log(muv) - k * yv / muv
print(sp.simplify(sp.diff(ellg, k) - (sp.log(k) + 1 - sp.digamma(k) + sp.log(yv / muv) - yv / muv)))
