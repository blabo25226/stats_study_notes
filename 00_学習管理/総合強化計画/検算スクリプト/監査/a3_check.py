import numpy as np
from scipy import stats, optimize
from itertools import product
# Fisher / binomial
print("fisher", stats.fisher_exact([[12, 38], [4, 46]])[1])
print("bin22", 2 * stats.binom.cdf(6, 22, .5), "bin20<=7", stats.binom.cdf(7, 20, .5))
# group sequential
z1 = stats.norm.isf(.0125); r = np.sqrt(.5)
mv = stats.multivariate_normal([0, 0], [[1, r], [r, 1]])
f = lambda z: stats.norm.cdf(z1) - mv.cdf([z1, z]) - .0375
print("z1", z1, "z2", optimize.brentq(f, 1, 2.5), "single", stats.norm.isf(.0375))
# two-stage
def eff(p, n1, r1, n2, r):
    return sum(stats.binom.pmf(x, n1, p) * stats.binom.sf(r - x, n2, p) for x in range(r1 + 1, n1 + 1))
print("2stage", eff(.2, 4, 0, 6, 3), 1 - eff(.5, 4, 0, 6, 3), stats.binom.sf(3, 10, .2), stats.binom.cdf(3, 10, .5))
# exponential Wald power, lambda1 = 3 lambda0
for n in (12, 13, 24):
    print("exp n", n, stats.gamma.cdf(3 * n * (1 - 1.96 / np.sqrt(n)), n), "size", stats.gamma.cdf(n * (1 - 1.96 / np.sqrt(n)), n))
# nonrandomized MP without alpha = P0(L>k)
f0 = np.array([.25] * 4); f1 = np.array([.4, .4, .1, .1]); a = .25
print("sizes P0(L>k):", sorted({float(f0[(f1 / f0) > k].sum()) for k in (0, .4, 1, 1.6, 2)}))
res = optimize.linprog(-f1, A_ub=[f0], b_ub=[a], bounds=[(0, 1)] * 4)
best = max(((f1[list(map(bool, s))].sum(), s) for s in product([0, 1], repeat=4) if f0[list(map(bool, s))].sum() <= a + 1e-12))
print("MP power (LP)", -res.fun, "best nonrandomized", best)
# two-sided LRT vs one-sided, normal mean delta=2
d = 2
print("LRT", stats.norm.sf(1.96 - d) + stats.norm.cdf(-1.96 - d), "one-sided", stats.norm.sf(1.645 - d))
# uniform(0,theta) MLR: size of {ratio>k}
rng = np.random.default_rng(0); n = 5
T = rng.uniform(0, 1, (200000, n)).max(1); ratio = np.where(T <= 1, (1 / 1.5) ** n, np.inf)
print("uniform sizes of {ratio>k}", {k: float((ratio > k).mean()) for k in (.05, .13, .14, 1)})
# logrank examples
print("log .8 + log 1.25 =", np.log(.8) + np.log(1.25))
