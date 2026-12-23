# A1 audit: measure theory note -- checks of candidate issues
import numpy as np
import sympy as sp

print('=== counting measure on N, f(n) = (-1)^(n+1)/n ===')
n = np.arange(1, 2_000_001, dtype=float)
f = np.where(n % 2 == 1, 1.0, -1.0) / n
print('  ordered partial sum (N=2e6) = %.8f   ln2 = %.8f' % (f.sum(), np.log(2)))
for N in [10**2, 10**4, 10**6]:
    fp = f[:N][f[:N] > 0].sum(); fm = -f[:N][f[:N] < 0].sum()
    print('  N=%8d: sum f+ = %.4f, sum f- = %.4f (both diverge like (1/2) ln N)' % (N, fp, fm))
# rearrangement: two positive terms then one negative -> (3/2) ln 2
pos = 1.0 / np.arange(1, 4_000_001, 2)
neg = 1.0 / np.arange(2, 2_000_001, 2)
m = len(neg)
s = pos[:2 * m].sum() - neg.sum()
print('  rearranged (2 pos, 1 neg) partial sum = %.8f   (3/2) ln2 = %.8f' % (s, 1.5 * np.log(2)))
print('  => int f d# is undefined (inf - inf); "sum_x f(x)" depends on the enumeration.')

k = sp.symbols('k', integer=True, positive=True)
print('  sympy: sum 1/(2k-1) =', sp.summation(1 / (2 * k - 1), (k, 1, sp.oo)), '; sum 1/(2k) =', sp.summation(1 / (2 * k), (k, 1, sp.oo)))

print('=== discrete measure mu = sum p_n delta_{x_n}, p_n = 2^-n, f(x_n) = (-2)^n / n ===')
# p_n f(x_n) = (-1)^n / n : conditionally convergent, int |f| dmu = sum 1/n = inf
print('  sum p_n |f(x_n)| =', sp.summation(sp.Rational(1, 1) / k, (k, 1, sp.oo)), ';  ordered sum p_n f(x_n) =', sp.summation((-1) ** k / k, (k, 1, sp.oo)))

print('=== uncountable index set: sum over x in [0,1] of f(x)=1 on a countable set, finite total ===')
print('  if sum_{x in X} f(x) := sup over finite subsets < inf (f>=0), then {f>1/m} is finite for each m,')
print('  so {f>0} is countable. e.g. total=1 forces #{f>1/m} <= m.')

print('=== sigma-finite: finite measure is sigma-finite with A_n = X ===')
print('  mu(X)<inf: take A_n = X for all n -> mu(A_n)<inf and union = X.')

print('=== Tonelli with f>=0 only a.e.: f(x,y)= sign(y) 1_{x=0} on R^2 ===')
y = sp.symbols('y', real=True)
print('  int_0^inf 1 dy =', sp.integrate(1, (y, 0, sp.oo)), ', int_-inf^0 1 dy =', sp.integrate(1, (y, -sp.oo, 0)), '=> inner integral at x=0 is inf - inf (undefined)')
print('  {f<0} = {0} x (-inf,0) has Lebesgue measure 0 in R^2, so f>=0 a.e. holds.')

print('=== total variation: finite partitions suffice (toy check on a finite space) ===')
rng = np.random.default_rng(1)
w = rng.normal(size=8)  # signed measure on {0..7}
tv = np.abs(w).sum()
best2 = abs(w[w > 0].sum()) + abs(w[w <= 0].sum())  # two-set (Hahn) partition
print('  |nu|(X) = %.6f, Hahn two-set partition value = %.6f' % (tv, best2))
