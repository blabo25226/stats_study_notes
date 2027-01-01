import math
import numpy as np

try:
    from scipy import integrate, stats
    HAVE_SCIPY = True
except Exception as e:  # pragma: no cover
    HAVE_SCIPY = False
    print("scipy missing:", e)

rng = np.random.default_rng(20261223)

# 1. 3-dim Bessel: E_x[1/|B_t|] = (2 Phi(|x|/sqrt t) - 1)/|x|,  sup_t E|B_t|^{-2} < inf
print("== 1. inverse 3-dim Bessel ==")
r0 = 1.0
for t in [0.1, 0.5, 1.0, 4.0, 25.0]:
    z = rng.standard_normal((400000, 3)) * math.sqrt(t)
    z[:, 0] += r0
    inv = 1.0 / np.linalg.norm(z, axis=1)
    mc = inv.mean()
    se = inv.std(ddof=1) / math.sqrt(len(inv))
    th = (2 * 0.5 * (1 + math.erf(r0 / math.sqrt(t) / math.sqrt(2))) - 1) / r0
    line = "t=%5.1f  MC=%.5f (se %.5f)  theory=%.5f  z=%.2f" % (t, mc, se, th, (mc - th) / se)
    if HAVE_SCIPY:
        def dens2(r, t=t):
            c = 1.0 / (r0 * math.sqrt(2 * math.pi * t))
            return c * (math.exp(-(r - r0) ** 2 / (2 * t)) - math.exp(-(r + r0) ** 2 / (2 * t))) / r
        val, err = integrate.quad(dens2, 0, np.inf, limit=400)
        line += "   E|B_t|^-2=%.5f" % val
    print(line)

# 2. Poisson: E int N_s dM_s = lambda t (non-predictable), E int N_{s-} dM_s = 0
print("== 2. predictable vs non-predictable integrand ==")
lam, T, n = 2.0, 1.5, 200000
a = np.empty(n)
b = np.empty(n)
for i in range(n):
    k = rng.poisson(lam * T)
    times = np.sort(rng.uniform(0, T, size=k))
    # int_0^T N_s ds = sum_j (T - t_j)
    area = (T - times).sum()
    a[i] = k * (k + 1) / 2 - lam * area   # integrand N_s
    b[i] = k * (k - 1) / 2 - lam * area   # integrand N_{s-}
print("non-predictable mean=%.4f (se %.4f)  theory lambda*T=%.4f" % (a.mean(), a.std(ddof=1) / math.sqrt(n), lam * T))
print("predictable     mean=%.4f (se %.4f)  theory 0" % (b.mean(), b.std(ddof=1) / math.sqrt(n)))

# 3. First passage of W_t + mu t to level a: density a/sqrt(2 pi t^3) exp(-(a-mu t)^2/(2t))
print("== 3. first passage with drift ==")
if HAVE_SCIPY:
    aa = 1.0
    for mu in [0.5, -0.5, 0.0]:
        f = lambda t: aa / math.sqrt(2 * math.pi * t ** 3) * math.exp(-(aa - mu * t) ** 2 / (2 * t))
        mass = integrate.quad(f, 0, 1, limit=400)[0] + integrate.quad(f, 1, np.inf, limit=400)[0]
        line = "mu=%+.1f total mass=%.6f  exp(2 mu a)^-=%.6f" % (mu, mass, min(1.0, math.exp(2 * mu * aa)))
        if mu > 0:
            m1 = integrate.quad(lambda t: t * f(t), 0, 1)[0] + integrate.quad(lambda t: t * f(t), 1, np.inf, limit=400)[0]
            m2 = integrate.quad(lambda t: t * t * f(t), 0, 1)[0] + integrate.quad(lambda t: t * t * f(t), 1, np.inf, limit=400)[0]
            line += "  mean=%.5f (a/mu=%.5f) var=%.5f (a/mu^3=%.5f)" % (m1, aa / mu, m2 - m1 ** 2, aa / mu ** 3)
        print(line)
    # Laplace transform E exp(-s tau_a) = exp(-a sqrt(2 s)) for mu=0
    s = 0.7
    f0 = lambda t: aa / math.sqrt(2 * math.pi * t ** 3) * math.exp(-aa ** 2 / (2 * t)) * math.exp(-s * t)
    lt = integrate.quad(f0, 0, 1)[0] + integrate.quad(f0, 1, np.inf)[0]
    print("Laplace: %.6f vs %.6f" % (lt, math.exp(-aa * math.sqrt(2 * s))))

# 4. Fubini counterexample: int_0^1 int_0^1 (x^2-y^2)/(x^2+y^2)^2 dy dx = pi/4
print("== 4. iterated integrals ==")
if HAVE_SCIPY:
    inner = lambda x: integrate.quad(lambda y: (x * x - y * y) / (x * x + y * y) ** 2, 0, 1, limit=200)[0]
    v = integrate.quad(inner, 1e-9, 1, limit=200)[0]
    print("dy dx = %.5f  pi/4 = %.5f" % (v, math.pi / 4))

# 5. Gamma frailty: posterior mean of Z given N_t = n equals (k+n)/(theta+lam t)
print("== 5. gamma frailty intensity ==")
k0, theta, lam2, t2 = 2.0, 3.0, 1.5, 2.0
Z = rng.gamma(shape=k0, scale=1 / theta, size=2000000)
N = rng.poisson(Z * lam2 * t2)
for nn in [0, 1, 3]:
    sel = Z[N == nn]
    print("n=%d  MC E[Z|N]=%.4f  theory=%.4f" % (nn, sel.mean(), (k0 + nn) / (theta + lam2 * t2)))

# 6. Galton-Watson: Var W = sigma^2/(m(m-1)) for Poisson(m) offspring
print("== 6. GW limit variance ==")
m = 1.5
reps, gens = 200000, 14
Zt = np.ones(reps, dtype=np.int64)
for g in range(gens):
    Zt = rng.poisson(m * Zt)
W = Zt / m ** gens
exact_n = (m / (m * (m - 1))) * (1 - m ** (-gens))
print("mean W=%.4f  var W=%.4f  limit sigma^2/(m(m-1))=%.4f  finite-n=%.4f" % (W.mean(), W.var(), m / (m * (m - 1)), exact_n))
