# Check 2: bursty models with feedback (continuous Friedman-type, discrete), Lyapunov (LNA),
# CME vs diffusion-approximation quasi-potential and exact mean first passage times.
import numpy as np
from scipy import integrate, linalg, optimize

rng = np.random.default_rng(7)

print("=== (1) continuous bursty model with feedback: zero-flux integral equation ===")
a, b, H, K, eps = 10.0, 5.0, 4.0, 30.0, 0.2


def c_rep(y):
    return K ** H / (K ** H + y ** H) + eps


def p_rep(x):  # unnormalised
    return x ** (a * (1 + eps) - 1) * np.exp(-x / b) * (1 + (x / K) ** H) ** (-a / H)


def c_act(y):
    return eps + y ** H / (K ** H + y ** H)


def p_act(x):
    return x ** (a * eps - 1) * np.exp(-x / b) * (1 + (x / K) ** H) ** (a / H)


for name, c, p in (("repression", c_rep, p_rep), ("activation", c_act, p_act)):
    worst = 0.0
    for x in (2.0, 10.0, 25.0, 40.0, 70.0, 120.0):
        lhs = x * p(x)
        rhs = a * integrate.quad(lambda y: c(y) * p(y) * np.exp(-(x - y) / b), 0, x, limit=200)[0]
        worst = max(worst, abs(lhs - rhs) / abs(lhs))
    print(name, ": max relative residual of  x p(x) = a int_0^x c p e^{-(x-y)/b} dy :", worst)

Z = integrate.quad(p_rep, 0, np.inf, limit=300)[0]
mean_f = integrate.quad(lambda x: x * p_rep(x), 0, np.inf, limit=300)[0] / Z
var_f = integrate.quad(lambda x: x * x * p_rep(x), 0, np.inf, limit=300)[0] / Z - mean_f ** 2
# PDMP simulation with thinning; sample just before candidate events (PASTA)
dl = 1.0
kb = a * dl
cmax = 1.0 + eps
ncand = 600_000
E = rng.exponential(size=ncand) / (kb * cmax)
U = rng.random(ncand)
B = rng.exponential(scale=b, size=ncand)
x = 20.0
xs = np.empty(ncand)
for i in range(ncand):
    x *= np.exp(-dl * E[i])
    xs[i] = x
    if U[i] * cmax < c_rep(x):
        x += B[i]
xs = xs[5000:]
print("repression: formula mean, var =", mean_f, var_f, " simulation mean, var =", xs.mean(), xs.var())
qs = [0.1, 0.5, 0.9]
grid = np.linspace(1e-6, 200, 200001)
cdf = np.cumsum(p_rep(grid)); cdf /= cdf[-1]
print("quantiles formula:", [float(grid[np.searchsorted(cdf, q)]) for q in qs], " simulation:", np.quantile(xs, qs))
xg = np.linspace(0.01, 150, 30000)
pa = p_act(xg)
mods = [float(xg[i]) for i in range(1, len(xg) - 1) if pa[i] > pa[i - 1] and pa[i] > pa[i + 1]]
print("activation (a eps = 2): interior modes of p(x):", mods)

print("=== (2) discrete bursty model with feedback: product formula vs truncated CME ===")
aD, bD = 6.0, 3.0
q = bD / (1 + bD)
N = 400


def cD(n):
    return 0.15 + n ** 2 / (15.0 ** 2 + n ** 2)


Q = np.zeros((N + 1, N + 1))
for n in range(N + 1):
    for j in range(1, N - n + 1):
        Q[n, n + j] += aD * cD(n) * (1 - q) * q ** j
    if n > 0:
        Q[n, n - 1] += 1.0 * n
Q -= np.diag(Q.sum(axis=1))
A = Q.T.copy(); A[-1, :] = 1.0
rhs = np.zeros(N + 1); rhs[-1] = 1.0
p_num = np.linalg.solve(A, rhs)
logp = np.zeros(N + 1)
for n in range(1, N + 1):
    logp[n] = logp[n - 1] + np.log(q) - np.log(n) + np.log((n - 1) + aD * cD(n - 1))
p_for = np.exp(logp - logp.max()); p_for /= p_for.sum()
print("max|formula - CME| =", np.abs(p_for - p_num).max(), " (p max =", p_for.max(), ")")
md = [n for n in range(1, N) if p_for[n] > p_for[n - 1] and p_for[n] > p_for[n + 1]]
print("modes of discrete feedback model:", md, " p0>p1:", p_for[0] > p_for[1])

print("=== (3) Lyapunov equation: two-stage model and telegraph model ===")
km, dm, kp, dp = 2.0, 1.0, 10.0, 0.2
mbar = km / dm; pbar = km * kp / (dm * dp)
A2 = np.array([[-dm, 0.0], [kp, -dp]])
S = np.array([[1, -1, 0, 0], [0, 0, 1, -1]], dtype=float)
w = np.array([km, dm * mbar, kp * mbar, dp * pbar])
B2 = S @ np.diag(w) @ S.T
Sig = linalg.solve_continuous_lyapunov(A2, -B2)
print("two-stage: Fano_p Lyapunov =", Sig[1, 1] / pbar, " formula 1 + kp/(dm+dp) =", 1 + kp / (dm + dp))
print("           CV2_p =", Sig[1, 1] / pbar ** 2, " formula 1/<p> + (1/<m>) dp/(dm+dp) =", 1 / pbar + (1 / mbar) * dp / (dm + dp))
kon, koff, ksyn, dl = 0.5, 1.5, 20.0, 1.0
gbar = kon / (kon + koff); nbar = ksyn * gbar / dl
A3 = np.array([[-(kon + koff), 0.0], [ksyn, -dl]])
S3 = np.array([[1, -1, 0, 0], [0, 0, 1, -1]], dtype=float)
w3 = np.array([kon * (1 - gbar), koff * gbar, ksyn * gbar, dl * nbar])
B3 = S3 @ np.diag(w3) @ S3.T
Sig3 = linalg.solve_continuous_lyapunov(A3, -B3)
print("telegraph: Fano Lyapunov =", Sig3[1, 1] / nbar, " formula =", 1 + ksyn * koff / ((kon + koff) * (kon + koff + dl)),
      " Var(g) =", Sig3[0, 0], " gbar(1-gbar) =", gbar * (1 - gbar))

print("=== (4) quasi-potential: CME vs diffusion approximation ===")
k = 1.0
print("Poisson example: S_CME(0)/k =", 1.0, " S_FP(0)/k = 4 ln2 - 2 =", 4 * np.log(2) - 2,
      " numeric:", integrate.quad(lambda y: 2 * (y - k) / (y + k), k, 0)[0])
k0, k1, Kh = 0.05, 2.0, 1.0
lam = lambda x: k0 + k1 * x ** 2 / (Kh ** 2 + x ** 2)
mu = lambda x: x
roots = np.sort(np.roots([1.0, -(k0 + k1), Kh ** 2, -k0 * Kh ** 2]).real)
print("fixed points (low, saddle, high):", roots)
xl, xu, xh = roots
dS_cme_up = integrate.quad(lambda y: np.log(mu(y) / lam(y)), xl, xu)[0]
dS_fp_up = integrate.quad(lambda y: 2 * (mu(y) - lam(y)) / (mu(y) + lam(y)), xl, xu)[0]
dS_cme_dn = integrate.quad(lambda y: np.log(mu(y) / lam(y)), xh, xu)[0]
dS_fp_dn = integrate.quad(lambda y: 2 * (mu(y) - lam(y)) / (mu(y) + lam(y)), xh, xu)[0]
print("barrier low->high : CME", dS_cme_up, " FP", dS_fp_up)
print("barrier high->low : CME", dS_cme_dn, " FP", dS_fp_dn)


def mfpt_up(Om):
    """Exact MFPT of the birth-death chain from n_low to n_high (reflecting at 0)."""
    n0 = int(round(xl * Om)); Nt = int(round(xh * Om))
    n = np.arange(0, Nt + 1)
    lamn = Om * lam(n / Om)
    mun = Om * mu(n / Om)
    logpi = np.zeros(Nt + 1)
    logpi[1:] = np.cumsum(np.log(lamn[:-1]) - np.log(mun[1:]))
    cum = np.logaddexp.accumulate(logpi)
    terms = cum[n0:Nt] - np.log(lamn[n0:Nt]) - logpi[n0:Nt]
    return np.logaddexp.reduce(terms)


def mfpt_dn(Om):
    """Exact MFPT from n_high down to n_low (chain truncated far above n_high)."""
    n0 = int(round(xh * Om)); Nt = int(round(xl * Om)); Nmax = int(round(4 * xh * Om))
    n = np.arange(0, Nmax + 1)
    lamn = Om * lam(n / Om)
    mun = Om * mu(n / Om)
    logpi = np.zeros(Nmax + 1)
    logpi[1:] = np.cumsum(np.log(lamn[:-1]) - np.log(mun[1:]))
    # tail sums sum_{j>=m} pi_j
    tail = np.logaddexp.accumulate(logpi[::-1])[::-1]
    m = np.arange(Nt + 1, n0 + 1)
    terms = tail[m] - np.log(mun[m]) - logpi[m]
    return np.logaddexp.reduce(terms)


Oms = [100, 200, 400, 800]
lu = [mfpt_up(O) for O in Oms]
ld = [mfpt_dn(O) for O in Oms]
for i in range(1, len(Oms)):
    print("Omega", Oms[i - 1], "->", Oms[i], ": d lnT/dOmega  up =", (lu[i] - lu[i - 1]) / (Oms[i] - Oms[i - 1]),
          " down =", (ld[i] - ld[i - 1]) / (Oms[i] - Oms[i - 1]))
print("ratio of predicted rates exp(Omega (dS_cme - dS_fp)) at Omega=200: up",
      np.exp(200 * (dS_cme_up - dS_fp_up)), " down", np.exp(200 * (dS_cme_dn - dS_fp_dn)))
