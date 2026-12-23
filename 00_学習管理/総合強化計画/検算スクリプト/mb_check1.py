import numpy as np
from scipy import special, linalg, integrate, optimize

print("=== 1. telegraph model: stationary CME vs Poisson-Beta / 1F1 formula ===")
kon, koff, rho, delta = 0.7, 1.3, 15.0, 1.0
N = 120
dim = 2 * (N + 1)
Q = np.zeros((dim, dim))
def idx(g, n):
    return g * (N + 1) + n
for n in range(N + 1):
    # gene switching
    Q[idx(0, n), idx(1, n)] += kon
    Q[idx(1, n), idx(0, n)] += koff
    if n < N:
        Q[idx(1, n), idx(1, n + 1)] += rho
    if n > 0:
        Q[idx(0, n), idx(0, n - 1)] += delta * n
        Q[idx(1, n), idx(1, n - 1)] += delta * n
for i in range(dim):
    Q[i, i] = -Q[i].sum()
A = np.vstack([Q.T, np.ones(dim)])
rhs = np.zeros(dim + 1); rhs[-1] = 1
pi = np.linalg.lstsq(A, rhs, rcond=None)[0]
pn = pi[: N + 1] + pi[N + 1 :]
ns = np.arange(N + 1)
a, b, r = kon / delta, koff / delta, rho / delta
formula = np.exp(ns * np.log(r) - special.gammaln(ns + 1)) * special.poch(a, ns) / special.poch(a + b, ns) * special.hyp1f1(a + ns, a + b + ns, -r)
print("max |pmf diff| =", np.abs(pn - formula).max())
mean = (ns * pn).sum(); var = (ns**2 * pn).sum() - mean**2
print("mean num, formula:", mean, r * a / (a + b))
print("Fano num, formula:", var / mean, 1 + r * b / ((a + b) * (a + b + 1)))

print("=== 1b. bursty limit -> negative binomial (shape a, burst size rho/koff) ===")
koff2, rho2 = 400.0, 400.0 * 3.0  # burst size 3
b2, r2 = koff2 / delta, rho2 / delta
ns2 = np.arange(0, 40)
tele = np.exp(ns2 * np.log(r2) - special.gammaln(ns2 + 1) + special.gammaln(a + ns2) - special.gammaln(a) - special.gammaln(a + b2 + ns2) + special.gammaln(a + b2)) * special.hyp1f1(a + ns2, a + b2 + ns2, -r2)
bs = rho2 / koff2
nb = np.exp(special.gammaln(a + ns2) - special.gammaln(a) - special.gammaln(ns2 + 1) + ns2 * np.log(bs / (1 + bs)) - a * np.log(1 + bs))
print("max |telegraph - NB| =", np.abs(tele - nb).max(), " NB Fano = 1+bs =", 1 + bs)

print("=== 2. two-stage model: Lyapunov equation A S + S A^T + D = 0 ===")
km, dm, kp, dp = 2.0, 1.0, 10.0, 0.2
m = km / dm; p = kp * m / dp
Amat = np.array([[-dm, 0.0], [kp, -dp]])
S = np.array([[1, -1, 0, 0], [0, 0, 1, -1]], dtype=float)
rates = np.array([km, dm * m, kp * m, dp * p])
D = S @ np.diag(rates) @ S.T
Sigma = linalg.solve_continuous_lyapunov(Amat, -D)
print("Fano(m) =", Sigma[0, 0] / m, " Fano(p) =", Sigma[1, 1] / p, " formula 1+kp/(dm+dp) =", 1 + kp / (dm + dp))
bb, eta = kp / dm, dp / dm
print("1 + b/(1+eta) =", 1 + bb / (1 + eta))

print("=== 3. 1D birth-death: exact vs CME-WKB vs CLE quasi-potential ===")
fp = lambda x: 0.1 + 2.0 * x**2 / (1.0 + x**2)
fm = lambda x: x
roots = np.roots([1, -2.1, 1, -0.1])  # x^3 - 2.2 x^2 + x - 0.2 = 0
roots = np.sort(roots.real[np.abs(roots.imag) < 1e-9])
print("fixed points:", roots)
if len(roots) == 3:
    xl, xs, xh = roots
    S_cme = integrate.quad(lambda x: np.log(fm(x) / fp(x)), xl, xs)[0]
    S_cle = integrate.quad(lambda x: 2 * (fm(x) - fp(x)) / (fm(x) + fp(x)), xl, xs)[0]
    S_cme_h = integrate.quad(lambda x: np.log(fm(x) / fp(x)), xh, xs)[0]
    S_cle_h = integrate.quad(lambda x: 2 * (fm(x) - fp(x)) / (fm(x) + fp(x)), xh, xs)[0]
    print("barrier low->saddle  CME-WKB:", S_cme, " CLE:", S_cle)
    print("barrier high->saddle CME-WKB:", S_cme_h, " CLE:", S_cle_h)
    for Om in [200, 800, 3200]:
        nmax = int(6 * Om)
        n = np.arange(1, nmax + 1)
        logpi = np.concatenate([[0.0], np.cumsum(np.log(Om * fp((n - 1) / Om)) - np.log(Om * fm(n / Om)))])
        nl, nsd, nh = int(round(xl * Om)), int(round(xs * Om)), int(round(xh * Om))
        print("Omega", Om, " exact -(1/Om) log[pi(saddle)/pi(low)] =", -(logpi[nsd] - logpi[nl]) / Om,
              "  high:", -(logpi[nsd] - logpi[nh]) / Om)
    # ratio of predicted switching-time exponents at Omega=200
    print("exp(Om*(S_cme - S_cle)) at Om=200, high->saddle:", np.exp(200 * (S_cme_h - S_cle_h)))
