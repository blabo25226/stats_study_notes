# Check 1: telegraph model (Poisson-Beta), Gillespie, truncated CME, NB limit,
# moment inversion (Peccoud-Ycart), binomial thinning, bimodality example.
import numpy as np
import mpmath as mp
from scipy import stats, linalg

rng = np.random.default_rng(20261223)


def pmf_pb(n, a, bp, rho):
    """Poisson-Beta pmf: n|p ~ Poisson(rho p), p ~ Beta(a, bp)."""
    lg = (n * mp.log(rho) - mp.loggamma(n + 1) + mp.loggamma(a + n) + mp.loggamma(a + bp)
          - mp.loggamma(a) - mp.loggamma(a + bp + n))
    return float(mp.exp(lg) * mp.hyp1f1(a + n, a + bp + n, -rho))


def cme_stationary(kon, koff, ksyn, dl, N):
    """Null vector of truncated telegraph CME. state index = g*(N+1)+n."""
    M = 2 * (N + 1)
    Q = np.zeros((M, M))
    for g in (0, 1):
        for n in range(N + 1):
            i = g * (N + 1) + n
            # switching
            if g == 0:
                j = 1 * (N + 1) + n
                Q[i, j] += kon
            else:
                j = 0 * (N + 1) + n
                Q[i, j] += koff
                if n < N:
                    Q[i, i + 1] += ksyn
            if n > 0:
                Q[i, i - 1] += dl * n
    Q -= np.diag(Q.sum(axis=1))
    A = Q.T.copy()
    A[-1, :] = 1.0
    rhs = np.zeros(M)
    rhs[-1] = 1.0
    p = np.linalg.solve(A, rhs)
    return p[:N + 1] + p[N + 1:], p


def gillespie(kon, koff, ksyn, dl, nev, burn_ev):
    E = rng.exponential(size=nev)
    U = rng.random(nev)
    g = 0
    n = 0
    hist = np.zeros(2000)
    ton = 0.0
    ttot = 0.0
    for i in range(nev):
        r1 = kon * (1 - g)
        r2 = koff * g
        r3 = ksyn * g
        r4 = dl * n
        tot = r1 + r2 + r3 + r4
        dt = E[i] / tot
        if i >= burn_ev:
            hist[n] += dt
            ton += dt * g
            ttot += dt
        u = U[i] * tot
        if u < r1:
            g = 1
        elif u < r1 + r2:
            g = 0
        elif u < r1 + r2 + r3:
            n += 1
        else:
            n -= 1
    return hist / ttot, ton / ttot


print("=== (1) telegraph: formula vs truncated CME vs Gillespie ===")
kon, koff, ksyn, dl = 0.5, 1.5, 20.0, 1.0
a, bp, rho = kon / dl, koff / dl, ksyn / dl
mean_f = rho * a / (a + bp)
fano_f = 1 + ksyn * koff / ((kon + koff) * (kon + koff + dl))
N = 120
pn_cme, _ = cme_stationary(kon, koff, ksyn, dl, N)
pn_pb = np.array([pmf_pb(n, a, bp, rho) for n in range(N + 1)])
ns = np.arange(N + 1)
print("sum pb =", pn_pb.sum(), " max|pb - cme| =", np.abs(pn_pb - pn_cme).max())
m_cme = (ns * pn_cme).sum()
v_cme = (ns ** 2 * pn_cme).sum() - m_cme ** 2
print("formula mean, Fano :", mean_f, fano_f)
print("CME     mean, Fano :", m_cme, v_cme / m_cme)
hist, fon = gillespie(kon, koff, ksyn, dl, 3_000_000, 20_000)
nn = np.arange(len(hist))
m_g = (nn * hist).sum()
v_g = (nn ** 2 * hist).sum() - m_g ** 2
print("Gillespie mean, Fano, frac ON :", m_g, v_g / m_g, fon, "(expected ON", kon / (kon + koff), ")")
print("Gillespie vs PB total variation :", 0.5 * np.abs(hist[:N + 1] - pn_pb).sum())
print("pgf check z=0.3: 1F1 =", float(mp.hyp1f1(a, a + bp, rho * (0.3 - 1))),
      " sum p z^n =", (pn_cme * 0.3 ** ns).sum())

print("=== (2) second parameter set (slow switching, bimodal) ===")
kon2, koff2, ksyn2 = 0.3, 0.3, 30.0
N2 = 150
pc2, _ = cme_stationary(kon2, koff2, ksyn2, 1.0, N2)
pb2 = np.array([pmf_pb(n, kon2, koff2, ksyn2) for n in range(N2 + 1)])
print("max|pb - cme| =", np.abs(pb2 - pc2).max())
modes = [n for n in range(1, N2) if pb2[n] > pb2[n - 1] and pb2[n] > pb2[n + 1]]
print("interior local maxima:", modes, " p0 > p1 ?", pb2[0] > pb2[1], " p0, p1 =", pb2[0], pb2[1])
m2 = (np.arange(N2 + 1) * pb2).sum()
print("mean =", m2, "(deterministic fixed point n* =", ksyn2 * kon2 / (kon2 + koff2), ") p(n*)=", pb2[15])

print("=== (3) bursty limit -> negative binomial ===")
aa, b = 0.5, 4.0
for koffL in (10.0, 100.0, 1000.0):
    rhoL = b * koffL
    pb = np.array([pmf_pb(n, aa, koffL, rhoL) for n in range(40)])
    nb = stats.nbinom.pmf(np.arange(40), aa, 1.0 / (1.0 + b))
    print("koff/delta =", koffL, " max|PB - NB| =", np.abs(pb - nb).max())
print("NB mean, Fano:", stats.nbinom.mean(aa, 1 / (1 + b)), stats.nbinom.var(aa, 1 / (1 + b)) / stats.nbinom.mean(aa, 1 / (1 + b)),
      " expected a*b, 1+b =", aa * b, 1 + b)

print("=== (4) moment inversion (Peccoud-Ycart type) ===")
def fm(k, a, bp, rho):
    out = 1.0
    for j in range(k):
        out *= rho * (a + j) / (a + bp + j)
    return out
m1, m2_, m3 = fm(1, a, bp, rho), fm(2, a, bp, rho), fm(3, a, bp, rho)
r1, r2, r3 = m1, m2_ / m1, m3 / m2_
a_hat = 2 * r1 * (r3 - r2) / (r1 * r2 - 2 * r1 * r3 + r2 * r3)
b_hat = 2 * (r2 - r1) * (r1 - r3) * (r3 - r2) / ((r1 * r2 - 2 * r1 * r3 + r2 * r3) * (r1 - 2 * r2 + r3))
rho_hat = (-r1 * r2 + 2 * r1 * r3 - r2 * r3) / (r1 - 2 * r2 + r3)
print("true (a, b', rho) =", (a, bp, rho), " recovered =", (a_hat, b_hat, rho_hat))
# factorial moments from the CME solution
f1 = (ns * pn_cme).sum(); f2 = (ns * (ns - 1) * pn_cme).sum(); f3 = (ns * (ns - 1) * (ns - 2) * pn_cme).sum()
print("factorial moments formula:", m1, m2_, m3, " CME:", f1, f2, f3)

print("=== (5) binomial thinning keeps Poisson-Beta with rho -> beta*rho ===")
beta = 0.2
ythin = np.zeros(40)
for y in range(40):
    ythin[y] = (pn_pb * stats.binom.pmf(y, ns, beta)).sum()
ydirect = np.array([pmf_pb(y, a, bp, beta * rho) for y in range(40)])
print("max diff =", np.abs(ythin - ydirect).max())
my = (np.arange(40) * ythin).sum(); vy = (np.arange(40) ** 2 * ythin).sum() - my ** 2
print("Fano_y =", vy / my, " 1 + beta (F-1) =", 1 + beta * (fano_f - 1))

print("=== (6) PDMP latent variable: f(p) Beta(a,b') solves stationary eq (finite-difference residual) ===")
pp = np.linspace(0.05, 0.95, 19)
h = 1e-5
def fbeta(p): return stats.beta.pdf(p, a, bp)
def f1_(p): return p * fbeta(p)
def f0_(p): return (1 - p) * fbeta(p)
res1 = -((1 - (pp + h)) * f1_(pp + h) - (1 - (pp - h)) * f1_(pp - h)) / (2 * h) - bp * f1_(pp) + a * f0_(pp)
res0 = ((pp + h) * f0_(pp + h) - (pp - h) * f0_(pp - h)) / (2 * h) + bp * f1_(pp) - a * f0_(pp)
print("max residual ON, OFF:", np.abs(res1).max(), np.abs(res0).max())
