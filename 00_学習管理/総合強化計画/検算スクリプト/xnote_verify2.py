import numpy as np
from scipy import stats, integrate

rng = np.random.default_rng(20261223)

print("=== (a) integrated observation: increments of interval means of BM ===")
m, N = 50, 200000
dW = rng.normal(0, np.sqrt(1.0 / m), size=N * m)
W = np.cumsum(dW)
Wm = W.reshape(N, m)
# trapezoid-like mean over each unit interval (midpoint correction with previous endpoint)
prev = np.concatenate(([0.0], Wm[:-1, -1]))
Ybar = (Wm.sum(axis=1) - 0.5 * Wm[:, -1] + 0.5 * prev) / m
D = np.diff(Ybar)
print("Var of increment / Delta =", D.var(), " (theory 2/3 =", 2 / 3, ")")
print("lag-1 autocorr =", np.corrcoef(D[:-1], D[1:])[0, 1], " (theory 1/4)")
print("lag-2 autocorr =", np.corrcoef(D[:-2], D[2:])[0, 1], " (theory 0)")

print("=== (b) quasi-potential: CME (Poisson) vs CLE, birth rate Omega*lam, death mu*n ===")
lam, mu_ = 1.0, 1.0
xst = lam / mu_
phi_ex = lambda x: x * np.log(x / xst) - x + xst
phi_cle = lambda x: 2 * (x - xst) - 4 * xst * np.log((x + xst) / (2 * xst))
Om = 4000
for x in (0.25, 0.5, 2.0):
    emp = -(stats.poisson.logpmf(int(Om * x), Om * xst) - stats.poisson.logpmf(int(Om * xst), Om * xst)) / Om
    num, _ = integrate.quad(lambda y: 2 * (mu_ * y - lam) / (lam + mu_ * y), xst, x)
    print(f"x={x}: -log p/Omega={emp:.5f} phi_exact={phi_ex(x):.5f} | phi_CLE formula={phi_cle(x):.5f} quad={num:.5f}")
print("phi_exact(0+)=", xst, " phi_CLE(0)=", phi_cle(0.0), " 4log2-2=", 4 * np.log(2) - 2)
eps = 1e-4
print("curvature at x*: exact", (phi_ex(xst + eps) - 2 * phi_ex(xst) + phi_ex(xst - eps)) / eps**2,
      " CLE", (phi_cle(xst + eps) - 2 * phi_cle(xst) + phi_cle(xst - eps)) / eps**2)

print("=== (c) Cox: profile (Breslow) log-lik minus partial log-lik is constant in beta ===")


def sim(n, beta, rng):
    Z = rng.normal(size=n)
    T = rng.exponential(1.0 / np.exp(beta * Z))
    C = rng.exponential(2.0, size=n)
    X = np.minimum(T, C)
    d = (T <= C).astype(int)
    return Z, X, d


def cox_quantities(beta, Z, X, d):
    order = np.argsort(X)
    Z, X, d = Z[order], X[order], d[order]
    e = np.exp(beta * Z)
    S0 = np.cumsum(e[::-1])[::-1]
    S1 = np.cumsum((e * Z)[::-1])[::-1]
    S2 = np.cumsum((e * Z * Z)[::-1])[::-1]
    ev = d == 1
    pl = np.sum(beta * Z[ev] - np.log(S0[ev]))
    a = np.where(ev, 1.0 / S0, 0.0)
    A0 = np.cumsum(a)
    prof = np.sum(np.log(a[ev]) + beta * Z[ev]) - np.sum(e * A0)
    U = np.sum(Z[ev] - S1[ev] / S0[ev])
    I = np.sum(S2[ev] / S0[ev] - (S1[ev] / S0[ev]) ** 2)
    return pl, prof, U, I, ev.sum()


Z, X, d = sim(300, 0.7, rng)
for bta in (-0.5, 0.0, 0.7, 1.5):
    pl, prof, U, I, Dn = cox_quantities(bta, Z, X, d)
    print(f"beta={bta}: partial={pl:.6f} profile={prof:.6f} diff={prof-pl:.6f} (-D={-Dn})")
Us, Is = [], []
for r in range(4000):
    Z, X, d = sim(100, 0.7, rng)
    _, _, U, I, _ = cox_quantities(0.7, Z, X, d)
    Us.append(U)
    Is.append(I)
Us, Is = np.array(Us), np.array(Is)
print("score at beta0: mean", Us.mean(), "+-", Us.std() / np.sqrt(len(Us)), " var", Us.var(), " mean observed info", Is.mean())

print("=== (d) survival martingale M(t)=N(t)-A(min(Ttilde,t)), Weibull A(t)=t^1.5, cens Exp ===")
n = 400000
T = rng.weibull(1.5, size=n)
C = rng.exponential(1 / 0.7, size=n)
Xo = np.minimum(T, C)
dl = T <= C
for t in (0.5, 1.0, 2.0):
    Nt = (dl & (Xo <= t)).astype(float)
    comp = np.minimum(Xo, t) ** 1.5
    M = Nt - comp
    print(f"t={t}: E M={M.mean():.5f} (se {M.std()/np.sqrt(n):.5f})  Var M={M.var():.5f}  E[compensator]={comp.mean():.5f}  E N={Nt.mean():.5f}")

print("=== (e) birth-death generator spectrum (Charlier): birth k, death gamma*n ===")
kb, gam, nmax = 5.0, 1.0, 120
Q = np.zeros((nmax + 1, nmax + 1))
for i in range(nmax + 1):
    if i < nmax:
        Q[i, i + 1] = kb
    if i > 0:
        Q[i, i - 1] = gam * i
    Q[i, i] = -Q[i].sum()
ev = np.sort(np.linalg.eigvals(Q).real)[::-1]
print("top eigenvalues:", ev[:6])

print("=== (f) gamma frailty: population hazard h0/(1+theta H0) ===")
theta, h0 = 0.5, 1.0
S = lambda t: integrate.quad(lambda z: np.exp(-z * h0 * t) * stats.gamma.pdf(z, a=1 / theta, scale=theta), 0, np.inf)[0]
for t in (0.5, 2.0, 5.0):
    dt = 1e-4
    hz = -(np.log(S(t + dt)) - np.log(S(t - dt))) / (2 * dt)
    print(f"t={t}: numeric {hz:.6f} formula {h0/(1+theta*h0*t):.6f}")

print("=== (g) OU time-average asymptotic variance sigma^2/theta^2 (Poisson equation) ===")
th, sg = 1.3, 0.9
dt, Tn, R = 0.01, 400.0, 400
nst = int(Tn / dt)
xv = rng.normal(0, sg / np.sqrt(2 * th), size=R)
acc = np.zeros(R)
ex = np.exp(-th * dt)
sd = sg * np.sqrt((1 - ex**2) / (2 * th))
for _ in range(nst):
    acc += xv * dt
    xv = ex * xv + sd * rng.normal(size=R)
print("Var(int_0^T X ds)/T =", acc.var() / Tn, " theory sigma^2/theta^2 =", sg**2 / th**2)
