# Check 3: landscape pitfalls, noise-induced bimodality, toggle bifurcation,
# age mixture, lineage vs snapshot, integrated OU, MS2-type shot-noise covariance.
import numpy as np
from scipy import integrate, linalg, stats

rng = np.random.default_rng(11)

print("=== (1) coordinate dependence of -log p: Gamma(a, b) in x and in y = log x ===")
for a, b in ((3.0, 2.0), (0.7, 2.0)):
    x = np.linspace(1e-4, 60, 600001)
    px = stats.gamma.pdf(x, a, scale=b)
    y = np.linspace(-8, 5, 400001)
    py = stats.gamma.pdf(np.exp(y), a, scale=b) * np.exp(y)
    print("a =", a, "b =", b, ": argmax in x =", x[np.argmax(px)], "((a-1)b =", (a - 1) * b, ")",
          " argmax in y -> x =", np.exp(y[np.argmax(py)]), "(ab =", a * b, ")")

print("=== (2) rotation invisible in stationary density ===")
D = 0.7
for om in (0.0, 1.0, 5.0):
    A = np.array([[-1.0, -om], [om, -1.0]])
    Sig = linalg.solve_continuous_lyapunov(A, -2 * D * np.eye(2))
    C1 = linalg.expm(A * 0.5) @ Sig  # Cov(X_{t+0.5}, X_t)
    print("omega =", om, " Sigma =", Sig.round(6).tolist(), " C(0.5) =", C1.round(4).tolist())

print("=== (3) noise-induced bimodality (Stratonovich dX = (1/2 - X)dt + s X(1-X) o dW) ===")
xg = np.linspace(0.001, 0.999, 99801)
for s2 in (2.0, 3.9, 4.1, 8.0):
    w = xg * (1 - xg)
    lp = -np.log(w) - 1.0 / (s2 * w)
    modes = [float(xg[i]) for i in range(1, len(xg) - 1) if lp[i] > lp[i - 1] and lp[i] > lp[i + 1]]
    pred = [0.5] if s2 <= 4 else [(1 - np.sqrt(1 - 4 / s2)) / 2, (1 + np.sqrt(1 - 4 / s2)) / 2]
    print("sigma^2 =", s2, " modes:", np.round(modes, 4).tolist(), " predicted:", np.round(pred, 4).tolist())
# Euler-Maruyama (Ito form) check for sigma^2 = 8
s2 = 8.0; s = np.sqrt(s2)
npath, dt, nstep = 20000, 1e-3, 15000
X = np.full(npath, 0.5)
for _ in range(nstep):
    g = X * (1 - X)
    drift = 0.5 - X + 0.5 * s2 * g * (1 - 2 * X)
    X = X + drift * dt + s * g * np.sqrt(dt) * rng.standard_normal(npath)
    X = np.clip(X, 1e-6, 1 - 1e-6)
w = xg * (1 - xg)
dens = np.exp(-np.log(w) - 1.0 / (s2 * w)); dens /= dens.sum() * (xg[1] - xg[0])
hist, edges = np.histogram(X, bins=25, range=(0, 1), density=True)
cent = 0.5 * (edges[1:] + edges[:-1])
ref = np.interp(cent, xg, dens)
print("EM histogram vs formula (bin centers 0.14, 0.5, 0.86):",
      [(round(float(cent[i]), 2), round(float(hist[i]), 3), round(float(ref[i]), 3)) for i in (3, 12, 21)],
      " L1 distance:", float(np.abs(hist - ref).sum() * (edges[1] - edges[0])))

print("=== (4) toggle switch: number of fixed points around alpha_c ===")
def nfix(alpha, n):
    u = np.linspace(1e-6, alpha + 1, 2_000_001)
    h = u - alpha / (1 + (alpha / (1 + u ** n)) ** n)
    return int(np.sum(np.sign(h[1:]) != np.sign(h[:-1])))
for n in (1, 2, 3):
    if n == 1:
        print("n=1: fixed points for alpha=1,10,100:", [nfix(al, 1) for al in (1.0, 10.0, 100.0)])
    else:
        ac = (n - 1) ** (-1.0 / n) * n / (n - 1)
        print("n =", n, " alpha_c =", ac, " #fixed points at 0.97 ac, 1.03 ac:", nfix(0.97 * ac, n), nfix(1.03 * ac, n))

print("=== (5) age mixture in a snapshot (deterministic cycle T, stable molecule, no bursts) ===")
c = np.log(2.0)
f = lambda u: 2 * c * 2.0 ** (-u)
Eu = integrate.quad(lambda u: u * f(u), 0, 1)[0]
Eu2 = integrate.quad(lambda u: u * u * f(u), 0, 1)[0]
print("E[u] =", Eu, "(1/c - 1 =", 1 / c - 1, ")  Var[u] =", Eu2 - Eu ** 2, "(1/c^2 - 2 =", 1 / c ** 2 - 2, ")")
kT = 100.0
print("snapshot mean / kT =", 1 + Eu, "(1/ln2 =", 1 / c, ") lineage time-average / kT = 1.5",
      " Fano(kT=100) =", 1 + kT * (Eu2 - Eu ** 2) / (1 + Eu), " formula 1 + kT(1/c - 2c) =", 1 + kT * (1 / c - 2 * c))

print("=== (6) lineage vs snapshot, exponential division times (rate gam), production k, binomial partition ===")
k, gam, Tend = 20.0, 1.0, 8.0
snap = []
for rep in range(6):
    stack = [(0.0, int(rng.poisson(k / gam)))]
    while stack:
        t0, n0 = stack.pop()
        tau = rng.exponential(1 / gam)
        if t0 + tau > Tend:
            snap.append(n0 + rng.poisson(k * (Tend - t0)))
        else:
            nd = n0 + rng.poisson(k * tau)
            n1 = rng.binomial(nd, 0.5)
            stack.append((t0 + tau, n1)); stack.append((t0 + tau, nd - n1))
snap = np.array(snap)
# forward lineage: follow one random daughter, time-average
tot_t = 0.0; acc = 0.0; n = 0.0
nlin = 200000
taus = rng.exponential(1 / gam, nlin)
for i in range(nlin):
    tau = taus[i]
    prod_times = rng.poisson(k * tau)
    # time integral of n over the cycle: n*tau + sum of (tau - birth time); births uniform on (0,tau)
    acc += n * tau + (rng.random(prod_times) * tau).sum()
    tot_t += tau
    n = rng.binomial(int(n + prod_times), 0.5)
print("snapshot: #cells =", len(snap), " mean =", snap.mean(), "(k/gam =", k / gam, ")  forward-lineage time average =", acc / tot_t,
      "(2k/gam =", 2 * k / gam, ")")

print("=== (7) integrated OU variance ===")
th, s, Dl = 1.3, 0.8, 2.0
num = integrate.dblquad(lambda u, v: s * s / (2 * th) * np.exp(-th * abs(u - v)), 0, Dl, 0, Dl)[0]
print("Var(int_0^Delta xi) numeric =", num, " formula =", s * s / th ** 3 * (th * Dl - 1 + np.exp(-th * Dl)))

print("=== (8) MS2-type signal: F(t) = # initiations in (t-T, t], telegraph-driven Cox process ===")
kon, koff, ksyn, T = 0.4, 0.6, 5.0, 1.5
lamr = kon + koff; gbar = kon / lamr
def cov_formula(tau):
    # box kernel kappa = 1 on [0,T]
    tri = max(T - abs(tau), 0.0)
    shot = ksyn * gbar * tri
    cg = lambda d: gbar * (1 - gbar) * np.exp(-lamr * abs(d))
    mod = ksyn ** 2 * integrate.dblquad(lambda u, v: cg(tau + u - v), 0, T, 0, T)[0]
    return shot + mod
# simulate on a fine grid
dt = 0.01; nst = 2_000_000
U = rng.random(nst)
g = np.empty(nst, dtype=np.int8); cur = 0
pon, poff = kon * dt, koff * dt
for i in range(nst):
    if cur == 0:
        if U[i] < pon: cur = 1
    else:
        if U[i] < poff: cur = 0
    g[i] = cur
init = rng.poisson(ksyn * dt * g)
w = int(round(T / dt))
cs = np.concatenate(([0], np.cumsum(init)))
F = cs[w:] - cs[:-w]
F = F[::5].astype(float)  # subsample every 0.05
Fm = F - F.mean()
def acov(lag_steps):
    return float((Fm[lag_steps:] * Fm[:len(Fm) - lag_steps]).mean()) if lag_steps > 0 else float((Fm * Fm).mean())
print("mean F sim =", F.mean(), " formula ksyn gbar T =", ksyn * gbar * T)
for tau in (0.0, 0.5, 1.0, 2.0, 4.0):
    print("tau =", tau, " autocov sim =", round(acov(int(round(tau / 0.05))), 3), " formula =", round(cov_formula(tau), 3))
