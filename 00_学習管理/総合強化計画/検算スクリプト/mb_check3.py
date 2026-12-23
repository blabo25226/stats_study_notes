import numpy as np
from scipy import integrate

rng = np.random.default_rng(20261223)

print("=== 1. time-averaged Brownian motion: QV factor 2/3, lag-1 autocorr 1/4 ===")
m, nwin, nrep = 200, 2000, 40   # m fine steps per window of length Delta = 1
Delta = 1.0; dt = Delta / m
qv, ac = [], []
for _ in range(nrep):
    W = np.cumsum(rng.normal(0, np.sqrt(dt), m * nwin))
    Y = W.reshape(nwin, m).mean(axis=1)
    dY = np.diff(Y)
    qv.append(np.mean(dY**2) / Delta)
    ac.append(np.mean(dY[1:] * dY[:-1]) / np.mean(dY**2))
print("mean (dY)^2/Delta =", np.mean(qv), "+-", np.std(qv) / np.sqrt(nrep), " (theory 2/3)")
print("lag-1 autocorr    =", np.mean(ac), "+-", np.std(ac) / np.sqrt(nrep), " (theory 1/4)")

print("=== 2. Kramers rate vs exact MFPT (overdamped, dX = -U' dt + sqrt(2D) dW) ===")
U = lambda x: x**4 / 4 - x**2 / 2
for D in [0.05, 0.03, 0.02]:
    def inner(y):
        return integrate.quad(lambda z: np.exp(-(U(z) - U(-1.0)) / D), -6, y, limit=400, points=[-1.0])[0]
    def mfpt(b):
        return integrate.quad(lambda y: np.exp((U(y) - U(-1.0)) / D) * inner(y), -1.0, b, limit=400, points=[0.0])[0] / D
    k = np.sqrt(2.0 * 1.0) / (2 * np.pi) * np.exp(-0.25 / D)   # U''(-1)=2, |U''(0)|=1, dU=1/4
    print("D =", D, " k*MFPT(-1 -> +1) =", k * mfpt(1.0), "  k*MFPT(-1 -> 0) =", k * mfpt(0.0))

print("=== 3. flip-flop (oral one-compartment) ===")
def conc(t, ka, ke, VF, dose=1.0):
    return dose * ka / (VF * (ka - ke)) * (np.exp(-ke * t) - np.exp(-ka * t))
t = np.linspace(0.1, 20, 50)
ka, ke, VF = 1.7, 0.3, 4.0
print("max |C1 - C2| =", np.abs(conc(t, ka, ke, VF) - conc(t, ke, ka, VF * ke / ka)).max())

print("=== 4. target-cell-limited model: (T0, p) -> (T0/s, p s) leaves V(t) unchanged ===")
def V_of(T0, p, beta=2e-5, dlt=1.0, c=3.0, V0=1.0):
    f = lambda t, y: [-beta * y[0] * y[2], beta * y[0] * y[2] - dlt * y[1], p * y[1] - c * y[2]]
    s = integrate.solve_ivp(f, [0, 15], [T0, 0.0, V0], rtol=1e-10, atol=1e-10, t_eval=np.linspace(0, 15, 31))
    return s.y[2]
V1 = V_of(1e6, 50.0); V2 = V_of(1e6 / 7, 50.0 * 7)
print("max rel diff in V:", np.abs(V1 / V2 - 1).max(), " peak V:", V1.max())

print("=== 5. noise-induced shift of the mode: extrema of p_ss satisfy b = sigma sigma' (Ito) ===")
b = lambda x: 1.0 - x
sg = lambda x: 0.8 * x
xs = np.linspace(0.05, 3, 200001)
# log p_ss = -log sigma^2 + int 2b/sigma^2
integrand = 2 * b(xs) / sg(xs) ** 2
logp = -np.log(sg(xs) ** 2) + np.concatenate([[0], np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(xs))])
xmode = xs[np.argmax(logp)]
print("mode numeric =", xmode, " root of b = sigma sigma' : 1 - x = 0.64 x ->", 1 / 1.64, " (deterministic fixed point 1.0)")

print("=== 6. linear birth-death: extinction prob (mu/lam)^m by Gillespie-free embedded chain ===")
lam, mu, m0 = 1.0, 0.6, 2
ext = 0; nsim = 40000
for _ in range(nsim):
    n = m0
    while 0 < n < 200:
        n += 1 if rng.random() < lam / (lam + mu) else -1
    ext += (n == 0)
print("simulated:", ext / nsim, " theory (mu/lam)^m =", (mu / lam) ** m0)
