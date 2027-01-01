# SV2 check 3: Cox partial likelihood asymptotics, Breslow estimator variance, profile = partial likelihood, non-collapsibility
import numpy as np
from scipy import optimize

rng = np.random.default_rng(11)

def cox_fit(X, d, Z, t0):
    o = np.argsort(X)
    X, d, Z = X[o], d[o], Z[o]
    def parts(b):
        w = np.exp(b * Z)
        S0 = np.cumsum(w[::-1])[::-1]          # sum over risk set {l: X_l >= X_j}
        S1 = np.cumsum((w * Z)[::-1])[::-1]
        S2 = np.cumsum((w * Z * Z)[::-1])[::-1]
        return S0, S1, S2
    b = 0.0
    for _ in range(25):
        S0, S1, S2 = parts(b)
        E = S1 / S0
        U = np.sum(d * (Z - E))
        I = np.sum(d * (S2 / S0 - E**2))
        step = U / I
        b += step
        if abs(step) < 1e-10:
            break
    S0, S1, S2 = parts(b)
    E = S1 / S0
    I = np.sum(d * (S2 / S0 - E**2))
    m = X <= t0
    A0 = np.sum(d[m] / S0[m])
    q = np.sum(d[m] * E[m] / S0[m])
    varA0 = np.sum(d[m] / S0[m] ** 2) + q**2 / I
    # profile likelihood check quantities
    logPL = np.sum(d * (b * Z - np.log(S0)))
    a_j = d / S0
    logFull = np.sum(d * (np.log(np.where(d > 0, a_j, 1.0)) + b * Z)) - np.sum(a_j * S0)
    return b, I, A0, varA0, logPL, logFull, d.sum(), U

def sim(n, beta0, crate, R, t0):
    res = []
    for _ in range(R):
        Z = rng.standard_normal(n)
        T = rng.exponential(1.0, n) / np.exp(beta0 * Z)
        C = rng.exponential(1 / crate, n)
        X = np.minimum(T, C); d = (T <= C).astype(float)
        res.append(cox_fit(X, d, Z, t0))
    return np.array(res)

n, beta0, t0 = 200, 0.7, 0.5
r = sim(n, beta0, 0.5, 4000, t0)
print("Cox n=%d beta0=%.1f R=4000" % (n, beta0))
print("  mean(beta_hat)=%.4f ; Var(beta_hat)=%.5f ; mean(1/I)=%.5f" % (r[:, 0].mean(), r[:, 0].var(), (1 / r[:, 1]).mean()))
print("  Breslow A0_hat(%.1f): mean=%.4f (true %.1f) ; Var=%.6f ; mean(var est)=%.6f" % (t0, r[:, 2].mean(), t0, r[:, 2].var(), r[:, 3].mean()))
print("  profile check: max |logFull - (logPL - D)| = %.2e" % np.max(np.abs(r[:, 5] - (r[:, 4] - r[:, 6]))))

# Score variance at beta0 vs information (martingale information identity)
def score_at(n, beta0, crate, R):
    out = []
    for _ in range(R):
        Z = rng.standard_normal(n)
        T = rng.exponential(1.0, n) / np.exp(beta0 * Z)
        C = rng.exponential(1 / crate, n)
        X = np.minimum(T, C); d = (T <= C).astype(float)
        o = np.argsort(X); X, d, Z = X[o], d[o], Z[o]
        w = np.exp(beta0 * Z)
        S0 = np.cumsum(w[::-1])[::-1]; S1 = np.cumsum((w * Z)[::-1])[::-1]; S2 = np.cumsum((w * Z * Z)[::-1])[::-1]
        E = S1 / S0
        out.append((np.sum(d * (Z - E)), np.sum(d * (S2 / S0 - E**2))))
    return np.array(out)
s = score_at(100, 0.7, 0.5, 20000)
print("  score at beta0: mean=%+.4f, Var(U)=%.4f, E[I(beta0)]=%.4f" % (s[:, 0].mean(), s[:, 0].var(), s[:, 1].mean()))

# Non-collapsibility: conditional HR exp(beta)=2 given X ~ N(0,1) with gamma_x = 1; marginal Cox estimate (no censoring vs heavy censoring)
def marginal_cox(n, cens_rate):
    Zt = rng.integers(0, 2, n).astype(float)
    Xc = rng.standard_normal(n)
    T = rng.exponential(1.0, n) / np.exp(np.log(2.0) * Zt + 1.0 * Xc)
    if cens_rate is None:
        C = np.full(n, np.inf)
    else:
        C = np.full(n, cens_rate)   # administrative censoring at fixed time
    X = np.minimum(T, C); d = (T <= C).astype(float)
    return cox_fit(X, d, Zt, 1.0)[0]
b_nc = marginal_cox(200000, None)
b_c = marginal_cox(200000, 0.05)
print("  non-collapsibility: conditional log HR = %.4f ; marginal Cox estimate, no censoring = %.4f ; admin. censoring at t=0.05 = %.4f" % (np.log(2.0), b_nc, b_c))
