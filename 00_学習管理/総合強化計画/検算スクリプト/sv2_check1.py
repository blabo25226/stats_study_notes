# SV2 check 1: Nelson-Aalen variance, KM Duhamel identity, discrete <M>, log-rank variance, CIF
import numpy as np
from itertools import product

rng = np.random.default_rng(20261223)

# ---------- (A) Nelson-Aalen: variance estimator, E[S_hat/S*]=1, pathwise Duhamel ----------
def na_km_one(n, t0, alpha=1.0, crate=0.5):
    T = rng.exponential(1 / alpha, n)
    C = rng.exponential(1 / crate, n)
    X = np.minimum(T, C)
    d = (T <= C).astype(int)
    o = np.argsort(X)
    X, d = X[o], d[o]
    Y = n - np.arange(n)          # at-risk just before X[j]
    m = X <= t0
    A_hat = np.sum(d[m] / Y[m])
    v_hat = np.sum(d[m] / Y[m] ** 2)
    # A*(t0) = alpha * min(t0, X_max)  (J=1 until last observed time)
    A_star = alpha * min(t0, X[-1])
    # predictable variation int J alpha / Y ds  (Y piecewise constant)
    grid = np.concatenate(([0.0], X))
    pv = 0.0
    duh_int = 0.0
    S_left = 1.0
    S_hat = 1.0
    duh_sum = 0.0
    for j in range(n):
        a, b = grid[j], min(grid[j + 1], t0)
        if b > a:
            pv += alpha * (b - a) / Y[j]
            # int_a^b S_hat(s-) / S*(s) alpha ds with S*(s)=exp(-alpha s)
            duh_int += S_hat * (np.exp(alpha * b) - np.exp(alpha * a))
        if X[j] <= t0:
            if d[j] == 1:
                duh_sum += S_hat * np.exp(alpha * X[j]) / Y[j]
                S_hat *= (1 - 1 / Y[j])
        else:
            break
    S_star = np.exp(-A_star)
    lhs = S_hat / S_star - 1
    rhs = -(duh_sum - duh_int)
    return A_hat, v_hat, A_star, pv, S_hat, S_star, lhs, rhs

n, t0, R = 30, 1.0, 40000
out = np.array([na_km_one(n, t0) for _ in range(R)])
A_hat, v_hat, A_star, pv, S_hat, S_star, lhs, rhs = out.T
print("(A) Nelson-Aalen / KM, n=%d, t0=%.1f, alpha=1, cens rate 0.5, R=%d" % (n, t0, R))
print("  E[A_hat - A*]            = %+.5f (theory 0)" % np.mean(A_hat - A_star))
print("  E[A_hat] - A(t0)         = %+.5f (theory <= 0, tiny)" % (np.mean(A_hat) - t0))
print("  Var(A_hat - A*)          = %.5f" % np.var(A_hat - A_star))
print("  E[sum 1/Y^2] (optional)  = %.5f" % np.mean(v_hat))
print("  E[int J alpha/Y ds]      = %.5f" % np.mean(pv))
print("  max |Duhamel lhs - rhs|  = %.2e (pathwise identity)" % np.max(np.abs(lhs - rhs)))
print("  E[S_hat/S*]              = %.5f (theory 1)" % np.mean(S_hat / S_star))
print("  E[S_hat] - S(t0)         = %+.5f (theory >= 0)" % (np.mean(S_hat) - np.exp(-t0)))
print("  Var(S_hat)               = %.5f ; S^2 * Var(A_hat-A*) = %.5f" % (np.var(S_hat), np.exp(-2 * t0) * np.var(A_hat - A_star)))

# ---------- (B) discrete time: <M> = sum (1 - dLambda) dLambda, exact enumeration ----------
p = np.array([0.1, 0.3, 0.2, 0.5, 0.4])
K = len(p)
# T = k w.p. prod_{j<k}(1-p_j) p_k ; T > K otherwise
surv = np.concatenate(([1.0], np.cumprod(1 - p)))
EM2 = 0.0
Epv = 0.0
Enaive = 0.0
for k in range(1, K + 2):  # k = K+1 means no event by K
    pr = surv[k - 1] * p[k - 1] if k <= K else surv[K]
    upto = min(k, K)
    Lam = p[:upto].sum()
    N = 1.0 if k <= K else 0.0
    EM2 += pr * (N - Lam) ** 2
    Epv += pr * np.sum(p[:upto] * (1 - p[:upto]))
    Enaive += pr * Lam
print("(B) discrete hazard: E[M^2]=%.6f, E[sum (1-dL)dL]=%.6f, E[Lambda]=%.6f (naive, wrong)" % (EM2, Epv, Enaive))

# ---------- (C) log-rank under H0: Var(Z) vs E[V_hat] ----------
def logrank_one(n1, n2, crate=0.3):
    n = n1 + n2
    T = rng.exponential(1.0, n)
    C = rng.exponential(1 / crate, n)
    g = np.concatenate((np.ones(n1), np.zeros(n2)))
    X = np.minimum(T, C)
    d = (T <= C).astype(float)
    o = np.argsort(X)
    X, d, g = X[o], d[o], g[o]
    Y = n - np.arange(n)
    Y1 = n1 - np.concatenate(([0.0], np.cumsum(g)[:-1]))
    Z = np.sum(d * (g - Y1 / Y))
    V = np.sum(d * Y1 * (Y - Y1) / Y ** 2)
    return Z, V
out = np.array([logrank_one(20, 30) for _ in range(40000)])
print("(C) log-rank H0: E[Z]=%+.4f, Var(Z)=%.4f, E[V_hat]=%.4f" % (out[:, 0].mean(), out[:, 0].var(), out[:, 1].mean()))

# ---------- (D) competing risks: Aalen-Johansen vs 1-KM vs truth ----------
a1, a2, crate, n, t0 = 1.0, 1.0, 0.3, 200, 1.0
F1_true = a1 / (a1 + a2) * (1 - np.exp(-(a1 + a2) * t0))
naive_true = 1 - np.exp(-a1 * t0)
aj_list, km_list = [], []
for _ in range(4000):
    T = rng.exponential(1 / (a1 + a2), n)
    cause = np.where(rng.random(n) < a1 / (a1 + a2), 1, 2)
    C = rng.exponential(1 / crate, n)
    X = np.minimum(T, C)
    D = np.where(T <= C, cause, 0)
    o = np.argsort(X)
    X, D = X[o], D[o]
    Y = n - np.arange(n)
    S_all = np.cumprod(1 - (D > 0) / Y)
    S_left = np.concatenate(([1.0], S_all[:-1]))
    m = X <= t0
    aj = np.sum(S_left[m] * (D[m] == 1) / Y[m])
    km1 = 1 - np.prod(1 - (D[m] == 1) / Y[m])
    aj_list.append(aj); km_list.append(km1)
print("(D) CIF at t=1: true F1=%.4f, mean AJ=%.4f ; 1-exp(-A1)=%.4f, mean(1-KM)=%.4f" % (F1_true, np.mean(aj_list), naive_true, np.mean(km_list)))
print("    sum over 2 causes of naive 1-exp(-A_k) = %.4f (>1 as t grows: at t=3 -> %.4f)" % (2 * naive_true, 2 * (1 - np.exp(-3))))

# ---------- (E) large-R vectorized re-check of the mean-zero claims (first run gave ~1.7 SE deviations) ----------
def chunked(nchunk, fn):
    acc = None
    for _ in range(nchunk):
        r = fn()
        acc = r if acc is None else [np.concatenate((a, b)) for a, b in zip(acc, r)]
    return acc

def na_vec(R=50000, n=30, t0=1.0, crate=0.5):
    T = rng.exponential(1.0, (R, n)); C = rng.exponential(1 / crate, (R, n))
    X = np.minimum(T, C); d = (T <= C).astype(float)
    o = np.argsort(X, axis=1)
    X = np.take_along_axis(X, o, 1); d = np.take_along_axis(d, o, 1)
    Y = (n - np.arange(n))[None, :]
    m = (X <= t0)
    A_hat = np.sum(d * m / Y, axis=1)
    S_hat = np.prod(1 - d * m / Y, axis=1)
    A_star = np.minimum(t0, X[:, -1])
    return [A_hat - A_star, S_hat / np.exp(-A_star), S_hat]
r = chunked(40, na_vec)
se = lambda v: v.std() / np.sqrt(v.size)
print("(E) R=%d: E[A_hat-A*]=%+.5f (SE %.5f); E[S_hat/S*]-1=%+.5f (SE %.5f); E[S_hat]-S=%+.6f (SE %.6f)"
      % (r[0].size, r[0].mean(), se(r[0]), r[1].mean() - 1, se(r[1]), r[2].mean() - np.exp(-1.0), se(r[2])))

def lr_vec(R=50000, n1=20, n2=30, crate=0.3):
    n = n1 + n2
    T = rng.exponential(1.0, (R, n)); C = rng.exponential(1 / crate, (R, n))
    g = np.tile(np.concatenate((np.ones(n1), np.zeros(n2))), (R, 1))
    X = np.minimum(T, C); d = (T <= C).astype(float)
    o = np.argsort(X, axis=1)
    d = np.take_along_axis(d, o, 1); g = np.take_along_axis(g, o, 1)
    Y = (n - np.arange(n))[None, :]
    Y1 = n1 - (np.cumsum(g, axis=1) - g)
    return [np.sum(d * (g - Y1 / Y), axis=1), np.sum(d * Y1 * (Y - Y1) / Y**2, axis=1)]
r = chunked(20, lr_vec)
vz = r[0].var(); print("(E) log-rank R=%d: E[Z]=%+.4f (SE %.4f); Var(Z)=%.4f (SE ~%.4f); E[V_hat]=%.4f" % (r[0].size, r[0].mean(), se(r[0]), vz, vz * np.sqrt(2 / r[0].size), r[1].mean()))

def cox_score_vec(R=20000, n=100, beta0=0.7, crate=0.5):
    Z = rng.standard_normal((R, n))
    T = rng.exponential(1.0, (R, n)) / np.exp(beta0 * Z); C = rng.exponential(1 / crate, (R, n))
    X = np.minimum(T, C); d = (T <= C).astype(float)
    o = np.argsort(X, axis=1)
    d = np.take_along_axis(d, o, 1); Z = np.take_along_axis(Z, o, 1)
    w = np.exp(beta0 * Z)
    rc = lambda a: np.cumsum(a[:, ::-1], axis=1)[:, ::-1]
    S0, S1, S2 = rc(w), rc(w * Z), rc(w * Z * Z)
    E = S1 / S0
    return [np.sum(d * (Z - E), axis=1), np.sum(d * (S2 / S0 - E**2), axis=1)]
r = chunked(25, cox_score_vec)
vu = r[0].var(); print("(E) Cox score R=%d: E[U(beta0)]=%+.4f (SE %.4f); Var(U)=%.4f (SE ~%.4f); E[I(beta0)]=%.4f" % (r[0].size, r[0].mean(), se(r[0]), vu, vu * np.sqrt(2 / r[0].size), r[1].mean()))
