# -*- coding: utf-8 -*-
"""S6 check 2: OU continuous-record MLE (asymptotic variance 2*theta, bias ~ 2/T),
Euler pseudo-likelihood bias with fixed Delta, explosive OU Cauchy limit,
Kalman filter likelihood for integrated OU vs brute-force Gaussian likelihood,
rotation OU: stationary covariance independent of omega, aliasing omega -> omega + 2pi/Delta."""
import numpy as np
from scipy.signal import lfilter
from scipy.linalg import expm, solve_continuous_lyapunov

rng = np.random.default_rng(20261224)

# ---------- (A) OU "continuous" MLE ----------
print("== (A) OU MLE, continuous record (fine grid) ==")
theta, sigma = 1.0, 0.7
dt = 0.002
a = np.exp(-theta * dt)
sd = sigma * np.sqrt((1 - a * a) / (2 * theta))
for T in [20.0, 100.0]:
    reps = 3000
    N = int(round(T / dt))
    est = np.empty(reps)
    for r in range(reps):
        x0 = rng.normal(0, sigma / np.sqrt(2 * theta))
        eps = rng.normal(0, sd, size=N)
        X = np.empty(N + 1)
        X[0] = x0
        X[1:] = lfilter([1.0], [1.0, -a], eps, zi=[a * x0])[0]
        intX2 = ((X[:-1] ** 2 + X[1:] ** 2) * 0.5).sum() * dt
        # Ito: int X dX = (X_T^2 - X_0^2 - sigma^2 T)/2
        est[r] = (sigma ** 2 * T - X[-1] ** 2 + X[0] ** 2) / (2 * intX2)
    z = np.sqrt(T) * (est - theta)
    print(f"T={T:5.0f}: mean(est)={est.mean():.4f}, bias={est.mean()-theta:+.4f} (2/T={2/T:.4f}), "
          f"T*Var={T*est.var():.3f} (theory 2*theta={2*theta}), "
          f"P(|z|<1.96*sqrt(2theta))={np.mean(np.abs(z) < 1.96*np.sqrt(2*theta)):.3f}")

# ---------- (B) Euler pseudo-likelihood bias, fixed Delta ----------
print("== (B) Euler contrast with fixed Delta ==")
theta, sigma = 1.0, 1.0
for Delta in [0.5, 0.1]:
    n = 400000
    a = np.exp(-theta * Delta)
    sd = sigma * np.sqrt((1 - a * a) / (2 * theta))
    eps = rng.normal(0, sd, size=n)
    x0 = rng.normal(0, sigma / np.sqrt(2 * theta))
    X = np.empty(n + 1)
    X[0] = x0
    X[1:] = lfilter([1.0], [1.0, -a], eps, zi=[a * x0])[0]
    phi = (X[:-1] * X[1:]).sum() / (X[:-1] ** 2).sum()
    th_e = (1 - phi) / Delta
    s2_e = ((X[1:] - phi * X[:-1]) ** 2).mean() / Delta
    print(f"Delta={Delta}: theta_Euler={th_e:.4f} (theory {(1-np.exp(-theta*Delta))/Delta:.4f}), "
          f"sigma2_Euler={s2_e:.4f} (theory {sigma**2*(1-np.exp(-2*theta*Delta))/(2*theta*Delta):.4f})")

# ---------- (C) explosive OU: e^{aT}(a_hat - a) -> 2a * Cauchy ----------
print("== (C) explosive OU dX = a X dt + sigma dW, X0=0 ==")
a_true, sigma, T = 1.0, 1.0, 8.0
dt = 0.001
N = int(round(T / dt))
reps = 4000
g = np.exp(a_true * dt)
sd = sigma * np.sqrt((g * g - 1) / (2 * a_true))
stat = np.empty(reps)
for r in range(reps):
    eps = rng.normal(0, sd, size=N)
    X = np.empty(N + 1)
    X[0] = 0.0
    X[1:] = lfilter([1.0], [1.0, -g], eps)
    intX2 = ((X[:-1] ** 2 + X[1:] ** 2) * 0.5).sum() * dt
    ahat = (X[-1] ** 2 - X[0] ** 2 - sigma ** 2 * T) / (2 * intX2)
    stat[r] = np.exp(a_true * T) * (ahat - a_true) / (2 * a_true)
q = np.quantile(stat, [0.25, 0.5, 0.75, 0.9])
print(f"quantiles 25/50/75/90% = {q.round(3)} ; standard Cauchy: [-1, 0, 1, 3.078]")

# ---------- (D) Kalman filter for integrated OU ----------
print("== (D) Kalman likelihood for integrated OU vs brute-force ==")
theta, sigma, Delta, n = 0.8, 1.1, 0.3, 40
x = theta * Delta
e1 = np.exp(-x)
# state s_i = (X_{i Delta}, J_i) with J_i = int_{(i-1)Delta}^{i Delta} X ds ; Y_i = J_i / Delta
F = np.array([[e1, 0.0], [(1 - e1) / theta, 0.0]])
q11 = sigma ** 2 * (1 - e1 ** 2) / (2 * theta)
q22 = sigma ** 2 / theta ** 2 * (Delta - 2 * (1 - e1) / theta + (1 - e1 ** 2) / (2 * theta))
q12 = sigma ** 2 / (2 * theta ** 2) * (1 - e1) ** 2
Q = np.array([[q11, q12], [q12, q22]])
H = np.array([[0.0, 1.0 / Delta]])
# simulate from the state-space model
s = np.array([rng.normal(0, sigma / np.sqrt(2 * theta)), 0.0])
Lc = np.linalg.cholesky(Q)
Y = np.empty(n)
for i in range(n):
    s = F @ s + Lc @ rng.normal(size=2)
    Y[i] = s[1] / Delta
# Kalman
mvec = np.zeros(2)
P = np.array([[sigma ** 2 / (2 * theta), 0.0], [0.0, 0.0]])
ll = 0.0
for i in range(n):
    mvec = F @ mvec
    P = F @ P @ F.T + Q
    S = (H @ P @ H.T)[0, 0]
    v = Y[i] - (H @ mvec)[0]
    ll += -0.5 * (np.log(2 * np.pi * S) + v * v / S)
    K = (P @ H.T)[:, 0] / S
    mvec = mvec + K * v
    P = P - np.outer(K, H @ P)
# brute force: stationary Gaussian with covariance from closed form
varY = sigma ** 2 / (2 * theta) * (2 / x ** 2) * (x - 1 + e1)
C = np.empty((n, n))
for i in range(n):
    for j in range(n):
        k = abs(i - j)
        C[i, j] = varY if k == 0 else sigma ** 2 / (2 * theta) * (1 - e1) ** 2 / x ** 2 * e1 ** (k - 1)
sign, logdet = np.linalg.slogdet(C)
ll_bf = -0.5 * (n * np.log(2 * np.pi) + logdet + Y @ np.linalg.solve(C, Y))
print(f"Kalman loglik={ll:.8f}, brute-force loglik={ll_bf:.8f}, diff={ll-ll_bf:.2e}")

# ---------- (E) rotation OU ----------
print("== (E) rotation OU dX = -(I + omega*Om) X dt + sqrt(2D) dW ==")
D = 0.5
Om = np.array([[0.0, -1.0], [1.0, 0.0]])
for omega in [0.0, 2.0, 7.0]:
    A = np.eye(2) + omega * Om
    Sig = solve_continuous_lyapunov(-A, -2 * D * np.eye(2))   # (-A) S + S (-A)^T = -2D I
    tau = 0.4
    Ctau = Sig @ expm(-A.T * tau)       # Cov(X_t, X_{t+tau}) = Sigma exp(-A^T tau)
    print(f"omega={omega}: stationary cov=\n{Sig.round(6)}, cross-cov asymmetry C12-C21 at tau=0.4: {Ctau[0,1]-Ctau[1,0]:+.5f} "
          f"(theory {2*D*np.exp(-tau)*np.sin(omega*tau):+.5f} up to sign)")
Delta = 0.5
w1, w2 = 1.0, 1.0 + 2 * np.pi / Delta
P1 = expm(-(np.eye(2) + w1 * Om) * Delta)
P2 = expm(-(np.eye(2) + w2 * Om) * Delta)
print(f"aliasing: max|exp(-A1 Delta)-exp(-A2 Delta)|={np.abs(P1-P2).max():.2e} for omega={w1} and omega+2pi/Delta={w2:.4f}")
