import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

def bern(z):                      # B(z) = z / (exp(z) - 1), B(0) = 1
    z = np.asarray(z, float)
    out = np.asarray(1.0 - z / 2)
    big = np.abs(z) > 1e-8
    with np.errstate(over="ignore"):
        out[big] = z[big] / np.expm1(z[big])
    return out

def operator(Phi, D, l, r, N, scheme="sg", ends=("refl", "refl"), kill=None):
    """dP/dt = Q P for dp/dt = -dJ/dx - k p,  J = -(D p)' - D p Phi'."""
    h = (r - l) / N
    x = l + h * (np.arange(N) + 0.5)
    Dx, dP = D(x) * np.ones(N), np.diff(Phi(x))
    if scheme == "sg":            # J_{i+1/2} = lam[i] P[i] - mu[i] P[i+1]
        lam = Dx[:-1] * bern(dP) / h
        mu = Dx[1:] * bern(-dP) / h
    else:                         # central difference
        lam = Dx[:-1] * (1 - dP / 2) / h
        mu = Dx[1:] * (1 + dP / 2) / h
    diag = np.zeros(N)
    diag[:-1] -= lam / h
    diag[1:] -= mu / h
    out = np.zeros((2, N))        # outflow rates through the two ends
    if ends[0] == "abs":          # absorbing face at distance h/2
        out[0, 0] = 2 * Dx[0] * bern(Phi(np.array([l])) - Phi(x[:1]))[0] / h**2
    if ends[1] == "abs":
        out[1, -1] = 2 * Dx[-1] * bern(Phi(np.array([r])) - Phi(x[-1:]))[0] / h**2
    k = np.zeros(N) if kill is None else kill(x) * np.ones(N)
    diag -= out[0] + out[1] + k
    Q = sp.diags([lam / h, diag, mu / h], [-1, 0, 1], format="csc")
    return x, h, Q, out, k

def march(Q, P, dt, steps, theta=1.0):
    """(I - theta dt Q) P_new = (I + (1 - theta) dt Q) P_old."""
    I = sp.identity(Q.shape[0], format="csc")
    A = splu((I - theta * dt * Q).tocsc())
    R = (I + (1 - theta) * dt * Q).tocsr()
    for _ in range(steps):
        P = A.solve(R @ P)
    return P
