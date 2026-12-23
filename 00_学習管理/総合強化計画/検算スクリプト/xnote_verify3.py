import numpy as np
from scipy.linalg import expm

# check  d/dt h(t) = pi_t(L c) - Var_{pi_t}(c)  for OU + quadratic killing (finite-difference generator)
th, sg, kp = 1.0, 0.8, 2.0
Lx, n = 4.0, 320
h = 2 * Lx / n
xs = -Lx + h * np.arange(n + 1)
b = -th * xs
up = sg**2 / (2 * h**2) + b / (2 * h)
dn = sg**2 / (2 * h**2) - b / (2 * h)
up[-1] = 0.0
dn[0] = 0.0
Q = np.diag(-(up + dn)) + np.diag(up[:-1], 1) + np.diag(dn[1:], -1)
c = kp * xs**2 / 2
K = Q - np.diag(c)
w, V = np.linalg.eig(Q.T)
pi = np.abs(V[:, np.argmin(np.abs(w))].real)
pi /= pi.sum()
Lc = Q @ c


def cond(t):
    q = pi @ expm(K * t)
    return q / q.sum()


for t in (0.0, 0.3, 1.0, 3.0):
    d = 1e-3
    p0 = cond(t)
    hp = cond(t + d) @ c
    hm = cond(max(t - d, 0.0)) @ c
    dh = (hp - hm) / (d if t == 0.0 else 2 * d)
    rhs = p0 @ Lc - (p0 @ c**2 - (p0 @ c) ** 2)
    print(f"t={t}: h={p0@c:.6f} dh/dt numeric={dh:.6f}  pi_t(Lc)-Var(c)={rhs:.6f}")
print("at t=0 theory -Var_pi(c) = -kp^2 v^2/2 =", -(kp**2) * (sg**2 / (2 * th)) ** 2 / 2)

# Hall-Wellner time change: Cov(U(s)/(1+s2(s)), U(t)/(1+s2(t))) = K(s)(1-K(t)) -- Monte Carlo with a Gaussian martingale
rng = np.random.default_rng(7)
s2 = np.array([0.3, 0.8, 1.7])
inc = np.diff(np.concatenate(([0.0], s2)))
Z = rng.normal(size=(400000, 3)) * np.sqrt(inc)
U = np.cumsum(Z, axis=1)
Bb = U / (1 + s2)
Kc = s2 / (1 + s2)
C = np.cov(Bb.T)
print("HW cov MC:", C[0, 1], C[0, 2], C[1, 2], " theory:", Kc[0] * (1 - Kc[1]), Kc[0] * (1 - Kc[2]), Kc[1] * (1 - Kc[2]))
