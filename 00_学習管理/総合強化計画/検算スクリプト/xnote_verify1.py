import numpy as np
from scipy.linalg import expm, eigh_tridiagonal, solve
import sympy as sp

np.set_printoptions(precision=6, suppress=True)

print("=== (A) drifted BM on (0,ell), absorbing at both ends ===")
mu, sig, ell = 0.7, 1.3, 2.0
kap = mu / sig**2


def series(x, K=4000):
    k = np.arange(1, K + 1)
    om = k * np.pi / ell
    lam = mu**2 / (2 * sig**2) + sig**2 * om**2 / 2
    c = (2 / ell) * np.exp(-kap * x) * np.sin(om * x) * om * (1 - (-1.0) ** k * np.exp(kap * ell)) / (kap**2 + om**2)
    return c, lam


n = 800
h = ell / n
xs = h * np.arange(1, n)
up = sig**2 / (2 * h**2) + mu / (2 * h)
dn = sig**2 / (2 * h**2) - mu / (2 * h)
Q = np.diag(-(up + dn) * np.ones(n - 1)) + np.diag(up * np.ones(n - 2), 1) + np.diag(dn * np.ones(n - 2), -1)
one = np.ones(n - 1)
for t in (0.1, 0.5, 1.5):
    Sfd = expm(Q * t) @ one
    for x0 in (0.5, 1.0, 1.6):
        i = int(round(x0 / h)) - 1
        c, lam = series(x0)
        print(f"t={t} x0={x0} series={np.sum(c*np.exp(-lam*t)):.6f} FD={Sfd[i]:.6f}")

Tfd = solve(Q, -one)
for x0 in (0.5, 1.0, 1.6):
    i = int(round(x0 / h)) - 1
    c, lam = series(x0)
    closed = (ell * (1 - np.exp(-2 * kap * x0)) / (1 - np.exp(-2 * kap * ell)) - x0) / mu
    print(f"mean exit x0={x0}: closed={closed:.6f} series={np.sum(c/lam):.6f} FD={Tfd[i]:.6f}")

lam1 = mu**2 / (2 * sig**2) + sig**2 * np.pi**2 / (2 * ell**2)
lam2 = mu**2 / (2 * sig**2) + sig**2 * 4 * np.pi**2 / (2 * ell**2)
ev = np.sort(np.linalg.eigvals(Q).real)[::-1]
print("lambda1 formula", lam1, "FD", -ev[0], " lambda2 formula", lam2, "FD", -ev[1])
w, V = np.linalg.eig(Q.T)
j = np.argmax(w.real)
qsd = np.abs(V[:, j].real)
qsd /= qsd.sum() * h
psi = np.exp(kap * xs) * np.sin(np.pi * xs / ell)
psi /= psi.sum() * h
print("QSD max abs diff (FD left eigvec vs exp(kap x) sin(pi x/ell)):", np.max(np.abs(qsd - psi)))
# boundary flux of the QSD = lambda1 :  flux out = (sig^2/2)(psi'(0) - psi'(ell))
psi_fun = lambda x: np.exp(kap * x) * np.sin(np.pi * x / ell)
norm = np.trapz(psi_fun(np.linspace(0, ell, 200001)), np.linspace(0, ell, 200001))
dpsi0 = np.pi / ell
dpsil = -np.exp(kap * ell) * np.pi / ell
print("boundary flux of QSD:", (sig**2 / 2) * (dpsi0 - dpsil) / norm, " vs lambda1", lam1)
c, lam = series(1.0)
for t in (0.05, 0.2, 0.5, 1.0, 2.0, 4.0):
    S = np.sum(c * np.exp(-lam * t))
    f = np.sum(c * lam * np.exp(-lam * t))
    print(f"hazard t={t}: {f/S:.6f}  (lambda1={lam1:.6f})")

print("--- sympy: eigenfunctions and L*(rho phi) = rho L phi ---")
x, m, s, l = sp.symbols("x mu sigma ell", positive=True)
k = sp.symbols("k", integer=True, positive=True)
phi = sp.exp(-m * x / s**2) * sp.sin(k * sp.pi * x / l)
lamk = m**2 / (2 * s**2) + s**2 * k**2 * sp.pi**2 / (2 * l**2)
print("L phi + lam phi =", sp.simplify(m * sp.diff(phi, x) + s**2 / 2 * sp.diff(phi, x, 2) + lamk * phi))
rho = sp.exp(2 * m * x / s**2)
psi_s = rho * phi
print("L* psi + lam psi =", sp.simplify(-sp.diff(m * psi_s, x) + s**2 / 2 * sp.diff(psi_s, x, 2) + lamk * psi_s))
a = sp.Function("a")(x)
B = sp.Function("B")(x)
f = sp.Function("f")(x)
b = a * sp.diff(B, x) / 2
rho_g = sp.exp(B) / a
lhs = -sp.diff(b * rho_g * f, x) + sp.Rational(1, 2) * sp.diff(a * rho_g * f, x, 2)
rhs = rho_g * (b * sp.diff(f, x) + a / 2 * sp.diff(f, x, 2))
print("general 1D: L*(rho f) - rho L f =", sp.simplify(lhs - rhs))
Lf = b * sp.diff(f, x) + a / 2 * sp.diff(f, x, 2)
print("general 1D: L f - (1/rho)((rho a/2) f')' =", sp.simplify(Lf - sp.diff(rho_g * a / 2 * sp.diff(f, x), x) / rho_g))

print("=== (B) OU with quadratic killing c(x)=kappa x^2/2 ===")
th, sg, kp = 1.0, 0.8, 2.0
Lx = 5.0
n = 1000
h = 2 * Lx / n
xs = -Lx + h * np.arange(n + 1)
bq = -th * xs
upv = sg**2 / (2 * h**2) + bq / (2 * h)
dnv = sg**2 / (2 * h**2) - bq / (2 * h)
upv[-1] = 0.0
dnv[0] = 0.0
Q = np.diag(-(upv + dnv)) + np.diag(upv[:-1], 1) + np.diag(dnv[1:], -1)
cvec = kp * xs**2 / 2
K = Q - np.diag(cvec)
evK = np.sort(np.linalg.eigvals(K).real)[::-1]
print("lambda1 formula (sqrt(th^2+sg^2 kp)-th)/2 =", (np.sqrt(th**2 + sg**2 * kp) - th) / 2, " FD:", -evK[0])
w, V = np.linalg.eig(Q.T)
j = np.argmin(np.abs(w))
pi = np.abs(V[:, j].real)
pi /= pi.sum()
print("h(0)=pi(c): FD", pi @ cvec, " formula kp sg^2/(4 th) =", kp * sg**2 / (4 * th))
one = np.ones(n + 1)
for t in (0.5, 2.0, 6.0, 12.0):
    E = expm(K * t)
    S = pi @ E @ one
    hz = (pi @ E @ cvec) / S
    print(f"t={t}: S={S:.6f} hazard=E[c(X_t)|alive]={hz:.6f}")
# QSD check: Gaussian with variance? right eigfn exp(-alpha x^2/2); QSD = pi_OU * phi
alpha = (-th + np.sqrt(th**2 + sg**2 * kp)) / sg**2
w, V = np.linalg.eig(K.T)
j = np.argmax(w.real)
q = np.abs(V[:, j].real)
q /= q.sum()
var_q = q @ xs**2
print("QSD variance FD:", var_q, " formula 1/(2 th/sg^2 + alpha) =", 1 / (2 * th / sg**2 + alpha))

print("=== (C) Kramers rate vs principal eigenvalue, U=x^4/4-x^2/2, gamma=1, kBT=eps ===")
U = lambda x: x**4 / 4 - x**2 / 2
for eps in (0.05, 0.03):
    a_, b_ = -2.2, 2.2
    n = 4400
    h = (b_ - a_) / n
    xs = a_ + h * np.arange(n + 1)
    Ux = U(xs)
    upr = (eps / h**2) * np.exp(-(Ux[1:] - Ux[:-1]) / (2 * eps))  # i -> i+1, i=0..n-1
    dnr = (eps / h**2) * np.exp(-(Ux[:-1] - Ux[1:]) / (2 * eps))  # i+1 -> i
    kK = np.sqrt(2.0 * 1.0) / (2 * np.pi) * np.exp(-0.25 / eps)

    def smallest(idx_lo, idx_hi, absorb_right):
        # states idx_lo..idx_hi inclusive; reflecting at idx_lo; right end reflecting or absorbing
        N = idx_hi - idx_lo + 1
        d = np.zeros(N)
        for q_, i in enumerate(range(idx_lo, idx_hi + 1)):
            out = 0.0
            if i > idx_lo:
                out += dnr[i - 1]
            if i < idx_hi or absorb_right:
                out += upr[i]
            d[q_] = out
        off = -np.sqrt(upr[idx_lo:idx_hi] * dnr[idx_lo:idx_hi])
        return eigh_tridiagonal(d, off, select="i", select_range=(0, 1))[0]

    full = smallest(0, n, False)
    i0 = int(round((0.0 - a_) / h))
    i1 = int(round((1.0 - a_) / h))
    i15 = int(round((1.5 - a_) / h))
    abs0 = smallest(0, i0 - 1, True)
    abs1 = smallest(0, i1 - 1, True)
    abs15 = smallest(0, i15 - 1, True)
    print(f"eps={eps}: Kramers k={kK:.6e}")
    print(f"   full generator gap = {full[1]:.6e}  ratio to 2k: {full[1]/(2*kK):.4f}")
    print(f"   absorbing at 0   lambda1 = {abs0[0]:.6e}  ratio to 2k: {abs0[0]/(2*kK):.4f}")
    print(f"   absorbing at 1   lambda1 = {abs1[0]:.6e}  ratio to k: {abs1[0]/kK:.4f}")
    print(f"   absorbing at 1.5 lambda1 = {abs15[0]:.6e}  ratio to k: {abs15[0]/kK:.4f}")
