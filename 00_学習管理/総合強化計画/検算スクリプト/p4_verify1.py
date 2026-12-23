import itertools
import numpy as np

# ---------- 1. Kramers: exact MFPT double integral vs Kramers formula ----------
def U(x):
    return x**4 / 4 - x**2 / 2

def mfpt(kT, b_abs, x0=-1.0, gamma=1.0, lo=-4.0, n=400001):
    D = kT / gamma
    z = np.linspace(lo, b_abs, n)
    dz = z[1] - z[0]
    em = np.exp(-(U(z) - U(-1.0)) / kT)
    inner = np.concatenate([[0.0], np.cumsum((em[1:] + em[:-1]) / 2) * dz])
    ep = np.exp((U(z) - U(-1.0)) / kT)
    f = ep * inner
    mask = z >= x0
    zz, ff = z[mask], f[mask]
    return np.sum((ff[1:] + ff[:-1]) / 2 * np.diff(zz)) / D

print("== Kramers (U=x^4/4-x^2/2, dU=1/4, gamma=1) ==")
for kT in [0.125, 0.05, 0.03125, 0.02]:
    dU = 0.25
    k_kr = np.sqrt(2.0 * 1.0) / (2 * np.pi) * np.exp(-dU / kT)
    t_full = mfpt(kT, 1.0)
    t_top = mfpt(kT, 0.0)
    print(f"beta*dU={dU/kT:5.1f}  k_Kramers*tau_full={k_kr*t_full:.4f}  tau_top/tau_full={t_top/t_full:.4f}")

# ---------- 2. Telegraph model: Fano factor ----------
def telegraph_fano(kon, koff, ksyn, g, nmax=400):
    # states (s, n), s=0 off, s=1 on ; index = s*(nmax+1)+n
    N = 2 * (nmax + 1)
    Q = np.zeros((N, N))
    def idx(s, n):
        return s * (nmax + 1) + n
    for n in range(nmax + 1):
        Q[idx(0, n), idx(1, n)] += kon
        Q[idx(1, n), idx(0, n)] += koff
        if n < nmax:
            Q[idx(1, n), idx(1, n + 1)] += ksyn
        if n > 0:
            Q[idx(0, n), idx(0, n - 1)] += g * n
            Q[idx(1, n), idx(1, n - 1)] += g * n
    Q -= np.diag(Q.sum(axis=1))
    A = np.vstack([Q.T, np.ones(N)])
    rhs = np.zeros(N + 1)
    rhs[-1] = 1
    p, *_ = np.linalg.lstsq(A, rhs, rcond=None)
    pn = p[: nmax + 1] + p[nmax + 1 :]
    n = np.arange(nmax + 1)
    m = (n * pn).sum()
    v = (n**2 * pn).sum() - m**2
    return m, v / m

print("== Telegraph Fano ==")
for kon, koff, ksyn, g in [(0.5, 2.0, 40.0, 1.0), (2.0, 0.7, 15.0, 1.0), (0.2, 20.0, 400.0, 1.0)]:
    m, F = telegraph_fano(kon, koff, ksyn, g)
    m_th = ksyn / g * kon / (kon + koff)
    F_th = 1 + ksyn * koff / ((kon + koff) * (kon + koff + g))
    print(f"mean {m:.5f} vs {m_th:.5f} ; Fano {F:.5f} vs {F_th:.5f} ; bursty approx 1+B = {1+ksyn/koff:.3f}")

# ---------- 3. Two-stage model: protein Fano = 1 + b/(1+eta) ----------
from scipy.linalg import solve_continuous_lyapunov
print("== Two-stage Fano ==")
for km, gm, kp, gp in [(2.0, 1.0, 10.0, 0.1), (5.0, 2.0, 4.0, 1.0)]:
    m = km / gm
    p = kp * m / gp
    A = np.array([[-gm, 0.0], [kp, -gp]])
    B = np.diag([km + gm * m, kp * m + gp * p])
    C = solve_continuous_lyapunov(A, -B)
    b, eta = kp / gm, gp / gm
    print(f"Fano_p {C[1,1]/p:.6f} vs {1 + b/(1+eta):.6f} ; Fano_m {C[0,0]/m:.6f}")

# ---------- 4. 1D Ising: brute force vs transfer matrix ----------
print("== 1D Ising ==")
N, bJ, bh = 10, 0.7, 0.3
Z = 0.0
corr = 0.0
mag = 0.0
for s in itertools.product([-1, 1], repeat=N):
    s = np.array(s)
    w = np.exp(bJ * np.sum(s * np.roll(s, -1)) + bh * s.sum())
    Z += w
    mag += w * s[0]
lp = np.exp(bJ) * np.cosh(bh) + np.sqrt(np.exp(2 * bJ) * np.sinh(bh) ** 2 + np.exp(-2 * bJ))
lm = np.exp(bJ) * np.cosh(bh) - np.sqrt(np.exp(2 * bJ) * np.sinh(bh) ** 2 + np.exp(-2 * bJ))
print("Z brute", Z, "transfer", lp**N + lm**N)
# h=0 correlation in infinite chain ~ tanh^r ; finite ring: (t^r + t^(N-r))/(1+t^N)
bh0 = 0.0
Z0 = 0.0
c3 = 0.0
for s in itertools.product([-1, 1], repeat=N):
    s = np.array(s)
    w = np.exp(bJ * np.sum(s * np.roll(s, -1)))
    Z0 += w
    c3 += w * s[0] * s[3]
t = np.tanh(bJ)
print("corr r=3 brute", c3 / Z0, "ring formula", (t**3 + t ** (N - 3)) / (1 + t**N))
# magnetisation per spin, thermodynamic limit formula vs large-N numerical derivative
m_th = np.sinh(bh) / np.sqrt(np.sinh(bh) ** 2 + np.exp(-4 * bJ))
eps = 1e-6
def lnlp(h):
    return np.log(np.exp(bJ) * np.cosh(h) + np.sqrt(np.exp(2 * bJ) * np.sinh(h) ** 2 + np.exp(-2 * bJ)))
print("m formula", m_th, "d ln lambda+/d(bh)", (lnlp(bh + eps) - lnlp(bh - eps)) / (2 * eps))
# decimation
K = 0.9
Kp = 0.5 * np.log(np.cosh(2 * K))
print("decimation tanh K' vs tanh^2 K:", np.tanh(Kp), np.tanh(K) ** 2)

# ---------- 5. Curie-Weiss at Tc: N^{-1/4} scaling of magnetisation ----------
print("== Curie-Weiss at Tc ==")
from scipy.special import gammaln
for N in [200, 800, 3200, 12800]:
    k = np.arange(N + 1)
    mval = (2 * k - N) / N
    logw = gammaln(N + 1) - gammaln(k + 1) - gammaln(N - k + 1) + 0.5 * N * mval**2  # beta J = 1
    w = np.exp(logw - logw.max())
    w /= w.sum()
    m2 = (w * mval**2).sum()
    # prediction: x = m N^{1/4}, density ∝ exp(-x^4/12) -> <x^2> = sqrt(12) Gamma(3/4)/Gamma(1/4)
    from math import gamma
    pred = np.sqrt(12) * gamma(0.75) / gamma(0.25)
    print(f"N={N:6d}  <m^2> N^(1/2) = {m2*np.sqrt(N):.4f}   prediction {pred:.4f}")

# ---------- 6. ABP effective diffusion (2D) quick MC ----------
print("== ABP 2D ==")
rng = np.random.default_rng(20261223)
v0, Dr, Dt, dt, T, M = 1.0, 0.5, 0.1, 0.01, 200.0, 4000
n = int(T / dt)
th = rng.uniform(0, 2 * np.pi, M)
x = np.zeros(M)
y = np.zeros(M)
for _ in range(n):
    x += v0 * np.cos(th) * dt + np.sqrt(2 * Dt * dt) * rng.standard_normal(M)
    y += v0 * np.sin(th) * dt + np.sqrt(2 * Dt * dt) * rng.standard_normal(M)
    th += np.sqrt(2 * Dr * dt) * rng.standard_normal(M)
msd = (x**2 + y**2).mean()
tau = 1 / Dr
Deff = Dt + v0**2 / (2 * Dr)
msd_th = 4 * Dt * T + 2 * v0**2 * tau * (T - tau * (1 - np.exp(-T / tau)))
print(f"MSD sim {msd:.2f}  theory {msd_th:.2f}  (4 Deff T = {4*Deff*T:.2f}),  SE ~ {msd/np.sqrt(M):.2f}")
