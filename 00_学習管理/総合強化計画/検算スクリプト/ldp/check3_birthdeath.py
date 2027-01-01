# Birth-death chains: exact rare-event exponents vs Fokker-Planck (chemical Langevin) approximation
import numpy as np
from scipy import integrate, optimize
from scipy.special import logsumexp

print("===== SIS: birth n -> n+1 at R0 n (N-n)/N, death n -> n-1 at n (gamma = 1); extinction time from n* = N(1-1/R0)")
def sis_exact(N, R0, n0):
    n = np.arange(1, N+1)
    lam = R0*n*(N-n)/N; mu = n.astype(float)
    # rho_k = prod_{j=1}^{k-1} lam_j/mu_j  (k = 1..N)
    with np.errstate(divide='ignore'):
        loglam = np.log(lam)
    logr = np.concatenate([[0.0], np.cumsum(loglam[:-1]-np.log(mu[:-1]))])   # log rho_k, k=1..N
    # tau_n = sum_{i=1}^n sum_{k=i}^N (1/mu_k) rho_k / rho_i
    logterm = logr - np.log(mu)                       # log( rho_k / mu_k )
    # suffix logsumexp
    suf = np.logaddexp.accumulate(logterm[::-1])[::-1]   # log sum_{k>=i} rho_k/mu_k
    inner = suf - logr                                # log sum_{k>=i} (rho_k/rho_i)/mu_k
    return logsumexp(inner[:n0])                      # log tau_{n0}

def S_exact(R0): return np.log(R0) - 1 + 1/R0
def S_cle(R0):   return 2*(1-1/R0) - 4/R0*np.log((R0+1)/2)

def sis_fp(N, R0, x0, npts=400001):
    # T(x0) = 2N int_0^{x0} e^{N Phi(y)} int_y^1 e^{-N Phi(z)}/a(z) dz dy ,  Phi(x) = (2/R0)[R0(1-x) - 1 - 2 log((R0(1-x)+1)/2)]
    Phi = lambda x: (2/R0)*(R0*(1-x) - 1 - 2*np.log((R0*(1-x)+1)/2))
    a = lambda x: R0*x*(1-x) + x
    # grid: logarithmic near 0 then linear
    zl = np.logspace(-14, -3, 4000)
    zr = np.linspace(1e-3, 1.0, npts)[1:]
    z = np.concatenate([zl, zr])
    f = np.exp(-N*Phi(z))/a(z)
    # inner(y) = int_y^1 f dz   (cumulative from the right, trapezoid)
    seg = 0.5*(f[1:]+f[:-1])*np.diff(z)
    inner = np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]])
    g = np.exp(N*Phi(z))*inner
    mask = z <= x0
    val = integrate.trapezoid(g[mask], z[mask]) + g[0]*z[0]   # tiny piece [0, 1e-14]
    return np.log(2*N*val)

for R0 in [2.0, 5.0]:
    print(" R0 = %.1f : S_exact = %.6f, S_CLE = %.6f" % (R0, S_exact(R0), S_cle(R0)))
    print("   N | log(tau_exact)/N | log(tau_exact) - N S_exact | tau_exact / [R0/(R0-1)^2 sqrt(2 pi/N) e^{N S}] | log(T_FP)/N | log(T_FP) - N S_CLE | tau_exact/T_FP | e^{N(S_ex - S_CLE)}")
    for N in [50, 100, 200, 400, 800, 1600]:
        n0 = int(round(N*(1-1/R0)))
        lt = sis_exact(N, R0, n0)
        pref = np.log(R0/(R0-1)**2*np.sqrt(2*np.pi/N))
        lf = sis_fp(N, R0, 1-1/R0)
        print("  %5d  %.6f  %+.4f  %.4f  |  %.6f  %+.4f  |  %.4g  %.4g" % (
            N, lt/N, lt - N*S_exact(R0), np.exp(lt - N*S_exact(R0) - pref), lf/N, lf - N*S_cle(R0),
            np.exp(lt-lf), np.exp(N*(S_exact(R0)-S_cle(R0)))))

print("===== Bistable self-activating gene: birth N*lam(x), lam = a0 + a1 x^2/(K^2+x^2), death N*x")
a0, a1, K = 0.1, 2.0, 1.0
lam = lambda x: a0 + a1*x**2/(K**2+x**2)
mu = lambda x: x
F = lambda x: lam(x) - mu(x)
xL = optimize.brentq(F, 0.01, 0.3); xU = optimize.brentq(F, 0.3, 0.9); xH = optimize.brentq(F, 1.0, 2.5)
print(" fixed points: xL=%.6f (stable), xU=%.6f (unstable), xH=%.6f (stable)" % (xL, xU, xH))
ex = lambda x: np.log(mu(x)/lam(x))
cl = lambda x: 2*(mu(x)-lam(x))/(mu(x)+lam(x))
S_LU_ex = integrate.quad(ex, xL, xU)[0]; S_LU_cl = integrate.quad(cl, xL, xU)[0]
S_HU_ex = integrate.quad(ex, xH, xU)[0]; S_HU_cl = integrate.quad(cl, xH, xU)[0]
print(" barrier L->U : exact %.6f  CLE %.6f  diff %.6f (CLE/exact = %.4f)" % (S_LU_ex, S_LU_cl, S_LU_ex-S_LU_cl, S_LU_cl/S_LU_ex))
print(" barrier H->U : exact %.6f  CLE %.6f  diff %.6f (CLE/exact = %.4f)" % (S_HU_ex, S_HU_cl, S_HU_ex-S_HU_cl, S_HU_cl/S_HU_ex))
print(" relative stability exponent  V(H->U) - V(L->U): exact %.6f, CLE %.6f" % (S_HU_ex-S_LU_ex, S_HU_cl-S_LU_cl))

def chain_mfpt_up(N, nfrom, nto):
    # E[tau_{k->k+1}] = sum_{j=0}^k (1/lam_j) prod_{i=j+1}^k mu_i/lam_i ; reflecting at 0
    n = np.arange(0, nto+1)
    lamn = N*lam(n/N); mun = n.astype(float)   # death rate N*mu(n/N) = n
    # c_k = prod_{i=1}^k mu_i/lam_i
    with np.errstate(divide='ignore'):
        logc = np.concatenate([[0.0], np.cumsum(np.log(mun[1:]) - np.log(lamn[1:]))])
    # E_k = sum_{j<=k} (1/lam_j) c_k/c_j
    logt = -np.log(lamn) - logc
    pre = np.logaddexp.accumulate(logt)
    logE = pre + logc
    return logsumexp(logE[nfrom:nto])

def chain_mfpt_down(N, nfrom, nto, nmax):
    # E[tau_{k->k-1}] = sum_{j=k}^{nmax} (1/mu_j) prod_{i=k}^{j-1} lam_i/mu_i ; reflecting at nmax
    n = np.arange(0, nmax+1)
    lamn = N*lam(n/N); mun = n.astype(float)
    logd = np.zeros(nmax+1)
    logd[2:] = np.cumsum(np.log(lamn[1:-1]) - np.log(mun[1:-1]))      # d_j = prod_{i=1}^{j-1} lam_i/mu_i , j>=1
    logt = np.full(nmax+1, -np.inf); logt[1:] = logd[1:] - np.log(mun[1:])
    suf = np.logaddexp.accumulate(logt[::-1])[::-1]
    logE = suf - logd
    return logsumexp(logE[nto+1:nfrom+1])

def fp_mfpt_up(N, x0, x1, npts=200001):
    # T = 2N int_{x0}^{x1} e^{N Phi(y)} int_0^y e^{-N Phi(z)}/a(z) dz dy,  Phi' = -2F/a , reflecting at 0
    z = np.linspace(0.0, x1, npts)
    a = lam(z) + mu(z)
    dPhi = -2*(lam(z)-mu(z))/a
    Phi = integrate.cumulative_trapezoid(dPhi, z, initial=0.0)
    f = np.exp(-N*(Phi-Phi.min()))/a
    inner = integrate.cumulative_trapezoid(f, z, initial=0.0)
    g = np.exp(N*(Phi-Phi.min()))*inner
    mask = z >= x0
    return np.log(2*N*integrate.trapezoid(g[mask], z[mask]))

print("   N | log T_exact(L->H)/N | log T_FP(L->H)/N | T_exact/T_FP | e^{N dS} ||  log T_exact(H->L)/N")
for N in [50, 100, 200, 400, 800]:
    nL, nH = int(round(N*xL)), int(round(N*xH))
    le = chain_mfpt_up(N, nL, nH)
    lf = fp_mfpt_up(N, xL, xH)
    ld = chain_mfpt_down(N, nH, nL, 6*N)
    print("  %5d  %.6f  %.6f  %.4g  %.4g  ||  %.6f" % (N, le/N, lf/N, np.exp(le-lf), np.exp(N*(S_LU_ex-S_LU_cl)), ld/N))
print("   (targets: S_LU exact %.6f, CLE %.6f ; S_HU exact %.6f)" % (S_LU_ex, S_LU_cl, S_HU_ex))
