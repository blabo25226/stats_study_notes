import numpy as np
from scipy import stats, integrate, optimize
rng = np.random.default_rng(1)

print("== MCMC 2-state neff ==")
P = np.array([[2/3, 1/3], [1, 0]]); pi = np.array([.75, .25])
h = np.array([0., 1.]); hc = h - pi@h; v = pi@hc**2
rho = [pi@(hc*(np.linalg.matrix_power(P, k)@hc))/v for k in range(1, 60)]
print("rho1..3", rho[:3], "neff/n =", 1/(1+2*sum(rho)))
R, n = 4000, 2000
x = (rng.random(R) < .25).astype(int); s = np.zeros(R)
for t in range(n):
    u = rng.random(R)
    x = np.where(x == 0, (u < 1/3).astype(int), 0); s += x
print("n*Var(mean) MCMC", n*np.var(s/n), " iid", 3/16)

print("== Cauchy scoring ==")
def step(th, xs):
    u = xs-th
    return th + 4/len(xs)*np.sum(u/(1+u*u))
for xs in ([0., 0.1, -0.1], [-0.3, 0.2, 0.0, 0.4, -0.5]):
    xs = np.array(xs)
    f = lambda th: np.sum(np.log(1+(xs-th)**2))
    m = optimize.minimize_scalar(f, bounds=(-1, 1), method='bounded', options={'xatol': 1e-12}).x
    u = xs-m; J = np.sum(2*(1-u*u)/(1+u*u)**2)
    th = np.median(xs)+0.05; tr = [th]
    for _ in range(200):
        th = step(th, xs); tr.append(th)
    print(xs, "MLE", m, "J", J, "I", len(xs)/2, "rate", 1-J/(len(xs)/2), "last", tr[-3:], "loglik first/last", -f(tr[0]), -f(tr[-1]))
for n in (3, 5, 10, 20, 50):
    bad = 0; N = 1500
    for _ in range(N):
        xs = rng.standard_cauchy(n); th = np.median(xs)
        for _ in range(400):
            new = step(th, xs); d = abs(new-th); th = new
            if d < 1e-9: break
        bad += d > 1e-6
    print("n", n, "scoring from median not converged fraction", bad/N)

print("== IS lighter tails but finite var (sigma2=1,s2=.75) ==")
for s2 in (.75, .55):
    val = integrate.quad(lambda y: np.exp(-y*y+y*y/(2*s2))*np.sqrt(2*np.pi*s2)/(2*np.pi), -60, 60)[0]
    print(s2, val, "theory", s2/np.sqrt(2*s2-1))
print("== self-normalised IS with g=U(1,2), h=1_[1,2] ==")
y = rng.uniform(1, 2, 10**5); w = stats.norm.pdf(y)
print("SN", np.sum(1.*w)/np.sum(w), "plain", w.mean(), "true", stats.norm.cdf(2)-stats.norm.cdf(1), "n*Var", w.var())

print("== histogram loglik by m ==")
d = np.array([.05, .1, .2, .25, .8, .9])
for m in range(1, 13):
    N = np.bincount(np.floor(d*m+1e-12).astype(int), minlength=m); q = N[N > 0]
    print(m, N, round(np.sum(q*np.log(m*q/6)), 4))

print("== symmetry ratio ==")
for p in (.001, .01, .1, .25, .4, .49): print(p, (1-2*p)/(2*(1-p)))

print("== ABO ==")
nA, nB, nAB, nO = 40, 12, 4, 44; p = q = r = 1/3
for t in range(500):
    a = nA*p/(p+2*r); b = nB*q/(q+2*r)
    p, q, r = (2*a+nA-a+nAB)/200, (2*b+nB-b+nAB)/200, (nA-a+nB-b+2*nO)/200
print(p, q, r)
print("== misc ==")
print("binom", [stats.binom.cdf(k//4, k, .5) for k in (12, 24, 48)], [(16/27)**(k/4) for k in (12, 24, 48)])
u = np.linspace(0, .5, 200001); f = .5*stats.norm.pdf(u); print("var theta3", f.var())

print("== Gibbs on two separated squares sharing x-range ==")
# support [0,1]x[0,1] U [0,1]x[2,3], uniform
xx = .5; yy = .5; c = 0; T = 20000
for t in range(T):
    xx = rng.random(); yy = rng.random() + (2 if rng.random() < .5 else 0); c += yy > 1.5
print("fraction upper", c/T)

print("== permutation CLT mean diff, skewed fixed outcomes ==")
z = rng.exponential(size=400); D = []
for _ in range(20000):
    pr = rng.permutation(400); D.append(z[pr[:200]].mean()-z[pr[200:]].mean())
D = np.array(D); S2 = z.var(ddof=1)
print("KS to normal", stats.kstest(D/np.sqrt(S2*(1/200+1/200)), 'norm').statistic)
