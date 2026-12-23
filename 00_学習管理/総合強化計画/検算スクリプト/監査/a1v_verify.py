# Independent verification of A1 candidates
import numpy as np, sympy as sp
from scipy.linalg import expm
from scipy.stats import gamma, norm, skellam

print("== A1-1: increments from CME matrix exponential (k=20, g=1, x0=30) ==")
k, g, x0, N = 20.0, 1.0, 30, 121
Q = np.zeros((N, N))
for i in range(N):
    if i + 1 < N: Q[i, i+1] = k
    if i > 0: Q[i, i-1] = g*i
    Q[i, i] = -Q[i].sum()
s = np.arange(N)
for h in [1e-1, 1e-2, 1e-3]:
    p = expm(Q*h)[x0]; m = (p*(s-x0)).sum(); v = (p*(s-x0)**2).sum() - m*m
    print(h, "E", m, "Var", v, "E/h", m/h, "Var/h", v/h, " a,b2 =", k-g*x0, k+g*x0)

print("== A1-2: b const, a=0; term2 = d/dt p, sign vs uniform variance growth ==")
x, t, b = sp.symbols('x t b', positive=True)
X = sp.symbols('X', real=True)
p = sp.exp(-X**2/(2*b**2*t))/sp.sqrt(2*sp.pi*b**2*t)
T2 = sp.simplify(sp.Rational(1, 2)*sp.diff(b**2*p, X, 2))
print("term2/p =", sp.factor(sp.simplify(T2/p)))
print("int term2 =", sp.simplify(sp.integrate(T2, (X, -sp.oo, sp.oo))),
      " int x^2 term2 =", sp.simplify(sp.integrate(X**2*T2, (X, -sp.oo, sp.oo))))
flux = sp.simplify(-sp.diff(b**2*p, X)/2)
x1 = sp.symbols('x1', real=True)
P_right = sp.Rational(1, 2)*sp.erfc(x1/(b*sp.sqrt(2*t)))
print("d/dt P(X_t>x1) - flux(x1) =", sp.simplify(sp.diff(P_right, t) - flux.subs(X, x1)))

print("== FP residual, full flux ==")
A, B, P = [sp.Function(n)(X, t) for n in 'ABP']
J = A*P - sp.diff(B*P, X)/2
print(sp.simplify(-sp.diff(J, X) + sp.diff(A*P, X) - sp.diff(B*P, X, 2)/2))

print("== Example 1: stationary law u = x+k/g ~ Gamma(4k/g, rate 2) ==")
K, G, u = sp.symbols('K G u', positive=True)
q = u**(4*K/G-1)*sp.exp(-2*u)
xx = u - K/G
Jst = (K-G*xx)*q - sp.diff((K+G*xx)*q, u)/2
print("stationary flux:", sp.simplify(Jst/q))
for m in [1, 5, 10, 20]:
    d = gamma(4*m, scale=0.5)
    print("k/g", m, "mean", d.mean()-m, "var", d.var(), "P(x<0)", d.cdf(m))

print("== Example 2: Skellam vs FP; inversion ==")
kp, km, d, a, c = sp.symbols('kp km d a c')
print(sp.solve([d*(kp-km)-a, d**2*(kp+km)-c], [kp, km], dict=True))
for (p1, m1) in [(100., 5.), (100., 0.)]:
    tt = 1.0
    mean = 8*(p1-m1)*tt; var = 64*(p1+m1)*tt
    # simulated positions, then inversion
    rng = np.random.default_rng(0); n = 200000
    pos = 8*(rng.poisson(p1*tt, n)-rng.poisson(m1*tt, n))
    ah, bh = pos.mean()/tt, pos.var()/tt
    print((p1, m1), "mean/var", mean, var, "sim", ah, bh, "inverted", (bh/64+ah/8)/2, (bh/64-ah/8)/2, "r", bh/(8*ah))
for r in [0.4, 0.5]:
    v = 800.; print("r", r, "->", (r*v/8+v/8)/2, (r*v/8-v/8)/2)
print("Erlang-m stepping randomness: variance/mean of step count, m=2:")
n = 100000; rng = np.random.default_rng(1); tt = 20.; rate = 10.
c2 = rng.poisson(2*rate*tt, n)//2
print(" var/mean =", c2.var()/c2.mean(), "(1/m = 0.5)")

print("== A1-4: discrete measure p_n=2^-n, f(x_n)=(-1)^(n+1) 2^n/n ==")
n_ = sp.symbols('n', positive=True, integer=True)
print("sum p f =", sp.summation((-1)**(n_+1)/n_, (n_, 1, sp.oo)), " sum p|f| =", sp.summation(1/n_, (n_, 1, sp.oo)), "sum p =", sp.summation(2**(-n_), (n_, 1, sp.oo)))
