import numpy as np
import time

rng = np.random.default_rng(2026)

# ---------------------------------------------------------------- (a)
print('=== (a) 2D non-gradient example: b=(-Dx-cx(1-y^2), -Dy+cy(1-x^2)), D=1, c=2; claim p_ss = N(0,I)')
t0 = time.time()
D, c = 1.0, 2.0
N = 10000
dt = 1e-3
steps = 10000
X = np.zeros(N)
Y = np.zeros(N)
sx, sy = [], []
for k in range(steps):
    bx = -D*X - c*X*(1 - Y**2)
    by = -D*Y + c*Y*(1 - X**2)
    X = X + bx*dt + np.sqrt(2*D*dt)*rng.standard_normal(N)
    Y = Y + by*dt + np.sqrt(2*D*dt)*rng.standard_normal(N)
    if k*dt >= 3.0 and k % 50 == 0:
        sx.append(X.copy())
        sy.append(Y.copy())
sx = np.concatenate(sx)
sy = np.concatenate(sy)
print(f'   E x^2={np.mean(sx**2):.4f} (1)  E y^2={np.mean(sy**2):.4f} (1)  E xy={np.mean(sx*sy):.4f} (0)')
print(f'   E x^4={np.mean(sx**4):.4f} (3)  E y^4={np.mean(sy**4):.4f} (3)  E x^2y^2={np.mean(sx**2*sy**2):.4f} (1)')
print(f'   P(|x|<1)={np.mean(np.abs(sx) < 1):.4f} (0.6827)  P(|y|<1)={np.mean(np.abs(sy) < 1):.4f} (0.6827)'
      f'   nan={np.isnan(sx).any()}  [{time.time()-t0:.1f}s]')

# ---------------------------------------------------------------- (b)
print('=== (b) position-dependent friction gamma(x)=1+0.5 tanh x, U=0, kT=1, X0=0: mean displacement at t=0.2')
T = 1.0
tend = 0.2


def gamma(x):
    return 1 + 0.5*np.tanh(x)


def dgamma(x):
    return 0.5/np.cosh(x)**2


t0 = time.time()
N = 200000
dt = 1e-3
res = {}
for name, alpha in [('Ito (alpha=0)', 0.0), ('Stratonovich (alpha=1/2)', 0.5), ('anti-Ito (alpha=1)', 1.0)]:
    X = np.zeros(N)
    for k in range(int(round(tend/dt))):
        g = gamma(X)
        Dp = -T*dgamma(X)/g**2
        X = X + alpha*Dp*dt + np.sqrt(2*T/g*dt)*rng.standard_normal(N)
    res[name] = (X.mean(), X.std()/np.sqrt(N), np.mean(X**2))
    print(f'   overdamped {name:<26s}: mean={X.mean():+.4f} +- {X.std()/np.sqrt(N):.4f},  E X^2={np.mean(X**2):.4f}')
print(f'   [{time.time()-t0:.1f}s]')

for m in [0.02, 0.005]:
    t0 = time.time()
    N = 100000
    dt = m/40
    X = np.zeros(N)
    V = np.sqrt(T/m)*rng.standard_normal(N)
    for k in range(int(round(tend/dt))):
        X = X + V*dt/2
        g = gamma(X)
        c1 = np.exp(-g*dt/m)
        V = c1*V + np.sqrt(T/m*(1 - c1**2))*rng.standard_normal(N)
        X = X + V*dt/2
    print(f'   underdamped m={m:<6g}: mean={X.mean():+.4f} +- {X.std()/np.sqrt(N):.4f},  E X^2={np.mean(X**2):.4f}'
          f'   [{time.time()-t0:.1f}s]')

# ---------------------------------------------------------------- (c)
print('=== (c) Jarzynski: dragged harmonic trap U=(x-lambda)^2/2, lambda=u t, gamma=kT=1, u=1, tau=2 (Delta F=0)')
t0 = time.time()
N = 200000
dt = 1e-3
u, tau = 1.0, 2.0
X = rng.standard_normal(N)
W = np.zeros(N)
Qs = np.zeros(N)      # heat absorbed by the system, Stratonovich (midpoint) sum of dU/dx o dX
lam = 0.0
U0 = X**2/2
for k in range(int(round(tau/dt))):
    W += -(X - lam)*u*dt                      # dW = (dU/dlambda) dlambda
    Xn = X - (X - lam)*dt + np.sqrt(2*dt)*rng.standard_normal(N)
    Qs += ((X + Xn)/2 - lam)*(Xn - X)         # midpoint rule
    X = Xn
    lam += u*dt
U1 = (X - lam)**2/2
Wth = u**2*(tau - (1 - np.exp(-tau)))
print(f'   <exp(-W)> = {np.mean(np.exp(-W)):.4f} (1),  <W> = {W.mean():.4f} (theory {Wth:.4f}),'
      f'  Var W / (2<W>) = {W.var()/(2*W.mean()):.4f} (1)')
print(f'   first law residual mean|dU - Q - W| = {np.mean(np.abs(U1 - U0 - Qs - W)):.2e}'
      f'  (Stratonovich heat; O(dt) discretisation)   [{time.time()-t0:.1f}s]')

# ---------------------------------------------------------------- (d)
print('=== (d) TUR on a ring / constant drift: dX = v dt + sqrt(2D) dW;  Var(J)/<J>^2 * Sigma = 2 ?')
N = 200000
vdr, Dc, tau = 1.3, 0.7, 1.5
J = vdr*tau + np.sqrt(2*Dc*tau)*rng.standard_normal(N)
Sigma = vdr**2/Dc*tau
print(f'   product = {J.var()/J.mean()**2*Sigma:.4f} (2)')
