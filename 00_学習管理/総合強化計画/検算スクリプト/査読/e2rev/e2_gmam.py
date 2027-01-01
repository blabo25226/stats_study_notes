"""E2査読E2: Maier-Stein で幾何的作用を解析勾配つきで最小化。軸上の作用は 0.5（規約A）"""
import numpy as np
from scipy.optimize import minimize
from mpmath import mp, mpf, log as mlog

def run(al, n=80):
    def bJ(X):
        x, y = X[:, 0], X[:, 1]
        B = np.stack([x-x**3-al*x*y*y, -(1+x*x)*y], 1)
        J = np.array([[1-3*x*x-al*y*y, -2*al*x*y], [-2*x*y, -(1+x*x)]])   # J[i][j]=db_i/dx_j
        return B, J
    def f(z, pen):
        X = np.vstack([[-1, 0], z.reshape(-1, 2), [0, 0]]); d = np.diff(X, axis=0); m = (X[1:]+X[:-1])/2
        B, J = bJ(m); L = np.sqrt((d*d).sum(1)+1e-18); nB = np.sqrt((B*B).sum(1)+1e-18)
        S = (L*nB-(d*B).sum(1)).sum(); dev = L-L.mean(); val = S+pen*n*(dev**2).sum()
        gd = (nB/L)[:, None]*d-B+(2*pen*n*dev/L)[:, None]*d
        u = (L/nB)[:, None]*B-d; gm = np.stack([J[0, 0]*u[:, 0]+J[1, 0]*u[:, 1], J[0, 1]*u[:, 0]+J[1, 1]*u[:, 1]], 1)
        G = np.zeros_like(X); G[1:] += gd+gm/2; G[:-1] += -gd+gm/2
        return val, G[1:-1].ravel(), S
    best = None
    for amp in (0., .2, .5):
        s = np.linspace(0, 1, n+1)[1:-1]; z = np.stack([-1+s, amp*np.sin(np.pi*s)], 1).ravel()
        r = minimize(lambda z: f(z, 1.)[:2], z, jac=True, method='L-BFGS-B', options=dict(maxiter=1500, maxfun=3000, ftol=1e-15, gtol=1e-9))
        S = f(r.x, 1.)[2]; Y = r.x[1::2]; i = -20
        if best is None or S < best[0]-1e-7: best = (S, amp, abs(Y).max(), r.x[2*i+1]/r.x[2*i])
    return best
for al in (1, 3, 5, 10):
    print('alpha=%g  最小作用=%.5f (初期振幅 %g)  max|y|=%.3f  鞍点近くの y/x=%.3f' % ((al,)+run(al)), flush=True)

mp.dps = 20
R = mpf(3)/2; print('SIS R0=1.5 dS =', mlog(R)-1+1/R-(2*(1-1/R)-4/R*mlog((R+1)/2)))
# バースト: 平均より低発現側では p_exact<p_CLE<0（CLEのVが小さい）、高発現側で p_CLE>p_exact となる範囲
for B in (.05, .1, .1565, .2, .5, 1, 5, 20):
    x = np.linspace(1e-6, 1, 200001)[:-1]*B; lo = np.log(x*(1+B)/(B*(1+x)))-2*(x-B)/(x+B+2*B*B)
    x = B*np.logspace(1e-5, 6, 200001); hi = np.log(x*(1+B)/(B*(1+x)))-2*(x-B)/(x+B+2*B*B)
    print('B', B, '低発現側 max(pe-pc)=%.2e' % lo.max(), ' 高発現側 pe-pc の範囲 [%.2e, %.2e]' % (hi.min(), hi.max()))
# 脱出時刻の変動係数（2次モーメントの厳密積分）
U = lambda x: x**4/4-x**2/2
def cv(eps):
    x = np.linspace(-3, 1, 400001); h = x[1]-x[0]; w = np.exp(-2*(U(x)+.25)/eps); r = np.exp(2*(U(x)+.25)/eps)
    cum = lambda f: np.concatenate([[0], np.cumsum((f[1:]+f[:-1])/2)*h])
    def solve(rhs): F = cum(2/eps*r*cum(w*rhs)); return F[-1]-F
    T1 = solve(np.ones_like(x)); T2 = solve(2*T1); i = 200000; return T1[i], np.sqrt(T2[i]-T1[i]**2)/T1[i]
for e in (.25, .2, .16, .125, .05): print('CV eps', e, cv(e))
