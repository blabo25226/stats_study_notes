# J. 有界な消滅率の間引き法, E. 状態依存の打ち切りとKM・IPCW, F. 点過程フィルタの照合
import numpy as np, sys
from scipy.integrate import solve_ivp
from scipy.linalg import expm, solve_banded
rng = np.random.default_rng(20261225)
th, sg = 1., 1.
def ou(x, h): return x*np.exp(-th*h)+np.sqrt(sg**2*(1-np.exp(-2*th*h))/(2*th))*rng.standard_normal(np.shape(x))
K = 2.; k = lambda x: K*x*x/(1+x*x)     # 有界な消滅率
def pde(x0, T, M=2400, dt=.002, R=7.):  # 後退方程式 u_t=Lu-ku, 端はノイマン
    g = np.linspace(-R, R, M+1); h = g[1]-g[0]
    lo = .5*sg**2/h**2+th*g/(2*h); up = .5*sg**2/h**2-th*g/(2*h); d = -(lo+up)-k(g)
    up[0] += lo[0]; lo[-1] += up[-1]
    u = np.ones(M+1); ab = np.zeros((3, M+1)); ab[0, 1:] = -dt/2*up[:-1]; ab[1] = 1-dt/2*d; ab[2, :-1] = -dt/2*lo[1:]
    for _ in range(int(round(T/dt))):
        rhs = (1+dt/2*d)*u; rhs[:-1] += dt/2*up[:-1]*u[1:]; rhs[1:] += dt/2*lo[1:]*u[:-1]
        u = solve_banded((1, 1), ab, rhs)
    return np.interp(x0, g, u)
x0, T = 1.5, 1.5
print('後退方程式 u(1.5,1.5)', pde(x0, T, 1200, .004), pde(x0, T))
n = 400000
def thin(n):
    X = np.full(n, x0); t = np.zeros(n); act = np.ones(n, bool); surv = np.zeros(n, bool)
    while act.any():
        i = np.flatnonzero(act); e = rng.exponential(1/K, i.size); late = t[i]+e > T
        surv[i[late]] = True; act[i[late]] = False
        j = i[~late]; X[j] = ou(X[j], e[~late]); t[j] += e[~late]
        act[j[rng.random(j.size) < k(X[j])/K]] = False
    return surv.mean()
p = thin(n); print('間引き', p, 'SE', np.sqrt(p*(1-p)/n))
for h in (.5, .1):   # 左端点で積分した近似（負の対照）
    X = np.full(n, x0); I = np.zeros(n)
    for _ in range(int(round(T/h))): I += k(X)*h; X = ou(X, h)
    w = np.exp(-I); print('左端点の離散化 h', h, w.mean(), 'SE', w.std()/np.sqrt(n))

# E. k_T=x^2/2, k_C=3x^2/2。細かい刻みで T,C を作り KM と IPCW を計算
def dep(n, h, T, kT=1., kC=3., m0=1.5, g0=.2):
    X = m0+np.sqrt(g0)*rng.standard_normal(n); al = np.ones(n, bool); w = np.ones(n); km = 1.; net = np.ones(n); out = {}
    I_T = np.zeros(n)
    for j in range(int(round(T/h))):
        Y = ou(X, h); q = h*(X*X+Y*Y)/4          # 台形則 ∫x^2/2
        I_T += kT*q; w *= np.exp(kC*q); u = rng.random(n); tot = 1-np.exp(-(kT+kC)*q)
        ev = al & (u < tot); isT = ev & (rng.random(n) < kT/(kT+kC))
        km *= 1-isT.sum()/max(al.sum()-.5*(ev & ~isT).sum(), 1); al &= ~ev; X = Y
        if (j+1) % int(round(1/h)) == 0: z = al*w; out[j+1] = (km, z.mean(), z.std()/np.sqrt(n), np.exp(-I_T).mean(), al.mean())
    return out
for q, v in dep(200000, .01, 2.).items(): print('従属打ち切り t', q*.01, 'KM %.4f IPCW %.4f(SE %.4f) 正味 %.4f 残り %.4f' % v)

# F. 2状態の潜在過程と点過程の観測: 事象歴の尤度をフィルタと行列積で比べる
Q = np.array([[-.3, .3], [.6, -.6]]); kk = np.array([.2, 2.]); D = np.diag(kk); p0 = np.array([.6, .4])
ev = [.7, 1.1, 2.9]; TT = 4.
v = p0.copy(); t = 0
for e in ev: v = v@expm((Q-D)*(e-t))@D; t = e
print('行列積の尤度(対数)', np.log((v@expm((Q-D)*(TT-t))).sum()))
f = lambda t, z: np.r_[z[:2]@Q-(kk-z[:2]@kk)*z[:2], z[:2]@kk]
z = np.r_[p0, 0]; ll = 0; t = 0
for e in ev+[TT]:
    z = solve_ivp(f, (t, e), z, rtol=1e-11, atol=1e-13).y[:, -1]; t = e
    if e != TT: kb = z[:2]@kk; ll += np.log(kb); z[:2] = kk*z[:2]/kb
print('フィルタの尤度(対数)', ll-z[2])
