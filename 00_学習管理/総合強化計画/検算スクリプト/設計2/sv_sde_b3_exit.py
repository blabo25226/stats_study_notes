# A. 2つの出口をもつドリフトつきブラウン運動: 級数, 有限体積の数値解, モンテカルロ（ブラウン橋補正つき）
import numpy as np
from scipy.integrate import quad
from scipy.stats import norm
from scipy.sparse import diags, identity
from scipy.sparse.linalg import splu

def flux(t, x, a, b, s=1., N=400):
    n = np.arange(1, N+1); e = np.exp(-(n*np.pi*s/a)**2*t/2)
    pre = np.pi*s**2/a**2*np.exp(-b*b*t/(2*s*s))
    f0 = pre*np.exp(-b*x/s**2)*(n*np.sin(n*np.pi*x/a)*e).sum()
    fa = pre*np.exp(b*(a-x)/s**2)*(n*np.sin(n*np.pi*(a-x)/a)*e).sum()
    return f0, fa
x, a, b = .7, 2., -.4
F0 = quad(lambda t: flux(t, x, a, b)[0], 1e-3, 60, limit=400)[0]; Fa = quad(lambda t: flux(t, x, a, b)[1], 1e-3, 60, limit=400)[0]
sc = lambda z: 1-np.exp(-2*b*z)
print('出口の確率 級数', F0, Fa, '尺度関数', 1-sc(x)/sc(a), sc(x)/sc(a))
for t in (.05, .2, 1, 3, 10):
    f0, fa = flux(t, x, a, b); print('t', t, 'λa/λ0', fa/f0)
print('極限 exp(ba)', np.exp(b*a), '主固有値', b*b/2+np.pi**2/(2*a*a))
print('中央から出発: 比は一定', [flux(t, 1., a, b)[1]/flux(t, 1., a, b)[0] for t in (.05, .5, 5)])
# 正味の生存関数（出口aを取り除く）と exp(-Λ0)
def S(t):
    n = np.arange(1, 401); nu = b*b/2+(n*np.pi/a)**2/2
    I = (n*np.pi/a)*(1-(-1.)**n*np.exp(b*a))/(b*b+(n*np.pi/a)**2)
    return 2/a*np.exp(-b*x)*(np.sin(n*np.pi*x/a)*I*np.exp(-nu*t)).sum()
def net(t, m=-b): return norm.cdf((x-m*t)/np.sqrt(t))-np.exp(2*m*x)*norm.cdf((-x-m*t)/np.sqrt(t))
for t in (1, 2, 4, 8):
    L0 = quad(lambda u: flux(u, x, a, b)[0]/S(u), 1e-3, t, limit=400)[0]
    print('t', t, 'S', S(t), 'exp(-Λ0)', np.exp(-L0), '出口を除いた生存', net(t), '1-F0', 1-quad(lambda u: flux(u, x, a, b)[0], 1e-3, t, limit=400)[0])
# 有限体積（前進方程式, 中心差分, 後退オイラー→クランク・ニコルソン）
def fv(M, dt, T):
    h = a/M; g = (np.arange(M)+.5)*h; D = .5
    lo = D/h**2+b/(2*h); up = D/h**2-b/(2*h); d = -2*D/h**2*np.ones(M)
    d[0] = -(D/h**2+b/(2*h)) - 2*D/h**2; d[-1] = -(D/h**2-b/(2*h)) - 2*D/h**2
    A = diags([lo*np.ones(M-1), d, up*np.ones(M-1)], [-1, 0, 1], format='csc')
    p = np.exp(-(g-x)**2/(2*.001)); p /= p.sum()*h  # 幅の狭い初期分布
    I = identity(M, format='csc'); E = splu(I-dt/4*A); C = splu(I-dt/2*A); R = I+dt/2*A
    c0 = ca = 0.;
    for _ in range(4): p = E.solve(p); c0 += dt/4*2*D/h*p[0]; ca += dt/4*2*D/h*p[-1]
    for _ in range(int(round(T/dt))-1):
        q = C.solve(R@p); m = (p+q)/2; c0 += dt*2*D/h*m[0]; ca += dt*2*D/h*m[-1]; p = q
    return c0, ca, p.sum()*h
for M, dt in ((100, .004), (200, .002), (400, .001)): print('有限体積 M', M, fv(M, dt, 2.))
print('級数  F0(2),Fa(2),S(2)', quad(lambda u: flux(u, x, a, b)[0], 1e-3, 2, limit=400)[0], quad(lambda u: flux(u, x, a, b)[1], 1e-3, 2, limit=400)[0], S(2))
# モンテカルロ
rng = np.random.default_rng(20261224)
def mc(n, dt, T, corr):
    X = np.full(n, x); al = np.ones(n, bool); N0 = Na = 0
    for _ in range(int(round(T/dt))):
        i = np.flatnonzero(al); u = X[i]; v = u+b*dt+np.sqrt(dt)*rng.standard_normal(i.size)
        h0 = v <= 0; ha = v >= a
        if corr:
            inn = ~(h0 | ha); U = rng.random(i.size); p0 = np.exp(-2*u*v/dt); pa = np.exp(-2*(a-u)*(a-v)/dt)
            h0 |= inn & (U < p0); ha |= inn & (U > 1-pa) & ~h0
        N0 += h0.sum(); Na += ha.sum(); X[i] = v; al[i[h0 | ha]] = False
    return N0/n, Na/n
n = 200000
for dt in (.02, .005):
    for corr in (False, True):
        r = mc(n, dt, 2., corr); print('MC dt', dt, '補正', corr, r, 'SE', [np.sqrt(q*(1-q)/n) for q in r])
