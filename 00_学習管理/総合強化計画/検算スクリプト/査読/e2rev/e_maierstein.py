"""E2査読E: Maier-Stein の臨界値と幾何的作用の最小化、V(-1,x) と定理5.3 の数値確認"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize

# 軸上 w=V_yy の Riccati: -1/2 (x-x^3) w' = -2 al x^2(1-x^2)+(1+x^2) w - w^2/2,  w(-1)=4
def wend(al):
    # 平衡点 x=-1 近傍の級数: w=4+k(x+1); x から独立変数 s（脱出軌道の時間）で積分  dx/ds=-(x-x^3)
    f = lambda s, Y: [-(Y[0]-Y[0]**3), 2*(-2*al*Y[0]**2*(1-Y[0]**2)+(1+Y[0]**2)*Y[1]-Y[1]**2/2)]
    d = 1e-5
    # w' (x=-1) を線形化から: 左辺 -1/2(-2 e)k e.. 数値的に最適な k を解く: -1/2*(x-x^3)|_{x=-1+e}= e ; e k = -4al e+(-2e)*4+ (2-4) k e
    k = (-4*al-8)/3
    ev = lambda s, Y: Y[1]+50; ev.terminal = True
    r = solve_ivp(f, (0, 40), [-1+d, 4+k*d], events=ev, rtol=1e-10, atol=1e-12)
    return r.y[0, -1], r.y[1, -1], r.y[1].min()
for al in (1, 3, 3.9, 3.99, 4.01, 4.1, 5, 10):
    print('alpha', al, 'x_end %.4g w_end %.4g  min w %.4g' % wend(al))

def act(al, n=120):
    """幾何的作用（中点則）+ 等間隔化の罰則"""
    b = lambda X: np.stack([X[:, 0]-X[:, 0]**3-al*X[:, 0]*X[:, 1]**2, -(1+X[:, 0]**2)*X[:, 1]], 1)
    def S(z):
        X = np.vstack([[-1, 0], z.reshape(-1, 2), [0, 0]]); d = np.diff(X, axis=0); m = (X[1:]+X[:-1])/2; B = b(m)
        L = np.sqrt((d**2).sum(1)+1e-16); return (L*np.sqrt((B**2).sum(1)+1e-16)-(d*B).sum(1)).sum(), L
    def g(z):
        s, L = S(z); return s+1.0*n*((L-L.mean())**2).sum()
    best = None
    for amp in (0.0, .3, .6):
        s = np.linspace(0, 1, n+1)[1:-1]; z0 = np.stack([-1+s, amp*np.sin(np.pi*s)], 1).ravel()
        # 数値勾配の代わりに複素数を避けて解析勾配を autograd 的に: 疎な差分
        def grad(z):
            G = np.zeros_like(z); h = 1e-6
            for off in range(4):       # 点は隣の2区間だけに効く → 2点飛ばしで同時差分は罰則の平均で崩れるので平均を固定
                pass
            return None
        r = minimize(g, z0, method='L-BFGS-B', options=dict(maxiter=400, maxfun=10**7, ftol=1e-13, gtol=1e-8))
        s_, L = S(r.x)
        if best is None or s_ < best[0]-1e-9: best = (s_, amp, np.abs(r.x[1::2]).max(), r.x[-2:]/np.abs(r.x[-2]))
    return best
for al in (1, 3, 5, 10):
    print('alpha', al, '最小幾何的作用(軸上は0.5):', act(al, 60), flush=True)
