# 離散化誤差の次数、間引き、退化した境界の流出、フィルタ
import numpy as np, sympy as sp
from scipy.stats import norm
from scipy.linalg import expm
from scipy.integrate import quad
rng = np.random.default_rng(20261225)

print('== A フェラー拡散: -S\'=sigma^2 p(0+)/2（p(0+)は0でない）')
r = sp.symbols('r', real=True, nonzero=True); t, x, s = sp.symbols('t x sigma', positive=True)
b = 2*r/(s**2*(sp.exp(r*t)-1)); Lam = b*x*sp.exp(r*t)
S = 1-sp.exp(-Lam); p0 = Lam*sp.exp(-Lam)*b
print('  残差', sp.simplify((-sp.diff(S, t)-s**2/2*p0)*sp.exp(Lam)))

print('== B 消滅の離散化: OU（厳密な遷移）+k=q x^2/2 を左端点和・台形和で')
th, sg, q, x0, T = .8, 1.1, .9, 1., 2.
om = np.sqrt(th**2+q*sg**2)
A = q*np.sinh(om*T)/(om*np.cosh(om*T)+th*np.sinh(om*T))
C = .5*np.log(np.cosh(om*T)+th/om*np.sinh(om*T))-th*T/2
ex = np.exp(-A*x0**2/2-C)
def disc(n, trap):
    h = T/n; rho = np.exp(-th*h); v = sg**2*(1-rho**2)/(2*th)
    a_, c_ = (q*h/2 if trap else 0.), 0.
    for i in range(n):
        c_ += .5*np.log(1+a_*v); a_ = a_*rho**2/(1+a_*v)
        w = q*h if not (trap and i == n-1) else q*h/2
        a_ += w
    return np.exp(-a_*x0**2/2-c_)
ns = [16, 32, 64, 128]
for trap in (0, 1):
    e = [disc(n, trap)-ex for n in ns]
    print('  ', '台形' if trap else '左端', '誤差', np.array2string(np.array(e), precision=3), '次数', np.round(np.log2(np.abs(np.array(e[:-1])/e[1:])), 3))

print('== C 到達の離散監視: BM x0=1, mu=.5, T=2（求積で決定論的に）')
exS = norm.cdf((1-.5*2)/np.sqrt(2))-np.exp(1.)*norm.cdf((-1-1.)/np.sqrt(2))
def mon(n, bridge=False):
    h = T/n; M = 2400
    g, w = np.polynomial.legendre.leggauss(M); g = (g+1)*5; w = w*5
    K = np.exp(-(g[None, :]-g[:, None]+.5*h)**2/(2*h))/np.sqrt(2*np.pi*h)
    if bridge: K = K*(1-np.exp(-2*g[None, :]*g[:, None]/h))
    u = np.ones(M)
    for _ in range(n-1): u = K@(w*u)
    k0 = np.exp(-(g-1.+.5*h)**2/(2*h))/np.sqrt(2*np.pi*h)
    if bridge: k0 = k0*(1-np.exp(-2*g/h))
    return (k0*w*u).sum()
e = [mon(n)-exS for n in ns+[256]]
print('   S=', exS, '誤差', np.array2string(np.array(e), precision=4), '次数', np.round(np.log2(np.array(e[:-1])/e[1:]), 3))
print('   0.5826近似: 境界を0.5826 sqrt(h)下げる', [round(float(norm.cdf((1+.5826*np.sqrt(T/n)-1)/np.sqrt(2))-np.exp(1+.5826*np.sqrt(T/n))*norm.cdf((-2-.5826*np.sqrt(T/n))/np.sqrt(2))-exS), 5) for n in ns])
print('   ブラウン橋補正の誤差', [f'{mon(n, True)-exS:.1e}' for n in ns[:2]])

print('== D 有界な消滅率 k=K x^2/(1+x^2) の間引き（厳密）と有限差分')
Kb, th, sg, x0, T = 1.5, .8, 1.1, 1., 2.
n = 2401; xg = np.linspace(-7, 7, n); h = xg[1]-xg[0]
from scipy.linalg import solve_banded
kx = Kb*xg**2/(1+xg**2); D = sg**2/2; dr = -th*xg
up = D/h**2+dr/(2*h); lo = D/h**2-dr/(2*h); ma = -(up+lo)-kx; ma[0] += lo[0]; ma[-1] += up[-1]
nt = 4000; dt = T/nt; ab = np.zeros((3, n)); ab[1] = 1-dt/2*ma; ab[0, 1:] = -dt/2*up[:-1]; ab[2, :-1] = -dt/2*lo[1:]
u = np.ones(n)
for _ in range(nt):
    rhs = u+dt/2*(ma*u+np.r_[up[:-1]*u[1:], 0]+np.r_[0, lo[1:]*u[:-1]]); u = solve_banded((1, 1), ab, rhs)
pde = np.interp(x0, xg, u)
M = 400000; X = np.full(M, x0); tt = np.zeros(M); alive = np.ones(M, bool); act = np.ones(M, bool)
while act.any():
    i = np.where(act)[0]; w = rng.exponential(1/Kb, i.size); nx = tt[i]+w; ok = nx <= T
    act[i[~ok]] = False; i = i[ok]; w = w[ok]
    X[i] = X[i]*np.exp(-th*w)+np.sqrt(sg**2*(1-np.exp(-2*th*w))/(2*th))*rng.standard_normal(i.size); tt[i] += w
    kill = rng.random(i.size) < X[i]**2/(1+X[i]**2); alive[i[kill]] = False; act[i[kill]] = False
ph = alive.mean(); print(f'   差分 {pde:.5f}  間引き {ph:.5f}±{np.sqrt(ph*(1-ph)/M):.5f}')

print('== E ショットノイズ（別シード、200万本）')
be, de, lm, mj, xx, T = 1.2, .7, .9, .6, .5, 3.
c10 = be*mj/de
form = np.exp(-be*xx*(1-np.exp(-de*T))/de-lm*(c10/(1+c10)*T-np.log(1+c10*(1-np.exp(-de*T)))/(de*(1+c10))))
M = 2000000; N = rng.poisson(lm*T, M); tot = np.zeros(M)
for i in range(N.max()):
    idx = np.where(N > i)[0]; tj = rng.uniform(0, T, idx.size); zj = rng.exponential(mj, idx.size)
    tot[idx] += zj*(1-np.exp(-de*(T-tj)))/de
v = np.exp(-be*xx*(1-np.exp(-de*T))/de-be*tot); print(f'   MC {v.mean():.5f}±{v.std()/np.sqrt(M):.5f}  公式 {form:.5f}')

print('== F CIR強度・二次ハザードの MC（非心カイ二乗・OUの厳密な遷移、台形和 h=0.01）')
ka, m, sg, be, x0, T = 1., .3, 1., 1.4, .5, 2.
ga = np.sqrt(ka**2+2*be*sg**2); E = np.exp(ga*T)-1; B = 2*be*E/((ga+ka)*E+2*ga)
cir = (2*ga*np.exp((ka+ga)*T/2)/((ga+ka)*E+2*ga))**(2*ka*m/sg**2)*np.exp(-B*x0)
M, n = 100000, 200; h = T/n; c = sg**2*(1-np.exp(-ka*h))/(4*ka); d = 4*ka*m/sg**2
X = np.full(M, x0); I = np.zeros(M)
for _ in range(n):
    Y = c*rng.noncentral_chisquare(d, X*np.exp(-ka*h)/c); I += h*(X+Y)/2; X = Y
v = np.exp(-be*I); print(f'   CIR(2ka m<s^2): MC {v.mean():.5f}±{v.std()/np.sqrt(M):.5f} 公式 {cir:.5f}  E[k|T>t]の極限 公式 {2*be*ka*m/(ka+ga):.4f}')

print('== G 区間BM: 生存者の分布とQSD（t=1）')
nn = np.arange(1, 60); y = np.linspace(0, 1, 2001)
pt = (np.sin(nn*np.pi*.3)*np.exp(-(nn**2-1)*np.pi**2/2))@np.sin(np.outer(nn, np.pi*y)); pt /= pt.mean()*2001/2000
print('   max差 %.1e' % np.abs(pt-np.pi/2*np.sin(np.pi*y)).max())

print('== H 経路から見た到達（半直線BM, mu=.5, 識別）: 打ち切りつき尤度のsigma平坦性')
def ll(x0, mu, s, t, d):
    f = np.log(x0)-.5*np.log(2*np.pi*s*s*t**3)-(x0-mu*t)**2/(2*s*s*t)
    S = norm.cdf((x0-mu*t)/(s*np.sqrt(t)))-np.exp(2*mu*x0/s**2)*norm.cdf((-x0-mu*t)/(s*np.sqrt(t)))
    return (d*f+(1-d)*np.log(S)).sum()
t_ = rng.wald(2., 1., 500); c_ = rng.exponential(4, 500); d_ = (t_ <= c_)*1.; o = np.minimum(t_, c_)
print('   ', [round(ll(1*c, .5*c, 1*c, o, d_), 8) for c in (.5, 1, 3)])
