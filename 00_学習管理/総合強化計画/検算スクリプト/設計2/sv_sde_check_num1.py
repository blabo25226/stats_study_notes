# 生存時間とSDE：数値による検算（決定論的な計算）
import numpy as np
from scipy.stats import norm, gamma as Gam
from scipy.special import gammainc, erfc
from scipy.linalg import expm, eigh_tridiagonal
from scipy.optimize import brentq
from scipy.integrate import quad
import mpmath as mp
mp.mp.dps = 40


def head(s):
    print('\n== '+s)


# 1. BMのハザード比と長時間極限
head('1 BM: ハザード比 t->0, t->inf')
def Sbm(t, x, mu, s=1):
    t = mp.mpf(t)
    return mp.ncdf((x-mu*t)/(s*mp.sqrt(t)))-mp.e**(2*mu*x/s**2)*mp.ncdf((-x-mu*t)/(s*mp.sqrt(t)))
def fbm(t, x, mu, s=1):
    t = mp.mpf(t)
    return x/(s*mp.sqrt(2*mp.pi*t**3))*mp.e**(-(x-mu*t)**2/(2*s**2*t))
x0, m0, m1 = mp.mpf(1), mp.mpf('0.5'), mp.mpf(1)
hr = lambda t: fbm(t, x0, m1)/Sbm(t, x0, m1)/(fbm(t, x0, m0)/Sbm(t, x0, m0))
print(' HR(0.001)=%.4f  理論 e^{x(m1-m0)}=%.4f' % (hr('0.001'), mp.e**(x0*(m1-m0))))
print(' HR at', [(tt, float(hr(tt))) for tt in (0.5, 1, 3, 10, 100, 2000)], ' 理論極限', float((m1/m0)**2))
# 逆に x0 も動かすと交差
hr2 = lambda t: fbm(t, mp.mpf('1.5'), m1)/Sbm(t, mp.mpf('1.5'), m1)/(fbm(t, x0, m0)/Sbm(t, x0, m0))
print(' x0=1.5,mu=1 対 x0=1,mu=.5 のHR:', [(tt, round(float(hr2(tt)), 3)) for tt in (0.2, 1, 3, 10)])

# 2. OU->0
head('2 OU->0')
def Sou(t, x, th, s):
    st = s**2*(mp.e**(2*th*t)-1)/(2*th)
    return mp.erf(x/mp.sqrt(2*st))
haz = lambda S, t: -mp.diff(lambda u: mp.log(S(u)), t)
print(' th=.9 h(5),h(20):', float(haz(lambda u: Sou(u, 1, mp.mpf('.9'), 1.4), 5)), float(haz(lambda u: Sou(u, 1, mp.mpf('.9'), 1.4), 20)))
print(' th=-.7 S(60)=%.8f 理論 %.8f' % (Sou(mp.mpf(60), .9, mp.mpf('-.7'), 1.2), 2*mp.ncdf(.9*mp.sqrt(1.4)/1.2)-1))

# 有限体積（流束形、指数適合）で吸収・消滅つきFP
def fv(b, a, k, lo, hi, n, x0, T, nt, absl=True, absr=False, ts=None):
    """dX=b dt+ sqrt(a) dW、FPを指数適合・陰解法で解く。境界は面に置く。"""
    h = (hi-lo)/n
    xc = lo+(np.arange(n)+.5)*h
    xf = lo+np.arange(n+1)*h
    from scipy.linalg import solve_banded
    Bf = lambda z: np.where(np.abs(z) < 1e-8, 1-z/2, z/np.expm1(np.where(np.abs(z) < 1e-8, 1, z)))
    # J=b p-(a p)'/2 = beta p - D p' , D=a/2, beta=b-a'/2
    eps = 1e-6
    D = a(xf)/2
    da = (a(xf+eps)-a(xf-eps))/(2*eps)
    beta = b(xf)-da/2
    J_l = np.zeros(n+1); J_r = np.zeros(n+1)  # J_i = J_l[i]*p_{i-1}-J_r[i]*p_i
    i = np.arange(1, n)
    pe = beta[i]*h/D[i]
    J_l[i] = D[i]/h*Bf(-pe); J_r[i] = D[i]/h*Bf(pe)
    out0 = outL = 0.
    if absl:
        pe = beta[0]*(h/2)/D[0]; J_r[0] = D[0]/(h/2)*Bf(pe)
    if absr:
        pe = beta[n]*(h/2)/D[n]; J_l[n] = D[n]/(h/2)*Bf(-pe)
    main = -(J_l[1:]+J_r[:-1])/h-k(xc)
    up = J_r[1:-1]/h      # p_{i+1} -> cell i
    low = J_l[1:-1]/h     # p_{i-1} -> cell i
    p = np.zeros(n)
    j = (x0-lo)/h-.5; jj = int(np.floor(j)); w = j-jj
    p[jj] = (1-w)/h; p[jj+1] = w/h
    dt = T/nt
    ab = np.zeros((3, n)); ab[1] = 1-dt*main; ab[0, 1:] = -dt*up; ab[2, :-1] = -dt*low
    S = [1.]; F0 = [0.]; FL = [0.]; K = [0.]
    P = []
    for it in range(nt):
        p = solve_banded((1, 1), ab, p)
        S.append(p.sum()*h); F0.append(F0[-1]+dt*J_r[0]*p[0]); FL.append(FL[-1]+dt*J_l[n]*p[-1])
        K.append(K[-1]+dt*(k(xc)*p).sum()*h)
        P.append(p[0])
    return np.linspace(0, T, nt+1), np.array(S), np.array(F0), np.array(FL), np.array(K), xc, p

# 3. 吸収＋消滅、質量の収支
head('3 OU 吸収(0)+消滅 k=0.3x^2/2: 質量の収支')
th, s, kq = .8, 1., .3
for n, nt in ((400, 4000), (800, 16000)):
    tt, S, F0, FL, K, xc, p = fv(lambda x: -th*(x-1), lambda x: s**2+0*x, lambda x: kq*x**2/2, 0, 8, n, 1., 4., nt)
    print(f' n={n}: S(4)={S[-1]:.5f} 流出={F0[-1]:.5f} 消滅={K[-1]:.5f} 和-1={S[-1]+F0[-1]+K[-1]-1:.1e}')

# 4. 二つの出口（ドリフトつきBM, [0,1]）
head('4 二つの出口')
def two(t, x, mu, s=1., L=1., N=400):
    n = np.arange(1, N)
    lam = mu**2/(2*s*s)+n**2*np.pi**2*s*s/(2*L*L)
    c = np.pi*s*s/L**2*n*np.sin(n*np.pi*x/L)*np.exp(-lam*t)
    f0 = np.exp(-mu*x/s**2)*c.sum()
    fL = np.exp(mu*(L-x)/s**2)*(c*(-1)**(n+1)).sum()
    return f0, fL
mu = .8
for x in (.5, .3):
    r = [two(t, x, mu)[1]/two(t, x, mu)[0] for t in (.02, .05, .1, .3, 1., 2.)]
    PL = quad(lambda t: two(t, x, mu)[1], 1e-4, 12, limit=400)[0]
    th_ = (1-np.exp(-2*mu*x))/(1-np.exp(-2*mu))
    print(f' x={x}: fL/f0={np.round(r, 5)}  理論(中点) e^mu={np.exp(mu):.5f};  P(L)={PL:.6f} 理論 {th_:.6f}')
tt, S, F0, FL, K, xc, p = fv(lambda x: mu+0*x, lambda x: 1+0*x, lambda x: 0*x, 0, 1, 800, .3, 1., 20000, True, True)
print(f'  有限体積 F0(1)={F0[-1]:.5f} FL(1)={FL[-1]:.5f}; 級数 {quad(lambda t: two(t,.3,mu)[0],1e-4,1,limit=300)[0]:.5f} {quad(lambda t: two(t,.3,mu)[1],1e-4,1,limit=300)[0]:.5f}')
# 1-KM（他原因を打ち切り扱い）との差
g = np.linspace(1e-4, 3, 6001); f0 = np.array([two(u, .3, mu)[0] for u in g]); fL = np.array([two(u, .3, mu)[1] for u in g])
from scipy.integrate import cumulative_trapezoid as ct
Sv = 1-ct(f0+fL, g, initial=0); LamL = ct(fL/np.maximum(Sv, 1e-300), g, initial=0)
i1 = np.searchsorted(g, 1.)
print(f'  t=1: F_L={ct(fL,g,initial=0)[i1]:.4f}  1-exp(-Lambda_L)={1-np.exp(-LamL[i1]):.4f}')

# 5. 区間BM: ハザードの収束の速さ
head('5 区間[0,1]のBM: ハザードの収束率')
lamn = lambda n: n**2*np.pi**2/2
def hz(t, x, mu=0.):
    n = np.arange(1, 200)
    lam = mu**2/2+lamn(n)
    c = np.sin(n*np.pi*x)*n*(1-(-1.)**n*np.exp(mu))/(n**2*np.pi**2+mu**2)
    e = np.exp(-(lam-lam[0])*t)
    return (c*lam*e).sum()/(c*e).sum()-lam[0]
for mu_ in (0., .8):
    t1, t2 = (.3, .5)
    print(f' mu={mu_}, x=.3: 収束率 {np.log(hz(t1,.3,mu_)/hz(t2,.3,mu_))/(t2-t1):.4f};  l2-l1={lamn(2)-lamn(1):.4f}, l3-l1={lamn(3)-lamn(1):.4f}')

# 6. CIR->0
head('6 CIR->0（吸収）')
ka, m, sg, x0 = 1., .25, 1., .7
q = 2*ka*m/sg**2
Scir = lambda t: gammainc(1-q, 2*ka*x0/(sg**2*(np.exp(ka*t)-1)))
print(' q=', q, ' S(.5),S(1),S(2)=', [round(Scir(t), 5) for t in (.5, 1, 2)], ' h(15)=', float(-(np.log(Scir(15.01))-np.log(Scir(14.99)))/.02), ' 理論', ka*(1-q))
# 後退方程式を y=sqrt(x) 座標でなく尺度座標で差分：BESQを使わず独立に確認
def back(q, ka, sg, x0, T, n=1500, xmax=12., nt=6000):
    # s'=x^{-q}e^{2ka x/s2}, L=(1/m)(f'/s')'。非一様格子 x=xmax*(i/n)^4
    xg = xmax*(np.arange(n+1)/n)**4
    s2 = sg**2
    sp_ = lambda a_, b_: quad(lambda u: u**(-q)*np.exp(2*ka*u/s2), a_, b_)[0]
    ds = np.array([sp_(xg[i], xg[i+1]) for i in range(n)])
    xm = np.concatenate([[xg[0]], (xg[1:]+xg[:-1])/2, [xg[-1]]])
    mm = np.array([quad(lambda u: 2/s2*u**(q-1)*np.exp(-2*ka*u/s2), xm[i], xm[i+1])[0] for i in range(1, n)])
    from scipy.linalg import solve_banded
    dt = T/nt
    N = n-1
    main = -(1/ds[:-1]+1/ds[1:])/mm; up = 1/ds[1:]/mm; lo = 1/ds[:-1]/mm
    main[-1] += up[-1]  # 上端は反射
    ab = np.zeros((3, N)); ab[1] = 1-dt/2*main; ab[0, 1:] = -dt/2*up[:-1]; ab[2, :-1] = -dt/2*lo[1:]
    u = np.ones(N)
    out = []
    for it in range(nt):
        if it < 4:   # 初期は陰的オイラー
            ab2 = np.zeros((3, N)); ab2[1] = 1-dt*main; ab2[0, 1:] = -dt*up[:-1]; ab2[2, :-1] = -dt*lo[1:]
            u = solve_banded((1, 1), ab2, u)
        else:
            r_ = u+dt/2*(main*u+np.concatenate([up[:-1]*u[1:], [0]])+np.concatenate([[0], lo[1:]*u[:-1]]))
            u = solve_banded((1, 1), ab, r_)
    return np.interp(x0, xg[1:-1], u)
for T in (.5, 1., 2.):
    print(f'  差分 S({T})={back(q, ka, sg, x0, T):.5f}  公式 {Scir(T):.5f}')

# 7. 弾性BM: x=0, h の長時間
head('7 弾性BM')
Sel = lambda t, k_, x_: 1-mp.erfc(x_/mp.sqrt(2*t))+mp.e**(k_*x_+k_**2*t/2)*mp.erfc(x_/mp.sqrt(2*t)+k_*mp.sqrt(mp.mpf(t)/2))
print(' t h(t) at 1e3,1e5:', [float(t*haz(lambda u: Sel(u, 1, mp.mpf('.5')), t)) for t in (mp.mpf(1000), mp.mpf(100000))], ' 理論 1/2')

# 8. 2状態の切替ハザード
head('8 2状態切替')
k0, k1, on, off = .1, 2., .3, .2
Q = np.array([[-on, on], [off, -off]]); K_ = np.diag([k0, k1]); pi = np.array([off, on])/(on+off)
ev = np.linalg.eigvals(Q-K_).real
s_ = on+off; d = k1-k0
l1 = .5*(k0+k1+s_-np.sqrt((k1-k0+off-on)**2+4*on*off))
print(' 主固有値', -ev.max(), ' 公式', l1)
S8 = lambda t, e=1.: pi@expm((Q/e-K_)*t)@np.ones(2)
print(' h(0)=%.4f 理論(定常初期)の平均 %.4f; h(40)=%.4f' % (-(np.log(S8(1e-5)))/1e-5, pi@[k0, k1], -(np.log(S8(40.01))-np.log(S8(39.99)))/.02))
print(' 速い切替 e=1e-3: S(1)=%.5f vs exp(-mean)=%.5f; 遅い切替 e=1e3: %.5f vs 混合 %.5f' % (S8(1, 1e-3), np.exp(-pi@[k0, k1]), S8(1, 1e3), pi@np.exp(-np.array([k0, k1]))))

# 9. ガンマ過程
head('9 ガンマ過程: 高い水準ではハザードは増加')
al, sc, c = 2., .5, 3.
Sg = lambda t: gammainc(al*t, c/sc)
hs = [-(np.log(Sg(t+1e-4))-np.log(Sg(t-1e-4)))/2e-4 for t in (.5, 1, 2, 4, 8, 16, 32)]
print(' h=', np.round(hs, 4))

# 10. リセットつきBM: 長時間ハザード
head('10 リセットつきBM')
r, D, xr = 1., .5, 1.
root = brentq(lambda l: l-r*np.exp(-xr*np.sqrt((r-l)/D)), 1e-9, r*(1-1e-6))
QL = lambda s_: (lambda A: A/(1-r*A))((1-mp.e**(-xr*mp.sqrt((r+s_)/D)))/(r+s_))
Srs = lambda t: mp.invertlaplace(QL, t, method='talbot')
print(' 根', root, ' 数値 h(20)=', float(-(mp.log(Srs(mp.mpf('20.01')))-mp.log(Srs(mp.mpf('19.99'))))/mp.mpf('.02')))

# 11. クラメール・ルンドベリ 負の安全割増
head('11 CL 破産時刻')
lam, me, cc, u0 = 1., 1., .5, 2.
def LT(q_):
    A = lam*me+q_*me-cc
    R = (-A+mp.sqrt(A*A+4*cc*me*q_))/(2*cc*me)
    return (1-(1-me*R)*mp.e**(-R*u0))/q_
Scl = lambda t: mp.invertlaplace(LT, t, method='talbot')
rate = (np.sqrt(lam)-np.sqrt(cc/me))**2
print(' 指数', rate, [(T, float(haz(Scl, mp.mpf(T)))) for T in (50, 200, 800)], ' rate+1.5/t:', [rate+1.5/T for T in (50, 200, 800)])
rng = np.random.default_rng(20261224)
M = 200000; alive = np.ones(M, bool); U = np.full(M, u0); clock = np.zeros(M); T = 3.
act = np.ones(M, bool)
while act.any():
    w = rng.exponential(1/lam, M); z = rng.exponential(me, M)
    nxt = clock+w; j = act & (nxt <= T)
    U[j] += cc*w[j]-z[j]; clock[j] = nxt[j]
    act = j & (U >= 0); alive[j & (U < 0)] = False
ph = alive.mean()
print(f' S(3): MC {ph:.4f}±{np.sqrt(ph*(1-ph)/M):.4f}  逆変換 {float(Scl(3)):.4f}')

# 12. ショットノイズ
head('12 ショットノイズ')
be, de, lm, mj, xx, T = 1.2, .7, .9, .6, .5, 3.
c10 = be*mj/de
form = np.exp(-be*xx*(1-np.exp(-de*T))/de-lm*(c10/(1+c10)*T-np.log(1+c10*(1-np.exp(-de*T)))/(de*(1+c10))))
M = 400000
N = rng.poisson(lm*T, M); tot = np.zeros(M)
for i in range(N.max()):
    idx = N > i
    tj = rng.uniform(0, T, idx.sum()); zj = rng.exponential(mj, idx.sum())
    tot[idx] += zj*(1-np.exp(-de*(T-tj)))/de
v = np.exp(-be*xx*(1-np.exp(-de*T))/de-be*tot)
print(f' MC {v.mean():.5f}±{v.std()/np.sqrt(M):.5f}  公式 {form:.5f};  長時間ハザード 公式 {lm*c10/(1+c10):.4f}')

# 13. 打ち切りのある到達時刻：経路の情報量とイベントだけの情報量
head('13 muの情報量: 経路 vs イベント時刻 (x0,sigma既知, 打ち切りC)')
x0, mu = 1., .6
for C in (1., 3., 1e6):
    S_ = lambda mu_, t: float(Sbm(t, x0, mu_)); f_ = lambda t: x0/np.sqrt(2*np.pi*t**3)*np.exp(-(x0-mu*t)**2/(2*t))
    up = min(C, 200.)
    path = quad(lambda t: t*f_(t), 0, up, limit=300)[0]+(C*S_(mu, C) if C < 1e5 else 0)
    ev = quad(lambda t: (x0-mu*t)**2*f_(t), 0, up, limit=300)[0]
    if C < 1e5:
        d_ = 1e-4; sc = (S_(mu+d_, C)-S_(mu-d_, C))/(2*d_); ev += sc**2/S_(mu, C)
    print(f' C={C:g}: 経路 E[T^C]={path:.4f}  イベントのみ={ev:.4f}  比 {ev/path:.3f}')

# 14. 動く境界のヴォルテラ方程式（直線境界で照合）
head('14 積分方程式 Phi((b(t)-x0)/sqrt t)=∫Phi((b(t)-b(s))/sqrt(t-s))dF(s)')
bfun = lambda t: .6*t   # x0=1, 境界が上がる = ドリフト-.6
lhs = norm.cdf((bfun(1.5)-1)/np.sqrt(1.5))
rhs = quad(lambda s_: norm.cdf((bfun(1.5)-bfun(s_))/np.sqrt(1.5-s_))*f_(s_), 0, 1.5, limit=300)[0]
print(' 左辺 %.8f 右辺 %.8f' % (lhs, rhs))

# 15. Q過程とQSD（区間BM）: 有限時間条件づけの数値
head('15 [0,1]BM: P(X_t|T>t) と P(X_t|T>5t)')
n = np.arange(1, 60); y = np.linspace(0, 1, 2001)
ph = np.sqrt(2)*np.sin(np.outer(n, np.pi*y)); phx = np.sqrt(2)*np.sin(n*np.pi*.3)
cn = np.sqrt(2)*(1-(-1.)**n)/(n*np.pi)
def cond(t, T):
    pt = (phx*np.exp(-lamn(n)*t))@ph
    ut = (cn*np.exp(-lamn(n)*(T-t)))@ph
    g_ = pt*ut; return g_/np.trapezoid(g_, y) if hasattr(np, 'trapezoid') else g_/np.trapz(g_, y)
print(' max|cond(1,1)-QSD(π/2 sin)|=%.1e' % np.abs(cond(1., 1.)-np.pi/2*np.sin(np.pi*y)).max(),
      ' max|cond(1,2)-2sin^2|=%.1e' % np.abs(cond(1., 2.)-2*np.sin(np.pi*y)**2).max())

# 16. 半直線BM: 固定時刻の条件づけ極限 u(t-s,x)/u(t,x0)
head('16 半直線BM: u(T-1,x)/u(T,1) → (x/1)exp(mu(x-1))exp(mu^2/2)')
mu_ = mp.mpf('.6')
for T in (50, 500):
    print(T, float(Sbm(T-1, mp.mpf(2), mu_)/Sbm(T, mp.mpf(1), mu_)), float(2*mp.e**(mu_)*mp.e**(mu_**2/2)))

# 17. 比例した消滅率でも集団のハザード比は一定でない
head('17 k1=r k0 の二次ハザード: 長時間のHR')
for kk in (.1, 1, 10, 1000):
    w = lambda K: (np.sqrt(1+K)-1)/2
    print(f' kappa={kk}: HR(inf)={w(2*kk)/w(kk):.4f}', end='')
print('  範囲 (sqrt2, 2)')
