# 追加の検算：加齢と選択の分解、初期分布の裾、準定常分布の非一意、打ち切りと推定
import numpy as np, sympy as sp, mpmath as mp
from scipy.integrate import solve_ivp, quad

print('== I lambda\' = E[Lk|T>t]-Var(k|T>t)（二次ハザード、ガウスの閉じた系）')
m, g, b0, b1, s, ka = sp.symbols('m gamma b0 b1 sigma kappa')
md = b0+b1*m-ka*g*m; gd = 2*b1*g+s**2-ka*g**2
lam = ka/2*(m**2+g)
lamd = sp.diff(lam, m)*md+sp.diff(lam, g)*gd
# Lk = (b0+b1 x)ka x + s^2 ka/2 ; Var(x^2)=2g^2+4 m^2 g
ELk = ka*(b0*m+b1*(m**2+g))+s**2*ka/2
Var = ka**2/4*(2*g**2+4*m**2*g)
print('   残差', sp.expand(lamd-(ELk-Var)))
k0, k1, on, off, p = sp.symbols('k0 k1 k_on k_off p')
pd = on*(1-p)-off*p-(k1-k0)*p*(1-p)
print('   2状態の残差', sp.expand((k1-k0)*pd-((1-p)*on*(k1-k0)+p*off*(k0-k1)-(k1-k0)**2*p*(1-p))))

print('== J OU→0、初期分布がパレート（裾の指数 alpha<1）: ハザードは alpha*theta に向かう')
th, sg = 1., 1.
for al in (.5, 1.5):
    def S(t):
        st = mp.mpf(sg)**2*(mp.e**(2*th*t)-1)/(2*th)
        # P(X0>x)=x^{-al}, x>=1。部分積分で S=erf(1/√(2st))+∫_1^∞ x^{-al} d/dx erf
        c = 1/mp.sqrt(2*st)
        return mp.erf(c)+2/mp.sqrt(mp.pi)*c**al*mp.gammainc((1-al)/2, c**2)/2
    h = [float(-(mp.log(S(t+.01))-mp.log(S(t-.01)))/.02) for t in (3, 6, 12)]
    print(f'   alpha={al}: h(3),h(6),h(12)={np.round(h, 4)}  予想 {min(al*th, th)}')

print('== K OUの準定常分布の族: lam=theta/2 でも正で可積分')
for la in (.5, 1., 1.3):
    r = solve_ivp(lambda y, v: [v[1], -2/sg**2*(th*(v[0]+y*v[1])+la*v[0])], (0, 60), [0, 1], rtol=1e-10, atol=1e-13, dense_output=True)
    y = np.linspace(0, 60, 60001); nu = r.sol(y)[0]
    I = np.trapz(nu, y)
    print(f'   lam={la}: min(nu)={nu.min():.2e}  流出/質量={sg**2/2/I:.4f}  裾の指数 {np.log(nu[50000]/nu[25000])/np.log(2) if nu[50000]>0 and nu[25000]>0 else float("nan"):.3f} （予想 {-1-la/th}）')

print('== L ガンマ過程の長時間ハザード ~ alpha log(alpha t beta/c)')
from scipy.special import gammaln
from mpmath import gammainc as gi
al, sc, c = 2., .5, 3.
SS = lambda t: mp.gammainc(al*t, 0, c/sc, regularized=True)
print('  ', [(t, float(-(mp.log(SS(t+.001))-mp.log(SS(t-.001)))/.002), round(al*np.log(al*t*sc/c), 4)) for t in (30, 300, 3000)])

print('== M 左右対称な初期分布は到達時刻だけでは区別できない（区間BM）')
n = np.arange(1, 100); cn = np.sqrt(2)*(1-(-1.)**n)/(n*np.pi)
u = lambda t, x: (cn*np.sqrt(2)*np.sin(n*np.pi*x)*np.exp(-n**2*np.pi**2*t/2)).sum()
print('   S(.1;.2),S(.1;.8)=', u(.1, .2), u(.1, .8))

print('== N 弾性BM（一般のsigma）: Robin条件と熱方程式')
t, x, s, k = sp.symbols('t x sigma kappa', positive=True)
U = sp.erf(x/(s*sp.sqrt(2*t)))+sp.exp(k*x+k**2*s**2*t/2)*sp.erfc(x/(s*sp.sqrt(2*t))+k*s*sp.sqrt(t/2))
print('  ', sp.simplify(sp.diff(U, t)-s**2/2*sp.diff(U, x, 2)), sp.simplify((sp.diff(U, x)-k*U).subs(x, 0)))

print('== O 生存者の横断面から流束0の公式で求めたドリフトの偏り（区間BM, 真のb=0）')
y = sp.symbols('y', positive=True)
nu = sp.sin(sp.pi*y)
print('   b_hat=(a nu)\'/(2nu)=', sp.simplify(sp.diff(nu, y)/(2*nu)), '（真の値は0）')

print('== P 線形の時間変更: b/a が一定なら S(t)=S_BM(tau(t))')
from scipy.stats import norm
# dX=-rho*sig2(t)dt+sig(t)dW, sig2(t)=1+t, x0=1, rho=.4。1段ずつ厳密な正規+ブラウン橋補正（各段で比が一定なら橋の公式は分散だけで決まる）
rng = np.random.default_rng(7); M = 400000; n = 40; T = 1.5; g = np.linspace(0, T, n+1); tau = g+g**2/2
X = np.ones(M); w = np.ones(M)
for i in range(n):
    d = tau[i+1]-tau[i]; Y = X-.4*d+np.sqrt(d)*rng.standard_normal(M)
    w *= np.where(Y > 0, 1-np.exp(-2*np.maximum(X, 0)*np.maximum(Y, 0)/d), 0); X = Y
F = lambda t: norm.cdf((1-.4*t)/np.sqrt(t))-np.exp(.8)*norm.cdf((-1-.4*t)/np.sqrt(t))
print(f'   MC {w.mean():.5f}±{w.std()/np.sqrt(M):.5f}  公式 {F(tau[-1]):.5f}')

print('== Q 点過程フィルタ: 2状態、イベント時の更新 pi+=k1 pi/(k0(1-pi)+k1 pi)（再発イベントでベイズ計算と照合）')
from scipy.linalg import expm
a_, b_, K0, K1 = .7, .4, .3, 2.
Q = np.array([[-a_, a_], [b_, -b_]]); K = np.diag([K0, K1])
ev = [.6, 1.1]; T = 2.
v = np.array([.5, .5]); last = 0
for e in ev: v = v@expm((Q-K)*(e-last))@K; last = e
v = v@expm((Q-K)*(T-last)); exact = v[1]/v.sum()
pi = .5; last = 0; rhs = lambda t, p: a_*(1-p)-b_*p-(K1-K0)*p*(1-p)
for e in ev+[T]:
    pi = solve_ivp(rhs, (last, e), [pi], rtol=1e-11, atol=1e-13).y[0, -1]; last = e
    if e != T: pi = K1*pi/(K0*(1-pi)+K1*pi)
print('   ', exact, pi)
