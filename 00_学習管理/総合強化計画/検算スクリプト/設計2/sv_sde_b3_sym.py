# SV4 拡張案の式の記号計算と決定論的な数値検算
import sympy as sp, numpy as np, mpmath as mp
from scipy.stats import norm
from scipy.integrate import quad, solve_ivp
from scipy.linalg import expm, eigh_tridiagonal
from scipy.special import gammaln, gammainc

def show(name, val): print(f"{name}: {val}", flush=True)

t, x, y, s, a, th, sg, mu, r, c, nu = sp.symbols('t x y s a theta sigma mu r c nu', positive=True)

# G. OU が0で吸収: 固有関数, 準定常分布, 条件づけた過程(Q過程)
L = lambda f, b, s2: b*sp.diff(f, x) + s2/2*sp.diff(f, x, 2)
Ls = lambda p, b, s2: -sp.diff(b*p, x) + sp.diff(s2*p, x, 2)/2
b = -th*x
phi = x; psi = x*sp.exp(-th*x**2/sg**2)
show('G1 L phi + theta phi', sp.simplify(L(phi, b, sg**2) + th*phi))
show('G2 L* psi + theta psi', sp.simplify(Ls(psi, b, sg**2) + th*psi))
bQ = b + sg**2*sp.diff(sp.log(phi), x)
show('G3 Qドリフト', sp.simplify(bQ))
show('G4 L_Q*(phi psi)', sp.simplify(Ls(phi*psi, bQ, sg**2)))
mean = lambda p: sp.simplify(sp.integrate(x*p, (x, 0, sp.oo))/sp.integrate(p, (x, 0, sp.oo)))
show('G5 平均 QSD, Q', (mean(psi), mean(phi*psi)))
# 境界へ向かうドリフトをもつBM: dY=-mu dt+sigma dW, 0で吸収
phi2 = x*sp.exp(mu*x/sg**2)
show('G6 BM固有関数', sp.simplify(L(phi2, -mu, sg**2) + mu**2/(2*sg**2)*phi2))
show('G7 BMのQドリフト', sp.simplify(-mu + sg**2*sp.diff(sp.log(phi2), x)))

# H. フェラー拡散 dX=rX dt+sigma sqrt(X)dW の絶滅
R = sp.symbols('R', real=True, nonzero=True)
g = 2*R*sp.exp(R*t)/(sg**2*(sp.exp(R*t)-1))
F = sp.exp(-x*g)
show('H1 後退方程式', sp.simplify(sp.diff(F, t) - (R*x*sp.diff(F, x) + sg**2*x/2*sp.diff(F, x, 2))))
show('H2 r->0', sp.limit(g, R, 0))
rr = sp.symbols('rho', positive=True)  # r=-rho<0
pq = sp.exp(-2*rr*x/sg**2)
show('H3 QSD L*p+rho p', sp.simplify(-sp.diff(-rr*x*pq, x) + sp.diff(sg**2*x*pq, x, 2)/2 + rr*pq))
S = 1-F.subs(R, -rr)
show('H4 ハザード極限 (rho=0.7,x=2,sigma=1)', sp.N((-sp.diff(sp.log(S), t)).subs({rr: sp.Rational(7, 10), x: 2, sg: 1, t: 15})))

# D. 逆ガウスのハザード比
def ig(t, x0, m):
    f = x0/mp.sqrt(2*mp.pi*t**3)*mp.e**(-(x0-m*t)**2/(2*t))
    S = mp.ncdf((x0-m*t)/mp.sqrt(t)) - mp.e**(2*m*x0)*mp.ncdf((-x0-m*t)/mp.sqrt(t))
    return f/S
mp.mp.dps = 80
for lab, p1, p0 in [('ドリフトだけ', (1, mp.mpf('0.5')), (1, 1)), ('出発点だけ', (mp.mpf('1.5'), 1), (1, 1)), ('両方', (2, mp.mpf('1.5')), (1, 1))]:
    print('D1', lab, [mp.nstr(ig(mp.mpf(q), *p1)/ig(mp.mpf(q), *p0), 5) for q in ('0.001', '0.1', '0.5', '1', '2', '5', '20', '100', '2000')])
show('D1理論 HR(0+)=exp(x0(mu1-mu0))', mp.nstr(mp.e**mp.mpf('-0.5'), 5))

# D2. 二次の消滅率のハザード比の極限は sqrt(r) と r の間
f = lambda z: np.sqrt(1+z)-1
z = np.logspace(-6, 8, 200)
for q in (0.2, 0.5, 2, 5):
    ratio = f(q*z)/f(z); lo, hi = sorted((q, np.sqrt(q)))
    show(f'D2 r={q}', (ratio.min(), ratio.max(), bool(((ratio > lo-1e-7) & (ratio < hi+1e-7)).all())))

# E. 状態に依存する打ち切り（二次の消滅率, リッカチ）
def ric(k, T, m0, g0, thn=1., s2=1., b0=0.):
    return solve_ivp(lambda t, v: [b0-thn*v[0]-k*v[1]*v[0], -2*thn*v[1]+s2-k*v[1]**2, 0], (0, T), [m0, g0, 0], rtol=1e-11, atol=1e-13, dense_output=True)
kT, kC = 1., 3.
A = ric(kT, 30, 1.5, .2); B = ric(kT+kC, 30, 1.5, .2)
hz = lambda sol, t: kT/2*(sol.sol(t)[0]**2+sol.sol(t)[1])
ts = np.linspace(0.01, 30, 3000)
show('E1 粗いハザード<正味のハザード', bool((hz(B, ts) < hz(A, ts)).all()))
for T in (1, 2, 4):
    show(f'E2 t={T} 正味の生存率, KMの極限', (np.exp(-quad(lambda u: hz(A, u), 0, T)[0]), np.exp(-quad(lambda u: hz(B, u), 0, T)[0])))
show('E3 長時間の極限(数値)', (hz(A, 30), hz(B, 30)))
lim = lambda k: .5*(np.sqrt(1+k)-1)
show('E3 長時間の極限(式)', (lim(kT), kT/(kT+kC)*lim(kT+kC)))

# B. 2状態の切替と消滅
q01, q10, k0, k1 = .3, .6, .2, 2.
Q = lambda e: e*np.array([[-q01, q01], [q10, -q10]]); K = np.diag([k0, k1])
pi = np.array([q10, q01])/(q01+q10)
def nuf(e):
    u, v = e*q01, e*q10
    return .5*(k0+k1+u+v-np.sqrt((k0+u-k1-v)**2+4*u*v))
for e in (1e-3, .1, 1, 10, 1000):
    show(f'B1 速さ{e}', (nuf(e), min(np.linalg.eigvals(K-Q(e)).real), 'S(2)', pi@expm((Q(e)-K)*2)@np.ones(2)))
show('B2 平均の率とexp(-2kbar), 切替なしの混合', (pi@[k0, k1], np.exp(-2*pi@[k0, k1]), pi@np.exp(-2*np.array([k0, k1]))))

# C. 時間変更で任意の生存関数を作る
x0 = 1.3
for nm, S in [('ワイブル形状1.7', lambda t: np.exp(-t**1.7)), ('対数ロジスティック', lambda t: 1/(1+t**2)), ('治癒0.3', lambda t: .3+.7*np.exp(-t))]:
    tau = lambda t: (x0/norm.ppf((1+S(t))/2))**2
    tt = np.linspace(.05, 3, 60)
    show('C '+nm, (np.abs(2*norm.cdf(x0/np.sqrt(tau(tt)))-1-S(tt)).max(), bool((np.diff(tau(tt)) > 0).all())))

# I. 衝撃モデル: 率lam, 指数(平均m)の損傷, 閾値c
lam, m, cc = .8, .5, 2.
def Ssh(t):
    n = np.arange(0, 200)
    lp = n*np.log(lam*t)-lam*t-gammaln(n+1) if t > 0 else np.where(n == 0, 0., -np.inf)
    G = np.where(n == 0, 1., gammainc(np.maximum(n, 1), cc/m))
    return (np.exp(lp)*G).sum()
show('I E[T] 数値積分と式(1+c/m)/lam, 流体近似', (quad(Ssh, 0, 200, limit=500)[0], (1+cc/m)/lam, cc/(lam*m)))

# F. 点過程の観測のフィルタ: ガンマ・フレイルティ
al, be = sp.symbols('alpha beta', positive=True); n = sp.symbols('n', nonnegative=True)
p = (be+t)**(al+n)*x**(al+n-1)*sp.exp(-(be+t)*x)/sp.gamma(al+n)
kb = (al+n)/(be+t)
show('F1 事象間の方程式', sp.simplify((sp.diff(p, t) + (x-kb)*p)/p))
show('F2 事象での更新', sp.simplify(sp.gammasimp(x*p/kb/p.subs(n, n+1))))

# M. カプラン・マイヤーの極限過程 Z=-S U の共分散が線形SDEと一致（打ち切りなしはブラウン橋）
show('M ブラウン橋: dZ=-Z/(1-u)du+dW の分散方程式', sp.simplify(sp.diff(s*(1-s), s) + 2*s*(1-s)/(1-s) - 1))

# L. 境界内平均生存時間の方程式 d_tau v = Lv+1（逆ガウス）
def SIG(t, z, m=1.): return norm.cdf((z-m*t)/np.sqrt(t))-np.exp(2*m*z)*norm.cdf((-z-m*t)/np.sqrt(t))
v = lambda T, z: quad(lambda u: SIG(u, z), 0, T, epsabs=1e-13, epsrel=1e-13)[0]
h = 1e-2; T, z0 = 1.5, .8
res = (v(T+h, z0)-v(T-h, z0))/(2*h) - (-(v(T, z0+h)-v(T, z0-h))/(2*h) + .5*(v(T, z0+h)-2*v(T, z0)+v(T, z0-h))/h**2) - 1
show('L 残差 O(h^2)', res)
# 平均余命 m' = lambda m -1
lamf = sp.Function('lam')(t); Sf = sp.exp(-sp.Integral(lamf, t));
show('K 群逐次: 片側2.5%の連続監視の定数', norm.ppf(1-.0125))
# N. ジャンプ版の尤度比: 率lam->r*lam の指数寿命, 時刻c打ち切りで E[Z]=1
lm = sp.symbols('lambda', positive=True)
show('N E[Z]', sp.simplify(sp.integrate(r*sp.exp(-(r-1)*lm*t)*lm*sp.exp(-lm*t), (t, 0, c)) + sp.exp(-(r-1)*lm*c)*sp.exp(-lm*c)))
# CIR 型（速さth, 水準m, 係数sg）で k=x
mm = sp.symbols('m', positive=True); G = sp.sqrt(th**2+2*sg**2)
Bf = 2*(sp.exp(G*t)-1)/((G+th)*(sp.exp(G*t)-1)+2*G)
show('CIR B', sp.simplify(sp.diff(Bf, t) - (1-th*Bf-sg**2/2*Bf**2)))
Cf = -2*th*mm/sg**2*sp.log(2*G*sp.exp((th+G)*t/2)/((G+th)*(sp.exp(G*t)-1)+2*G))
show('CIR C', sp.simplify(sp.diff(Cf, t) - th*mm*Bf))
