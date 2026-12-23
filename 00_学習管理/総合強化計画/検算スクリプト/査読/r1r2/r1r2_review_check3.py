# 査読用: 修正の根拠になる反例の、別方法での確認
import numpy as np, mpmath as mp
from fractions import Fraction
from scipy.linalg import expm
from scipy.integrate import solve_ivp
from scipy import stats
def h(s): print("\n##", s)
rng = np.random.default_rng(20261224)

h("最終値定理: f(t)=sin(e^t)。F(s)=int_1^inf u^{-s-1} sin u du は整関数、sF(s)->0 だが f は極限なし")
# 部分積分で収束を速めた表示: F(s)=cos1-(s+1)*int u^{-s-2}cos u du
F = lambda s: mp.im(mp.gammainc(-s, -1j)*mp.expjpi(-mp.mpf(s)/2)*1) if False else mp.quadosc(lambda u: u**(-s-1)*mp.sin(u), [1, mp.inf], omega=1)
for s in (.5, .1, .01, .001): print(s, mp.nstr(F(mp.mpf(s)), 8), mp.nstr(s*F(mp.mpf(s)), 8))
print("pi/2-Si(1) =", mp.nstr(mp.pi/2-mp.si(1), 8), " 解析接続の確認 F(-0.5) =", mp.nstr(mp.quadosc(lambda u: u**(-.5)*mp.sin(u), [1, mp.inf], omega=1), 8))

h("遅延方程式 x'=-a x(t-1), 履歴1: 直接シミュレーション（符号変化と振幅）")
def dde(a, T=60, N=1000):
    dt = 1/N; x = np.ones(N*(T+1)+1)
    for i in range(N, N*(T+1)):  # Heun（遅延項は既知）
        x[i+1] = x[i]-a*dt*(x[i-N]+x[i-N+1])/2
    return x[N:]
for a in (.3, 1., 1.5, 1.65):
    x = dde(a); sc = np.sum(np.diff(np.sign(x[x != 0])) != 0); print(a, "符号変化", sc, "max|x| 前半/後半", abs(x[20000:30000]).max(), abs(x[50000:]).max())

h("x'=A(t)x: A(t)=A(t<1),E(t>1)。[A,E]!=0 でも解=exp(int A)")
z = complex(mp.findroot(lambda z: (mp.exp(z)-1)/z-1, mp.mpc(2, 7.4)))
A = np.diag([z, 0]); E = np.array([[0, 1], [0, 0]], complex)
s1 = solve_ivp(lambda t, y: (A@y.reshape(2, 2)).ravel(), [0, 1], np.eye(2, dtype=complex).ravel(), rtol=1e-11, atol=1e-13).y[:, -1]
s2 = solve_ivp(lambda t, y: (E@y.reshape(2, 2)).ravel(), [1, 2.5], s1, rtol=1e-11, atol=1e-13).y[:, -1].reshape(2, 2)
print(abs(s2-expm(A+1.5*E)).max(), "ノルム", abs(s2).max())

h("Wilks: DQMでも、零集合で密度の版を変えるとLRTの極限がずれる")
# p_theta(x)=phi(x-theta)*e^{1{x-theta in Q}}: 各thetaで零集合だけの変更なのでDQM・I・真の分布は不変
n, R = 50, 20000; T0 = np.empty(R); T1 = np.empty(R)
for r in range(R):
    x = rng.standard_normal(n); xb = x.mean(); q = float(Fraction(x[0]-xb).limit_denominator(10**6)); th = x[0]-q
    ll = lambda t: -.5*np.sum((x-t)**2)
    T0[r] = 2*(ll(xb)-ll(0)); T1[r] = 2*(ll(th)+1-ll(0))   # x1-th は有理数なので+1
c = stats.chi2.isf(.05, 1); print("通常", (T0 > c).mean(), " 変更後", (T1 > c).mean(), " 理論 P(chi2>c-2)=", stats.chi2.sf(c-2, 1), " sqrt(n)|th-xb|の最大はO(1e-6)")

h("境界: N(theta,1), theta>=0, theta0=0 は Lipschitz+DQM+一致だが線形化は不成立")
Z = rng.standard_normal(200000); print("P(thetahat=0) =", (np.maximum(Z, 0) == 0).mean())

h("OU の kappa=0: T*kappahat の分布と正規性の破れ / kappa=1: 分散2kappa")
def khat(k, T, dt, R):
    x = np.zeros(R) if k <= 0 else rng.standard_normal(R)/np.sqrt(2*k); a = np.exp(-k*dt); s = np.sqrt((1-a*a)/(2*k)) if k else np.sqrt(dt)
    N1 = np.zeros(R); D1 = np.zeros(R)
    for _ in range(int(T/dt)):
        y = a*x+s*rng.standard_normal(R); N1 += x*(y-x); D1 += x*x*dt; x = y
    return -N1/D1
a0 = 20*khat(0, 20, .01, 20000); b0 = np.sort(a0); print("kappa=0: mean, 5/50/95%", a0.mean(), np.percentile(a0, [5, 50, 95]), "（DF分布: -1.95%点の対応 8.1, 0.85, -1.28）")
a1 = khat(1, 200, .01, 4000); print("kappa=1: T Var", 200*a1.var(), "理論 2")

h("Chernoff-Lehmann: 正規, k=5階級, 生データMLE(mu,sigma)")
n, R, edges = 400, 20000, stats.norm.ppf([.2, .4, .6, .8]); X = rng.standard_normal((R, n)); m = X.mean(1); s = X.std(1)
cnt = np.stack([(X <= e).sum(1) for e in edges], 1); O = np.diff(np.concatenate([np.zeros((R, 1)), cnt, np.full((R, 1), n)], 1), axis=1)
Pn = np.diff(np.concatenate([np.zeros((R, 1)), stats.norm.cdf((edges-m[:, None])/s[:, None]), np.ones((R, 1))], 1), axis=1)
Q = ((O-n*Pn)**2/(n*Pn)).sum(1); print("平均", Q.mean(), "（k-1-s=2 と k-1=4 の間）", "棄却率 chi2_2:", (Q > stats.chi2.isf(.05, 2)).mean(), " chi2_4:", (Q > stats.chi2.isf(.05, 4)).mean())
h("母数推定KSに通常の表");
U = np.sort(stats.norm.cdf((X[:, :100]-X[:, :100].mean(1, keepdims=True))/X[:, :100].std(1, ddof=1, keepdims=True)), 1); i = np.arange(1, 101)
K = np.maximum((i/100-U).max(1), (U-(i-1)/100).max(1)); print("棄却率（名目5%）", (K > stats.kstwo.isf(.05, 100)).mean())
h("BH 独立のFDR"); m_, m0, q = 20, 12, .2; R = 100000
p = np.concatenate([rng.random((R, m0)), stats.norm.sf(rng.standard_normal((R, m_-m0))+2)], 1); o = np.argsort(p, 1); ps = np.take_along_axis(p, o, 1)
kk = np.where(ps <= q*np.arange(1, m_+1)/m_, np.arange(1, m_+1), 0).max(1); V = ((o < m0) & (np.arange(m_) < kk[:, None])).sum(1); print((V/np.maximum(kk, 1)).mean(), m0/m_*q)
