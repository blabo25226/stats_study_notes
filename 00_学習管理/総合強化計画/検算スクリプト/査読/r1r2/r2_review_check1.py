# 査読用: 設計書R2の式と数値の検算（確定的計算が中心）
import numpy as np, sympy as sp, mpmath as mp
from scipy import stats
from scipy.optimize import minimize_scalar, brentq
from scipy.integrate import quad
def h(s): print("\n##", s)

h("共通の台がないとき p_i/p_0 は十分統計量にならない（P0=(1,0,0), P1=(0,1/3,2/3), P2=(0,2/3,1/3)）")
P = np.array([[1, 0, 0], [0, 1/3, 2/3], [0, 2/3, 1/3]])
lam = P.mean(0)
with np.errstate(divide='ignore', invalid='ignore'):
    print("p_i/p_0:", (P[1:]/P[0]).T.tolist(), " 点2と点3の値が同じ")
    print("p_i/lam:", (P/lam).T.round(4).tolist())
print("{2,3}で条件付けた点2の確率:", [P[i, 1]/(P[i, 1]+P[i, 2]) for i in (1, 2)], "-> thetaに依存")

h("Hauck-Donner")
for k in (85, 92, 99):
    p = k/100; b = np.log(p/(1-p)); print(k, round(b*b*100*p*(1-p), 2), round(2*(k*np.log(2*p)+(100-k)*np.log(2*(1-p))), 2))
print(200*np.log(2))

h("Lehmannの例"); al = .1
for C in (al/(2-al)+.005, .08, .099):
    H0 = {2: al/2, -2: al/2, 1: .5-al, -1: .5-al, 0: al}
    for p in (0., .3, .5):
        H1 = {2: (1-p)*C, -2: p*C, **{j: H0[j]*(1-C)/(1-al) for j in (1, -1, 0)}}
        assert abs(sum(H1.values())-1) < 1e-12
    print(C, "sup比(±2)", 2*C/al, "他", (1-C)/(1-al), "power LRT", C, "power {0}", al*(1-C)/(1-al))

h("U(0,theta) 両側UMP: 検出力=NP上界")
n, a = 4, .05
for r in (.3, .6, .9, 1.1, 1.5, 3.):  # theta/theta0
    pw = max(0, 1-(1/r)**n if r > 1 else 0)+min(1., a*(1/r)**n)
    ub = 1-(1-a)*(1/r)**n if r > 1 else min(1., a*r**-n); print(r, pw, ub)

h("定数: C71,C78,ARE,Huber,CR,境界,KL規約,AIC")
print(1-.25*(1+2*np.log(2)), (.7/.3)/(.3/.7), 12*quad(lambda x: stats.norm.pdf(x)**2, -10, 10)[0]**2, 12*.2*(quad(lambda x: (.75*(1-x*x))**2, -1, 1)[0])**2)
k = 1.345; eff = (stats.norm.cdf(k)-stats.norm.cdf(-k))**2/(quad(lambda x: x*x*stats.norm.pdf(x), -k, k)[0]+2*k*k*stats.norm.sf(k))
q = 2*stats.norm.pdf(k)/k-2*stats.norm.cdf(-k); print("eff", eff, "eps", q/(1+q))
o = minimize_scalar(lambda u: -u*u/np.expm1(u), bounds=(.1, 5), method='bounded'); print("CRob", o.x, -o.fun)
print("chi2bar 5%", stats.chi2.isf(.1, 1), 1.6448536**2, "AIC", stats.chi2.sf(2, 1))
for r in (.5, 0, -.5): print("w2", np.arccos(r)/(2*np.pi))

h("Bhattacharyya mu^2 と分散（記号）")
mu, n_ = sp.symbols('mu n', positive=True)
Z = sp.symbols('Z'); E = lambda f: sp.simplify(sp.integrate(sp.expand(f)*sp.exp(-Z**2/2)/sp.sqrt(2*sp.pi), (Z, -sp.oo, sp.oo)))
Xb = mu+Z/sp.sqrt(n_); print(sp.simplify(E(Xb**4)-E(Xb**2)**2))
S1 = sp.sqrt(n_)*Z; S2 = n_*Z**2-n_; V = sp.Matrix([[E(S1*S1), E(S1*S2)], [E(S1*S2), E(S2*S2)]]); g = sp.Matrix([2*mu, 2]); print(sp.simplify((g.T*V.inv()*g)[0]))

h("steepでない例"); print(mp.quad(lambda x: x*(1+x)**-3, [0, 1, mp.inf])/mp.quad(lambda x: (1+x)**-3, [0, 1, mp.inf]))
h("C34"); th = sp.symbols('theta', positive=True); j = sp.symbols('j', integer=True, nonnegative=True)
for tv in (.2, .7): print(sum((1-tv)**2*tv**i for i in range(400))+tv, -tv+sum(i*(1-tv)**2*tv**i for i in range(400)))
h("N(theta,theta^2)"); print(sp.simplify(n_/(n_+1)*(th**2+th**2/n_)-th**2))
h("二項ミニマックス"); n = 10
for p in (.1, .5, .8):
    x = np.arange(n+1); print(np.sum(stats.binom.pmf(x, n, p)*((x+np.sqrt(n)/2)/(n+np.sqrt(n))-p)**2), 1/(4*(1+np.sqrt(n))**2))
h("S^2 vs 1/(n+1)"); n = 6; v = 2*(n-1)
for c in (n-1, n, n+1): print(c, v/c**2+((n-1)/c-1)**2)
h("James-Stein p=5, theta非0: 数値積分でE||X||^-2")
for p, l2 in ((5, 0), (5, 4), (3, 2)):
    E1 = quad(lambda u: stats.ncx2.pdf(u, p, l2)/u if l2 else stats.chi2.pdf(u, p)/u, 0, np.inf, limit=300)[0]; print(p, l2, p-(p-2)**2*E1)
h("C14, C13, C05")
print("C13 E|X| 発散: int_e^M P =", [np.e*np.log(np.log(M)) for M in (1e3, 1e30, 1e300)])
h("C15 対数正規");
for kk in range(4): print(kk, mp.quad(lambda w: mp.exp(kk*w-w*w/2)*mp.sin(2*mp.pi*w)/mp.sqrt(2*mp.pi), mp.linspace(-12, 16, 57)))
h("C19 E[1/|B_t|^2] 有界（|x0|=1）")
for T in (.01, .1, .5, 1, 5, 50): print(T, quad(lambda u: stats.ncx2.pdf(u, 3, 1/T)/(u*T), 0, 1/T*4+60, limit=500, points=[1/T])[0] if T>=.1 else None)
h("Hodges 最大リスク")
for n in (1e2, 1e4, 1e6):
    s = n**-.5; tt = .9*n**-.25; c = n**-.25
    kp = quad(lambda x: (x-tt)**2*stats.norm.pdf(x, tt, s), c, c+20*s)[0]+quad(lambda x: (x-tt)**2*stats.norm.pdf(x, tt, s), -c-20*s, -c)[0]
    print(n, n*(kp+tt**2*(stats.norm.cdf((c-tt)/s)-stats.norm.cdf((-c-tt)/s))))
h("二重ロバストの偏り（離散例）")
px = np.array([.3, .7]); e = np.array([.4, .8]); m1 = np.array([1., 3.]); eh = np.array([.5, .6]); mh = np.array([1.5, 2.])
print(np.sum(px*(mh+e*(m1-mh)/eh))-np.sum(px*m1), np.sum(px*(e-eh)*(m1-mh)/eh))
h("Wilks: p/n=0.9 でも既知分散の正規平均は厳密にchi2_p"); rng = np.random.default_rng(20261223)
p_, n = 90, 100; Xb_ = rng.standard_normal((20000, p_))/np.sqrt(n); st = n*(Xb_**2).sum(1); print((st > stats.chi2.isf(.05, p_)).mean())
