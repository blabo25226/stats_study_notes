"""R3 の決定論的な検算（求積・記号計算・全列挙）。シミュレーションは r35_b, r35_c。"""
import numpy as np, sympy as sp
from scipy import stats, integrate, optimize, linalg
N = stats.norm; expit = lambda x: 1/(1+np.exp(-x)); logit = lambda p: np.log(p/(1-p))
rng = np.random.default_rng(1)
def E(f, lo=-12, hi=12): return integrate.quad(lambda z: f(z)*N.pdf(z), lo, hi, limit=400)[0]

print("== 減衰")
c2 = 256*3/(225*np.pi**2); print("c2", c2)
for s in (1, 2, 3):
    m = [E(lambda z: expit(a+s*z)) for a in (-1, 0)]
    print(s, round(logit(m[1])-logit(m[0]), 4), round(1/np.sqrt(1+c2*s*s), 4))
print("probit", E(lambda z: N.cdf(.7+1.5*z)), N.cdf(.7/np.sqrt(1+1.5**2)))

print("== 非collapsibility")
o = [expit(-1.5), expit(1.5), .5, expit(3)]; q0, q1 = (o[0]+o[1])/2, (o[2]+o[3])/2
print(np.round(o, 4), "marginal OR", q1/(1-q1)/(q0/(1-q0)), np.exp(1.5))

print("== 欠測 b, c を求積で (y1~N(0,1), y2=.5g+.6y1+.8e)")
x, w = np.polynomial.hermite_e.hermegauss(80); w = w/w.sum()
Y1, EE = np.meshgrid(x, x, indexing="ij"); W = np.outer(w, w)
def moments(g, obs):
    y2 = .5*g+.6*Y1+.8*EE; p = obs(Y1, y2)*W; P = p.sum()
    return P, (p*Y1).sum(), (p*y2).sum(), (p*Y1**2).sum(), (p*Y1*y2).sum()
def est(o0, o1):
    M = [moments(0, o0), moments(1, o1)]
    cc = M[1][2]/M[1][0]-M[0][2]/M[0][0]
    sxx = sum(m[3]-m[1]**2/m[0] for m in M); sxy = sum(m[4]-m[1]*m[2]/m[0] for m in M)
    b = sxy/sxx; return round(cc, 4), round(cc-b*(M[1][1]/M[1][0]-M[0][1]/M[0][0]), 4)
print("a expit(1 +- y1)", est(lambda a, b: expit(1+a), lambda a, b: expit(1-a)))
print("b", est(lambda a, b: expit(.5+b), lambda a, b: expit(.5+b)))
print("c", est(lambda a, b: expit(.5+a), lambda a, b: expit(.5+b)))

print("== 効率限界")
bd = 2+E(lambda z: 1)*np.exp(-.25+.245)/np.sqrt(.6)+np.exp(.25+.245)/np.sqrt(1.4)
f = lambda a, b: (2+np.exp(-(.25+.7*a-.2*b*b))+np.exp(.25+.7*a-.2*b*b))
X_,W_=np.polynomial.hermite_e.hermegauss(150); W_=W_/W_.sum(); num=(np.outer(W_,W_)*f(X_[:,None],X_[None])).sum()
print("bound", bd, num, "sd", np.sqrt(num/1000))

print("== 剰余項（離散・厳密）")
px = np.array([.2, .5, .3]); e, eb, mu, mb = (rng.uniform(.1, .9, 3) for _ in range(4))
print((px*(e/eb*(mu-mb)+mb)).sum()-(px*mu).sum(), (px*(1-e/eb)*(mb-mu)).sum())
print("== ATT の影響関数: 摂動の数値微分 vs E[phi S]（離散 X, 2値 Y）")
def psi_att(P):  # P[x,a,y]
    pa1 = P[:, 1].sum(); m = P[:, :, 1]/P.sum(2); return (P[:, 1].sum(1)*(m[:, 1]-m[:, 0])).sum()/pa1
def psi_ate(P): m = P[:, :, 1]/P.sum(2); return (P.sum((1, 2))*(m[:, 1]-m[:, 0])).sum()
P = rng.dirichlet(np.ones(12)*3).reshape(3, 2, 2); S = rng.normal(size=P.shape); S -= (P*S).sum()
p = P[:, 1].sum(); ex = P[:, 1].sum(1)/P.sum((1, 2)); m = P[:, :, 1]/P.sum(2)
phi = np.zeros_like(P); ph2 = np.zeros_like(P)
for i in range(3):
    for a in (0, 1):
        for y in (0, 1):
            phi[i, a, y] = a/p*(y-m[i, 0]-psi_att(P))-(1-a)/p*ex[i]/(1-ex[i])*(y-m[i, 0])
            ph2[i, a, y] = a/ex[i]*(y-m[i, 1])-(1-a)/(1-ex[i])*(y-m[i, 0])+m[i, 1]-m[i, 0]-psi_ate(P)
h = 1e-5
for nm, F, g in (("ATT", psi_att, phi), ("ATE", psi_ate, ph2)):
    print(nm, (F(P*(1+h*S))-F(P*(1-h*S)))/(2*h), (P*g*S).sum())

print("== 群逐次: 多変量正規の独立計算")
def cross(cs, K=5, ng=801):
    t = np.arange(1, K+1)/K; gl, gw = np.polynomial.legendre.leggauss(200)
    b = [c*np.sqrt(s) for c, s in zip(cs, t)]; x = b[0]*gl; f = N.pdf(x, 0, np.sqrt(t[0]))*b[0]*gw
    for k in range(1, K):
        y = b[k]*gl; f = (N.pdf(y[:, None]-x[None], 0, np.sqrt(1/K))@f)*b[k]*gw; x = y
    return 1-f.sum()
t = np.arange(1, 6)/5
print("1.96x5", cross([N.ppf(.975)]*5), "Pocock", optimize.brentq(lambda c: cross([c]*5)-.05, 2, 3),
      "OBF", optimize.brentq(lambda c: cross(c/np.sqrt(t))-.05, 1.9, 2.5))
print("== 症例数再設定の最悪値: 条件つき過誤を r について数値最大化して積分")
for a in (.025, .05):
    z = N.ppf(1-a); r = np.logspace(-8, 8, 4001)
    ce = lambda u: N.sf(((z*np.sqrt(1+r)-u)/np.sqrt(r)).min())
    u = np.linspace(-8, 8, 8001); v = np.trapz([ce(s) for s in u]*N.pdf(u), u)
    print(a, v, a+np.exp(-z*z/2)/4)

print("== 条件つき検出力, IOU, 区間平均, 測定誤差")
al, ta, S0, T = 1.3, .8, .7, 1.9
gl, gw = np.polynomial.legendre.leggauss(60)
def sq(a, b, c, d, f): x = (b-a)/2*gl+(a+b)/2; y = (d-c)/2*gl+(c+d)/2; return (b-a)*(d-c)/4*(gw[:, None]*gw[None]*f(x[:, None], y[None])).sum()
tri = 2*sum(sq(0, 1, 0, 1, lambda p, r: S0*S0*p*np.exp(-al*S0*p*(1-r))) for _ in [0])   # (u,v)=(S0 p, S0 p r)
cv = ta**2/(2*al)*(tri+sq(0, S0, S0, T, lambda x, y: np.exp(-al*(y-x))))
print("IOU", cv, ta**2/(2*al**3)*(2*al*S0+np.exp(-al*S0)+np.exp(-al*T)-1-np.exp(-al*(T-S0))))
n = 1500; k = 3; w_ = np.zeros((3, 3*n))  # Brown運動の増分で区間平均を表す
B = np.tril(np.ones((3*n, 3*n), dtype=np.float32))
A = np.stack([B[i*n:(i+1)*n].mean(0) for i in range(3)]); D = np.diff(A, axis=0); print("2/3,1/6:", D@D.T/n)

print("== REML / Henderson / Mundlak 代数")
n_, pX, q = 12, 3, 4; X = rng.normal(size=(n_, pX)); Z = rng.normal(size=(n_, q)); G = np.cov(rng.normal(size=(q, 9))); R = np.diag(rng.uniform(.5, 2, n_)); y = rng.normal(size=n_)
V = Z@G@Z.T+R; Vi = np.linalg.inv(V); Ri = np.linalg.inv(R); bg = np.linalg.solve(X.T@Vi@X, X.T@Vi@y); gam = G@Z.T@Vi@(y-X@bg)
C = np.block([[X.T@Ri@X, X.T@Ri@Z], [Z.T@Ri@X, Z.T@Ri@Z+np.linalg.inv(G)]]); sol = np.linalg.solve(C, np.r_[X.T@Ri@y, Z.T@Ri@y]); print("Henderson", abs(sol-np.r_[bg, gam]).max())
Lb = np.linalg.solve(X.T@Vi@X, X.T@Vi); Lg = G@Z.T@Vi@(np.eye(n_)-X@Lb)
top = Lb@V@Lb.T; gg = Lg@V@Lg.T-Lg@Z@G-(Lg@Z@G).T+G; bgc = Lb@V@Lg.T-Lb@Z@G
print("cov(bhat, ghat-g) = C^-1", abs(np.block([[top, bgc], [bgc.T, gg]])-np.linalg.inv(C)).max())
A0 = linalg.null_space(X.T)
def lr(V): Vi = np.linalg.inv(V); b = np.linalg.solve(X.T@Vi@X, X.T@Vi@y); r = y-X@b; return -.5*(np.linalg.slogdet(V)[1]+np.linalg.slogdet(X.T@Vi@X)[1]+r@Vi@r)
def lc(V): M = A0.T@V@A0; return -.5*(np.linalg.slogdet(M)[1]+(A0.T@y)@np.linalg.solve(M, A0.T@y))
print("REML const diff", (lr(V)-lc(V))-(lr(2*V+R)-lc(2*V+R)))

print("== 閾値, E値, グラフィカル法=Holm")
RR = 2.3; a = RR+np.sqrt(RR*(RR-1)); print("E-value", a*a/(2*a-1), RR)
def graph(p, al=.05):
    m = len(p); w = np.ones(m)/m; g = (np.ones((m, m))-np.eye(m))/(m-1); act = set(range(m)); rej = set()
    while True:
        j = next((j for j in act if p[j] <= w[j]*al), None)
        if j is None: return rej
        act.discard(j); rej.add(j); w2 = w+w[j]*g[j]; g2 = np.zeros_like(g)
        for l in act:
            for q_ in act:
                if l != q_ and g[l, j]*g[j, l] < 1-1e-12: g2[l, q_] = (g[l, q_]+g[l, j]*g[j, q_])/(1-g[l, j]*g[j, l])
        w, g = w2, g2
def holm(p, al=.05):
    r = set()
    for i, j in enumerate(np.argsort(p)):
        if p[j] > al/(len(p)-i): break
        r.add(int(j))
    return r
print("Holm一致", all(graph(p) == holm(p) for p in rng.uniform(0, .06, (2000, 4))))
print("== 2方向固定効果: 効果がすべて正で係数が負になる例（早期 t=2, 後期 t=3, 効果 1 と 4）")
Y = np.array([[0, 1, 4.], [0, 0, 1.]]); Dm = np.array([[0, 1, 1.], [0, 0, 1.]])
dt = Dm-Dm.mean(1, keepdims=True)-Dm.mean(0)+Dm.mean(); print("TWFE", (dt*Y).sum()/(dt*Dm).sum(), "weights", (dt*Dm/(dt*Dm).sum()).round(3))
print("== wGEE: 重みの位置。E[推定関数] を全列挙 (2時点, MAR 脱落)")
Vinv = np.linalg.inv(np.array([[1, .6], [.6, 1]])); g1 = g2_ = np.zeros(2)
g1 = np.zeros(2); g2_ = np.zeros(2)
for y1 in (0, 1):
    for y2 in (0, 1):
        pj = .5*(.8 if y1 == y2 else .2); lam = .9 if y1 else .4; r = np.array([y1-.5, y2-.5])
        for R2, pr in ((1, lam), (0, 1-lam)):
            wt = np.array([1, R2/lam]); g1 += pj*pr*(Vinv@(wt*r)); sq = np.sqrt(wt); g2_ += pj*pr*(sq*(Vinv@(sq*r)))
print("V^-1 W r:", g1.round(12), " W^.5 V^-1 W^.5 r:", g2_.round(4))
