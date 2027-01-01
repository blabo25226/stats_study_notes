"""R5 の検算（RDD は r35_e）。"""
import numpy as np, sympy as sp
from scipy import stats, linalg
rng = np.random.default_rng(4242); N = stats.norm; z = N.ppf(.975)
print("== OU 区間平均の rho1"); a = sp.symbols("a", positive=True)
r = (1-sp.exp(-a))**2/(2*(a-1+sp.exp(-a))); print(sp.series(r, a, 0, 3))
u, v = sp.symbols("u v", positive=True)
c1 = sp.integrate(sp.integrate(sp.exp(-(v+a-u)), (u, 0, a)), (v, 0, a)); c0 = 2*sp.integrate(sp.integrate(sp.exp(-(u-v)), (v, 0, u)), (u, 0, a))
print("rho1 diff", sp.simplify(c1/c0-r), "theta比 a=.01,.1,1:", [float((-sp.log(r)/a).subs(a, q)) for q in (.01, .1, 1)])
print("lag2/lag1=e^-a(ARMA(1,1)):", sp.simplify(sp.integrate(sp.integrate(sp.exp(-(v+2*a-u)), (u, 0, a)), (v, 0, a))/c1-sp.exp(-a)))
print("== OU の AR 推定 SE", np.sqrt((np.exp(.4)-1)/(2000*.01)), "log.8187", np.log(.8187)/-.1)
n, R = 2000, 2000; ph = np.exp(-.2); X = np.empty((R, n+1)); X[:, 0] = rng.normal(0, np.sqrt(.5), R); e = rng.normal(0, np.sqrt(.5*(1-ph**2)), (R, n))
for t in range(n): X[:, t+1] = ph*X[:, t]+e[:, t]
th = -np.log((X[:, 1:]*X[:, :-1]).sum(1)/(X[:, :-1]**2).sum(1))/.1; print("sd", th.std(), "mean", th.mean())
print("== 計数"); lam, pi, y = sp.symbols("lambda pi y", positive=True)
ey, ey2 = (1-pi)*lam, (1-pi)*(lam+lam**2); print("ZIP var", sp.simplify(ey2-ey**2-(1-pi)*lam*(1+pi*lam)), "NB0", (1+.5/.2)**-.2, np.exp(-.5))
print("== Cpk 近似区間の被覆率 (真値 4/3, nu=n-1 と .605(n-1))")
for n in (25, 50, 100):
    R = 60000; x = rng.standard_normal((R, n)); m = x.mean(1); s = np.abs(np.diff(x, axis=1)).mean(1)*np.sqrt(np.pi)/2; c = np.minimum(5-m, m+4)/(3*s)
    print(n, [round(float((abs(c-4/3) <= z*np.sqrt(1/(9*n)+c*c/(2*nu))).mean()), 4) for nu in (n-1, .605*(n-1))], "有効自由度/(n-1)", round(float(s.mean()**2/(2*s.var())/(n-1)), 4))
# 平均移動範囲の漸近効率: Var = 2 項 (分散 + 2*隣接共分散)
xx = rng.normal(size=(4000000, 3)); d = abs(np.diff(xx, axis=1)); va = d[:, 0].var()+2*np.cov(d.T)[0, 1]; mu = 2/np.sqrt(np.pi); print("効率", 1/(2*va/mu**2))
print("== 許容区間 n", next(n for n in range(2, 99) if 1-n*.9**(n-1)+(n-1)*.9**n >= .95))
print("== HK", stats.chi2.cdf(4*(z/stats.t.ppf(.975, 4))**2, 4))
print("== 変分", [(1/np.linalg.inv(S)[0, 0], S[0, 0]) for S in [np.array([[1, .8], [.8, 1]])]])
print("== コヒーレンス K=8"); A, B = (rng.normal(size=(400000, 8))+1j*rng.normal(size=(400000, 8)) for _ in range(2))
print((abs((A*B.conj()).sum(1))**2/((abs(A)**2).sum(1)*(abs(B)**2).sum(1))).mean())
print("== conformal", int(np.ceil(51*.9)), 46/51)
print("== 上位5/40: 正規順序統計量の求積")
g = np.linspace(-8, 8, 200001); F, f = N.cdf(g), N.pdf(g); m5 = np.mean([np.trapz(g*stats.beta.pdf(F, 40-j, j+1)*f, g) for j in range(5)]); print(m5*np.sqrt(.5), m5*np.sqrt(.5)/2)
print("== 2個の最大値", np.trapz(g*2*F*f, g), 1/np.sqrt(np.pi))
print("== クラス重み: 母集団 KL 最小化"); x, w = np.polynomial.hermite_e.hermegauss(100); w = w/w.sum(); p = 1/(1+np.exp(2.5-x)); P = (w*p).sum(); W = (1-P)/P; b = np.zeros(2); D = np.c_[np.ones(100), x]
for _ in range(50):
    q = 1/(1+np.exp(-D@b)); b += np.linalg.solve(D.T@(D*(w*(W*p+1-p)*q*(1-q))[:, None]), D.T@(w*(W*p*(1-q)-(1-p)*q)))
print("prev", P, "coef", b, "theory", -2.5+np.log(W))
print("== Phi31"); Bm = np.array([[1, 0, 0], [-1, 1, 0], [0, -1, 1.]]); print(linalg.expm(-.1*Bm)[2, 0], .5*.01)
print("== 精度行列と B"); Bm = np.array([[1, 0, 0], [-1, 1, 0], [0, -1, 1.]]); S = linalg.solve_continuous_lyapunov(Bm, 2*np.eye(3)); print(np.linalg.inv(S).round(3)); Bs = np.array([[2, -1, 0], [-1, 2, -1], [0, -1, 2.]]); print("対称", abs(np.linalg.inv(linalg.solve_continuous_lyapunov(Bs, 2*.7*np.eye(3)))-Bs/.7).max())
print("== 球面性 epsilon: 正規直交対比 / 正規化していない直交対比")
Sg = np.eye(3)*2+1.; H = np.array([[1, -1, 0], [1, 1, -2.]]); Ho = H/np.linalg.norm(H, axis=1)[:, None]
for C in (Ho, H): T = C@Sg@C.T; print(np.trace(T)**2/(2*np.trace(T@T)))
print("== Firth スコア = d/db{l + .5 log|I|}"); Xd = np.c_[np.ones(8), rng.normal(size=8)]; yy = rng.integers(0, 2, 8); b = np.array([.3, -.4])
def pl(b): p = 1/(1+np.exp(-Xd@b)); return (yy*np.log(p)+(1-yy)*np.log(1-p)).sum()+.5*np.linalg.slogdet(Xd.T@(Xd*(p*(1-p))[:, None]))[1]
p = 1/(1+np.exp(-Xd@b)); Wd = p*(1-p); h = Wd*np.einsum("ij,jk,ik->i", Xd, np.linalg.inv(Xd.T@(Xd*Wd[:, None])), Xd)
print([(pl(b+1e-6*q)-pl(b-1e-6*q))/2e-6 for q in np.eye(2)], Xd.T@(yy-p+h*(.5-p)))
print("== Mann-Kendall 分散 n=5 全列挙"); from itertools import permutations; S5 = [sum(np.sign(q[j]-q[i]) for i in range(5) for j in range(i+1, 5)) for q in permutations(range(5))]; print(np.var(S5), 5*4*15/18)
print("== Huber 1.345 効率"); k = 1.345; Ep = 2*N.cdf(k)-1; V2 = Ep-2*k*N.pdf(k)+2*k*k*N.sf(k); print(Ep**2/V2)
print("== T2 -> F"); Q = [];
for _ in range(20000):
    a1, a2 = rng.normal(size=(7, 3)), rng.normal(size=(9, 3)); d = a1.mean(0)-a2.mean(0); S = (6*np.cov(a1.T)+8*np.cov(a2.T))/14; Q.append(63/16*d@np.linalg.solve(S, d)*(16-3-1)/(3*14))
print(stats.kstest(Q, stats.f(3, 12).cdf).pvalue)
