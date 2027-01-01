"""既存教材監査 A10（統計数理 模試 第1回・第2回）の検算。

問題文の確率モデルだけから計算し、模範解答の最終式と比べる。
作問側の verify_math.py は使わない。乱数の種は固定。
"""
import itertools
import math
from fractions import Fraction as Fr

import numpy as np
from scipy import integrate, optimize, stats

rng = np.random.default_rng(20261224)
bad = 0


def ck(name, got, want, tol=1e-8):
    global bad
    ok = abs(got - want) <= tol
    bad += not ok
    print(("OK  " if ok else "NG  ") + f"{name}: {got:.8g} / {want:.8g}")


# ===== 第1回 =====
# 問1
lam, p = 1.7, 0.35
def pw(k):   # N で条件付けて畳み込みを直接列挙
    s = 0.0
    for m in range(0, k + 1):
        for z in range(m + 1):          # z 個が値2
            if (m - z) + 2 * z == k:
                s += stats.poisson.pmf(m, lam) * stats.binom.pmf(z, m, 1 - p)
    return s
P = np.array([pw(k) for k in range(60)])
K = np.arange(60)
for k in (0, 1, 2, 5, 8):
    f = math.exp(-lam) * sum((lam*p)**(k-2*j) * (lam*(1-p))**j / (math.factorial(k-2*j)*math.factorial(j)) for j in range(k//2+1))
    ck(f"1-1[2] P(W={k})", f, P[k])
ck("1-1[2] P(W=2)", math.exp(-lam)*((lam*p)**2/2+lam*(1-p)), P[2])
ck("1-1[1] G(0.6)", math.exp(lam*(p*.6+(1-p)*.36-1)), (P*0.6**K).sum())
mu = (P*K).sum(); v = (P*K**2).sum()-mu**2
ck("1-1[3] mean", lam*(2-p), mu); ck("1-1[3] var", lam*(4-3*p), v)
ck("1-1[4] lam", (3*mu-v)/2, lam); ck("1-1[4] p", 2*(2*mu-v)/(3*mu-v), p)
# 条件の同値性を格子で確認
for m in np.linspace(.05, 5, 60):
    for vv in np.linspace(.013, 12, 211):
        l1, l2 = 2*m-vv, (vv-m)/2       # 値1, 値2 の平均個数
        inside = l1 > 0 and l2 > 0
        assert inside == (m < vv < 2*m)

# 問2
th, c = 0.8, 1.1
q = math.exp(-th*c*c)
ck("1-2[1] P(X>c)", integrate.quad(lambda x: 2*th*x*math.exp(-th*x*x), c, np.inf)[0], q)
ck("1-2[1] E X^2", integrate.quad(lambda x: x*x*2*th*x*math.exp(-th*x*x), 0, np.inf)[0], 1/th)
IX = integrate.quad(lambda x: (1/th-x*x)**2*2*th*x*math.exp(-th*x*x), 0, np.inf)[0]
ck("1-2[4] I_X", IX, 1/th**2)
IB = (c*c)**2*q + (c*c*q/(1-q))**2*(1-q)
ck("1-2[4] I_B", IB, c**4/(math.exp(th*c*c)-1))
ck("1-2[4] ratio", round(0.6931**2, 3), 0.480)
z = optimize.minimize_scalar(lambda z: -z*z/(math.exp(z)-1), bounds=(.01, 10), method="bounded", options={"xatol": 1e-10}).x
ck("1-2[5] (2-z)e^z=2", (2-z)*math.exp(z), 2, 1e-5); print("     z* =", z)
for k in range(5):
    s, m, r = 2.3, 3, 4
    ll = lambda t: m*math.log(t)-t*(s+k*c*c)+(r-k)*math.log(1-math.exp(-t*c*c))
    t = optimize.minimize_scalar(lambda t: -ll(t), bounds=(1e-6, 50), method="bounded", options={"xatol": 1e-11}).x
    ck(f"1-2[3] score at MLE k={k}", m/t-(s+k*c*c)+(r-k)*c*c/(math.exp(t*c*c)-1), 0, 1e-4)

# 問3
for t in (1., 2., 3., 7.):
    dens = lambda u: 6*t*t*u*(1-u)/(1+(t-1)*u)**4
    ck(f"1-3[1] total th={t}", integrate.quad(dens, 0, 1)[0], 1)
    # A~Gamma(2)/t, B~Gamma(2): P(U<=1/4)=P(A<=B/3) を B で条件付けて積分
    pwr = integrate.quad(lambda b: b*math.exp(-b)*stats.gamma.cdf(t*b/3, 2), 0, np.inf)[0]
    ck(f"1-3[3] power th={t}", t*t*(t+9)/(t+3)**3, pwr)
ck("1-3[3] size", float(3*Fr(1, 4)**2-2*Fr(1, 4)**3), 5/32)
for a, b in ((.4, 1.9), (1., 1.1), (2., .7)):
    nll = lambda w: -(4*w[0]+2*w[1]-math.exp(w[0])*(math.exp(w[1])*a+b))
    full = -optimize.minimize(nll, [0, .1], bounds=[(-9, 9), (0, 9)], options={"ftol": 1e-15, "gtol": 1e-10}).fun
    nul = 4*math.log(4/(a+b))-4
    u = a/(a+b)
    ck(f"1-3[2] Lambda u={u:.3f}", math.exp(nul-full), (4*u*(1-u))**2 if u < .5 else 1, 1e-6)

# 問4
y = np.array([0., 1, 2, 5]); n = 4
cv = lambda a, y=y: np.mean([(y[i]-a*np.delete(y, i).mean())**2 for i in range(len(y))])
yy = rng.normal(1, 2, 7)
for a in (0, .3, 1):
    ck(f"1-4[3] a={a}", cv(a, yy), (1+a/6)**2*yy.var()+(1-a)**2*yy.mean()**2)
a = optimize.minimize_scalar(cv, bounds=(0, 1), method="bounded", options={"xatol": 1e-11}).x
ck("1-4[5] ahat", a, 51/79, 1e-6); ck("1-4[5] min", cv(a), 448/79)
def ecv(a, m, s2, n):   # E(X'QX) 形で厳密に
    M = np.eye(n) - a*(np.ones((n, n))-np.eye(n))/(n-1)
    return (s2*np.trace(M.T@M)+m*m*(M.sum(1)**2).sum())/n
a, m, s2, n = .37, 1.3, 2.1, 6
ck("1-4[4] E CV", ecv(a, m, s2, n), s2+(1-a)**2*m*m+a*a*s2/(n-1))
ck("1-4[4] diff", ecv(a, m, s2, n)-(s2+(1-a)**2*m*m+a*a*s2/n), a*a*s2/(n*(n-1)))

# 問5
x = np.array([.31, .9, 1.4, 2.2]); n = 4
bs = [x[list(i)] for i in itertools.product(range(n), repeat=n)]
ck("1-5[1] Var*", np.var([b.mean() for b in bs]), x.var()/n)
ck("1-5[3] P*(max=max)", np.mean([b.max() == x.max() for b in bs]), 1-(1-1/n)**n)
ck("1-5[3] F_n(1)^n", np.mean([b.max() <= 1. for b in bs]), .5**n)
n, al, R = 9, .1, 400000
M = rng.random((R, n)).max(1)
ck("1-5[5] coverage", np.mean((M <= 1) & (1 <= M*al**(-1/n))), 1-al, .003)
ck("1-5[2] T_n cdf(1.3)", np.mean(n*(1-M) <= 1.3), 1-(1-1.3/n)**n, .004)

# ===== 第2回 =====
# 問1
f = lambda x: math.exp(-x)/(1+math.exp(-x))**2
ck("2-1[2] q", stats.logistic.isf(.25), math.log(3)); ck("2-1[2] table", 2.3026*.4771, 1.099, 5e-4)
ck("2-1[2] E|X|", 2*integrate.quad(lambda x: x*f(x), 0, 60)[0], 2*math.log(2))
ck("2-1[4] Var", 2*integrate.quad(lambda x: x*x*f(x), 0, 60)[0], math.pi**2/3)
for t in (-.6, .3, .8):
    ck(f"2-1[4] M({t})", integrate.quad(lambda x: math.exp(t*x)*f(x), -200, 200, limit=400, points=[0])[0], math.pi*t/math.sin(math.pi*t), 1e-6)
for n in (2, 3, 7):
    F = lambda x: 1/(1+math.exp(-x))
    ck(f"2-1[5] E M_{n}", integrate.quad(lambda x: x*n*F(x)**(n-1)*f(x), -60, 60, limit=300)[0], sum(1/k for k in range(1, n)), 1e-7)

# 問2
mu, c, n = 1.4, .7, 5
xs = rng.normal(mu, c*mu, n); xb, T = xs.mean(), (xs**2).mean()
t = optimize.minimize_scalar(lambda m: -stats.norm.logpdf(xs, m, c*m).sum(), bounds=(.05, 20), method="bounded", options={"xatol": 1e-11}).x
ck("2-2[2] MLE", t, (-xb+math.sqrt(xb*xb+4*c*c*T))/(2*c*c), 1e-6)
def score(x, h=1e-5):
    return (stats.norm.logpdf(x, mu+h, c*(mu+h))-stats.norm.logpdf(x, mu-h, c*(mu-h)))/(2*h)
I = integrate.quad(lambda x: score(x)**2*stats.norm.pdf(x, mu, c*mu), -12, 14, limit=300)[0]
ck("2-2[3] I", I, (1+2*c*c)/(c*c*mu*mu), 1e-6)
an = lambda n: math.sqrt(2/(n-1))*math.exp(math.lgamma(n/2)-math.lgamma((n-1)/2))
S = c*mu*np.sqrt(rng.chisquare(n-1, 2000000)/(n-1))
a2 = an(n)**2
ck("2-2[4] Var mu~", (S/(an(n)*c)).var(), (1-a2)*mu**2/a2, 3e-3)
V1, V2 = c*c*mu*mu/n, (1-a2)*mu**2/a2
ck("2-2[4] w*", n*(1-a2)/(c*c*a2+n*(1-a2)), V2/(V1+V2)); ck("2-2[4] V*", c*c*(1-a2)*mu**2/(c*c*a2+n*(1-a2)), V1*V2/(V1+V2))
N = 10**5; a2 = an(N)**2
ck("2-2[5] n(1-a_n^2)", N*(1-a2), .5, 1e-3)
ck("2-2[5] nV*", N*c*c*(1-a2)*mu**2/(c*c*a2+N*(1-a2)), c*c*mu*mu/(1+2*c*c), 1e-3)
n = 5   # 別例 T/(1+c^2)-n xbar^2/(n+c^2)
ck("2-2[5] other h", (1+c*c)*mu**2/(1+c*c)-n*(mu**2+c*c*mu**2/n)/(n+c*c), 0)

# 問3
for n in (2, 3, 5, 6):
    A = n*(n*n-1)/12; r0 = np.arange(1, n+1)
    r = [1-6*((np.array(q)-r0)**2).sum()/(n*(n*n-1)) for q in itertools.permutations(r0)]
    r2 = [((np.array(q)-(n+1)/2)*(r0-(n+1)/2)).sum()/A for q in itertools.permutations(r0)]
    assert np.allclose(r, r2)
    ck(f"2-3[2] mean n={n}", np.mean(r), 0); ck(f"2-3[2] var n={n}", np.var(r), 1/(n-1))
    if n == 5:
        ck("2-3[3] count", sum(np.array(r) >= .9-1e-9), 5)
X = np.array([5.2, 3.1, 8., 4.5, 6.8]); Y = np.array([21, 12, 30, 15, 19.])
ck("2-3[3] r_S", stats.spearmanr(X, Y)[0], .9); ck("2-3[3] normal", stats.norm.sf(1.8), .0359, 5e-5)
g, w = np.polynomial.legendre.leggauss(12); g, w = (g+1)/2, w/2
for th in (-1, .6):
    H = 1+th*np.outer(1-2*g, 1-2*g); W = np.outer(w, w)
    ck(f"2-3[4] corr th={th}", 12*((H*np.outer(g, g)*W).sum()-.25), th/3)
    G = np.outer(g, g)+th*np.outer(g*(1-g), g*(1-g))   # 同時分布関数
    ck(f"2-3[5] E r_S th={th}", 4*(G*H*W).sum()-1, 2*th/9)

# 問4
L = 2*(60*math.log(1.2)+40*math.log(.8)); print("     Lambda(exact) =", L)
ck("2-4[2] table", 2*(60*2.3026*.0792-40*2.3026*.0969), 4.034, 1e-3)
ck("2-4[3]", stats.chi2.sf(2, 1), .16, 5e-3)
B = Fr(2**100, 101*math.comb(100, 60)); print("     B10(exact) =", float(B))
ck("2-4[4] m1", integrate.quad(lambda p: stats.binom.pmf(60, 100, p), 0, 1)[0], 1/101)
b1 = lambda L: math.sqrt(2*math.pi*24)/101*math.exp(L/2)          # n+1 を残す式
b2 = lambda L: math.exp((L-math.log(100)+math.log(2*math.pi*.24))/2)  # 枠囲みの式
for L0 in (L, 4.03, 4.034, 4.04):
    print(f"     Lambda={L0:.4f}: n+1を残す式 {b1(L0):.4f}  枠囲みの式 {b2(L0):.4f}")

# 問5
def pc(r12, r13, r23):
    Q = np.linalg.inv(np.array([[1, r12, r13], [r12, 1, r23], [r13, r23, 1.]]))
    return -Q[0, 1]/math.sqrt(Q[0, 0]*Q[1, 1])
ck("2-5[4]a", pc(.48, .6, .8), 0); ck("2-5[4]b", pc(0, .6, .6), -.5625)
r12, r13, r23 = .3, -.5, .4
S3 = np.array([[1, r12, r13], [r12, 1, r23], [r13, r23, 1.]])
be = np.linalg.solve(S3[1:, 1:], S3[0, 1:])
ck("2-5[5] beta2", be[0], (r12-r13*r23)/(1-r23**2))
ck("2-5[5] min", 1-S3[0, 1:]@be, (1-r13**2)*(1-pc(r12, r13, r23)**2))
pd = [r for r in np.arange(-.999, 1, .001) if np.linalg.eigvalsh(np.array([[1, r, .6], [r, 1, .8], [.6, .8, 1]]))[0] > 1e-9]
print("     2-5[6] 正定値の範囲:", round(pd[0], 3), round(pd[-1], 3))
print("NG =", bad)
