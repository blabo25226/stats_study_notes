"""A10 第三者検証: 監査者のスクリプトとは別の方法で計算する。種は固定。"""
import itertools, math
from fractions import Fraction as F
import numpy as np
import sympy as sp

print("== A10-1 ==")
def b1(L): return math.sqrt(2*math.pi*24)/101*math.exp(L/2)
def b2(L): return math.exp((L-math.log(100)+math.log(2*math.pi*.24))/2)
for L in (4.02, 2*(60*math.log(1.2)+40*math.log(.8)), 4.03, 4.034, 4.04):
    print(f"L={L:.4f} n+1 {b1(L):.4f}  box {b2(L):.4f}")
print("exact", float(F(2**100, 101*math.comb(100, 60))))

print("== A10-2 == 2logB10-(L-log n): 厳密, 近似項, Stirling比")
def lam(n, x):
    return 2*(x*math.log(2*x/n)+(n-x)*math.log(2*(n-x)/n))
def lchoose(n, x): return math.lgamma(n+1)-math.lgamma(x+1)-math.lgamma(n-x+1)
for n in (100, 10**4, 10**6, 10**8):
    for tag, x in (("x=1", 1), ("x=sqrt n", round(n**.5)), ("x=.3n", round(.3*n)), ("x=n/2", n//2)):
        l2b = 2*(n*math.log(2)-math.log(n+1)-lchoose(n, x))
        p = x/n
        ratio = math.exp(lchoose(n, x)+x*math.log(p)+(n-x)*math.log1p(-p))*math.sqrt(2*math.pi*n*p*(1-p))
        print(n, tag, round(l2b-lam(n, x)+math.log(n), 3), round(math.log(2*math.pi*p*(1-p)), 3), round(ratio, 4))
# BIC と B10 の選択が食い違う例
hits = []
for n in range(20, 400):
    for x in range(n//2+1, n):
        d = lam(n, x)-math.log(n)
        b = F(2**n, (n+1)*math.comb(n, x))
        if (d > 0) != (b > 1): hits.append((n, x, round(d, 3), round(float(b), 3)))
print("食い違い例", len(hits), hits[:4])

print("== A10-3 ==")
B = np.array([[1, 0, 0], [.48, .64, .6], [.6, .8, 0]])   # X1,X2,X3 を (X1,e1,e2) で表す
print(B@B.T)
print("== A10-4 ==")
bad = 0
for i in range(1, 100):
    for j in range(1, 100):
        a, b = F(i, 100), F(j, 100)
        low_nonneg = (a*b)**2 >= (1-a*a)*(1-b*b)
        bad += low_nonneg != (a*a+b*b >= 1)
print("同値の反例数", bad, " .7,.7 下限", .49-.51)
M = np.array([[1, 0, .7], [0, 1, .7], [.7, .7, 1]]); print("rho12=0 の最小固有値", np.linalg.eigvalsh(M)[0])
M = np.array([[1, -.01, .7], [-.01, 1, .7], [.7, .7, 1]]); print("rho12=-.01", np.linalg.eigvalsh(M)[0])

print("== 途中計算 ==")
ip = 1.0101+.7*(1.0202-1.0101)
print("e^.017 補間", ip, "真値", math.exp(.017), " 2.7183^2", 2.7183**2, "積", 7.3892*1.0172, 7.3892*1.0173, "B", 12.28*7.516/101, 12.28*7.517/101)
print("Lambda", 2.3026*.0792, 2.3026*.0969, 60*.18237, 40*.22312, "Q", .0793-.42*.0015, "pi", 2*3.1416*24, math.sqrt(150.8))
print(2.3026*.4771, 2*2.3026*.3010, .6931**2, math.pi**2/3)

print("== 記号計算による解き直し ==")
u, t, th, x, y, a, s, m, c = sp.symbols("u t theta x y a s m c", positive=True)
# 第1回 問3: 検出力を f_U の直接積分で
fU = 6*th**2*u*(1-u)/(1+(th-1)*u)**4
Fp = th**2*u**2*(th*0+3*(1+(th-1)*u)-2*th*u)/(1+(th-1)*u)**3   # 3v^2-2v^3, v=th*u/(1+(th-1)u)
print("F'=f:", sp.simplify(sp.diff(Fp, u)-fU), " F(1/4):", sp.factor(Fp.subs(u, sp.Rational(1, 4))))
# 第1回 問4: n=5 の記号で LOOCV 恒等式
Y = sp.symbols("y1:6"); n = 5; al = sp.symbols("al")
yb = sum(Y)/n; V = sum((q-yb)**2 for q in Y)/n
cv = sum((Y[i]-al*(sum(Y)-Y[i])/(n-1))**2 for i in range(n))/n
print("LOOCV:", sp.expand(cv-(1+al/(n-1))**2*V-(1-al)**2*yb**2))
d = [0, 1, 2, 5]
cv4 = sum((d[i]-al*sp.Rational(sum(d)-d[i], 3))**2 for i in range(4))/4
r = sp.solve(sp.diff(cv4, al), al)[0]; print("ahat", r, cv4.subs(al, r), sp.expand(cv4))
# 第1回 問2
z = sp.symbols("z", positive=True); h = z**2/(sp.exp(z)-1)
print("h':", sp.simplify(sp.diff(h, z)-z*((2-z)*sp.exp(z)-2)/(sp.exp(z)-1)**2), "z*", sp.nsolve((2-z)*sp.exp(z)-2, 1.6))
# 第1回 問1: 母関数の微分と級数
la, p = sp.symbols("lambda p", positive=True)
G = sp.exp(la*(p*s+(1-p)*s**2-1))
mu = sp.diff(G, s).subs(s, 1); v = sp.simplify(sp.diff(G, s, 2).subs(s, 1)+mu-mu**2)
print("mean,var", sp.factor(mu), sp.factor(v));
for k in range(6):
    ck = sp.diff(G, s, k).subs(s, 0)/sp.factorial(k)
    fm = sp.exp(-la)*sum((la*p)**(k-2*j)*(la*(1-p))**j/sp.factorial(k-2*j)/sp.factorial(j) for j in range(k//2+1))
    assert sp.simplify(ck-fm) == 0
# 第2回 問2: 情報量を -E[2階微分] で（監査者は数値積分）
mm, cc, Z = sp.symbols("mu c Z", positive=True)
lf = -sp.log(mm)-(x-mm)**2/(2*cc**2*mm**2)
q = sp.expand(sp.diff(lf, mm, 2).subs(x, mm+cc*mm*Z))
E = {0: 1, 1: 0, 2: 1, 3: 0, 4: 3}
I = -sum(co*E[k[0]] for k, co in sp.Poly(q, Z).terms()); print("I(mu)", sp.factor(I))
# a_n^2 の展開
for N in (10, 100, 10**4, 10**6):
    A2 = 2/(N-1)*math.exp(2*(math.lgamma(N/2)-math.lgamma((N-1)/2))); print(N, N*(1-A2), end="; ")
print()
# 第2回 問3: FGM n=2 を記号積分、r_S の n=3..6 の厳密分散
X1, Y1 = sp.symbols("X1 Y1")
H = X1*Y1+th*X1*(1-X1)*Y1*(1-Y1); hd = 1+th*(1-2*X1)*(1-2*Y1)
print("E r_S:", sp.simplify(4*sp.integrate(sp.integrate(sp.expand(H*hd), (X1, 0, 1)), (Y1, 0, 1))-1),
      "corr:", sp.simplify(12*(sp.integrate(sp.integrate(sp.expand(X1*Y1*hd), (X1, 0, 1)), (Y1, 0, 1))-sp.Rational(1, 4))))
for N in range(2, 7):
    rs = [1-F(6*sum((i-j)**2 for i, j in enumerate(pp)), N*(N*N-1)) for pp in itertools.permutations(range(N))]
    assert sum(rs) == 0 and sum(q*q for q in rs)/len(rs) == F(1, N-1)
    if N == 5: print("P(rS>=.9)", F(sum(q >= F(9, 10) for q in rs), 120))
# 第2回 問1: E[M_n]
for N in range(2, 7):
    val = N*sp.integrate(sp.expand(x**(N-1))*sp.log(x), (x, 0, 1))-N*sp.integrate(sp.expand((1-x)**(N-1))*sp.log(x), (x, 0, 1))
    assert sp.simplify(val-sum(sp.Rational(1, k) for k in range(1, N))) == 0
print("E[M_n] ok; Var", sp.series(sp.pi*t/sp.sin(sp.pi*t), t, 0, 4))
# 第2回 問5: 最小値の恒等式、行列式の恒等式
r12, r13, r23 = sp.symbols("r12 r13 r23")
S = sp.Matrix([[1, r12, r13], [r12, 1, r23], [r13, r23, 1]])
pc2 = (r12-r13*r23)**2/((1-r13**2)*(1-r23**2))
print("det:", sp.simplify(S.det()-(1-r13**2)*(1-r23**2)*(1-pc2)),
      "min:", sp.simplify(S.det()/(1-r23**2)-(1-r13**2)*(1-pc2)),
      "det(a)", S.det().subs({r12: sp.Rational(48, 100), r13: sp.Rational(6, 10), r23: sp.Rational(8, 10)}), "det(b)", S.det().subs({r12: 0, r13: sp.Rational(6, 10), r23: sp.Rational(6, 10)}))
# 第1回 問5: ブートストラップと信頼区間（厳密列挙, n=5）
N = 5; vals = [1, 2, 4, 7, 11]
al5 = [vals[i] for i in range(N)]; mean = F(sum(vals), N); V = sum((q-mean)**2 for q in vals)/N
tot = N**N; bs = list(itertools.product(vals, repeat=N))
e = F(sum(sum(b) for b in bs), N*tot); e2 = F(sum(sum(b)**2 for b in bs), N*N*tot)
print("Var*", e2-e*e == V/N, "P*(max)", F(sum(max(b) == 11 for b in bs), tot) == 1-F(N-1, N)**N, "F^n", F(sum(max(b) <= 4 for b in bs), tot) == F(3, 5)**5)
