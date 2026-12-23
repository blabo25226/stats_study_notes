import sympy as sp
from fractions import Fraction as F
lam, g, y = sp.symbols('lambda gamma y', positive=True)
# A5-3 反証の試み: delta を与えた条件付き情報量が d/lam^2 になるか
p = lam/(lam+g)
f_y = (lam+g)*sp.exp(-(lam+g)*y)          # Y | delta （delta によらず Exp(lam+g)）
cond = -sp.diff(sp.log(f_y), lam, 2)
bern = sp.simplify(sp.diff(p, lam)**2/(p*(1-p)))
print("cond info per person", sp.simplify(cond), " Bernoulli part", bern, " total", sp.factor(sp.simplify(cond+bern)))
# A5-3 Type II: n, r 固定。L ∝ lam^r exp(-lam W), W ~ Gamma(r, lam) -> Var score = r/lam^2
# A5-1 修正案: 9+ -> 7+, 18+ -> 20+
def km(data):
    s=F(1); out=[(F(0),s)]
    for t in sorted({u for u,d in data if d}):
        n=sum(u>=t for u,_ in data); k=sum(u==t and d for u,d in data); s*=1-F(k,n); out.append((F(t),s))
    return out
def area(st,tau):
    st=[q for q in st if q[0]<=tau]+[(F(tau),None)]
    return sum(st[i][1]*(st[i+1][0]-st[i][0]) for i in range(len(st)-1))
for D,tau in (([(6,1),(7,0),(12,1),(15,1),(20,0)],20), ([(6,1),(9,0),(12,1),(15,1),(18,0)],18)):
    S=sum(u for u,_ in D); l=F(3,S)
    print(D,"sum",S,"lam",l,"lam*tau",l*tau,"KM",[(str(a),str(b)) for a,b in km(D)],"area",area(km(D),tau))
    x=float(l)*tau; from math import exp
    print("  mu",(1-exp(-x))/float(l),"var",(1-2*x*exp(-x)-exp(-2*x))/float(l)**2)
