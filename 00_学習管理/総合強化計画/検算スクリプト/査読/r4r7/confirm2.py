# second confirmation: R7 items
import numpy as np
from math import *
from scipy import stats
rng=np.random.default_rng(5150)
# V02 asymptotics: sd and bias, n=200 vs 800 (score equation in a different parametrisation, bisection-safe Newton)
def cox(R,n,b0):
    Z=np.r_[np.zeros(n//2),np.ones(n//2)];T=rng.exponential(1,(R,n))/np.exp(b0*Z);z=Z[np.argsort(T,1)][:,::-1]
    n1=np.cumsum(z,1);m=np.arange(1,n+1);n0=m-n1;lo=np.full(R,-3.);hi=np.full(R,4.)
    for _ in range(45):
        b=(lo+hi)/2;e=np.exp(b)[:,None];U=(z-n1*e/(n0+n1*e)).sum(1);lo=np.where(U>0,b,lo);hi=np.where(U>0,hi,b)
    return (lo+hi)/2
for n,R in ((200,40000),(800,10000)):
    b=np.concatenate([cox(5000,n,log(2)) for _ in range(R//5000)]);th=1/sqrt(n*.2253469)
    print('V02',n,'sd/theory',b.std()/th,'SE',1/sqrt(2*R),'z',(b.std()/th-1)*sqrt(2*R),'bias z',(b.mean()-log(2))/(b.std()/sqrt(R)))
# D11 false alarms by drift size c (weight exp(-cW+c^2/2))
for c in (1.,2.,3.):
    k=0;rep=3000
    for _ in range(rep):
        w=np.exp(-c*(c+rng.standard_normal(10000))+c*c/2);k+=abs(w.mean()-1)>4*w.std(ddof=1)/100
    print('D11 drift',c,'false alarm',k/rep)
# D11 correct event estimator with exact maximum given W1 (bridge): P(max>=3|W1=w)=1 if w>=3 else exp(-2*3*(3-w))
z=[]
for _ in range(1500):
    w=3+rng.standard_normal(10000);pr=np.where(w>=3,1,np.exp(-6*(3-w)*(w<3)));hit=rng.random(10000)<pr;y=np.exp(-3*w+4.5)*hit;z.append((y.mean()-2*stats.norm.sf(3))/(y.std(ddof=1)/100))
z=np.array(z);print('D11 event est false alarm',(np.abs(z)>4).mean(),'mean z',z.mean(),'sd z',z.std())
# D09 discrete monitoring
R=100000;h=.01;X=np.zeros(R);t=np.zeros(R);al=np.arange(R);k=0
while len(al):
    k+=1;X[al]+=h+.1*rng.standard_normal(len(al));d=X[al]>=1;t[al[d]]=k*h;al=al[~d]
print('D09',t.mean(),t.std()/sqrt(R),1+.5826*.1)
# D05 t=1, other seed
for h in (.05,.01):
    X=3*rng.standard_normal(400000);big=np.zeros(len(X),bool)
    with np.errstate(all='ignore'):
        for _ in range(round(1/h)): X=X-h*X**3+sqrt(h)*rng.standard_normal(len(X));big|=~(np.abs(X)<1e6);X[big]=0
    print('D05',h,big.sum(),'of 400000')
# D14 EM second moment growth: exact second moments via Gauss-Hermite nested (h=.1), and share of non-finite, float128 n/a
from numpy.polynomial.hermite_e import hermegauss
import sympy as sp
M,xi=sp.symbols('M xi');hh=sp.Rational(1,10)
def step(poly): # E[poly(M+M^2 sqrt(h) xi)]
    e=sp.expand(poly.subs(M,M+M**2*sp.sqrt(hh)*xi));P=sp.Poly(e,xi);mom=lambda k:0 if k%2 else sp.factorial2(k-1) if k else 1
    return sp.expand(sum(c*mom(k) for (k,),c in P.terms()))
f1=M;f2=M**2
for s in range(1,5): f1=step(f1);f2=step(f2);print('D14 steps',s,'E M',f1.subs(M,1),'E M^2',sp.N(f2.subs(M,1),5))
for h in (.01,.001):
    X=np.ones(20000)
    with np.errstate(all='ignore'):
        for _ in range(round(1/h)): X=X+X*X*sqrt(h)*rng.standard_normal(len(X))
    print('D14',h,'nonfinite',(~np.isfinite(X)).mean(),'max finite',np.nanmax(np.abs(X[np.isfinite(X)])))
# B05 dense linear solve in double precision vs positive recursion
b=lambda x:.1+4*x**4/(16+x**4)
for V in (5,10,20,40):
    N=round(1.904119*V);s=round(.1*V);lam=np.array([V*b(n/V) for n in range(N)]);mu=np.arange(N,dtype=float)
    A=np.diag(-(lam+mu));A[np.arange(N-1),np.arange(1,N)]=lam[:-1];A[np.arange(1,N),np.arange(N-1)]=mu[1:]
    x=np.linalg.solve(A,-np.ones(N))[s];T=0;tot=0
    for n in range(N):
        T=1/lam[n]+mu[n]/lam[n]*T
        if n>=s: tot+=T
    print('B05',V,'solve',x,'recursion',tot,'rel err',x/tot-1,'cond',np.linalg.cond(A))
