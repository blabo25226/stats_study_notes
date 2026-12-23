import numpy as np
from fractions import Fraction as F
rng=np.random.default_rng(1)
# 1. Nelson-Aalen bias without I(Y>0)
def na(n,t,lam=1.,N=200000,cens=None):
    T=rng.exponential(1/lam,(N,n)); C=rng.exponential(1/cens,(N,n)) if cens else np.full((N,n),np.inf)
    Y=np.minimum(T,C); d=T<=C
    o=np.argsort(Y,axis=1); Ys=np.take_along_axis(Y,o,1); ds=np.take_along_axis(d,o,1)
    L=((Ys<=t)&ds)@(1/np.arange(n,0,-1))
    comp=lam*np.minimum(Ys[:,-1],t)      # int_0^t I(Y(u)>0) lam du
    return L.mean(),comp.mean(),lam*t
print("NA n=1,t=1",na(1,1.),"theory",1-np.exp(-1))
print("NA n=5,t=2,cens .5",na(5,2.,cens=.5))
# 2. RMST
def km(data):
    ts=sorted({t for t,d in data if d}); s=F(1); out=[(F(0),s)]
    for t in ts:
        n=sum(1 for u,_ in data if u>=t); k=sum(1 for u,d in data if u==t and d); s*=1-F(k,n); out.append((F(t),s))
    return out
def rmst(data,tau):
    k=[p for p in km(data) if p[0]<=tau]+[(F(tau),None)]
    return sum(k[i][1]*(k[i+1][0]-k[i][0]) for i in range(len(k)-1))
D=[(6,1),(9,0),(12,1),(15,1),(18,0)]
for tau in (18,20): print("RMST",tau,rmst(D,tau),float(rmst(D,tau)))
# 3. Fisher information under exponential censoring: Var(score)=E[D]/lam^2
n,lam,mu,N=4,.15,.05,400000
T=rng.exponential(1/lam,(N,n));C=rng.exponential(1/mu,(N,n))
d=(T<=C).sum(1); s=d/lam-np.minimum(T,C).sum(1)
print("Var score",s.var(),"E[D]/lam^2",n*lam/(lam+mu)/lam**2,"P(D=k)",np.bincount(d)/N)
# 4. Monty Hall 3 boxes with host bias w
for w in (F(0),F(1,2),F(1)): print("3box w",w,"stay",w/(1+w),"switch",1/(1+w))
# 5. ties: Cox note data with/without the tied censored person
D2=[(2,1),(3,0),(4,1),(4,0),(6,1),(8,0)]
print("n at 4 incl/excl tied censor",sum(t>=4 for t,_ in D2),sum(t>4 or (t==4 and d) for t,d in D2))
# 6. other numeric checks
na10=[(2,1),(2,1),(4,1),(4,1),(5,0),(6,1),(9,1),(10,0),(12,1),(16,0)]
print("KM10",[(int(a),float(b)) for a,b in km(na10)])
from scipy.stats import t as st, invgamma, norm
from scipy.integrate import quad
a,b,k,m,x=2.5,1.7,3.,.4,1.1
print("NIG marg",quad(lambda v:norm.pdf(x,m,(v/k)**.5)*invgamma.pdf(v,a,scale=b),0,np.inf)[0],st.pdf(x,2*a,m,(b/a/k)**.5))
print("NIG pred",quad(lambda v:norm.pdf(x,m,(v*(1+1/k))**.5)*invgamma.pdf(v,a,scale=b),0,np.inf)[0],st.pdf(x,2*a,m,(b*(k+1)/a/k)**.5))
