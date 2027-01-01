# R7: asymptotic "theory values" vs finite-n truth (is a 4SE rule with B=0 legitimate?)
import numpy as np
from math import *
from scipy import stats, integrate, special
rng=np.random.default_rng(4242)
# S06 median variance n=200 by order statistic quadrature is awkward (even n) -> MC with 2e5
def s06(n,R,eps):
    X=rng.standard_normal((R,n));
    if eps: X*=np.where(rng.random((R,n))<eps,3,1)
    med=np.median(X,1);k=1.345;m=med.copy()
    for _ in range(30): m=m+np.clip(X-m[:,None],-k,k).sum(1)/(np.abs(X-m[:,None])<=k).sum(1)
    f=lambda v:(n*v.var(),n*v.var()*sqrt(2/R));return f(X.mean(1)),f(med),f(m)
print('S06 cont n=200',s06(200,60000,.1));print('S06 clean',s06(200,60000,0))
# S08 percentile bootstrap
def boot(n,R,B):
    c=0
    for i in range(0,R,200):
        X=rng.standard_normal((200,n));idx=rng.integers(0,n,(200,B,n));m=np.take_along_axis(X[:,None,:],idx,2).mean(2)
        lo,hi=np.quantile(m,[.025,.975],axis=1);c+=((lo<=0)&(0<=hi)).sum()
    return c/R
for n,R in ((10,20000),(20,10000)):
    q=boot(n,R,1999);print('S08',n,q,'SE',sqrt(q*(1-q)/R))
# V01 KM var at n=200
def km(R,n):
    T=rng.exponential(1,(R,n));C=rng.exponential(2,(R,n));Y=np.minimum(T,C);D=T<=C;o=np.argsort(Y,1);Y=np.take_along_axis(Y,o,1);D=np.take_along_axis(D,o,1)
    return np.prod(np.where(D&(Y<=1),1-1/(n-np.arange(n)),1),1)
S=np.concatenate([km(20000,200) for _ in range(5)]);print('V01 nVar',200*S.var(),'SE',200*S.var()*sqrt(2/len(S)),'theory .3141; mean',S.mean(),exp(-1))
# V02 Cox beta n=200 no censoring
def cox(R,n,b0,rep=1):
    Z=np.r_[np.zeros(n//2),np.ones(n//2)];T=rng.exponential(1,(R,n))/np.exp(b0*Z);o=np.argsort(T,1);z=Z[o]
    n1=np.cumsum(z[:,::-1],1)[:,::-1];n0=np.arange(n,0,-1)-n1;b=np.full(R,b0)
    for _ in range(12):
        e=np.exp(b)[:,None];pp=n1*e/(n0+n1*e);b=b+(z-pp).sum(1)/(pp*(1-pp)).sum(1)
    return b
b=np.concatenate([cox(10000,200,log(2)) for _ in range(4)]);print('V02 sd',b.std(),'SE',b.std()/sqrt(2*len(b)),'theory .14896 bias',b.mean()-log(2))
# D13 exact-step OU, known mean
def d13(T,R,D=.01,th=1.):
    n=round(T/D);r=exp(-th*D);X=rng.standard_normal(R)*sqrt(.5);a=np.zeros(R);c=np.zeros(R);sd=sqrt((1-r*r)/2)
    for _ in range(n): Y=r*X+sd*rng.standard_normal(R);a+=X*Y;c+=X*X;X=Y
    rh=a/c;return -np.log(rh)/D
for T,R in ((10,20000),(100,4000)): t=d13(T,R);print('D13',T,t.mean(),t.std()/sqrt(R),t.std(),'theory',1+2/T,sqrt(2/T))
# L05 mixture reverse, Euler with exact score
def l05(h,T,R):
    X=rng.standard_normal(R);K=round(T/h)
    for k in range(K):
        t=T-k*h;m=2*exp(-t);v=1-.75*exp(-2*t);s=(-X+m*np.tanh(m*X/v))/v
        X=X+h*(X+2*s)+sqrt(2*h)*rng.standard_normal(R)
    return X
for h in (.05,.01,.002):
    X=l05(h,5.,100000);print('L05 h',h,'var',X.var(),'SE',X.var()*0+np.std((X-X.mean())**2)/sqrt(1e5),'weight',(X>0).mean(),'within var',X[X>0].var())
# L03 fix : uniform p, B bins ; overconfident
R=2000;n=1000;P=rng.random((R,n));Y=rng.random((R,n))<P
def ece(Q,Bn):
    B=np.minimum((Q*Bn).astype(int),Bn-1);e=np.zeros(R)
    for k in range(Bn): e+=np.abs(((Y-Q)*(B==k)).sum(1))/n
    return e.mean(),e.std()/sqrt(R)
O=P**2/(P**2+(1-P)**2)
for Bn in (10,20,50): print('L03 bins',Bn,'calibrated',ece(P,Bn),'overconf',ece(O,Bn),'approx',sum(sqrt(2/(pi*n*Bn)*integrate.quad(lambda p:p*(1-p),k/Bn,(k+1)/Bn)[0]*Bn) for k in range(Bn)))
print('L03 at p=.5: overconfident prediction',special.expit(2*special.logit(.5)))
