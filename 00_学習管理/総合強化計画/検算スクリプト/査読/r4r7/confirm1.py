# second, independent confirmation of candidate corrections (R4 + R7)
import numpy as np
from math import *
from scipy import stats, integrate
rng=np.random.default_rng(99123)
# A. pretest with F at 5%, using sufficient statistics (chi2 draws) instead of raw data
tot=np.zeros(3);R=2_000_000
for _ in range(4):
    v1=4*rng.chisquare(9,R)/9;v2=rng.chisquare(39,R)/39;d=rng.standard_normal(R)*sqrt(4/10+1/40)
    rs=np.abs(d)/np.sqrt((9*v1+39*v2)/48*(1/10+1/40))>stats.t.isf(.025,48)
    a=v1/10+v2/40;df=a*a/((v1/10)**2/9+(v2/40)**2/39);rw=np.zeros(R,bool)
    tq=np.interp(df,np.linspace(8.5,49,4000),stats.t.isf(.025,np.linspace(8.5,49,4000)));rw=np.abs(d)/np.sqrt(a)>tq
    F=v1/v2;rj=(F>stats.f.isf(.025,9,39))|(F<stats.f.ppf(.025,9,39))
    tot+=[rs.mean(),rw.mean(),np.where(rj,rw,rs).mean()]
print('A student/welch/pretestF',tot/4,'SE',sqrt(.073*.927/(4*R)))
# B. wrong reverse factor by path simulation: beta=1,T=6 ; and T=10
for T in (6.,10.):
    for c in (1.,.5):
        K=3000;h=T/K;n=100000;X=rng.standard_normal(n)
        for k in range(K):
            s=T-k*h;m=exp(-s/2);v=1-.75*exp(-s);X=X+h*(X/2-c*(X-m)/v)+sqrt(h)*rng.standard_normal(n)
        print('B T',T,'c',c,'mean',X.mean(),'sd',X.std())
# C. best-of-N KL <= formula for random discrete pi0 and injective reward
mx=-9
for _ in range(20000):
    q=rng.dirichlet(np.ones(rng.integers(2,9))*rng.choice([.3,1,5]));N=int(rng.integers(2,20));F=np.minimum(np.cumsum(q),1);r=np.diff(np.r_[0,F**N]);ok=r>0
    mx=max(mx,(r[ok]*np.log(r[ok]/q[ok])).sum()-(log(N)-(N-1)/N))
print('C max(KL-formula)',mx)
# D. majority classifier, balanced labels, random 5-fold n=50: exact accuracy
n=50;acc=0
for k in range(11): # k ones among 10 test
    p=stats.hypergeom.pmf(k,50,25,10);tr1=25-k;tr0=25-(10-k);acc+=p*((k if tr1>tr0 else 10-k) if tr1!=tr0 else 5)/10
print('D exact accuracy of majority rule',acc)
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.model_selection import KFold,StratifiedKFold,cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.feature_selection import SelectKBest,f_classif
def cv(lab,split,R,p=1000):
    o=[]
    for i in range(R):
        X=rng.standard_normal((50,p));y=np.r_[np.zeros(25),np.ones(25)] if lab=='bal' else rng.integers(0,2,50)
        cvv=(KFold if split=='rand' else StratifiedKFold)(5,shuffle=True,random_state=int(rng.integers(1e9)))
        o.append(cross_val_score(make_pipeline(SelectKBest(f_classif,k=10),LDA()),X,y,cv=cvv).mean())
    o=np.array(o);return o.mean(),o.std(ddof=1)/sqrt(R),(o.mean()-.5)/(o.std(ddof=1)/sqrt(R))
for a in (('bal','rand'),('bal','strat'),('iid','rand')): print('D',a,cv(*a,1200))
# E. D12 with n blocks -> n-1 differences (stationary OU, exact covariance)
n=100;D=.01;v=(D-1+exp(-D))/D**2;lag=np.abs(np.subtract.outer(np.arange(n),np.arange(n)));
C=np.where(lag==0,v,(exp(D)-1)**2*np.exp(-np.maximum(lag,1)*D-0*lag)*exp(-D)/(2*D*D)*1.0)
# cov(Y_i,Y_j)= .5/D^2 * (e^D-1)(1-e^-D) e^{-|i-j|D}
C=np.where(lag==0,v,.5/D**2*(exp(D)-1)*(1-exp(-D))*np.exp(-lag*D))
Y=rng.multivariate_normal(np.zeros(n),C,40000,method='cholesky');q=(np.diff(Y,axis=1)**2).sum(1)
print('E n-1 diffs',q.mean(),q.std()/200,'rescaled n/(n-1)',q.mean()*n/(n-1))
# F. Bregman (KL) bias-variance decomposition
q=rng.dirichlet(np.ones(4));P=rng.dirichlet(np.ones(4),1000);pb=np.exp(np.log(P).mean(0));pb/=pb.sum();kl=lambda a,b:(a*np.log(a/b)).sum(-1)
print('F',kl(q,P).mean(),kl(q,pb)+kl(pb,P).mean())
# G. L03 overconfident ECE large-n limit (10 bins) and one bin p=.5
f=lambda Q:sqrt(Q/(1-Q))/(1+sqrt(Q/(1-Q))) if Q<1 else 1. # true p given overconfident Q
# p uniform; Q=p^2/(p^2+(1-p)^2) ; |int over bin (p-Q) dp|
g=lambda p:p-p*p/(p*p+(1-p)**2);inv=lambda Q:sqrt(Q)/(sqrt(Q)+sqrt(1-Q))
print('G limit overconf ECE',sum(abs(integrate.quad(g,inv(k/10),inv((k+1)/10))[0]) for k in range(10)))
