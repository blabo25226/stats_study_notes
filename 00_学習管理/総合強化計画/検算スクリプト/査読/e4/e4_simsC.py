import functools;print=functools.partial(print,flush=True)

import numpy as np
from scipy import integrate, optimize, stats
rng=np.random.default_rng(7)
# Fine-Gray IPCW: F1(t|Z)=1-(1-p(1-e^-t))^{exp(bZ)}, b=.5,p=.3; cens unif; estimate
def fg(n,b=.5,p=.3):
    Z=rng.normal(size=n);r=np.exp(b*Z);u=rng.random(n);P1=1-(1-p)**r;one=u<P1
    T=np.empty(n);v=u[one];T[one]=-np.log(1-(1-(1-v)**(1/r[one]))/p);T[~one]=rng.exponential(size=(~one).sum())/np.exp(-.5*Z[~one])
    C=rng.uniform(.3,4,size=n);X=np.minimum(T,C);D=np.where(T<=C,np.where(one,1,2),0);o=np.argsort(X);X,D,Z=X[o],D[o],Z[o]
    G=np.cumprod(np.where(D==0,1-1/(n-np.arange(n)),1));ev=np.where(D==1)[0]
    def U(b_,ip):
        w=np.exp(b_*Z);s0=np.cumsum(w[::-1])[::-1];s1=np.cumsum((w*Z)[::-1])[::-1]
        q=np.where(D==2,w/(G if ip else 1),0);a0=np.cumsum(q);a1=np.cumsum(q*Z);Gt=G if ip else 1
        S0=s0+Gt*a0;S1=s1+Gt*a1;return (Z[ev]-(S1/S0)[ev]).sum()
    return optimize.brentq(lambda q:U(q,1),-2,3),optimize.brentq(lambda q:U(q,0),-2,3)
r=np.array([fg(4000) for _ in range(100)]);print("Fine-Gray b=.5: IPCW",r[:,0].mean(),r[:,0].std()/100**.5,"no weight",r[:,1].mean())
# semi-Markov illness-death; AJ state occupation ok, P(s,t) biased
N=400000;T01=rng.exponential(1,size=N);T02=rng.exponential(2,size=N);ill=T01<T02;t1=np.minimum(T01,T02);W=rng.weibull(.5,size=N)
td=np.where(ill,t1+W,t1);C=rng.exponential(3,size=N)
gr=np.linspace(0,2,2001)
def AJ(s0_,mask=None):
    P=np.eye(3);X1=np.minimum(t1,C)
    for a_,b_ in zip(gr[:-1],gr[1:]):
        if a_<s0_-1e-9:continue
        Y0=(X1>a_).sum() if False else Y0c[np.searchsorted(gr,a_)];Y1=Y1c[np.searchsorted(gr,a_)];i=np.searchsorted(gr,a_)
        dA=np.array([[-(n01[i]+n02[i])/Y0,n01[i]/Y0,n02[i]/Y0],[0,-n12[i]/max(Y1,1),n12[i]/max(Y1,1)],[0,0,0]]);P=P@(np.eye(3)+dA)
    return P
hi=lambda v:np.histogram(v,gr)[0]
n01=hi(t1[ill&(t1<=C)]);n02=hi(t1[~ill&(t1<=C)]);n12=hi(td[ill&(td<=C)])
X1=np.sort(np.minimum(t1,C));Y0c=N-np.searchsorted(X1,gr);en=np.sort(t1[ill&(t1<=C)]);ex=np.sort(np.minimum(td,C)[ill&(t1<=C)]);Y1c=np.searchsorted(en,gr)-np.searchsorted(ex,gr);Y1m=Y1c.copy();Y1c=Y1m+n01//2
print("AJ P01(0,2)",AJ(0)[0,1],"true",((t1<=2)&ill&(td>2)).mean())
sel=ill&(t1<=.5)&(td>.5);print("AJ P11(.5,2)",AJ(.5)[1,1],"true",(td[sel]>2).mean())
