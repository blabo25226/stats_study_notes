import functools;print=functools.partial(print,flush=True)

import numpy as np
from scipy import integrate, optimize, stats
rng=np.random.default_rng(7)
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
X1=np.sort(np.minimum(t1,C));Y0c=N-np.searchsorted(X1,gr);en=np.sort(t1[ill&(t1<=C)]);ex=np.sort(np.minimum(td,C)[ill&(t1<=C)]);Y1c=np.searchsorted(en,gr)-np.searchsorted(ex,gr);Y1m=Y1c.copy();Y1c=Y1m+np.r_[n01,0]//2
print("AJ P01(0,2)",AJ(0)[0,1],"true",((t1<=2)&ill&(td>2)).mean())
sel=ill&(t1<=.5)&(td>.5);print("AJ P11(.5,2)",AJ(.5)[1,1],"true",(td[sel]>2).mean())
