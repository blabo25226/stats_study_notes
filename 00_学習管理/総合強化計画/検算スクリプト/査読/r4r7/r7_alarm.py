# R7: does the 4SE rule fire for CORRECT implementations?
import numpy as np
from math import *
from scipy import stats
rng=np.random.default_rng(777)
def fa(draw,true,R,rep=2000,se_true=None):
    c=0;c2=0;zs=[]
    for _ in range(rep):
        w=draw(R);se=w.std(ddof=1)/sqrt(R);z=(w.mean()-true)/se;zs.append(z);c+=abs(z)>4
        if se_true: c2+=abs(w.mean()-true)>4*se_true/sqrt(R)
    return c/rep,np.median(zs),c2/rep
for R in (10**4,10**5):
    rep=2000 if R==10**4 else 400
    p=lambda *a:print('R',R,*a)
    p('D11 weight mean',fa(lambda R:np.exp(-3*(3+rng.standard_normal(R))+4.5),1.,R,rep,sqrt(exp(9)-1)))
    p('D11 event estimator (exact max via bridge omitted; W1>3 surrogate)',fa(lambda R:(lambda w:np.exp(-3*w+4.5)*(w>=3))(3+rng.standard_normal(R)),stats.norm.sf(3),R,rep))
    s=sqrt(2*(1+exp(-2)));p('P04 e^-W',fa(lambda R:np.exp(-(s*s/2+s*rng.standard_normal(R))),1.,R,rep,sqrt(exp(s*s)-1)))
    p('S14 IS',fa(lambda R:(lambda w:np.exp(-4*w+8)*(w>4))(4+rng.standard_normal(R)),stats.norm.sf(4),R,rep))
    p('S16 IPW mean',fa(lambda R:(lambda x:(rng.random(R)<1/(1+np.exp(-x)))*(1+np.exp(-x))*(x+rng.standard_normal(R)))(rng.standard_normal(R)),0.,R,rep))
# D03 sigma=.5 EM squared error at h=2^-8
def em_sq(R,sig,k,true):
    n=2**k;h=1/n;Y=np.ones(R);W=np.zeros(R)
    for _ in range(n):
        d=rng.standard_normal(R)*sqrt(h);Y*=1+.5*h+sig*d;W+=d
    return (np.exp(.5-sig**2/2+sig*W)-Y)**2
def g(mu,s,h):
    n=round(1/h);X2=exp((2*mu+s*s));a=(1+mu*h)**2+s*s*h;c=exp(mu*h)*(1+mu*h+s*s*h);return X2+a**n-2*c**n
for sig in (.5,1.):
    z=[]
    for _ in range(400):
        w=em_sq(10**4,sig,5,0);z.append((w.mean()-g(.5,sig,2**-5))/(w.std(ddof=1)/100))
    z=np.array(z);print('D03 sigma',sig,'P|z|>4',(np.abs(z)>4).mean(),'median z',np.median(z))
# D05 divergence frequency
for h in (.2,.1,.05,.02,.01):
    R=200000 if h>=.05 else 100000;X=3*rng.standard_normal(R)
    big=np.zeros(R,bool)
    with np.errstate(all='ignore'):
        for _ in range(round(10/h)):
            X=X-h*X**3+sqrt(h)*rng.standard_normal(R);big|=~(np.abs(X)<1e6);X[big]=0
    print('D05 h',h,'diverged fraction by t=10',big.mean(),'P(|X0|>sqrt(2/h))',2*stats.norm.sf(sqrt(2/h)/3),'EX2 of survivors',(X[~big]**2).mean())
# tamed
for h in (.2,.1,.05):
    R=200000;X=3*rng.standard_normal(R)
    for _ in range(round(10/h)): f=-X**3;X=X+h*f/(1+h*np.abs(f))+sqrt(h)*rng.standard_normal(R)
    print('tamed',h,(X**2).mean(),(X**2).std()/sqrt(R))
# D14 EM on dM=M^2 dB
for h in (.1,.01,.001):
    out=[]
    for _ in range(5):
        R=40000;M=np.ones(R)
        with np.errstate(all='ignore'):
            for _ in range(round(1/h)): M=M+M*M*sqrt(h)*rng.standard_normal(R)
        out.append((round(float(np.mean(M)),4) if np.isfinite(M).all() else 'nonfinite %d'%(~np.isfinite(M)).sum(),round(float(np.mean(M[np.abs(M)<1e3])),3)))
    print('D14 h',h,out)
