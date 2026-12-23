import functools;print=functools.partial(print,flush=True)

import numpy as np
from scipy import integrate, optimize, stats
rng=np.random.default_rng(7)
# first passage: Brownian bridge; discretisation bias
def fpt(cc,mu,Tm,h,br,M=100000):
    x=np.zeros(M);al=np.ones(M,bool);sv=np.ones(M)
    for _ in range(int(round(Tm/h))):
        y=x+mu*h+np.sqrt(h)*rng.normal(size=M);hit=y>=cc
        if br: hit|=rng.random(M)<np.exp(-2*np.maximum(cc-x,0)*np.maximum(cc-y,0)/h)
        al&=~hit;x=y
    return 1-al.mean()
Fx=lambda t,c,m:1-(stats.norm.cdf((c-m*t)/np.sqrt(t))-np.exp(2*m*c)*stats.norm.cdf((-c-m*t)/np.sqrt(t)))
print("FPT c=2,mu=1,t=3",Fx(3,2,1),"bridge",fpt(2,1,3,.05,1),"raw .04,.01",[Fx(3,2,1)-fpt(2,1,3,q,0) for q in (.04,.01)])
print("FPT c=1,mu=-.5,t=8",Fx(8,1,-.5),fpt(1,-.5,8,.05,1))
# CIR killing MC
k_,m_,et,x0,Tm=1.,1.,.8,.5,1.5;M=200000;h=.0025;x=np.full(M,x0);I=np.zeros(M)
for _ in range(int(Tm/h)):
    y=np.maximum(x,0);xn=x+k_*(m_-y)*h+et*np.sqrt(y*h)*rng.normal(size=M);I+=.5*h*(y+np.maximum(xn,0));x=xn
gm=np.sqrt(k_**2+2*et**2);E=np.exp(gm*Tm)-1;den=(gm+k_)*E+2*gm
print("CIR",np.exp(-I).mean(),(2*gm*np.exp((k_+gm)*Tm/2)/den)**(2*k_*m_/et**2)*np.exp(-2*E/den*x0))
