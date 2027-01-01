import functools;print=functools.partial(print,flush=True)

import numpy as np
from scipy import integrate, optimize, stats
rng=np.random.default_rng(7)
# PDMP negative feedback vs Thm 2.8 : a=10,b=5,nH=2,K=20,eps=.1 (dp=1); thinning
a,b,nH,K,e=10.,5.,2.,20.,.1
c=lambda x:1/(1+(x/K)**nH)+e
M=60000;x=np.full(M,20.);t=np.zeros(M);Tend=12.;act=np.ones(M,bool);rm=a*(1+e)
while act.any():
    i=np.where(act)[0];dt=rng.exponential(1/rm,len(i));over=t[i]+dt>=Tend
    dd=np.where(over,Tend-t[i],dt);x[i]*=np.exp(-dd);t[i]+=dd
    j=i[~over];acc=rng.random(len(j))<c(x[j])/(1+e);x[j[acc]]+=rng.exponential(b,acc.sum());act[i[over]]=False
d=lambda y:y**(a*(1+e)-1)*np.exp(-y/b)*(1+(y/K)**nH)**(-a/nH)
z0,z1,z2=[integrate.quad(lambda y:y**q*d(y),0,400,limit=400)[0] for q in (0,1,2)]
print("PDMP mean",x.mean(),z1/z0,"var",x.var(),z2/z0-(z1/z0)**2)
# telegraph SSA-free check: Phi weight simulation -> Beta moments (kon=.5,koff=1.5)
M=200000;g=rng.random(M)<.25;ph=np.full(M,.25);t=np.zeros(M);act=np.ones(M,bool)
while act.any():
    i=np.where(act)[0];dt=rng.exponential(np.where(g[i],1/1.5,1/.5));over=t[i]+dt>=15;dd=np.where(over,15-t[i],dt)
    ph[i]=g[i]+(ph[i]-g[i])*np.exp(-dd);t[i]+=dd;g[i[~over]]^=True;act[i[over]]=False
print("Phi KS vs Beta",stats.kstest(ph,'beta',args=(.5,1.5)))
# Horsthemke-Lefever: Heun (Strat) and EM (Ito), s^2=8 and 3
def pdf(s2,strat):
    xx=np.linspace(1e-4,1-1e-4,4001);w=xx*(1-xx)
    p=(1/w if strat else 1/w**2)*np.exp(-1/(s2*w));return xx,p/(p.sum()*(xx[1]-xx[0]))
for s2,strat in ((8,1),(3,1),(3,0),(1.5,0)):
    s=np.sqrt(s2);M=20000;x=np.full(M,.5);h=1e-3
    for _ in range(5000):
        dW=rng.normal(size=M)*np.sqrt(h);f=lambda y:.5-y;sg=lambda y:s*y*(1-y)
        if strat: xp=x+f(x)*h+sg(x)*dW;x=x+.5*(f(x)+f(xp))*h+.5*(sg(x)+sg(xp))*dW
        else: x=x+f(x)*h+sg(x)*dW
        x=np.clip(x,1e-6,1-1e-6)
    xx,p=pdf(s2,strat);H,ed=np.histogram(x,30,(0,1),density=True);pb=[p[(xx>=ed[i])&(xx<ed[i+1])].mean() for i in range(30)]
    l=[xx[i] for i in range(1,4000) if p[i]>p[i-1] and p[i]>=p[i+1]]
    print("HL s2",s2,"Strat" if strat else "Ito","L1",abs(H-pb).sum()/30,"modes",np.round(l,4),"pred",.5*(1-np.sqrt(max(0,1-(4/s2 if strat else 2/s2)))))
# branching process: fixed T & exponential handled exactly elsewhere; here deterministic T with binomial partition, snapshot F
# many-to-one: E[N_t]=E_fw[2^D] trivial for const rate: Poisson(gt): exp(gt). check
print("many-to-one", np.exp(1.3), (2.**rng.poisson(1.3,4000000)).mean())
# MS2 covariance: box kappa=1 on [0,T], T=2, kon=.7,koff=1.1,ks=5 , tau=0,1,3
kon,koff,ks,T=.7,1.1,5.,2.;gb=kon/(kon+koff);lam=kon+koff
M=100000;tau=np.array([0,1.,3.]);h=.01;nT=int(5/h);g=rng.random(M)<gb;cnt=np.zeros((M,nT),np.int8)
for i in range(nT):
    cnt[:,i]=rng.poisson(ks*h,M)*g;g^=rng.random(M)<np.where(g,1-np.exp(-koff*h),1-np.exp(-kon*h))
cs=np.c_[np.zeros(M),np.cumsum(cnt,1)];F=lambda t_:cs[:,int(round(t_/h))]-cs[:,int(round((t_-T)/h))]
for ta in tau:
    I2=integrate.dblquad(lambda u,v:gb*(1-gb)*np.exp(-lam*abs(ta+u-v)),0,T,0,T,epsabs=1e-7)[0]
    print("MS2 tau",ta,np.cov(F(2.),F(2.+ta))[0,1],ks*gb*max(T-ta,0)+ks**2*I2,"mean",F(2.).mean(),ks*gb*T)
# rotation OU: autocov
D,w=.5,2.;M=300000;x=rng.normal(size=(M,2))*np.sqrt(D);x0=x.copy();h=.002
for _ in range(500):x=x+h*(-x+w*np.c_[-x[:,1],x[:,0]])+np.sqrt(2*D*h)*rng.normal(size=(M,2))
print("rot cov(X1..)",x.T@x0/M,"theory",D*np.exp(-1)*np.array([[np.cos(w),-np.sin(w)],[np.sin(w),np.cos(w)]]))
