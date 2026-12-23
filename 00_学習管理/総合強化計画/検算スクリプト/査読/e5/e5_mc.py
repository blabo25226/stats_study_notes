# E5 review: Monte Carlo (value +- standard error vs theory). seed fixed.
import numpy as np
from math import gamma, sqrt, exp, pi, sin
rng=np.random.default_rng(20261224)
def rep(tag,smp,th):
    m=smp.mean(); se=smp.std()/sqrt(len(smp)); print(f"{tag:46s} {m:9.4f} +- {se:.4f}  theory {th:9.4f}  z={(m-th)/se:+.2f}")
# S1 ex2.6 burst: perfect sampling through shot-noise series
kb,g,m=1.7,.8,2.; M=100000; n=rng.poisson(kb*40/g,M); X=np.zeros(M)
idx=np.repeat(np.arange(M),n); X=np.bincount(idx,weights=rng.exponential(m,len(idx))*np.exp(-g*rng.uniform(0,40/g,len(idx))),minlength=M)
rep("S1 burst mean",X,kb*m/g); rep("S1 burst var",(X-X.mean())**2,kb*m*m/g); rep("S1 burst E e^{-X}",np.exp(-X),(1+m)**(-kb/g))
# S1 ex8.1 telegraph PDMP
u,v=.6,1.7; M=60000; y=np.full(M,.5); I=np.zeros(M,int); t=np.zeros(M); T=14.
act=np.ones(M,bool)
while act.any():
    dt=rng.exponential(1/np.where(I==0,u,v)); dt=np.minimum(dt,T-t); tar=I.astype(float)
    y=np.where(act,tar+(y-tar)*np.exp(-dt),y); t=np.where(act,t+dt,t); act=t<T-1e-12; I=np.where(act,1-I,I)
rep("S1 PDMP mean",y,u/(u+v)); rep("S1 PDMP E y^2",y*y,u*(u+1)/((u+v)*(u+v+1))); rep("S1 PDMP E y^3",y**3,u*(u+1)*(u+2)/((u+v)*(u+v+1)*(u+v+2)))
rep("S1 PDMP P(ON)",(I==1)*1.,u/(u+v))
# S1 lemma3.1 / ex 3.4 fBm
for H in(.3,.7):
    N=512; tt=np.arange(1,N+1)/N; R=.5*(tt[:,None]**(2*H)+tt[None]**(2*H)-abs(tt[:,None]-tt[None])**(2*H))
    B=np.linalg.cholesky(R+1e-14*np.eye(N))@rng.normal(size=(N,4000)); B=np.vstack([np.zeros(4000),B]); d=np.diff(B,axis=0)
    rep(f"S1 fBm QV H={H}",(d**2).sum(0),N**(1-2*H)); p=1/H
    rep(f"S1 fBm 1/H-var H={H}",(abs(d)**p).sum(0),2**(p/2)*gamma((p+1)/2)/sqrt(pi)); rep(f"S1 left Riemann H={H}",(B[:-1]*d).sum(0),.5*(1-N**(1-2*H)))
# S1 8.2: E[E_t], E_t=(t/S_1)^beta , Kanter sampling of one-sided stable
be=.6; U=rng.uniform(0,pi,400000); E=rng.exponential(size=400000)
S=(np.sin(be*U)/np.sin(U)**(1/be))*(np.sin((1-be)*U)/E)**((1-be)/be); rep("S1 E[E_t] t=2",(2/S)**be,2**be/gamma(1+be))
# S1 GLE embedding, double well, equipartition + <x^2>
M=20000; h=.005; m_,kT,c,l=.7,.5,1.5,2.; x=rng.normal(size=M); vv=rng.normal(size=M)*sqrt(kT/m_); z=rng.normal(size=M)*sqrt(kT*c); r=exp(-l*h)
for _ in range(4000):
    vv+=.5*h*(x-x**3+z)/m_; x+=.5*h*vv; z=r*z-c*vv*(1-r)/l+sqrt(kT*c*(1-r*r))*rng.normal(size=M); x+=.5*h*vv; vv+=.5*h*(x-x**3+z)/m_
gq=np.linspace(-4,4,8001); w=np.exp(-(gq**4/4-gq**2/2)/kT); rep("S1 GLE m v^2/kT",m_*vv**2/kT,1.); rep("S1 GLE <x^2>",x*x,(gq**2*w).sum()/w.sum()); rep("S1 GLE <z^2>/kTc",z*z/(kT*c),1.)
# S2 centre of mass
N,th,s,T,h=20,1.,.7,3.,.01; X=rng.normal(size=(20000,N))*.5
for _ in range(300): X+=-th*(X-X.mean(1,keepdims=True))*h+s*sqrt(h)*rng.normal(size=X.shape)
rep("S2 centre-of-mass var*N",N*X.mean(1)**2,.25+s*s*T)
# S2 linear BSDE by Girsanov weight
a,b,c=.3,.7,.5; WT=rng.normal(size=1000000); rep("S2 BSDE Y0",WT*np.exp(a+b*WT-b*b/2),b*exp(a));
# S2 reflected BM local time with exact bridge minimum
h=.01; M=100000; W=np.zeros(M); L=np.zeros(M)
for _ in range(100):
    dW=sqrt(h)*rng.normal(size=M); mn=W+.5*(dW-np.sqrt(dW**2-2*h*np.log(rng.random(M)))); L=np.maximum(L,-mn); W+=dW
rep("S2 E l_1 (exact minimum)",L,sqrt(2/pi)); rep("S2 E|W| = E(W+l)",W+L,sqrt(2/pi))
# S2 reverse-time OU,
M=200000; T=1.;n=1000;h=T/n; v0=4.; var=lambda t:v0*exp(-2*t)+(1-exp(-2*t))/2; Y=sqrt(var(T))*rng.normal(size=M)
for i in range(n):
    t=T-i*h; Y+=(Y-Y/var(t))*h+sqrt(h)*rng.normal(size=M)
rep("S2 reverse OU end var",Y*Y,v0)
# S2 skew BM random walk alpha=.7: P(X>0), E X
al=.7; M=40000;n=2500; X=np.zeros(M,int)
for _ in range(n):
    r=rng.random(M); X+=np.where(X==0,np.where(r<al,1,-1),np.where(r<.5,1,-1))
X=X+0.; rep("S2 skew P(X>0)/(P(X!=0))",(X[X!=0]>0)*1.,al); rep("S2 skew E X",X/sqrt(n),(2*al-1)*sqrt(2/pi))
# S2 reset MFPT with Brownian-bridge crossing correction
D=r_=x_r=1.; M=40000;h=.002; X=np.full(M,1.); tau=np.zeros(M); al_=np.ones(M,bool); t=0
while al_.any() and t<40:
    i=np.where(al_)[0]; Xn=X[i]+sqrt(2*D*h)*rng.normal(size=len(i)); hit=(Xn<=0)|(rng.random(len(i))<np.exp(-X[i]*np.maximum(Xn,0)/(D*h)))
    t+=h; tau[i[hit]]=t-h/2; al_[i[hit]]=False; rs=rng.random(len(i))<r_*h; X[i]=np.where(rs,x_r,Xn)
rep("S2 reset MFPT",tau,exp(1)-1)
# S2 sticky BM boundary condition: lattice chain. mu f'(0)=f''(0)/2 ; hold time at 0 ; E[time at 0]
# with drift -d on (0,inf): stationary atom p0 : mu p0 = p(0+)/2 -> p0 = 1/(1+mu/d)... check by lattice birth-death chain
dl=.01; muS=.8; dr=1.; K=2000; up=np.full(K,.5/dl**2-dr/(2*dl)); dn=np.full(K,.5/dl**2+dr/(2*dl)); up[0]=muS/dl
pi_=np.cumprod(np.r_[1,up[:-1]/dn[1:]]); pi_/=pi_.sum();
# X_t=l/2 part: stationarity gives 0=E[dX]= mu P(0) - d P(X>0)
print("S2 sticky atom lattice",pi_[0],"theory from SDE: mu P0 = d(1-P0) ->",dr/(dr+muS))
# X Cox score variance
Mr,n=3000,60; U1=np.zeros(Mr);J=np.zeros(Mr); b0=.8
for q in range(Mr):
    Z=rng.normal(size=n); T_=rng.exponential(np.exp(-b0*Z)); C=rng.exponential(1.2,n); X=np.minimum(T_,C); d=T_<=C; o=np.argsort(-X); Z=Z[o]; d=d[o]; e=np.exp(b0*Z)
    s0=np.cumsum(e); s1=np.cumsum(e*Z); s2=np.cumsum(e*Z*Z); U1[q]=(d*(Z-s1/s0)).sum(); J[q]=(d*(s2/s0-(s1/s0)**2)).sum()
rep("X Cox score mean",U1,0.); rep("X Cox score var - info",U1**2-J,0.)
