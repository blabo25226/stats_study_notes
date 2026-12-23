
import numpy as np
from scipy import integrate, optimize, stats
rng=np.random.default_rng(7)
# PDMP negative feedback vs Thm 2.8 : a=10,b=5,nH=2,K=20,eps=.1 (dp=1); thinning
a,b,nH,K,e=10.,5.,2.,20.,.1
c=lambda x:1/(1+(x/K)**nH)+e
M=200000;x=np.full(M,20.);t=np.zeros(M);Tend=12.;act=np.ones(M,bool);rm=a*(1+e)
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
    s=np.sqrt(s2);M=40000;x=np.full(M,.5);h=1e-3
    for _ in range(6000):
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
M=400000;tau=np.array([0,1.,3.]);h=.01;nT=int(5/h);g=rng.random(M)<gb;cnt=np.zeros((M,nT),np.int8)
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
# first passage: Brownian bridge; discretisation bias
def fpt(cc,mu,Tm,h,br,M=200000):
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
r=np.array([fg(4000) for _ in range(200)]);print("Fine-Gray b=.5: IPCW",r[:,0].mean(),r[:,0].std()/200**.5,"no weight",r[:,1].mean())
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
