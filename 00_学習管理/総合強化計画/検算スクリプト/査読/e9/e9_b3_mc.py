"""E9: B3 Monte Carlo checks. seed fixed. usage: python e9_b3_mc.py [part]"""
import numpy as np, sys
from scipy import integrate, optimize
part=sys.argv[1] if len(sys.argv)>1 else 'all'; rng=np.random.default_rng(909)
def cox1(Y,d,Z,it=8):
    o=np.argsort(Y); d=d[o]; Z=Z[o]; b=0.
    for _ in range(it):
        w=np.exp(b*Z); c=lambda a:np.cumsum(a[::-1])[::-1]
        s0,s1,s2=c(w),c(w*Z),c(w*Z*Z); E=s1/s0; g=(d*(Z-E)).sum(); I=(d*(s2/s0-E*E)).sum(); b+=g/I
    w=np.exp(b*Z); s0=np.cumsum(w[::-1])[::-1]; return b,I,Y[o],d,s0
if part in('all','a'):
    # Andersen-Gill asymptotic variances: beta-hat and Breslow
    be,tau,n,R,t0=.7,2.,400,1500,.8; S=lambda t,z:np.exp(-t*np.exp(be*z))*(1-t/3)
    s=lambda k,t:sum(.5*S(t,z)*z**k*np.exp(be*z) for z in(0,1))
    e=lambda t:s(1,t)/s(0,t); v=lambda t:s(2,t)/s(0,t)-e(t)**2
    Sig=integrate.quad(lambda t:v(t)*s(0,t),0,tau)[0]; q=integrate.quad(e,0,t0)[0]; a=integrate.quad(lambda t:1/s(0,t),0,t0)[0]
    B=[];L=[];II=[]
    for _ in range(R):
        Z=rng.integers(0,2,n)*1.; T=rng.exponential(size=n)*np.exp(-be*Z); C=np.minimum(rng.uniform(0,3,n),tau); Y=np.minimum(T,C); d=(T<=C)*1.
        b,I,y,dd,s0=cox1(Y,d,Z); B.append(b);II.append(I/n);L.append((dd/s0)[y<=t0].sum())
    print('n Var(beta)',n*np.var(B),'theory',1/Sig,' I/n',np.mean(II),Sig); print('n Var(Breslow)',n*np.var(L),'theory',a+q*q/Sig,' first term only',a,' rel MCSE',np.sqrt(2/R),flush=True)
    # non-PH: HR 1 before t=1, .4 after
    def lim(cens):
        h=lambda t,z:1. if (z==0 or t<1) else .4; H=lambda t,z:t if (z==0 or t<1) else 1+.4*(t-1); r=lambda t,z:.5*np.exp(-H(t,z))
        ev=lambda b:integrate.quad(lambda t:r(t,1)*h(t,1)-r(t,1)*np.exp(b)/(r(t,1)*np.exp(b)+r(t,0))*(r(t,1)*h(t,1)+r(t,0)),0,cens,points=[1])[0]; return optimize.brentq(ev,-3,1)
    for c in (1.5,4.):
        n=60000; Z=rng.integers(0,2,n)*1.; E_=rng.exponential(size=n); T=np.where((Z==0)|(E_<1),E_,1+(E_-1)/.4); Y=np.minimum(T,c); print('non-PH limit cens',c,'P13 eq',lim(c),'sim',cox1(Y,(T<=c)*1.,Z)[0],flush=True)
    # log-rank under local alternatives: w=1 and w=I(t>.5), gamma=3 I(t>.5)
    n,R=2000,1200; gam=3.; hz=np.exp(gam/np.sqrt(n)); W=[]
    G=lambda t:1-t/2.5
    for _ in range(R):
        g=np.arange(n)%2; E_=rng.exponential(size=n); T=np.where((g==0)|(E_<.5),E_,.5+(E_-.5)/hz); C=rng.uniform(0,2.5,n); Y=np.minimum(T,C); d=T<=C
        o=np.argsort(Y); g_=g[o]; d_=d[o]; y=Y[o]; Y1=np.cumsum(g_[::-1])[::-1]; Yt=np.arange(n,0,-1); x=d_*(g_-Y1/Yt); W.append([x.sum(),x[y>.5].sum()])
    W=np.array(W)/np.sqrt(n); pi=lambda t:.25*np.exp(-t)*G(t); m2=integrate.quad(pi,.5,2.5)[0]; m1=integrate.quad(pi,0,2.5)[0]
    print('logrank mean',W.mean(0),'theory',gam*m2,gam*m2,' var',W.var(0),'theory',m1,m2,'SE',W.std(0)/np.sqrt(R),flush=True)
if part in('all','b'):
    # KM bias n=8 and plain CI at the tail
    n,R=8,200000; t0=1.6; T=rng.exponential(size=(R,n)); C=rng.exponential(1.5,(R,n)); Y=np.minimum(T,C); o=np.argsort(Y,1); y=np.take_along_axis(Y,o,1); d=np.take_along_axis(T<=C,o,1)
    f=np.where(d&(y<=t0),1-1/np.arange(n,0,-1),1.); S=f.prod(1); S0=np.where(y[:,-1]<t0,0.,S); se=S.std()/np.sqrt(R)
    print('KM bias const ext',S.mean()-np.exp(-t0),' zero ext',S0.mean()-np.exp(-t0),'se',se,flush=True)
    NAb=(np.where(d&(y<=t0),1/np.arange(n,0,-1),0).sum(1)).mean(); pr=integrate.quad(lambda u:1-(1-np.exp(-u*(1+1/1.5)))**n,0,t0)[0]; print('E[NA]',NAb,'int P(Y>0)dLam',pr,'Lam',t0)
    # Euler bias of first passage, mean x0/mu=1
    for dt in (.04,.01,.0025):
        N=60000 if dt>.003 else 20000; x=np.ones(N); tt=np.zeros(N); al=np.arange(N); k=0
        while len(al):
            k+=1; x=x-dt+np.sqrt(dt)*rng.standard_normal(len(x)); h=x<=0; tt[al[h]]=k*dt; al=al[~h]; x=x[~h]
        print('Euler dt',dt,'bias/sqrt(dt)',(tt.mean()-1)/np.sqrt(dt),'+-',tt.std()/np.sqrt(N*dt),'BGK 0.5826',flush=True)
if part in('all','c'):
    from sklearn.isotonic import isotonic_regression
    r=[]
    ns=(200,800,3200,12800)
    for n in ns:
        e=[]
        for _ in range(500):
            C=np.sort(rng.uniform(0,2,n)); D=(rng.exponential(size=n)<=C)*1.; F=isotonic_regression(D); e.append(F[np.searchsorted(C,.7)-1]-(1-np.exp(-.7)))
        r.append(np.std(e))
    print('current status sd',r,'slope',np.polyfit(np.log(ns),np.log(r),1)[0],flush=True)
    # ties: Breslow vs Efron
    be=1.; res=[]
    for _ in range(300):
        n=300; Z=rng.integers(0,2,n)*1.; T=np.ceil(rng.exponential(size=n)*np.exp(-be*Z)/.5); u=np.unique(T);
        def score(b,ef):
            w=np.exp(b*Z); s=0
            for q in u:
                R_=T>=q; D=T==q; m=D.sum(); l=np.arange(m)/m if ef else np.zeros(m); a0,a1=w[R_].sum(),(w*Z)[R_].sum(); d0,d1=w[D].sum(),(w*Z)[D].sum(); s+=Z[D].sum()-((a1-l*d1)/(a0-l*d0)).sum()
            return s
        res.append([optimize.brentq(lambda b:score(b,e),-2,4) for e in(False,True)])
    print('ties: Breslow, Efron mean (true 1)',np.mean(res,0),np.std(res,0)/np.sqrt(300))
