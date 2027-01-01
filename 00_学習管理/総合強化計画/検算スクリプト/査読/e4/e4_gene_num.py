import functools;print=functools.partial(print,flush=True)

import numpy as np, scipy.sparse as ss, scipy.sparse.linalg as sla
from scipy import stats, integrate, optimize, linalg, special
import mpmath as mp
REF=[0]
def null(Q):  # Q: generator columns (dp/dt=Q p)
    Q=ss.csc_matrix(Q); n=Q.shape[0]
    j=REF[0]; keep=np.r_[0:j,j+1:n]
    x=np.empty(n); x[j]=1; x[keep]=sla.spsolve(ss.csc_matrix(Q[keep][:,keep]),-Q[keep][:,[j]].toarray().ravel())
    return x/x.sum()
def tele(kon,koff,ks,d,N):
    I=[];J=[];V=[]
    def add(i,j,r): I.extend([j,i]);J.extend([i,i]);V.extend([r,-r])
    for g in (0,1):
        for n in range(N):
            i=g*N+n
            add(i,(1-g)*N+n,kon if g==0 else koff)
            if g and n<N-1: add(i,i+1,ks)
            if n: add(i,i-1,d*n)
    return ss.csc_matrix((V,(I,J)),shape=(2*N,2*N))
def pb(n,a,b,r): return float(mp.rf(a,n)/mp.rf(a+b,n)*mp.mpf(r)**n/mp.factorial(n)*mp.hyp1f1(a+n,a+b+n,-r))
p=null(tele(.5,1.5,20,1,130)); pn=p[:130]+p[130:]; n=np.arange(130)
f=np.array([pb(i,.5,1.5,20) for i in n]); print("telegraph maxerr",abs(pn-f).max(),"mean",(n*pn).sum(),"F",((n**2*pn).sum()-(n*pn).sum()**2)/(n*pn).sum())
print("pgf z=.3",(pn*.3**n).sum(), float(mp.hyp1f1(.5,2,20*(.3-1))))
for z in (.3,): pass
f=np.array([pb(i,.3,.3,30) for i in range(80)])
print("Ex2.6 modes",[i for i in range(80) if (i==0 or f[i]>f[i-1]) and (i==79 or f[i]>f[i+1])],"P0",f[0],"P15",f[15],"mean",(np.arange(80)*f).sum())
for ko in (10,100,1000):
    f=np.array([pb(i,2.,ko,3.*ko) for i in range(100)]); print("NB limit",ko,abs(f-stats.nbinom.pmf(np.arange(100),2.,1/4)).max())
# burst CME direct -> NB
N=150;a=2.;bb=3.;q=bb/(1+bb)
def burst(c,a,bb,N):
    q=bb/(1+bb);Q=np.zeros((N,N))
    for m in range(N):
        for j in range(1,N-m):
            r=a*c(m)*q**j/(1+bb); Q[m+j,m]+=r;Q[m,m]-=r
        if m: Q[m-1,m]+=m;Q[m,m]-=m
    return Q
p=null(burst(lambda m:1,a,bb,N)); print("burst CME=NB",abs(p-stats.nbinom.pmf(np.arange(N),a,1/(1+bb))).max())
for nm,c in (("pos",lambda m:.2+m**4/(12.**4+m**4)),("neg",lambda m:1/(1+(m/6.)**2)+.1)):
    p=null(burst(c,4.,2.,N)); q=2/3; g=[1.]
    for m in range(N-1): g.append(g[-1]*q*(m+4.*c(m))/(m+1))
    g=np.array(g);g/=g.sum(); print("Prop2.9",nm,abs(p-g).max())
# time-dependent birth-death vs pgf (n0=5)
N=80;k,d,t=7.,1.3,.6
Q=np.zeros((N,N))
for m in range(N):
    if m<N-1:Q[m+1,m]+=k;Q[m,m]-=k
    if m:Q[m-1,m]+=d*m;Q[m,m]-=d*m
p0=np.zeros(N);p0[5]=1;pt=linalg.expm(Q*t)@p0;z=.37
print("Thm2.1 num",(pt*z**np.arange(N)).sum(),(1+(z-1)*np.exp(-d*t))**5*np.exp(k/d*(z-1)*(1-np.exp(-d*t))))
# Prop1.4 nonlinear: 0->X (k), 2X->0 (c n(n-1)/2), X->3X  ; moments derivative
N=200;c=.05;e=.2
nn=np.arange(N);w=np.array([k*np.ones(N),c*nn*(nn-1)/2,e*nn]);nu=np.array([1,-2,2])
p=stats.poisson.pmf(nn,20);dp=np.zeros(N)
for r in range(3):
    fl=w[r]*p; dp-=fl; s=np.roll(fl,nu[r]); dp+=s
m=(nn*p).sum();dm=(nn*dp).sum();dv=(nn**2*dp).sum()-2*m*dm
Sw=nu@w; cov=((Sw*nn*p).sum()-(Sw*p).sum()*m); print("Prop1.4",dm,(Sw*p).sum(),dv,2*cov+((nu**2)@(w@p)))
# protein 2-stage -> NB when dm>>dp
km,dm,kp,dp_=30.,15.,45.,1.   # b=3, a=30? keep small
km=2.*1;
M,NP=12,80
I=[];J=[];V=[]
def add(i,j,r): I.extend([j,i]);J.extend([i,i]);V.extend([r,-r])
km=2.;dm=50.;kp=150.
for mm in range(M):
    for x in range(NP):
        i=mm*NP+x
        if mm<M-1 and mm<5: add(i,i+NP,km)
        if mm: add(i,i-NP,dm*mm)
        if x<NP-1 and mm: add(i,i+1,kp*mm)
        if x: add(i,i-1,x*1.)
p=null(ss.csc_matrix((V,(I,J)),shape=(M*NP,M*NP))).reshape(M,NP).sum(0)
xx=np.arange(NP);mu=(xx*p).sum();print("2-stage mean",mu,"F",((xx**2*p).sum()-mu**2)/mu,"formula",km*kp/dm,1+kp/(dm+1),"maxdiff NB",abs(p-stats.nbinom.pmf(xx,km,1/4)).max(),"max p",p.max())
# continuous feedback: J=0 residual, modes
def dens(x,a,b,nH,K,e): return x**(a*e-1)*np.exp(-x/b)*(1+(x/K)**nH)**(a/nH)
A=(10.,5.,4.,30.,.2)
for x in (3.,20.,60.):
    I_=integrate.quad(lambda y:A[0]*(A[4]+y**4/(30.**4+y**4))*dens(y,*A)*np.exp(-(x-y)/5),0,x,limit=300)[0]
    print("Thm2.8 J/p x",x,(I_-x*dens(x,*A))/(x*dens(x,*A)))
g=np.linspace(.01,150,2000001);l=np.log(dens(g,*A));i=np.where((l[1:-1]>l[:-2])&(l[1:-1]>l[2:]))[0];print("modes",g[i+1])
# Schlogl-like table
L=lambda x:.05+2*x*x/(1+x*x)
fp=[optimize.brentq(lambda x:L(x)-x,*br) for br in ((0,.3),(.3,1.2),(1.2,3))];print("fps",fp)
SC=lambda a_,b_:integrate.quad(lambda y:np.log(y/L(y)),a_,b_,epsabs=1e-13)[0]
SF=lambda a_,b_:integrate.quad(lambda y:2*(y-L(y))/(y+L(y)),a_,b_,epsabs=1e-13)[0]
print("lowhigh",SC(fp[0],fp[1]),SF(fp[0],fp[1]),"highlow",SC(fp[2],fp[1]),SF(fp[2],fp[1]))
dS=SC(fp[0],fp[1])-SF(fp[0],fp[1]);print("rate ratio 200,2000",np.exp(200*dS),np.exp(2000*dS))
def logT(Om):  # MFPT from fp0 to fp2, log-scaled
    a0,b0=int(round(fp[0]*Om)),int(round(fp[2]*Om))
    n=np.arange(b0+1);lam=Om*L(n/Om);mu=n*1.
    lp=np.concatenate([[0],np.cumsum(np.log(lam[:-1])-np.log(mu[1:]))])
    cum=np.logaddexp.accumulate(lp)
    return special.logsumexp((cum-lp-np.log(lam))[a0:b0])
print("slope",(logT(800)-logT(400))/400,(logT(1600)-logT(800))/800)
# toggle fixed points for several n
def cnt(nH,al):
    h=lambda u:al/(1+(al/(1+u**nH))**nH)-u
    u=np.unique(np.concatenate([np.logspace(-8,np.log10(al*1.01),400001)]));s=np.sign(h(u));return int((s[1:]*s[:-1]<0).sum())
for nH in (1.2,1.5,2.,2.5,3.,4.,6.):
    ac=nH*(nH-1)**(-(nH+1)/nH);print("toggle",nH,"ac",round(ac,4),[cnt(nH,ac*q_) for q_ in (.8,.98,1.02,1.2,2)])
print("toggle n=1",[cnt(1.,q_) for q_ in (.5,3,50)])
# Kramers 1D: V=x^4/4-x^2/2
Vv=lambda x:x**4/4-x**2/2
for D in (.05,.03,.02):
    y=np.linspace(-2,1,200001);h=y[1]-y[0];inn=np.cumsum(np.exp(-Vv(y)/D))*h
    T=(np.exp(Vv(y)/D)*inn)[y>=-1].sum()*h/D;print("Kramers k*T",D,np.sqrt(2*1)/(2*np.pi)*np.exp(-.25/D)*T)
# snapshot distr under const division: lineage with rate 2g; mean & F
N=150;k=20.;g=1.
def lin(rate):
    Q=np.zeros((N,N))
    for m in range(N):
        if m<N-1:Q[m+1,m]+=k;Q[m,m]-=k
        Q[:m+1,m]+=rate*stats.binom.pmf(np.arange(m+1),m,.5);Q[m,m]-=rate
    p=null(Q);x=np.arange(N);mu=(x*p).sum();return p,mu,((x**2*p).sum()-mu**2)/mu
pS,m1,F1=lin(2*g); N=400;_,m2,F2=lin(g);print("snap",m1,F1,"forward",m2,F2)
# direct: PBE growth: dn=L n - g n +2 g K n ; leading eigenvalue
N=150
Q=np.zeros((N,N))
for m in range(N):
    if m<N-1:Q[m+1,m]+=k;Q[m,m]-=k
    Q[:m+1,m]+=2*g*stats.binom.pmf(np.arange(m+1),m,.5);Q[m,m]-=g
ev,vec=np.linalg.eig(Q);i=np.argmax(ev.real);v=vec[:,i].real;v/=v.sum();print("PBE Lambda",ev[i],"vs lineage(2g) maxdiff",abs(v-pS).max())
# exclusive toggle without cooperativity: bimodal?
G=50
REF[0]=10*G
def excl(gm,d,a0,a1):
    I=[];J=[];V=[]
    idx=lambda s,x,y:s*G*G+x*G+y
    def add(i,j,r): I.extend([j,i]);J.extend([i,i]);V.extend([r,-r])
    for s in range(3):
        for x in range(G):
            for y in range(G):
                i=idx(s,x,y)
                if s!=2 and x<G-1:add(i,idx(s,x+1,y),gm)
                if s!=1 and y<G-1:add(i,idx(s,x,y+1),gm)
                if x:add(i,idx(s,x-1,y),d*x)
                if y:add(i,idx(s,x,y-1),d*y)
                if s==0 and x:add(i,idx(1,x-1,y),a0*x)
                if s==0 and y:add(i,idx(2,x,y-1),a0*y)
                if s==1 and x<G-1:add(i,idx(0,x+1,y),a1)
                if s==2 and y<G-1:add(i,idx(0,x,y+1),a1)
    return null(ss.csc_matrix((V,(I,J)),shape=(3*G*G,3*G*G))).reshape(3,G,G).sum(0)
P=excl(15.,1.,1.,.2);df=np.array([np.trace(P,offset=o) for o in range(-G+1,G)]);o=np.arange(-G+1,G)
print("excl toggle P(A-B) at -20,-10,0,10,20",[df[o==q_][0] for q_ in (-15,-8,0,8,15)])
