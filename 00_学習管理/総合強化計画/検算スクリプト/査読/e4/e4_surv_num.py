
import numpy as np, time
from scipy import optimize, integrate, stats
rng=np.random.default_rng(20261224)
def se(v): return v.std()/np.sqrt(len(v))
# (A) small n so that the bias is visible: n=3, alpha=1, cens .5, t=1
for n,R in ((3,2000000),(30,200000)):
    T=rng.exponential(size=(R,n));C=rng.exponential(2,size=(R,n));X=np.minimum(T,C);D=T<=C
    o=np.argsort(X,1);X=np.take_along_axis(X,o,1);D=np.take_along_axis(D,o,1);Y=n-np.arange(n)
    ev=D&(X<=1);A=(ev/Y).sum(1);Ast=np.minimum(X[:,-1],1.);S=np.where(ev,1-1/Y,1.).prod(1)
    V2=(ev/Y**2).sum(1);pr=np.zeros(R);prev=np.zeros(R)
    for j in range(n):
        e=np.minimum(X[:,j],1);pr+=(e-prev)/Y[j];prev=e
    M=A-Ast;q=np.exp(-Ast)
    bias=-integrate.quad(lambda s:(1-np.exp(-1.5*s))**n,0,1)[0]
    print(f"n={n} E[A-A*]={M.mean():.5f}({se(M):.5f}) Var={M.var():.5f} E[opt]={V2.mean():.5f} E[pred]={pr.mean():.5f} E[A]-1={A.mean()-1:.5f} theory={bias:.5f}")
    print(f"   E[S/S*]-1={(S/q).mean()-1:.5f}({se(S/q):.5f}) E[S]-S={S.mean()-np.exp(-1):.5f}({se(S):.5f}) VarS={S.var():.5f} S2VarA={np.exp(-2)*M.var():.5f}")
# Type II censoring n=6,r=3 : E[A - A*] at t=1
n,r=6,3;R=1000000;T=np.sort(rng.exponential(size=(R,n)),1);Y=n-np.arange(n);tc=T[:,r-1]
A=((T[:,:r]<=1)/Y[:r]).sum(1);M=A-np.minimum(tc,1);print("TypeII",M.mean(),se(M),"var",M.var(),"opt",((T[:,:r]<=1)/Y[:r]**2).sum(1).mean())
# dependent censoring: gamma frailty shared th=1, alpha=1, cens hazard 1: crude cumulative hazard = log(1+2t)/2 vs true log(1+t)
N=2000000;W=rng.exponential(size=N);T=rng.exponential(size=N)/W;C=rng.exponential(size=N)/W;X=np.minimum(T,C);D=T<=C;o=np.argsort(X);X=X[o];D=D[o]
A=np.cumsum(D/(N-np.arange(N)));i=np.searchsorted(X,1.)-1;print("dep cens NA(1)",A[i],"crude",np.log(3)/2,"net",np.log(2))
# logrank var
R=200000;n1,n2=20,30;n=50;T=rng.exponential(size=(R,n));C=rng.exponential(2,size=(R,n));X=np.minimum(T,C);D=T<=C;g=np.r_[np.ones(n1),np.zeros(n2)]
o=np.argsort(X,1);D=np.take_along_axis(D,o,1);G=g[o];Y=n-np.arange(n);Y1=np.cumsum(G[:,::-1],1)[:,::-1]
Z=(D*(G-Y1/Y)).sum(1);Vh=(D*Y1*(Y-Y1)/Y**2).sum(1);print("logrank",Z.mean(),se(Z),Z.var(),Vh.mean())
# competing risks
R=4000;n=200;T=rng.exponential(.5,size=(R,n));cs=rng.integers(0,2,size=(R,n));C=rng.exponential(1/.3,size=(R,n));X=np.minimum(T,C);D=T<=C;o=np.argsort(X,1);X=np.take_along_axis(X,o,1);D=np.take_along_axis(D,o,1);cs=np.take_along_axis(cs,o,1);Y=n-np.arange(n)
Sall=np.cumprod(np.where(D,1-1/Y,1),1);Sm=np.c_[np.ones(R),Sall[:,:-1]];e1=D&(cs==1)&(X<=1)
print("AJ",(Sm*e1/Y).sum(1).mean(),"1-KM",1-np.where(e1,1-1/Y,1).prod(1).mean())
# Cox batch, sorted arrays
def cox(X,D,Z,b0=0.,it=8):  # batch 1-dim
    o=np.argsort(X,1);X=np.take_along_axis(X,o,1);D=np.take_along_axis(D,o,1);Z=np.take_along_axis(Z,o,1)
    cr=lambda v:np.cumsum(v[:,::-1],1)[:,::-1];b=np.full(len(X),b0)
    for _ in range(it):
        w=np.exp(b[:,None]*Z);s0=cr(w);E=cr(w*Z)/s0;V=cr(w*Z*Z)/s0-E**2;I=(D*V).sum(1);b=b+(D*(Z-E)).sum(1)/I
    w=np.exp(b[:,None]*Z);s0=cr(w);E=cr(w*Z)/s0;V=cr(w*Z*Z)/s0-E**2;I=(D*V).sum(1)
    return b,I,X,D,Z,w,s0,E
R=6000;n=200;Z=rng.normal(size=(R,n));T=rng.exponential(size=(R,n))*np.exp(-.7*Z);C=rng.exponential(2,size=(R,n))
b,I,X,D,Zs,w,s0,E=cox(np.minimum(T,C),T<=C,Z);print("Cox mean",b.mean(),"var",b.var(),"E 1/I",(1/I).mean())
e=D&(X<=.5);A0=(e/s0).sum(1);q=(e*E/s0).sum(1);vh=(e/s0**2).sum(1)+q*q/I;print("Breslow",A0.mean(),A0.var(),vh.mean())
# (G) population beta*: binary Z, X~N(0,1), r=2
nd,wt=np.polynomial.hermite_e.hermegauss(150);wt=wt/wt.sum();W=np.exp(nd)
def bstar(tau):
    g=np.concatenate([np.linspace(0,min(tau,1),20001),np.logspace(0,3.5,40001)[1:]]) if tau>1 else np.linspace(0,tau,20001)
    S0=np.array([(wt*np.exp(-W*a)).sum() for a in g]);S1=np.array([(wt*np.exp(-2*W*a)).sum() for a in g])
    d0=-np.diff(S0);d1=-np.diff(S1);m0=(S0[1:]+S0[:-1])/2;m1=(S1[1:]+S1[:-1])/2
    f=lambda b:(d1-(d0+d1)*np.exp(b)*m1/(m0+np.exp(b)*m1+1e-300)).sum();return optimize.brentq(f,-1,2)
print("(G) beta* no cens",bstar(1e3),"tau=.05",bstar(.05),"tau=1",bstar(1.))
# Lin-Wei sandwich under misspecification
R=4000;n=400;Z=rng.integers(0,2,size=(R,n)).astype(float);XX=rng.normal(size=(R,n))*2;T=rng.exponential(size=(R,n))/np.exp(1.5*Z*(rng.random((R,n))<.5)+XX);C=rng.exponential(3,size=(R,n))
b,I,X,D,Zs,w,s0,E=cox(np.minimum(T,C),T<=C,Z)
dA=D/s0;cA=np.cumsum(dA,1);cEA=np.cumsum(E*dA,1);Wi=D*(Zs-E)-w*(Zs*cA-cEA);sand=(Wi**2).sum(1)/I**2
print("sandwich: var",b.var(),"1/I",(1/I).mean(),"sandwich",sand.mean(),"sumW",abs(Wi.sum(1)).max())
# Hall-Wellner coverage, tau=1, no cens rate .5, n=200
def cg(K,al=.05,m=2000,R=40000):
    u=np.linspace(0,1,m+1)[1:];mx=np.zeros(R)
    for i in range(0,R,4000):
        BM=np.cumsum(rng.normal(size=(4000,m)),1)/np.sqrt(m);BB=BM-u*BM[:,-1:];mx[i:i+4000]=abs(BB[:,u<=K]).max(1)
    return np.quantile(mx,1-al)
print("c.05(1)",cg(1.),"(table 1.358)")
sig2=integrate.quad(lambda s:np.exp(1.5*s),0,1)[0];K=sig2/(1+sig2);cK=cg(K);R=10000;n=300
T=rng.exponential(size=(R,n));C=rng.exponential(2,size=(R,n));X=np.minimum(T,C);D=T<=C;o=np.argsort(X,1);X=np.take_along_axis(X,o,1);D=np.take_along_axis(D,o,1);Y=n-np.arange(n)
S=np.cumprod(np.where(D,1-1/Y,1),1);s2=n*np.cumsum(np.where(D,1/(Y*np.maximum(Y-1,.5)),0),1);Sm=np.c_[np.ones(R),S[:,:-1]];s2m=np.c_[np.zeros(R),s2[:,:-1]];tr=np.exp(-X);ins=X<=1
bad=((abs(S-tr)>cK/np.sqrt(n)*S*(1+s2))|(abs(Sm-tr)>cK/np.sqrt(n)*Sm*(1+s2m)))&ins
print("HW K",K,"c",cK,"coverage",1-bad.any(1).mean())
# Schoenfeld: beta(t)=1 (t<.5), 0 after ; Grambsch-Therneau
R=400;n=1000;Z=rng.normal(size=(R,n));U=rng.exponential(size=(R,n));T=np.where(U*np.exp(-Z)<.5,U*np.exp(-Z),.5+(U-.5*np.exp(Z)));C=np.full((R,n),1.5)
b,I,X,D,Zs,w,s0,E=cox(np.minimum(T,C),T<=C,Z);cr=lambda v:np.cumsum(v[:,::-1],1)[:,::-1];V=cr(w*Zs*Zs)/s0-E**2
rs=np.where(V>1e-3,(Zs-E)/np.maximum(V,1e-3),0)+b[:,None]
print("GT b",b.mean(),"early",rs[D&(X<.5)].mean(),"late",rs[D&(X>=.5)].mean(),"sum r",abs((D*(Zs-E)).sum(1)).max())
