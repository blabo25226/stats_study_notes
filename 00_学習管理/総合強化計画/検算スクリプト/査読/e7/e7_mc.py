# E7: Monte Carlo checks
import numpy as np
rng=np.random.default_rng(700701)
def se(v): return f"{v.mean():.4f} +- {v.std(ddof=1)/np.sqrt(v.size):.4f}"
P=print
P("== S1")
# Riemann sums
n=2000;M=4000;dW=rng.normal(0,np.sqrt(1/n),(M,n));W=np.c_[np.zeros(M),dW.cumsum(1)]
P("left/avg/right minus W^2/2:",(W[:,:-1]*dW).sum(1).mean()-(W[:,-1]**2/2).mean(),((W[:,1:]+W[:,:-1])/2*dW-0).sum(1).mean()-(W[:,-1]**2/2).mean(),(W[:,1:]*dW).sum(1).mean()-(W[:,-1]**2/2).mean())
q=(dW**2).sum(1);P("QV var",q.var(),"theory",2/n); P("E(int W^2 dW)^2",se((W[:,:-1]**2*dW).sum(1)**2),"T^3=1"); P("int W var",(W[:,:-1].mean(1)).var(),1/3)
# RS integral of smooth f against W path exists: random tags vs left tags
f=lambda t:np.cos(3*t);tg=np.linspace(0,1,n+1);l=(f(tg[:-1])*dW).sum(1);r=(f(tg[1:])*dW).sum(1);P("smooth f: max|right-left| ",abs(l-r).max(),"; for f=W mean diff",((W[:,1:]-W[:,:-1])*dW).sum(1).mean())
# Poisson N_s dM_s
lam,T,M=2.,1.5,200000;N=rng.poisson(lam*T,M);mx=N.max();U=np.sort(np.where(np.arange(mx)<N[:,None],rng.uniform(0,T,(M,mx)),np.inf),1)
intN=np.where(np.isfinite(U),T-U,0).sum(1);P("int N dM",se(N*(N+1)/2-lam*intN),"3;  int N- dM",se(N*(N-1)/2-lam*intN),"0")
# second moment isometry for H=N_-: E int N^2 lam ds= lam( lam T^2/2+lam^2T^3/3)
P("isometry",se((N*(N-1)/2-lam*intN)**2),lam*(lam*T**2/2+lam**2*T**3/3))
# discrete-time counting process with predictable jumps p_k depending on the past: [M] vs N, <M>
M=200000;K=6;Nk=np.zeros(M);QV=np.zeros(M);PV=np.zeros(M);Mt=np.zeros(M);alt=np.zeros(M)
for k in range(K):
    p=.2+.6*(Nk%2==0);d=(rng.random(M)<p)*1.;Nk+=d;Mt+=d-p;QV+=(d-p)**2;PV+=p*(1-p);alt+=d-2*p*d+p*p
P("jumping compensator: E M^2",se(Mt**2)," E<M>=int(1-dA)dA",se(PV)," E[M]",se(QV)," formula [M]=N-2int dA dN+sum dA^2 err",abs(alt-QV).max()," E N",se(Nk))
# frailty
Z=rng.gamma(2,1/3,2000000);N=rng.poisson(Z*3);P("frailty",[(j,round(Z[N==j].mean(),4),(2+j)/6) for j in(0,1,3)])
# GW
Zg=np.ones(200000,dtype=np.int64)
for _ in range(14):Zg=rng.poisson(1.5*Zg)
w=Zg/1.5**14;P("GW mean",se(w),"var",w.var(),1.9931)
# Etemadi etc skipped; Borel-Kolmogorov
X,Y=rng.random((2,8000000));e=.005;P("BK",X[abs(X-Y)<e].mean(),X[abs(Y/X-1)<e].mean())
# Polya -> uniform ; Kakutani product
# tower counterexample: Omega={1,2,3} uniform X=1_{1}; G={1|23},H={12|3}; G&H trivial -> E=1/3
g=np.array([1,0,0.]);EG=np.array([1,0,0.]);EHG=np.array([.5,.5,0]);P("tower: E[E[X|G]|H]=",EHG," E[X|G cap H]= 1/3")
# UI without dominating: sum 1/(n log n)
nn=np.arange(2,10**6);P("sum 1/(n log n) to 1e6",(1/(nn*np.log(nn))).sum(),"p2=",1/(2*np.log(2)))
# exit time symmetric RW a=3,b=5
M=10000;S=np.zeros(M,int);tau=np.zeros(M);al=np.ones(M,bool)
while al.any(): S[al]+=2*rng.integers(0,2,al.sum())-1;tau[al]+=1;al=(S<5)&(S>-3)
P("ruin",(S==5).mean(),3/8,se(tau),15)
P("== S2")
# EM/Milstein orders GBM mu=1.5? use mu=1,s=.8
mu,s,T,M=1.,.8,1.,50000;L=9;hf=T/2**L;dW=rng.normal(0,np.sqrt(hf),(M,2**L)).astype(np.float32)
WT=dW.sum(1,dtype=np.float64);ex=np.exp((mu-s*s/2)*T+s*WT);h_=[];se_=[];sm=[];we=[]
for l in range(3,8):
    k=2**(L-l);h=k*hf;d=dW.reshape(M,-1,k).sum(2,dtype=np.float64);y=np.ones(M);z=np.ones(M)
    for i in range(d.shape[1]): y=y*(1+mu*h+s*d[:,i]);z=z*(1+mu*h+s*d[:,i]+.5*s*s*(d[:,i]**2-h))
    h_.append(h);se_.append(np.sqrt(((y-ex)**2).mean()));sm.append(np.sqrt(((z-ex)**2).mean()));we.append(abs((1+mu*h)**(T/h)-np.exp(mu)))
sl=lambda e:np.polyfit(np.log(h_),np.log(e),1)[0]
P("orders EM strong",sl(se_),"Milstein",sl(sm),"EM weak(exact mean)",sl(we))
# additive noise strong: OU-like with b=sin
hr=dW[:20000].astype(float);
def em(k):
    d=hr.reshape(20000,-1,k).sum(2);y=np.ones(20000)
    for i in range(d.shape[1]):y=y+np.sin(y)*k*hf+d[:,i]
    return y
rf=em(1);ks=[8,16,32,64];P("EM additive strong order",np.polyfit(np.log(ks),np.log([np.sqrt(((em(k)-rf)**2).mean()) for k in ks]),1)[0])
# Levy area: drop vs. X2=int W1dW2 ; error of EM order 1/2
# Heun
M=100000;n=64;y=np.ones(M);h=1/n
for i in range(n): d=rng.normal(0,np.sqrt(h),M);yp=y*(1+d);y=y+.5*(y+yp)*d
P("Heun mean",se(y),np.exp(.5))
# DDS : int W dW stopped at [M]=s
M=4000;h=1e-3;W=np.zeros(M);I=np.zeros(M);q=np.zeros(M);out=np.full(M,np.nan);act=np.ones(M,bool)
for i in range(20000):
    d=rng.normal(0,np.sqrt(1e-3),act.sum());w=W[act];I[act]+=w*d;q[act]+=w*w*h;W[act]=w+d
    act&=(q<.5)
    if not act.any():break
P("DDS var (s=.5)",I[~act].var(),"mean",I[~act].mean(),"active left",act.sum(), "kurt",((I/I.std())**4).mean())
# Brownian bridge crossing
M=100000;n=1000;d=rng.normal(0,np.sqrt(1/n),(M//5,n));Wb=np.c_[np.zeros(M//5),d.cumsum(1)];Wb-=np.linspace(0,1,n+1)*Wb[:,-1:]
sg,hh,x0,x1,B=.7,.5,0.,.2,.6;path=x0+(x1-x0)*np.linspace(0,1,n+1)+sg*np.sqrt(hh)*Wb;P("bridge crossing (MC low-biased; barrier shifted .5826)",(path.max(1)>B-.5826*sg*np.sqrt(hh/n)).mean(),np.exp(-2*(B-x0)*(B-x1)/(sg**2*hh)))
# generator bridging: discrete monitoring bias O(sqrt h) exit time (0,1) from .5
res=[]
for h in(.01,.0025,.000625):
    M=20000;x=np.full(M,.5);t=np.zeros(M);a=np.ones(M,bool)
    while a.any(): x[a]+=rng.normal(0,np.sqrt(h),a.sum());t[a]+=h;a=(x>0)&(x<1)
    res.append((h,t.mean()-.25,(t.mean()-.25)/np.sqrt(h)))
P("exit bias, bias/sqrt h",res)
# dX=(X-X^3)... tamed vs explicit: E|Y|^2 explicit blow-ups for large sigma
s=6.;h=.1;y=np.zeros(200000);z=y.copy()
with np.errstate(all='ignore'):
    for i in range(20): d=rng.normal(0,np.sqrt(h),y.size);y=y-y**3*h+s*d;z=z-z**3*h/(1+h*abs(z)**3)+s*d
P("explicit nonfinite/huge frac",np.mean(~np.isfinite(y)|(abs(y)>1e6)),"tamed E z^2",(z**2).mean())
# OU CLT; antisymmetric correlation rotating OU: E[X1_t X2_{t+tau}-X2_t X1_{t+tau}] = 2 e^{-tau} sin(w tau) (Sigma=I, A=-I+wR)
from scipy.linalg import expm
w_,tau=1.3,.6;R=np.array([[0,-1],[1,0.]]);C=expm((-np.eye(2)+w_*R)*tau);P("rot OU antisym corr",C[1,0]-C[0,1],2*np.exp(-tau)*np.sin(w_*tau))
# GBM E->inf, path->0: exponents trivial. Quasi-potential linear 2D: V = x^T Sigma0^{-1} x with noise sqrt(eps): HJ
A=np.array([[-1.,-2],[.5,-1.5]]);a=np.array([[1.,.3],[.3,.8]])
from scipy.linalg import solve_continuous_lyapunov
Q=np.linalg.inv(solve_continuous_lyapunov(A,-a));x=rng.normal(size=2);g=2*Q@x*.5*1.;V=lambda x:x@Q@x
g=2*Q@x;P("HJ residual V=x'S^-1x",(A@x)@g+.5*g@a@g," min action check:",end=' ')
# min action = x^T (int e^{As} a e^{A's})^{-1} x /2 *? : I=1/2 int|..| -> x'Sig^{-1}x/2
G=solve_continuous_lyapunov(A,-a);P("I_min=",x@np.linalg.solve(G,x)/2,"-> V must be x'S^-1x/2; HJ residual",(A@x)@(Q@x)+.5*(Q@x)@a@(Q@x))
