# R4: symbolic / quadrature / exact enumeration checks
import numpy as np, sympy as sp
from scipy import stats, special, integrate, optimize
from math import *
p=print
# (1) reverse SDE, PF-ODE in 1D with state-dependent a : p_{T-s} solves the reversed FP
x,t=sp.symbols('x t',real=True)
P=sp.Function('p')(x,t);b=sp.Function('b')(x,t);a=sp.Function('a')(x,t)
FP=-sp.diff(b*P,x)+sp.diff(a*P,x,2)/2
brev=-b+sp.diff(a,x)+a*sp.diff(sp.log(P),x)
p('reverse residual',sp.simplify(-sp.diff(brev*P,x)+sp.diff(a*P,x,2)/2+FP))
v=b-sp.diff(a,x)/2-a*sp.diff(sp.log(P),x)/2
p('ODE residual',sp.simplify(-sp.diff(v*P,x)-FP))
bad=-b+a*sp.diff(sp.log(P),x);p('without div a residual zero?',sp.simplify(-sp.diff(bad*P,x)+sp.diff(a*P,x,2)/2+FP)==0)
# (2) variance of reverse SDE with factor c in front of g^2 score. tau=int beta
def V0(c,tT,s2=.25,start=1.):
    vv=lambda tau:1-(1-s2)*exp(-tau)
    f=lambda s,V:V*(1-2*c/vv(tT-s))+1
    return integrate.solve_ivp(f,(0,tT),[start],rtol=1e-10,atol=1e-12).y[0,-1]
for tT in (2,4,5,6,8,10.05): p('tau_T',tT,'sd c=1:',sqrt(V0(1.,tT)),'sd c=1/2:',sqrt(V0(.5,tT)),'closed',)
p('tau for 1.45',optimize.brentq(lambda T:sqrt(V0(.5,T))-1.45,1,12))
# 1-step Euler (uniform in tau) variance bias for correct factor
def euler(tT,K,s2=.25):
    h=tT/K;V=1.
    for k in range(K):
        v_=1-(1-s2)*exp(-(tT-k*h));A=1+h*(.5-1/v_);V=A*A*V+h
    return V
for K in (100,1000):
    e=euler(10.,K);p('Euler rev var',K,e,'bias',e-.25,'4SE R=1e5',4*.25*sqrt(2/1e5))
# (3) Girsanov KL bound with wrong constant-shift score, Gaussian check
# forward OU dX=-X/2 dt+dW, data N(m,s2); s_theta=score+d ; bound .5 int E d^2 dt
def klg(m1,v1,m2,v2): return .5*(v1/v2+(m2-m1)**2/v2-1+log(v2/v1))
def rev_with_shift(d,T,m=1.,s2=.25):
    # start from pi=N(0,1)
    f=lambda s,y:[ .5*y[0]-(y[0]-m*exp(-(T-s)/2))/(1-(1-s2)*exp(-(T-s)))+d, y[1]*(1-2/(1-(1-s2)*exp(-(T-s))))+1]
    return integrate.solve_ivp(f,(0,T),[0,1.],rtol=1e-10).y[:,-1]
for d in (0.,.3,1.):
    T=3.;M,V=rev_with_shift(d,T);mT=exp(-T/2);vT=1-.75*exp(-T)
    p('KL',d,klg(1,.25,M,V),'<=',klg(mT,vT,0,1)+.5*d*d*T)
# (4) DDPM posterior by Gaussian conditioning
A_,B_,ab,x0,xt=sp.symbols('alpha beta_ abar x0 xt',positive=True) # ab = abar_{t-1}
al=1-B_;prior_m=sp.sqrt(ab)*x0;prior_v=1-ab
prec=1/prior_v+al/B_;m_=(prior_m/prior_v+sp.sqrt(al)*xt/B_)/prec
abt=ab*al
p('ddpm',sp.simplify(m_-(sp.sqrt(ab)*B_/(1-abt)*x0+sp.sqrt(al)*(1-ab)/(1-abt)*xt)),sp.simplify(1/prec-(1-ab)/(1-abt)*B_))
eps=sp.symbols('e');X0=(xt-sp.sqrt(1-abt)*eps)/sp.sqrt(abt)
p('eps coeff^2',sp.simplify(sp.diff(m_.subs(x0,X0),eps)**2-B_**2/(al*(1-abt))))
# (5) best-of-N
for q in ([.5,.5],[.1,.2,.3,.4],[1/1000]*1000):
    q=np.array(q)
    for N in (2,8):
        F=np.cumsum(q);r=np.diff(np.r_[0,F**N]);p('best-of',len(q),N,(r*np.log(r/q)).sum(),'formula',log(N)-(N-1)/N)
# (6) logistic / hinge calibration inequality
th=np.linspace(-.999999,.999999,20001);psi=log(2)-(-((1+th)/2)*np.log((1+th)/2)-((1-th)/2)*np.log((1-th)/2))
p('logistic psi - th^2/2 min',(psi-th**2/2).min())
# (7) ECE uniform p
rng=np.random.default_rng(1)
for n in (100,1000):
    R=4000;P_=rng.random((R,n));Y=rng.random((R,n))<P_;B=np.minimum((P_*10).astype(int),9)
    e=np.zeros(R)
    for k in range(10): e+=np.abs(((Y-P_)*(B==k)).sum(1))/n
    p('ECE',n,e.mean(),e.std()/sqrt(R))
# (8) sequence/token temperature, masks
J=np.array([.3,.3,.36,.04]);s=J**2/ (J**2).sum();A=np.array([.6,.4]);A2=A**2/(A**2).sum();c=[np.array([.5,.5]),np.array([.9,.1])]
tok=np.concatenate([A2[i]*c[i]**2/(c[i]**2).sum() for i in (0,1)]);p('temp',s,tok)
# (9) IPCW Brier with T~Exp(1),C~Exp(.5),t0=1,S=.5 exact integral
S=.5;t0=1.;lhs=S*S*(1-exp(-1))+(1-S)**2*exp(-1)
rhs=S*S*integrate.quad(lambda u:exp(-u)*exp(-.5*u)/exp(-.5*u),0,1)[0]+(1-S)**2*exp(-1.5)/exp(-.5);p('IPCW',lhs,rhs)
# (10) chapter 14 simulation n=40
def sim(n,pp,R=4000,s2=1.,r2=1.):
    e=[]
    for _ in range(R):
        X=rng.standard_normal((n,pp));be=np.zeros(pp);be[0]=1
        e.append(((np.linalg.pinv(X)@(X@be+rng.standard_normal(n))-be)**2).sum())
    e=np.array(e);return e.mean(),e.std()/sqrt(R)
for pp in (20,35,45,80): p('ch14',pp,sim(40,pp,2000),pp/(39-pp) if pp<39 else (1-40/pp)+40/(pp-41))
