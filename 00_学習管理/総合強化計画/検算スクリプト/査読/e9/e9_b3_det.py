"""E9: B3 (survival) deterministic / algebraic checks."""
import numpy as np, sympy as sp
from scipy import integrate, optimize, linalg
from scipy.stats import norm, chi2
def ok(n,v): print(("OK  " if v else "NG  ")+n)
z=norm.ppf
for hr,pw in ((.7,.9),(.75,.8)): print('Schoenfeld',hr,pw,(z(.975)+z(pw))**2/(.25*np.log(hr)**2))
for hr in (.7,): print('  noncentrality check: logHR sqrt(d p1p2) =',abs(np.log(hr))*np.sqrt(330.4*.25),' z sum',z(.975)+z(.9))
# --- IG first passage
x0,mu,s=1.7,.6,1.1
f=lambda t:x0/(s*np.sqrt(2*np.pi*t**3))*np.exp(-(x0-mu*t)**2/(2*s*s*t))
F=lambda t:norm.cdf((mu*t-x0)/(s*np.sqrt(t)))+np.exp(2*mu*x0/s**2)*norm.cdf((-x0-mu*t)/(s*np.sqrt(t)))
print('IG cdf',integrate.quad(f,0,3)[0],F(3)); m1=integrate.quad(lambda t:t*f(t),0,400,limit=400)[0]; m2=integrate.quad(lambda t:t*t*f(t),0,400,limit=400)[0]
print('IG mean/var',m1,x0/mu,m2-m1**2,x0*s*s/mu**3)
th=.8; print('IG Laplace',integrate.quad(lambda t:np.exp(-th*t)*f(t),0,200,limit=300)[0],np.exp(x0/s**2*(mu-np.sqrt(mu**2+2*th*s*s))))
import mpmath as mp
def haz(t):
    t=mp.mpf(t); S=mp.ncdf((x0-mu*t)/(s*mp.sqrt(t)))-mp.exp(2*mp.mpf(mu)*x0/mp.mpf(s)**2)*mp.ncdf((-x0-mu*t)/(s*mp.sqrt(t)))
    return x0/(s*mp.sqrt(2*mp.pi*t**3))*mp.exp(-(x0-mu*t)**2/(2*s*s*t))/S
mp.mp.dps=60
print('IG hazard t*(h-c) ->3/2:',[float(t*(haz(t)-mp.mpf(mu)**2/(2*mp.mpf(s)**2))) for t in (50,500,5000)])
g=np.array([float(haz(q)) for q in np.linspace(.05,60,1200)]); print('  hazard sign changes of derivative',int((np.diff(np.sign(np.diff(g)))!=0).sum()),'h(0.02)',float(haz(.02)))
mu2=-.6; f2=lambda t:x0/(s*np.sqrt(2*np.pi*t**3))*np.exp(-(x0-mu2*t)**2/(2*s*s*t)); print('defective mass',integrate.quad(f2,0,np.inf,limit=500)[0],np.exp(-2*.6*x0/s**2))
# --- OU -> 0 backward eq & eigenvalue by FD
X,t,T_,S_=sp.symbols('X t theta sigma',positive=True)
sv=S_**2*(sp.exp(2*T_*t)-1)/(2*T_); u=sp.erf(X/sp.sqrt(2*sv))
ok('OU survival solves u_t=Lu',sp.simplify(sp.diff(u,t)+T_*X*sp.diff(u,X)-S_**2/2*sp.diff(u,X,2))==0)
def eig(b,s2,l,r,n,left,right,num=3,k=None):
    n=n//2; h=(r-l)/n; x=l+h*(np.arange(n)+.5); xe=l+h*np.arange(n+1); Phi=lambda q:integrate.quad(lambda w:2*b(w)/s2,l,q)[0]
    P=np.array([Phi(q) for q in xe]); Pc=np.array([Phi(q) for q in x]); A=np.zeros((n,n)); w=np.exp(Pc)
    for i in range(n+1):
        c=s2/2*np.exp(P[i])/h**2
        if 0<i<n:
            A[i-1,i-1]+=c;A[i,i]+=c;A[i-1,i]-=c;A[i,i-1]-=c
        elif i==0 and left: A[0,0]+=2*c
        elif i==n and right: A[-1,-1]+=2*c
    if k is not None: A+=np.diag(w*k(x))
    d=1/np.sqrt(w); return linalg.eigvalsh(d[:,None]*A*d[None,:])[:num]
print('OU absorbing at 0 eig (theta=.7):',eig(lambda x:-.7*x,1.21,0,8,600,True,False),'expect .7,2.1,3.5')
kapp=.8; tht=.6; sg=.9; print('quad killing eig',eig(lambda x:-tht*x,sg**2,-7,7,600,False,False,2,lambda x:kapp/2*x*x)[0],(np.sqrt(tht**2+kapp*sg**2)-tht)/2)
# --- Riccati closed form vs PDE for q: q_t=L*q-kq, Crank-Nicolson
b0,b1,m0,g0=.3,-.6,1.,.25; n=500; xx=np.linspace(-6,7,n); h=xx[1]-xx[0]
b=b0+b1*xx; Lm=np.zeros((n,n)); i=np.arange(1,n-1); Lm[i,i]=-sg**2/h**2-kapp/2*xx[i]**2; Lm[i,i+1]=sg**2/2/h**2-b[i+1]/(2*h); Lm[i,i-1]=sg**2/2/h**2+b[i-1]/(2*h)
q=norm.pdf(xx,m0,np.sqrt(g0)); dt=.02; M=linalg.lu_factor(np.eye(n)-dt/2*Lm); R=np.eye(n)+dt/2*Lm
for _ in range(200): q=linalg.lu_solve(M,R@q)
Sv=q.sum()*h; m=(xx*q).sum()*h/Sv; v=(xx**2*q).sum()*h/Sv-m*m
sol=integrate.solve_ivp(lambda t,y:[b0+b1*y[0]-kapp*y[1]*y[0],2*b1*y[1]+sg**2-kapp*y[1]**2,kapp/2*(y[0]**2+y[1])],(0,4),[m0,g0,0],rtol=1e-10,atol=1e-12)
print('Riccati PDE S,m,v',Sv,m,v,' ODE',np.exp(-sol.y[2,-1]),sol.y[0,-1],sol.y[1,-1])
# --- MFPT formula: l reflecting r absorbing vs ODE BVP
bf=lambda x:np.sin(x)-.3; s2=lambda x:1+.2*x*x; l,r=-1.,2.
gx=np.linspace(l,r,20001); hh=gx[1]-gx[0]; ct=lambda y:np.concatenate([[0],np.cumsum((y[1:]+y[:-1])/2*hh)])
psi=np.exp(ct(2*bf(gx)/s2(gx))); inn=ct(psi/s2(gx)); o=inn/psi; mm=2*(ct(o)[-1]-ct(o)); d1=np.gradient(mm,hh); d2=np.gradient(d1,hh)
print('MFPT residual Lm+1',np.abs(bf(gx)*d1+s2(gx)/2*d2+1)[50:-50].max(),"m'(l)",d1[0],'m(r)',mm[-1])
# --- frailty ratios
La,th_,rr,a_=sp.symbols('Lambda theta r alpha',positive=True); c=sp.symbols('c',positive=True)
haz_=lambda S:-sp.diff(sp.log(S),La)
Sg=lambda c:(1+th_*c*La)**(-1/th_); Si=lambda c:sp.exp((1-sp.sqrt(1+2*th_*c*La))/th_); Sp=lambda c:sp.exp(-(c*La)**a_)
ok('gamma HR',sp.simplify(haz_(Sg(rr))/haz_(Sg(1))-rr*(1+th_*La)/(1+th_*rr*La))==0)
ok('IG HR',sp.simplify((haz_(Si(rr))/haz_(Si(1)))**2-rr**2*(1+2*th_*La)/(1+2*th_*rr*La))==0)
ok('stable HR',sp.simplify(sp.powsimp(sp.expand_power_base(haz_(Sp(rr))/haz_(Sp(1))),force=True)-rr**a_)==0)
# IG frailty mean1 var theta
w=sp.symbols('w',positive=True); Lt=sp.exp((1-sp.sqrt(1+2*th_*w))/th_); print('  IG Laplace mean,var',sp.simplify(-sp.diff(Lt,w).subs(w,0)),sp.simplify(sp.diff(Lt,w,2).subs(w,0)-1))
# --- Kendall tau Clayton: 1+4 int phi/phi' = theta/(theta+2)
v_=sp.symbols('v',positive=True); ph=(v_**(-th_)-1)/th_; print('  tau',[1+4*integrate.quad(lambda q:float((ph/sp.diff(ph,v_)).subs({th_:tt_,v_:q})),1e-9,1,limit=30)[0]-tt_/(tt_+2) for tt_ in (.5,2.)])
print('competing',.1/.3*(1-np.exp(-1.5)),1-np.exp(-.5))
# --- Fine-Gray relation, incompat of two proportional subdists
g_=1.; F1i,F2i=.6,.4; print('both PSH: F1+F2 at z=1:',1-(1-F1i)**np.exp(g_)+1-(1-F2i)**np.exp(g_))
# covariate raises lambda2 only: F1 decreases
for l2 in (.2,.4): print('  F1(5) l2',l2,.1/(.1+l2)*(1-np.exp(-(.1+l2)*5)))
# --- illness-death P01 with time-varying intensities via product integral
l01=lambda t:.3+.1*t; l02=lambda t:.1*np.sqrt(t+.1); l12=lambda t:.5/(1+t)
P=integrate.solve_ivp(lambda t,p:(p.reshape(3,3)@np.array([[-l01(t)-l02(t),l01(t),l02(t)],[0,-l12(t),l12(t)],[0,0,0]])).ravel(),(1,4),np.eye(3).ravel(),rtol=1e-10,atol=1e-12).y[:,-1].reshape(3,3)
Q=lambda f,a,b:integrate.quad(f,a,b)[0]
print('P01',P[0,1],Q(lambda u:np.exp(-Q(lambda q:l01(q)+l02(q),1,u))*l01(u)*np.exp(-Q(l12,u,4)),1,4))
# --- log-periodic counterexample for binary covariate
A=.3; rho=1.4; c0=2.; L0=lambda t:t**rho*(1+A*np.sin(2*np.pi*np.log(t)/np.log(c0))/ (2*np.pi/np.log(c0)))
tt=np.exp(np.linspace(-3,3,2001)); print('log-periodic: ratio spread L0(ct)/L0(t)',np.ptp(L0(c0*tt)/L0(tt)),' monotone',bool((np.diff(L0(tt))>0).all()),' other c=1.5 spread',np.ptp(L0(1.5*tt)/L0(tt)))
# Weibull AFT->PH : beta=-gamma/sigma
gam,sig=.4,.7; S0=lambda t:np.exp(-np.exp((np.log(t)-.2)/sig)); print('AFT->PH',[np.log(np.log(S0(t*np.exp(-gam)))/np.log(S0(t))) for t in (.5,2)],-gam/sig)
# --- KM identities on small data (ties in events ok, no event/cens ties)
rng=np.random.default_rng(3); n=12
T=np.round(rng.exponential(1,n),2); C=rng.exponential(1.5,n)+.003; Y=np.minimum(T,C); d=(T<=C)
def km(Y,d,t,left=False):
    S=1.
    for u in np.unique(Y[d]):
        if (u<t if left else u<=t): S*=1-(d&(Y==u)).sum()/(Y>=u).sum()
    return S
for t0 in (.3,.9,1.6): print('IPCW=1-KM',np.mean([d[i]*(Y[i]<=t0)/km(Y,~d,Y[i],True) for i in range(n)]),1-km(Y,d,t0))
# Duhamel, true hazard 1, S*=exp(-min(t,maxY)) ; check with exact integral
t0=np.sort(Y)[8]+1e-9; ev=np.unique(Y[d]);
Sst=lambda t:np.exp(-min(t,Y.max())); jump=sum(km(Y,d,u,True)/Sst(u)*(d&(Y==u)).sum()/(Y>=u).sum() for u in ev if u<=t0)
kn=np.concatenate([[0],ev[ev<=t0],[t0]]); cont=sum(km(Y,d,(kn[i]+kn[i+1])/2)*(np.exp(kn[i+1])-np.exp(kn[i])) for i in range(len(kn)-1))
print('Duhamel',km(Y,d,t0)/Sst(t0)-1,-(jump-cont))
# Greenwood <-> log-log; exp(-NA)>=KM trivial. MCSE numbers
print('MCSE cover',np.sqrt(.95*.05/5000)*100,' size 3MCSE',3*np.sqrt(.05*.95/5000)*100)
# length bias & type II chi2
rng=np.random.default_rng(4); E=np.sort(rng.exponential(1/1.7,(50000,10)),1)[:,:4]; W=2*1.7*(E.sum(1)+6*E[:,3]); print('TypeII 2 lam W mean,var',W.mean(),W.var(),'expect 8,16; P(W<chi2.5)',(W<chi2.ppf(.5,8)).mean())
# Gompertz cure, cure Poisson
print('Gompertz cure',np.exp(-integrate.quad(lambda t:.4*np.exp(-.3*t),0,np.inf)[0]),np.exp(-.4/.3))
