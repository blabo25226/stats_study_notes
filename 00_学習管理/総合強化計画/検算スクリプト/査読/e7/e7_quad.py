# E7: deterministic numerics (quad / linear algebra / ODE)
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.linalg import expm, solve_continuous_lyapunov, eigh_tridiagonal
from scipy.stats import norm, ncx2
from scipy.special import erf
P=print
P("== S1 PR1");
P("lim (1-x/n)^n e^{x/2}:",[quad(lambda x:(1-x/n)**n*np.exp(x/2),0,n,limit=500)[0] for n in(10,100,1000)])
P("Fubini pi/4:",quad(lambda x:1/(1+x*x),0,1)[0],np.pi/4, " inner check x=.3:",quad(lambda y:(.09-y*y)/(.09+y*y)**2,0,1)[0],1/1.09)
P("Frullani a=1,b=3:",quad(lambda x:(np.exp(-x)-np.exp(-3*x))/x,0,np.inf)[0],np.log(3))
P("== S1 PR2")
# inversion formula with atoms: mu = .3 delta_0 + .7 N(0,1), a=0,b=1 : expect .7*(Phi(1)-.5)+.15
phi=lambda t:.3+.7*np.exp(-t*t/2)
f=lambda t:np.real((1-np.exp(-1j*t))/(1j*t)*phi(t)) if t!=0 else 1.
for TT in(200,2000):
    g=np.linspace(1e-9,TT,2000001); v=np.real((1-np.exp(-1j*g))/(1j*g)*phi(g)); P(" inversion T",TT,np.trapz(v,g)/np.pi,.7*(norm.cdf(1)-.5)+.15)
# tail bound for a few laws
for name,ph,tail in(("Cauchy",lambda t:np.exp(-abs(t)),lambda c:2*(np.arctan2(1,c))/np.pi),("N",lambda t:np.exp(-t*t/2),lambda c:2*norm.sf(c)),("pt2",lambda t:np.cos(2*t),lambda c:float(c<=2))):
    P(" tail bound",name,all(tail(2/u)<=quad(lambda t:1-ph(t),-u,u,limit=300)[0]/u+1e-12 for u in(.1,.3,1,2,5)))
xs=np.linspace(-30,30,60001); P(" |e^ix-1-ix+x^2/2|<=min:",np.all(abs(np.exp(1j*xs)-1-1j*xs+xs**2/2)<=np.minimum(abs(xs)**3/6,xs**2)+1e-9))
# Chernoff/Cramer Bernoulli .3, x=.5
from scipy.stats import binom
I=lambda x,p:x*np.log(x/p)+(1-x)*np.log((1-x)/(1-p))
P(" Cramer:",[(n,-binom.logsf(np.ceil(.5*n)-1,n,.3)/n) for n in(100,1000,3000)],"I=",I(.5,.3))
P("== S1 PR3")
def hit(a,mu): return lambda t:a/np.sqrt(2*np.pi*t**3)*np.exp(-(a-mu*t)**2/(2*t))
for mu in(.5,-.5):
    m=[quad(lambda t:t**j*hit(1,mu)(t),0,np.inf,limit=400)[0] for j in range(3)]
    P(" hitting mu",mu,"mass",m[0],"mean",m[1]/m[0],"var",m[2]/m[0]-(m[1]/m[0])**2,"e^{2mu a}",np.exp(-1))
P(" E e^{-.7 tau}",quad(lambda t:np.exp(-.7*t)*hit(1,0)(t),0,np.inf)[0],np.exp(-np.sqrt(1.4)))
den=lambda r,t:r/np.sqrt(2*np.pi*t)*(np.exp(-(r-1)**2/(2*t))-np.exp(-(r+1)**2/(2*t)))
P(" E|B|^-1,-2:",[(t,round(quad(lambda r:den(r,t)/r,0,40,points=[1],limit=400)[0],5),round(erf(1/np.sqrt(2*t)),5),round(quad(lambda r:den(r,t)/r**2,0,60,points=[.01,1],limit=400)[0],3)) for t in(.1,.5,1,4,25)])
P(" OU spectral:",quad(lambda w:1.44/(.49+w*w)*np.cos(w*1.3),0,2000,limit=5000)[0]/np.pi,1.44/1.4*np.exp(-.7*1.3))
# explosive birth lambda_n=n^2: truncated, P(zeta<=t) solves backward; forward conserves?
N=120; lam=np.arange(1,N+1.)**2; Q=np.diag(-lam)+np.diag(lam[:-1],1);
for t in(.5,1.6449,3):
    Pt=expm(Q*t) if t<5 else None; P(" explosive birth t",t,"sum_j p_1j =",Pt[0].sum())
s=1.;P(" E e^{-s zeta}: prod",np.prod(lam/(lam+s)),"pi/sinh pi",np.pi/np.sinh(np.pi)," (backward has nonzero bounded solution of Qu=su -> non-unique; pure-birth forward recursive -> unique)")
# birth-death with explosion and probability solution of pi Q=0: up 1.5*2^i? q_i,i+1=lam 2^i, q_i,i-1=mu 2^i, 1<lam/mu<2
lam_,mu_=1.5,1.
M=60; up=lam_*2.**np.arange(M); dn=mu_*2.**np.arange(M); dn[0]=0
pi=np.cumprod(np.r_[1,up[:-1]/dn[1:]]); pi/=pi.sum()
R=np.array([1/up[n]*sum(np.prod(dn[j+1:n+1]/up[j+1:n+1])*up[n]/up[j]/1. for j in range(0)) for n in range(1)])
# E_0[time to pass n->n+1] h_n = 1/up_n + dn_n/up_n*h_{n-1}
h=np.zeros(M); h[0]=1/up[0]
for n in range(1,M): h[n]=1/up[n]+dn[n]/up[n]*h[n-1]
P(" Norris-type BD: pi tail ratio",pi[30]/pi[29],"pi Q residual max", max(abs(pi[n-1]*up[n-1]+pi[n+1]*dn[n+1]-pi[n]*(up[n]+dn[n])) for n in range(1,40)),"E explosion time",h.sum())
K=26;Qb=np.zeros((K,K))
for n in range(K):
    Qb[n,n]-=up[n]+dn[n]
    if n<K-1:Qb[n,n+1]=up[n]
    if n>0:Qb[n,n-1]=dn[n]
for t in(1.,5.):
    S=pi[:K]@expm(Qb*t); P("  minimal process from pi: total mass at t",t,S.sum())
P(" 2X->3X explosion: sum 1/(n(n-1)) =",sum(1/(n*(n-1)) for n in range(2,10**5)))
P(" M/M/inf ok by known; check mean/var:",end='')
K=80;Q=np.zeros((K,K));l,mm=6.,1.5
for n in range(K):
    if n<K-1:Q[n,n+1]=l;Q[n,n]-=l
    if n>0:Q[n,n-1]=mm*n;Q[n,n]-=mm*n
p=expm(Q*.7)[0];n=np.arange(K);print(p@n,p@n**2-(p@n)**2,l/mm*(1-np.exp(-mm*.7)))
P("== S2")
A=np.array([[-1.,-2],[.5,-1.5]]);a=np.array([[1.,.3],[.3,.8]]);Sg=solve_continuous_lyapunov(A,-a)
P(" generic A: Aa-aA^T",np.abs(A@a-a@A.T).max()," AS+a/2",np.abs(A@Sg+a/2).max())
H=np.array([[2.,.4],[.4,1.]]); A2=-a@H/2; S2=solve_continuous_lyapunov(A2,-a); P(" A=-aH/2: Aa=aA^T",np.abs(A2@a-a@A2.T).max()," AS=-a/2",np.abs(A2@S2+a/2).max())
A3=np.diag([1.,-1]); P(" stationary Gauss with unstable unforced dir: Sigma=diag(0,1/2), residual",np.abs(A3@np.diag([0,.5])+np.diag([0,.5])@A3.T+np.diag([0,1.])).max())
U=lambda x:x**4/4-x**2/2
def Tm(eps,end):  # inner int by cumulative trapz
    x=np.linspace(-3.2,end,400001);dx=x[1]-x[0]; e=np.exp(-(U(x)+.25)/eps);c=np.r_[0,np.cumsum((e[1:]+e[:-1])/2)*dx]; g=np.exp((U(x)+.25)/eps)*c/eps; i0=np.searchsorted(x,-1.); return ((g[i0:-1]+g[i0+1:])/2).sum()*dx
for e in(.05,.03,.02):
    K_=2*np.pi/np.sqrt(2)*np.exp(.25/e); P(" Kramers eps",e,"ratio past(1):",Tm(e,1.)/K_,"top(0):",Tm(e,0.)/K_)
# spectrum double well: dX=-U'dt+sqrt(2e)dW ; lambda1 ~ 2/T
def spec(Up,Upp,D,L,n,k=4): # Schroedinger: D(-d2 + (U'/2D)^2 - U''/2D)
    x=np.linspace(-L,L,n);h=x[1]-x[0];V=D*((Up(x)/(2*D))**2-Upp(x)/(2*D)); return eigh_tridiagonal(V+2*D/h**2,-D/h**2*np.ones(n-1),select='i',select_range=(0,k-1))[0]
for e in(.05,.03):
    lam=spec(lambda x:x**3-x,lambda x:3*x**2-1,e,2.6,6000); T=2*np.pi/np.sqrt(2)*np.exp(.25/e); P(" DW eps",e,"lam0,1",lam[:2],"lam1*T/2",lam[1]*T/2)
P(" OU spectrum theta=1.3,D=.5:",spec(lambda x:1.3*x,lambda x:1.3+0*x,.5,8,4000,5))
# CIR spectrum n kappa with FV generator; use y^? Laguerre check: L phi = -k kappa phi for L2
ka,th,sg=1.2,.8,.7; al=2*ka*th/sg**2-1;
from numpy.polynomial import polynomial as Po
from scipy.special import genlaguerre
xx=np.linspace(.1,3,7)
for n_ in(1,2,3):
    c=genlaguerre(n_,al); r=2*ka/sg**2; fx=c(r*xx);f1=c.deriv(1)(r*xx)*r;f2=(c.deriv(2)(r*xx)*r*r if n_>1 else 0*xx); P(" CIR n",n_,np.abs(ka*(th-xx)*f1+sg**2*xx/2*f2+n_*ka*fx).max())
# boundary classification numerically: Sigma,N toward 0 for Bessel & CIR & CLE
def clas(b,a,l,c):
    r=[]
    for d in(1e-3,1e-5,1e-7):
        y=np.geomspace(d,c-l,200001);xv=l+y; q=2*b(xv)/a(xv); Iq=np.r_[0,np.cumsum((q[1:]+q[:-1])/2*np.diff(y))];Iq=Iq-Iq[-1]; sp=np.exp(-Iq);md=2/(a(xv)*sp)
        cum=lambda f:np.r_[0,np.cumsum((f[1:]+f[:-1])/2*np.diff(y))]
        cs=cum(sp);cm=cum(md);cs=cs[-1]-cs;cm=cm[-1]-cm; r.append((np.trapz(cm*sp,y),np.trapz(cs*md,y)))
    return r
f=lambda r:" ".join("(%.3g,%.3g)"%q for q in r)
for d in(1.,1.9,2.,3.): P(" Bessel",d,"(Sigma,N) d->0:",f(clas(lambda x:(d-1)/2/x,lambda x:1+0*x,0,1.)))
for q in(.5,1.,1.5): P(" CIR 2kt/s^2=",q,f(clas(lambda x:q/2*(1-x),lambda x:x,0,1.)))
P(" WF exit at 0 (no mutation):",f(clas(lambda x:0*x,lambda x:x*(1-x),0,.5)))
for kk in(.1,.25,.6): P(" CLE k/g=",kk,f(clas(lambda x:kk-x,lambda x:kk+x,-kk,kk)))
# dX=X^3dt+dW: v(inf) finite
def v(R):
    x=np.linspace(0,R,200001);d=x[1]-x[0];e=np.exp(x**4/2);c=np.r_[0,np.cumsum((e[1:]+e[:-1])/2)*d]*2;return np.trapz(np.exp(-x**4/2)*c,x)
P(" v(R) X^3 drift:",[v(R) for R in(2,3,4,5)])
# relative entropy identity, non-reversible 2D OU with Gaussian initial
Sig=Sg
def KL(S): Mx=np.linalg.solve(Sig,S); return .5*(np.trace(Mx)-2-np.log(np.linalg.det(Mx)))
S0=np.diag([.3,1.4]); dS=A@S0+S0@A.T+a; h=1e-5; lhs=(KL(S0+h*dS)-KL(S0-h*dS))/(2*h); G=np.linalg.inv(Sig)-np.linalg.inv(S0); P(" H-theorem irreversible:",lhs,-.5*np.trace(G@a@G@S0))
# time reversal/entropy production etc.: SG flux
B=lambda z:np.where(abs(z)<1e-12,1,z/np.expm1(np.where(abs(z)<1e-12,1,z)))
x=np.linspace(-2,2,9);Ph=8*(x**4/4-x**2/2)*4;pe=np.exp(-Ph);dP=np.diff(Ph); P(" SG eq flux max",np.abs(B(dP)*pe[:-1]-B(-dP)*pe[1:]).max()/pe.max(),"maxdPhi",abs(dP).max(),"central:",np.abs(-(np.diff(pe)+(pe[1:]+pe[:-1])/2*dP)).max()/pe.max())
# sign check for nonequilibrium flux with linear Phi: exact J for Phi=c x, p(0)=1,p(1)=.4
c=1.7;J=c*(1-.4*np.exp(c))/(np.exp(c)-1); P(" SG exact flux:",B(np.array([c]))[0]-.4*B(np.array([-c]))[0],J)
# Explicit central scheme with cell Peclet>2: off diagonals
# MFPT formula reflecting l=0, absorbing r=1, drift .5, a=1, vs FD
b0,a0=.5,1.;psi=lambda y:np.exp(2*b0*y/a0)
Tq=quad(lambda y:quad(lambda z:2*psi(z)/a0,0,y)[0]/psi(y),.3,1)[0]
n=2001;xg=np.linspace(0,1,n);hh=xg[1];Mx=np.zeros((n-1,n-1))
from scipy.sparse import diags;from scipy.sparse.linalg import spsolve
lo=np.full(n-1,a0/2/hh**2-b0/2/hh);upd=np.full(n-1,a0/2/hh**2+b0/2/hh);dg=np.full(n-1,-a0/hh**2);upd0=upd.copy();upd0[0]=a0/hh**2
P(" MFPT:",Tq,spsolve(diags([lo[1:],dg,upd0[:-1]],[-1,0,1]).tocsc(),-np.ones(n-1))[600])
P(" Schilder: eps log P",[(e,e*(np.log(2)+norm.logsf(1/np.sqrt(e)))) for e in(.1,.01,.001)])
P(" MLMC etc: by theorem only")
