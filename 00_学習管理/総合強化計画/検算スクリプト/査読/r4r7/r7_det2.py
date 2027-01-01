# R7 catalog: deterministic checks (stochastic, physics, mathbio)
import numpy as np, mpmath as mp
from scipy import stats, special, integrate, linalg
from math import *
p=print
# D03/D04 closed forms
def gbm(mu,s,h,T=1.):
    n=round(T/h);X2=exp((2*mu+s*s)*T)
    a=(1+mu*h)**2+s*s*h; c=exp(mu*h)*(1+mu*h+s*s*h)
    em=sqrt(X2+a**n-2*c**n)
    am=a+.5*s**4*h*h; cm=exp(mu*h)*(1+mu*h+s*s*h+.5*s**4*h*h)
    mi=sqrt(X2+am**n-2*cm**n)
    return em,mi,(1+mu*h)**n-exp(mu*T)
for k in (2,4,6,8): p('D03',k,[round(v,5) for v in gbm(.5,.5,2.**-k)])
p('const', gbm(.5,.5,2.**-12)[0]*2**6, .25*sqrt(.5)*exp(.625), 'weak',gbm(.5,.5,2**-8)[2],-.5*.25*exp(.5)/256)
e=[gbm(.5,.5,2.**-k) for k in range(4,9)]
x=np.arange(4,9);p('slope',-np.polyfit(x,np.log2([v[0] for v in e]),1)[0],-np.polyfit(x,np.log2([v[1] for v in e]),1)[0])
g=lambda k:gbm(.5,1.,2.**-k)[1]
p('6.1 slopes sigma=1 mil',log2(g(3)/g(4)),log2(g(7)/g(8)))
p('ratio',3*exp(4),3*exp(1))
p('6.2 SE', sqrt((exp(2)-exp(1))/1e5), gbm(.5,1.,2.**-8)[2])
# symbolic-free check of Milstein factors by Gauss-Hermite
z,w=np.polynomial.hermite_e.hermegauss(60);w=w/w.sum();h=.3;mu,s=.5,.5;d=sqrt(h)*z
Y=1+mu*h+s*d+.5*s*s*(d*d-h);X=np.exp((mu-s*s/2)*h+s*d)
p('mil factor',(w*Y*Y).sum(),(1+mu*h)**2+s*s*h+.5*s**4*h*h,(w*X*Y).sum(),exp(mu*h)*(1+mu*h+s*s*h+.5*s**4*h*h))
# D07 Chang-Cooper stationary zero flux
U=lambda x:x**4/4-x*x/2; b=lambda x:x-x**3
D=.02;dx=.1;xg=np.linspace(-2,2,41);xm=(xg[1:]+xg[:-1])/2
ex=np.exp(-(U(xg)-U(xg).min())/D);ex/=ex.sum()*dx
def stat(wt): # p_{i+1}/p_i=exp(w)
    q=np.exp(np.r_[0,np.cumsum(wt)]);return q/q.sum()/dx
p('D07 exact w',np.abs(stat(-np.diff(U(xg))/D)-ex).max(),'mid w',np.abs(stat(b(xm)*dx/D)-ex).max(),'maxPe',np.abs(b(xm)*dx/D).max())
Pe=b(xm)*dx/D; r=(1+Pe/2)/(1-Pe/2);p('central min ratio',r.min())
# D08 mfpt -1 -> 1
def mfpt(D,a=-1.,bb=1.):
    G=np.linspace(-4,bb,400001);hh=G[1]-G[0];m=np.exp(-U(G)/D);
    c=np.r_[0,np.cumsum((m[1:]+m[:-1])/2*hh)]
    y=np.exp(U(G)/D)*c/D;i=np.searchsorted(G,a-1e-12)
    return np.sum((y[i+1:]+y[i:-1])/2)*hh
for D_ in (.1,.05): p('D08',D_,mfpt(D_),sqrt(2)*pi*exp(1/(4*D_)),'to top',mfpt(D_,bb=0.)/mfpt(D_))
# D12
th=1.;S=1.
def oudiff(Dl):
    # Var(Y2-Y1), Y averages of stationary OU, cov .5 e^{-|t|}
    f=lambda u:.5*exp(-u)
    v=2/Dl**2*integrate.quad(lambda u:(Dl-u)*f(u),0,Dl,epsabs=1e-15)[0]
    c=1/Dl**2*integrate.quad(lambda u:(Dl-abs(u-Dl))*f(u),0,2*Dl,points=[Dl],epsabs=1e-15)[0]
    return 2*(v-c)
def ouexact(D):
    # closed form
    v=(D-1+mp.e**(-D))/D**2; c=(1-mp.e**(-D))**2/(2*D**2); return 2*(v-c)
for n in (100,1000): p('D12',n,float(n*ouexact(mp.mpf(1)/n)),float((n-1)*ouexact(mp.mpf(1)/n)))
for n in (100,1000):
    m=n-1;v=2*(m*4/9+2*(m-1)/36);p('D12 nVar', 9/4*v/n, 9/4*v*n/m**2, 9/4*n/(n-1))
# P02
L=4;T=2.5;
s=((np.arange(2**16)[:,None]>>np.arange(16))&1)*2-1;s=s.reshape(-1,4,4)
E=-(s*np.roll(s,1,1)+s*np.roll(s,1,2)).sum((1,2));M=np.abs(s.sum((1,2)))/16
w=np.exp(-(E-E.min())/T);w/=w.sum();p('P02',(w*E).sum()/16,(w*M).sum(),(1-sinh(1.)**-4)**.125,2/log(1+sqrt(2)))
p('P01',1.01**1000,'P03',2*(exp(-1)),'P04',2-(1-exp(-2)),exp(2*(1+exp(-2)))-1)
# RK4 factor
import sympy as sp
hh=sp.symbols('h',real=True);R=1+sp.I*hh-hh**2/2-sp.I*hh**3/6+hh**4/24;p('RK4',sp.expand(R*sp.conjugate(R)))
# P07
h=.05;x=np.arange(-10,10+h/2,h);dd=1/h**2+x*x/2;ev=linalg.eigh_tridiagonal(dd,-.5/h**2*np.ones(len(x)-1),select='i',select_range=(0,3))[0]
p('P07',[(ev[n]-n-.5,-h*h/32*(2*n*n+2*n+1)) for n in range(4)])
# P08 : linear maps
def stat_cov(A,Q): return linalg.solve_discrete_lyapunov(A,Q)
for h in (.1,.5,1.):
    B=np.array([[1,0],[-h/2,1.]]);Aa=np.array([[1,h/2],[0,1.]]);c=exp(-h);O=np.diag([1,c]);
    M_=B@Aa@O@Aa@B;G=B@Aa@np.array([[0],[sqrt(1-c*c)]])
    C=stat_cov(M_,G@G.T);p('P08 BAOAB',h,C[0,0],C[1,1],1-h*h/4)
h=.1;A=np.array([[1,h],[-h,1-h]]);p('Euler',np.diag(stat_cov(A,np.diag([0,2*h]))))
# B01..B04
k,gm=10,1;n=np.arange(200);pi_=stats.poisson.pmf(n,10);w=pi_*(k+n);p('B01',(w*n).sum()/w.sum())
def telepmf(r,kon,koff,nmax):
    xs,ws=special.roots_jacobi(400,koff-1,kon-1);xx=(1+xs)/2;ws=ws/ws.sum()
    return np.array([(ws*stats.poisson.pmf(j,r*xx)).sum() for j in range(nmax)])
P_=telepmf(40,.5,1.5,120);n=np.arange(120);m=(P_*n).sum();v=(P_*n*n).sum()-m*m
q=lambda j:stats.norm.cdf((j+.5-10)/sqrt(110))-stats.norm.cdf((j-.5-10)/sqrt(110))
nor=np.array([q(j) for j in range(120)]);tvd=.5*(np.abs(P_-nor).sum()+1-nor.sum());
nb=stats.nbinom.pmf(n,100/100.,10/110.);p('B02',m,v,P_[0],float(mp.hyp1f1(.5,2,-40)),stats.norm.cdf(-10/sqrt(110)),stats.norm.cdf(-10.5/sqrt(110)),'TV',tvd,'NB TV',.5*np.abs(P_-nb).sum())
def dimer(ka,N):
    n=np.arange(N+1);Q=np.zeros((N+1,N+1))
    for i in n:
        if i<N: Q[i,i+1]+=ka;Q[i,i]-=ka
        if i>=2: r=i*(i-1);Q[i,i-2]+=r;Q[i,i]-=r
    A=Q.T.copy();A[-1]=1;pp=np.linalg.solve(A,np.r_[np.zeros(N),1.]);m=(pp*n).sum();return m,(pp*n*n).sum()-m*m
for ka,N in ((2,40),(200,60),(20000,400)):
    y=2*sqrt(2*ka);p('B03',ka,dimer(ka,N),sqrt(ka/2)*special.ive(0,y)/special.ive(1,y),'xstar',sqrt(ka/2))
p('B04',1+1000*100/(101*102))
# B07
f=(2+sqrt(4+3.2))/1.6;p('B07',f*f,2*pi/sqrt(1/f))
# B08
N=100;s=.02;i=np.arange(N+1);pr=i*(1+s)/(i*(1+s)+N-i);PM=stats.binom.pmf(np.arange(N+1)[None,:],N,pr[:,None])
A=np.eye(N-1)-PM[1:-1,1:-1];u=np.linalg.solve(A,PM[1:-1,-1]);p('B08',u[0],(1-exp(-2*s))/(1-exp(-2*N*s)))
