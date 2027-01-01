# R7 catalog: deterministic checks (stats, ml, survival, math)
import numpy as np
from scipy import stats, special, integrate, optimize
from math import *
N=stats.norm
def p(*a): print(*a)
# 3.5
p('3.5', 2*N.sf(4), 500*2*N.sf(4), 500*2*N.sf(2), .05*.95/.0022**2)
# M02,M03
p('M02', 2/pi*special.sici(pi)[0], (2/pi*special.sici(pi)[0]-1)/2)
I=2*pi*special.iv(0,1)
for n in (4,8,12):
    x=2*pi*np.arange(n)/n
    p('M03',n, 2*pi/n*np.exp(np.cos(x)).sum()-I, 4*pi*sum(special.iv(k*n,1) for k in range(1,5)))
p('M03 I',I)
# S01,S02
n=10;l=2;p('S01',n*l/(n-1), n*n*l*l/((n-1)**2*(n-2)), l*l/n); p('S02',2/9,19/100,2/11)
# S04
f=lambda c:.5*stats.chi2.sf(c,1)+.25*stats.chi2.sf(c,2)-.05
p('S04',stats.chi2.isf(.1,1),optimize.brentq(f,1,9),.5*stats.chi2.sf(stats.chi2.isf(.05,1),1), f(stats.chi2.isf(.05,2))+.05)
# S05
p('S05',stats.f.cdf(5/4,4,20),stats.f.cdf(1,4,20),stats.f.cdf(50/49,49,200))
# S06 Huber
k=1.345
def V(eps):
    comps=[(1-eps,1),(eps,3)]
    E=lambda g: sum(w*integrate.quad(lambda z:g(s*z)*N.pdf(z),-12,12,points=[-k/s,k/s])[0] for w,s in comps)
    psi=lambda x:max(-k,min(k,x))
    return E(lambda x:psi(x)**2)/E(lambda x:float(abs(x)<=k))**2, 1/(4*sum(w*N.pdf(0)/s for w,s in comps)**2), E(lambda x:x*x)
p('S06',V(.1),V(0))
# S07
for n in (10,100,1000):
    x=np.linspace(-n**.5+1e-9,8,400001) if n<70 else np.linspace(-8,8,400001)
    p('S07exp',n, sqrt(n)*np.max(np.abs(stats.gamma.cdf(n+x*sqrt(n),n)-N.cdf(x))), 1/(3*sqrt(2*pi)))
    kk=np.arange(n+1); z=(kk-n/2)/(sqrt(n)/2)
    F=stats.binom.cdf(kk,n,.5); F0=np.r_[0,F[:-1]]
    p('S07bin',n, sqrt(n)*max(np.max(np.abs(F-N.cdf(z))),np.max(np.abs(F0-N.cdf(z)))),1/sqrt(2*pi))
# S08
p('S08',[1-2*stats.t.sf(1.96*sqrt((n-1)/n),n-1) for n in (10,20,50)])
# S09 Hodges
def hod(n):
    c=n**.25
    def m(h): # h=sqrt n theta ; n*MSE
        # Z~N(h,1); est 0 if |Z|<c
        A=lambda a:(a*N.pdf(a)+N.sf(a)) # int_a^inf z^2 phi
        up=A(c-h) if c-h>=0 else 1-A(h-c)
        lo=A(c+h) if c+h>=0 else 1-A(-c-h)
        return up+lo+h*h*(N.cdf(c-h)-N.cdf(-c-h))
    r=optimize.minimize_scalar(lambda h:-m(h),bounds=(c*.3,c*1.2),method='bounded')
    return m(0),-r.fun,r.x
p('S09',hod(100),hod(10**4))
# S10
for t in (0,10,40):
    kk=np.arange(0,400); p('S10',t,10-64*np.sum(stats.poisson.pmf(kk,t/2)/(8+2*kk)))
# S11
p('S11',[2*stats.t.sf(1.96*sqrt(1-2/K),K-2) for K in (10,20,50)])
p('S12',(1+.81)/(1-.81),'S13',2/pi*atan(2/2.38),2*N.cdf(-1.19))
P=N.sf(4); p('S14',P,sqrt((1-P)/P),sqrt(exp(16)*N.sf(8)/P**2-1))
# S15
def rep(K,c=1.96):
    # recursive density of S_k on grid
    g=np.linspace(-c*sqrt(K),c*sqrt(K),4001);h=g[1]-g[0]
    f=N.pdf(g)*(np.abs(g)<c);
    w=np.ones_like(g)
    f=np.where(np.abs(g)<=c,N.pdf(g),0)
    ker=N.pdf(g[:,None]-g[None,:])*h
    for k in range(2,K+1):
        f=ker@f; f=np.where(np.abs(g)<=c*sqrt(k),f,0)
    return 1-f.sum()*h
p('S15',[round(rep(K),4) for K in (2,5,10)])
p('S16',2*integrate.quad(lambda x:x*special.expit(x)*N.pdf(x),-12,12)[0])
def cov(n,p0):
    k=np.arange(n+1);ph=k/n;z=1.959964
    w=np.abs(ph-p0)<=z*np.sqrt(ph*(1-ph)/n)
    c=(ph+z*z/(2*n))/(1+z*z/n);hw=z/(1+z*z/n)*np.sqrt(ph*(1-ph)/n+z*z/4/n/n)
    pm=stats.binom.pmf(k,n,p0);return pm[w].sum(),pm[np.abs(c-p0)<=hw].sum()
p('S17',cov(50,.05))
# D
p('D05',sqrt(2)*special.gamma(.75)/special.gamma(.25))
p('D10',cosh(sqrt(2))**-.5,'D11',2*N.sf(3),exp(9)-1,'D14',2*N.cdf(1)-1)
odd=np.arange(1,51,2);p('D15',1/(2*pi**2),np.sum(1/(pi**2*odd**2)))
for n in (100,1000):
    lp=stats.binom.logsf(ceil(.7*n-1e-9)-1,n,.5);I7=.7*log(1.4)+.3*log(.6);p('D16',I7,-lp/n,exp(-n*I7-lp))
# survival
p('V01',exp(-2)*(exp(1.5)-1)/1.5)
def info(b): # two groups half, S0=e^-t,S1=e^{-r t}
    r=exp(b)
    g=lambda t:(.5*exp(-t)*.5*r*exp(-r*t))/(.5*exp(-t)+.5*r*exp(-r*t))
    return integrate.quad(g,0,60)[0]
p('V02',info(log(2)),1/sqrt(200*info(log(2))),1/sqrt(50))
def hr(c):
    h0=.5; S0=lambda t:exp(-.5*t); h1=lambda t:.5 if t<1 else .25
    S1=lambda t:exp(-.5*min(t,1)-.25*max(t-1,0))
    def U(b):
        g=lambda t:(S1(t)*h1(t)*S0(t)-exp(b)*S1(t)*S0(t)*h0)/(S0(t)+exp(b)*S1(t))
        return integrate.quad(g,0,1)[0]+integrate.quad(g,1,c)[0]
    return exp(optimize.brentq(U,-3,3))
p('V03',[round(hr(c),4) for c in (1.5,2,4,10)])
for d in (5,10):
    for nn in (100,500): p('V04',d,nn,2*exp(special.gammaln(nn+1)-special.gammaln(nn-d+1)-special.gammaln(2*nn+1)+special.gammaln(2*nn-d+1)),2**(1-d))
p('V05',(1-exp(-1.5))/3,1-exp(-.5),1-exp(-.5)+1-exp(-1.))
# ml
p('L02',50/49,.5+100/99,'L03',sqrt(.5/(pi*100)),'exact',2*0+np.sum(stats.binom.pmf(np.arange(101),100,.5)*np.abs(np.arange(101)/100-.5)))
p('L01 new',1+10/39)
p('E max',integrate.quad(lambda x:x*20*N.pdf(x)*N.cdf(x)**19,-10,10)[0]*sqrt(.21/200)+.7)
k=np.arange(201);F=stats.binom.cdf(k,200,.7)**20;p('Emax exact',np.sum(k/200*np.diff(np.r_[0,F])))
p('CP',stats.beta.ppf(.025,18,3),stats.beta.ppf(.975,19,2))
p('conf',stats.beta.std(46,5),stats.beta.mean(46,5))
