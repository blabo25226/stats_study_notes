# E5 review: deterministic numerics (quadrature, ODE, eigenvalues)
import numpy as np, mpmath as mp
from scipy import integrate, optimize, special, linalg
from math import gamma, pi, sqrt, sin, cos, exp, log
def out(tag,*v): print(f"{tag:52s}", *v)

# --- S1 2.4 constants ---
for a in (0.5,1.0,1.5):
    c1=gamma(1+a)*sin(pi*a/2)/pi; c2=2**a*gamma((1+a)/2)/(sqrt(pi)*abs(special.gamma(-a/2)))
    I=2*c1*(mp.quad(lambda z:(1-mp.cos(z))*z**(-1-a),[0,1])+mp.quad(lambda z:z**(-1-a),[1,mp.inf])-mp.quadosc(lambda z:mp.cos(z)*z**(-1-a),[1,mp.inf],omega=1))
    out(f"S1 c_alpha a={a}",c1,c2,float(I))
P=lambda x:1/(pi*(1-x*x+x**4))
out("S1 ex2.5 mass",2*integrate.quad(P,0,np.inf)[0])
for kk in (0.4,1.7):
    out(f"S1 ex2.5 cf k={kk}",2*integrate.quad(P,0,np.inf,weight='cos',wvar=kk)[0], exp(-kk/2)*(cos(sqrt(3)/2*kk)+sin(sqrt(3)/2*kk)/sqrt(3)))
# --- S1 fBm: sum rho, fOU variance by spectral integral, ACF power law
for H in (0.3,0.7):
    k=np.arange(-50,51); rho=.5*(abs(k+1.)**(2*H)-2*abs(k*1.)**(2*H)+abs(k-1.)**(2*H))
    out(f"S1 sum rho H={H}",rho.sum(),51**(2*H)-50**(2*H))
    th,s=1.3,0.8; C=s*s*gamma(2*H+1)*sin(pi*H)/(2*pi)
    V=2*C*(integrate.quad(lambda w:w**(1-2*H)/(th**2+w*w),0,1)[0]+integrate.quad(lambda w:w**(1-2*H)/(th**2+w*w),1,np.inf)[0])
    out(f"S1 fOU var H={H}",V,s*s*gamma(2*H+1)/(2*th**(2*H)))
    tt=40.
    ac=2*C*mp.quadosc(lambda w:mp.cos(w*tt)*w**(1-2*H)/(th**2+w*w),[0,mp.inf],omega=tt)
    out(f"S1 fOU acf t=40 H={H}",float(ac),"asym",s*s*H*(2*H-1)/th**2*tt**(2*H-2),"exp would be",V*exp(-th*tt))
# --- S1 4.3 area correction: V1=(y2,0),V2=(0,y1), spinning path; limit drift A12[V1,V2]=(1/2)(-y1,y2)
n=40.
f=lambda t,y:[y[1]*(-n*sin(n*n*t)), y[0]*(n*cos(n*n*t))]
sol=integrate.solve_ivp(f,(0,1),[1,1],rtol=1e-9,atol=1e-10,max_step=1e-3)
out("S1 area drift n=40",sol.y[:,-1],"theory",exp(-.5),exp(.5))
# --- S1 5.2: K=e^{-t}+e^{-2t} : X alone Markov? (Gaussian criterion)
def Rk(K,s,t): return integrate.quad(lambda u:K(s-u)*K(t-u),0,min(s,t))[0]
for name,K in (("single exp",lambda t:exp(-t)),("two exp",lambda t:exp(-t)+exp(-2*t))):
    out(f"S1 5.2 Markov defect {name}",Rk(K,1,3)*Rk(K,2,2)-Rk(K,1,2)*Rk(K,2,3))
# --- S1 SDDE: variance by int r(t)^2, spectral integral, formula
def fund(a,b,tau,Tmax=60,N=400):
    h=tau/N; M=int(Tmax/h); r=np.zeros(M+1); r[0]=1
    for i in range(M):
        d0=r[i-N] if i>=N else 0.; d1=r[i+1-N] if i+1>=N else 0.
        k1=-a*r[i]-b*d0; k2=-a*(r[i]+h*k1)-b*d1; r[i+1]=r[i]+h*(k1+k2)/2
    return h,r
for a,b,tau in ((0,1,.25),(0,1,.5),(0,1,1.),(0,1,1.2),(.5,1.,1.)):
    h,r=fund(a,b,tau); V=integrate.simpson(r*r,dx=h)
    Sp=integrate.quad(lambda w:1/abs(1j*w+a+b*np.exp(-1j*w*tau))**2,0,200,limit=2000)[0]/pi+1/(200*pi)
    fm=(1+sin(b*tau))/(2*b*cos(b*tau)) if a==0 else float('nan')
    kt=integrate.simpson(r[:-int(round(tau/h))]*r[int(round(tau/h)):],dx=h)
    out(f"S1 SDDE a={a} b={b} tau={tau}: int r^2,spec,formula",V,Sp,fm,"K(tau)",kt)
w=special.lambertw(-1.0); out("S1 lambda b tau=1",w,"b tau=1.7",special.lambertw(-1.7))
out("S1 lambda at 1/e-/+",special.lambertw(-1/np.e+1e-3),special.lambertw(-1/np.e-1e-3))
# tau_c: a=.3,b=1
a,b=.3,1.; om=sqrt(b*b-a*a); tc=np.arccos(-a/b)/om
out("S1 tau_c char eq resid",abs(1j*om+a+b*np.exp(-1j*om*tc)))
lamf=lambda tau:special.lambertw(-b*tau*np.exp(a*tau))/tau-a
out("S1 Re lambda at tau_c*(.98,1.02)",lamf(.98*tc).real,lamf(1.02*tc).real)

# --- S2 Dawson ---
def mom(m,s,th=1.):
    f=lambda x:np.exp(-2/s**2*(x**4/4-x**2/2+th*x*x/2-th*m*x)); g=np.linspace(-4,4,2001); p=f(g); p/=p.sum()
    M=(g*p).sum(); return M,((g-M)**2*p).sum()
sc=optimize.brentq(lambda s:2/s**2*mom(0,s)[1]-1,.5,2); out("S2 Dawson sigma_c",sc,"closed",2*sqrt(2)*gamma(.75)/gamma(.25))
for s in (.6,.9,.95,.96,1.1):
    ms=np.linspace(1e-3,2,400); F=np.array([mom(m,s)[0]-m for m in ms]); out(f"S2 Dawson # positive roots s={s}",int((np.sign(F[1:])!=np.sign(F[:-1])).sum()))
# --- Kuramoto ---
DD=.5
for K in (.9,1.1,2.):
    F=lambda r:special.ive(1,K*r/DD)/special.ive(0,K*r/DD)-r
    try: rr=optimize.brentq(F,1e-3,1)
    except ValueError: rr=0
    out(f"S2 Kuramoto r K={K}",rr)
# linear growth with frequency spread: K_c formula via dispersion (Lorentz g): K_c should be 2(D+gam)
gam=.3; I=integrate.quad(lambda w:gam/pi/(w*w+gam**2)*DD/(DD**2+w*w),-np.inf,np.inf)[0]
out("S2 Kuramoto K_c lorentz",2/I,2*(DD+gam))
# --- inverse Gaussian hazard shape ---
from scipy.stats import norm
def ig(t,x0,mu=1.,s=1.):
    f=x0/(s*np.sqrt(2*pi*t**3))*np.exp(-(x0-mu*t)**2/(2*s*s*t))
    S=norm.cdf((x0-mu*t)/(s*np.sqrt(t)))-np.exp(2*mu*x0/s**2+norm.logcdf(-(x0+mu*t)/(s*np.sqrt(t))))
    return f,S
mp.mp.dps=60
def hz(t,x0):
    t=mp.mpf(t);x0=mp.mpf(x0); f=x0/mp.sqrt(2*mp.pi*t**3)*mp.exp(-(x0-t)**2/(2*t))
    S=mp.ncdf((x0-t)/mp.sqrt(t))-mp.exp(2*x0)*mp.ncdf(-(x0+t)/mp.sqrt(t)); return f/S
for x0 in (.1,1,5,20):
    ts=[x0*x0*q for q in (.01,.03,.1,.33)]+[x0*q for q in (.5,1,2,4,8,20)]+[2000,8000]; ts=sorted(ts)
    hs=[float(hz(q,x0)) for q in ts]; i=int(np.argmax(hs))
    out(f"S2 IG hazard x0={x0} max h={hs[i]:.4f} at t={ts[i]:.3g}; h(0+)={hs[0]:.2e}; h(2000)={hs[-2]:.6f} h(8000)={hs[-1]:.6f} lim .5")
out("X IG: (h-1/2)*t at t=2000,8000 (x0=1)",float((hz(2000,1)-.5)*2000),float((hz(8000,1)-.5)*8000)," mu=0: h*t",)
f0=lambda t:1/mp.sqrt(2*mp.pi*t**3)*mp.exp(-1/(2*t))/(2*mp.ncdf(1/mp.sqrt(t))-1); out("X mu=0 h*t t=1e4",float(f0(mp.mpf(10**4))*10**4))
mp.mp.dps=15
# --- X Kramers ---
Uf=lambda x:x**4/4-x*x/2
def gen(eps,lo,hi,N,absorb):
    x=np.linspace(lo,hi,N); h=x[1]-x[0]
    mid=Uf((x[1:]+x[:-1])/2); up=eps/h**2*np.exp(-(mid-Uf(x[:-1]))/eps); dn=eps/h**2*np.exp(-(mid-Uf(x[1:]))/eps)
    d=np.zeros(N); d[:-1]-=up; d[1:]-=dn
    if absorb: d[-1]-=eps/h**2   # absorbing just past the last node
    return -d, -np.sqrt(up*dn)
for eps in (.05,.03,.02):
    kK=sqrt(2*1)/(2*pi)*exp(-.25/eps); row=[]
    d,e=gen(eps,-2.2,2.2,4001,False); row.append(linalg.eigh_tridiagonal(d,e,select='i',select_range=(1,1))[0][0]/(2*kK))
    for hi in (0.,.5,1.,1.1,1.2,1.3,1.5):
        d,e=gen(eps,-2.2,hi,4001,True); row.append(linalg.eigh_tridiagonal(d,e,select='i',select_range=(0,0))[0][0]/kK)
    out(f"X Kramers eps={eps} gap/2k; lam1/k abs at 0,.5,1,1.1,1.2,1.3,1.5",np.round(row,3))
out("X climb U(x)-U(1) for 1.1,1.2,1.3,1.4,1.5",[round(Uf(q)-Uf(1),3) for q in(1.1,1.2,1.3,1.4,1.5)],"dU=.25")
# --- X survival series vs. FD, lambda1 numbers
mu,s,l=.7,1.3,2.; ka=mu/s**2
def Sser(t,x):
    k=np.arange(1,400); w=k*pi/l; lam=mu**2/(2*s*s)+s*s*w*w/2
    return 2/l*np.exp(-ka*x)*np.sum(w*(1-(-1.)**k*np.exp(ka*l))/(ka**2+w*w)*np.sin(w*x)*np.exp(-lam*t))
# image method (independent)
def Simg(t,x):
    y=np.linspace(0,l,20001); p=0
    for n in range(-20,21):
        p=p+np.exp(-(y-x-2*n*l)**2/(2*s*s*t))-np.exp(-(y+x-2*n*l)**2/(2*s*s*t))
    p=p/np.sqrt(2*pi*s*s*t)*np.exp(ka*(y-x)-mu**2*t/(2*s*s)); return integrate.simpson(p,x=y)
out("X 5.4 S series vs images",[(round(Sser(t,x),8),round(Simg(t,x),8)) for t,x in((.1,.5),(.5,1.),(1.5,1.6))])
# --- X population: Cox process likelihood product formula (2-state latent)
q01,q10=.7,1.1; G=np.array([[-q01,q01],[q10,-q10]]); cv=np.array([.5,3.]); mu0=np.array([.4,.6]); T=1.5
A=G.T-np.diag(cv); C=np.diag(cv); Ex=linalg.expm
p0=Ex(T*A)@mu0; P0=p0.sum()
P1=integrate.quad(lambda t:(Ex((T-t)*A)@C@Ex(t*A)@mu0).sum(),0,T)[0]
P2=integrate.dblquad(lambda t1,t2:(Ex((T-t2)*A)@C@Ex((t2-t1)*A)@C@Ex(t1*A)@mu0).sum(),0,T,0,lambda t2:t2,epsabs=1e-6)[0]
rng=np.random.default_rng(5); M=200000; I=(rng.random(M)<.6).astype(int); tm=np.zeros(M); Lam=np.zeros(M); act=np.ones(M,bool)
while act.any():
    rt=np.where(I==0,q01,q10); dt=rng.exponential(1/rt); dt=np.minimum(dt,T-tm); Lam+=np.where(act,cv[I]*dt,0); tm=np.where(act,tm+dt,tm); act=tm<T-1e-12; I=np.where(act,1-I,I)
out("X 9.2 Cox product formula P(N=0,1,2)",P0,P1,P2,"MC",np.exp(-Lam).mean(),(Lam*np.exp(-Lam)).mean(),(Lam**2/2*np.exp(-Lam)).mean())
# --- X 10.1 rank probability = partial likelihood, uncensored/no ties/fixed covariate
r=np.array([1.,2.5,.6]); E=rng.exponential(1/r,size=(2000000,3)); o=np.argsort(E,axis=1)
pr=np.mean((o==[1,0,2]).all(1)); out("X 10.1 P(rank order 2,1,3) MC vs PL",pr,r[1]/r.sum()*r[0]/(r[0]+r[2]))
# --- X profile likelihood
nn=80; Z=rng.normal(size=nn); Tt=rng.exponential(np.exp(-.7*Z)); Cc=rng.exponential(1.5,nn); X=np.minimum(Tt,Cc); dl=Tt<=Cc
for be in(-.4,1.1):
    ev=np.where(dl)[0]; S0=np.array([np.exp(be*Z[X>=X[i]]).sum() for i in ev]); pl=(be*Z[ev]-np.log(S0)).sum(); ak=1/S0
    A0=np.array([ak[X[ev]<=X[j]].sum() for j in range(nn)]); full=(np.log(ak)+be*Z[ev]).sum()-(A0*np.exp(be*Z)).sum()
    out(f"X profile-PL beta={be}",full-pl,"-D",-len(ev))
# --- X interval average, OU Poisson variance, frailty
k=lambda u:np.where(u<1,u,2-u); g=np.linspace(0,2,200001); out("X 7.2 var,cov",integrate.simpson(k(g)**2,x=g),integrate.simpson(k(g[g<=1])*k(g[g<=1]+1),x=g[g<=1]))

