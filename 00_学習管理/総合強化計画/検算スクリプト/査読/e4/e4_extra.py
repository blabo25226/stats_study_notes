
import functools;print=functools.partial(print,flush=True)
import numpy as np
from scipy import linalg, stats, integrate
rng=np.random.default_rng(11)
D,w=.5,2.;M=40000;x=rng.normal(size=(M,2))*np.sqrt(D);x0=x.copy();h=.004
for _ in range(250):x=x+h*(-x+w*np.c_[-x[:,1],x[:,0]])+np.sqrt(2*D*h)*rng.normal(size=(M,2))
print("rot cov",x.T@x0/M,"theory",D*np.exp(-1)*np.array([[np.cos(w),-np.sin(w)],[np.sin(w),np.cos(w)]]))
# Yaglom limit for drifted BM c=2 mu=1
c,mu=2.,1.
S=lambda t:stats.norm.cdf((c-mu*t)/t**.5)-np.exp(2*mu*c)*stats.norm.cdf((-c-mu*t)/t**.5)
y=np.linspace(0,12,1201)
for t in (20,100,400):
    p=(stats.norm.pdf((y-c+mu*t)/t**.5)-np.exp(2*mu*c)*stats.norm.pdf((y+c+mu*t)/t**.5))/t**.5
    print("Yaglom t",t,abs(p/S(t)-mu**2*y*np.exp(-mu*y)).max())
# Keizer: X->2X (b n), X death n + 2X->X comp ; Omega; QSD
for Om in (10,20,30):
    N=6*Om;n=np.arange(1,N+1);lam=3.*n;m=n+n*(n-1)/Om;lam[-1]=0
    Q=np.diag(-(lam+m))+np.diag(lam[:-1],-1)+np.diag(m[1:],1);ev,v=np.linalg.eig(Q);i=np.argmax(ev.real);q=abs(v[:,i].real);q/=q.sum()
    print("Keizer Om",Om,"lambda0",-ev[i].real,"QSD mean/Om",(n*q).sum()/Om,"det fp 2")
# CLT initial condition: birth-death X(0)=Om(x0+Om^-1/4): scaled mean diverges
for Om in (1e2,1e4,1e6): print("CLT init",Om,Om**.5*(Om**-.25*np.exp(-1)))
# Lyapunov/HJ quasi potential 1D V=2U for sqrt(eps)
# noncollapsibility: binary X p=.5, e^gamma=20, r=1.5: HR(t)
a=np.array([.05,.2,.4,.8]);m=lambda a:(np.exp(-a)+20*np.exp(-20*a))/(np.exp(-a)+np.exp(-20*a));print("HR(A)",a,1.5*m(1.5*a)/m(a))
