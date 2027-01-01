import numpy as np
from scipy import stats, special as sp, integrate, optimize
rng=np.random.default_rng(1)
# 1 geometric: lambda*p*X_p vs Exp(1); p X_p/lambda vs Exp(lambda)
p=1e-3; lam=3.0; q=1-p
def tail(c,t): # P(c*X_p>t)
    return q**(np.floor(t/c)+1)
print("geo P(lam p X>1)=",tail(lam*p,1.0)," e^-1=",np.exp(-1)," e^{-1/3}=",np.exp(-1/3))
print("geo P(pX/lam>1)=",tail(p/lam,1.0)," e^-3=",np.exp(-3))
# 2 Cauchy: number of distinct stationary points, joint vs location-only
def nll(th,x):
    m,lg=th; g=np.exp(lg); return -np.sum(lg-np.log((x-m)**2+g*g))
def grad(th,x):
    m,lg=th; g=np.exp(lg); d=(x-m)**2+g*g
    return -np.array([np.sum(2*(x-m)/d), len(x)-np.sum(2*g*g/d)])
multi=0; loc_multi=0; T=150
for _ in range(T):
    n=rng.integers(3,8); x=np.sort(rng.standard_cauchy(n))
    sols=[]
    for m0 in np.r_[x,(x[1:]+x[:-1])/2]:
        for lg0 in (-2,0,1.5):
            r=optimize.minimize(nll,[m0,lg0],args=(x,),jac=grad,method="BFGS",options=dict(gtol=1e-9))
            if np.linalg.norm(grad(r.x,x))<1e-5 and not any(np.linalg.norm(r.x-s)<1e-2 for s in sols): sols.append(r.x)
    multi+=len(sols)>1
    # location only, gamma=1
    g=np.linspace(x[0]-1,x[-1]+1,200001); f=-np.sum(np.log((x[:,None]-g)**2+1),0) if False else sum(-np.log((xi-g)**2+1) for xi in x)
    loc_multi+=np.sum((f[1:-1]>f[:-2])&(f[1:-1]>f[2:]))>1
print("Cauchy joint multimodal",multi,"/",T," location-only multimodal",loc_multi,"/",T)
# 3 Laplace prior posterior mean
for yb in (0.3,0.0):
    f=lambda m:np.exp(-2*(m-yb)**2-2*abs(m))
    a=integrate.quad(f,-8,0)[0]+integrate.quad(f,0,8)[0]
    b=integrate.quad(lambda m:m*f(m),-8,0)[0]+integrate.quad(lambda m:m*f(m),0,8)[0]
    print("Laplace post mean ybar",yb,b/a)
# 4 capture-recapture relative sd
h=stats.hypergeom(800,200,100); k=np.arange(1,101); w=h.pmf(k); w/=w.sum(); t=20000/k
print("recapture rel sd",np.sqrt(np.sum(w*t*t)-np.sum(w*t)**2)/800,"mean",np.sum(w*t))
# 5 regression to the mean counterexample
X=np.array([-2,-1,1,2.]); Y=np.array([-2,1,-1,2.])
print("RTM corr",np.corrcoef(X,Y)[0,1]," E[Y|X=2]=2, formula",2*np.corrcoef(X,Y)[0,1])
# 6 RR collapsibility: common RR=2, p0=(.1,.4), weights .5
print("RR marg",(0.5*.2+.5*.8)/(0.5*.1+.5*.4))
# 7 scores by finite difference
x=np.array([.3,1.2,2.5,.8,4.]); n=len(x); psi=sp.digamma
def lF(u,v): return stats.f.logpdf(x,u,v).sum()
u,v=3.,7.; L=np.log(x).sum();A=np.log(1+u*x/v).sum();B=(x/(v+u*x)).sum(); e=1e-5
su=n/2*(psi((u+v)/2)-psi(u/2)+np.log(u/v)+1)+L/2-A/2-(u+v)/2*B
sv=n/2*(psi((u+v)/2)-psi(v/2)-u/v)-A/2+u*(u+v)/(2*v)*B
print("F score",su-(lF(u+e,v)-lF(u-e,v))/2/e, sv-(lF(u,v+e)-lF(u,v-e))/2/e)
nu=3.; st=n/2*(psi((nu+1)/2)-psi(nu/2)-1/nu)-.5*np.log(1+x*x/nu).sum()+(nu+1)/(2*nu)*(x*x/(nu+x*x)).sum()
print("t score",st-(stats.t.logpdf(x,nu+e).sum()-stats.t.logpdf(x,nu-e).sum())/2/e)
y=np.array([0,1,5,2,7]);S=y.sum()
lp=lambda r:stats.nbinom.logpmf(y,r,n*r/(n*r+S)).sum()
r=2.3;print("NB prof",(psi(r+y)-psi(r)).sum()+n*np.log(n*r/(n*r+S))-(lp(r+e)-lp(r-e))/2/e)
m,nn=3,9;print("F var",stats.f.var(m,nn)-2*nn**2*(m+nn-2)/(m*(nn-2)**2*(nn-4)))
# German tank var
N,k0=12,4; ks=np.arange(k0,N+1); pm=sp.comb(ks-1,k0-1)/sp.comb(N,k0); est=(k0+1)/k0*ks-1
print("tank",(pm*est).sum(),(pm*est**2).sum()-(pm*est).sum()**2,(N-k0)*(N+1)/(k0*(k0+2)))
# logistic
g=np.linspace(-6,6,100001);print("logis",np.max(abs(1/(1+np.exp(-g))-stats.norm.cdf(g/1.702))))
# truncated: gamma known scale, truncated at x>1: is MLE==moment eq?  score uses E log X
al=2.; tr=1.; Z=stats.gamma.sf(tr,al); sm=np.array([1.2,1.5,3.,6.])
ll=lambda a:(stats.gamma.logpdf(sm,a)-np.log(stats.gamma.sf(tr,a))).sum()
mle=optimize.minimize_scalar(lambda a:-ll(a),bounds=(.01,30),method='bounded').x
mean=lambda a:a*stats.gamma.sf(tr,a+1)/stats.gamma.sf(tr,a)
mom=optimize.brentq(lambda a:mean(a)-sm.mean(),.01,30); print("trunc gamma MLE",mle,"moment",mom)
# formula sheet: brute-force rank tests, Cochran var, logrank
import itertools
nr=7; W=[sum(i+1 for i in range(nr) if b>>i&1) for b in range(2**nr)]
print("W+",np.mean(W),nr*(nr+1)/4,np.var(W),nr*(nr+1)*(2*nr+1)/24)
mm,nn=3,5; R=[sum(c) for c in itertools.combinations(range(1,9),mm)]
print("R",np.mean(R),mm*9/2,np.var(R),mm*nn*9/12)
hh=stats.hypergeom(20,9,10);print("hg",hh.mean(),hh.var(),9900/7600)
