"""E9: extra checks deciding the corrections."""
import numpy as np
from scipy import sparse, integrate, optimize
from scipy.sparse.linalg import splu
rng=np.random.default_rng(77)
# 1. intercept of Var(X_t) for start at hilltop x0=0 (U=cos x), grid refinement, T=25/50
def icpt(m,dt,x0,Lh=16*np.pi):
    xx=np.linspace(-Lh,Lh,m+1); xc=(xx[1:]+xx[:-1])/2; h=xx[1]-xx[0]; pi_=np.exp(-np.cos(xc)); c=np.exp(-np.cos(xx[1:-1]))/h**2
    dg=np.zeros(m); dg[:-1]-=c/pi_[:-1]; dg[1:]-=c/pi_[1:]; A=sparse.diags([c/pi_[:-1],dg,c/pi_[1:]],[-1,0,1]).tocsc(); I=sparse.identity(m,format='csc')
    lu=splu(I-dt/2*A); be=splu(I-dt/4*A); B=(I+dt/2*A).tocsr(); p=np.exp(-(xc-x0)**2/(2*.02**2)); p/=p.sum()
    for _ in range(4): p=be.solve(p)
    n=int(round(50/dt)); v={}
    for i in range(2,n+1):
        p=lu.solve(B@p)
        if i in(n//2,n): v[i]=(p*xc**2).sum()-(p*xc).sum()**2
    return (v[n]-v[n//2])/50, 2*v[n//2]-v[n]
for m,dt in((3200,.05),(6400,.025)): print('intercept x0=0',m,dt,icpt(m,dt,0.),' pi^2=',np.pi**2,flush=True)
print('expected Var/(2T) at T=200:',.62386+5.80/400,' with pi^2:',.62386+np.pi**2/400)
# 2. non-PH limit, large n
def cox(Y,d,Z):
    o=np.argsort(Y); d=d[o]; Z=Z[o]; b=0.
    for _ in range(8):
        w=np.exp(b*Z); s0=np.cumsum(w[::-1])[::-1]; E=np.cumsum((w*Z)[::-1])[::-1]/s0; I=(d*E*(1-E)).sum(); b+=(d*(Z-E)).sum()/I
    return b,1/np.sqrt(I)
n=1000000; Z=rng.integers(0,2,n)*1.; E=rng.exponential(size=n); T=np.where((Z==0)|(E<1),E,1+(E-1)/.4)
for c,th in((1.5,-.12598),(4.,-.28664)): print('nonPH',c,cox(np.minimum(T,c),(T<=c)*1.,Z),'P13',th,flush=True)
# 3. IPCW identity with event/censoring ties
def chk(conv):
    bad=0
    for _ in range(300):
        n=10; T=rng.integers(1,6,n); C=rng.integers(1,6,n); Y=np.minimum(T,C); d=T<=C; t0=3; S=1.; G={}; g=1.
        for u in range(1,7):
            G[u]=g; r=(Y>=u).sum(); dn=(d&(Y==u)).sum(); cn=(~d&(Y==u)).sum()
            if u<=t0 and r: S*=1-dn/r
            rr=r-dn if conv else r
            if rr>0: g*=1-cn/rr
        bad+=abs(np.mean([d[i]*(Y[i]<=t0)/G[Y[i]] for i in range(n)])-(1-S))>1e-12
    return bad
print('IPCW ties: mismatches with G risk set n_j-d_j:',chk(True),' with n_j:',chk(False))
# 4. viral model scaling with I0
def V(T0,I0,p): return integrate.solve_ivp(lambda t,y:[-.1*y[0]*y[2],.1*y[0]*y[2]-.5*y[1],p*y[1]-3*y[2]],(0,10),[T0,I0,.01],rtol=1e-10,atol=1e-13,t_eval=[2,5,10]).y[2]
print('viral I0=0:',np.abs(V(4,0,20)-V(2,0,40)).max(),' I0=0.1 fixed:',np.abs(V(4,.1,20)-V(2,.1,40)).max(),' I0 scaled:',np.abs(V(4,.1,20)-V(2,.05,40)).max())
# 5. FHN: two components, no delay, negative feedback + self activation -> sustained oscillation
y=integrate.solve_ivp(lambda t,y:[y[0]-y[0]**3/3-y[1]+.5,.08*(y[0]+.7-.8*y[1])],(0,600),[0,0],rtol=1e-8,t_eval=np.linspace(400,600,2000)).y[0]; print('FHN amplitude late',np.ptp(y))
# 6. Adair n_H <= number of sites
mx=0
for _ in range(3000):
    N=rng.integers(1,6); a=np.r_[1,np.exp(rng.normal(0,3,N))]; L=np.logspace(-6,6,400); i=np.arange(N+1); P=a*L[:,None]**i; th=(P*i).sum(1)/P.sum(1)/N; mx=max(mx,(np.gradient(np.log(th/(1-th)),np.log(L))/N).max())
print('max n_H/N',mx)
# 7. tristability existence in the self-activating toggle
def cnt(al,be,k,S,n):
    F=lambda x:[al*x[0]**n/(S**n+x[0]**n)+be*S**n/(S**n+x[1]**n)-k*x[0],al*x[1]**n/(S**n+x[1]**n)+be*S**n/(S**n+x[0]**n)-k*x[1]]; s=set()
    for a in np.linspace(0,(al+be)/k,14):
        for b in np.linspace(0,(al+be)/k,14):
            e=integrate.solve_ivp(lambda t,x:F(x),(0,300),[a,b+1e-4],rtol=1e-6).y[:,-1]; s.add(tuple(np.round(e,2)+0.))
    return sorted(s)
print('tristable a=b=k=1,S=.5,n=4',cnt(1,1,1,.5,4));
# 8. Erlang only: Gamma(a) kernel LT (1+s)^-a rational iff a integer -> no finite chain (statement by hand)
