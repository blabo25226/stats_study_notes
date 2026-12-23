import numpy as np, itertools as it
from scipy import stats, special
rng=np.random.default_rng(1)
# 1. sign vs signed-rank power, Laplace vs normal shift
def power(gen,delta,n,B=3000):
    D=gen((B,n))+delta
    T=(D>0).sum(1)
    r=np.argsort(np.argsort(abs(D),1),1)+1
    W=(r*(D>0)).sum(1)
    zs=(T-n/2)/np.sqrt(n/4); zw=(W-n*(n+1)/4)/np.sqrt(n*(n+1)*(2*n+1)/24)
    return (abs(zs)>1.96).mean(),(abs(zw)>1.96).mean(),(abs(zs)>1.96).mean()
for nm,g in [('laplace',lambda s:rng.laplace(size=s)),('normal',lambda s:rng.normal(size=s))]:
    for n,d in [(100,.25),(400,.12)]:
        print(nm,n,'power sign,wilcoxon',power(g,d,n)[:2],'size',power(g,0,n)[:2])
# exact-size aware comparison: randomised calibration by z thresholds from null
def power_cal(g,d,n,B=6000):
    def st(D):
        T=(D>0).sum(1)+rng.uniform(-.5,.5,len(D)); r=np.argsort(np.argsort(abs(D),1),1)+1
        return abs(T-n/2),abs((r*(D>0)).sum(1)-n*(n+1)/4)
    a0,b0=st(g((B,n)));a1,b1=st(g((B,n))+d)
    return (a1>np.quantile(a0,.95)).mean(),(b1>np.quantile(b0,.95)).mean()
print('calibrated laplace',power_cal(lambda s:rng.laplace(size=s),.12,400))
# 2. Hodges-Lehmann sign, G(x)=F(x-D)
X=rng.normal(size=500);Y=rng.normal(size=500)+1.0
print('HL median X-Y',np.median(X[:,None]-Y[None]),' median Y-X',np.median(Y[:,None]-X[None]))
# 3. Cook
for r,h in [(0.5,.98),(1,.95)]: print('Cook',r,h,r*r/2*h/(1-h))
# explicit data simple regression with small studentized residual and high leverage
x=np.array([0.,.1,.2,.3,.4,.5,.6,.7,.8,20.]);
rng2=np.random.default_rng(3);
for s in range(200):
    y=1+rng2.normal(size=10); Xm=np.c_[np.ones(10),x];H=Xm@np.linalg.inv(Xm.T@Xm)@Xm.T
    e=y-H@y;h=np.diag(H);s2=e@e/8;r=e/np.sqrt(s2*(1-h));D=r**2/2*h/(1-h)
    if abs(r[-1])<0.6 and D[-1]>4: print('Cook data r,h,D',r[-1],h[-1],D[-1],s);break
# 4. gamma joint MLE beta independent of k ; cross info
Xg=np.c_[np.ones(300),rng.normal(size=300)];b=np.array([.3,.5]);k=2.5
from scipy.optimize import minimize
yg=rng.gamma(k,np.exp(Xg@b)/k)
def nl(p,k=None):
    kk=np.exp(p[2]) if k is None else k; mu=np.exp(Xg@p[:2])
    return -np.sum(kk*np.log(kk)-special.gammaln(kk)+(kk-1)*np.log(yg)-kk*np.log(mu)-kk*yg/mu)
o={'xatol':1e-9,'fatol':1e-10,'maxiter':20000,'maxfev':20000}
print('gamma joint',minimize(nl,[0,0,0],method='Nelder-Mead',options=o).x[:2],'k=1',minimize(nl,[0,0],args=(1.,),method='Nelder-Mead',options=o).x,'k=10',minimize(nl,[0,0],args=(10.,),method='Nelder-Mead',options=o).x)
# 5. numeric claims
print('ranksum exact',stats.mannwhitneyu([16,15,14,13,11,10,8,5],[12,9,7,6,4,3,2,1],method='exact'))
print('hyper',stats.hypergeom.sf(11,100,30,20),'size t',2*stats.t.sf(2.1358,18),'binom',2*stats.binom.cdf(11,36,.5))
print('KS',stats.kstwo.sf(.58,5),stats.kstwo.isf(.05,5),stats.kstwobign.isf(.05))
print(sorted(sum(c) for c in it.combinations([1,2,3,6,7,9],3)))
print(sorted(round(sum(c),1) for c in it.combinations([3.4,5.1,7.6,.6,1.3,4.8],3)))
# 6. Kendall var & tau_b vs gamma
n=5;ts=[]
for p in it.permutations(range(n)):
    ts.append(sum(np.sign(p[j]-p[i]) for i in range(n) for j in range(i+1,n))/10)
print('var tau',np.var(ts),2*15/(9*20))
a=[1,2,2,3,4];c=[1,1,2,3,3]
C=sum((a[i]-a[j])*(c[i]-c[j])>0 for i in range(5) for j in range(i));Dd=sum((a[i]-a[j])*(c[i]-c[j])<0 for i in range(5) for j in range(i))
print('tau_b',stats.kendalltau(a,c)[0],'gamma',(C-Dd)/(C+Dd))
# tie corrections, brute force
v=stats.rankdata([1,1,2,3,3,3,4]);m=3;R=[sum(s) for s in it.combinations(v,m)];N=7
print('tie ranksum',np.var(R),m*4/12*(N+1-(6+24)/(N*(N-1))))
r=stats.rankdata([1,1,2,3,3,3]);W=[sum(q for q,s in zip(r,S) if s) for S in it.product([0,1],repeat=6)]
print('tie signed',np.var(W),6*7*13/24-(6+24)/48)
