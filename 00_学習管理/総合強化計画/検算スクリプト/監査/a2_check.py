import itertools, math
import numpy as np, sympy as sp
from fractions import Fraction as F
# 1. two-stage sampling exact enumeration
rng=np.random.default_rng(1)
Nc,M,m,k=4,4,2,2
Y=[[F(int(v)) for v in r] for r in rng.integers(0,20,(Nc,M))]
mu=sum(sum(r) for r in Y)/F(Nc*M)
vals=[]
for cl in itertools.combinations(range(Nc),m):
    subs=[list(itertools.combinations(Y[c],k)) for c in cl]
    for s in itertools.product(*subs):
        vals.append(sum(sum(t) for t in s)/F(m*k))
V=sum((v-mu)**2 for v in vals)/len(vals)
cm=[sum(r)/F(M) for r in Y]
S1=sum((c-mu)**2 for c in cm)/F(Nc-1)
S2=sum((y-c)**2 for r,c in zip(Y,cm) for y in r)/F(Nc*(M-1))
f1,f2=F(m,Nc),F(k,M)
print('mean ok',sum(vals)/len(vals)==mu)
print('exact',float(V),'note',float((1-f1)*S1/m+f1*(1-f2)*S2/(m*k)),'cochran',float((1-f1)*S1/m+(1-f2)*S2/(m*k)), V==(1-f1)*S1/m+(1-f2)*S2/(m*k))
# 2. U(0,theta): MSE max vs 2Xbar
for n in range(1,6): print(n,F(2,(n+1)*(n+2)),F(1,3*n))
# 3. incomplete minimal sufficient but UMVUE exists: P(-1)=p, P(k)=q^2 p^k
p=sp.symbols('p',positive=True); K=sp.symbols('K',integer=True,nonnegative=True)
S=sum(j*p**j for j in range(0,40))*(1-p)**2-p
print('E[X] approx 0:',[float(S.subs(p,v)) for v in (0.1,0.3,0.5)])
# 4. misclassification information ratio
h1,h2,pi=.05,.15,.2; l=h2+(1-h1-h2)*pi
print('info ratio',(1-h1-h2)**2*pi*(1-pi)/(l*(1-l)),'note',(1-h1-h2)**2)
# 5. AIC bias under misspecification: model N(th,1), truth N(0,s2)
n=50;s2=3.;X=rng.normal(0,s2**.5,(400000,n));xb=X.mean(1)
b=-.5*((X-xb[:,None])**2).mean(1)+.5*(s2+xb**2)
print('AIC bias*n',b.mean()*n,'k=1')
# 6. Hodges at theta=0
for n in (100,10000):
    xb=rng.normal(0,1/math.sqrt(n),10**6); T=np.where(abs(xb)>n**-.25,xb,xb/2)
    print('Hodges nVar',n,n*T.var())
# 7. mixed sign x: variances b0,b1,b2
x=np.array([-1.,2.,1.5]) ; print('b0,b1,b2',(1/x**2).sum()/9,3/x.sum()**2,1/(x**2).sum())
x=np.array([-1.,1.,1.]) ; print('b0,b1,b2',(1/x**2).sum()/9,3/x.sum()**2,1/(x**2).sum())
# 8. bias/sd of max of U(0,1)
for n in (10,1000): print('bias/sd',(1/(n+1))/math.sqrt(n/((n+1)**2*(n+2))))
# 9. finite variance but nVar mismatch: Xbar + n*eps, P(eps=+-1)=1/(2n^2)
for n in (10,1000): print('nVar',n*(1/n+n**2*n**-2.))
