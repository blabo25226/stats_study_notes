# R4 ML4-8 pretest level; R4 ML1-6 / R7 L06 : selection outside / inside CV on pure noise
import numpy as np
from scipy import stats
from math import sqrt
rng=np.random.default_rng(20261224)
R=400000;n1,n2=10,40
x=2*rng.standard_normal((R,n1));y=rng.standard_normal((R,n2))
m1,m2=x.mean(1),y.mean(1);v1,v2=x.var(1,ddof=1),y.var(1,ddof=1)
sp_=((n1-1)*v1+(n2-1)*v2)/(n1+n2-2);ts=np.abs(m1-m2)/np.sqrt(sp_*(1/n1+1/n2));rs=ts>stats.t.isf(.025,n1+n2-2)
se2=v1/n1+v2/n2;df=se2**2/((v1/n1)**2/(n1-1)+(v2/n2)**2/(n2-1));tw=np.abs(m1-m2)/np.sqrt(se2);rw=tw>stats.t.isf(.025,df)
F=v1/v2;pf=2*np.minimum(stats.f.cdf(F,n1-1,n2-1),stats.f.sf(F,n1-1,n2-1))
# Levene (mean) and Brown-Forsythe
def lev(cen):
    a=np.abs(x-cen(x,1)[:,None]);b=np.abs(y-cen(y,1)[:,None]);g=(a.sum(1)+b.sum(1))/(n1+n2)
    ma,mb=a.mean(1),b.mean(1);num=n1*(ma-g)**2+n2*(mb-g)**2;den=((a-ma[:,None])**2).sum(1)+((b-mb[:,None])**2).sum(1)
    return stats.f.sf(num/den*(n1+n2-2),1,n1+n2-2)
print('student',rs.mean(),'welch',rw.mean(),'se',sqrt(.05*.95/R))
for nm,pv in (('F',pf),('Levene mean',lev(np.mean)),('BF median',lev(np.median))):
    print('pretest',nm,np.where(pv<.05,rw,rs).mean(),'reject pretest',(pv<.05).mean())
# --- noise CV
def one(labels,outside,scheme,p=5000,n=50,top=10):
    X=rng.standard_normal((n,p)).astype(np.float32)
    y=np.r_[np.zeros(n//2),np.ones(n-n//2)] if labels=='balanced' else rng.integers(0,2,n).astype(float)
    if scheme=='loo': folds=[np.array([i]) for i in range(n)]
    elif scheme=='strat':
        a=rng.permutation(np.where(y==0)[0]);b=rng.permutation(np.where(y==1)[0]);folds=[np.r_[a[k::5],b[k::5]] for k in range(5)]
    else:
        q=rng.permutation(n);folds=[q[k::5] for k in range(5)]
    def sel(X,y):
        a,b=X[y==0],X[y==1];t=(a.mean(0)-b.mean(0))/np.sqrt(a.var(0)/len(a)+b.var(0)/len(b)+1e-9);return np.argpartition(-np.abs(t),top)[:top]
    glob=sel(X,y);ok=0
    for f in folds:
        tr=np.setdiff1d(np.arange(n),f);yt=y[tr];s=glob if outside else sel(X[tr],yt)
        A=X[tr][:,s];mu0,mu1=A[yt==0].mean(0),A[yt==1].mean(0);n0,n1_=(yt==0).sum(),(yt==1).sum()
        S=((A[yt==0]-mu0).T@(A[yt==0]-mu0)+(A[yt==1]-mu1).T@(A[yt==1]-mu1))/(len(tr)-2)
        w=np.linalg.solve(S,mu1-mu0);sc=(X[f][:,s]-(mu0+mu1)/2)@w+np.log(n1_/n0);ok+=((sc>0)==(y[f]==1)).sum()
    return ok/n
for lab,out,sch,R in (('balanced',True,'rand',150),('balanced',False,'rand',500),('balanced',False,'strat',500),('iid',False,'rand',500),('balanced',False,'loo',60),('iid',False,'loo',60)):
    r=np.array([one(lab,out,sch) for _ in range(R)]);print(lab,'outside' if out else 'inside',sch,r.mean(),r.std(ddof=1)/sqrt(R),'z vs .5',(r.mean()-.5)/(r.std(ddof=1)/sqrt(R)))
