import numpy as np,re
from scipy import stats
from math import *
rng=np.random.default_rng(31415)
# Levene(mean) pretest through scipy's own tests
R=40000;c=0
for _ in range(R):
    x=2*rng.standard_normal(10);y=rng.standard_normal(40)
    ev=stats.levene(x,y,center='mean').pvalue>=.05
    c+=stats.ttest_ind(x,y,equal_var=ev).pvalue<.05
print('Levene pretest',c/R,sqrt(.083*.917/R))
# Lasso duplicate columns
from sklearn.linear_model import Lasso
X=rng.standard_normal((30,3));X[:,1]=X[:,0];y=X[:,0]*2+rng.standard_normal(30);n=30
obj=lambda b,l:((y-X@b)**2).sum()/(2*n)+l*np.abs(b).sum()
b=Lasso(alpha=.1,fit_intercept=False,tol=1e-12,max_iter=100000).fit(X,y).coef_;s=b[0]+b[1]
print('lasso',b,[obj(np.array([t*s,(1-t)*s,b[2]]),.1) for t in (0,.3,1)])
# S11 cluster means exact statement
K=10;m=5;D=rng.standard_normal((400000,2,m));a=D.mean(2);ss=((D-a[:,:,None])**2).sum(2);w=np.abs(a[:,0]-a[:,1])/np.sqrt(ss.sum(1)/m**2);print('S11 K=10',(w>1.959964).mean())
# table integrity + anchors
base=str(__import__('pathlib').Path(__file__).resolve().parents[3]/'設計書')+'/'
for f in ('設計書_R4_機械学習・LLM・Decision Model.md','設計書_R7_数値シミュレーション教材.md'):
    L=open(base+f,encoding='utf-8').read().split('\n');prev=None
    for i,l in enumerate(L,1):
        if l.startswith('|'):
            k=l.count('|')
            if prev and k!=prev: print('col mismatch',f,i,k,prev)
            prev=k
        else: prev=None
        if '$$' not in l and l.count('$')%2: print('odd $',f,i)
    print(f,'H1',sum(l.startswith('# ') for l in L),'$$',sum(l.strip()=='$$' for l in L))
    cat=[l for l in L if re.match(r'\| [MSDPBVL]\d\d ',l)];print('catalog rows',len(cat))
