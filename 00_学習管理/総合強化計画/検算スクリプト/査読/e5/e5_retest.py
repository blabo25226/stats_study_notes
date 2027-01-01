# E5 review: pre-planned single retest (new seed, ~4x samples) of the four lines with |z|>1.5 in e5_mc.py
import numpy as np
from math import sqrt, exp, pi
rng=np.random.default_rng(777)
def rep(tag,smp,th):
    m=smp.mean(); se=smp.std()/sqrt(len(smp)); print(f"{tag:36s} {m:9.4f} +- {se:.4f} theory {th:9.4f} z={(m-th)/se:+.2f}",flush=True)
a,b=.3,.7; WT=rng.normal(size=4000000); rep("BSDE Y0 (c=0)",WT*np.exp(a+b*WT-b*b/2),b*exp(a))
# skew BM: |walk| is a reflected walk, sign of the current excursion is Bernoulli(alpha); simulate the full walk anyway
al=.7; M=160000; n=1000; X=np.zeros(M,np.int32)
for _ in range(n):
    r=rng.random(M); X+=np.where(r<np.where(X==0,al,.5),1,-1).astype(np.int32)
rep("skew P(X>0|X!=0)",(X[X!=0]>0)*1.,al)
# finite-n expectation: E|S_n| for the simple walk instead of the n->inf limit
from scipy.stats import binom
k=np.arange(n+1); EabsS=(np.abs(2*k-n)*binom.pmf(k,n,.5)).sum(); rep("skew E X (exact finite n)",X/sqrt(n),(2*al-1)*EabsS/sqrt(n))
Mr,n=12000,60; b0=.8; Z=rng.normal(size=(Mr,n)); T=rng.exponential(np.exp(-b0*Z)); C=rng.exponential(1.2,(Mr,n)); X=np.minimum(T,C); d=T<=C
o=np.argsort(-X,axis=1); Z=np.take_along_axis(Z,o,1); d=np.take_along_axis(d,o,1); e=np.exp(b0*Z)
s0=e.cumsum(1); s1=(e*Z).cumsum(1); s2=(e*Z*Z).cumsum(1); U=(d*(Z-s1/s0)).sum(1); J=(d*(s2/s0-(s1/s0)**2)).sum(1)
rep("Cox score mean",U,0.); rep("Cox score^2 - info",U*U-J,0.)
