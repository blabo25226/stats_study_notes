# E5 review: decisive test of E[U^2]=E[info] for the Cox score (exact identity), n=20 and n=60, new seeds.
import numpy as np
from math import sqrt
def run(n,Mr,chunks,seed):
    rng=np.random.default_rng(seed); A=[];B=[];I=[]
    for _ in range(chunks):
        Z=rng.normal(size=(Mr,n)); T=rng.exponential(np.exp(-.8*Z)); C=rng.exponential(1.2,(Mr,n)); X=np.minimum(T,C); d=T<=C
        o=np.argsort(-X,axis=1); Z=np.take_along_axis(Z,o,1); d=np.take_along_axis(d,o,1); e=np.exp(.8*Z)
        s0=e.cumsum(1); s1=(e*Z).cumsum(1); s2=(e*Z*Z).cumsum(1); U=(d*(Z-s1/s0)).sum(1); J=(d*(s2/s0-(s1/s0)**2)).sum(1)
        A.append(U); B.append(U*U-J); I.append(J)
    A=np.concatenate(A);B=np.concatenate(B);I=np.concatenate(I)
    for nm,q in(("mean U",A),("U^2-info",B)):
        se=q.std()/sqrt(len(q)); print(f"n={n} reps={len(q)} {nm:9s} {q.mean():+.4f} +- {se:.4f} z={q.mean()/se:+.2f}  (mean info {I.mean():.3f})",flush=True)
run(20,20000,20,101); run(60,20000,10,102)
