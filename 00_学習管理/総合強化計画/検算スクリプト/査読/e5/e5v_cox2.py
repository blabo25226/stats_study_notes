# exact (event-driven) simulation, 2e6 paths, one pre-specified rerun of the z=2.2 item
import numpy as np
rng=np.random.default_rng(20261224); n=2_000_000; T=1.5
q=np.array([0.5,1.2]); c=np.array([0.4,2.0])
s=(rng.random(n)<0.3).astype(int); t=np.zeros(n); occ=np.zeros(n); act=np.arange(n)
while act.size:
    w=rng.exponential(size=act.size)/q[s[act]]
    d=np.minimum(w,T-t[act]); occ[act]+=c[s[act]]*d; t[act]+=d
    s[act]=1-s[act]; act=act[t[act]<T-1e-12]
N=rng.poisson(occ)
for k,p in enumerate([0.3412399601,0.3069782863,0.1803010011]):
    m=(N==k).mean(); print(k,m,p,"z=",(m-p)/np.sqrt(p*(1-p)/n))
