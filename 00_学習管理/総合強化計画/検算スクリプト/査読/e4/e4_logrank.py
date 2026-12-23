
import numpy as np
rng=np.random.default_rng(3);R=400000;n1,n=20,50
T=rng.exponential(size=(R,n));C=rng.exponential(1/.3,size=(R,n));X=np.minimum(T,C);D=T<=C;g=np.r_[np.ones(n1),np.zeros(n-n1)]
o=np.argsort(X,1);D=np.take_along_axis(D,o,1);G=g[o];Y=n-np.arange(n);Y1=np.cumsum(G[:,::-1],1)[:,::-1]
Z=(D*(G-Y1/Y)).sum(1);V=(D*Y1*(Y-Y1)/Y**2).sum(1);print("logrank cens .3:",Z.mean(),Z.var(),Z.var()*(2/R)**.5,V.mean())
