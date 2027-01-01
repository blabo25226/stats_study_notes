# B05: bistable, actions and mean transition times CME vs CLE
import numpy as np
from scipy import integrate, optimize
from math import *
b=lambda x:.1+4*x**4/(16+x**4); d=lambda x:x
rts=[];g=np.linspace(0.001,6,60001);v=b(g)-d(g)
for i in np.where(v[1:]*v[:-1]<0)[0]: rts.append(optimize.brentq(lambda x:b(x)-d(x),g[i],g[i+1]))
print('roots',rts)
lo,mid,hi=rts
for A,B in ((lo,mid),(hi,mid)):
    print(A,'->',B,'CME',integrate.quad(lambda x:log(d(x)/b(x)),A,B)[0],'CLE',integrate.quad(lambda x:2*(d(x)-b(x))/(d(x)+b(x)),A,B)[0])
def cme(V,start,target):
    # mean time start->target (up): birth death
    lam=lambda n:V*b(n/V);mu=lambda n:float(n)
    # T_n = time n->n+1 ; T_n=1/lam+mu/lam T_{n-1}
    T=0;tot=0
    for n in range(0,target):
        T=1/lam(n)+(mu(n)/lam(n))*T
        if n>=start: tot+=T
    return tot
def cle(V,x0,x1,left=0.):
    G=np.linspace(left,x1,400001);h=G[1]-G[0]
    a=(b(G)+d(G))/V;dr=b(G)-d(G)
    psi=2*dr/a;Phi=np.r_[0,np.cumsum((psi[1:]+psi[:-1])/2*h)]
    m=2/a*np.exp(Phi);c=np.r_[0,np.cumsum((m[1:]+m[:-1])/2*h)]
    y=np.exp(-Phi)*c;i=np.searchsorted(G,x0-1e-12);return ((y[i+1:]+y[i:-1])/2).sum()*h
for V in (5,10,20,40):
    for nm,t in (('mid',mid),('hi',hi)):
        s=round(lo*V);tt=round(t*V)
        print(V,nm,cme(V,s,tt),cle(V,s/V,tt/V),cle(V,s/V,tt/V)/cme(V,s,tt), 'reflect0; x0=lo:',cle(V,lo,t)/cme(V,s,tt))
