import sympy as sp, numpy as np
from scipy.stats import poisson
x,t,d,kp,km,k,g,n,y,h=sp.symbols('x t d k_p k_m k gamma n y h',positive=True)
# 1. Gaussian solution mean at var b2 t
a=d*(kp-km); b2=d**2*(kp+km)
X=sp.symbols('X',real=True)
p=sp.exp(-(X-a*t)**2/(2*b2*t))/sp.sqrt(2*sp.pi*b2*t)
print('kinesin FP residual',sp.simplify((sp.diff(p,t)+a*sp.diff(p,X)-b2/2*sp.diff(p,X,2))/p))
# flux identity
A=sp.Function('a')(X,t);B=sp.Function('B')(X,t);P=sp.Function('p')(X,t)
J=A*P-sp.diff(B*P,X)/2
print('flux residual',sp.simplify(-sp.diff(J,X)-(-sp.diff(A*P,X)+sp.diff(B*P,X,2)/2)))
# inversion
v,D=sp.symbols('v D'); s=sp.solve([a-v,b2-D],[kp,km],dict=True)[0]; print('inversion',s)
r=0.4;vv=800.;dd=8.
print('r=0.4, v=800nm/s, d=8nm:', [float(s[q].subs({v:vv,D:r*vv*dd,d:dd})) for q in(kp,km)])
# birth-death increments over h from x0: mean/h, var/h
K,G,x0=20.,1.,30
for hh in [1e-1,1e-2,1e-3]:
    q=np.exp(-G*hh); m=x0*q+K/G*(1-q); V=x0*q*(1-q)+K/G*(1-q)
    print(hh,'incr mean',m-x0,'mean/h',(m-x0)/hh,'var',V,'var/h',V/hh,'a,b2=',K-G*x0,K+G*x0)
# stationary moments of FP: drift k-gx, diff k+gx ; stationary density
z=np.linspace(-K/G+1e-9,200,2000001);
logp=np.cumsum(2*(K-G*z)/(K+G*z))*(z[1]-z[0])-np.log(K+G*z); w=np.exp(logp-logp.max()); w/=w.sum()
mu=(w*z).sum(); print('stationary mean,var',mu,(w*(z-mu)**2).sum(),'P(x<0)',w[z<0].sum(),'expected',K/G)
