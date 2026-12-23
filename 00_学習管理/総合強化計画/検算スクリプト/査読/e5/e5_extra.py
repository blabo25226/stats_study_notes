# E5 review: follow-ups. (1) explosion breaks mass conservation though L1=0. (2) area-correction convergence.
# (3) free-energy dissipation for nonlinear FP. (4) interval exit, reflecting far end: increasing hazard is possible there.
import numpy as np
from scipy import integrate, linalg
from math import sin, cos, exp, pi
# (1) pure birth w(n)=n^2 from n=1: mass(t)=P(sum E_n/n^2 > t)
rng=np.random.default_rng(1); n=np.arange(1,2001); S=np.array([(rng.exponential(size=2000)/n**2).sum() for _ in range(20000)])
for t in (1.,2.,4.):
    k=np.arange(1,60); print("(1) total mass t=",t,"MC",(S>t).mean(),"exact",2*np.sum((-1.)**(k-1)*np.exp(-k*k*t)))
# (2)
for N in (20.,80.):
    f=lambda t,y:[y[1]*(-N*sin(N*N*t)), y[0]*(N*cos(N*N*t))]
    s=integrate.solve_ivp(f,(0,1),[1,1],rtol=1e-8,atol=1e-10,max_step=.5/N**2)
    # remove the O(1/n) displacement x(1)-x(0) at first order
    dx=(cos(N*N)-1)/N; dy=sin(N*N)/N; y=s.y[:,-1]
    print("(2) n=",N,y,"theory",exp(-.5),exp(.5),"max err*n",np.abs(y-[exp(-.5),exp(.5)]).max()*N)
# (3) dF/dt=-int p|grad dF/dp|^2, V=x^4/4-x^2/2, W=x^2/2*th, D
D,th=.3,1.; x=np.linspace(-4,4,1601); h=x[1]-x[0]; V=x**4/4-x**2/2
def mu(p): m=(x*p).sum()*h; m2=(x*x*p).sum()*h; return V+th*(x*x/2-x*m+m2/2)+D*np.log(p)
def FF(p): m=(x*p).sum()*h; m2=(x*x*p).sum()*h; return h*(V*p).sum()+.5*th*(m2-m*m)+D*h*(p*np.log(p)).sum()
def rhs(p):
    g=np.diff(mu(p))/h; pm=(p[1:]+p[:-1])/2; J=-pm*g; return -np.diff(np.r_[0,J,0])/h, h*(pm*g*g).sum()
p=.6*np.exp(-(x-1)**2)+.4*np.exp(-(x+1.2)**2/.8)+1e-9*0+1e-12; p/=p.sum()*h
d,diss=rhs(p); e=1e-7; print("(3) dF/dt",(FF(p+e*d)-FF(p-e*d))/(2*e),"-dissipation",-diss)
# (4) hazard for BM with drift toward 0, reflecting wall at l=3, start at wall
N=600; l=3.; h=l/N; mu_=1.; up=np.full(N,.5/h**2-mu_/(2*h)); dn=np.full(N,.5/h**2+mu_/(2*h)); up[-1]=0
A=np.diag(-(up+dn))+np.diag(up[:-1],-1)+np.diag(dn[1:],1); w,VR=linalg.eig(A); w=w.real; VR=VR.real; c0=np.linalg.solve(VR,np.eye(N)[-1])
hz=[]
for t in (.5,1,2,4,8,16):
    q=VR@(c0*np.exp(w*t)); hz.append(dn[0]*q[0]/q.sum())
print("(4) reflecting far wall, start at wall, hazard:",np.round(hz,5),"lambda1",-w.max())
