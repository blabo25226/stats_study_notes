import os
os.environ["OMP_NUM_THREADS"]="2"
import numpy as np, sympy as sp
from scipy.linalg import expm
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq
from scipy.special import iv
import scipy.sparse as ss, scipy.sparse.linalg as sl
from fractions import Fraction as Fr
import random

# --- P28
x=sp.symbols('x',real=True); a=2+sp.cos(x)
f,h=[sp.Function(n)(x) for n in 'fh']
L=lambda u,b: b*u.diff(x)+a*u.diff(x,2)/2
b=a.diff(x)/2
print("P28 residual", sp.simplify(h*L(f,b)-f*L(h,b)-sp.diff(a*(h*f.diff(x)-f*h.diff(x))/2,x)))

# --- intercept: E_x[e^{iqX_t}], X' = sin X + sqrt2 dW  (U=cos x, beta=D=1)
def var(t,x0,M=24,q=1e-2):
    ks=np.arange(-M,M+1)
    def u(q):
        A=np.zeros((2*M+1,2*M+1),complex)
        for j,k in enumerate(ks):
            A[j,j]+=-(k+q)**2
            c=1j*(k+q)                       # sin x f' ; sin x=(e^{ix}-e^{-ix})/(2i)
            if j+1<=2*M: A[j+1,j]+=c/(2j)
            if j-1>=0:   A[j-1,j]+=-c/(2j)
        v0=np.zeros(2*M+1,complex); v0[M]=1
        v=expm(A*t)@v0
        return np.sum(v*np.exp(1j*(ks+q)*x0))
    d=lambda q:(np.log(u(q))+np.log(u(-q))).real/(-q*q)
    return (4*d(q/2)-d(q))/3
for x0,n in ((0.,'top'),(np.pi,'valley')):
    v1,v2=var(20,x0),var(40,x0)
    print(n,"slope/2",(v2-v1)/40,"theory",1/iv(0,1)**2,"intercept",2*v1-v2, "Var(200)/400",((v2-v1)/20*200+2*v1-v2)/400)

# --- WKB / CLE barriers, SIS
fp=lambda y:.1+2*y*y/(1+y*y); fm=lambda y:y
r=[brentq(lambda y:fp(y)-y,*i) for i in((.05,.3),(.3,.8),(1,2))]
for g,n in ((lambda y:np.log(fm(y)/fp(y)),'CME'),(lambda y:2*(fm(y)-fp(y))/(fm(y)+fp(y)),'CLE')):
    print(n,[round(z,4) for z in r],quad(g,r[0],r[1])[0],-quad(g,r[1],r[2])[0])
for R in (2,5,10):
    print("SIS",R,np.log(R)-1+1/R,2/R*((R-1)-2*np.log((R+1)/2)),
      quad(lambda y:-np.log(1/(R*(1-y))),0,1-1/R)[0],quad(lambda y:2*(R*(1-y)-1)/(R*(1-y)+1),0,1-1/R)[0])

# --- Bendixson: predator-prey (zero trace at the fixed point) oscillates though self-interaction is absent there
s=solve_ivp(lambda t,z:[z[0]*(1-z[1]),z[1]*(z[0]-1)],(0,100),[2,1],rtol=1e-10,atol=1e-12,dense_output=True)
z=s.sol(np.linspace(80,100,4000))[0]; print("LV late max/min",z.max(),z.min())

# --- IPCW tie convention, exact
def ipcw(T,D,after):
    n=len(T); ts=sorted(set(T)); S=Fr(1);G=Fr(1);I=Fr(0)
    for t in ts:
        nj=sum(x>=t for x in T); d=sum(x==t and e for x,e in zip(T,D)); c=sum(x==t and not e for x,e in zip(T,D))
        if d: I+=Fr(d,1)/(n*G); S*=1-Fr(d,nj)
        m=nj-d if after else nj
        if c: G*=1-Fr(c,m)
        if 1-S!=I: return False
        if G==0: break
    return True
random.seed(3); ok=[0,0]
for _ in range(300):
    n=random.randint(4,12); T=[random.randint(1,5) for _ in range(n)]; D=[random.random()<.6 for _ in range(n)]
    ok[0]+=ipcw(T,D,True); ok[1]+=ipcw(T,D,False)
print("IPCW identity n-d:",ok[0],"/300  n:",ok[1],"/300")

# --- log-periodic
c=np.log(2)/(2*np.pi); La=lambda t:t**1.4*(1+.3*np.sin(2*np.pi*np.log2(t))*c)
t=np.geomspace(.01,100,20001); print("logper monotone",np.all(np.diff(La(t))>0),np.ptp(La(2*t)/La(t)),np.ptp(La(1.5*t)/La(t)))

# --- L-shape P1 FEM (= 5-point stencil), -Lap u=1: |u-u_h|^2 = int u - int u_h
E=[]
Ns=(16,32,64,128,256)
for N in Ns:
    m=2*N-1; hh=1/N; idx=-np.ones((2*N+1,2*N+1),int)
    I,J=np.meshgrid(range(2*N+1),range(2*N+1),indexing='ij')
    ins=(I>0)&(I<2*N)&(J>0)&(J<2*N)&~((I>=N)&(J>=N)); idx[ins]=np.arange(ins.sum()); n=ins.sum()
    A=ss.diags([np.full(n,4.)],[0],format='csr'); ii,jj=I[ins],J[ins]
    for di,dj in((1,0),(-1,0),(0,1),(0,-1)):
        k=idx[ii+di,jj+dj]; q=k>=0; A=A-ss.csr_matrix((np.ones(q.sum()),(np.arange(n)[q],k[q])),shape=(n,n))
    u=sl.spsolve(A.tocsc(),np.full(n,hh*hh)); E.append(u.sum()*hh*hh)
d=np.diff(E); print("L-shape int u_h",E,"H1 order from successive differences",.5*np.log2(d[:-1]/d[1:]))

# --- hazards of BM first passage mu<=0, x0=sigma=1
from scipy.stats import norm
def hz(mu,t):
    F=norm.cdf((mu*t-1)/np.sqrt(t))+np.exp(2*mu)*norm.cdf((-1-mu*t)/np.sqrt(t))
    return np.exp(-(1-mu*t)**2/(2*t))/np.sqrt(2*np.pi*t**3)/(1-F)
print("t*h mu=0",[t*hz(0,t) for t in(10,100,1e4)],"h mu=-.5",[hz(-.5,t) for t in(1,10,50)])
