# third-party verification of review E5 (independent of the reviewer's scripts)
import numpy as np, sympy as sp, mpmath as mp
from scipy.linalg import eigh_tridiagonal, expm
from scipy.integrate import quad

print("== F1 h-transform, 2D, general b,sigma")
t,x,y=sp.symbols('t x y',real=True)
b=[sp.Function('b1')(x,y),sp.Function('b2')(x,y)]
s=sp.Matrix(2,2,lambda i,j: sp.Function(f's{i}{j}')(x,y)); a=s*s.T
X=[x,y]
L=lambda g: sum(b[i]*sp.diff(g,X[i]) for i in range(2))+sp.Rational(1,2)*sum(a[i,j]*sp.diff(g,X[i],X[j]) for i in range(2) for j in range(2))
ph=sp.Function('phi')(t,x,y); f=sp.Function('f')(x,y)
target=L(f)+sum(a[i,j]*sp.diff(ph,X[j])/ph*sp.diff(f,X[i]) for i in range(2) for j in range(2))
new=(sp.diff(ph*f,t)+L(ph*f))/ph
print(" new-target-f*(phi_t+L phi)/phi =",sp.simplify(sp.expand(new-target-f*(sp.diff(ph,t)+L(ph))/ph)))
print(" old-target-f*L phi/phi =",sp.simplify(sp.expand(L(ph*f)/ph-target-f*L(ph)/ph)))

print("== F2 S^2: Laplace-Beltrami vs sum of 3 projected fields (coordinates)")
th,p=sp.symbols('theta phi',real=True)
g=sp.Function('g')(th,p)
n=sp.Matrix([sp.sin(th)*sp.cos(p),sp.sin(th)*sp.sin(p),sp.cos(th)])
eth=n.diff(th); eph=n.diff(p)/sp.sin(th)
V=lambda k,h: eth[k]*sp.diff(h,th)+eph[k]/sp.sin(th)*sp.diff(h,p)
S=sum(V(k,V(k,g)) for k in range(3))
LB=sp.diff(sp.sin(th)*sp.diff(g,th),th)/sp.sin(th)+sp.diff(g,p,2)/sp.sin(th)**2
print(" residual",sp.simplify(sp.expand(S-LB)))

print("== F3 inverse Gaussian hazard mu=sigma=1")
mp.mp.dps=60
def h(t,x0,mu=mp.mpf(1)):
    t=mp.mpf(t);x0=mp.mpf(x0)
    F=lambda z: mp.ncdf(z)
    dens=x0/mp.sqrt(2*mp.pi*t**3)*mp.exp(-(x0-mu*t)**2/(2*t))
    Sv=F((x0-mu*t)/mp.sqrt(t))-mp.exp(2*mu*x0)*F(-(x0+mu*t)/mp.sqrt(t))
    return dens/Sv
for x0 in ['0.1','1','5','20']:
    ts=[mp.mpf(10)**(mp.mpf(k)/40) for k in range(-160,161)]
    hs=[h(u,x0) for u in ts]
    d=[1 if hs[i+1]>hs[i] else -1 for i in range(len(hs)-1)]
    ch=sum(1 for i in range(len(d)-1) if d[i]!=d[i+1])
    print(" x0",x0,"max",mp.nstr(max(hs),6),"sign changes",ch,"first",d[0],"last",d[-1],"(h-1/2)t at 8000",mp.nstr((h(8000,x0)-0.5)*8000,6))
print(" mu=0: h*t at 1e6, x0=1:",mp.nstr(h(10**6,1,mp.mpf(0))*10**6,8))
print(" start from other QSD lambda=0.3 (mu=1): hazard should be 0.3")
mu=1.0;lam=0.3;ss=np.sqrt(mu*mu-2*lam)
nu=lambda z: np.exp(-(mu-ss)*z)-np.exp(-(mu+ss)*z)
Z=quad(nu,0,200)[0]
from scipy.stats import norm
def Sx(t,x0): return norm.cdf((x0-mu*t)/np.sqrt(t))-np.exp(2*mu*x0+norm.logcdf(-(x0+mu*t)/np.sqrt(t)))
SS=lambda t: quad(lambda z: nu(z)*Sx(t,z),0,150,limit=400)[0]/Z
for u in (0.5,2.,5.): print("  -log S/t",u,-np.log(SS(u))/u)

print("== F4 Kramers with asymmetric double well")
# U' = k (x+1)(x-c)(x-d) type: U = x^4/4 - x^2/2 + e*x
from scipy.optimize import brentq
def lam1(U,D,l,r,N=6000):
    xs=np.linspace(l,r,N+1); dx=xs[1]-xs[0]; Ux=U(xs)
    # states 0..N-1 alive, state N absorbed; reflecting at left
    up=D/dx**2*np.exp(-(Ux[1:]-Ux[:-1])/(2*D)); dn=D/dx**2*np.exp((Ux[1:]-Ux[:-1])/(2*D))
    diag=up.copy(); diag[1:]+=dn[:-1]
    off=-np.sqrt(up[:-1]*dn[:-1])
    return eigh_tridiagonal(diag,off,select='i',select_range=(0,0))[0][0]
for e in (0.0,0.08,-0.08):
    U=lambda z,e=e: z**4/4-z**2/2+e*z
    r=np.sort(np.roots([1,0,-1,e]).real); xl,xm,xr=r
    dU=U(xm)-U(xl); dUr=U(xm)-U(xr)
    D=0.02
    kK=np.sqrt((3*xl**2-1)*abs(3*xm**2-1))/(2*np.pi)*np.exp(-dU/D)
    print(f" e={e} dU(left)={dU:.4f} dU'(right)={dUr:.4f}")
    for hh in (0.,0.05,0.12,0.18,0.22,0.3,0.4):
        xa=xr if hh==0 else brentq(lambda z:U(z)-U(xr)-hh,xr,4)
        print(f"   climb h={hh:.2f} x_a={xa:.3f} lam1/kK={lam1(U,D,-2.6,xa)/kK:.4f}")

print("== F5 marginal likelihood of ranks = partial likelihood (exact integral, 3 subjects)")
c=[1.0,np.exp(0.7),np.exp(-0.4)]
A,B,C_=sp.symbols('A B C',positive=True); u1,u2,u3=sp.symbols('u1 u2 u3',positive=True)
I=sp.integrate(A*sp.exp(-A*u1)*sp.integrate(B*sp.exp(-B*u2)*sp.integrate(C_*sp.exp(-C_*u3),(u3,u2,sp.oo)),(u2,u1,sp.oo)),(u1,0,sp.oo))
print(" P(T1<T2<T3)-PL =",sp.simplify(I-A/(A+B+C_)*B/(B+C_)))

print("== F6 pure birth w=n^2 mass")
for T in (1.,2.):
    N=1500; q=np.zeros(N)
    print(" T",T,2*sum((-1)**(k-1)*np.exp(-k*k*T) for k in range(1,40)))
# numeric: P(sum E_n/n^2 > T)
rng=np.random.default_rng(5)
tot=np.zeros(200000)
for n_ in range(1,400): tot+=rng.exponential(size=tot.size)/n_**2
tot+=1/399.5
print(" MC P(no explosion by 1,2)",(tot>1).mean(),(tot>2).mean())

print("== Q2 Gaussian Volterra Markov test")
def R(K,s_,t_): return quad(lambda v:K(t_-v)*K(s_-v),0,min(s_,t_))[0]
for nm,K in (("exp",lambda v:np.exp(-v)),("exp+exp2",lambda v:np.exp(-v)+np.exp(-2*v))):
    s_,t_,u_=1,2,3
    print(" ",nm,R(K,s_,u_)*R(K,t_,t_)-R(K,s_,t_)*R(K,t_,u_))

print("== Cox likelihood product formula, 2-state, joint lifted chain vs integral")
Q=np.array([[-0.5,0.5],[1.2,-1.2]]);Cc=np.diag([0.4,2.0]);mu0=np.array([0.7,0.3]);T=1.5
M=Q-Cc
K=12
big=np.zeros((2*K,2*K))
for k in range(K):
    big[2*k:2*k+2,2*k:2*k+2]=M
    if k<K-1: big[2*k:2*k+2,2*k+2:2*k+4]=Cc
P=np.concatenate([mu0,np.zeros(2*K-2)])@expm(big*T)
print(" lifted P(N=0,1,2)",[P[2*k:2*k+2].sum() for k in range(3)])
one=np.ones(2)
gx,gw=np.polynomial.legendre.leggauss(30)
p0=mu0@expm(M*T)@one
p1=sum(w*T/2*(mu0@expm(M*(T/2*(z+1)))@Cc@expm(M*(T-T/2*(z+1)))@one) for z,w in zip(gx,gw))
p2=0
for z,w in zip(gx,gw):
    t2=T/2*(z+1)
    for z1,w1 in zip(gx,gw):
        t1=t2/2*(z1+1)
        p2+=w*T/2*w1*t2/2*(mu0@expm(M*t1)@Cc@expm(M*(t2-t1))@Cc@expm(M*(T-t2))@one)
print(" product  P(N=0,1,2)",[p0,p1,p2])
# direct simulation of N (thinning), independent of matrix formulas
nsim=100000; cnt=np.zeros(nsim,int); st=(rng.random(nsim)<0.3).astype(int); dt=0.0015
for _ in range(int(round(T/dt))):
    cnt+=rng.random(nsim)<np.diag(Cc)[st]*dt
    st=np.where(rng.random(nsim)<np.where(st==0,0.5,1.2)*dt,1-st,st)
print(" MC       P(N=0,1,2)",[(cnt==k).mean() for k in range(3)],"se~0.0014")
