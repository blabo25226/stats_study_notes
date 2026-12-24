"""E9: B5 (functional analysis) checks."""
import numpy as np, sympy as sp, re
from scipy import integrate, linalg, sparse, special
from scipy.sparse.linalg import eigsh, spsolve, splu
def ok(n,v): print(("OK  " if v else "NG  ")+n)
# ground state transform in 2D
x,y=sp.symbols('x y',real=True); b,D=sp.symbols('beta D',positive=True); U=sp.Function('U')(x,y); g=sp.Function('g')(x,y)
L=lambda f:D*sp.exp(b*U)*sum(sp.diff(sp.exp(-b*U)*sp.diff(f,q),q) for q in (x,y))
W=b**2/4*(sp.diff(U,x)**2+sp.diff(U,y)**2)-b/2*(sp.diff(U,x,2)+sp.diff(U,y,2))
ok('ground state transform 2D',sp.simplify(-sp.exp(-b*U/2)*L(sp.exp(b*U/2)*g)-D*(-sp.diff(g,x,2)-sp.diff(g,y,2)+W*g))==0)
# P28 counterexample: non-constant a, L=(1/2)(a f')' has Ito drift a'/2 != 0 and is symmetric in L2(dx)
f=sp.Function('f')(x); a=2+sp.cos(x); h=sp.Function('h')(x)
Lf=lambda f:sp.diff(a,x)/2*sp.diff(f,x)+a/2*sp.diff(f,x,2)
bdry=(h*sp.diff(f,x)-f*sp.diff(h,x))*a/2
ok('P28: drift a\'/2 != 0 but h Lf - f Lh is an exact derivative (symmetric in L2(dx))',sp.simplify(h*Lf(f)-f*Lf(h)-sp.diff(bdry,x))==0)
# Sec 25: compact resolvent + ker=const is not enough for phi=int P_t f : L=d/dtheta
t=sp.symbols('t',positive=True); print('  rotation: int_0^T sin(th+t)dt =',sp.integrate(sp.sin(x+t),(t,0,sp.Symbol('T',positive=True))),'(no limit) but -phi\'=sin has phi=cos')
# OU: phi=x/theta, sigma_f^2
th,s=sp.symbols('theta sigma',positive=True); v=s**2/(2*th); print('  OU 2<phi,f>=',sp.simplify(2*v/th),' int a phi\'^2=',s**2/th**2)
z=sp.symbols('z')
ok('OU Hermite',all(sp.simplify(-th*x*sp.diff(q,x)+s**2/2*sp.diff(q,x,2)+n*th*q)==0 for n in range(6) for q in [sp.expand((sp.hermite(n,x*sp.sqrt(2*th)/s/sp.sqrt(2))*sp.Rational(1,2)**sp.Rational(n,2)))]))
# Green, Volterra, KL
G=lambda x,y:np.minimum(x,y)*(1-np.maximum(x,y)); n=300; q=(np.arange(n)+.5)/n
print('Green eig*n^2pi^2',(linalg.eigvalsh(G(q[:,None],q[None])/n)[::-1][:4]*np.pi**2*np.arange(1,5)**2),' trace',(q*(1-q)).mean())
e=linalg.eigvalsh(np.minimum(q[:,None],q[None])/n)[::-1]; print('KL eig*((k-.5)pi)^2',e[:4]*((np.arange(1,5)-.5)*np.pi)**2,'sum',e.sum(),' tail N=50 *pi^2N',e[50:].sum()*np.pi**2*50)
V=np.tril(np.ones((200,200)),-1)/200; print('Volterra sp.radius(strict lower)=0; norm',np.linalg.norm(V+np.eye(200)/400,2),2/np.pi)
# shift perturbation
for N,ep in ((20,1e-8),(100,1e-8)):
    J=np.diag(np.ones(N-1),1).astype(float); J[-1,0]=ep; w=np.abs(np.linalg.eigvals(J)); print('  shift',N,w.min(),w.max(),ep**(1/N))
# Gibbs, Lebesgue const
print('Gibbs overshoot/jump',(special.sici(np.pi)[0]/np.pi-.5)*100)
def leb(n):
    r=0; K=2*n+1; edges=np.linspace(0,np.pi,K//2+2);
    zz=np.unique(np.concatenate([[0],2*np.pi*np.arange(1,n+1)/K,[np.pi]]))
    return sum(abs(integrate.quad(lambda u:np.sin((n+.5)*u)/np.sin(u/2) if u>0 else 2*n+1,zz[i],zz[i+1])[0]) for i in range(len(zz)-1))/np.pi
print('Lebesgue - 4/pi^2 ln n',[leb(n)-4/np.pi**2*np.log(n) for n in (10,60)])
# deficiency spaces / Robin
print('ker(A*-i): -iu\'=iu ->',sp.dsolve(-sp.I*f.diff(x)-sp.I*f,f),'; ker(A*+i):',sp.dsolve(-sp.I*f.diff(x)+sp.I*f,f))
# boundary conditions eigenvalues of -d2/dx2 on (0,1)
n=200;hh=1/n; T=lambda m:np.diag(2*np.ones(m))-np.diag(np.ones(m-1),1)-np.diag(np.ones(m-1),-1)
Dm=T(n-1)/hh**2; Nm=T(n); Nm[0,0]=Nm[-1,-1]=1; Pm=T(n); Pm[0,-1]=Pm[-1,0]=-1
print('Dir',linalg.eigvalsh(Dm)[:3]/np.pi**2,'Neu',linalg.eigvalsh(Nm/hh**2)[:3]/np.pi**2,'Per',linalg.eigvalsh(Pm/hh**2)[:5]/np.pi**2)
# HO
X=np.linspace(-10,10,2001); d=X[1]-X[0]; print('HO',linalg.eigh_tridiagonal(2/d**2+X**2,-np.ones(2000)/d**2,select='i',select_range=(0,4))[0])
# nilpotent semigroup, forward Euler limit
lam=-4/hh**2; print('fwd Euler factor at dt=h^2/2:',1+hh**2/2*lam)
# Tikhonov sup, sup s e^{-ts}
al=.03; ss=np.linspace(0,5,200001); print('Tikh',(ss/(ss**2+al)).max(),1/(2*np.sqrt(al)))
for nu in (.5,1,2): # rate: ||x_a-x|| <= sup al s^{2nu}/(s^2+al)
    print('  source nu',nu,'exponent of bias in alpha',np.polyfit(np.log([1e-3,1e-4,1e-5]),np.log([(A*np.linspace(0,1,200001)**(2*nu)/(np.linspace(0,1,200001)**2+A)).max() for A in (1e-3,1e-4,1e-5)]),1)[0])
# u_lambda scaling, Poincare: symbolic exponent
p,nn,la=sp.symbols('p n lambda',positive=True); ok('critical scaling',sp.simplify((nn-p)/p+1-nn/p)==0 and sp.simplify((nn-p)/p*(nn*p/(nn-p))-nn)==0)
# Hardy constant: u=r^{-1/2+eps}
# Kakutani handled by hand. Lifson-Jackson
print('I0(1)^-2',special.iv(0,1)**-2)
# Kramers eigenvalue ratio and asymptotics
def gap(beta,n=4000):
    xx=np.linspace(-3,3,n+1); xc=(xx[1:]+xx[:-1])/2; h=xx[1]-xx[0]; Uf=lambda x:x**4/4-x**2/2
    # exp(-beta*U) は beta=60 で 0 に潰れて 0 除算になるので、差をとってから指数にする
    Uc,Ue=Uf(xc),Uf(xx[1:-1]); c0=1/beta/h**2
    dg=np.zeros(n); dg[:-1]+=c0*np.exp(-beta*(Ue-Uc[:-1])); dg[1:]+=c0*np.exp(-beta*(Ue-Uc[1:]))
    off=-c0*np.exp(-beta*(Ue-(Uc[1:]+Uc[:-1])/2))
    return linalg.eigh_tridiagonal(dg,off,select='i',select_range=(0,1))[0][1]
for be in (12,16,20,40,60): r=gap(be)/(2*np.sqrt(2)/(2*np.pi)*np.exp(-be/4)); print('  beta',be,'lam1/2k',r,' beta*(1-r)',be*(1-r))
# ---- Deff: exact variance growth by PDE of X (unwrapped) from x=0 and x=pi, beta=D=1, U=cos x
Lh=30*np.pi; m=6000; xx=np.linspace(-Lh,Lh,m+1); xc=(xx[1:]+xx[:-1])/2; h=xx[1]-xx[0]; Uc=np.cos
pi_=np.exp(-Uc(xc)); c=np.exp(-Uc(xx[1:-1]))/h**2
A=sparse.diags([np.r_[-c,0]*0,],[0],shape=(m,m)).tolil()
dg=np.zeros(m); dg[:-1]-=c/pi_[:-1]; dg[1:]-=c/pi_[1:]
A=sparse.diags([c/pi_[:-1],dg,c/pi_[1:]],[-1,0,1]).tocsc()   # dp/dt=A p, p_i/pi_i flux form
dt=.05; lu=splu(sparse.identity(m,format='csc')-dt/2*A); B=sparse.identity(m,format='csc')+dt/2*A
for x0 in (0.,np.pi):
    pr=np.exp(-(xc-x0)**2/(2*.03**2)); pr/=pr.sum(); v={}
    for i in range(1,4001):
        pr=lu.solve(B@pr) if i>4 else spsolve(sparse.identity(m,format='csc')-dt*A,pr)
        if i in (2000,4000): v[i]=(pr*xc**2).sum()-(pr*xc).sum()**2
    print('  x0',x0,'Var(200)/400',v[4000]/400,' slope (V200-V100)/200',(v[4000]-v[2000])/200,' intercept',2*v[2000]-v[4000],' mass',pr.sum())
# --- problem counts and pages in B5
txt=open(__import__('pathlib').Path(__file__).resolve().parents[3]/'設計書'/'設計書_B5_関数解析.md',encoding='utf-8').read()
body=txt[txt.index('### 3.1'):txt.index('### 3.5')]; tot=dict(A=0,B=0,C=0,D=0); cnt=0
for ln in body.splitlines():
    if ln.startswith('- **演習'):
        cnt+=1; seg=ln.split('**:',1)[1].split('。')[0]
        for k,vv in re.findall(r'([ABCD])(\d+)',seg): tot[k]+=int(vv)
print('exercise lines',cnt,tot,sum(tot.values()))
