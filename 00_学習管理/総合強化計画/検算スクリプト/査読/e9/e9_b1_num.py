"""E9: B1 numeric checks: telegraph, two-stage, WKB, extinction, Hopf points, MFPT, DDE, FKPP."""
import numpy as np, mpmath as mp
from scipy import integrate, optimize, linalg, sparse
from scipy.sparse.linalg import spsolve
from scipy.stats import nbinom
# --- telegraph: solve the CME null space (n<=N)
def tele(kon,koff,ks,d,N):
    m=2*(N+1); Q=sparse.lil_matrix((m,m)); ix=lambda s,n:2*n+s
    def add(i,j,r): Q[j,i]+=r; Q[i,i]-=r
    for n in range(N+1):
        add(ix(0,n),ix(1,n),kon); add(ix(1,n),ix(0,n),koff)
        if n<N: add(ix(1,n),ix(1,n+1),ks)
        if n>0:
            for s in (0,1): add(ix(s,n),ix(s,n-1),n*d)
    Q=Q.tocsr().tolil(); Q[0,:]=1; b=np.zeros(m); b[0]=1
    p=spsolve(Q.tocsc(),b); return p[0::2]+p[1::2]
kon,koff,ks,d=.7,1.3,15.,1.
p=tele(kon,koff,ks,d,90); n=np.arange(91); a,b,rho=kon/d,koff/d,ks/d
f=np.array([float(mp.mpf(rho)**int(i)/mp.factorial(int(i))*mp.rf(a,int(i))/mp.rf(a+b,int(i))*mp.hyp1f1(a+int(i),a+b+int(i),-rho)) for i in n])
mu=(n*p).sum(); print('telegraph maxdiff',abs(p-f).max(),'mean',mu,'Fano',((n-mu)**2*p).sum()/mu,'formula',1+rho*b/((a+b)*(a+b+1)))
bb=3.
for koff in (10,100,1000,10000):
    r=bb*koff; F=1+r*koff/((a+koff)*(a+koff+1))
    q=np.array([float(mp.quad(lambda x:mp.exp(-r*x+int(i)*mp.log(r*x)-mp.loggamma(int(i)+1))*x**(a-1)*(1-x)**(koff-1)/mp.beta(a,koff),[0,.2/koff,1./koff,5./koff,20./koff,min(1,100./koff)])) for i in range(12)])
    print('  burst limit koff',koff,'Fano',round(F,4),'max|P-NB| n<12',abs(q-nbinom.pmf(range(12),a,1/(1+bb))).max())
# --- two-stage: moment ODE via generic Lyapunov for linear propensities (exact)
km,dm,kp,dp=2,1,10,.2; mm,pp=km/dm,km/dm*kp/dp
A=np.array([[-dm,0],[kp,-dp]]); D=np.diag([km+dm*mm,kp*mm+dp*pp]); S=linalg.solve_continuous_lyapunov(A,-D)
print('two-stage Fano',S[1,1]/pp,1+kp/(dm+dp))
# --- bistable stationary law
fp=lambda x:.1+2*x*x/(1+x*x); fm=lambda x:x
rt=np.sort(np.roots([1,-2.1,1,-.1]).real); print('fixed pts',rt)
g=lambda x:np.log(fm(x)/fp(x)); gc=lambda x:2*(fm(x)-fp(x))/(fm(x)+fp(x))
print('WKB  low->s',integrate.quad(g,rt[0],rt[1])[0],' high->s',-integrate.quad(g,rt[1],rt[2])[0])
print('CLE  low->s',integrate.quad(gc,rt[0],rt[1])[0],' high->s',-integrate.quad(gc,rt[1],rt[2])[0])
for Om in (800,3200,12800):
    nn=np.arange(1,int(4*Om)); lp=np.concatenate([[0],np.cumsum(np.log(Om*fp((nn-1)/Om))-np.log(nn))])
    at=lambda x:lp[int(round(x*Om))]
    print('  Omega',Om,'exact barrier/Omega',(at(rt[0])-at(rt[1]))/Om,(at(rt[2])-at(rt[1]))/Om)
# --- extinction prob thm + p0(t)
lam=lambda n:1.*n/(1+.05*n)+.9*n; mu_=lambda n:.6*n+0.01*n   # arbitrary with A<inf
N=4000; j=np.arange(1,N); c=np.cumprod(mu_(j)/lam(j)); Asum=c.sum()
Nst=1500; i=np.arange(1,Nst); T=np.zeros((3,Nst-1)); l,m_=lam(i),mu_(i); T[1]=l+m_; T[0,1:]=-l[:-1]; T[2,:-1]=-m_[1:]; rhs=np.zeros(Nst-1); rhs[0]=m_[0]
h=linalg.solve_banded((1,1),T,rhs)
print('extinction',[(m,h[m-1],c[m-1:].sum()/(1+Asum)) for m in (1,2,5,20)])
la,mu1=1.,.6; tt=1.7; NN=400; Q=np.zeros((NN,NN))
for i in range(1,NN):
    Q[i,i]=-(la+mu1)*i; Q[i,i-1]=mu1*i
    if i<NN-1: Q[i,i+1]=la*i
E=np.exp((la-mu1)*tt); print('p0(t)',linalg.expm(Q[:200,:200]*tt)[1,0],mu1*(E-1)/(la*E-mu1),'ext prob m=2',(mu1/la)**2)
# --- toggle / repressilator thresholds through eigenvalues of full Jacobian
def us(al,n): return optimize.brentq(lambda u:u*(1+u**n)-al,0,al+1)
def tog(al,n): u=us(al,n); g=-n*al*u**(n-1)/(1+u**n)**2; return np.linalg.eigvals([[-1,g],[g,-1]]).real.max()
def rep(al,n): u=us(al,n); g=-n*al*u**(n-1)/(1+u**n)**2; return np.linalg.eigvals([[-1,0,g],[g,-1,0],[0,g,-1]]).real.max()
print('toggle ac n=2,3',optimize.brentq(lambda q:tog(q,2),1.1,5),optimize.brentq(lambda q:tog(q,3),.9,5),' n=1 max',max(tog(q,1) for q in (1,10,1e3,1e6)))
print('repress ac n=3',optimize.brentq(lambda q:rep(q,3),1.5,20),3*2**(1/3),' n=2 at 1e6',rep(1e6,2),' n=2.1 at 1e9',rep(1e9,2.1))
def nsol(al,n):
    u=np.linspace(1e-6,al+.5,400001); F=al/(1+(al/(1+u**n))**n)-u; return int((np.sign(F[1:])!=np.sign(F[:-1])).sum())
print('toggle #fixed n=2: 1.9,2.1 ->',nsol(1.9,2),nsol(2.1,2),' n=1:',nsol(50,1))
# negative feedback 2-comp: damped oscillation exists
print('2-comp neg feedback eig',np.linalg.eigvals([[-1,-3],[3,-1]]))
# --- final size, Hutchinson via Lambert W: lam*tau = W(-r tau)
print('final size',optimize.brentq(lambda z:z-1+np.exp(-2.5*z),.1,1))
from scipy.special import lambertw
print('Hutch',[complex(lambertw(-q,0)) for q in (1.5,np.pi/2,1.65)])
# --- Kramers with MFPT
U=lambda x:x**4/4-x**2/2
def mfpt(T,xa,xb):
    y=np.linspace(-4,xb,400001); h=y[1]-y[0]; e=np.exp(-(U(y)+.25)/T); I=np.concatenate([[0],np.cumsum((e[1:]+e[:-1])/2*h)]); w=np.exp((U(y)+.25)/T-.25/T)*I
    m=y>=xa; w=w[m]; return ((w[1:]+w[:-1])/2*h).sum()/T, np.exp(.25/T)
for T in (.05,.03,.02,.005):
    k=np.sqrt(2)/(2*np.pi)*np.exp(-.25/T); A=mfpt(T,-1,1); B=mfpt(T,-1,0); print('  T',T,'tau*k ->+1',A[0]*A[1]*k,' ->0',B[0]*B[1]*k)
# --- FKPP, 4th-order space, RK4
def fkpp(dx,dt,Lx=345.):
    x=np.arange(0,Lx,dx); u=(x<5)*1.; rec={}; c=dx*dx*12
    def rhs(u):
        v=np.concatenate([u[2:0:-1],u,[0,0]]); return (-v[4:]+16*v[3:-1]-30*v[2:-2]+16*v[1:-3]-v[:-4])/c+u*(1-u)
    nt=int(round(160/dt))
    for i in range(1,nt+1):
        k1=rhs(u);k2=rhs(u+dt/2*k1);k3=rhs(u+dt/2*k2);k4=rhs(u+dt*k3);u=u+dt/6*(k1+2*k2+2*k3+k4)
        if i%int(round(40/dt))==0:
            j=np.argmax(u<.5); rec[round(i*dt)]=x[j-1]+dx*(u[j-1]-.5)/(u[j-1]-u[j])
    return [(rec[q+40]-rec[q])/40 for q in (40,80,120)]
for dx,dt in ((.4,.05),(.2,.0125)): print('FKPP dx',dx,fkpp(dx,dt),' formula',[2-1.5/q for q in (60,100,140)])
