# weak friction: lambda_1 of Klein-Kramers vs energy-diffusion escape rate from ONE well (absorbing at E_b)
# U=x^4/4-x^2/2, m=1, dU=1/4, zeta=gamma/m
import numpy as np, scipy.sparse as ss, scipy.sparse.linalg as sl, time, sys
from scipy.linalg import eigh
from numpy.polynomial.legendre import leggauss
U=lambda x:x**4/4-x**2/2
def kk(beta,zeta,N,Nx=260,Lm=2.1):
    T=1/beta
    xg=np.linspace(-Lm,Lm,Nx); xm=(xg[1:]+xg[:-1])/2; h=xg[1]-xg[0]
    ug,um=U(xg)*beta/2,U(xm)*beta/2
    i=np.arange(Nx-1)
    A1=ss.csr_matrix((np.r_[np.exp(ug[1:]-um)/h,-np.exp(ug[:-1]-um)/h],(np.r_[i,i],np.r_[i+1,i])),shape=(Nx-1,Nx)) # grid->mid
    # mid->grid, c=0 outside
    A2=ss.csr_matrix((np.r_[np.exp(um-ug[:-1])/h,-np.exp(um-ug[1:])/h],(np.r_[i,i+1],np.r_[i,i])),shape=(Nx,Nx-1))
    B=[[None]*N for _ in range(N)]
    for n in range(N):
        s=Nx if n%2==0 else Nx-1
        B[n][n]=-zeta*n*ss.identity(s)
        if n>0:
            A=A1 if n%2 else A2
            B[n][n-1]=-np.sqrt(T*n)*A
            B[n-1][n]= np.sqrt(T*n)*A.T
    M=ss.bmat(B,format='csc')
    w=sl.eigs(M,k=3,sigma=1e-5,return_eigenvectors=False)
    w=w[np.argsort(abs(w))]
    return w
def ed(beta,n=1500):
    # energy diffusion generator in one well, absorbing at E=0
    T=1/beta
    s=np.linspace(0,1,n+1); E=-0.25+0.25*(1-(1-s)**2)  # refine near E_b
    gx,gw=leggauss(400); th=gx*np.pi/2; wt=gw*np.pi/2
    def I(e):
        r=np.sqrt(max(1+4*e,0)); lo,hi=np.sqrt(max(1-r,0)),np.sqrt(1+r)
        x=(lo+hi)/2+(hi-lo)/2*np.sin(th)
        return 2*np.sum(wt*(hi-lo)/2*np.cos(th)*np.sqrt(np.maximum(2*(e-U(x)),0)))
    In=np.array([I(e) for e in E]); Em=(E[1:]+E[:-1])/2; Im=np.array([I(e) for e in Em])
    # nodes 0..n-1 unknown, node n absorbing. flux T*I*exp(-bE) g'
    fl=T*Im*np.exp(-beta*(Em+.25))/np.diff(E)
    edges=np.r_[In[0],Im]                      # int Omega dE = dI
    mass=np.diff(edges)*np.exp(-beta*(E[:-1]+.25))
    K=np.diag(np.r_[0,fl[:-1]]+fl)-np.diag(fl[:-1],1)-np.diag(fl[:-1],-1)
    d=1/np.sqrt(mass); K=K*d[:,None]*d[None,:]
    return eigh(K,eigvals_only=True,subset_by_index=[0,0])[0], In[-1]
for beta in (20,32):
    r,I0=ed(beta)
    ktst=np.sqrt(2)/(2*np.pi)*np.exp(-beta/4)
    print(f"beta dU={beta/4}: energy-diffusion rate/zeta={r:.4e}, leading asymptotic beta*I*k_TST={beta*I0*ktst:.4e}, I={I0:.4f}",flush=True)
    for zeta,N in ((0.1,90),(0.02,160),(0.005,260),(0.005,340),(0.002,400)):
        t=time.time(); w=kk(beta,zeta,N); l1=-w[1].real
        print(f"  zeta={zeta} N={N} l0={w[0].real:.1e} lam1={l1:.4e} imag={abs(w[1].imag):.0e} lam1/(2kTST)={l1/2/ktst:.3f} lam1/k_esc(ED)={l1/(r*zeta):.3f}  sqrt(zeta)={zeta**.5:.3f} [{time.time()-t:.0f}s]",flush=True)
