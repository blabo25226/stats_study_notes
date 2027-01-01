# deeper right well (dU=0.175 < dU'=0.335), absorption with dU < h < dU'
import numpy as np, sys
sys.argv=['x']
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq
def lam1(U,D,l,r,N=4000):
    xs=np.linspace(l,r,N+1); dx=xs[1]-xs[0]; Ux=U(xs)
    up=D/dx**2*np.exp(-(Ux[1:]-Ux[:-1])/(2*D)); dn=D/dx**2*np.exp((Ux[1:]-Ux[:-1])/(2*D))
    diag=up.copy(); diag[1:]+=dn[:-1]
    return eigh_tridiagonal(diag,-np.sqrt(up[:-1]*dn[:-1]),select='i',select_range=(0,0))[0][0]
for e in (-0.08,0.08):
    U=lambda z: z**4/4-z**2/2+e*z
    xl,xm,xr=np.sort(np.roots([1,0,-1,e]).real); dU=U(xm)-U(xl); dUr=U(xm)-U(xr)
    for D in (0.04,0.03,0.02,0.014):
        kK=np.sqrt((3*xl**2-1)*abs(3*xm**2-1))/(2*np.pi)*np.exp(-dU/D)
        out=[lam1(U,D,-2.2,xr if h==0 else brentq(lambda z:U(z)-U(xr)-h,xr,4))/kK for h in (0,0.1,0.22,0.27)]
        print(f"e={e} dU={dU:.3f} dUr={dUr:.3f} eps={D} kK={kK:.2e} ratio(h=0,.1,.22,.27)=",np.round(out,3))
