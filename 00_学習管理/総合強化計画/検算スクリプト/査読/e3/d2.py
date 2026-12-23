# -*- coding: utf-8 -*-
# E3 査読: SPDE ノートの数値検算
import numpy as np, numba as nb
from scipy import integrate as si, linalg as la, stats
rng=np.random.default_rng(5); pi=np.pi
print('--- Gibbs測度: 転送作用素(連続極限, 切断なし) c=2,1,0')
g=np.linspace(-5,5,801);h=g[1]-g[0]
def gibbs(c,nx=256):
    # u は x 方向に分散 1/2 per unit の Brown 運動、重み exp(-c∫V)
    V=g**4/4-g**2/2;dxx=pi/nx;K=np.exp(-(g[:,None]-g[None,:])**2/dxx)/np.sqrt(pi*dxx)*h
    w=np.exp(-c*V*dxx/2);K=w[:,None]*K*w[None,:]
    i0=np.argmin(abs(g));p=np.zeros((nx+1,len(g)));p[0,i0]=1/h
    for j in range(nx): p[j+1]=K.T@p[j]
    s=[0.]+[np.sum(p[j]*p[nx-j]*g**2)/np.sum(p[j]*p[nx-j]) for j in range(1,nx)]+[0.]
    return s[nx//2],np.sum(s)*dxx
for c in (2,1,0): a,b=gibbs(c);a2,b2=gibbs(c,128);print('  c=%d E u(pi/2)^2 %.5f E|u|^2 %.5f  (nx=128: %.5f %.5f)'%(c,a,b,a2,b2))
print('  Gauss 理論 %.5f %.5f'%(pi/8,pi**2/12))
@nb.njit
def ac1(N,J,Dt,steps,burn,seed,E):
    dxx=np.pi/J;mid=J//2-1;np.random.seed(seed);xk=np.zeros(N);dec=np.zeros(N);c1=np.zeros(N);c2=np.zeros(N)
    for a in range(N):
        l=(a+1.)**2;xk[a]=np.random.standard_normal()/np.sqrt(2.)/(a+1);dec[a]=np.exp(-l*Dt);c1[a]=(1-dec[a])/l*dxx;c2[a]=np.sqrt((1-dec[a]**2)/(2*l))
    s1=0.;s2=0.
    for n in range(steps+burn):
        u=np.dot(xk,E)
        if n>=burn:
            s1=s1+u[mid]**2; s2=s2+np.sum(xk*xk)
        F=np.dot(E,u-u**3)
        for a in range(N): xk[a]=dec[a]*xk[a]+c1[a]*F[a]+c2[a]*np.random.standard_normal()
    return s1/steps,s2/steps
@nb.njit(parallel=True)
def ac(nc,N,J,Dt,steps,burn,seed,E):
    o=np.zeros((nc,2))
    for c in nb.prange(nc):
        p,q=ac1(N,J,Dt,steps,burn,seed+c,E);o[c,0]=p;o[c,1]=q
    return o
def is_gibbs(c,N=32,J=96,n=150000):
    dxx=pi/J;xj=dxx*np.arange(1,J);E=np.sqrt(2/pi)*np.sin(np.outer(np.arange(1,N+1),xj))
    x=rng.normal(size=(n,N))/np.sqrt(2)/np.arange(1,N+1);u=x@E;w=np.exp(-c*np.sum(u**4/4-u**2/2,1)*dxx);f=np.stack([u[:,J//2-1]**2,(x**2).sum(1)],1)
    m=(w[:,None]*f).sum(0)/w.sum();se=np.sqrt((w[:,None]**2*(f-m)**2).sum(0))/w.sum();return m,se
for c in (2,1,0): m,se=is_gibbs(c);print('  重点抽出 N=32 c=%d: %.4f±%.4f  %.4f±%.4f'%(c,m[0],se[0],m[1],se[1]))
EE=np.ascontiguousarray(np.sqrt(2/pi)*np.sin(np.outer(np.arange(1,33),pi/96*np.arange(1,96))))
for Dt in (.02,.01,.005):
    o=ac(16,32,96,Dt,int(2500/Dt),int(20/Dt),100,EE);print('  SPDE N=32 Dt=%g: %.4f±%.4f  %.4f±%.4f'%(Dt,o[:,0].mean(),o[:,0].std(ddof=1)/4,o[:,1].mean(),o[:,1].std(ddof=1)/4))
