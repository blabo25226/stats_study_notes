# -*- coding: utf-8 -*-
# E3 査読: SPDE ノートの数値検算
import numpy as np, numba as nb
from scipy import integrate as si, linalg as la, stats
rng=np.random.default_rng(5); pi=np.pi
k=np.arange(1,1000001,dtype=float)
print('--- 補題4.3 / Tr');
for x,y in ((.5,2.),(1.,1.)): print('  %.7f %.7f'%(np.sum(2/pi*np.sin(k*x)*np.sin(k*y)/k**2),min(x,y)*(pi-max(x,y))/pi))
print('  Tr %.7f %.7f'%(np.sum(.5/k**2),pi**2/12))
print('--- 時間増分: 定常, 内点 x ごとの v(h)/sqrt(h/pi)  と一般係数')
for x in (pi/2,1.,.3):
    print('  x=%.3f'%x,[round(float(np.sum(2/pi*np.sin(k*x)**2*(-np.expm1(-k*k*h))/k**2)/np.sqrt(h/pi)),6) for h in (1e-2,1e-3,1e-4)])
th,sg,L=.3,1.7,2.; lk=(k*pi/L)**2
for x in (1.,.6): print('  一般係数 L=2 x=%.1f 比 %.6f'%(x,np.sum(2/L*np.sin(k*pi*x/L)**2*sg**2*(-np.expm1(-th*lk*1e-4))/(th*lk))/(sg**2*np.sqrt(1e-4/(pi*th)))))
d=.1;x=.6; print('  空間増分 %.6f 式 %.6f'%(np.sum(2/L*(np.sin(k*pi*(x+d)/L)-np.sin(k*pi*x/L))**2*sg**2/(2*th*lk)),sg**2/(2*th)*(d-d*d/L)))
print('--- 定理4.4 上界: 有限tで破れないか (max 比)')
kk=k[:20000]; mx=0;mt=0
for t in (.001,.05,1.):
    for x,y in rng.uniform(0,pi,size=(40,2)):
        v=np.sum((1-np.exp(-2*kk**2*t))/(2*kk**2)*2/pi*(np.sin(kk*x)-np.sin(kk*y))**2); D=abs(x-y); mx=max(mx,v/(D/2-D*D/(2*pi)))
        h=10**rng.uniform(-4,0); a=np.exp(-kk**2*h); v=np.sum(((1-a)**2*(1-np.exp(-2*kk**2*t))/(2*kk**2)+(1-a*a)/(2*kk**2))*2/pi*np.sin(kk*x)**2); mt=max(mt,v/(2*np.sqrt(h/pi)))
print('  空間 %.4f 時間 %.4f (<=1 なら整合)'%(mx,mt))
print('--- 次元の二分法: 切断半径を2倍にした増分')
n=np.arange(1,2049.);r2=n[:,None]**2+n[None,:]**2;f=lambda R:np.sum(.5/r2[r2<=R*R]); print('  d=2 %.4f  (pi/4)log2=%.4f'%(f(2048)-f(1024),pi/4*np.log(2)))
n=np.arange(1,201.);r3=n[:,None,None]**2+n[None,:,None]**2+n[None,None,:]**2;f=lambda R:np.sum(.5/r3[r3<=R*R]); print('  d=3 傾き %.4f pi/4=%.4f'%((f(200)-f(100))/100,pi/4))
r=np.sort(r2[r2<=2048**2]);print('  Weyl k=5e4: %.4f'%(r[49999]/(4*5e4/pi)))
print('--- C_N (2次元トーラス) の増分'); n=np.arange(-1024,1025.);q=n[:,None]**2+n[None,:]**2;q[1024,1024]=np.inf;f=lambda R:np.sum(1/(2*q[q<=R*R]))/(2*pi)**2;print('  %.6f  log2/(4pi)=%.6f'%(f(1024)-f(512),np.log(2)/(4*pi)))
print('--- 補題6.2: max_y G_2t(y,y)*sqrt(8 pi t)',[round(float(max(np.sum(2/pi*np.sin(kk[:3000]*y)**2*np.exp(-2*kk[:3000]**2*t)) for y in np.linspace(.05,3.1,60))*np.sqrt(8*pi*t)),6) for t in (1e-3,1e-2,1e-1,1)])
print('--- 陰的Euler: 分散欠損と強誤差定数（定常・同一Brown運動）')
for Dt in (1e-3,1e-4,1e-5):
    z=k*k*Dt; e=np.exp(-z); c=-np.expm1(-z)/(k*k*(1+z-e)); mse=.5/k**2+1/(k*k*(2+z))-2*c
    print('  Dt=%g 欠損/sqrtDt %.5f (%.5f) MSE/sqrtDt %.5f'%(Dt,np.sum(.5/k**2-1/(k*k*(2+z)))/Dt**.5,pi/(4*2**.5),np.sum(mse)/Dt**.5))
print('--- 命題9.1 と完全離散の中点分散 (M=32, Dt=.2dx^2)')
M=32;dx=pi/M;A=(np.diag(-2*np.ones(M-1))+np.diag(np.ones(M-2),1)+np.diag(np.ones(M-2),-1))/dx**2;X=dx*np.arange(1,M)
G=np.minimum.outer(X,X)*(pi-np.maximum.outer(X,X))/pi;S=la.solve_continuous_lyapunov(A,-np.eye(M-1)/dx);print('  半離散誤差 %.1e'%abs(S-G/2).max())
Dt=.2*dx*dx
for nm,co in (('sqrt(Dt/dx)',Dt/dx),('sqrt(Dt)',Dt)):
    S=la.solve_discrete_lyapunov(np.eye(M-1)+Dt*A,co*np.eye(M-1));print('  %s 中点分散 %.5f  (pi/8=%.5f)'%(nm,S[M//2-1,M//2-1],pi/8))
