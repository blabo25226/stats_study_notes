# -*- coding: utf-8 -*-
import numpy as np
pi=np.pi; rng=np.random.default_rng(77)
print('--- 時間4次変分の期待値: 40反復平均 (T=1)')
for th,sg,x,L in ((1.,1.,pi/2,pi),(1.,1.,1.,pi),(.3,1.7,.8,2.)):
    N,n,R=2048,1000,40; h=1./n; k=np.arange(1,N+1); l=(k*pi/L)**2*th; ek=np.sqrt(2/L)*np.sin(k*pi*x/L)
    e=np.exp(-l*h); s=sg*np.sqrt(-np.expm1(-2*l*h)/(2*l)); y=sg/np.sqrt(2*l)*rng.normal(size=(R,N)); p=y@ek; q=np.zeros(R)
    for i in range(n):
        y=e*y+s*rng.normal(size=(R,N)); r=y@ek; q+=(r-p)**4; p=r
    v=np.sum(ek**2*sg**2*(-np.expm1(-l*h))/l)
    print('  th=%g sg=%g x=%.2f: %.4f±%.4f  切断込み期待値 %.4f  極限 %.4f'%(th,sg,x,q.mean(),q.std(ddof=1)/R**.5,3*v*v/h,3*sg**4/(pi*th)))
print('--- Zakai質量(離散Kalmanの厳密尤度比と同値) と 連続式 ∫hbar dY-1/2∫hbar^2 の RMS差: h^(1/2) で消えるか')
R=400; T=4.; nf=32000; hf=T/nf; H=1.5
x=rng.normal(size=R)*.5**.5; dY=np.zeros((nf,R)); e=np.exp(-hf); sd=((1-e*e)/2)**.5
for i in range(nf): dY[i]=H*x*hf+rng.normal(size=R)*hf**.5; x=e*x+sd*rng.normal(size=R)
for n in (500,2000,8000,32000):
    h=T/n; D=dY.reshape(n,-1,R).sum(1); m=np.zeros(R);P=.5;lg=np.zeros(R);mb=np.zeros(R);Pb=.5;ll=np.zeros(R);e=np.exp(-h)
    for i in range(n):
        S=h+(H*h)**2*P; lg+=-.5*np.log(S/h)-.5*(D[i]-H*h*m)**2/S+.5*D[i]**2/h
        K=P*H*h/S; m=(m+K*(D[i]-H*h*m))*e; P=(1-K*H*h)*P*e*e+(1-e*e)/2
        ll+=H*mb*D[i]-.5*(H*mb)**2*h; mb=mb-mb*h+Pb*H*(D[i]-H*mb*h); Pb+=(-2*Pb+1-(H*Pb)**2)*h
    print('  h=%.6f  RMS差 %.5f  RMS/sqrt(h) %.3f  平均差 %.5f'%(h,((lg-ll)**2).mean()**.5,((lg-ll)**2).mean()**.5/h**.5,(lg-ll).mean()))
