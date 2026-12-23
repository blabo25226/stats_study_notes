# -*- coding: utf-8 -*-
# E3 査読: SPDEノート §4.6, §8.3, §8.4, §10.4（変分・Zakai・スペクトルMLE）と二重井戸 eps=.02
import numpy as np, numba as nb
from scipy import linalg as la, integrate as si
pi=np.pi; rng=np.random.default_rng(3)
@nb.njit(parallel=True)
def path(N,h,n,th,sg,x,L,seed):
    # 定常から開始した全モードの厳密OU更新、点 x の時系列
    B=64; out=np.zeros((B,n+1))
    for b in nb.prange(B):
        np.random.seed(seed+b)
        for k in range(b+1,N+1,B):
            l=(k*np.pi/L)**2*th; ek=np.sqrt(2/L)*np.sin(k*np.pi*x/L); e=np.exp(-l*h); s=sg*np.sqrt(-np.expm1(-2*l*h)/(2*l)); y=sg/np.sqrt(2*l)*np.random.standard_normal()
            out[b,0]+=ek*y
            for i in range(n): y=e*y+s*np.random.standard_normal(); out[b,i+1]+=ek*y
    r=np.zeros(n+1)
    for b in range(B): r+=out[b]
    return r
print('--- 時間4次変分 -> 3 sigma^4 T/(pi theta) ; T=4')
for th,sg,x,L in ((1.,1.,pi/2,pi),(1.,1.,1.,pi),(.3,1.7,.8,2.)):
    for n in (1000,4000):
        h=4./n; r=path(8192,h,n,th,sg,x,L,int(1000*x)); d=np.diff(r); print('  th=%g sg=%g x=%.2f n=%d: 4次 %.4f 理論 %.4f  2次変分 %.2f'%(th,sg,x,n,(d**4).sum(),3*sg**4*4/(pi*th),(d**2).sum()))
print('--- 空間2次変分 -> sigma^2/(2theta)*長さ (N=2^20 モード)')
from scipy.fft import dst
N=2**20;kk=np.arange(1,N);th,sg=.3,1.7
c=rng.normal(size=N-1)*sg/np.sqrt(2*th)/kk*np.sqrt(2/pi);u=dst(c,type=1)/2;st=256
print('  %.4f 理論 %.4f'%((np.diff(np.r_[0,u,0][::st])**2).sum(),sg**2/(2*th)*pi))
print('--- スペクトルMLE: sd*sqrt(I_N), 傾き (T=1,theta=1, d=1)')
@nb.njit(parallel=True)
def mle(R,N,T,th,seed):
    o=np.zeros(R)
    for r in nb.prange(R):
        np.random.seed(seed+r);num=0.;den=0.
        for k in range(1,N+1):
            l=float(k*k);n=max(200,int(40*l*th*T));h=T/n;e=np.exp(-l*th*h);s=np.sqrt((1-e*e)/(2*l*th));x=np.random.standard_normal()/np.sqrt(2*l*th);x0=x;I=.5*x*x
            for i in range(n):
                x=e*x+s*np.random.standard_normal();I+=x*x
            I=(I-.5*x*x)*h;num-=l*(x*x-x0*x0-T)/2;den+=l*l*I
        o[r]=num/den
    return o
pr=None
for N in (4,8,16,32):
    o=mle(2000,N,1.,1.,17);I=.5*sum(k*k for k in range(1,N+1));print('  N=%d 平均 %.4f sd %.5f sd*sqrt(I) %.3f'%(N,o.mean(),o.std(),o.std()*I**.5),'' if pr is None else '傾き %.3f'%np.log2(o.std()/pr));pr=o.std()
print('--- Zakai: log∫q  vs  ∫hbar dY-1/2∫hbar^2 (Kalman-Bucy) ; dX=-X dt+dW, dY=1.5X dt+dV')
T=4.
for n in (500,2000,8000):
    rg=np.random.default_rng(9);nf=8000;hf=T/nf;x=.5;xs=[];dW=rg.normal(size=nf)*hf**.5;dV=rg.normal(size=nf)*hf**.5;dYf=np.zeros(nf)
    for i in range(nf): dYf[i]=1.5*x*hf+dV[i];x+=-x*hf+dW[i]
    dY=dYf.reshape(n,-1).sum(1);h=T/n;g=np.linspace(-6,6,481);dg=g[1]-g[0];v=(1-np.exp(-2*h))/2
    K=np.exp(-(g[:,None]-g[None,:]*np.exp(-h))**2/(2*v))/np.sqrt(2*pi*v)*dg
    q=np.exp(-g*g)/pi**.5;lg=0.;m,P=0.,.5;ll=0.
    for i in range(n):
        q=q*np.exp(1.5*g*dY[i]-.5*(1.5*g)**2*h);z=q.sum()*dg;lg+=np.log(z);q=K@(q/z)
        hb=1.5*m;ll+=hb*dY[i]-.5*hb*hb*h;dm=-m*h+P*1.5*(dY[i]-hb*h);P+=(-2*P+1-(1.5*P)**2)*h;m+=dm
    print('  h=%g Zakai質量 %.5f  Kalman-Bucy %.5f  平均の差 %.4f'%(h,lg,ll,(q*g).sum()/q.sum()-m))
print('--- 共通ノイズ: 条件付き平均・分散 (b=-x, sigma=.8, sigma0=.6) 粒子系 と 確率FP(Gauss解)')
Np=400000;h=2e-3;x=rng.normal(size=Np)*.7;m,Vv=0.,.49
for i in range(500):
    dB=rng.normal()*h**.5;x+=-x*h+.8*rng.normal(size=Np)*h**.5+.6*dB;m+=-m*h+.6*dB;Vv+=(-2*Vv+.64)*h
print('  平均 %.4f %.4f 分散 %.4f %.4f'%(x.mean(),m,x.var(),Vv))
print('--- Dean-Kawasaki: [M] = sigma^2/N ∫<mu,phi\'^2>ds , phi=sin, N=20')
R=100000;x=np.zeros((R,20));M=np.zeros(R);qv=np.zeros(R)
for i in range(200):
    dW=rng.normal(size=x.shape)*.005**.5;M+=1.3*np.cos(x).__mul__(dW).mean(1);qv+=1.69/20*(np.cos(x)**2).mean(1)*.005;x+=1.3*dW
print('  Var M %.5f  E[M] %.5f'%(M.var(),qv.mean()))
print('--- 二重井戸 eps=.02')
e=.02;U=lambda x:x**4/4-x*x/2;x=np.linspace(-2,1,300001);hh=x[1]-x[0];i_=si.cumulative_trapezoid(np.exp(-(U(x)+.25)/e),dx=hh,initial=0);c=si.cumulative_trapezoid(np.exp(U(x)/e)*i_,dx=hh,initial=0)
f=lambda y:np.interp(y,x,c);K=pi/2**.5*np.exp(.25/e);T0=(f(0)-f(-1))/e*np.exp(.25/e);T1=(f(1)-f(-1))/e*np.exp(.25/e);print('  T0/K %.4f (1+1.5eps=%.4f) T1/T0 %.4f'%(T0/K,1+1.5*e,T1/T0))
