# -*- coding: utf-8 -*-
# E3 査読: カタログの決定論的数値検算（求積・線形代数・固有値問題）
import numpy as np, mpmath as mp
from scipy import integrate as si, stats, linalg as la, special as sc
from scipy.sparse import diags
rng=np.random.default_rng(1)
print('--- OU: 平均水準への到達CDF を FP(吸収壁) の数値解と比較')
def fp_surv(b,a,x0,L,R,T,n=2000,nt=2000,absL=True):
    # 後退方程式 u_t = b u' + a/2 u'' , u(L)=0(吸収), u'(R)=0 ; u=生存確率
    x=np.linspace(L,R,n+1); h=x[1]-x[0]
    bb=b(x); aa=a(x); lo=aa/2/h**2-bb/2/h; up=aa/2/h**2+bb/2/h; di=-aa/h**2
    A=np.zeros((3,n+1)); A[0,1:]=up[:-1]; A[1]=di; A[2,:-1]=lo[1:]
    A[2,-2]+=up[-1]           # 反射
    A[:,0]=[0,0,A[2,0]]; A[0,1]=0; A[1,0]=0
    dt=T/nt; u=np.ones(n+1); u[0]=0
    M=-dt*A; M[1]+=1
    M2=-dt/2*A; M2[1]+=1
    for i in range(nt):
        if i<4:                # 初期の不連続は陰的Eulerで平滑化
            u=la.solve_banded((1,1),M,u)
        else:
            Au=A[1]*u; Au[:-1]+=A[0,1:]*u[1:]; Au[1:]+=A[2,:-1]*u[:-1]
            u=la.solve_banded((1,1),M2,u+dt/2*Au)
    return np.interp(x0,x,u)
kap,sg=0.8,1.3; d0=1.1
for T in (0.3,1.0,2.5):
    c=d0*np.sqrt(2*kap)/sg; th=2*(1-stats.norm.cdf(c/np.sqrt(np.exp(2*kap*T)-1)))
    num=1-fp_surv(lambda x:-kap*x,lambda x:sg**2+0*x,d0,0,12,T)
    print('  T=%.1f 公式 %.6f PDE %.6f'%(T,th,num))
print('--- CIR 遷移密度: 前進方程式残差・正規化（q=2, 0.4）')
mp.mp.dps=30
def cir_p(t,x,y,k,th,s):
    c=s**2*(1-mp.e**(-k*t))/(4*k); d=4*k*th/s**2; lam=x*mp.e**(-k*t)/c; z=y/c
    return mp.mpf(1)/2*mp.e**(-(z+lam)/2)*(z/lam)**(d/4-mp.mpf(1)/2)*mp.besseli(d/2-1,mp.sqrt(lam*z))/c
for k,th,s in ((mp.mpf(1),mp.mpf(1),mp.mpf(1)),(mp.mpf(1),mp.mpf('0.2'),mp.mpf(1))):
    f=lambda t,y: cir_p(t,mp.mpf('0.7'),y,k,th,s); t0,y0=mp.mpf('0.6'),mp.mpf('0.9')
    res=mp.diff(f,(t0,y0),(1,0))+mp.diff(lambda y:k*(th-y)*f(t0,y),y0)-mp.diff(lambda y:s**2*y*f(t0,y),y0,2)/2
    fl=[k*(th-y)*f(t0,y)-s**2/2*mp.diff(lambda w:w*f(t0,w),y) for y in (mp.mpf('1e-6'),mp.mpf('1e-9'))]
    print('  q=%s residual %s norm %s flux near0 %s'%(2*k*th/s**2,mp.nstr(res,3),mp.nstr(mp.quad(lambda y:f(t0,y),[0,0.01,0.5,2,6,20]),10),[mp.nstr(z,3) for z in fl]))
def besq(t,x,y,dl):
    nu=dl/2-1; return 1/(2*t)*(y/x)**(nu/2)*mp.e**(-(x+y)/(2*t))*mp.besseli(nu,mp.sqrt(x*y)/t)
for dl in (mp.mpf('0.7'),mp.mpf(3)):
    f=lambda t,y:besq(t,mp.mpf('1.2'),y,dl); t0,y0=mp.mpf('0.5'),mp.mpf('0.9')
    res=mp.diff(f,(t0,y0),(1,0))+dl*mp.diff(lambda y:f(t0,y),y0)-2*mp.diff(lambda y:y*f(t0,y),y0,2)
    I=[mp.quad(lambda y:y**j*f(t0,y),[0,0.01,0.5,2,8,30]) for j in (0,1)]
    print('  BESQ d=%s residual %s norm %s mean %s (z+dt=%s)'%(dl,mp.nstr(res,3),mp.nstr(I[0],8),mp.nstr(I[1],8),mp.nstr(1.2+dl*0.5,8)))
print('--- §3.4 E[X_t], dX=X^2dW: BESQ^3 密度による E[1/sqrt Z]')
for x0,t in ((1.,0.5),(1.,2.),(2.,1.)):
    v=mp.quad(lambda y:besq(mp.mpf(t),mp.mpf(1)/x0**2,y,mp.mpf(3))/mp.sqrt(y),[0,0.1,1,5,20,80])
    print('  x=%g t=%g  求積 %s  公式 %.8f'%(x0,t,mp.nstr(v,9),x0*(2*stats.norm.cdf(1/(x0*np.sqrt(t)))-1)))
print('--- 境界分類: Sigma(0),N(0) を下限 10^-k で評価（収束/発散）')
def SN(s,m,c=0.5):
    out=[]
    for e in (4,8,12):
        u=np.linspace(np.log(10.0**-e),np.log(c),60001); xi=np.exp(u)
        sv=s(xi)*xi; mv=m(xi)*xi
        Sc=si.cumulative_trapezoid(sv,u,initial=0); Mc=si.cumulative_trapezoid(mv,u,initial=0)
        out.append((si.trapezoid(Sc*mv,u),si.trapezoid(Mc*sv,u)))
    return out
def cls(o):
    f=lambda i:(o[2][i]-o[1][i])<0.05*max(1e-12,abs(o[1][i]))
    return {(True,True):'正則',(True,False):'流出',(False,True):'流入',(False,False):'自然'}[(f(0),f(1))]
for dl in (0,0.5,1.5,2,3): o=SN(lambda x:x**(-dl/2),lambda x:0.5*x**(dl/2-1)); print('  BESQ delta=%g -> %s'%(dl,cls(o)),['%.3g/%.3g'%q for q in o])
for q in (0.4,1.0,2.0): print('  CIR q=%g -> %s'%(q,cls(SN(lambda x:x**-q*np.exp(2*x),lambda x:2*x**(q-1)*np.exp(-2*x)))))
for t1 in (0,0.5,1.0,1.7): print('  WF theta1=%g -> %s'%(t1,cls(SN(lambda x:x**-t1*(1-x)**-0.8*np.exp(-3*x),lambda x:2*x**(t1-1)*(1-x)**(-0.2)*np.exp(3*x)))))
for ga in (0.3,0.5,0.7): print('  CEV gamma=%g -> %s'%(ga,cls(SN(lambda x:1+0*x,lambda x:2*x**(-2*ga)))))
for rr in (0.3,0.5,1.0): print('  GBM/logistic-env 2r/s^2=%g at 0 -> %s'%(2*rr,cls(SN(lambda x:x**(-2*rr),lambda x:2*x**(2*rr-2)))))
print('  LogPop at 0 ->',cls(SN(lambda x:np.exp(-2*(x-x*x/4)),lambda x:2/x*np.exp(2*(x-x*x/4)))))
print('--- 無限遠: N(inf)=∫ s ∫_x^inf m  を上限Rで')
def Ninf(log_s,log_m,Rs,c=1.0):
    out=[]
    for Rr in Rs:
        g=lambda x: si.quad(lambda z:np.exp(log_m(z)+log_s(x)),x,x+60/max(1,x),limit=200)[0]
        out.append(si.quad(g,c,Rr,limit=300)[0])
    return out
print('  OU       ',Ninf(lambda x:x*x,lambda z:-z*z,(10,100,1000)))
print('  2重井戸  ',Ninf(lambda x:x**4/4-x*x/2,lambda z:-(z**4/4-z*z/2),(5,20,60)))
print('--- 多変量OU: 乱数行列で S, Q, epr の3式, 可逆条件, S(Delta)')
for _ in range(3):
    n=3; A=rng.normal(size=(n,n)); A-= (max(np.linalg.eigvals(A).real)+0.5)*np.eye(n); Sg=rng.normal(size=(n,n)); D=Sg@Sg.T
    S=la.solve_continuous_lyapunov(A,-D); S2=si.quad_vec(lambda t:la.expm(A*t)@D@la.expm(A.T*t),0,80)[0]
    Q=-(A@S+D/2); Di=np.linalg.inv(D); Si=np.linalg.inv(S)
    X=rng.multivariate_normal(np.zeros(n),S,size=400000); Jx=X@(A+D@Si/2).T
    e0=2*np.mean(np.einsum('ij,jk,ik->i',Jx,Di,Jx)); e1=-2*np.trace(Q@Di@Q@Si); e2=2*np.trace(A.T@Di@A@S)+np.trace(A)
    eD=la.expm(A*0.3); Sd=si.quad_vec(lambda t:la.expm(A*t)@D@la.expm(A.T*t),0,0.3)[0]
    print('  |S-int| %.1e |Q+Q^T| %.1e  epr(MC) %.3f  %.6f  %.6f  |A+(D/2+Q)S^-1| %.1e |S(D)| %.1e'%(abs(S-S2).max(),abs(Q+Q.T).max(),e0,e1,e2,abs(A+(D/2+Q)@Si).max(),abs(Sd-(S-eD@S@eD.T)).max()))
A=np.array([[-1,.7],[-.7,-1]]); D=2*np.eye(2); S=la.solve_continuous_lyapunov(A,-D); print('  演習(1): S',S.tolist(),'epr',2*np.trace(A.T@np.linalg.inv(D)@A@S)+np.trace(A),'2w^2',2*.49)
print('--- 二重井戸: T(-1->0), T(-1->1), lambda1')
def dw(eps):
    U=lambda x:x**4/4-x*x/2
    x=np.linspace(-3,3,240001); h=x[1]-x[0]
    in_=si.cumulative_trapezoid(np.exp(-(U(x)+.25)/eps),dx=h,initial=0); ou=np.exp(U(x)/eps)*in_
    c=si.cumulative_trapezoid(ou,dx=h,initial=0); f=lambda y:np.interp(y,x,c)
    ex=np.exp(.25/eps)
    T0=(f(0)-f(-1))/eps*ex; T1=(f(1)-f(-1))/eps*ex; Kr=np.pi/np.sqrt(2)*np.exp(.25/eps)
    # Schrodinger型対称化で固有値（差分）
    n=3001; z=np.linspace(-2.4,2.4,n); hh=z[1]-z[0]; zm=(z[1:]+z[:-1])/2
    w=np.exp(-U(z)/eps/2+0*z); km=np.exp(-U(zm)/eps)
    off=eps*km/hh**2/(w[1:]*w[:-1]); dg=np.zeros(n); dg[:-1]-=eps*km/hh**2/w[:-1]**2; dg[1:]-=eps*km/hh**2/w[1:]**2
    ev=la.eigh_tridiagonal(-dg,-off,select='i',select_range=(0,2))[0]
    return T0/Kr,T1/T0,ev[1]*T1/2,ev[2]
for e in (0.08,0.05,0.03,0.02): print('  eps=%.2f  T0/Kramers %.4f  T1/T0 %.4f  lambda1/(2/T1) %.4f  lambda2 %.3f'%((e,)+dw(e)))
print('--- 人口学的ロジスティック平均絶滅時間')
def Tex(x0,r,K,s):
    phi=lambda z:2*r/s**2*(z-z*z/(2*K))
    Tm=0
    y=np.concatenate([np.linspace(0,x0,2001)]); g=[]
    for yy in y:
        L=max(12*K,30)
        # z=yy+w ; 1/z特異は y=0 で対数的なので積分変数を log に
        if yy==0: g.append(np.nan); continue
        u=np.linspace(np.log(yy),np.log(yy+L),6000); z=np.exp(u)
        g.append(si.trapezoid(2/s**2*np.exp(phi(z)-phi(yy)),u))
    g=np.array(g);
    # y in (0,y1): 対数特異 → 置換で補正
    y1=y[1]; u=np.linspace(-30,np.log(y1),400); gg=[]
    for uu in u:
        yy=np.exp(uu); q=np.linspace(uu,np.log(12*K+30),6000); z=np.exp(q); gg.append(si.trapezoid(2/s**2*np.exp(phi(z)-phi(yy)),q)*yy)
    return si.trapezoid(gg,u)+si.simpson(g[1:],y[1:]) if len(y[1:])%2 else si.trapezoid(gg,u)+si.trapezoid(g[1:],y[1:])
for x0 in (0.5,1,2,3,4,8): print('  r=1,K=2,s=1,x0=%g  E tau=%.4f'%(x0,Tex(x0,1,2,1)))
for K in (2,5,10,20,40):
    T=Tex(K,1,K,1); print('  K=%d  T(K)/exp(rK/s^2)=%.4f   前因子近似 sqrt(pi s^2 K/r)/(rK)=%.4f'%(K,T/np.exp(K),np.sqrt(np.pi*K)/K))
print('--- CLE: P(X<0)=',stats.gamma.cdf(1,4,scale=.5),' 4次キュムラント係数', 6*4/2**4)
print('--- Brown橋: sup分布 (Kolmogorov) と scipy', 1-2*sum((-1)**(k-1)*np.exp(-2*k*k*.81) for k in range(1,50)), stats.kstwobign.cdf(.9))
print('--- HO: Fourier対');
w0,G=1.3,0.5; w1=np.sqrt(w0**2-G*G/4); kT=.7;m=1.;
C=lambda t:kT/(m*w0**2)*np.exp(-G*t/2)*(np.cos(w1*t)+G/(2*w1)*np.sin(w1*t))
A=np.array([[0,1],[-w0**2,-G]]); S=np.diag([kT/w0**2,kT])
print('  C(1.7) 式 %.8f expm %.8f'%(C(1.7),(la.expm(A*1.7)@S)[0,0]))
for w in (0.4,1.3): print('  S(%g) FT %.6f 公式 %.6f'%(w,2*si.quad(lambda t:C(t)*np.cos(w*t),0,120,limit=500)[0],2*G*m*kT/m**2/((w0**2-w*w)**2+G*G*w*w)))
print('--- EM不安定閾値'); D=.1
for xx in (np.sqrt(1+2/D)*.999,np.sqrt(1+2/D)*1.001): print('  ',abs(xx+D*(xx-xx**3))>abs(xx))
