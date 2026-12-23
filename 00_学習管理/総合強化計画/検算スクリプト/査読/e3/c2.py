# -*- coding: utf-8 -*-
# E3 査読: カタログの確率的・離散モデル検算
import numpy as np, numba as nb
from scipy import stats, integrate as si, special as sc
rng=np.random.default_rng(20261224)
print('--- WF尺度密度 s\'/s+2b/a (SymPyが簡約できなかった1件)')
t1,t2,al=.7,1.3,.9
for x in (.2,.5,.8):
    ls=lambda x:-t1*np.log(x)-t2*np.log(1-x)-2*al*x
    print('  %.2e'%((ls(x+1e-5)-ls(x-1e-5))/2e-5+2*(t1/2*(1-x)-t2/2*x+al*x*(1-x))/(x*(1-x))))
print('--- 離散Wright-Fisher: 遷移行列(厳密) と拡散近似')
def wf(M,th1,th2,al):
    v,u,s=th1/(2*M),th2/(2*M),al/M
    x=np.arange(M+1)/M; q=x*(1+s)/(1+s*x); q=q*(1-u)+(1-q)*v
    return x,stats.binom.pmf(np.arange(M+1)[None,:],M,q[:,None])
for M in (100,400):
    th1,th2,al=.6,1.5,1.0; x,P=wf(M,th1,th2,al)
    A=(P.T-np.eye(M+1)); A[-1]=1; b=np.zeros(M+1); b[-1]=1; pi=np.linalg.solve(A,b)
    w=lambda z:z**(th1-1)*(1-z)**(th2-1)*np.exp(2*al*z)
    Zc=si.quad(w,0,1)[0]; mt=si.quad(lambda z:z*w(z),0,1)[0]/Zc; vt=si.quad(lambda z:(z-mt)**2*w(z),0,1)[0]/Zc
    m=pi@x; vv=pi@(x-m)**2
    x,P=wf(M,0,0,1.0); Q=P[1:-1,1:-1]; fix=np.linalg.solve(np.eye(M-1)-Q,P[1:-1,-1]); i=M//4-1
    x,P0=wf(M,0,0,0.0); T=np.linalg.solve(np.eye(M-1)-P0[1:-1,1:-1],np.ones(M-1))/M; y=.25
    print('  M=%d 定常平均 %.5f(理論 %.5f) 分散 %.5f(%.5f) 固定確率 %.5f(%.5f) 平均吸収時間 %.4f(%.4f)'%(M,m,mt,vv,vt,fix[i],(1-np.exp(-2*y))/(1-np.exp(-2)),T[i],-2*(y*np.log(y)+(1-y)*np.log(1-y))))
print('--- Brown運動の初到達: 離散監視の偏り(O(sqrt D))とBrown橋補正')
@nb.njit
def fpt1(D,K,mu,sg,l,seed):
    np.random.seed(seed); x=0.; surv=1.; hit=0.
    for k in range(K):
        y=x+mu*D+sg*np.sqrt(D)*np.random.standard_normal()
        if y>=l: return 1.,1.
        surv*=1-np.exp(-2*(l-x)*(l-y)/(sg*sg*D))
        x=y
    return 0.,1-surv
@nb.njit(parallel=True)
def fpt(n,D,T,mu,sg,l,seed):
    a=np.zeros(n); b=np.zeros(n); K=int(round(T/D))
    for i in nb.prange(n):
        p,q=fpt1(D,K,mu,sg,l,seed+i); a[i]=p; b[i]=q
    return a.mean(),b.mean(),b.std()/np.sqrt(n)
mu,sg,l,T=-.3,1.,1.,2.
ex=stats.norm.cdf((-l+mu*T)/(sg*T**.5))+np.exp(2*mu*l/sg**2)*stats.norm.cdf((-l-mu*T)/(sg*T**.5))
f=lambda t:l/(sg*np.sqrt(2*np.pi*t**3))*np.exp(-(l-mu*t)**2/(2*sg*sg*t))
print('  厳密CDF %.5f 密度積分 %.5f  P(tau<inf) 積分 %.5f 式 %.5f'%(ex,si.quad(f,0,T)[0],si.quad(f,0,np.inf)[0],np.exp(2*mu*l/sg**2)))
for D in (.04,.01,.0025):
    a,b,se=fpt(1000000 if D>.005 else 400000,D,T,mu,sg,l,7); print('  D=%.4f 離散 %.5f 偏り/sqrtD %.3f  橋補正 %.5f (se %.5f)'%(D,a,(a-ex)/D**.5,b,se))
print('--- Brown橋の厳密サンプリング式 (alpha=.3,beta=-.5,T=2)')
Tt=2.;s,t=.6,1.5;n=1000000;z=rng.normal(size=(3,n)); W1=z[0]*s**.5; W2=W1+z[1]*(t-s)**.5; W3=W2+z[2]*(Tt-t)**.5
X=lambda W,t:W-t/Tt*(W3-(-.5)+.3)+.3
print('  平均 %.4f (%.4f) 共分散 %.4f (%.4f)'%(X(W2,t).mean(),.3-.8*t/Tt,np.cov(X(W1,s),X(W2,t))[0,1],s*(Tt-t)/Tt))
print('--- GBM mu=.1 sigma=1 t=40, n=4e5 の標本平均の分布(100反復)')
sm=np.array([np.exp(-.4*40+np.sqrt(40)*rng.normal(size=400000)).mean() for _ in range(60)])
print('  真の平均 %.2f  標本平均の分位点(5,50,95%%) %s  理論中央値 %.2e'%(np.exp(4),np.round(np.quantile(sm,[.05,.5,.95]),2),np.exp(-16)))
print('--- CIR: d=1(q=1/2) で OU^2 の法則と chi\'^2 公式')
k,sg,x0,t=.9,1.2,.8,.7; c=sg**2*(1-np.exp(-k*t))/(4*k); lam=x0*np.exp(-k*t)/c
mY=np.sqrt(x0)*np.exp(-k*t/2); vY=sg**2/4*(1-np.exp(-k*t))/k
for y in (.05,.5,2.): print('  %.8f %.8f'%(stats.ncx2.cdf(y/c,1,lam),stats.norm.cdf((np.sqrt(y)-mY)/vY**.5)-stats.norm.cdf((-np.sqrt(y)-mY)/vY**.5)))
@nb.njit
def cir1(D,K,kap,th,s,x0,seed):
    np.random.seed(seed); x=x0
    for j in range(K):
        xp=max(x,0.); x=x+kap*(th-xp)*D+s*np.sqrt(xp*D)*np.random.standard_normal()
    return max(x,0.)
@nb.njit(parallel=True)
def cir_ft(n,D,K,kap,th,s,x0,seed):
    o=np.zeros(n)
    for i in nb.prange(n): o[i]=cir1(D,K,kap,th,s,x0,seed+i)
    return o
print('--- CIR q=0.4: 微小刻み full truncation と chi\'^2 (KS)')
for D in (.01,.001,.0001):
    X=cir_ft(100000,D,int(round(.7/D)),1.,.2,1.,.7,11); c=(1-np.exp(-.7))/4; print('  D=%g KS %.4f (5%%点 %.4f)'%(D,stats.kstest(X,lambda y:stats.ncx2.cdf(y/c,.8,.7*np.exp(-.7)/c)).statistic,1.358/100000**.5))
@nb.njit
def logi1(D,K,r,Kc,s,x0,seed):
    np.random.seed(seed);x=x0;W=0.;I=0.;pr=1.
    for j in range(K):
        dW=np.sqrt(D)*np.random.standard_normal()
        x=x+r*x*(1-x/Kc)*D+s*x*dW+.5*s*s*x*(dW*dW-D)
        W=W+dW;ph=np.exp((r-s*s/2)*(j+1)*D+s*W);I=I+.5*(pr+ph)*D;pr=ph
    return x,x0*pr/(1+r*x0/Kc*I)
@nb.njit(parallel=True)
def logi(n,D,K,r,Kc,s,x0,seed):
    e=np.zeros((n,2))
    for i in nb.prange(n):
        p,q=logi1(D,K,r,Kc,s,x0,seed+i); e[i,0]=p; e[i,1]=q
    return e
e=logi(20000,1e-3,5000,1.,10.,.5,3.,5); print('--- ロジスティック明示解 vs Milstein: 最大相対差 %.2e'%np.max(np.abs(e[:,0]/e[:,1]-1)))
e=logi(200000,1e-2,3000,1.,10.,.5,3.,99)[:,1]; print('  定常平均 %.4f (8.75) 分散 %.3f (%.4f)'%(e.mean(),e.var(),100*.25*1.75/4))
@nb.njit
def ext1(D,x0,seed):
    np.random.seed(seed);x=x0;t=0.
    while x>0 and t<2000:
        x=x+x*(1-x/2)*D+np.sqrt(x*D)*np.random.standard_normal();t=t+D
    return t
@nb.njit(parallel=True)
def ext(n,D,x0,seed):
    o=np.zeros(n)
    for i in nb.prange(n): o[i]=ext1(D,x0,seed+i)
    return o
for x0,th in ((.5,7.7914),(2.,12.3533)):
    for D in (4e-3,1e-3): o=ext(20000,D,x0,3); print('--- 人口学的ロジスティック絶滅 x0=%g D=%g: %.3f±%.3f (積分公式 %.3f)'%(x0,D,o.mean(),o.std()/141,th))
@nb.njit
def lv1(D,K,seed):
    a,b,g,d,s1,s2=1.,.5,.8,.4,.2,.3
    np.random.seed(seed);u=np.log(2.);v=np.log(1.5)
    for j in range(K):
        n1=s1*np.sqrt(D)*np.random.standard_normal();n2=s2*np.sqrt(D)*np.random.standard_normal()
        f1=a-b*np.exp(v)-s1*s1/2;f2=-g+d*np.exp(u)-s2*s2/2
        uu=u+f1*D+n1;vv=v+f2*D+n2
        u=u+.5*D*(f1+a-b*np.exp(vv)-s1*s1/2)+n1;v=v+.5*D*(f2-g+d*np.exp(uu)-s2*s2/2)+n2
    return d*np.exp(u)-g*u+b*np.exp(v)-a*v
@nb.njit(parallel=True)
def lv(n,D,K,seed):
    o=np.zeros(n)
    for i in nb.prange(n): o[i]=lv1(D,K,seed+i)
    return o
V0=.4*2-.8*np.log(2)+.5*1.5-np.log(1.5)
for T in (5,20): o=lv(100000,2e-3,int(T/2e-3),1)-V0; print('--- LV E[V]-V0 T=%d: %.4f±%.4f 理論 %.4f'%(T,o.mean(),o.std()/316,T/2*(.8*.04+1*.09)))
print('--- 振動子: 共分散の厳密漸化式で EM / シンプレクティックEuler')
w,sg,D=1.3,.6,.02;K=1000
def HH(B,G):
    S=np.zeros((2,2));S[0,0]=1.
    for _ in range(K): S=B@S@B.T+np.outer(G,G)
    return .5*(S[1,1]+w*w*S[0,0])
em=HH(np.array([[1,D],[-w*w*D,1]]),np.array([0,sg*D**.5]));se=HH(np.array([[1-w*w*D*D,D],[-w*w*D,1]]),np.array([D*sg*D**.5,sg*D**.5]))
g=1+w*w*D*D;h=.5*w*w
print('  理論 %.4f  EM %.4f (公式 %.4f)  シンプレクティック %.4f'%(h+sg**2/2*K*D,em,h*g**K+sg**2*D/2*(g**K-1)/(g-1),se))
print('--- 二重井戸 D=0.4,x0=3: 陽的EM と tamed (eps=.05)')
x=xt=3.
for j in range(6):
    n1=rng.normal()*np.sqrt(2*.05*.4);b=lambda x:x-x**3
    with np.errstate(over='ignore'): x=x+.4*b(x)+n1; xt=xt+.4*b(xt)/(1+.4*abs(b(xt)))+n1
    print('  EM %.3g tamed %.3f'%(x,xt))
print('--- CME vs CLE vs LNA (k/g=1): Poisson P(X=0)=%.4f, CLE P(X<0)=%.4f, LNA P(X<0)=%.4f'%(np.exp(-1),stats.gamma.cdf(1,4,scale=.5),stats.norm.cdf(-1)))
