# E7: Monte Carlo checks
import numpy as np
rng=np.random.default_rng(700701)
def se(v): return f"{v.mean():.4f} +- {v.std(ddof=1)/np.sqrt(v.size):.4f}"
P=print

s,T,M=.5,1.,4000;L=12;hf=T/2**L;dW=rng.normal(0,np.sqrt(hf),(M,2**L));ex=np.exp(-s*s/2+s*dW.sum(1));e=[];hs=[]
for l in range(5,11):
    d=dW.reshape(M,2**l,-1).sum(2);y=np.ones(M)
    for i in range(2**l): y=y*(1+s*d[:,i])
    hs.append(2.**-l);e.append(np.sqrt(((y-ex)**2).mean()))
P("EM strong order fine",np.polyfit(np.log(hs),np.log(e),1)[0])
# Levy area: drop vs. X2=int W1dW2 ; error of EM order 1/2
# Heun
M=100000;n=64;y=np.ones(M);h=1/n
for i in range(n): d=rng.normal(0,np.sqrt(h),M);yp=y*(1+d);y=y+.5*(y+yp)*d
P("Heun mean",se(y),np.exp(.5))
# DDS : int W dW stopped at [M]=s
M=3000;h=1e-3;W=np.zeros(M);I=np.zeros(M);q=np.zeros(M);out=np.full(M,np.nan);act=np.ones(M,bool)
for i in range(6000):
    d=rng.normal(0,np.sqrt(1e-3),act.sum());w=W[act];I[act]+=w*d;q[act]+=w*w*h;W[act]=w+d
    act&=(q<.5)
    if not act.any():break
P("DDS var (s=.5)",I[~act].var(),"mean",I[~act].mean(),"active left",act.sum(), "kurt",((I/I.std())**4).mean())
# Brownian bridge crossing
M=100000;n=1000;d=rng.normal(0,np.sqrt(1/n),(M//5,n));Wb=np.c_[np.zeros(M//5),d.cumsum(1)];Wb-=np.linspace(0,1,n+1)*Wb[:,-1:]
sg,hh,x0,x1,B=.7,.5,0.,.2,.6;path=x0+(x1-x0)*np.linspace(0,1,n+1)+sg*np.sqrt(hh)*Wb;P("bridge crossing (MC low-biased; barrier shifted .5826)",(path.max(1)>B-.5826*sg*np.sqrt(hh/n)).mean(),np.exp(-2*(B-x0)*(B-x1)/(sg**2*hh)))
# generator bridging: discrete monitoring bias O(sqrt h) exit time (0,1) from .5
res=[]
for h in(.01,.0025,.000625):
    M=8000;x=np.full(M,.5);t=np.zeros(M);a=np.ones(M,bool)
    while a.any(): x[a]+=rng.normal(0,np.sqrt(h),a.sum());t[a]+=h;a=(x>0)&(x<1)
    res.append((h,t.mean()-.25,(t.mean()-.25)/np.sqrt(h)))
P("exit bias, bias/sqrt h",res)
# dX=(X-X^3)... tamed vs explicit: E|Y|^2 explicit blow-ups for large sigma
s=6.;h=.1;y=np.zeros(200000);z=y.copy()
with np.errstate(all='ignore'):
    for i in range(20): d=rng.normal(0,np.sqrt(h),y.size);y=y-y**3*h+s*d;z=z-z**3*h/(1+h*abs(z)**3)+s*d
P("explicit nonfinite/huge frac",np.mean(~np.isfinite(y)|(abs(y)>1e6)),"tamed E z^2",(z**2).mean())
# OU CLT; antisymmetric correlation rotating OU: E[X1_t X2_{t+tau}-X2_t X1_{t+tau}] = 2 e^{-tau} sin(w tau) (Sigma=I, A=-I+wR)
from scipy.linalg import expm
w_,tau=1.3,.6;R=np.array([[0,-1],[1,0.]]);C=expm((-np.eye(2)+w_*R)*tau);P("rot OU antisym corr",C[1,0]-C[0,1],2*np.exp(-tau)*np.sin(w_*tau))
# GBM E->inf, path->0: exponents trivial. Quasi-potential linear 2D: V = x^T Sigma0^{-1} x with noise sqrt(eps): HJ
A=np.array([[-1.,-2],[.5,-1.5]]);a=np.array([[1.,.3],[.3,.8]])
from scipy.linalg import solve_continuous_lyapunov
Q=np.linalg.inv(solve_continuous_lyapunov(A,-a));x=rng.normal(size=2);g=2*Q@x*.5*1.;V=lambda x:x@Q@x
g=2*Q@x;P("HJ residual V=x'S^-1x",(A@x)@g+.5*g@a@g," min action check:",end=' ')
# min action = x^T (int e^{As} a e^{A's})^{-1} x /2 *? : I=1/2 int|..| -> x'Sig^{-1}x/2
G=solve_continuous_lyapunov(A,-a);P("I_min=",x@np.linalg.solve(G,x)/2,"-> V must be x'S^-1x/2; HJ residual",(A@x)@(Q@x)+.5*(Q@x)@a@(Q@x))
