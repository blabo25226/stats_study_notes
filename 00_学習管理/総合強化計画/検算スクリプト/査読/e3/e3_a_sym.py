# -*- coding: utf-8 -*-
# E3 査読: 記号計算（カタログとSPDEノートの表示式を本文どおりに入力して検証）
import sympy as sp
from sympy import Rational as R, sqrt, exp, log, diff, simplify, symbols, integrate, oo, pi, sin, cos, I
def ck(name, e):
    try:
        e = sp.simplify(sp.powsimp(sp.expand_log(sp.sympify(e), force=True), force=True))
        z = (e == 0) or (sp.simplify(sp.expand(e)) == 0)
    except Exception as ex:
        z = 'ERR %s' % ex
    print(('OK ' if z is True else 'NG '), name, '' if z is True else e, flush=True)

x,y,t,s = symbols('x y t s', positive=True)
k,th,sg,mu,r,K,al,g,om,m,kT,eps = symbols('kappa theta sigma mu r K alpha gamma omega m kT epsilon', positive=True)
t1,t2,a2,be,de,lam,l = symbols('theta1 theta2 a2 beta delta lambda ell', positive=True)

def J(b,a,p,v=x): return b*p - diff(a*p,v)/2
def ratio(b,a,p,v=x): return simplify(J(b,a,p,v)/p)
# --- 定常密度 J=0 ---
ck('CIR stat', ratio(k*(th-x), sg**2*x, x**(2*k*th/sg**2-1)*exp(-2*k*x/sg**2)))
ck('WF stat', ratio(t1/2*(1-x)-t2/2*x+al*x*(1-x), x*(1-x), x**(t1-1)*(1-x)**(t2-1)*exp(2*al*x)))
v=symbols('vartheta',positive=True)
ck('Jacobi stat', ratio(k*(v-x), sg**2*x*(1-x), x**(2*k*v/sg**2-1)*(1-x)**(2*k*(1-v)/sg**2-1)))
ck('Logistic env stat', ratio(r*x*(1-x/K), sg**2*x**2, x**(2*r/sg**2-2)*exp(-2*r*x/(sg**2*K))))
ck('Logistic Strat stat', ratio(r*x*(1-x/K)+sg**2*x/2, sg**2*x**2, x**(2*r/sg**2-1)*exp(-2*r*x/(sg**2*K))))
xx=symbols('x',real=True)
ck('Student stat', ratio(-k*xx, 2*k*a2*(xx**2+1), (1+xx**2)**(-(1+1/(2*a2))), xx))
ck('InvGamma stat', ratio(k*(th-x), sg**2*x**2, x**(-(1+2*k/sg**2)-1)*exp(-2*k*th/sg**2/x)))
ck('CLE stat', ratio(2*k-g*y, g*y, y**(4*k/g-1)*exp(-2*y), y))
ck('double well', ratio(xx-xx**3, 2*eps, exp(-(xx**4/4-xx**2/2)/eps), xx))
# --- 尺度・速度の恒等式 ---
f=sp.Function('f')(x); b=sp.Function('b')(x); a=sp.Function('a')(x)
sF=sp.Function('s')(x)
e=(diff(f,x)/sF).diff(x)*a*sF/2
e=e.subs(diff(sF,x), -2*b/a*sF)
ck('L=(1/m)d/dx(f\'/s)', sp.expand(e-(b*diff(f,x)+a*diff(f,x,2)/2)))
for nm,bb,aa,ss in [('CIR',k*(th-x),sg**2*x,x**(-2*k*th/sg**2)*exp(2*k*x/sg**2)),
                    ('WF',t1/2*(1-x)-t2/2*x+al*x*(1-x),x*(1-x),x**(-t1)*(1-x)**(-t2)*exp(-2*al*x)),
                    ('BESQ',de,4*x,x**(-de/2)),
                    ('LogPop',r*x*(1-x/K),sg**2*x,exp(-2*r/sg**2*(x-x**2/(2*K))))]:
    ck('scale '+nm, diff(ss,x)/ss+2*bb/aa)
# --- Itô変換 ---
def ito(F,b,a,v=x): return diff(F,v)*b+R(1,2)*a*diff(F,v,2)
gc=symbols('gamma_c',positive=True)
Z=x**(2*(1-gc))/(sg**2*(1-gc)**2)
ck('CEV drift=dim', ito(Z,0,sg**2*x**(2*gc))-(1-2*gc)/(1-gc))
ck('CEV diff^2=4Z', diff(Z,x)**2*sg**2*x**(2*gc)-4*Z)
Y=sqrt(x)
ck('CIR Lamperti', ito(Y,k*(th-x),sg**2*x)-((k*th/2-sg**2/8)/Y-k/2*Y))
ck('1/X logistic', ito(1/x,r*x*(1-x/K),sg**2*x**2)-((sg**2-r)/x+r/K))
ck('logX logistic', ito(log(x),r*x*(1-x/K),sg**2*x**2)-(r*(1-x/K)-sg**2/2))
S=sp.Function('S')(x); bb=sp.Function('B')(x)
ck('Lamperti general', ( (1/S)*bb+R(1,2)*S**2*diff(1/S,x) )-(bb/S-diff(S,x)/2))
p=symbols('p',real=True)
ck('GBM moments', simplify(ito(x**p,mu*x,sg**2*x**2)/x**p-(p*mu+p*(p-1)*sg**2/2)))
# BESQ/CIR 時間変更: X=e^{-kt}Z(A(t)), A'=sigma^2 e^{kt}/4 ; 係数一致
ck('CIR=BESQ time change drift', exp(-k*t)*(4*k*th/sg**2)*sg**2*exp(k*t)/4-k*th)
ck('CIR=BESQ time change diff', exp(-2*k*t)*4*(x*exp(k*t))*sg**2*exp(k*t)/4-sg**2*x)
# CIR Laplace 変換が後退方程式を満たす
u=symbols('u',positive=True); ct=sg**2*(1-exp(-k*t))/(4*k); d=4*k*th/sg**2
LT=(1+2*u*ct)**(-d/2)*exp(-u*x*exp(-k*t)/(1+2*u*ct))
ck('CIR Laplace backward', simplify((diff(LT,t)-ito(LT,k*(th-x),sg**2*x))/LT))
M1=-diff(LT,u).subs(u,0); M2=diff(LT,u,2).subs(u,0)
ck('CIR mean', M1-(th+(x-th)*exp(-k*t)))
ck('CIR var', sp.expand(simplify(M2-M1**2-(x*sg**2/k*(exp(-k*t)-exp(-2*k*t))+th*sg**2/(2*k)*(1-exp(-k*t))**2))))
# Feller分枝
ut=lam*exp(r*t)/(1+lam*sg**2/(2*r)*(exp(r*t)-1))
ck('branching u ODE', diff(ut,t)-(r*ut-sg**2/2*ut**2)); ck('u0', ut.subs(t,0)-lam)
ck('branching ext', sp.limit(ut,lam,oo)-2*r/sg**2*exp(r*t)/(exp(r*t)-1))
Lb=exp(-x*ut); m1=-diff(Lb,lam).subs(lam,0); m2=diff(Lb,lam,2).subs(lam,0)
ck('branching var', simplify(m2-m1**2-x*sg**2*exp(r*t)*(exp(r*t)-1)/r))
# WF
u1=(1-exp(-2*al*x))/(1-exp(-2*al)); ck('fix prob', ito(u1,al*x*(1-x),x*(1-x)))
T=-2*(x*log(x)+(1-x)*log(1-x)); ck('WF T', x*(1-x)/2*diff(T,x,2)+1)
n=symbols('n',positive=True)
for nn in range(1,6):
    e=sp.Poly(sp.expand(ito(x**nn,t1/2*(1-x)-t2/2*x,x*(1-x))),x).coeff_monomial(x**nn)
    ck('WF eig n=%d'%nn, e+R(nn,2)*(nn-1+t1+t2))
    e=sp.Poly(sp.expand(ito(x**nn,-k*(x-th),2*k*(a2*x**2+x+1))),x).coeff_monomial(x**nn)
    ck('Pearson eig n=%d'%nn, e+nn*k*(1-(nn-1)*a2))
    e=sp.Poly(sp.expand(ito(x**nn,k*(v-x),sg**2*x*(1-x))),x).coeff_monomial(x**nn)
    ck('Jacobi eig n=%d'%nn, e+nn*(k+(nn-1)*sg**2/2))
ck('heterozyg', ito(2*x*(1-x),0,x*(1-x))+2*x*(1-x))
# CME と CLE の3次モーメント差
kk,gg=symbols('k g',positive=True)
cme=kk*((x+1)**3-x**3)+gg*x*((x-1)**3-x**3); cle=ito(x**3,kk-gg*x,kk+gg*x)
ck('CME-CLE 3rd', sp.expand(cme-cle-(kk-gg*x)))
# LV
X_,Y_,A_,B_,C_,D_,s1,s2=symbols('X Y A B C D s1 s2',positive=True)
V=D_*X_-C_*log(X_)+B_*Y_-A_*log(Y_)
LV=X_*(A_-B_*Y_)*diff(V,X_)+Y_*(-C_+D_*X_)*diff(V,Y_)+R(1,2)*(s1**2*X_**2*diff(V,X_,2)+s2**2*Y_**2*diff(V,Y_,2))
ck('LV', sp.expand(LV-(C_*s1**2+A_*s2**2)/2))
# 低減衰 Langevin
vv=symbols('v',real=True); U=sp.Function('U')(xx)
H=m*vv**2/2+U; ps=exp(-H/kT)
LH=vv*diff(H,xx)+(-g*vv/m-diff(U,xx)/m)*diff(H,vv)+g*kT/m**2*diff(H,vv,2)
ck('LH', sp.expand(LH-(-g*vv**2+g*kT/m)))
FP=-diff(vv*ps,xx)-diff((-g*vv/m-diff(U,xx)/m)*ps,vv)+g*kT/m**2*diff(ps,vv,2)
ck('Gibbs FP', simplify(FP/ps))
Jv=(-g*vv/m-diff(U,xx)/m)*ps-g*kT/m**2*diff(ps,vv); ck('Jv', simplify(Jv/ps+diff(U,xx)/m))
w0=symbols('omega0',positive=True); G=g/m
A=sp.Matrix([[0,1],[-w0**2,-G]]); DD=sp.Matrix([[0,0],[0,2*g*kT/m**2]]); SS=sp.diag(kT/(m*w0**2),kT/m)
ck('HO Lyap', sum(abs(q) for q in sp.simplify(A*SS+SS*A.T+DD)))
E=sp.diag(1,-1); ck('HO time-rev', sum(abs(q) for q in sp.simplify(A*SS-E*(A*SS).T*E)))
w1=symbols('omega1',positive=True); GG=symbols('Gamma',positive=True)
C=exp(-GG*t/2)*(cos(w1*t)+GG/(2*w1)*sin(w1*t))
ck('HO Cxx ode', sp.expand(simplify(diff(C,t,2)+GG*diff(C,t)+(w1**2+GG**2/4)*C))); ck('C\'(0)', diff(C,t).subs(t,0))
# EM エネルギー、Kubo
D,Zs=symbols('Delta zeta',real=True); X0,V0,ww=symbols('X0 V0 w',real=True)
Vn=V0-ww**2*X0*D+sg*sqrt(symbols('Dp',positive=True))*Zs; Xn=X0+V0*D
Hn=sp.expand((Vn**2+ww**2*Xn**2)/2); Hn=Hn.coeff(Zs,0)+Hn.coeff(Zs,2)
Hn=Hn.subs(symbols('Dp',positive=True),D)
ck('EM energy', sp.expand(Hn-((1+ww**2*D**2)*(V0**2+ww**2*X0**2)/2+sg**2*D/2)))
z=1+(I*ww-sg**2/2)*D; ck('Kubo EM', sp.expand(z*sp.conjugate(z)+sg**2*D-(1+ww**2*D**2+sg**4*D**2/4)))
# Stuart-Landau: 2D FP 残差
xr,yr,mu_,w_=symbols('x_ y_ mu_ w_',real=True); r2=xr**2+yr**2
ps=exp((mu_*r2-r2**2/2)/sg**2); bx=mu_*xr-w_*yr-r2*xr; by=mu_*yr+w_*xr-r2*yr
FP=-diff(bx*ps,xr)-diff(by*ps,yr)+sg**2/2*(diff(ps,xr,2)+diff(ps,yr,2)); ck('Stuart-Landau', sp.expand(simplify(FP/ps)))
Jx=bx*ps-sg**2/2*diff(ps,xr); ck('SL Jx=-w y p', sp.expand(simplify(Jx/ps+w_*yr)))
# 線形SDE一般解の補正項: dX=(aX+c)dt+(bX+d)dW ; X=Phi*Z
aa_,bb_,c_,d_,Ph,Zz=symbols('a_ b_ c_ d_ Phi Z',real=True)
drift=Zz*Ph*aa_+Ph*(c_-bb_*d_)/Ph+Ph*bb_*d_/Ph; ck('linear SDE drift', sp.expand(drift-(aa_*Ph*Zz+c_)))
# BM: 吸収密度・Laplace
q=lambda y0: exp(-(y-y0-mu*t)**2/(2*sg**2*t))/(sg*sqrt(2*pi*t))
pab=q(x)-exp(2*mu*(l-x)/sg**2)*q(2*l-x)
ck('abs BM FP', simplify((diff(pab,t)+mu*diff(pab,y)-sg**2/2*diff(pab,y,2))/q(x))); ck('abs BM bc', simplify((pab/q(x)).subs(y,l)))
flux=simplify(-(sg**2/2)*diff(pab,y).subs(y,l)); ff=(l-x)/(sg*sqrt(2*pi*t**3))*exp(-(l-x-mu*t)**2/(2*sg**2*t))
ck('FPT density=flux', simplify(flux/ff-1))
psi=exp((l-x)*(mu-sqrt(mu**2+2*lam*sg**2))/sg**2); ck('FPT Laplace', simplify((ito(psi,mu,sg**2)-lam*psi)/psi))
lg=log(psi); ck('E tau', -diff(lg,lam).subs(lam,0)-(l-x)/mu); ck('Var tau', diff(lg,lam,2).subs(lam,0)-(l-x)*sg**2/mu**3)
# ---- SPDE ----
lk,h=symbols('lambda_k h',positive=True)
ck('wave var', integrate(sin(sqrt(lk)*s)**2/lk,(s,0,t))-(t/(2*lk)-sin(2*sqrt(lk)*t)/(4*lk**R(3,2))))
ck('int sqrt(pi)', integrate((1-exp(-y**2))/y**2,(y,0,oo))-sqrt(pi))
ck('(8 lam)^-1/2', integrate((8*pi*s)**R(-1,2)*exp(-lam*s),(s,0,oo))-(8*lam)**R(-1,2))
hf=sp.Function('h')(t,x); nu=symbols('nu',positive=True); Zc=exp(lam/(2*nu)*hf)
ck('Cole-Hopf', simplify((diff(Zc,t)-nu*diff(Zc,x,2)-lam/(2*nu)*Zc*(diff(hf,t)-nu*diff(hf,x,2)-lam/2*diff(hf,x)**2))/Zc))
Dt,vt=symbols('Dt vartheta',positive=True); zz=lam*Dt
def sv(mm,gg_): return simplify(gg_**2*Dt/(1-mm**2))
ck('expl', sv(1-zz,1)-1/(lam*(2-zz))); ck('impl', sv(1/(1+zz),1/(1+zz))-1/(lam*(2+zz)))
ck('CN', sv((1-zz/2)/(1+zz/2),1/(1+zz/2))-1/(2*lam)); ck('theta', sv((1-(1-vt)*zz)/(1+vt*zz),1/(1+vt*zz))-1/(lam*(2+(2*vt-1)*zz)))
ck('IE deficit', integrate(Dt/(2*(2+y**2*Dt)),(y,0,oo))-pi/(4*sqrt(2))*sqrt(Dt))
ck('full line', integrate((8*pi*s)**R(-1,2),(s,0,t))-sqrt(t/(2*pi)))
# 共通ノイズFP（状態依存 sigma0, 1次元）: 弱形式の双対
p_=sp.Function('p')(x); ph=sp.Function('phi')(x); s0=sp.Function('s0')(x)
e=ph*(-diff(p_*s0,x))-p_*s0*diff(ph,x); ck('common-noise dual', sp.expand(e.doit()+diff(ph*p_*s0,x).doit()))
