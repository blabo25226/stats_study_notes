# E8 査読: P3 の再検算
import sys, numpy as np, sympy as sp
from scipy import integrate, optimize, special, linalg
sys.stdout.reconfigure(encoding='utf-8')
def chk(n, ok, d=''): print(('OK  ' if ok else 'NG  ')+n+'  '+str(d))
cl=lambda a,b,t=1e-6: abs(a-b)<=t*max(1e-300,abs(b))
# 共役点
def hm(T,N=400):
    h=T/N; A=(2*np.eye(N-1)-np.eye(N-1,k=1)-np.eye(N-1,k=-1))/h**2-np.eye(N-1); return np.linalg.eigvalsh(A)[0]
chk('第二変分最小固有値',cl(hm(2.),(np.pi/2)**2-1,1e-4)and hm(3.1)>0>hm(3.2))
# Noether 恒等式 (1自由度・一般 L)
t=sp.symbols('t');q=sp.Function('q')(t);Q,V,s=sp.symbols('Q V s')
Lf=sp.Function('L')(Q,V,t); psi=sp.Function('psi')(t);tau=sp.Function('tau')(t)
su=lambda e:e.subs(V,sp.diff(q,t)).subs(Q,q).doit()
p=su(sp.diff(Lf,V)); EL=sp.diff(p,t)-su(sp.diff(Lf,Q)); qd=sp.diff(q,t); L=su(Lf); Lt=su(sp.diff(Lf,t))
lhs=psi*su(sp.diff(Lf,Q))+(sp.diff(psi,t)-qd*sp.diff(tau,t))*p+tau*Lt+L*sp.diff(tau,t)
Qn=p*psi-(qd*p-L)*tau
import random
# 具体Lで評価
Lc=Q**2*V**2/2-sp.sin(t)*Q**3+V**3/5; f=lambda e:sp.simplify(e)
def con(e): return e
p=su(sp.diff(Lc,V)); L=su(Lc); Lq=su(sp.diff(Lc,Q)); Lt=su(sp.diff(Lc,t)); EL=sp.diff(p,t)-Lq
lhs=psi*Lq+(sp.diff(psi,t)-qd*sp.diff(tau,t))*p+tau*Lt+L*sp.diff(tau,t); Qn=p*psi-(qd*p-L)*tau
chk('Noether恒等式', sp.simplify(sp.diff(Qn,t)-lhs-(psi-qd*tau)*EL)==0)
# Kramers定常解
x,pp,m,g,b_=sp.symbols('x p m gamma beta',positive=True);U=sp.Function('U')(x); r=sp.exp(-b_*(pp**2/2/m+U))
chk('Kramers定常',sp.simplify(-pp/m*sp.diff(r,x)+sp.diff((sp.diff(U,x)+g*pp/m)*r,pp)+g/b_*sp.diff(r,pp,2))==0)
# HO 主関数
q0,q1,T,w=sp.symbols('q0 q1 T omega',positive=True); S=m*w/(2*sp.sin(w*T))*((q0**2+q1**2)*sp.cos(w*T)-2*q0*q1)
chk('HO HJ',sp.simplify(sp.diff(S,T)+sp.diff(S,q1)**2/2/m+m*w**2*q1**2/2)==0)
# FW 正準方程式の微分 & p_dot (2次元はOK): H=b p + a p²/2 1D
b=sp.Function('b')(x);a=sp.Function('a')(x); eps=sp.symbols('epsilon',positive=True); Sf=sp.Function('S')(x)
rho=sp.exp(-Sf/eps); e_=sp.expand(sp.simplify((-sp.diff(b*rho,x)+eps/2*sp.diff(a*rho,x,2))/rho)); lead=sp.limit(sp.expand(e_*eps),eps,0)
chk('WKB主要項 -∂tρ... H',sp.simplify(lead-(b*sp.diff(Sf,x)+a*sp.diff(Sf,x)**2/2))==0)
d=sp.symbols('delta'); print('   pCME-pFP',sp.series(sp.log((1-d)/(1+d))+2*d,d,0,6))
# OU: V=... 2次元非正規 Lyapunov: V=x^T Σ^{-1} x, BΣ+ΣB^T=... (dX=-BX+√ε dW, Σ cov/ε): Hessian: V=½x^TΣ^{-1}x
B=np.array([[1,3.],[0,2.]]); Sg=linalg.solve_continuous_lyapunov(B,np.eye(2)); Pm=np.linalg.inv(Sg); xv=np.array([.3,-.7]);gv=Pm@xv; chk('H(x,∇V)=0 線形',abs(-(B@xv)@gv+.5*gv@gv)<1e-12)
# Onsager-Machlup: 1D b(x), σ²=ε. 対称化した遷移核の短時間展開: 中点規約で -½b'
#  EM核(前点) ∏exp(-(dx-b(x_i)h)²/2εh); 滑らか管確率 → Girsanov+Ito->Strat で ∫b∘dx/ε - ½∫b'  : 検証=管確率比の数値(FD)
def tube(bf,phi,phid,ep,rad,T=1.,M=121,N=4000):
    # Y=X-φ, dY=(b(φ+Y)-φ')dt+√ε dW, |Y|<rad 生存確率 (陰的CN)
    y=np.linspace(-rad,rad,M);hy=y[1]-y[0];yi=y[1:-1];n=M-2;p=np.zeros(n);p[n//2]=1/hy;dt=T/N
    def Lm(t):
        def bb(z):return bf(phi(t)+z)-phid(t)
        A=np.zeros((n,n));
        lo=ep/2/hy**2+bb(yi[:-1])/2/hy; up=ep/2/hy**2-bb(yi[1:])/2/hy
        return np.diag(np.full(n,-ep/hy**2))+np.diag(lo,-1)+np.diag(up,1)
    for k in range(N):
        A=Lm((k+.5)*dt); ab=np.zeros((3,n)); Mx=np.eye(n)-dt/2*A; ab[0,1:]=np.diag(Mx,1);ab[1]=np.diag(Mx);ab[2,:-1]=np.diag(Mx,-1)
        rhs=p+dt/2*(A@p); p=linalg.solve_banded((1,1),ab,rhs)
    return p.sum()*hy
bf=lambda z:np.sin(2*z)-z; bp=lambda z:2*np.cos(2*z)-1
phi=lambda t:.3+.5*t;phid=lambda t:.5;ep=.5
P0=None
for rad in (.2,.1):
    lr=np.log(tube(bf,phi,phid,ep,rad)/tube(lambda z:0*z,lambda t:0.,lambda t:0.,ep,rad))
    om=-integrate.quad(lambda s:(.5-bf(phi(s)))**2/2/ep+.5*bp(phi(s)),0,1)[0]; print('   OM 管確率 log比 rad',rad,lr,'理論',om,'(b項なし',om+integrate.quad(lambda s:.5*bp(phi(s)),0,1)[0],')')
# 量子↔拡散の対応(時間の規約)
hb,D=sp.symbols('hbar D',positive=True); tt,ta=sp.symbols('t tau',positive=True)
K=sp.exp(sp.I*m*x**2/(2*hb*tt))/sp.sqrt(tt)
K1=K.subs(tt,-sp.I*ta); print('   t=-iτ: 指数',sp.simplify(sp.log(sp.exp(sp.I*m*x**2/(2*hb*(-sp.I*ta))))),' -> 4Dτ=2ħτ/m, D=ħ/2m')
print('   t=-iħτ (it/ħ=τ): 指数',sp.simplify(sp.I*m*x**2/(2*hb*(-sp.I*hb*ta))),' -> D=ħ²/2m')
# x^4
N=80;ad=np.diag(np.sqrt(np.arange(1,N)),1);X=(ad+ad.T)/np.sqrt(2);X4=np.linalg.matrix_power(X,4); chk('<n|x4|n>',np.allclose(np.diag(X4)[:6],[.75*(2*n*n+2*n+1) for n in range(6)]))
# デルタ束縛, HO WKB済, Yukawa Born→Rutherford
qv=1.7;kap=1e-4;f=-1/(2*np.pi)*4*np.pi/(qv**2+kap**2) # V=κ/r, m=ħ=1
kk=1.1;th=2*np.arcsin(qv/2/kk);E=kk**2/2; chk('Born=Rutherford',cl(f**2,(1/(4*E))**2/np.sin(th/2)**4,1e-5))
yu=integrate.quad(lambda r_:np.exp(-.5*r_)*np.sin(qv*r_),0,80,limit=400)[0]*4*np.pi/qv; chk('Yukawa FT',cl(yu,4*np.pi/(qv**2+.25),1e-6))
ls=np.arange(0,25);j=special.spherical_jn(ls,kk*2.);y=special.spherical_yn(ls,kk*2.);dl=np.arctan2(j,y); f0=sum((2*ls+1)*np.exp(1j*dl)*np.sin(dl))/kk; st=4*np.pi/kk**2*sum((2*ls+1)*np.sin(dl)**2); chk('光学定理(剛体球)',cl(4*np.pi/kk*f0.imag,st))
# CHSH
sx=np.array([[0,1],[1,0]]);sz=np.diag([1,-1]);A0,A1=sz,sx;B0,B1=(sz+sx)/2**.5,(sz-sx)/2**.5;C=np.kron(A0,B0)+np.kron(A0,B1)+np.kron(A1,B0)-np.kron(A1,B1);chk('CHSH 2√2',cl(max(np.linalg.eigvalsh(C)),2*2**.5))
# スペクトル: V_s と λ1≈2k_Kramers ; OU
def lam(U,U1,U2,be,Lx,n=1200):
    xg=np.linspace(-Lx,Lx,n);h=xg[1]-xg[0];Vs=be**2/4*U1(xg)**2-be/2*U2(xg)
    return linalg.eigh_tridiagonal(2/h**2+Vs,-np.ones(n-1)/h**2,select='i',select_range=(0,2))[0]
print('   OU (β=2,k=1.5; λ_n/D=nβk=3n):',lam(lambda x:.75*x*x,lambda x:1.5*x,lambda x:1.5+0*x,2.,5))
for bd in (3,5,10):
    be=4*bd;l=lam(None,lambda x:x**3-x,lambda x:3*x*x-1,be,2.6,4000); kr=be*np.sqrt(2)/2/np.pi*np.exp(-bd); print('   βΔU',bd,'λ1/(2kK)=',l[1]/(2*kr),'λ0',l[0])
# Stokes 抵抗: 応力積分
R,r_,mu,Us,c_=sp.symbols('R r mu U c',positive=True) # c=cosθ
sth=sp.sqrt(1-c_**2);ur=Us*c_*(1-3*R/2/r_+R**3/2/r_**3);ut=-Us*sth*(1-3*R/4/r_-R**3/4/r_**3);pr=-3*mu*R*Us*c_/2/r_**2
dth=lambda f:-sth*sp.diff(f,c_)
div=sp.simplify(sp.diff(r_**2*ur,r_)/r_**2+dth(ut*sth)/(r_*sth)); srr=-pr+2*mu*sp.diff(ur,r_);srt=mu*(r_*sp.diff(ut/r_,r_)+dth(ur)/r_)
F=sp.integrate(sp.expand(sp.simplify((srr*c_-srt*sth).subs(r_,R))),(c_,-1,1))*2*sp.pi*R**2; chk('Stokes 6πμaU, div=0',div==0 and sp.simplify(F-6*sp.pi*mu*R*Us)==0,F)
# Oseenテンソル: 発散0 & 応力流束=1
xs=sp.symbols('x1:4',real=True);rr=sp.sqrt(sum(z*z for z in xs));u=[(sp.KroneckerDelta(i,0)/rr+xs[i]*xs[0]/rr**3)/8/sp.pi for i in range(3)];P=xs[0]/(4*sp.pi*rr**3)
pt={xs[0]:.3,xs[1]:.5,xs[2]:-.7}; chk('Stokeslet',all(abs(sp.N((sum(sp.diff(u[i],z,2) for z in xs)-sp.diff(P,xs[i])).subs(pt)))<1e-10 for i in range(3)) and abs(sp.N(sum(sp.diff(u[i],xs[i]) for i in range(3)).subs(pt)))<1e-12)
# Taylor分散
y=sp.symbols('y',positive=True);Pe=sp.symbols('Pe') # a=1,D=1,U=Pe: u=2Pe(1-y²); f''+f'/y=u-U
gg=Pe*(y**2/4-y**4/8); chk('Taylor 1/48',sp.simplify(sp.diff(gg,y,2)+sp.diff(gg,y)/y-(2*Pe*(1-y**2)-Pe))==0 and sp.integrate(-2*y*(2*Pe*(1-y**2)-Pe)*gg,(y,0,1))==Pe**2/48)
s=lambda a0:integrate.solve_ivp(lambda t,f:[f[1],f[2],-f[0]*f[2]/2],[0,15],[0,0,a0],rtol=1e-10,atol=1e-12).y[1,-1]-1; print('   Blasius',optimize.brentq(s,.2,.5))
# Rayleigh–Bénard 剛体-剛体, 平面Couette (Chebyshev)
def cheb(N):
    x=np.cos(np.pi*np.arange(N+1)/N);c=np.r_[2,np.ones(N-1),2]*(-1)**np.arange(N+1);X=np.tile(x,(N+1,1)).T;dX=X-X.T;D=np.outer(c,1/c)/(dX+np.eye(N+1));return D-np.diag(D.sum(1)),x
def D4c(N):
    D,x=cheb(N);S=np.diag(np.r_[0,1/(1-x[1:N]**2),0]);D2=D@D;D4=(np.diag(1-x**2)@np.linalg.matrix_power(D,4)-8*np.diag(x)@np.linalg.matrix_power(D,3)-12*D2)@S;return D2[1:N,1:N],D4[1:N,1:N],x[1:N]
D2,D4,xc=D4c(40);I=np.eye(39);D2h,D4h=4*D2,16*D4
def Ra(k):
    A=D4h-2*k*k*D2h+k**4*I; Bm=D2h-k*k*I  # (D²-k²)²W = Ra k² Θ, (D²-k²)Θ=-W
    ev=np.linalg.eigvals(np.linalg.solve(A,-k*k*np.linalg.inv(Bm))); ev=ev[abs(ev.imag)<1e-6].real; return 1/ev.max()
o=optimize.minimize_scalar(Ra,bounds=(2,4.5),method='bounded'); print('   Ra_c 剛体-剛体',o.fun,o.x)
D2,D4,xc=D4c(80);I=np.eye(79)
worst=-9
for Re in (300,1000,3000):
    for k in (.3,.7,1.,1.5,2.5):
        A=(D4-2*k*k*D2+k**4*I)/Re-1j*k*np.diag(xc)@(D2-k*k*I); ev=linalg.eigvals(A,D2-k*k*I); ev=ev[np.isfinite(ev)&(abs(ev)<50)];worst=max(worst,ev.real.max())
print('   平面Couette 最大成長率',worst)
# GR: 近日点移動・光の曲がり
GM=1.;rs=2*GM;pL=2000.;ec=.3; L2=pL # u''+u=1/p+3u² (GM=c=1, L²=p)
sol=integrate.solve_ivp(lambda f,y:[y[1],-y[0]+1/pL+3*y[0]**2],[0,20],[(1+ec)/pL,0],rtol=1e-12,atol=1e-16,events=lambda f,y:y[1]); pe=[z for z in sol.t_events[0] if z>1]; adv=pe[1]-2*np.pi; chk('近日点移動',cl(adv,6*np.pi/pL,1e-2),(adv,6*np.pi/pL))
as_=5.7909e10;ec=.20563;print('   水星 秒/世紀',6*np.pi*1.32712e20/(299792458.**2*as_*(1-ec**2))*180/np.pi*3600*36525/87.969)
b0=1000.;sol=integrate.solve_ivp(lambda f,y:[y[1],-y[0]+3*y[0]**2],[0,4],[0,1/b0],rtol=1e-12,atol=1e-16,events=lambda f,y:y[0]);chk('光の曲がり 4GM/c²b',cl(sol.t_events[0][-1]-np.pi,4/b0,1e-2))
# Riemann: (-+++) Gauss則 ∂_i F^{0i}=ρμ0c, FF=2(B²-E²)
eta=np.diag([-1,1,1,1.]);Ev=np.array([.3,.5,-.2]);Bv=np.array([.1,-.4,.7]);Fl=np.zeros((4,4))
for i in range(3):Fl[0,i+1]=-Ev[i];Fl[i+1,0]=Ev[i]
for i,j_,l in((0,1,2),(1,2,0),(2,0,1)):Fl[i+1,j_+1]=Bv[l];Fl[j_+1,i+1]=-Bv[l]
Fu=eta@Fl@eta;chk('F^{0i}=E_i/c, FF',np.allclose(Fu[0,1:],Ev)and cl((Fl*Fu).sum(),2*(Bv@Bv-Ev@Ev)))
# BAOAB 調和振動子 配位分散(線形漸化)
def baoab(h,g=1.):
    B_=np.array([[1,0],[-h/2,1]]);A_=np.array([[1,h/2],[0,1]]);c=np.exp(-g*h);O=np.diag([1,c]);M=B_@A_@O@A_@B_;N=B_@A_@np.array([0,np.sqrt(1-c*c)]);return linalg.solve_discrete_lyapunov(M,np.outer(N,N))
for h in (.2,.8,1.5): print('   BAOAB h',h,'<q²>,<p²>',np.diag(baoab(h)))
# FTCS 移流拡散
mis=0
th=np.linspace(0,np.pi,2001)
for r in np.linspace(.01,.7,40):
    for c in np.linspace(.01,1.3,60):
        G=1-1j*c*np.sin(th)-2*r*(1-np.cos(th)); mis+=((abs(G)**2).max()<=1+1e-10)!=(c*c<=2*r<=1)
chk('FTCS c²≤2r≤1',mis==0,mis)
print('   Lyapunov等 μ',special.zeta(1.5))
# 2N 帯電: 状態依存拡散 g=a^{-1} 1D: ½ a f'' = ½Δg f +½ g^{11}Γ f'
f=sp.Function('f')(x);gm=1/a;G1=sp.diff(gm,x)/2/gm;LB=sp.diff(sp.sqrt(gm)*a*sp.diff(f,x),x)/sp.sqrt(gm);chk('Laplace–Beltrami',sp.simplify(a*sp.diff(f,x,2)/2-LB/2-a*G1*sp.diff(f,x)/2)==0)
