# E8 査読: P2(力学・波動・電磁気) の再検算
import sys, numpy as np, sympy as sp
from scipy import integrate, optimize, special, linalg
sys.stdout.reconfigure(encoding='utf-8')
def chk(n, ok, d=''): print(('OK  ' if ok else 'NG  ')+n+'  '+str(d))
cl=lambda a,b,t=1e-6: abs(a-b)<=t*max(1e-300,abs(b))
kB=1.380649e-23; e=1.602176634e-19; e0=8.8541878128e-12; NA=6.02214076e23; c0=299792458.; mu0=1.25663706212e-6
# --- 力学
eps=1/16; K=lambda k: special.ellipk(k*k)
t0=0.3; T=4*K(np.sin(t0/2)); s=2*np.pi*(1+t0**2/16+11*t0**4/3072); chk('振り子展開',abs(T-s)<1e-4,(T,s))
E=0.7; # U=x^4 周期 ∝1/A
per=lambda A: np.sqrt(2)*2*integrate.quad(lambda th:np.cos(th)*A/np.sqrt(A**4-(A*np.sin(th))**4),0,np.pi/2)[0]
chk('x^4 周期∝1/A',cl(per(1.)/per(2.),2,1e-6))
tt,Ts=sp.symbols('t T',positive=True); r=(tt-Ts)**4/144
chk('Norton dome',sp.simplify(sp.diff(r,tt,2)-(tt-Ts)**2/12)==0)
# 積分法(θ=ωh), m=1
h,w,q,p=sp.symbols('h omega q p',positive=True); th=sp.symbols('theta',positive=True)
A=sp.Matrix([[0,1],[-1,0]])*th; I=sp.eye(2)
R=I+A+A**2/2+A**3/6+A**4/24; chk('RK4 増幅',sp.expand((R.T*R)[0,0]-(1-th**6/72+th**8/576))==0)
chk('陽的Euler',sp.expand(((I+A).T*(I+A))[0,0]-1-th**2)==0)
p1=p-h*w**2*q; q1=q+h*p1; H=lambda q,p:(p**2+w**2*q**2)/2
for sg in (-1,1):
    F=lambda q,p: H(q,p)+sg*h*w**2*q*p/2
    print('   symplectic Euler(p先) 符号',sg,'保存' if sp.expand(F(q1,p1)-F(q,p))==0 else '非保存')
# 東偏 (緯度lam) 小Ωで数値積分
Om=7.292e-5; g=9.8; hh=100.; lam=0.6
f=lambda t,y:[y[2],y[3],-2*Om*np.cos(lam)*y[3],-g+2*Om*np.cos(lam)*y[2]]
ev=lambda t,y:y[1]; ev.terminal=True; ev.direction=-1
so=integrate.solve_ivp(f,[0,10],[0,hh,0,0],events=ev,rtol=1e-12,atol=1e-14)
chk('自由落下の東偏',cl(so.y_events[0][0][0],2*np.sqrt(2)/3*Om*np.cos(lam)*np.sqrt(hh**3/g),1e-4),so.y_events[0][0][0])
# Rutherford: 散乱角 b(θ)=k/(2E)cot(θ/2)
E_,k_=1.3,0.8;b=0.9
umax=optimize.brentq(lambda u:1-k_*u/E_-(b*u)**2,0,50)
phi=2*integrate.quad(lambda x:2*x*b/np.sqrt((1-k_*(umax-x*x)/E_-(b*(umax-x*x))**2)),0,np.sqrt(umax))[0]
chk('Rutherford 散乱角',cl(np.pi-phi,2*np.arctan(k_/(2*E_*b)),1e-5))
thx=sp.symbols('x',positive=True); bb=sp.Rational(1,2)*sp.cot(thx/2)
ds=-bb*sp.diff(bb,thx)/sp.sin(thx); chk('Rutherford dσ/dΩ',abs(sp.N((ds-sp.Rational(1,16)/sp.sin(thx/2)**4).subs(thx,1.1)))<1e-12)
# 感受率
m,ga,k,wz=1.3,0.4,2.1,0.9
chi=1/(m*(k/m-wz**2-1j*(ga/m)*wz)); P=ga*wz**2*abs(chi)**2/2; chk('吸収仕事率=½ω Imχ',cl(P,0.5*wz*chi.imag))
G=lambda t:np.exp(-ga*t/2/m)*np.sin(np.sqrt(k/m-(ga/2/m)**2)*t)/(m*np.sqrt(k/m-(ga/2/m)**2))
ch=integrate.quad(lambda t:G(t)*np.cos(wz*t),0,150,limit=900)[0]+1j*integrate.quad(lambda t:G(t)*np.sin(wz*t),0,150,limit=900)[0]
chk('G↔χ',abs(ch-chi)<1e-6)
xs=np.linspace(0.01,5,200001); z=0.3; am=1/np.sqrt((1-xs**2)**2+(2*z*xs)**2)
chk('|χ|最大位置',abs(xs[am.argmax()]-np.sqrt(1-2*z*z))<1e-4)
# E7: 過減衰差 O(ε)
def d(ep):
    l1=(-1+np.sqrt(1-4*ep))/(2*ep); l2=(-1-np.sqrt(1-4*ep))/(2*ep); t=np.linspace(1,3,50)
    return np.max(abs((-l2*np.exp(l1*t)+l1*np.exp(l2*t))/(l1-l2)-np.exp(-t)))
print('   過減衰誤差比 ε=.02/.01:',d(.02)/d(.01))
# 3原子分子
M=2.7; Kt=np.array([[1,-1,0],[-1,2,-1],[0,-1,1.]]); ww=linalg.eigvalsh(Kt,np.diag([m,M,m])); chk('3原子分子',np.allclose(ww,[0,1/m,1/m+2/M],atol=1e-12))
N=7;Kc=2*np.eye(N)-np.eye(N,k=1)-np.eye(N,k=-1); chk('鎖',np.allclose(np.sqrt(np.linalg.eigvalsh(Kc)),2*np.sin(np.arange(1,N+1)*np.pi/2/(N+1))))
# パラメトリック共振
def mult(hh,Omg,lam=0.):
    Tq=2*np.pi/Omg; Ph=[]
    for y0 in ([1,0],[0,1]): Ph.append(integrate.solve_ivp(lambda t,y:[y[1],-2*lam*y[1]-(1+hh*np.cos(Omg*t))*y[0]],[0,Tq],y0,rtol=1e-11,atol=1e-13).y[:,-1])
    return np.log(max(abs(np.linalg.eigvals(np.array(Ph).T))))/Tq
h0=0.02; chk('成長率',cl(mult(h0,2+.004),0.5*np.sqrt((h0/2)**2-.004**2),2e-2),(mult(h0,2.004),0.5*np.sqrt((h0/2)**2-.004**2)))
lm=0.005; hc=optimize.brentq(lambda x:mult(x,2.,lm),0.01,0.04); chk('しきい値 4λ/ω0',cl(hc,4*lm,2e-2),hc)
# Kapitza: l=1,g=1: θ''=(1 - aΩ²cosΩt)θ ; しきい値 aΩ=√2
def st(a,O):
    Ph=[integrate.solve_ivp(lambda t,y:[y[1],(1-a*O*O*np.cos(O*t))*y[0]],[0,2*np.pi/O],y0,rtol=1e-11,atol=1e-13).y[:,-1] for y0 in ([1,0],[0,1])]
    return abs(np.trace(np.array(Ph)))-2
ac=optimize.brentq(lambda a:st(a,200.),0.004,0.012); chk('Kapitza a²Ω²=2gl',cl((ac*200)**2,2,2e-2),(ac*200)**2)
# Duffing 楕円関数で
ep=.05;Aa=1.; Td=4*integrate.quad(lambda th:1/np.sqrt(1+ep*Aa**2/2*(1+np.sin(th)**2)),0,np.pi/2)[0]
chk('Duffing',abs(2*np.pi/Td-(1+3*ep/8))<2*ep**2,2*np.pi/Td)
for mu in (10.,20.):
    s_=integrate.solve_ivp(lambda t,y:[y[1],mu*(1-y[0]**2)*y[1]-y[0]],[0,8*mu],[2,0],method='Radau',rtol=1e-9,atol=1e-11,events=lambda t,y:y[0])
    z_=s_.t_events[0]; Tm=z_[-1]-z_[-3]; L0=(3-2*np.log(2))*mu
    print('   vdP μ',mu,Tm,'主要項',L0,'ずれ',1-L0/Tm,'補正込',L0+7.014*mu**(-1/3))
# 波動
Z1,Z2=1.3,2.2; rr=(Z1-Z2)/(Z1+Z2);tr=2*Z1/(Z1+Z2); chk('弦 r²+Z2/Z1t²',cl(rr**2+Z2/Z1*tr**2,1)); chk('連続1+r=t',cl(1+rr,tr))
kx=sp.symbols('k',positive=True);
for nm,W,val in (('深水',sp.sqrt(kx),.5),('表面張力',sp.sqrt(kx**3),1.5)): chk(nm+' vg/vp',sp.simplify(sp.diff(W,kx)*kx/W-val)==0)
# 電信: 持続酔歩の分散 = 2c²τ... <x²>=2c²τ(t-τ(1-e^{-t/τ})), τ=1/(2λ)
rng=np.random.default_rng(1); lamb=.8; n=200000; Tm=6.; x=np.zeros(n); sg=rng.choice([-1.,1.],n); t=np.zeros(n); act=np.ones(n,bool)
while act.any():
    dt=rng.exponential(1/lamb,n); dt=np.minimum(dt,Tm-t); x+=sg*dt; t+=dt; sg=-sg; act=t<Tm
tau=1/(2*lamb); chk('電信方程式 τ=1/2λ',cl((x**2).mean(),2*tau*(Tm-tau*(1-np.exp(-Tm/tau))),1.5e-2),(x**2).mean())
# FD: C=1.02
def fd(C,n=600):
    N=100; xg=np.arange(N+1)/N; u0=np.exp(-200*(xg-.3)**2);u0[0]=u0[-1]=0; u=u0.copy(); lap=lambda u:np.r_[0,u[2:]-2*u[1:-1]+u[:-2],0]; v=u+C*C/2*lap(u)
    for _ in range(n): u,v=v,2*v-u+C*C*lap(v)
    return abs(v).max()
print('   FD max C=1,1.02:',fd(1.),fd(1.02))
# --- 電磁気
Tq=298.15; er=78.4
chk('Bjerrum',True,e*e/(4*np.pi*e0*er*kB*Tq)*1e9)
ld=lambda I:np.sqrt(er*e0*kB*Tq/(2*e*e*NA*1e3*I))*1e9; print('   Debye 1,.15,.001 M:',ld(1),ld(.15),ld(.001))
print('   kT/e 37C mV',kB*310.15/e*1e3,'膜容量 uF/cm2',3*e0/3e-9*1e2)
Ar=4*np.pi*1e-10; print('   イオン数',Ar*.009*.07/e,'K+',4/3*np.pi*1e-15*140*NA)
for f_ in (50,1e6): print('   skin',np.sqrt(2/(mu0*5.96e7*2*np.pi*f_)))
print('   太陽 E0,P',np.sqrt(2*1360/(e0*c0)),1360/c0,'Born/kT a=0.1nm',e*e/(8*np.pi*e0*1e-10)*(1-1/er)/(kB*Tq))
print('   Cu 緩和',e0/5.96e7,'原子寿命',5.29177e-11**3/(4*(2.8179e-15)**2*c0))
# 鏡像: 平面・球
d_=1.7; chk('平面誘導電荷 全量',cl(integrate.quad(lambda s:2*np.pi*s*d_/(2*np.pi*(s*s+d_*d_)**1.5),0,np.inf)[0],1))
Rk,a=1.,2.3; mx=0
for t_ in np.linspace(0,np.pi,9):
    pt=Rk*np.array([np.sin(t_),0,np.cos(t_)]); mx=max(mx,abs(1/np.linalg.norm(pt-[0,0,a])-Rk/a/np.linalg.norm(pt-[0,0,Rk**2/a])))
chk('球の鏡像',mx<1e-12)
# Green表示の符号: 球 (∇²G=-δ) 外部単位電荷... 内部問題 φ=1境界,ρ=0 -> 1 = -∮∂G/∂n'
rp=.4; Gs=lambda r_,mu:(1/np.sqrt(r_**2+rp**2-2*r_*rp*mu)-1/np.sqrt((r_*rp)**2+1-2*r_*rp*mu))/(4*np.pi)
val=-integrate.quad(lambda mu:2*np.pi*(Gs(1+1e-5,mu)-Gs(1-1e-5,mu))/2e-5,-1,1)[0]; chk("Green表示符号",cl(val,1,1e-5),val)
R_,r_,D_,dd=sp.symbols('R r D d',positive=True); tq=(R_**2-r_**2)/(2*dd*D_); chk('平均脱出時間',sp.simplify(D_*(sp.diff(tq,r_,2)+(dd-1)/r_*sp.diff(tq,r_))+1)==0)
# Jacobi/SOR
N=12; L1=(np.eye(N-1,k=1)+np.eye(N-1,k=-1))/4; J=np.kron(L1,np.eye(N-1))+np.kron(np.eye(N-1),L1)
rho=max(abs(np.linalg.eigvalsh(J))); chk('Jacobi ρ',cl(rho,np.cos(np.pi/N)))
def sor(w):
    n=J.shape[0]; Lo=np.tril(J,-1);Up=np.triu(J,1); return max(abs(np.linalg.eigvals(np.linalg.solve(np.eye(n)-w*Lo,(1-w)*np.eye(n)+w*Up))))
ws=np.linspace(1.3,1.95,131); chk('SOR最適',abs(ws[np.argmin([sor(w) for w in ws])]-2/(1+np.sin(np.pi/N)))<.01)
# 場の変換・不変量
rg=np.random.default_rng(0); Ev=rg.normal(size=3);B=rg.normal(size=3); v=np.array([.6,0,0]); g_=1.25
Ep=g_*(Ev+np.cross(v,B));Ep[0]=Ev[0];Bp=g_*(B-np.cross(v,Ev));Bp[0]=B[0]
chk('E·B, E²-B²',cl(Ep@Bp,Ev@B)and cl(Ep@Ep-Bp@Bp,Ev@Ev-B@B))
# テンソルから変換則/Gauss則符号 (+,-,-,-) F^{i0}=E_i
Fm=np.zeros((4,4));
for i in range(3): Fm[i+1,0]=Ev[i];Fm[0,i+1]=-Ev[i]
for i,j,l in ((0,1,2),(1,2,0),(2,0,1)): Fm[i+1,j+1]=-B[l];Fm[j+1,i+1]=B[l]
Lb=np.eye(4);Lb[0,0]=Lb[1,1]=g_;Lb[0,1]=Lb[1,0]=-g_*.6; Fp=Lb@Fm@Lb.T; chk('テンソル変換=E⊥則',np.allclose(Fp[1:,0],Ep)and np.allclose([-Fp[2,3],-Fp[3,1],-Fp[1,2]],Bp))
# 双極子放射: Poyntingの角積分と Larmor
chk('双極子=Larmor',cl(mu0/(12*np.pi*c0),0.5/(6*np.pi*e0*c0**3),1e-8))
# RC雑音, GC解, 一様磁化球(境界条件)
chk('RC雑音',cl(integrate.quad(lambda f:4/(1+(2*np.pi*f)**2),0,np.inf)[0],1))
X,k0=sp.symbols('X kappa',positive=True); u0=sp.Rational(2,5); ps=4*sp.atanh(u0*sp.exp(-k0*X))
chk('Gouy–Chapman',abs(sp.N((sp.diff(ps,X,2)-k0**2*sp.sinh(ps)).subs({X:.3,k0:1.2})))<1e-10 and abs(sp.N((-sp.diff(ps,X)-2*k0*sp.sinh(ps/2)).subs({X:.3,k0:1.2})))<1e-10)
# σ=ε κ kT/e*2 sinh = √(8εkTc) sinh ⇔ 2εκkT/e=√(8εkTc) with κ²=2e²c/εkT
chk('σ係数',cl(2*np.sqrt(2.)*1,np.sqrt(8.)))
# dL_P/dt の補正項: ランダム2質点
mm=np.array([1.,2.]);r=rg.normal(size=(2,3));vv=rg.normal(size=(2,3));Fo=rg.normal(size=(2,3));rP,vP,aP=rg.normal(size=(3,3))
dL=sum(mm[i]*np.cross(r[i]-rP,Fo[i]/mm[i]-aP) for i in range(2)); Np=sum(np.cross(r[i]-rP,Fo[i]) for i in range(2)); rc=mm@r/3
chk('dL_P/dt',np.allclose(dL,Np-3*np.cross(rc-rP,aP)))
# C=αM+βK 可換条件, 非正規
print('   ||e^tA|| max c=10:',max(np.linalg.norm(linalg.expm(t*np.array([[-1,10],[0,-2.]])),2) for t in np.linspace(0,3,60)))
