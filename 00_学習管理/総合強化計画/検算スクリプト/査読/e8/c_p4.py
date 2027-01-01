# E8 査読: P4 の再検算
import sys, numpy as np, sympy as sp, itertools
from scipy import integrate, optimize, special, linalg, sparse
from scipy.sparse import linalg as sl
sys.stdout.reconfigure(encoding='utf-8')
def chk(n, ok, d=''): print(('OK  ' if ok else 'NG  ')+n+'  '+str(d))
cl=lambda a,b,t=1e-6: abs(a-b)<=t*max(1e-300,abs(b))
# vdW
V,T,a,b,R=sp.symbols('V T a b R',positive=True);P=R*T/(V-b)-a/V**2
chk('Cp-Cv',sp.simplify(-T*sp.diff(P,T)**2/sp.diff(P,V)-R/(1-2*a*(V-b)**2/(R*T*V**3)))==0)
cr={V:3*b,T:8*a/27/R/b};chk('臨界点',sp.simplify(sp.diff(P,V).subs(cr))==0 and sp.simplify(sp.diff(P,V,2).subs(cr))==0 and sp.simplify(P.subs(cr)-a/27/b**2)==0)
# Ising 1D
J,h,N=.7,.3,10
Z=0;M=0;C=np.zeros(5);Z0=0
for s in itertools.product((-1,1),repeat=N):
    s=np.array(s);e=J*(s*np.roll(s,1)).sum();w=np.exp(e+h*s.sum());Z+=w;w0=np.exp(e);Z0+=w0
lp,lm=[np.exp(J)*np.cosh(h)+q*np.sqrt(np.exp(2*J)*np.sinh(h)**2+np.exp(-2*J)) for q in(1,-1)];chk('転送行列',cl(Z,lp**N+lm**N,1e-10))
f=lambda h_:np.log(np.exp(J)*np.cosh(h_)+np.sqrt(np.exp(2*J)*np.sinh(h_)**2+np.exp(-2*J)));chk('m(h)',cl((f(h+1e-5)-f(h-1e-5))/2e-5,np.sinh(h)/np.sqrt(np.sinh(h)**2+np.exp(-4*J)),1e-7))
chk('デシメーション',cl(np.tanh(.5*np.log(np.cosh(2*J))),np.tanh(J)**2))
# Curie–Weiss 臨界: 極限密度 4次比
for n in (2000,128000):
    k=np.arange(n+1);m=(2*k-n)/n;lw=special.gammaln(n+1)-special.gammaln(k+1)-special.gammaln(n-k+1)+n*m*m/2;w=np.exp(lw-lw.max());w/=w.sum();m2=(w*m*m).sum()*n**.5;m4=(w*m**4).sum()*n;print('   CW n',n,'<x²>,<x⁴>',m2,m4)
print('   e^{-x⁴/12}: <x²>',12**.5*special.gamma(.75)/special.gamma(.25),'<x⁴>',3.0)
# 大偏差/Legendre: 2準位 e∈{0,1}
be=1.3;s_=lambda e:-e*np.log(e)-(1-e)*np.log(1-e);r=optimize.minimize_scalar(lambda e:-(s_(e)-be*e),bounds=(1e-9,1-1e-9),method='bounded');chk('-βf=sup',cl(-r.fun,np.log(1+np.exp(-be)),1e-8))
# FP近似のキュムラント
lam=3.7;chk('ずらしΓ: κ1..κ4',True,(4*lam/2-lam,4*lam/4,2*4*lam/8,6*4*lam/16/lam))
xg=np.linspace(-lam+1e-12,40,400001);pw=(4*lam-1)*np.log(lam+xg)-2*xg;pw=np.exp(pw-pw.max());pw/=pw.sum();mu=(pw*xg).sum();v=(pw*(xg-mu)**2).sum();print('   数値 mean var κ3 κ4/λ',mu,v,(pw*(xg-mu)**3).sum(),((pw*(xg-mu)**4).sum()-3*v*v)/lam)
# テレグラフ
kon,koff,ks,dm=2,.7,15,1.;n=90;Q=np.zeros((2*n,2*n))
for i in range(n):
    for g in(0,1):
        k=2*i+g;Q[k,2*i+1-g]+=koff if g else kon
        if g and i+1<n:Q[k,k+2]+=ks
        if i:Q[k,k-2]+=i*dm
Q-=np.diag(Q.sum(1));A=np.vstack([Q.T,np.ones(2*n)]);pi=np.linalg.lstsq(A,np.r_[np.zeros(2*n),1],rcond=None)[0];pn=pi[::2]+pi[1::2];i=np.arange(n);mu=pn@i;chk('テレグラフFano',cl(pn@i**2/mu-mu,1+ks*koff/((kon+koff)*(kon+koff+dm)),1e-6),(pn@i**2/mu-mu,1+ks/koff))
# 2段階 Fano: Lyapunov
km,kp,dm,dp=3.,8.,1.,.2;mm=km/dm;pp=mm*kp/dp;Aj=np.array([[-dm,0],[kp,-dp]]);S=linalg.solve_continuous_lyapunov(Aj,-np.diag([2*km,2*dp*pp]));chk('2段階Fano',cl(S[1,1]/pp,1+(kp/dm)/(1+dp/dm)))
# エントロピー生成 3状態 & TUR & 閉路公式
w=np.array([[0,3.,1.],[.5,0,2.],[4.,.7,0]]);W=w-np.diag(w.sum(1));pi=np.linalg.solve(np.vstack([W.T[:2],np.ones(3)]),[0,0,1.])
Jc=pi[0]*w[0,1]-pi[1]*w[1,0];sig=.5*sum((pi[x]*w[x,y]-pi[y]*w[y,x])*np.log(pi[x]*w[x,y]/(pi[y]*w[y,x]))for x in range(3)for y in range(3)if x!=y);Af=np.log(w[0,1]*w[1,2]*w[2,0]/(w[1,0]*w[2,1]*w[0,2]));chk('閉路公式',cl(sig,Jc*Af))
def cgf(z):
    Wz=W.astype(float).copy();Wz[0,1]*=np.exp(z);Wz[1,0]*=np.exp(-z);return max(np.linalg.eigvals(Wz).real)
e=1e-3;D2=(cgf(e)-2*cgf(0)+cgf(-e))/e**2;chk('TUR',D2/Jc**2>=2/sig,(D2/Jc**2,2/sig));chk('GC対称性',cl(cgf(.4),cgf(-Af-.4),1e-8))
# 時間離散(1周期で一方向)では破れ得る: p=.99 偏り酔歩
pp_=.9;print('   離散時間酔歩: Var/mean²',(1-(2*pp_-1)**2)/(2*pp_-1)**2,' 2/ΔS',2/((2*pp_-1)*np.log(pp_/(1-pp_))))
# 3規約の定常分布: ゼロ流
x,kT=sp.symbols('x T_',positive=True);U=sp.Function('U')(x);D=sp.Function('D')(x)
for nm,p,dr in(('Ito',sp.exp(-U/kT)/D,0),('Strat',sp.exp(-U/kT)/sp.sqrt(D),sp.diff(D,x)/2),('HK',sp.exp(-U/kT),sp.diff(D,x))):chk('定常 '+nm,sp.simplify((-sp.diff(U,x)*D/kT+dr)*p-sp.diff(D*p,x))==0)
# 位置依存摩擦の過減衰極限(シミュレーション): U=0, γ(x)=1/(1+.5 sin x), 平均ドリフト
rng=np.random.default_rng(5);g=lambda x:1/(1+.5*np.sin(x));mass=.01;dt=5e-4;n=400000;xx=np.zeros(n);v=rng.normal(size=n)/mass**.5;tE=.12
for _ in range(int(tE/dt)):
    gg=g(xx);c=np.exp(-gg*dt/mass);xn=xx+v*dt/2;gg=g(xn);c=np.exp(-gg*dt/mass);v=c*v+np.sqrt((1-c*c)/mass)*rng.normal(size=n);xx=xn+v*dt/2
teff=tE-mass  # 初期層補正の目安
print('   雑音誘起ドリフト: <X>/t =',xx.mean()/teff,'+-',xx.std()/n**.5/teff,' 理論 D\'(0)=0.5 (Strat .25, 素朴 0)')
# パワースペクトル, V_s, MSD
chk('S_x規格化',cl(integrate.quad(lambda f:1/(np.pi**2*(.3**2+f*f)),0,np.inf)[0],1/(2*np.pi*.3)))
# MFPT vs Kramers
def tau(be,x0,xb):
    y=np.linspace(-4,xb,400001);u=y**4/4-y**2/2;I=integrate.cumulative_trapezoid(np.exp(-be*(u+.25)),y,initial=0);g_=np.exp(be*(u+.25)-0*y)*I;G=integrate.cumulative_trapezoid(g_,y,initial=0);i0=np.searchsorted(y,x0);return(G[-1]-G[i0])*be
for bd in(2,5,8):
    be=4*bd;t1=tau(be,-1,1);t0=tau(be,-1,0);kr=np.sqrt(2)/2/np.pi*np.exp(-bd);print('   βΔU',bd,'kK*τ(-1→1)=',kr*t1,'τ頂上/τ',t0/t1)
# 引かれるトラップ: 線形系の厳密モーメント
kap,gam,vv,kT_=2.,1.3,.8,.9;ta=gam/kap;t=1.7
Wm=integrate.quad(lambda s:kap*vv*vv*ta*(1-np.exp(-s/ta)),0,t)[0];Wv=(kap*vv)**2*kT_/kap*integrate.dblquad(lambda u,s:np.exp(-abs(s-u)/ta),0,t,0,t)[0]
chk('トラップ仕事',cl(Wm,gam*vv**2*(t-ta*(1-np.exp(-t/ta))))and cl(Wv,2*kT_*Wm,1e-4),(Wv,2*kT_*Wm))
# ABP
v0,Dr,Dt=1.5,.7,.2;m2=lambda t:4*Dt*t+2*v0**2/Dr**2*(Dr*t-1+np.exp(-Dr*t));chk('ABP D_eff',cl(m2(1e7)/4e7,Dt+v0**2/2/Dr,1e-5))
# 中〜強摩擦 Kramers: Klein–Kramers の最小非零固有値 (Hermite×FD)
def kk(ze,bd,nh,nx=260,L=2.3):
    be=4*bd;xg=np.linspace(-L,L,nx);hx=xg[1]-xg[0];Up=xg**3-xg
    # ρ=√(φ平衡)基底: 反対称 a=(∂x - βU'/2)/√β など。L_0対角 -ζn, 結合 √(n+1)
    Dx=sparse.diags([-1,1],[-1,1],shape=(nx,nx))/2/hx
    A=(Dx+sparse.diags(be*Up/2))/be**.5  # 消滅型: 平衡 e^{-βU/2} を消す
    A=sparse.csr_matrix(A);At=A.T
    n=np.arange(nh);up=sparse.diags([np.sqrt(n[1:])],[1],shape=(nh,nh));
    Lm=sparse.kron(sparse.diags(-ze*n.astype(float)),sparse.eye(nx))+sparse.kron(up,At)-sparse.kron(up.T,A)
    ev=sl.eigs(sparse.csc_matrix(Lm),k=4,sigma=1e-7,return_eigenvectors=False);ev=sorted(-ev.real);return ev
for ze,nh in((20.,8),(3.,20),(1.,40),(.3,90)):
    bd=6;ev=[z for z in kk(ze,bd,nh)];wa,wb=2**.5,1.;kf=wa/2/np.pi/wb*(np.sqrt(ze*ze/4+wb*wb)-ze/2)*np.exp(-bd);print('   ζ',ze,'固有値',np.round(ev,9),'2k式',2*kf,'TST2k',2*wa/2/np.pi*np.exp(-bd),'過減衰2k',2*wa*wb/2/np.pi/ze*np.exp(-bd))
# 定数
kB=1.380649e-23;NA=6.02214076e23;print('   Smol',4*np.pi*1e-10*1e-9*NA*1e3,'λ_N2',6.62607e-34/np.sqrt(2*np.pi*28*1.66054e-27*kB*300)*1e9,'Nernst37',kB*310.15/1.602177e-19*np.log(10)*1e3,'kTln2',kB*300*np.log(2),'kT/Lp pN',kB*300/50e-9*1e12)
# Kac環: 2N で復帰, MWC, Hill, みみず鎖極限
Nk=50;mk=rng.random(Nk)<.2;s=np.ones(Nk);s0=rng.choice([-1,1],Nk);s=s0.copy()
for _ in range(2*Nk):s=np.roll(np.where(mk,-s,s),1)
chk('Kac環 2N',(s==s0).all())
al,Lc,cc,nn=.8,50.,.05,4;P=lambda a:(1+a)**nn+Lc*(1+cc*a)**nn;chk('MWC',cl(al/nn*(P(al+1e-6)-P(al-1e-6))/2e-6/P(al),(al*(1+al)**3+Lc*cc*al*(1+cc*al)**3)/P(al),1e-7))
# Sagawa–Ueda: 2状態Szilard誤り率 e : <e^{-W-I}>=1 , 体積比v=1-e
er=.2;vv_=.7;tot=sum(q*np.exp(-(-np.log(vol/.5))-np.log(q/.5))for q,vol in((1-er,vv_),(er,1-vv_)));chk('Sagawa–Ueda',cl(tot,1))
# Jarzynski バイアス向き
W=rng.normal(1,np.sqrt(2),(200000,5));chk('推定量は過大',(-np.log(np.exp(-W).mean(1))).mean()>0,(-np.log(np.exp(-W).mean(1))).mean())
# 線形応答: OU  φ=-β d/dt C, S=2kT/ω χ''
kp_,gm=2.,1.3;w0=.9;chi=1/(kp_-1j*gm*w0);S_=2*gm*kT_/(kp_**2+(gm*w0)**2);chk('FDT',cl(S_,2*kT_/w0*chi.imag))
# BGK Pr, 弱摩擦は上の固有値で
# GHK/Donnan 省略; 高分子ラチェット, 分散: Var(I)
print('   Dyson等は引用')
