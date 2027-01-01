# E8 査読: P4 の再検算
import sys, numpy as np, sympy as sp, itertools
from scipy import integrate, optimize, special, linalg, sparse
from scipy.sparse import linalg as sl
sys.stdout.reconfigure(encoding='utf-8')
def chk(n, ok, d=''): print(('OK  ' if ok else 'NG  ')+n+'  '+str(d))
cl=lambda a,b,t=1e-6: abs(a-b)<=t*max(1e-300,abs(b))
import time;T0=time.time();x=None
# 位置依存摩擦の過減衰極限(シミュレーション): U=0, γ(x)=1/(1+.5 sin x), 平均ドリフト
rng=np.random.default_rng(5);g=lambda x:1/(1+.5*np.sin(x));mass=.01;dt=5e-4;n=60000;xx=np.zeros(n);v=rng.normal(size=n)/mass**.5;tE=.12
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
