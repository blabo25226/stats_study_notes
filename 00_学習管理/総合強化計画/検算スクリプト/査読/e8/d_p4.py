# E8: Klein–Kramers 固有値(食い違い格子), MFPT, 雑音誘起ドリフト, 残りの定数・等式
import sys, numpy as np, time
from scipy import integrate, sparse, special
from scipy.sparse import linalg as sl
sys.stdout.reconfigure(encoding='utf-8')
def chk(n, ok, d=''): print(('OK  ' if ok else 'NG  ')+n+'  '+str(d),flush=True)
cl=lambda a,b,t=1e-6: abs(a-b)<=t*max(1e-300,abs(b))
def tau(be,x0,xb):
    y=np.linspace(-2.6,xb,200001);u=(y*y-1)**2/4;I=integrate.cumulative_trapezoid(np.exp(-be*u),y,initial=0);G=integrate.cumulative_trapezoid(np.exp(be*u)*I,y,initial=0);return(G[-1]-G[np.searchsorted(y,x0)])*be
for bd in(2,5,8,12.5):
    be=4*bd;t1=tau(be,-1,1);t0=tau(be,-1,0);kr=np.sqrt(2)/2/np.pi*np.exp(-bd);print('   βΔU',bd,'kK/k厳密=',kr*t1,'τ頂上/τ',t0/t1,flush=True)
def kk(ze,bd,nh,nx=240,L=2.3):
    be=4*bd;h=2*L/nx;xn=-L+h*(np.arange(nx)+.5);xm=-L+h*np.arange(1,nx)
    ph=lambda x:np.exp(-be*(x*x-1)**2/8)
    Dn=sparse.diags([-1,1],[0,1],shape=(nx-1,nx))/h
    A=sparse.diags(ph(xm))@Dn@sparse.diags(1/ph(xn))/be**.5       # node->mid
    B=-sparse.diags(ph(xn))@Dn.T@sparse.diags(1/ph(xm))/be**.5     # mid->node
    bl=[[None]*nh for _ in range(nh)]
    for n in range(nh):
        bl[n][n]=-ze*n*sparse.eye(nx if n%2==0 else nx-1)
        if n+1<nh:
            M=A if n%2==0 else B
            bl[n+1][n]=-np.sqrt(n+1)*M; bl[n][n+1]=np.sqrt(n+1)*M.T
    ev=sl.eigs(sparse.bmat(bl,format='csc'),k=3,sigma=1e-7,return_eigenvectors=False);return sorted(-ev.real)
wa,wb=2**.5,1.
for bd in(5,9):
    for ze,nh in((20.,6),(3.,16),(1.,40),(.3,90),(.1,140),(.05,180)):
        t=time.time();ev=kk(ze,bd,nh);kf=wa/2/np.pi/wb*(np.sqrt(ze*ze/4+wb*wb)-ze/2)*np.exp(-bd);kl=ze*4*bd*4/3*wa/2/np.pi*np.exp(-bd)
        print(f'   βΔU={bd} ζ={ze}: λ0={ev[0]:.1e} λ1/(2k中強)={ev[1]/2/kf:.4f} λ1/(2k_TST)={ev[1]/(2*wa/2/np.pi*np.exp(-bd)):.4f} λ1/(ζβI ω/2π e^-)={ev[1]/kl:.4f} ({time.time()-t:.0f}s)',flush=True)
rng=np.random.default_rng(5);g=lambda x:1/(1+.5*np.sin(x))
for mass in(.01,.0025):
    n=60000;dt=mass/12;xx=np.zeros(n);v=rng.normal(size=n)/mass**.5;tE=.12;S=0
    for _ in range(int(round(tE/dt))):
        xn=xx+v*dt/2;gg=g(xn);c=np.exp(-gg*dt/mass);v=c*v+np.sqrt((1-c*c)/mass)*rng.normal(size=n);xx=xn+v*dt/2
    print('   m',mass,'<X>/t',xx.mean()/tE,'+-',xx.std()/n**.5/tE,' 極限理論: 0.5*(1-e^{-t})/t級=',.5*(1-np.exp(-tE*1.))/tE,'(Strat は半分)',flush=True)
kB=1.380649e-23;NA=6.02214076e23;print('   Smol',4*np.pi*1e-10*1e-9*NA*1e3,'λ_N2',6.62607e-34/np.sqrt(2*np.pi*28*1.66054e-27*kB*300)*1e9,'Nernst37',kB*310.15/1.602177e-19*np.log(10)*1e3,'kTln2',kB*300*np.log(2),'kT/Lp pN',kB*300/50e-9*1e12)
Nk=50;mk=rng.random(Nk)<.2;s0=rng.choice([-1,1],Nk);s=s0.copy()
for _ in range(2*Nk):s=np.roll(np.where(mk,-s,s),1)
chk('Kac環 2N',(s==s0).all())
al,Lc,cc,nn=.8,50.,.05,4;P=lambda a:(1+a)**nn+Lc*(1+cc*a)**nn;chk('MWC',cl(al/nn*(P(al+1e-6)-P(al-1e-6))/2e-6/P(al),(al*(1+al)**3+Lc*cc*al*(1+cc*al)**3)/P(al),1e-7))
er=.2;vv_=.7;tot=sum(q*np.exp(-(-np.log(vol/.5))-np.log(q/.5))for q,vol in((1-er,vv_),(er,1-vv_)));chk('Sagawa–Ueda(Szilard,誤り率.2)',cl(tot,1),tot)
W=rng.normal(1,np.sqrt(2),(200000,5));chk('Jarzynski推定量は過大(真値0)',(-np.log(np.exp(-W).mean(1))).mean()>0,(-np.log(np.exp(-W).mean(1))).mean())
kp_,gm,kT_=2.,1.3,.9;w0=.9;chi=1/(kp_-1j*gm*w0);chk('FDT',cl(2*gm*kT_/(kp_**2+(gm*w0)**2),2*kT_/w0*chi.imag))
from numpy.polynomial import laguerre
# BGK κ: κ=(τ m²/… )∫ → ⟨(v²/2-5/2)² v_x²⟩ = 5/2 (n kB² T τ/m 単位); η: ⟨vx²vy²⟩=1
mom=lambda f:integrate.quad(lambda v:4*np.pi*v*v*np.exp(-v*v/2)/(2*np.pi)**1.5*f(v),0,30)[0]
chk('BGK κ=5/2, η=1',cl(mom(lambda v:v*v/3*(v*v/2-2.5)**2),2.5)and cl(mom(lambda v:v**4/15),1))
