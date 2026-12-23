# E8: Klein–Kramers 固有値(食い違い格子), MFPT, 雑音誘起ドリフト, 残りの定数・等式
import sys, numpy as np, time
from scipy import integrate, sparse, special
from scipy.sparse import linalg as sl
sys.stdout.reconfigure(encoding='utf-8')
def chk(n, ok, d=''): print(('OK  ' if ok else 'NG  ')+n+'  '+str(d),flush=True)
cl=lambda a,b,t=1e-6: abs(a-b)<=t*max(1e-300,abs(b))
def tau(be,x0,xb):
    y=np.linspace(-2.6,xb,200001);u=(y*y-1)**2/4;I=integrate.cumulative_trapezoid(np.exp(-be*u),y,initial=0);G=integrate.cumulative_trapezoid(np.exp(be*u)*I,y,initial=0);return(G[-1]-G[np.searchsorted(y,x0)])*be
for bd in():
    be=4*bd;t1=tau(be,-1,1);t0=tau(be,-1,0);kr=np.sqrt(2)/2/np.pi*np.exp(-bd);print('   βΔU',bd,'kK/k厳密=',kr*t1,'τ頂上/τ',t0/t1,flush=True)
def kk(ze,bd,nh,nx=160,L=2.3):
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
for bd in(5,):
    for ze,nh in((1.,24),(.3,60),(.1,90),(.04,180),(.02,70),(.02,190)):
        t=time.time();ev=kk(ze,bd,nh);kf=wa/2/np.pi/wb*(np.sqrt(ze*ze/4+wb*wb)-ze/2)*np.exp(-bd);kl=ze*4*bd*4/3*wa/2/np.pi*np.exp(-bd)
        print(f'   βΔU={bd} ζ={ze}: λ0={ev[0]:.1e} λ1/(2k中強)={ev[1]/2/kf:.4f} λ1/(2k_TST)={ev[1]/(2*wa/2/np.pi*np.exp(-bd)):.4f} λ1/(ζβI ω/2π e^-)={ev[1]/kl:.4f} ({time.time()-t:.0f}s)',flush=True)
