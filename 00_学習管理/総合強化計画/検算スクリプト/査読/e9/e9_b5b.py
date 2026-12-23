"""E9: B5 effective diffusion (PDE, no Monte Carlo), L-shape FEM rate, exercise counts."""
import numpy as np, re
from scipy import sparse
from scipy.sparse.linalg import spsolve, splu
# ---- Var(X_t) by the Fokker-Planck equation, dX = sin X dt + sqrt2 dW (U=cos x, beta=D=1)
m=6000; Lh=30*np.pi; xx=np.linspace(-Lh,Lh,m+1); xc=(xx[1:]+xx[:-1])/2; h=xx[1]-xx[0]
pi_=np.exp(-np.cos(xc)); c=np.exp(-np.cos(xx[1:-1]))/h**2
dg=np.zeros(m); dg[:-1]-=c/pi_[:-1]; dg[1:]-=c/pi_[1:]
A=sparse.diags([c/pi_[:-1],dg,c/pi_[1:]],[-1,0,1]).tocsc(); I=sparse.identity(m,format='csc')
dt=.05; lu=splu(I-dt/2*A); B=(I+dt/2*A).tocsr(); be=splu(I-dt/4*A)
for x0 in (0.,np.pi):
    pr=np.exp(-(xc-x0)**2/(2*.03**2)); pr/=pr.sum(); v={}
    for _ in range(4): pr=be.solve(pr)          # Rannacher start (4 quarter steps)
    for i in range(2,4001):
        pr=lu.solve(B@pr)
        if i in (2000,4000): v[i]=(pr*xc**2).sum()-(pr*xc).sum()**2
    print('x0',round(x0,3),'Var(200)/400',v[4000]/400,'slope',(v[4000]-v[2000])/200,'intercept',2*v[2000]-v[4000],'mass',pr.sum(),flush=True)
print('target',0.6238603604)
# ---- P1 FEM on the L-shape, uniform mesh
def fem(N):
    s=np.linspace(-1,1,2*N+1); idx=-np.ones((2*N+1,2*N+1),int); pts=[]
    for i in range(2*N+1):
        for j in range(2*N+1):
            if not (i>N and j<N): idx[i,j]=len(pts); pts.append((s[i],s[j]))
    p=np.array(pts); tri=[]
    for i in range(2*N):
        for j in range(2*N):
            if i>=N and j<N: continue
            a,b,c_,d=idx[i,j],idx[i+1,j],idx[i+1,j+1],idx[i,j+1]; tri+=[(a,b,c_),(a,c_,d)]
    T=np.array(tri); P=p[T]; e1=P[:,1]-P[:,0]; e2=P[:,2]-P[:,0]; det=e1[:,0]*e2[:,1]-e1[:,1]*e2[:,0]; area=det/2
    g1=np.stack([e2[:,1],-e2[:,0]],1)/det[:,None]; g2=np.stack([-e1[:,1],e1[:,0]],1)/det[:,None]; g=np.stack([-g1-g2,g1,g2],1)
    K=np.einsum('eik,ejk,e->eij',g,g,area); K=sparse.coo_matrix((K.ravel(),(np.repeat(T,3,1).ravel(),np.tile(T,3).ravel()))).tocsr()
    def ex(q):
        r=np.hypot(q[...,0],q[...,1]); th=np.arctan2(q[...,1],q[...,0]); th=np.where(th<-1e-14,th+2*np.pi,th); return r,th
    r,th=ex(p); u=r**(2/3)*np.sin(2*th/3); x,y=p.T
    bd=(np.abs(x)>1-1e-12)|(np.abs(y)>1-1e-12)|((np.abs(x)<1e-12)&(y<1e-12))|((np.abs(y)<1e-12)&(x>-1e-12))
    f=~bd; U=u.copy(); U[f]=spsolve(K[f][:,f],-K[f][:,bd]@u[bd])
    gu=np.einsum('eik,ei->ek',g,U[T]); err=0; L2=0
    bary=np.array([[2/3,1/6,1/6],[1/6,2/3,1/6],[1/6,1/6,2/3]])
    for b in bary:
        q=np.einsum('i,eik->ek',b,P); r,th=ex(q); ur=2/3*r**(-1/3)*np.sin(2*th/3); ut=2/3*r**(-1/3)*np.cos(2*th/3)
        gx=np.stack([ur*np.cos(th)-ut*np.sin(th),ur*np.sin(th)+ut*np.cos(th)],1); err+=(((gx-gu)**2).sum(1)*area).sum()/3
        L2+=((r**(2/3)*np.sin(2*th/3)-U[T]@b)**2*area).sum()/3
    return np.sqrt(err),np.sqrt(L2)
E=[fem(N) for N in (8,16,32,64)]
print('L-shape H1 err',[e[0] for e in E],'orders H1',[np.log2(E[i][0]/E[i+1][0]) for i in range(3)],'L2',[np.log2(E[i][1]/E[i+1][1]) for i in range(3)])
# ---- counts
txt=open(__import__('pathlib').Path(__file__).resolve().parents[3]/'設計書'/'設計書_B5_関数解析.md',encoding='utf-8').read()
body=txt[txt.index('### 3.1'):txt.index('### 3.5')]; tot=dict(A=0,B=0,C=0,D=0); cnt=0
for ln in body.splitlines():
    if ln.startswith('- **演習'):
        cnt+=1; seg=ln.split('**:',1)[1].split('。')[0]
        for k,vv in re.findall(r'([ABCD])(\d+)',seg): tot[k]+=int(vv)
print('exercise lines',cnt,tot,sum(tot.values()))
for f in ('B1_数理生物学','B3_生存時間解析','B5_関数解析'):
    t=open(__import__('pathlib').Path(__file__).resolve().parents[3]/'設計書'/f'設計書_{f}.md',encoding='utf-8').read()
    t=t[t.index('## 3.'):t.index('## 4.')]
    out={}; key=None
    for ln in t.splitlines():
        if ln.startswith('### 3.'): key=ln[4:22]; out[key]=[]
        mm=re.match(r'(?:####|\*\*)\s*第(\d+)章.*?[（(](\d+)(?:ページ|頁)',ln)
        if mm and key: out[key].append(int(mm.group(2)))
    print(f,{k:(len(v),sum(v)) for k,v in out.items() if v})
