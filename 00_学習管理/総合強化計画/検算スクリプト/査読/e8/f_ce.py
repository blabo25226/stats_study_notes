# E8: 仮定の欠落を示す反例
import sys, numpy as np
from scipy import integrate, linalg
sys.stdout.reconfigure(encoding='utf-8')
# (1) U'(x)=x^3 sin^2(1/x): 0 は唯一の極小点(U'>=0 for x>0, 奇関数)だが x=1/(n pi) も平衡点
Up=lambda x: x**3*np.sin(1/x)**2 if x!=0 else 0.
for n in (1,5,50):
    x0=1/(n*np.pi); print('U\'(1/nπ)',n,Up(x0))
xs=np.linspace(1e-3,.5,100001); print('min U\' (x>0)',min(Up(x) for x in xs))
s=integrate.solve_ivp(lambda t,y:[y[1],-Up(y[0])-y[1]],[0,1e4],[1/np.pi,0],method='LSODA',rtol=1e-10,atol=1e-14); print('x(1e4) 初期 1/π=',1/np.pi,s.y[0,-1])
# (2) アドミタンス Y=sC (極なし): 有界入力 sin(t²) に対し出力 C dV/dt=2t cos(t²) は非有界
t=np.linspace(0,100,2000001); print('|V|max',abs(np.sin(t*t)).max(),'|I|max',abs(2*t*np.cos(t*t)).max())
# (3) 無限大の壁で仕切られた同じ幅の2つの井戸: 基底状態が2重縮退
n=300;h=1/(n+1);A=(2*np.eye(n)-np.eye(n,k=1)-np.eye(n,k=-1))/h**2/2; ev=np.linalg.eigvalsh(linalg.block_diag(A,A))[:4]; print('2箱の準位',ev,'π²/2=',np.pi**2/2)
