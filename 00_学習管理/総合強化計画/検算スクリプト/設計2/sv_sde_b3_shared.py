import numpy as np
from scipy.integrate import solve_ivp
# 追加の点検: (1) 潜在CIRを2人が共有: E e^{-2Λ} >= (E e^{-Λ})^2, (2) 生存者の分布とQ過程の違い (OU,0で吸収) MC
th,m,s=1.,.5,1.
def S(c,t,x):
    y=solve_ivp(lambda u,v:[c-th*v[0]-s*s/2*v[0]**2,th*m*v[0]],(0,t),[0,0],rtol=1e-11,atol=1e-13).y[:,-1]; return np.exp(-y[1]-y[0]*x)
print('共有',S(2,3,.5),S(1,3,.5)**2)
G=(th**2+2*s*s)**.5; print('長時間のハザード',2*th*m/(G+th),-np.log(S(1,40,.5)/S(1,39,.5)))
rng=np.random.default_rng(20261227); n=400000; dt=.005; X=np.full(n,1.); al=np.ones(n,bool); Xs=None
e=np.exp(-dt); sd=np.sqrt((1-e*e)/2)
for j in range(800):   # t=4, 途中 s=2 の位置を記録
    Y=X*e+sd*rng.standard_normal(n)
    al&=(Y>0)&(rng.random(n)>np.exp(-2*np.maximum(X*Y,0)/dt)); X=Y
    if j==399: Xs=X.copy()
print('時刻4の生存者の平均',X[al].mean(),'SE',X[al].std()/al.sum()**.5,'QSD',np.sqrt(np.pi)/2,'| 時刻4まで生きた人の時刻2の平均',Xs[al].mean(),'SE',Xs[al].std()/al.sum()**.5,'Q過程',2/np.sqrt(np.pi), 'n',al.sum())
