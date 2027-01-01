import numpy as np
from scipy.integrate import solve_ivp
rng=np.random.default_rng(20261226)
def ric(k,T,m0=1.5,g0=.2):  # 正味: k の率で消える確率の対数を同時に解く
    return solve_ivp(lambda t,v:[-v[0]-k*v[1]*v[0],-2*v[1]+1-k*v[1]**2,.5*(v[0]**2+v[1])],(0,T),[m0,g0,0],rtol=1e-11,atol=1e-13).y[:,-1]
kT,kC=1.,1.
th={T:(np.exp(-kT*ric(kT,T)[2]),np.exp(-kT*ric(kT+kC,T)[2])) for T in (1,2,4)}
def rep(n,h,T):
    X=1.5+np.sqrt(.2)*rng.standard_normal(n); al=np.ones(n,bool); w=np.zeros(n); km=1.; o=[]
    e=np.exp(-h); s=np.sqrt((1-e*e)/2)
    for j in range(int(round(T/h))):
        Y=X*e+s*rng.standard_normal(n); q=h*(X*X+Y*Y)/4; w+=kC*q; Y0=al.sum()
        ev=al&(rng.random(n)<1-np.exp(-(kT+kC)*q)); iT=ev&(rng.random(n)<kT/(kT+kC))
        km*=1-iT.sum()/(Y0-.5*(ev&~iT).sum()); al&=~ev; X=Y
        if round((j+1)*h,9) in (1,2,4): o.append((km,(al*np.exp(w)).mean()))
    return o
R=np.array([rep(20000,.02,4) for _ in range(60)])
for i,T in enumerate((1,2,4)):
    print(T,'理論 正味,KM極限',th[T],'MC KM',R[:,i,0].mean(),'SE',R[:,i,0].std(ddof=1)/60**.5,'IPCW',R[:,i,1].mean(),'SE',R[:,i,1].std(ddof=1)/60**.5)
# 重みの2次モーメント E[exp∫(kC-kT)X^2/2] : kC=3,kT=1 では有限時間で発散
ev=lambda t,v:v[0]-1e6
ev.terminal=True
print('発散時刻 kC-kT=2, gamma0=.2',solve_ivp(lambda t,v:[-2*v[0]+1+2*v[0]**2],(0,50),[.2],events=ev,rtol=1e-10).t[-1], '式', np.pi/2-np.arctan(2*.2-1))
