# PR6 命題16.8(時計の取り替え)の確認。dX=-0.4(1+t)dt+sqrt(1+t)dW, X_0=1 が 0 に達していない確率を、
# 1段ずつ厳密な正規分布とブラウン橋補正で求め、公式 S_BM(A(t)) と比べる。シードを3つ変える
import numpy as np
from scipy.stats import norm
F=lambda t: norm.cdf((1-.4*t)/np.sqrt(t))-np.exp(.8)*norm.cdf((-1-.4*t)/np.sqrt(t))
M=1000000;n=40;T=1.5;g=np.linspace(0,T,n+1);tau=g+g**2/2
for s in (101,102,103):
    r=np.random.default_rng(s);X=np.ones(M);w=np.ones(M)
    for i in range(n):
        d=tau[i+1]-tau[i];Y=X-.4*d+np.sqrt(d)*r.standard_normal(M)
        w*=np.where(Y>0,1-np.exp(-2*np.maximum(X,0)*np.maximum(Y,0)/d),0);X=Y
    se=w.std()/np.sqrt(M);print(s,round(w.mean(),5),round(se,5),'公式',round(F(tau[-1]),5),'z',round((w.mean()-F(tau[-1]))/se,2))
