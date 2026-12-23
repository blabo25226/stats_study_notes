# -*- coding: utf-8 -*-
# 査読E1: モンテカルロ（ゆらぎの定理の偏り、例3.3 の s=1.2、OU の漸近分散と最尤推定量、時間反転）
import sys, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
rng = np.random.default_rng(424242)
t0 = time.time()

print("=== 1. 積分型ゆらぎの定理 T=0.5, om=0.7: 刻みを変えて偏りを見る（遷移は厳密、確率積分は中点則）===")
om = .7; T = .5; M = 1_000_000
for n in (10, 25, 100):
    h = T/n; c, s = np.cos(om*h), np.sin(om*h); e = np.exp(-h); sd = np.sqrt(1 - e*e)
    # dX=-(I+om R)X dt+sqrt2 dW -> X_{t+h}=e^{-h}Rot(-om h)X + N(0,1-e^{-2h})
    X = rng.standard_normal((2, M)); X0 = X.copy(); I = np.zeros(M)
    for _ in range(n):
        Y = np.empty_like(X)
        Y[0] = e*(c*X[0] + s*X[1]) + sd*rng.standard_normal(M)
        Y[1] = e*(-s*X[0] + c*X[1]) + sd*rng.standard_normal(M)
        mx, my = (X[0] + Y[0])/2, (X[1] + Y[1])/2
        dx, dy = Y[0] - X[0], Y[1] - X[1]
        I += (-(mx - om*my))*dx + (-(om*mx + my))*dy
        X = Y
    ds = (X**2).sum(0)/2 - (X0**2).sum(0)/2 + I
    w = np.exp(-ds)
    print(f"n={n}: E[ds]={ds.mean():.4f}±{ds.std()/M**.5:.4f} (理論 {2*om*om*T:.3f})  E[e^-ds]={w.mean():.4f}±{w.std()/M**.5:.4f}")
print(f"  {time.time()-t0:.1f}s")

print("=== 2. 例3.3 s=1.2: log X の半陰的でない Euler、定常分布から出発し、長時間でもモーメントが保たれるか ===")
for s in (.8, 1.2):
    al = 1/s**2 - .5; m1 = None
    for start in ("定常分布", "X=1"):
        for h in ((2e-3, 1e-3) if start == "X=1" else (1e-3,)):
            N = 20000
            Y = .5*np.log(rng.gamma(al, s*s, N)) if start == "定常分布" else np.zeros(N)
            n = int(60/h) if start == "X=1" else int(20/h); acc = []
            for k in range(n):
                Y += (1 - np.exp(2*Y) - s*s/2)*h + s*np.sqrt(h)*rng.standard_normal(N)
                if k % 500 == 0 and k*h in (8.0, 20.0, 40.0): pass
                if start == "X=1" and abs(k*h - 8) < h/2: early = np.exp(2*Y).mean()
            Z = np.exp(2*Y)
            print(f"s={s} 出発={start} h={h}: E[X]={np.exp(Y).mean():.4f} E[X^2]={Z.mean():.4f}±{Z.std()/N**.5:.4f} (理論 {s*s*al:.4f})" + (f"  t=8 の値 {early:.4f}" if start == "X=1" else ""))
print(f"  {time.time()-t0:.1f}s")

print("=== 3. OU: 漸近分散と最尤推定量 ===")
th, sg, T, h, M = 1.3, .8, 200., .02, 10000
s2 = sg*sg/2/th; e = np.exp(-th*h); sd = np.sqrt(s2*(1 - e*e))
X = np.sqrt(s2)*rng.standard_normal(M); A = np.zeros((2, M)); X0 = X.copy(); q = np.zeros(M)
for _ in range(int(T/h)):
    Y = e*X + sd*rng.standard_normal(M)
    A[0] += h*(X + Y)/2; A[1] += h*(X*X + Y*Y)/2; q += h*(X*X + Y*Y)/2; X = Y
v = A.var(1)/T
# 連続観測の MLE: -int X dX = -(X_T^2-X_0^2-sigma^2 T)/2
hat = -(X**2 - X0**2 - sg**2*T)/2/q
print("f=x:", v[0], sg**2/th**2*(1 - (1 - np.exp(-th*T))/th/T), " f=x^2:", v[1], sg**4/2/th**3*(1 - 1/(2*th*T)))
print(f"T Var(MLE)={T*hat.var():.4f} (2theta={2*th}), 標準誤差の目安 {2*th*np.sqrt(2/M):.3f}, 平均 {hat.mean():.4f}")
print(f"  {time.time()-t0:.1f}s")
