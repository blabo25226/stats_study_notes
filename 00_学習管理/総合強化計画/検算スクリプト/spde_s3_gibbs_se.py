import sys, numpy as np
seed=int(sys.argv[1]); dt=float(sys.argv[2]); rng=np.random.default_rng(seed); pi=np.pi
N=32; Mg=96; xg=(np.arange(Mg)+.5)*pi/Mg; dx=pi/Mg; k=np.arange(1,N+1.); lam=k**2
E=np.sqrt(2/pi)*np.sin(np.outer(k,xg)); em=np.sqrt(2/pi)*np.sin(k*pi/2)
R=1500; a=np.exp(-lam*dt); phi=-np.expm1(-lam*dt)/lam; s=np.sqrt(-np.expm1(-2*lam*dt)/(2*lam))
x=rng.standard_normal((R,N))/np.sqrt(2*lam); nb=int(6/dt); na=int(14/dt); A=np.zeros(R); B=np.zeros(R); c=0
for n in range(nb+na):
    u=x@E; x=a*x+phi*(((u-u**3)@E.T)*dx)+s*rng.standard_normal((R,N))
    if n>=nb and (n-nb)%10==0:
        A+=(x@em)**2; B+=(x**2).sum(1); c+=1
A/=c; B/=c
print(dt,seed,"mid %.4f se %.4f  L2 %.4f se %.4f"%(A.mean(),A.std(ddof=1)/R**.5,B.mean(),B.std(ddof=1)/R**.5),flush=True)
