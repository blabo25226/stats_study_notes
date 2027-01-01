import numpy as np
rng=np.random.default_rng(700702)
B=lambda z:np.where(abs(z)<1e-12,1,z/np.expm1(np.where(abs(z)<1e-12,1,z)))
# explicit SG, D=1: spectral radius at dt=h^2/a (a=2D) vs dt=h^2/(D max(B+B))
n=40;x=np.linspace(-2,2,n);h=x[1]-x[0]
for amp in(1,30,200):
    Ph=amp*(x**4/4-x**2/2);d=np.diff(Ph);A=np.zeros((n,n))
    for i in range(n-1):
        r=B(d[i]);l=B(-d[i]);A[i,i]-=r;A[i,i+1]+=l;A[i+1,i]+=r;A[i+1,i+1]-=l
    A/=h*h;c=1/abs(np.diag(A)).max()
    for nm,dt in(("h^2/a",h*h/2),("1/max diag",c)):
        G=np.eye(n)+dt*A;print("amp",amp,"max|dPhi|%.1f"%abs(d).max(),nm,"dt/h^2=%.3f"%(dt/h**2),"rho",abs(np.linalg.eigvals(G)).max().round(4),"min entry",G.min().round(3),"col sum err",abs(G.sum(0)-1).max())
# non-commutative noise: X2=int W1 dW2, omit Levy area -> order 1/2 ; "Milstein w/o area": + dW1 dW2/2
M=4000;L=11;hf=2.**-L;d=rng.normal(0,np.sqrt(hf),(2,M,2**L));W1=np.cumsum(d[0],1)-d[0];ex=(W1*d[1]).sum(1);e1=[];e2=[];hs=[]
for l in range(2,8):
    D=d.reshape(2,M,2**l,-1).sum(3);w=np.cumsum(D[0],1)-D[0];hs.append(2.**-l)
    e1.append(np.sqrt((((w*D[1]).sum(1)-ex)**2).mean()));e2.append(np.sqrt((((w*D[1]+D[0]*D[1]/2).sum(1)-ex)**2).mean()))
print("noncommutative: EM order",np.polyfit(np.log(hs),np.log(e1),1)[0],"with dW1dW2/2 but no Levy area",np.polyfit(np.log(hs),np.log(e2),1)[0])
# reflecting BC, b=0, constant anisotropic a: J.n vs d_n p
a=np.array([[1,.5],[.5,1]]);g=np.array([0,1.]);nn=np.array([1,0.]);print("b=0, a const anisotropic: d_n p=",g@nn," J.n=",-.5*(a@g)@nn)
# time reversal: BM from x0=N(0,.2): reversed drift = d log p ; check joint cov via regression E[X_{T-h}-X_T | X_T]/h
T=1.;h=1e-3;X0=rng.normal(0,np.sqrt(.2),2000000);X1=X0+rng.normal(0,np.sqrt(T-h),X0.size);X2=X1+rng.normal(0,np.sqrt(h),X0.size)
print("time reversal slope",((X1-X2)*X2).mean()/(X2**2).mean()/h,"theory",-1/1.2,"SE~",1/np.sqrt(h*X0.size*1.2))
# Girsanov weights: P(W>4)
W=rng.normal(size=200000)+4;w=(W>4)*np.exp(-4*W+8);print("IS P(W>4)",w.mean(),w.std()/np.sqrt(w.size),3.1671e-5)
