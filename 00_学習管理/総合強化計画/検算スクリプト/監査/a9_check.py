import numpy as np
from scipy.stats import multivariate_normal as mvn, norm
from scipy.optimize import brentq, minimize

# ch07 reidai 7-2 marginal totals
a=np.array([30,60,90]);b=np.array([70,60,30]);c=np.array([10,20,20]);d=np.array([70,40,10])
print("sum a,b,c,d",a.sum(),b.sum(),c.sum(),d.sum(),"unexposed",(c+d).sum(),"N",(a+b+c+d).sum())
print("note's formula 180*130/(160*50) =",180*130/(160*50)," correct",a.sum()*d.sum()/(b.sum()*c.sum()))
N=a+b+c+d
print("MH",(a*d/N).sum()/(b*c/N).sum())

# ch02: RD const and OR const with different baselines
f=lambda p1,p0:(p1-p0,p1/p0,p1*(1-p0)/(p0*(1-p1)))
print("ch02 ex:",f(.8,.5),f(.5,.2))
# general: logit-symmetric pairs p0' = 1-p1 , p1' = 1-p0
for p1,p0 in [(.7,.6),(.9,.4)]:
    print(f(p1,p0),f(1-p0,1-p1))

# ch14
def P(x,y,r): return mvn.cdf([x,y],[0,0],[[1,r],[r,1]])
print("two looks 1.96:",1-P(1.96,1.96,np.sqrt(.5)))
def c2(c1,r,al): return brentq(lambda z: norm.cdf(c1)-P(c1,z,r)-al,0.5,4)
print("2017 c2",c2(norm.isf(.008),np.sqrt(.4),.042),"ex c2",c2(norm.isf(.00625),np.sqrt(.5),.01875))

# ch16 EM
nO,nA,nB,nAB=60,80,40,20;n=200
r,p,q=.5,.25,.25
for _ in range(2000):
    AA=nA*p/(p+2*r);BB=nB*q/(q+2*r);AO=nA-AA;BO=nB-BB
    r,p,q=(2*nO+AO+BO)/(2*n),(2*AA+AO+nAB)/(2*n),(2*BB+BO+nAB)/(2*n)
print("EM",r,p,q)

# ch18 ex1
Y=np.array([-.4,-.05,-.6,.15]);v=np.array([.04,.02,.09,.03]);w=1/v
t=(w*Y).sum()/w.sum();Q=(w*(Y-t)**2).sum();tau=(Q-3)/(w.sum()-(w**2).sum()/w.sum());ws=1/(v+tau)
print("meta",t,Q,tau,(ws*Y).sum()/ws.sum(),ws.sum()**-.5)

# ch03 sd
z=np.array([2.1,-.4,3.5,1.2,.8,4,-1.5,2.6]);print(z.mean(),z.std(ddof=1))
# ch09 RMST var
l=3/83;T=20;e=np.exp(-l*T);print((1-e)/l,2*(1-e*(1+l*T))/l**2-((1-e)/l)**2)
# ch05 PPV difference variance: gradient vs closed form
rng=np.random.default_rng(1);pi=rng.dirichlet(np.ones(8))
# order ppD,pmD,mpD,mmD, ppN,pmN,mpN,mmN
def g(x):
    A=(x[0]+x[1])/(x[0]+x[1]+x[4]+x[5]);B=(x[0]+x[2])/(x[0]+x[2]+x[4]+x[6]);return A-B
h=1e-6;gr=np.array([(g(pi+h*np.eye(8)[i])-g(pi-h*np.eye(8)[i]))/(2*h) for i in range(8)])
S=np.diag(pi)-np.outer(pi,pi)
qA=pi[0]+pi[1]+pi[4]+pi[5];qB=pi[0]+pi[2]+pi[4]+pi[6];A=(pi[0]+pi[1])/qA;B=(pi[0]+pi[2])/qB
print("PPV var",gr@S@gr,A*(1-A)/qA+B*(1-B)/qB-2*(pi[0]*(1-A)*(1-B)+pi[4]*A*B)/(qA*qB))
# ch07 exchangeability not necessary: means equal across X, variances differ
# X=1: Y0 in {0,1} wp 1/2 ; X=0: Y0 = 0.5 const ; Y1=Y0+1
print("E[Y|X=1]-E[Y|X=0] =",(0.5+1)-0.5,"ATE = 1, but Y0 not indep of X")
