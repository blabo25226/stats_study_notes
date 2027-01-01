import numpy as np, sympy as sp
from scipy.linalg import eigh_tridiagonal
from scipy.integrate import quad

print("== 1 imaginary time map ==")
x,tau,hb,m,D=sp.symbols('x tau hbar m D',positive=True)
heat=sp.exp(-x**2/(4*D*tau))
def Dfrom(t):  # exponent of free propagator i m x^2/(2 hbar t) = -x^2/(4 D tau)
    e=sp.I*m*x**2/(2*hb*t)
    return sp.simplify(-x**2/(4*tau*e))
print("it<->tau  : D =",Dfrom(-sp.I*tau))
print("it/hbar<->tau: D =",Dfrom(-sp.I*hb*tau))

print("== 2 U'=x^3 sin^2(1/x) : friction flow started at x=1/(n pi) stays; between them decreasing ==")
f=lambda y: y**3*np.sin(1/y)**2
for n in (3,30,300): print(n,f(1/(n*np.pi)))

print("== 3 capacitor sC, v=sin t^2 ==")
t=np.linspace(0,100,2000001); print(np.abs(np.gradient(np.sin(t**2),t)).max())

print("== 4 Maxwell signs for both metrics, generic smooth phi,A ==")
T,X,Y,Z,c=sp.symbols('t x y z c',positive=True)
co=[c*T,X,Y,Z]
phi=X**2*Y*T+Z**3*sp.sin(X); A=[X*Y*T**2,Y**2*Z*T,X*Z**2*T**3]
E=[-sp.diff(phi,q)-sp.diff(a,T) for q,a in zip((X,Y,Z),A)]
B=[sp.diff(A[2],Y)-sp.diff(A[1],Z),sp.diff(A[0],Z)-sp.diff(A[2],X),sp.diff(A[1],X)-sp.diff(A[0],Y)]
divE=sum(sp.diff(e,q) for e,q in zip(E,(X,Y,Z)))
curlB=[sp.diff(B[2],Y)-sp.diff(B[1],Z),sp.diff(B[0],Z)-sp.diff(B[2],X),sp.diff(B[1],X)-sp.diff(B[0],Y)]
# mu0 J^nu
muJ=[divE/c]+[curlB[i]-sp.diff(E[i],T)/c**2 for i in range(3)]
d=lambda mu,g:(sp.diff(g,T)/c if mu==0 else sp.diff(g,(X,Y,Z)[mu-1]))
Au=[phi/c]+A
for name,eta in (("(+---)",[1,-1,-1,-1]),("(-+++)",[-1,1,1,1])):
    F=[[eta[a]*d(a,Au[b])-eta[b]*d(b,Au[a]) for b in range(4)] for a in range(4)]
    r1=[sp.simplify(sum(d(a,F[a][n]) for a in range(4))-muJ[n]) for n in range(4)]
    r2=[sp.simplify(sum(d(a,F[n][a]) for a in range(4))-muJ[n]) for n in range(4)]
    inv=sp.simplify(sum(F[a][b]**2*eta[a]*eta[b] for a in range(4) for b in range(4))-2*(sum(q**2 for q in B)-sum(q**2 for q in E)/c**2))
    print(name,"d_mu F^{mu nu}=mu0J:",all(r==0 for r in r1)," d_mu F^{nu mu}=mu0J:",all(r==0 for r in r2)," F^{01}+Ex/c, F^{01}-Ex/c:",sp.simplify(F[0][1]+E[0]/c),sp.simplify(F[0][1]-E[0]/c)," inv:",inv)

print("== 5 FP spectrum, U=h(x^4-2x^2) barrier=beta dU ; D=1 ==")
def spec(b,N,L=2.2):
    U=lambda x:b*(x**4-2*x**2); dU=lambda x:b*(4*x**3-4*x); ddU=lambda x:b*(12*x**2-4)
    xg=np.linspace(-L,L,N); h=xg[1]-xg[0]
    Vs=dU(xg)**2/4-ddU(xg)/2
    lam=eigh_tridiagonal(2/h**2+Vs,-np.ones(N-1)/h**2,select='i',select_range=(0,1),eigvals_only=True)
    # A^T A : A=e^{-U/2} d e^{U/2}, reflecting
    xm=(xg[1:]+xg[:-1])/2
    up=np.exp((U(xg[1:])-U(xm))/2)/h; dn=np.exp((U(xg[:-1])-U(xm))/2)/h
    dg=np.zeros(N); dg[1:]+=up**2; dg[:-1]+=dn**2
    l2=eigh_tridiagonal(dg,-up*dn,select='i',select_range=(0,1),eigvals_only=True)
    k=np.sqrt(8*b*4*b)/(2*np.pi)*np.exp(-b)
    return lam,l2,2*k
for b in (3,5,8,10):
    for N in (1000,4000):
        a,l2,kk=spec(b,N)
        print(f"b={b} N={N} naive l0={a[0]:.2e} l1/2k={a[1]/kk:.3f} (l1-l0)/2k={(a[1]-a[0])/kk:.3f} | AtA l0={l2[0]:.1e} l1/2k={l2[1]/kk:.3f}")

print("== 6 GR potential per unit mass ==")
r,G,M,L=sp.symbols('r G M L',positive=True)
print(sp.expand(c**2/2*((1-2*G*M/(c**2*r))*(1+L**2/(c**2*r**2))-1)))
