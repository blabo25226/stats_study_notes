"""E9: B1 (math biology) symbolic / algebraic checks, written independently."""
import sympy as sp, numpy as np
from scipy import integrate, optimize
def ok(name, val): print(("OK  " if val else "NG  ") + name)
Z = lambda e: sp.simplify(e) == 0
x, y, t, z = sp.symbols('x y t z', positive=True)
al, be, ga, de, ep, r, K, tau, D, a, k = sp.symbols('alpha beta gamma delta epsilon r K tau D a k', positive=True)

# LV + density effect
H = de*x-ga*sp.log(x)+be*y-al*sp.log(y)
f, g = x*(al-be*y), y*(-ga+de*x)
ok('LV conserved', Z(sp.diff(H,x)*f+sp.diff(H,y)*g))
xs = ga/de; ys = (al-ep*xs)/be
V = de*(x-xs*sp.log(x))+be*(y-ys*sp.log(y))
ok('LV eps Lyapunov', Z(sp.diff(V,x)*(f-ep*x**2)+sp.diff(V,y)*g + de*ep*(x-xs)**2))
# competition: stability of coexistence
r1,r2,K1,K2,a12,a21,N1,N2 = sp.symbols('r1 r2 K1 K2 a12 a21 N1 N2', positive=True)
F = sp.Matrix([r1*N1*(1-(N1+a12*N2)/K1), r2*N2*(1-(N2+a21*N1)/K2)])
s = sp.solve([1-(N1+a12*N2)/K1, 1-(N2+a21*N1)/K2],[N1,N2],dict=True)[0]
rng=np.random.default_rng(1); bad=0; tested=0
Jf=sp.lambdify((r1,r2,K1,K2,a12,a21), F.jacobian([N1,N2]).subs(s)); Sf=sp.lambdify((K1,K2,a12,a21),[s[N1],s[N2]])
for _ in range(4000):
    p=rng.uniform(.2,3,6); n=Sf(*p[2:])
    if min(n)<=0: continue
    tested+=1
    st=np.linalg.eigvals(np.array(Jf(*p),float)).real.max()<0
    bad+= st!=(p[4]<p[2]/p[3] and p[5]<p[3]/p[2])
ok(f'competition stability iff ({tested} cases)', bad==0)
# Segel-Slemrod tQSSA root: C^2-(E0+KM+S)C+E0 S=0
E0,KM,Sb=sp.symbols('E0 K_M Sb',positive=True)
C=((E0+KM+Sb)-sp.sqrt((E0+KM+Sb)**2-4*E0*Sb))/2
ok('tQSSA root', Z(sp.expand((E0-C)*(Sb-C)-KM*C)))
# SIR/SEIR growth
s1,g1,rr=sp.symbols('s1 g1 rr',positive=True)
R0=(1+rr/s1)*(1+rr/g1)
ok('SEIR growth', Z(sp.Matrix([[-s1,R0*g1],[s1,-g1]]).charpoly(z).as_expr().subs(z,rr)))
# SIS exponents
R=sp.symbols('R',positive=True)
Sc=sp.log(R)-1+1/R; Sl=2/R*((R-1)-2*sp.log((R+1)/2))
for v in (1.5,2,10):
    n1=integrate.quad(lambda q:np.log(v*(1-q)),0,1-1/v)[0]; n2=integrate.quad(lambda q:2*(v*(1-q)-1)/(v*(1-q)+1),0,1-1/v)[0]
    print('  SIS R0',v,n1,float(Sc.subs(R,v)),n2,float(Sl.subs(R,v)),'100*diff',100*(n1-n2))
print('  series', sp.series(Sc.subs(R,1+t),t,0,5), '|', sp.series(Sl.subs(R,1+t),t,0,5))
# bistable wave
kap=sp.sqrt(r/(2*D)); U=1/(1+sp.exp(kap*z)); c=sp.sqrt(r*D/2)*(1-2*a)
ok('bistable wave', Z(sp.simplify(D*sp.diff(U,z,2)+c*sp.diff(U,z)+r*U*(1-U)*(U-a))))
# morphogen, growth domain
A=6*D/k; ok('nonlinear morphogen', Z(D*sp.diff(A/x**2,x,2)-k*(A/x**2)**2))
J=sp.symbols('J',positive=True); cc=J/sp.sqrt(D*k)*sp.exp(-x*sp.sqrt(k/D))
ok('linear morphogen', Z(D*sp.diff(cc,x,2)-k*cc) and Z(-D*sp.diff(cc,x).subs(x,0)-J))
L=sp.Function('L')(t); xi=sp.symbols('xi',positive=True); u=sp.Function('u')
# conservation on growing domain: d/dt (u L) = D/L u'' + L f  => u_t = D/L^2 u'' - L'/L u + f : via test u(x,t)=phi, flow v=x L'/L
w=sp.Function('w')(x,t); v=x*sp.diff(L,t)/L
adv=sp.expand(sp.diff(w*v,x)-v*sp.diff(w,x)); ok('dilution term', Z(adv-sp.diff(L,t)/L*w))
# Gompertz, vB
N0=sp.symbols('N0',positive=True); G=K*sp.exp(sp.log(N0/K)*sp.exp(-al*t)); ok('Gompertz', Z(sp.simplify(sp.diff(G,t)-al*G*sp.expand_log(sp.log(K/G),force=True))))
b,V0=sp.symbols('b V0',positive=True); w0=a/b+(V0**sp.Rational(1,3)-a/b)*sp.exp(-b*t/3); ok('vonBertalanffy', Z(sp.diff(w0**3,t)-a*w0**2+b*w0**3))
# flip-flop
ka,ke,Vf=sp.symbols('ka ke Vf',positive=True); Cf=lambda ka,ke,Vf: ka/(Vf*(ka-ke))*(sp.exp(-ke*t)-sp.exp(-ka*t))
ok('flip-flop', Z(Cf(ka,ke,Vf)-Cf(ke,ka,Vf*ke/ka)))
# Moran
r_,N=1.3,7; P=np.zeros((N+1,N+1)); P[0,0]=P[N,N]=1
for i in range(1,N):
    up=r_*i/(r_*i+N-i)*(N-i)/N; dn=(N-i)/(r_*i+N-i)*i/N; P[i,i+1]=up;P[i,i-1]=dn;P[i,i]=1-up-dn
rho=np.linalg.solve(np.eye(N-1)-P[1:N,1:N],P[1:N,N])[0]; ok('Moran', abs(rho-(1-1/r_)/(1-1/r_**N))<1e-12)
# decomposition b=-a grad phi/2+eps/2 div a+J/p : 2D generic
X,Y=sp.symbols('X Y',real=True); e=ep
phi=X**4/4+X*Y+Y**2; am=sp.Matrix([[1+X**2,X*Y/3],[X*Y/3,2+Y**2]]); p=sp.exp(-phi/e)
bv=sp.Matrix([sp.sin(X)+Y,X*Y**2]); q=[X,Y]
diva=sp.Matrix([sum(sp.diff(am[i,j],q[j]) for j in range(2)) for i in range(2)])
Jv=sp.Matrix([bv[i]*p-e/2*sum(sp.diff(am[i,j]*p,q[j]) for j in range(2)) for i in range(2)])
gp=sp.Matrix([sp.diff(phi,s_) for s_ in q]); ok('decomposition', all(Z(q_) for q_ in (bv-(-am*gp/2+e/2*diva+Jv/p))))
# HJ orthogonality
l1,l2=sp.symbols('l1 l2'); dV=sp.Matrix(sp.symbols('v1 v2')); lv=sp.Matrix([l1,l2]); bb=-am*dV/2+lv
ok('HJ <=> l.gradV=0', Z((bb.T*dV)[0]+(dV.T*am*dV)[0]/2-(lv.T*dV)[0]))
# state-dep noise extremum
xs_=optimize.brentq(lambda q:(1-q)-0.64*q,0.1,2); print('  peak',xs_,'1/1.64',1/1.64)
P_=lambda q:-2*np.log(q)+ (2/0.64)*(-1/q-np.log(q)); print('  numeric peak of stationary density',optimize.minimize_scalar(lambda q:-P_(q),bounds=(.1,2),method='bounded').x)
# PDMP Beta(kon/g,koff/g): stationary joint p0,p1 with flow; y'=s-y (units g)
A1,B1=sp.symbols('A1 B1',positive=True); yy=sp.symbols('yy',positive=True)
tot=yy**(A1-1)*(1-yy)**(B1-1); p1=yy*tot; p0=(1-yy)*tot
ok('PDMP Beta', Z(sp.simplify((-sp.diff((1-yy)*p1,yy)+A1*p0-B1*p1)/tot)) and Z(sp.simplify((-sp.diff(-yy*p0,yy)-A1*p0+B1*p1)/tot)))
# Keller-Segel second moment by Gaussian blob, chi arbitrary
chi=3.1; M=5.0; sg=0.8
rhof=lambda q:M/(2*np.pi*sg**2)*np.exp(-q*q/2/sg**2); m=lambda q:M*(1-np.exp(-q*q/2/sg**2))
# d/dt int |x|^2 rho = 4M + 2 chi int rho x.grad c, grad c = -m/(2 pi r) (since -Lap c = rho)
I=4*M+2*chi*integrate.quad(lambda q:rhof(q)*q*(-m(q)/(2*np.pi*q))*2*np.pi*q,1e-9,20)[0]
print('  KS',I,4*M*(1-chi*M/(8*np.pi)))
# time averaged BM
De=sp.symbols('De',positive=True); s_,u_=sp.symbols('s u',positive=True)
# weight kernel: increment = int k dW, k=u/De on [0,De], (2De-u)/De on [De,2De]
var=2*sp.integrate((u_/De)**2,(u_,0,De)); cov=sp.integrate((1-u_/De)*(u_/De),(u_,0,De)); print('  BM avg var,corr',sp.simplify(var),sp.simplify(cov/var))
# D-opt
ok('D-opt t=1/k', sp.solve(sp.diff(t*sp.exp(-k*t),t),t)==[1/k])
# entropy production: P4 definition J^T D^-1 J/p with D=eps a/2
ok('entropy prod coefficient 2/eps', Z(1/(e/2)-2/e))
# Euler-Lotka integrability counterexample: beta=1/a on (0,1) -> diverges
print('  Euler-Lotka with beta(a)=1/a on (0,1): integral', sp.integrate(sp.exp(-xi)/xi,(xi,0,1)))
# Turing
aa,bb_=.1,.9; us=aa+bb_; vs=bb_/us**2; fu,fv,gu,gv=-1+2*us*vs,us**2,-2*us*vs,-us**2
dt_=fu*gv-fv*gu; dc=optimize.brentq(lambda d:(d*fu+gv)-2*np.sqrt(d*dt_),2,50)
gr=lambda d:max(np.linalg.eigvals(np.array([[fu-q,fv],[gu,gv-d*q]])).real.max() for q in np.linspace(.01,3,3000))
print('  Turing dc',dc,gr(dc*.99),gr(dc*1.01),'kc2',(dc*fu+gv)/(2*dc),np.sqrt(dt_/dc))
