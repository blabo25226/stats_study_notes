
import sympy as sp
def ok(name, expr):
    e = sp.simplify(expr)
    print(("OK  " if e == 0 else "NG  ") + name, "" if e == 0 else e)
z,t,d,k,s = sp.symbols('z t delta k s', positive=True)
# Thm 2.1
G0 = lambda x: x**3*sp.Rational(1,2)+sp.Rational(1,2)*x
G = G0(1+(z-1)*sp.exp(-d*t))*sp.exp(k/d*(z-1)*(1-sp.exp(-d*t)))
ok("Thm2.1 PDE", sp.diff(G,t)+d*(z-1)*sp.diff(G,z)-k*(z-1)*G)
# Cor 2.2 k(t)=k(1+sin t)
u=sp.symbols('u',positive=True)
lam=sp.integrate(k*(1+sp.sin(u))*sp.exp(-d*(t-u)),(u,0,t))
G=G0(1+(z-1)*sp.exp(-d*t))*sp.exp((z-1)*lam)
ok("Cor2.2 PDE", sp.simplify((sp.diff(G,t)+d*(z-1)*sp.diff(G,z)-k*(1+sp.sin(t))*(z-1)*G)/G))
# Thm 2.3 ODE : series check
a,b,r=sp.symbols('a b rho',positive=True); c=a+b
N=7
def GG(x): return sum(sp.rf(a,j)/sp.rf(c,j)*(r*x)**j/sp.factorial(j) for j in range(N+2))
ex=sp.expand(s*sp.diff(GG(s),s,2)+(c-r*s)*sp.diff(GG(s),s)-a*r*GG(s))
ok("Thm2.3 Kummer coefficients", sum(sp.simplify(ex.coeff(s,j))**2 for j in range(N)))
# G0,G1 system
Gs=GG(s); G1=sp.diff(Gs,s)/r; G00=Gs-G1
e1=sp.expand(s*sp.diff(G00,s)+a*G00-b*G1); e2=sp.expand(s*sp.diff(G1,s)-a*G00+b*G1-r*s*G1)
ok("Thm2.3 (G0,G1) system", sum(sp.simplify(e1.coeff(s,j))**2+sp.simplify(e2.coeff(s,j))**2 for j in range(N-1)))
# Phi density
p=sp.symbols('p',positive=True)
f=p**(a-1)*(1-p)**(b-1); f1=p*f; f0=(1-p)*f
ok("Phi stationarity 1", sp.simplify((-sp.diff((1-p)*f1,p)-b*f1+a*f0)/f))
ok("Phi stationarity 2", sp.simplify((sp.diff(p*f0,p)+b*f1-a*f0)/f))
# Fano: Lyapunov route
kon,koff,ks=sp.symbols('kon koff ks',positive=True)
g=kon/(kon+koff)
A=sp.Matrix([[-(kon+koff),0],[ks,-d]]); B=sp.diag(2*kon*koff/(kon+koff),2*ks*g)
S11=g*(1-g); S12=ks*S11/(kon+koff+d); S22=ks/d*(S12+g); S=sp.Matrix([[S11,S12],[S12,S22]])
ok("Ex3.3 Lyapunov", sum(sp.simplify(x)**2 for x in A*S+S*A.T+B))
F=1+ks*koff/((kon+koff)*(kon+koff+d)); mean=ks/d*g
ok("Fano Lyapunov = Cor2.4", S22/mean-F)
on,off,rho=kon/d,koff/d,ks/d
ok("CV2 formula", S22/mean**2-(1/mean+off/(on*(on+off+1))))
fac2=rho**2*sp.rf(on,2)/sp.rf(on+off,2)
ok("Factorial moment 2", fac2-(S22+mean**2-mean))
# Prop 2.7
km,dm,kp,dp=sp.symbols('km dm kp dp',positive=True)
m=km/dm; pp=km*kp/dm/dp
A=sp.Matrix([[-dm,0],[kp,-dp]]);B=sp.diag(2*km,2*kp*m)
S=sp.Matrix([[m,kp*m/(dm+dp)],[kp*m/(dm+dp),pp*(1+kp/(dm+dp))]])
ok("Prop2.7 Lyapunov", sum(sp.simplify(x)**2 for x in A*S+S*A.T+B))
ok("Prop2.7 CV2", S[1,1]/pp**2-(1/pp+dp/(m*(dm+dp))))
# Thm 2.8: psi'=a c psi/x  with J=0 differentiated
x,bb,K,nH,eps,aa=sp.symbols('x bbar K nH epsilon a_',positive=True)
for nm,cc,pd in [("none",sp.Integer(1),x**(aa-1)*sp.exp(-x/bb)),
  ("neg",K**nH/(K**nH+x**nH)+eps, x**(aa*(1+eps)-1)*sp.exp(-x/bb)*(1+(x/K)**nH)**(-aa/nH)),
  ("pos",eps+x**nH/(K**nH+x**nH), x**(aa*eps-1)*sp.exp(-x/bb)*(1+(x/K)**nH)**(aa/nH))]:
    psi=x*pd*sp.exp(x/bb)
    ok("Thm2.8 "+nm, sp.simplify(sp.diff(sp.log(psi),x)-aa*cc/x))
# Prop 2.9 with arbitrary c(m)
cs=sp.symbols('c0:7',positive=True);q=sp.symbols('q',positive=True)
pn=[q**n/sp.factorial(n)*sp.prod([m_+aa*cs[m_] for m_ in range(n)]) for n in range(7)]
ok("Prop2.9 cut balance", sum(sp.simplify(n*pn[n]-aa*sum(cs[j]*pn[j]*q**(n-j) for j in range(n)))**2 for n in range(1,7)))
# Prop 3.4
v=sp.symbols('v',real=True)
print("2tanh(u/2) series:", sp.series(2*sp.tanh(v/2),v,0,6))
print("S_CME k->0:", sp.integrate(sp.log(x/k),(x,k,0)), " S_FP:", sp.simplify(sp.integrate(2*(x-k)/(x+k),(x,k,0))/k), float(4*sp.log(2)-2))
la,mu,ze=sp.symbols('lambda mu zeta',positive=True)
ok("H root CME", (la*(sp.exp(sp.log(mu/la))-1)+mu*(sp.exp(-sp.log(mu/la))-1)))
zz=2*(mu-la)/(mu+la); ok("H root FP", zz*(la-mu)+zz**2*(la+mu)/2)
# 4.2,4.3
En,V=sp.symbols('En V',positive=True)
ok("Prop4.2", (En/4+V/4)/(En/2)-(1+V/En)/2)
cc=sp.log(2)
Eu=sp.integrate(u*2*cc*sp.exp(-cc*u),(u,0,1)); Eu2=sp.integrate(u**2*2*cc*sp.exp(-cc*u),(u,0,1))
ok("Ex4.3 E[u]", Eu-(1/cc-1)); ok("Ex4.3 Var", Eu2-Eu**2-(1/cc**2-2))
print("Ex4.3 coefs", float(1/cc), float(1/cc-2*cc))
# 5.1
n=sp.symbols('n',positive=True)
us=(n-1)**(-1/n)
print("alpha_c check n=2,3,4,1.5:", [float((us*(1+us**n)-n*(n-1)**(-(n+1)/n)).subs(n,vv)) for vv in (2,3,4,1.5)])
al,U_,V_=sp.symbols('alpha U V',positive=True)
J12=sp.diff(al/(1+V_**2),V_)
uu=(al+sp.sqrt(al**2-4))/2; vv=1/uu
prod=(-2*al*vv/(1+vv**2)**2)*(-2*al*uu/(1+uu**2)**2)
print("Prop5.1-5 product - 4/alpha^2:", [float(sp.N((prod-4/al**2).subs(al,w))) for w in (2.5,3,7)])
# 6.2 general 2D
X,Y=sp.symbols('X Y')
P=sp.Function('P')(X,Y); a11,a12,a22,b1,b2=[sp.Function(n_)(X,Y) for n_ in ('a11','a12','a22','b1','b2')]
Um=-sp.log(P); va=[X,Y]; am=[[a11,a12],[a12,a22]]; bv=[b1,b2]
for i in range(2):
    Ji=bv[i]*P-sp.Rational(1,2)*sum(sp.diff(am[i][j]*P,va[j]) for j in range(2))
    rhs=-sp.Rational(1,2)*sum(am[i][j]*sp.diff(Um,va[j]) for j in range(2))+sp.Rational(1,2)*sum(sp.diff(am[i][j],va[j]) for j in range(2))+Ji/P
    ok("Prop6.2 comp %d"%i, rhs-bv[i])
# HJ 1D leading order
e=sp.symbols('e',positive=True); Vq=sp.Function('Vq')(X); bf=sp.Function('bf')(X); a0=sp.Function('a0')(X)
pe=sp.exp(-Vq/e); fp=-sp.diff(bf*pe,X)+sp.Rational(1,2)*e*sp.diff(a0*pe,X,2)
lead=sp.limit(sp.expand(sp.simplify(fp/pe)*e),e,0)
ok("HJ leading", lead-(bf*sp.diff(Vq,X)+a0*sp.diff(Vq,X)**2/2))
# 6.4
ag,yb=sp.symbols('ag y')
lp=ag*yb-sp.exp(yb)/bb; ok("Ex6.4 peak at x=a b", sp.diff(lp,yb).subs(yb,sp.log(ag*bb)))
# 6.5
D,w=sp.symbols('D omega',positive=True); Jm=sp.Matrix([[0,-1],[1,0]]); A=-sp.eye(2)+w*Jm
ok("Ex6.5", sum(q_**2 for q_ in A*D+(A*D).T+2*D*sp.eye(2)))
xv=sp.Matrix([X,Y]); ps=sp.exp(-(X**2+Y**2)/(2*D)); J=(A*xv)*ps-D*sp.Matrix([sp.diff(ps,X),sp.diff(ps,Y)])
ok("Ex6.5 flux", sum(sp.simplify(q_)**2 for q_ in (J-w*Jm*xv*ps)))
# 6.8
sg=s*x*(1-x); f=sp.Rational(1,2)-x
ps=1/(x*(1-x))*sp.exp(-1/(s**2*x*(1-x)))
bI=f+sg*sp.diff(sg,x)/2
ok("Ex6.8 Stratonovich zero flux", sp.simplify((bI*ps-sp.diff(sg**2*ps,x)/2)/ps))
ok("Ex6.8 Ito extremum cond", f-sp.diff(sg**2,x)/2-(sp.Rational(1,2)-x)*(1-2*s**2*x*(1-x)))
# 8.2
R=sp.symbols('R',positive=True)
r1,r2,r3=[R*(a+j-1)/(a+b+j-1) for j in (1,2,3)]
DD=r1-2*r2+r3; EE=r1*r2-2*r1*r3+r2*r3
ok("8.2 rho", -EE/DD-R); ok("8.2 kon", 2*r1*(r3-r2)/EE-a); ok("8.2 koff", 2*(r2-r1)*(r1-r3)*(r3-r2)/(EE*DD)-b)
ok("8.2 denom", DD+2*R*b/(c*(c+1)*(c+2))); ok("8.2 denom2", EE+R*DD)
# 8.3
th,De=sp.symbols('theta Delta',positive=True)
vz=2*sp.integrate((De-u)*s**2/(2*th)*sp.exp(-th*u),(u,0,De)); ok("Prop8.3", vz-s**2/th**3*(th*De-1+sp.exp(-th*De)))
print("small-Delta Var(Z|xi0) for integrated BM: s^2 D^3/3 ->", sp.integrate((De-u)**2*s**2,(u,0,De)))
cz=sp.integrate(sp.integrate(s**2/(2*th)*sp.exp(-th*(v-u)),(u,0,De)),(v,De,2*De))
corr=sp.simplify(cz/vz); ok("adjacent corr", corr-(1-sp.exp(-th*De))**2/(2*(th*De-1+sp.exp(-th*De))))
print("corr - exp(-x):", [float((corr-sp.exp(-th*De)).subs({th:1,De:q_})) for q_ in (0.1,1,5,20)])
ok("7.1/7.2 mean at rate 2g", (k/(2*n*sp.Rational(1,2)))-k/n)
