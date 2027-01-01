
import sympy as sp, numpy as np, itertools
from fractions import Fraction as Fr
import mpmath as mp
from scipy import integrate, stats, optimize
def ok(name, expr):
    e = sp.simplify(expr); print(("OK  " if e == 0 else "NG  ") + name, "" if e == 0 else e)
t,c,mu,sg,y,k,x,th,r,A=sp.symbols('t c mu sigma y kappa x theta r A',positive=True)
Phi=lambda q:(1+sp.erf(q/sp.sqrt(2)))/2
phi=lambda q:sp.exp(-q**2/2)/sp.sqrt(2*sp.pi)
# IG
f=c/sp.sqrt(2*sp.pi*sg**2*t**3)*sp.exp(-(c-mu*t)**2/(2*sg**2*t))
S=Phi((c-mu*t)/(sg*sp.sqrt(t)))-sp.exp(2*mu*c/sg**2)*Phi((-c-mu*t)/(sg*sp.sqrt(t)))
ok("9.1 S'=-f",sp.simplify(sp.expand((sp.diff(S,t)+f)*sp.exp((c-mu*t)**2/(2*sg**2*t)))))
f0=f.subs(mu,0); ok("9.1 Girsanov step", sp.simplify(f/(f0*sp.exp(mu*c/sg**2-mu**2*t/(2*sg**2)))-1))
ok("9.1 mu<0 flip", sp.expand(-(c-mu*t)**2/(2*sg**2*t)-2*mu*c/sg**2+(c+mu*t)**2/(2*sg**2*t)))
p=1/(sg*sp.sqrt(t))*(phi((y-c+mu*t)/(sg*sp.sqrt(t)))-sp.exp(2*mu*c/sg**2)*phi((y+c+mu*t)/(sg*sp.sqrt(t))))
ok("9.2 image BC", sp.simplify(sp.expand(p.subs(y,0)*sp.exp((mu*t-c)**2/(2*sg**2*t)),power_exp=True)))
E0=sp.exp((y-c+mu*t)**2/(2*sg**2*t))
res=(sp.diff(p,t)-mu*sp.diff(p,y)-sg**2/2*sp.diff(p,y,2))
ok("9.2 image FP", sp.simplify(sp.expand(res*E0)))
ok("9.2 flux=f", sp.simplify((sg**2/2*sp.diff(p,y).subs(y,0)/f).subs({}))-1)
psi=(mu/sg**2)**2*y*sp.exp(-mu*y/sg**2)
ok("QSD ode",sp.simplify((sg**2/2*sp.diff(psi,y,2)+mu*sp.diff(psi,y)+mu**2/(2*sg**2)*psi)/psi)); ok("QSD norm",sp.integrate(psi,(y,0,sp.oo))-1); ok("QSD flux",sg**2/2*sp.diff(psi,y).subs(y,0)-mu**2/(2*sg**2))
# OU hitting
rho=sg**2*(sp.exp(2*k*t)-1)/(2*k); F=2*(1-Phi(x/sp.sqrt(rho)))
ok("OU backward", sp.simplify((sp.diff(F,t)+k*x*sp.diff(F,x)-sg**2/2*sp.diff(F,x,2))*sp.exp(x**2/(2*rho))))
ps=y*sp.exp(-k*y**2/sg**2); ok("OU QSD", sp.simplify((sp.diff(k*y*ps,y)+sg**2/2*sp.diff(ps,y,2)+k*ps)/ps))
# CIR
et,m=sp.symbols('eta m',positive=True); g=sp.sqrt(k**2+2*et**2)
den=(g+k)*(sp.exp(g*t)-1)+2*g; B=2*(sp.exp(g*t)-1)/den; C=-(2*k*m/et**2)*(sp.log(2*g)+(k+g)*t/2-sp.log(den))
r1=sp.diff(B,t)-(1-k*B-et**2/2*B**2); r2=sp.diff(C,t)-k*m*B
print("CIR residuals",[ (abs(sp.N(r1.subs(d),30))<1e-25, abs(sp.N(r2.subs(d),30))<1e-25) for d in ({k:sp.Rational(7,10),et:sp.Rational(13,10),t:sp.Rational(9,10),m:2},{k:2,et:sp.Rational(1,2),t:3,m:sp.Rational(1,3)})],"C(0)",sp.simplify(C.subs(t,0)))
ok("CIR B(inf)", sp.simplify(k*m*2/(g+k)-2*k*m/(g+k)))
# frailty
L=(1+th*A)**(-1/th); mm=-sp.diff(L,A)/L; ok("gamma frailty m",mm-1/(1+th*A))
HR=r*mm.subs(A,r*A)/mm; ok("HR",HR-r*(1+th*A)/(1+th*r*A)); print("HR limit",sp.limit(HR,A,sp.oo),"dHR/dA*(..)",sp.factor(sp.diff(HR,A)))
Lp=sp.exp(-(1-sp.exp(-A))); mp_=sp.simplify(-sp.diff(Lp,A)/Lp); print("Poisson frailty: m=",mp_,"HR=",sp.simplify(r*mp_.subs(A,r*A)/mp_)," crosses 1")
# two-point frailty (binary X): can HR cross 1 for unadjusted?
def hr2(A_,w,p_,r_):
    m_=lambda a:((1-p_)*np.exp(-a)+p_*w*np.exp(-w*a))/((1-p_)*np.exp(-a)+p_*np.exp(-w*a)); return r_*m_(r_*A_)/m_(A_)
AA=np.linspace(.001,3,3000);print("binary X, gamma=log w: min HR(t) for r=1.5",{w:float(hr2(AA,w,.5,1.5).min()) for w in (3,10,20,100)})
# lognormal
nd,wt=np.polynomial.hermite_e.hermegauss(120);wt=wt/wt.sum()
def ml(a,s_):W=np.exp(s_*nd);e=wt*np.exp(-W*a);return (W*e).sum()/e.sum()
print("lognormal X~N(0,1): min HR r=2",min(2*ml(2*a,1.)/ml(a,1.) for a in np.linspace(.001,20,400)))
# competing risk
s=sp.symbols('s',positive=True);print("F1(1)",float((1-sp.exp(-2))/2),float(1-sp.exp(-1)),2*float(1-sp.exp(-1)))
a1,a2=sp.symbols('a1 a2',positive=True);F1=a1/(a1+a2)*(1-sp.exp(-(a1+a2)*t)); ok("FG hazard",sp.diff(F1,t)/(1-F1)-a1*sp.exp(-(a1+a2)*t)/(1-F1))
# prop1.3 Weibull
al=2*t; # A=t^2
u=sp.symbols('u',positive=True)
lhs=sp.integrate((u**2-x**2)*2*u*sp.exp(-u**2),(u,x,t))+(t**2-x**2)*sp.exp(-t**2); ok("Prop1.3 Weibull",lhs-(sp.exp(-x**2)-sp.exp(-t**2)))
# HW algebra
V=sp.symbols('V',positive=True); K=V/(1+V); ok("HW K/(1-K)=V",K/(1-K)-V); ok("HW 1-K",1-K-1/(1+V))
# IG hazard
def fS(tt,c_,m_):
    q=mp.sqrt(tt); return c_/mp.sqrt(2*mp.pi*tt**3)*mp.exp(-(c_-m_*tt)**2/(2*tt)), mp.ncdf((c_-m_*tt)/q)-mp.exp(2*m_*c_)*mp.ncdf((-c_-m_*tt)/q)
mp.mp.dps=60
h=lambda tt,c_=2,m_=1:(lambda a_:a_[0]/a_[1])(fS(mp.mpf(tt),mp.mpf(c_),mp.mpf(m_)))
print("h(30),h(60)",float(h(30)),float(h(60)));tt=np.linspace(.5,5,451);hh=[float(h(q)) for q in tt];print("max",max(hh),tt[int(np.argmax(hh))])
print("t^2*(h-mu2/2-3/2t):",[float(q**2*(h(q)-mp.mpf(1)/2-mp.mpf(3)/(2*q))) for q in (100,400,1600)])
mp.mp.dps=40
for c_,m_ in ((.2,1),(.5,.3),(1,3),(5,1),(3,.2)):
    g_=np.logspace(-3,3,1200);hh=np.array([float(h(q,c_,m_)) for q in g_]);d=np.sign(np.diff(hh));d=d[np.abs(np.diff(hh))>1e-13*hh.max()];print("sign changes h'",c_,m_,int((d[1:]!=d[:-1]).sum()),"h(1000)",hh[-1],"lim",m_**2/2)
# OU hazard
for kp in (.9,):
    Sou=lambda q:2*mp.ncdf(1/mp.sqrt((mp.exp(2*kp*q)-1)/(2*kp)))-1;print("OU hazard t=5",float(-mp.diff(lambda q:mp.log(Sou(q)),5)))
# discrete enumeration 2.2
haz=[Fr(1,10),Fr(3,10),Fr(2,10),Fr(5,10),Fr(4,10)]
EM2=EQ=EL=EB=Fr(0);surv=Fr(1)
paths=[]
for j in range(6):
    pr=surv*(haz[j] if j<5 else 1);
    Lam=sum(haz[:j+1] if j<5 else haz);q=sum(h_*(1-h_) for h_ in (haz[:j+1] if j<5 else haz));M=(1 if j<5 else 0)-Lam
    dl=haz[:j+1] if j<5 else haz
    br=(1 if j<5 else 0)-2*(haz[j] if j<5 else 0)+sum(h_**2 for h_ in dl)
    EM2+=pr*M*M;EQ+=pr*q;EL+=pr*Lam;EB+=pr*br;surv*=1-(haz[j] if j<5 else 0)
print("discrete E[M^2],E<M>,E[Lambda],E[[M]]",float(EM2),float(EQ),float(EL),float(EB))
# sec 2.2 remark direction
Y_,d_=20,4;print("d(Y-d)/Y^3, d/Y^2, d/(Y(Y-d))",d_*(Y_-d_)/Y_**3,d_/Y_**2,d_/(Y_*(Y_-d_)))
# Cox: rank enumeration, marginal=rank likelihood, info eq
Z=np.array([-1.2,.3,.8,1.9,-.4]);b0=.7;n=5;eU=eU2=eI=tot=0
for perm in itertools.permutations(range(n)):
    pr=1;U=I=0;R=list(range(n))
    for i in perm:
        w=np.exp(b0*Z[R]);pi=w/w.sum();E=(pi*Z[R]).sum();pr*=np.exp(b0*Z[i])/w.sum();U+=Z[i]-E;I+=(pi*Z[R]**2).sum()-E**2;R.remove(i)
    tot+=pr;eU+=pr*U;eU2+=pr*U*U;eI+=pr*I
print("Cox enum",tot,eU,eU2,eI)
# profile
rng=np.random.default_rng(1);T=rng.exponential(size=20)*np.exp(-.7*rng.normal(size=20));Z=rng.normal(size=20);o=np.argsort(T);Z=Z[o]
rs=np.array([np.exp(.4*Z[i:]).sum() for i in range(20)]);lp=(.4*Z-np.log(rs)).sum()
fn=lambda la:-( (la+.4*Z).sum()-(np.exp(la)*rs).sum());sol=optimize.minimize(fn,np.zeros(20)-2,method='BFGS',options={'gtol':1e-10});print("profile max",-sol.fun,"pl-D",lp-20)
# ties: exact marginal vs Efron vs Breslow vs naive
Z=np.array([.5,-.3,1.1,0,.2,-1,.7,.9]);D=[0,2,4];w=np.exp(.6*Z)
num=np.prod(w[D]);W=w.sum();ex=np.mean([num/np.prod([W-sum(w[list(q[:j])]) for j in range(3)]) for q in itertools.permutations(D)])
ef=num/np.prod([W-j/3*w[D].sum() for j in range(3)]);brs=num/W**3;print("tie exact-avg,Efron,Breslow",ex,ef,brs)
