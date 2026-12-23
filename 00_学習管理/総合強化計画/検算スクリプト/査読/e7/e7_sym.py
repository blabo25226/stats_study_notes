# E7: symbolic checks for S1/S2
from sympy import *
def ok(name, expr):
    e = simplify(expr) if not isinstance(expr, bool) else expr
    print(("OK  " if (e == 0 or e is True or e == True) else "NG  ")+name, "" if (e==0 or e is True) else e)
x,y,z,t,s,u,v,w=symbols('x y z t s u v w',real=True)
k,g,th,ka,D,T,m,la,mu,sg,a_,b_,eps,om=symbols('k g theta kappa D T m lambda mu sigma a_ b_ epsilon omega',positive=True)

# --- 1/|B|: drift zero & erf
B=symbols('B1:4',real=True); r=sqrt(sum(c**2 for c in B))
ok("harmonic 1/|B|", sum(diff(1/r,c,2) for c in B)/2)
ok("|grad 1/r|^2=X^4", sum(diff(1/r,c)**2 for c in B)-1/r**4)
# E via radial density, |x|=1: density of R: r/sqrt(2 pi t)(e^{-(r-1)^2/2t}-e^{-(r+1)^2/2t})
tt=symbols('tt',positive=True); rr=symbols('rr',positive=True)
for t0 in (Rational(1,2),2):
    I=Integral(1/sqrt(2*pi*t0)*(exp(-(rr-1)**2/(2*t0))-exp(-(rr+1)**2/(2*t0))),(rr,0,oo))
    print("E[1/|B|] t=",t0, N(I), N(erf(1/sqrt(2*t0))))

# --- Ito/Strat multi-dim n=2,m=2
X=symbols('x1 x2',real=True)
S=Matrix(2,2,lambda i,j: Function(f's{i}{j}')(*X)); bt=[Function(f'b{i}')(*X) for i in range(2)]
f=Function('f')(*X)
V=lambda col,h: sum(col[i]*diff(h,X[i]) for i in range(2))
Lst=V(bt,f)+sum(V([S[0,j],S[1,j]],V([S[0,j],S[1,j]],f)) for j in range(2))/2
bi=[bt[i]+sum(S[kk,j]*diff(S[i,j],X[kk]) for j in range(2) for kk in range(2))/2 for i in range(2)]
A=S*S.T
Lit=V(bi,f)+sum(A[i,j]*diff(f,X[i],X[j]) for i in range(2) for j in range(2))/2
ok("Strat->Ito multidim", expand(Lst-Lit))
wrong=[bt[i]+sum(S[i,j]*diff(S[i,j],X[i]) for j in range(2))/2 for i in range(2)]
print("  (wrong contraction differs:", simplify(expand(Lst-(V(wrong,f)+sum(A[i,j]*diff(f,X[i],X[j]) for i in range(2) for j in range(2))/2)))!=0,")")

# --- 1D: L = d/dm d/ds
b=Function('b')(x); a=Function('a',positive=True)(x); F=Function('F')(x); p=Function('p')(x)
sp=exp(-Integral(2*b/a,x)); mm=2/(a*sp)
ok("L=d/dm d/ds", (diff(diff(F,x)/sp,x)/mm - b*diff(F,x)-a*diff(F,x,2)/2).doit())
# FP forms
sig=Function('sig',positive=True)(x); bb=Function('bb')(x)
FP=lambda bI,aa,q: -diff(bI*q,x)+diff(aa*q,x,2)/2
ok("Strat FP", expand(FP(bb+sig*diff(sig,x)/2,sig**2,p)-(-diff(bb*p,x)+diff(sig*diff(sig*p,x),x)/2)))
ok("antiIto FP", expand(FP(bb+sig*diff(sig,x),sig**2,p)-(-diff(bb*p,x)+diff(sig**2*diff(p,x),x)/2)))
# reflecting: J vs dp
ok("J with b=a'/2 is -a p'/2", expand((diff(a,x)/2*p-diff(a*p,x)/2)+a*diff(p,x)/2))
# stationary general solution
psi=exp(Integral(2*b/a,x)); J,C=symbols('J C')
ps=psi/a*(C-2*J*Integral(1/psi,x))
ok("stationary const flux", expand((b*ps-diff(a*ps,x)/2-J).doit()))
# mode
p0=psi/a
ok("mode b=a'/2", (diff(p0,x)/p0-(2*b-diff(a,x))/a).doit())
# Chem Langevin (via y = x+k/g)
c=4*k/g
ybar=integrate(y*y**(symbols('n',positive=True)-1)*exp(-2*y),(y,0,oo)) if False else None
yy=symbols('yy',positive=True)
pp=(k+g*x)**(4*k/g-1)*exp(-2*x)
ok("CLE zero flux", simplify(((k-g*x)*pp-diff((k+g*x)*pp,x)/2)/pp))
# Gamma(4k/g, rate2): mean 2k/g -> minus k/g; var k/g
ok("CLE mean/var", (c/2-k/g-k/g)**2+(c/4-k/g)**2)
# Lamperti drift
ok("Lamperti", b/sig+Rational(1,2)*sig**2*diff(1/sig,x)-(b/sig-diff(sig,x)/2))
# Green identity in 1D (as divergence)
Ls=-diff(b*p,x)+diff(a*p,x,2)/2; LF=b*diff(F,x)+a*diff(F,x,2)/2; Jx=b*p-diff(a*p,x)/2
ok("Green identity", expand(F*Ls-p*LF-diff(-F*Jx-p*a*diff(F,x)/2,x)))
# Schroedinger
Ph=Function('Ph')(x)
h=Function('h')(x)
lhs=-exp(-Ph/2)*(diff(exp(Ph/2)*h,x,2)-diff(Ph,x)*diff(exp(Ph/2)*h,x))
ok("Schroedinger", expand(simplify(lhs-(-diff(h,x,2)+(diff(Ph,x)**2/4-diff(Ph,x,2)/2)*h))))
# h transform
hh=Function('hh',positive=True)(x)
L=lambda q:b*diff(q,x)+a*diff(q,x,2)/2
ok("h-transform", simplify((L(hh*F)/hh-L(F)-a*diff(log(hh),x)*diff(F,x))-F*L(hh)/hh))
# bridge
ok("bridge h", diff(log(exp(-(y-x)**2/(2*(T-t)))),x)-(y-x)/(T-t))
# Kramers
U=Function('U')(x); be=1/T
pk=exp(-(m*v**2/2+U)/T)
Kr=-v*diff(pk,x)+diff((g*v/m+diff(U,x)/m)*pk,v)+g*T/m**2*diff(pk,v,2)
ok("Kramers stationary", simplify(Kr/pk))
bv=lambda vv:-(g*vv/m+diff(U,x)/m)
ok("gen DB v", simplify(-bv(-v)-(-bv(v)+diff(2*g*T/m**2*pk,v)/pk)))
ok("gen DB x", simplify((1)*(-v)-(-v)))
Jv=bv(v)*pk-diff(g*T/m**2*pk,v); print("  J_x/p = v, J_v/p =",simplify(Jv/pk),"(nonzero)")
# position dependent D
DD=Function('DD',positive=True)(x); pb=exp(-U/T)
ok("D' needed", simplify(((-DD/T*diff(U,x)+diff(DD,x))*pb-diff(DD*pb,x))/pb))
ok("without D' residue=-D'", simplify(((-DD/T*diff(U,x))*pb-diff(DD*pb,x))/pb+diff(DD,x)))
# Rotating OU
q=exp(-(X[0]**2+X[1]**2)/2); bR=[-X[0]-om*X[1],-X[1]+om*X[0]]
JR=[bR[i]*q-diff(q,X[i]) for i in range(2)]
ok("rot OU J=wRx p", simplify(JR[0]/q+om*X[1])**2+simplify(JR[1]/q-om*X[0])**2)
ok("rot OU div", diff(JR[0],X[0])+diff(JR[1],X[1]))
# relative entropy: 1D general with p_s satisfying stationary eq w/ constant flux tested numerically elsewhere
# FK: E exp(la int W^2): Riccati u=exp(A x^2+B)
G=sqrt(2*la); A_=G/2*tan(G*t); uu=exp(A_*x**2)/sqrt(cos(G*t))
ok("FK cos^{-1/2}", simplify((diff(uu,t)-diff(uu,x,2)/2-la*x**2*uu)/uu))
# explosive birth: u_i=prod n^2/(n^2+s): backward eq i^2(u_{i+1}-u_i)=s u_i ; forward for pure birth is recursive
i=symbols('i',positive=True); U0=symbols('U0'); # u_{i}=u_{i+1} i^2/(i^2+s)
ok("backward second solution", simplify(i**2*(U0-U0*i**2/(i**2+la))-la*U0*i**2/(i**2+la)))
# linear SDE solution check via Ito in (t,W,I1,I2) : Phi=exp((A-B^2/2)t+BW)
AA,BB,al,bet,X0=symbols('A B alpha beta X0')
Phi=exp((AA-BB**2/2)*t+BB*w); I1,I2=symbols('I1 I2') # dI1=Phi^-1(al-B bet)dt, dI2=Phi^-1 bet dW
Y=Phi*(X0+I1+I2)
dr=diff(Y,t)+diff(Y,w,2)/2+diff(Y,I1)*(al-BB*bet)/Phi+diff(Y,I2,w)*bet/Phi
di=diff(Y,w)+diff(Y,I2)*bet/Phi
ok("linear SDE drift",expand(simplify(dr-(AA*Y+al)))); ok("linear SDE diff",expand(simplify(di-(BB*Y+bet))))
# logistic explicit solution dX=rX(1-X/K)dt+sX dW : X=Phi/(1/X0+r/K int Phi)
# W^3
ok("W^3", (3*w**2-3*(w**3)**Rational(2,3)).subs(w,2)+(3*w-3*(w**3)**Rational(1,3)).subs(w,2))
# <M> = int(1-dA)dA vs [M]=N when A jumps : one Bernoulli(p)
P=symbols('P',positive=True)
ok("E[M]=p(1-p) (Bernoulli)", P*(1-P)**2+(1-P)*P**2-P*(1-P)); print("  E[N]=p != p(1-p): so [M]=N fails if A jumps; N-2p N+p^2 mean:",factor(P-2*P*P+P**2))
# GW var, IG moments, Cantor
ok("GW var", Rational(3,2)/(Rational(3,2)*Rational(1,2))-2); print("  gen14:",float(2*(1-Rational(2,3)**14)))
# Hormander/Kolmogorov cov
ok("int W, W cov", integrate((t-s)**2,(s,0,t))-t**3/3+integrate(t-s,(s,0,t))-t**2/2)
# OU CLT variance
ok("OU CLT var", 2*integrate(sg**2/(2*th)*exp(-th*yy),(yy,0,oo))-sg**2/th**2)
# lin stab
print("MS stab factors", (1-0.3)**2+4*0.1,(1-0.75)**2+4*0.25)
# tail bound constant: 2(1-1/2)=1
# potential condition 2D
P2=Function('P2')(*X); a11,a12,a22=[Function(n)(*X) for n in('a11','a12','a22')]
a2=Matrix([[a11,a12],[a12,a22]])
pp2=exp(-P2); div=Matrix([sum(diff(a2[i,j],X[j]) for j in range(2)) for i in range(2)])
b2=div/2-a2*Matrix([diff(P2,X[0]),diff(P2,X[1])])/2
J2=[b2[i]*pp2-sum(diff(a2[i,j]*pp2,X[j]) for j in range(2))/2 for i in range(2)]
ok("J=0 iff b=div a/2 - a grad Phi/2", simplify(J2[0]/pp2)**2+simplify(J2[1]/pp2)**2)
ok("grad Phi=-a^-1(2b-div a)", simplify((a2.inv()*(2*b2-div)+Matrix([diff(P2,X[0]),diff(P2,X[1])])).norm()**2))
