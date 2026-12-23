# E5 review: symbolic checks (SymPy). Every line prints a residual that should be 0/True.
import sympy as sp
S = sp.simplify
def out(tag, v): print(f"{tag:58s} {v}")
x,y,z,t,s,v,w = sp.symbols('x y z t s v w', real=True)
a,b,c,g,k,m,mu,th,sig,D,T,kT,lam,r = sp.symbols('a b c gamma k m mu theta sigma D T kT lambda r', positive=True)

# ---- sheet1 ----
H = sp.symbols('H', positive=True)
R = lambda p,q: (p**(2*H)+q**(2*H)-sp.Abs(q-p)**(2*H))/2
lhs = R(1,3)*R(2,2)-R(1,2)*R(2,3)
X = 2*H
out("S1 prop3.3 markov identity (num H=.37)", sp.N((lhs-2**(2*H)/4*(3+3**X-3*2**X)).subs(H,sp.Rational(37,100))))
# ex 2.4
xi=sp.symbols('xi',positive=True); al=sp.symbols('alpha',positive=True)
phi=sp.exp(-xi**al/(al*th)); out("S1 ex2.4 stable OU", S(-th*xi*sp.diff(phi,xi)-xi**al*phi))
# ex 2.5 fourier ODE and inverse
ph=sp.exp(-xi/2)*(sp.cos(sp.sqrt(3)/2*xi)+sp.sin(sp.sqrt(3)/2*xi)/sp.sqrt(3))
out("S1 ex2.5 p'''=p, p'(0)=0", (S(sp.diff(ph,xi,3)-ph), S(sp.diff(ph,xi).subs(xi,0))))
P=1/(sp.pi*(1-x**2+x**4)); out("S1 ex2.5 peaks", sp.solve(sp.numer(sp.together(sp.diff(P,x))),x))
# ex 2.6 Laplace stationarity
kb=sp.symbols('k_b',positive=True); ss=sp.symbols('s',positive=True)
ps=(1+m*ss)**(-kb/g); out("S1 ex2.6 burst gamma", S(-g*ss*sp.diff(ps,ss)-kb*(1-1/(1+m*ss))*ps))
# ex 8.1 beta
u_,v_=sp.symbols('u v',positive=True); yy=sp.symbols('y',positive=True)
p1=yy**u_*(1-yy)**(v_-1); p0=yy**(u_-1)*(1-yy)**v_
out("S1 ex8.1 eqs", (S((-sp.diff((1-yy)*p1,yy)-v_*p1+u_*p0)/p0), S((sp.diff(yy*p0,yy)+v_*p1-u_*p0)/p0)))
# ex 8.2
A=sp.symbols('A',real=True); xp=sp.symbols('x',positive=True)
p=xp**(2*A/sig**2-1)*sp.exp(-xp**2/sig**2)
out("S1 ex8.2 zero flux", S(((A*xp+sig**2*xp/2-xp**3)*p-sp.diff(sig**2*xp**2*p,xp)/2)/p))
# prop 5.4 GLE embedding invariant density, 2 modes, general U
U=sp.Function('U')(x); c1,c2,l1,l2,z1,z2=sp.symbols('c1 c2 l1 l2 z1 z2',positive=True)
rho=sp.exp(-(U+m*v**2/2+z1**2/(2*c1)+z2**2/(2*c2))/kT)
fp=-sp.diff(v*rho,x)-sp.diff((-sp.diff(U,x)+z1+z2)/m*rho,v)
for zz,cc,ll in((z1,c1,l1),(z2,c2,l2)):
    fp+=-sp.diff((-ll*zz-cc*v)*rho,zz)+kT*cc*ll*sp.diff(rho,zz,2)
out("S1 prop5.4 GLE embedded FP", S(fp/rho))
# 6.4 series
q=sp.symbols('q'); out("S1 6.4 series", sp.series((1+sp.sin(q))/sp.cos(q),q,0,4))
# thm 6.4
tau=sp.symbols('tau',positive=True)
Av=sig**2/(2*b)*(1+sp.sin(b*tau))/sp.cos(b*tau); Bv=-sig**2/(2*b)
Kf=lambda s_:Av*sp.cos(b*s_)+Bv*sp.sin(b*s_)
out("S1 thm6.4 K'(s)=-bK(tau-s), K(tau)", (S(sp.expand_trig(sp.diff(Kf(s),s)+b*Kf(tau-s))), S(Kf(tau)-sig**2/(2*b))))
# Skorokhod correction
out("S1 3.4 H int t^(2H-1)", S(sp.integrate(H*xp**(2*H-1),(xp,0,T))))

# ---- sheet2 ----
# Kubo EM factor
q_,p_,h=sp.symbols('q p h',positive=True); W=sp.symbols('W')
qn=q_+h*(a*p_-sig**2*q_/2)+sig*p_*W; pn=p_+h*(-a*q_-sig**2*p_/2)-sig*q_*W
e=sp.expand(qn**2+pn**2); e=e.coeff(W,0)+h*e.coeff(W,2)
out("S2 Kubo EM factor", S(e/(q_**2+p_**2)-(1+h**2*(a**2+sig**4/4))))
# Klein-Kramers
r1=sp.exp(-(U+m*v**2/2)/kT)
out("S2 Klein-Kramers", S((-v*sp.diff(r1,x)+sp.diff((g*v+sp.diff(U,x))*r1,v)/m+g*kT/m**2*sp.diff(r1,v,2))/r1))
# linear BSDE pde
u=sp.exp(a*(T-t))*x+b*(T-t)*sp.exp(a*(T-t))+c*(sp.exp(a*(T-t))-1)/a
out("S2 linear BSDE pde", S(sp.diff(u,t)+sp.diff(u,x,2)/2+a*u+b*sp.diff(u,x)+c))
# LQR HJB: V=P x^2 + R(t)
Pf=sp.Function('P')(t); r_,q0,aa,bb=sp.symbols('r q a b',positive=True)
ustar=-(bb/r_)*Pf*x
Pd=-(2*aa*Pf+q0-bb**2*Pf**2/r_)
out("S2 LQR HJB x^2 coeff", S(sp.expand(Pd*x**2+2*Pf*x*(aa*x+bb*ustar)+q0*x**2+r_*ustar**2).coeff(x,2)))
# log transform: HJB
ph_=sp.Function('f')(t,x); bf=sp.Function('B')(x); sf=sp.Function('Sg')(x); qf=sp.Function('Q')(x)
Vv=-sp.log(ph_)
hjb=sp.diff(Vv,t)+bf*sp.diff(Vv,x)+sf**2*sp.diff(Vv,x,2)/2-sf**2*sp.diff(Vv,x)**2/2+qf
lin=sp.diff(ph_,t)+bf*sp.diff(ph_,x)+sf**2*sp.diff(ph_,x,2)/2-qf*ph_
out("S2 HJB<->linear", S(hjb*ph_+lin))
# h-transform : printed version vs corrected version
F=sp.Function('F')(x); L=lambda G: bf*sp.diff(G,x)+sf**2*sp.diff(G,x,2)/2
rhs=L(F)+sf**2*sp.diff(ph_,x)/ph_*sp.diff(F,x)
printed=L(ph_*F)/ph_; fixed=(sp.diff(ph_*F,t)+L(ph_*F))/ph_
out("S2 h-transform printed - rhs", S(printed-rhs))
res=S(fixed-rhs); out("S2 h-transform (d_t+L) - rhs  [= F (d_t phi+L phi)/phi]", S(res-F*(sp.diff(ph_,t)+L(ph_))/ph_))
# sphere: sum of squares of projected coordinate fields = Laplace-Beltrami on S^2
xs=sp.symbols('x1:4',real=True)
def Vk(k_,f): return sum(((1 if i==k_ else 0)-xs[i]*xs[k_])*sp.diff(f,xs[i]) for i in range(3))
sph={}
tt,pp=sp.symbols('vartheta varphi',real=True)
emb={xs[0]:sp.sin(tt)*sp.cos(pp),xs[1]:sp.sin(tt)*sp.sin(pp),xs[2]:sp.cos(tt)}
for f in (xs[0]**2*xs[1]+xs[2], xs[2]**3+xs[0]*xs[1]):
    lhs=sum(Vk(k_,Vk(k_,f)) for k_ in range(3)).subs(emb)
    G=f.subs(emb)
    LB=sp.diff(sp.sin(tt)*sp.diff(G,tt),tt)/sp.sin(tt)+sp.diff(G,pp,2)/sp.sin(tt)**2
    out("S2 S^2: sum V_k^2 (3 fields on M) - Laplace-Beltrami", S(sp.trigsimp(sp.expand(lhs-LB))))
# Ito drift on sphere
sgm=sp.Matrix(3,3,lambda i,j:(1 if i==j else 0)-xs[i]*xs[j])
dr=[sum(sgm[j,k_]*sp.diff(sgm[i,k_],xs[j]) for j in range(3) for k_ in range(3))/2 for i in range(3)]
out("S2 sphere Ito drift/x_i on |x|=1", [S(sp.expand(d/xs[i]).subs(xs[2]**2,1-xs[0]**2-xs[1]**2)) for i,d in enumerate(dr)])
# switching variance
s_,de,kon,koff=sp.symbols('s delta kon koff',positive=True)
EX,EXI,EX2=sp.symbols('EX EXI EX2'); pi_=kon/(kon+koff)
sol=sp.solve([s_*pi_-de*EX, s_*pi_-de*EXI+kon*(EX-EXI)-koff*EXI, 2*s_*EXI-2*de*EX2+sig**2],[EX,EXI,EX2],dict=True)[0]
kap=kon+koff
out("S2 switching variance", S(sol[EX2]-sol[EX]**2-(sig**2/(2*de)+(s_/de)**2*pi_*(1-pi_)*de/(de+kap))))
# reversal/PF ODE
pt=sp.Function('p')(x); af=sp.Function('a')(x)
vf=bf-sp.diff(af,x)/2-af*sp.diff(pt,x)/pt/2
out("S2 PF-ODE = J", S(vf*pt-(bf*pt-sp.diff(af*pt,x)/2)))
# QSD half line
pq=mu**2*xp*sp.exp(-mu*xp); out("S2 QSD ex2", (S((mu*sp.diff(pq,xp)+sp.diff(pq,xp,2)/2+mu**2/2*pq)/pq), sp.integrate(pq,(xp,0,sp.oo))))
ss2=sp.sqrt(mu**2-2*lam); pq2=sp.exp(-(mu-ss2)*xp)-sp.exp(-(mu+ss2)*xp)
out("S2 QSD family", S(sp.expand(mu*sp.diff(pq2,xp)+sp.diff(pq2,xp,2)/2+lam*pq2)))
# reset MFPT
al_=sp.sqrt(r/D); x0=sp.symbols('x_r',positive=True); T0=(sp.exp(al_*x0)-1)/r
Tx=(1+r*T0)/r*(1-sp.exp(-al_*xp))
out("S2 reset MFPT ode, consistency", (S(D*sp.diff(Tx,xp,2)-r*Tx+r*T0+1), S(Tx.subs(xp,x0)-T0)))
zz=sp.symbols('zz');
print("S2 reset optimum z:", sp.nsolve(zz/2-1+sp.exp(-zz),1.5))
# Riccati
cc_,rr,b_,a_=sp.symbols('c r b a',positive=True); Pinf=(a_*rr+sp.sqrt(a_**2*rr**2+b_**2*cc_**2*rr))/cc_**2
out("S2 Riccati steady", S(2*a_*Pinf+b_**2-cc_**2*Pinf**2/rr))
# brackets
def br(V,Wf,X_): return [sum(V[j]*sp.diff(Wf[i],X_[j])-Wf[j]*sp.diff(V[i],X_[j]) for j in range(len(X_))) for i in range(len(X_))]
out("S2 Langevin [V1,V0]", br([0,sig],[v,-(g*v+sp.diff(U,x))],[x,v]))
hh=sp.Function('h')(x); out("S2 integral obs [V1,V0]_y", S(br([sf,0],[bf,hh],[x,y])[1]))
# overdamped density
gam=sp.Function('G')(x); Dx=kT/gam; pe=sp.exp(-U/kT)
out("S2 overdamped flux with D'", S(((-sp.diff(U,x)/gam+sp.diff(Dx,x))*pe-sp.diff(Dx*pe,x))/pe))

# ---- cross note ----
ka=mu/sig**2; l=sp.symbols('ell',positive=True); kk=sp.symbols('n',integer=True,positive=True)
phk=sp.exp(-ka*x)*sp.sin(kk*sp.pi*x/l); lk=mu**2/(2*sig**2)+sig**2*kk**2*sp.pi**2/(2*l**2)
out("X 5.4 eigen", S(mu*sp.diff(phk,x)+sig**2/2*sp.diff(phk,x,2)+lk*phk))
mm=(l*(1-sp.exp(-2*ka*x))/(1-sp.exp(-2*ka*l))-x)/mu
out("X 5.4 mean exit", (S(mu*sp.diff(mm,x)+sig**2/2*sp.diff(mm,x,2)+1), S(mm.subs(x,0)), S(mm.subs(x,l))))
kp=sp.symbols('kappa',positive=True); Rr=sp.sqrt(th**2+sig**2*kp); alp=(Rr-th)/sig**2; f5=sp.exp(-alp*x**2/2)
out("X 5.5 eigen", S((-th*x*sp.diff(f5,x)+sig**2/2*sp.diff(f5,x,2)-kp/2*x**2*f5)/f5+(Rr-th)/2))
out("X 5.5 qsd var", S(1/(2*th/sig**2+alp)-(Rr-th)/kp))
xs_,la=sp.symbols('x_s la',positive=True)
pc=2*(xp-xs_)/(xp+xs_)
out("X 10.2 CLE H=0", S((xs_-xp)*pc+(xs_+xp)*pc**2/2))
Phi=2*(xp-xs_)-4*xs_*sp.log((xp+xs_)/(2*xs_))
out("X 10.2 phi', curvature, phi(0)", (S(sp.diff(Phi,xp)-pc), S(sp.diff(Phi,xp,2).subs(xp,xs_)), S(sp.limit(Phi,xp,0)/xs_)))
bb_=sp.Function('b')(x); s2=sp.Function('s2')(x); E=sp.exp(sp.Integral(2*bb_/s2,x)); rh=2/s2*E; ff=sp.Function('f')(x)
Lf=bb_*sp.diff(ff,x)+s2/2*sp.diff(ff,x,2)
out("X 5.4thm divergence form", S((sp.diff(rh*s2/2*sp.diff(ff,x),x)/rh-Lf).doit()))
out("X 5.4thm L*(rho f)=rho L f", S(((-sp.diff(bb_*rh*ff,x)+sp.diff(s2*rh*ff,x,2)/2)/rh-Lf).doit()))
