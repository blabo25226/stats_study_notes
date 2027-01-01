"""E2査読A: 記号検算（両文書）。各行 OK/NG を出力"""
import sympy as sp
from sympy import symbols, Function, diff, simplify, exp, log, Rational as R, sqrt, Matrix, integrate, series, pi, oo

def chk(name, expr):
    e = sp.simplify(sp.expand(expr)) if not isinstance(expr, sp.MatrixBase) else sp.simplify(expr)
    ok = (e == 0) if not isinstance(e, sp.MatrixBase) else e.is_zero_matrix
    print(("OK " if ok else "NG ") + name + ("" if ok else f"  残差: {e}"), flush=True)

x, y, v, z, p, t, q = symbols('x y v z p t q', real=True)
eps, g, m, kT, tau, c, D, s = symbols('epsilon gamma m kT tau c D s', positive=True)

print('=== 大偏差 ===')
# 3.3 Legendre（2次元, 一般a）
a11, a12, a22, b1, b2, p1, p2, v1, v2 = symbols('a11 a12 a22 b1 b2 p1 p2 v1 v2', real=True)
A = Matrix([[a11, a12], [a12, a22]]); bb = Matrix([b1, b2]); pp = Matrix([p1, p2]); vv = Matrix([v1, v2])
Lg = ((vv-bb).T*A.inv()*(vv-bb))[0]/2
vs = bb + A*pp
F = (pp.T*vv)[0]-Lg
chk('3.3 停留点 v=b+ap', Matrix([diff(F, w).subs({v1: vs[0], v2: vs[1]}) for w in (v1, v2)]))
H = (bb.T*pp)[0]+(pp.T*A*pp)[0]/2
chk('3.3 H=b.p+pap/2', F.subs({v1: vs[0], v2: vs[1]})-H)
# 規約B: a->2a
print('   規約B H:', sp.expand(H.subs({a11: 2*a11, a12: 2*a12, a22: 2*a22}, simultaneous=True)-(bb.T*pp)[0]-(pp.T*A*pp)[0]) == 0)
# 5.5 WKB（一般の2次元 a(x)=I と一般 a(x) の O(1/eps)）
V = Function('V')(x, y); K = Function('K')(x, y); B1 = Function('B1')(x, y); B2 = Function('B2')(x, y)
P = K*exp(-V/eps)
res = -diff(B1*P, x)-diff(B2*P, y)+eps/2*(diff(P, x, 2)+diff(P, y, 2))
res = sp.expand(sp.simplify(res*exp(V/eps)))
Hv = B1*diff(V, x)+B2*diff(V, y)+(diff(V, x)**2+diff(V, y)**2)/2
chk('5.5 O(1/eps)=K H', res.coeff(eps, -1)-K*Hv)
l1 = B1+diff(V, x)/2; l2 = B2+diff(V, y)/2
tr = (B1+diff(V, x))*diff(K, x)+(B2+diff(V, y))*diff(K, y)+(diff(l1, x)+diff(l2, y))*K
chk('5.5 O(1) 輸送方程式', res.coeff(eps, 0)+tr)
# 5.4 例1
U = Function('U')(x, y)
bx = -(diff(U, x)+c*diff(U, y)); by = -(diff(U, y)-c*diff(U, x))   # J=[[0,1],[-1,0]]
P = exp(-2*U/eps)
chk('5.4 FP(厳密)', (-diff(bx*P, x)-diff(by*P, y)+eps/2*(diff(P, x, 2)+diff(P, y, 2)))*exp(2*U/eps))
lx = -c*diff(U, y); ly = c*diff(U, x)
chk('5.4 J=l p', sp.Matrix([bx*P-eps/2*diff(P, x)-lx*P, by*P-eps/2*diff(P, y)-ly*P]))
chk('5.4 l.gradV', lx*2*diff(U, x)+ly*2*diff(U, y))
# 5.4 例2 線形系
Bm = Matrix([[-1, 3], [R(-1, 2), -2]]); am = Matrix([[2, R(1, 2)], [R(1, 2), 1]])
s11, s12, s22 = symbols('s11 s12 s22'); S = Matrix([[s11, s12], [s12, s22]])
sol = sp.solve(list(Bm*S+S*Bm.T+am), [s11, s12, s22], dict=True)[0]; S = S.subs(sol); M = S.inv()
chk('5.4 Riccati', Bm.T*M+M*Bm+M*am*M)
X = Matrix([x, y]); gV = M*X
chk('5.4 HJ', ((Bm*X).T*gV)[0]+(gV.T*am*gV)[0]/2)
P = exp(-(X.T*M*X)[0]/(2*eps))
fp = sum(-diff((Bm*X)[i]*P, X[i]) for i in range(2))+eps/2*sum(am[i, j]*diff(P, X[i], X[j]) for i in range(2) for j in range(2))
chk('5.4 N(0,eps Sigma) がFP定常', fp/P)
# 5.3 平方完成: |u+ag/2|^2-|u-ag/2|^2 = 2u.g
u = Matrix(symbols('u1 u2')); gg = Matrix(symbols('g1 g2')); Ai = A.inv()
chk('5.3 平方完成', ((u+A*gg/2).T*Ai*(u+A*gg/2)-(u-A*gg/2).T*Ai*(u-A*gg/2))[0]-2*(u.T*gg)[0])
# 5.4 時間反転ドリフト極限: -b + a phi部
# 5.7-2 有限epsの分解（一般のa(x), 2次元）
ph = Function('ph')(x, y); AA = Matrix(2, 2, lambda i, j: Function('A%d%d' % (min(i, j), max(i, j)))(x, y))
P = exp(-ph/eps); xs = (x, y); Bv = Matrix([B1, B2])
J = Matrix([Bv[i]*P-eps/2*sum(diff(AA[i, j]*P, xs[j]) for j in range(2)) for i in range(2)])
rhs = Matrix([-sum(AA[i, j]*diff(ph, xs[j]) for j in range(2))/2+eps/2*sum(diff(AA[i, j], xs[j]) for j in range(2))+J[i]/P for i in range(2)])
chk('5.7 有限epsの分解', (Bv-rhs).applyfunc(sp.expand))
# 9.4 1次元 Ito 定常密度
b = Function('b')(x); a = Function('a')(x); I = Function('I')(x)  # I'=b/a
P = exp(2*I/eps)/a
fl = (b*P-eps/2*diff(a*P, x)).subs(diff(I, x), b/a).doit()
chk('9.4 p=C/a exp(2/eps int b/a) 流れ0', fl)
# 6.1 LT=-1
G = Function('G')(x); Uu = Function('U')(x)
Tp = -2/eps*exp(2*Uu/eps)*G
Tpp = diff(Tp, x).subs(diff(G, x), exp(-2*Uu/eps))
chk('6.1 LT=-1', eps/2*Tpp-diff(Uu, x)*Tp+1)
# 7.1
lam, n1, n2, ip = symbols('lam n1 n2 ip', positive=True)
f = lam*n1**2/2-ip+n2**2/(2*lam)
chk('7.1 lam*', diff(f, lam).subs(lam, n2/n1)); chk('7.1 min', f.subs(lam, n2/n1)-(n1*n2-ip))
# 8.3
la, mu = symbols('lambda mu', positive=True)
chk('8.3 因数分解', la*(exp(p)-1)+mu*(exp(-p)-1)-(exp(p)-1)*(la-mu*exp(-p)))
pc = 2*(mu-la)/(mu+la); chk('8.3 CLE根', (la-mu)*pc+(la+mu)*pc**2/2)
uu = symbols('u'); print('   2artanh u =', series(2*sp.atanh(uu), uu, 0, 7))
# 8.4 SIS
R0 = symbols('R0', positive=True); d = symbols('delta', positive=True)
Se = log(R0)-1+1/R0; Sc = 2*(1-1/R0)-4/R0*log((R0+1)/2)
sv = symbols('sv', positive=True)
chk('8.4 S_exact', sp.integrate(log(sv), (sv, 1, R0))/R0-Se)
chk('8.4 S_CLE', sp.expand_log(sp.integrate(2-4/(sv+1), (sv, 1, R0))/R0-Sc, force=True))
print('   S_exact:', series(Se.subs(R0, 1+d), d, 0, 5)); print('   S_CLE  :', series(Sc.subs(R0, 1+d), d, 0, 5))
# 8.5 バースト
al, B, w = symbols('alpha B w', positive=True)
Ep = g*x*(1+B)/(B*(al+g*x))
Hb = al*(1/(1-B*(w-1))-1)+g*x*(1/w-1)
chk('8.5 H の根', sp.together(Hb.subs(w, Ep)))
# CLE: E nu^2 = B+2B^2（幾何分布）
MG = 1/(1-B*(exp(p)-1)); chk('8.5 幾何分布 E nu^2', diff(MG, p, 2).subs(p, 0)-(B+2*B**2))
pb = 2*(g*x-al*B)/(g*x+al*(B+2*B**2)); print('   p_CLE(x->oo)=', sp.limit(pb, x, oo), ' p_exact->', sp.limit(log(Ep), x, oo))
print('   log((1+B)/B)<2 となる B > ', sp.N(1/(sp.E**2-1)))
# 補正係数
def corr(U2m, U3m, U4m, U2M, U3M, U4M):
    return R(5, 24)*U3m**2/U2m**3-U4m/(8*U2m**2)+R(5, 24)*U3M**2/U2M**3+U4M/(8*U2M**2)
print('   補正係数(kT) =', corr(sp.Integer(2), -6, 6, sp.Integer(1), 0, 6), ' -> eps=2kT で', corr(sp.Integer(2), -6, 6, sp.Integer(1), 0, 6)/2)
# 一般の補正式をLaplace展開で導出
yy, h = symbols('yy h', positive=True); u2, u3, u4 = symbols('u2 u3 u4', real=True)
def lap(sgn):  # int exp(-(u2 y^2/2)/h  - sgn*(u3 y^3/6+u4 y^4/24)/h), y=sqrt(h/u2) n
    n = symbols('n'); X_ = -(sgn)*(u3*n**3/(6*u2**R(3, 2))*sqrt(h)+u4*n**4/(24*u2**2)*h)
    e = sp.expand(1+X_+X_**2/2)
    mom = {0: 1, 2: 1, 4: 3, 6: 15, 8: 105}
    tot = sum(co*mom.get(k[0], 0) for k, co in sp.Poly(e, n).terms())
    return sp.expand(tot).coeff(h, 1)
print('   井戸の補正:', sp.simplify(lap(1)), ' 峠の補正(|U2|):', sp.simplify(lap(-1)))

print('=== 確率物理 ===')
Ux = Function('U')(x); beta = 1/kT
# 1.5
rho = exp(-beta*(m*v**2/2+Ux+tau*z**2/(2*g)))
fp = -diff(v*rho, x)-diff((-diff(Ux, x)+z)/m*rho, v)+diff((z/tau+g*v/tau)*rho, z)+g*kT/tau**2*diff(rho, z, 2)
chk('1.5 3変数定常', fp/rho)
# 2.2 gamma(x), ノイズ強度 s
gx = Function('g')(x); rho = exp(-beta*(m*v**2/2+Ux))
fp = -v*diff(rho, x)+diff(Ux, x)/m*diff(rho, v)+gx/m*diff(v*rho+kT/m*diff(rho, v), v)
chk('2.2 Klein-Kramers 定常(gamma(x))', fp/rho)
rho = exp(-2*g*(m*v**2/2+Ux)/s**2)
fp = -v*diff(rho, x)+diff(Ux, x)/m*diff(rho, v)+g/m*diff(v*rho, v)+s**2/(2*m**2)*diff(rho, v, 2)
chk('2.2 任意ノイズ強度の定常', fp/rho)
# 3.3 多重スケール T(x)
w = symbols('w', real=True); u0 = Function('u0')(x); T = Function('T')(x)
L0 = lambda f: gx*(-w*diff(f, w)+T*diff(f, w, 2)); L1 = lambda f: w*diff(f, x)-diff(Ux, x)*diff(f, w)
u1 = w/gx*diff(u0, x); chk('3.3 L0u1=-L1u0', L0(u1)+L1(u0))
e = sp.expand(L1(u1)); av = e.coeff(w, 2)*T+e.coeff(w, 0)
chk('3.3/3.6 有効生成作用素', av-((-diff(Ux, x)/gx-T*diff(gx, x)/gx**2)*diff(u0, x)+T/gx*diff(u0, x, 2)))
# 3.4 表
def stat(drift, Dx, P): return (drift*P-diff(Dx*P, x))
Dx = kT/gx; W0 = exp(-Ux/kT)
chk('3.4 行1', stat(-diff(Ux, x)/gx+diff(Dx, x), Dx, W0))
chk('3.4 行3 gamma e^-bU', stat(-diff(Ux, x)/gx, Dx, gx*W0))
chk('3.4 行4 gamma^1/2 e^-bU', stat(-diff(Ux, x)/gx+diff(Dx, x)/2, Dx, sqrt(gx)*W0))
Q = Function('Q')(x)
fl = stat(-diff(Ux, x)/gx-T*diff(gx, x)/gx**2, T/gx, exp(-Q)/T).subs(diff(Q, x), diff(Ux, x)/T)
chk('3.6 1/T exp(-int U/T)', fl)
# 4.1
al, sg = symbols('alpha sigma', positive=True); f = Function('f')(x); gn = Function('h')(x)
P = gn**(-2*(1-al))*exp(Q)
fl = ((f+al*gn*diff(gn, x))*P-diff(gn**2*P, x)/2).subs(diff(Q, x), 2*f/gn**2)
chk('4.1 p_ss', fl/P)
gh = sg*x*(1-x); fh = R(1, 2)-x
chk('4.3 指数', diff(-1/(sg**2*x*(1-x)), x)-2*fh/gh**2)
chk('4.3 因数分解', fh-(1-al)*gh*diff(gh, x)-(1-2*x)*(R(1, 2)-(1-al)*sg**2*x*(1-x)))
# 5.1 gamma(x), 過減衰/低減衰
Ao = Function('A')(x); p0 = exp(-Ux/kT)
L0s = lambda q_: diff(Dx*(diff(Ux, x)/kT*q_+diff(q_, x)), x)
chk('5.1 過減衰恒等式', (-diff(Dx/kT*diff(Ao, x)*p0, x)+L0s(Ao*p0)/kT)/p0)
rho = exp(-(m*v**2/2+Ux)/kT)
KK = lambda r: -v*diff(r, x)+diff(Ux, x)/m*diff(r, v)+g/m*diff(v*r+kT/m*diff(r, v), v)
chk('5.1 低減衰恒等式', (-diff(diff(Ao, x)/m*rho, v)+KK(Ao*rho)/kT)/rho)
# 5.3
k, om = symbols('k omega', positive=True)
Sw = 2*sp.integrate(kT/k*exp(-k*t/g)*sp.cos(om*t), (t, 0, oo))
chk('5.3 S', Sw-2*kT*g/(k**2+g**2*om**2)); chk('5.3 Im chi', sp.im(1/(k-sp.I*g*om))-om/(2*kT)*Sw)
# 6.3
lp = sqrt(g**2/(4*m**2)+om**2)-g/(2*m); chk('6.3 lambda+', lp**2+g/m*lp-om**2)
print('   lam+*g/m(g->oo)=', sp.limit(lp*g/m, g, oo), ' I(Eb)=', 2*sp.integrate(x*sqrt(1-x**2/2), (x, 0, sqrt(2))))
# 7.2
b1_ = -D*x-c*x*(1-y**2); b2_ = -D*y+c*y*(1-x**2); P = exp(-(x**2+y**2)/2)
chk('7.2 定常', (-diff(b1_*P, x)-diff(b2_*P, y)+D*(diff(P, x, 2)+diff(P, y, 2)))/P)
print('   Jacobi:', Matrix([b1_, b2_]).jacobian([x, y]).subs({x: 0, y: 0}).eigenvals())
chk('7.2 grad phi.b', x*b1_+y*b2_-(-D*(x**2+y**2)+c*(y**2-x**2)))
chk('7.2 L r^2', 2*(x*b1_+y*b2_)+4*D-(-2*(D+c)*x**2+2*(c-D)*y**2+4*D))
# 8.3 M のドリフト（伊藤を直接）
pt = Function('p')(x, t); Fx = Function('F')(x, t)
Jf = Fx/g*pt-D*diff(pt, x); gJ = Jf/(D*pt); Tt = g*D
dt_p = -diff(Jf, x)
# ds_tot = -(p_t/p)dt + gJ o dX ; Ito drift = -(p_t/p)+gJ F/g + D gJ'
dr = -dt_p/pt+gJ*Fx/g+D*diff(gJ, x); noise = gJ*sqrt(2*D)
chk('8.3 dM ドリフト', -dr+noise**2/2-2*dt_p/pt)
chk('8.2 ds_tot 恒等式', -diff(pt, x)/pt+Fx/Tt-gJ)
# 8.4 g(x,t)
lt = Function('lam')(t); UL = Function('UL')
uz = symbols('uz'); Uxt = UL(x, uz)
gg_ = exp(-Uxt/Tt); Ls = diff(D*(diff(Uxt, x)/Tt*gg_+diff(gg_, x)), x)
chk('8.4 L*e^-bU=0', Ls)
# 9
dU, l0 = symbols('DeltaU ell', positive=True); t0 = g*l0**2/dU
chk('9 ノイズ', 2*kT/g*t0/l0**2-2*kT/dU); chk('9 慣性', m/(g*t0)-m*dU/(g**2*l0**2))
print('done')
