# 生存時間とSDE：記号計算による検算
import sympy as sp

t, x, y, s = sp.symbols('t x y s', positive=True)
mu, sig, th, ka, m, be, ell, L = sp.symbols('mu sigma theta kappa m beta ell L', positive=True)
Phi = lambda z: (1 + sp.erf(z/sp.sqrt(2)))/2


def rep(name, expr):
    e = sp.simplify(expr)
    print(f"[{'OK' if e == 0 else 'NG'}] {name}: {e}")


def numrep(name, expr, subs):
    v = sp.N(expr.subs(subs), 30)
    print(f"[{'OK' if abs(v) < 1e-18 else 'NG'}] {name}: {sp.N(v, 3)}")


# 1. ドリフトつきBM（X=x-mu t+sigma W, 0で吸収）。muは実数
mr = sp.symbols('mu_r', real=True)
S1 = Phi((x-mr*t)/(sig*sp.sqrt(t))) - sp.exp(2*mr*x/sig**2)*Phi((-x-mr*t)/(sig*sp.sqrt(t)))
f1 = x/(sig*sp.sqrt(2*sp.pi*t**3))*sp.exp(-(x-mr*t)**2/(2*sig**2*t))
rep('BM: dS/dt=LS', sp.diff(S1, t)-(-mr*sp.diff(S1, x)+sig**2/2*sp.diff(S1, x, 2)))
rep('BM: -dS/dt=f', sp.diff(S1, t)+f1)
rep('BM: S(t,0)=0', S1.subs(x, 0))
# ハザード比 t->0 は密度比
m0, m1 = sp.symbols('mu0 mu1', positive=True)
r = sp.simplify(sp.log(f1.subs(mr, m1)/f1.subs(mr, m0)))
rep('BM: log(f1/f0) = x(m1-m0)/s^2-(m1^2-m0^2)t/(2s^2)',
    sp.expand_log(r, force=True)-(x*(m1-m0)/sig**2-(m1**2-m0**2)*t/(2*sig**2)))
# muのスコア
rep('BM: d/dmu log f=(x-mu t)/s^2', sp.diff(sp.log(f1), mr)-(x-mr*t)/sig**2)

# 2. 時間に依存するh変換（消滅つき）
b, a, k, h, f = [sp.Function(n) for n in ('b', 'a', 'k', 'h', 'f')]
X = sp.symbols('X', real=True)
Lop = lambda g: b(X)*sp.diff(g, X)+a(X)/2*sp.diff(g, X, 2)
H, F = h(t, X), f(t, X)
lhs = (sp.diff(H*F, t)+Lop(H*F)-k(X)*H*F)/H
rhs = sp.diff(F, t)+Lop(F)+a(X)*sp.diff(H, X)/H*sp.diff(F, X)
resid = lhs-rhs-F*(sp.diff(H, t)+Lop(H)-k(X)*H)/H
rep('h変換: h^-1(d_t+L-k)(hf)=d_t f+Lf+a(log h)\'f\' + f*(残差)/h', sp.expand(resid))

# 3. Q過程（BM）
hq = x*sp.exp(mr*x/sig**2)
rep('半直線BM: Lh=-mu^2/(2s^2) h', -mr*sp.diff(hq, x)+sig**2/2*sp.diff(hq, x, 2)+mr**2/(2*sig**2)*hq)
rep('半直線BM: Q過程のドリフト=s^2/x', -mr+sig**2*sp.diff(sp.log(hq), x)-sig**2/x)
hi = 1-sp.exp(-2*mu*x/sig**2)   # ドリフト +mu（境界から遠ざかる）
rep('遠ざかるBM: Lh=0', mu*sp.diff(hi, x)+sig**2/2*sp.diff(hi, x, 2))
rep('遠ざかるBM: ドリフト=mu coth(mu x/s^2)',
    (mu+sig**2*sp.diff(sp.log(hi), x)-mu*sp.coth(mu*x/sig**2)).rewrite(sp.exp))

# 4. OU -> 0
thr = sp.symbols('theta_r', real=True, nonzero=True)
st = sig**2*(sp.exp(2*thr*t)-1)/(2*thr)
S4 = 2*Phi(x/sp.sqrt(st))-1
numrep('OU→0: dS/dt=LS (theta>0)', sp.diff(S4, t)+thr*x*sp.diff(S4, x)-sig**2/2*sp.diff(S4, x, 2),
       {thr: sp.Rational(7, 10), t: sp.Rational(13, 10), x: sp.Rational(9, 10), sig: sp.Rational(6, 5)})
numrep('OU→0: dS/dt=LS (theta<0)', sp.diff(S4, t)+thr*x*sp.diff(S4, x)-sig**2/2*sp.diff(S4, x, 2),
       {thr: -sp.Rational(7, 10), t: sp.Rational(13, 10), x: sp.Rational(9, 10), sig: sp.Rational(6, 5)})

# 5. CIR -> 0 （吸収、0<q<1, q=2 kappa m/sigma^2）
q = 2*ka*m/sig**2
z = 2*ka*x/(sig**2*(sp.exp(ka*t)-1))
# S=P(1-q,z)、dS/dz=z^{-q}e^{-z}/Gamma(1-q)
g = z**(-q)*sp.exp(-z)/sp.gamma(1-q)
St = g*sp.diff(z, t)
Sx = g*sp.diff(z, x)
Sxx = sp.diff(Sx, x)
rep('CIR→0: dS/dt=LS', (St-(ka*(m-x)*Sx+sig**2/2*x*Sxx))/g)
phi = x**(1-q)
rep('CIR→0: L x^{1-q}=-kappa(1-q)x^{1-q}', (ka*(m-x)*sp.diff(phi, x)+sig**2/2*x*sp.diff(phi, x, 2)+ka*(1-q)*phi)/phi)
# 吸収後の密度：指数分布 rate 2kappa/s^2 が L*p=-lambda p
p = 2*ka/sig**2*sp.exp(-2*ka*x/sig**2)
rep('CIR→0: QSD=指数分布', (-sp.diff(ka*(m-x)*p, x)+sp.diff(sig**2*x*p, x, 2)/2+ka*(1-q)*p)/p)
J0 = (ka*(m-x)*p-sp.diff(sig**2*x*p, x)/2).subs(x, 0)
rep('CIR→0: 流出 -J(0)=s^2(1-q)p(0)/2=kappa(1-q)', -J0-ka*(1-q))

# 6. フェラー拡散 dX=rX dt+s sqrt X dW
rr = sp.symbols('r', real=True, nonzero=True)
S6 = 1-sp.exp(-2*rr*x/sig**2*sp.exp(rr*t)/(sp.exp(rr*t)-1))
rep('Feller拡散: dS/dt=LS', sp.diff(S6, t)-rr*x*sp.diff(S6, x)-sig**2*x/2*sp.diff(S6, x, 2))
print('   Feller r=-kappa と CIR→0(m=0) の指数の差:',
      sp.simplify((2*rr*x/sig**2*sp.exp(rr*t)/(sp.exp(rr*t)-1)).subs(rr, -ka)-z))

# 7. CIR強度 k=beta x
ga = sp.sqrt(ka**2+2*be*sig**2)
E = sp.exp(ga*t)-1
B = 2*be*E/((ga+ka)*E+2*ga)
rep('CIR強度: B\'=beta-kappa B-s^2B^2/2', sp.diff(B, t)-(be-ka*B-sig**2*B**2/2))
expC = (2*ga*sp.exp((ka+ga)*t/2)/((ga+ka)*E+2*ga))**(2*ka*m/sig**2)
rep('CIR強度: C\'=kappa m B', sp.diff(-sp.expand_log(sp.log(expC), force=True), t)-ka*m*B)
print('   lim kappa m B =', sp.simplify(ka*m*2*be/(ga+ka)))

# 8. 二次ハザード k=ka x^2/2, OU theta 実数
om = sp.sqrt(thr**2+ka*sig**2)
A = ka*sp.sinh(om*t)/(om*sp.cosh(om*t)+thr*sp.sinh(om*t))
C = sp.log(sp.cosh(om*t)+thr/om*sp.sinh(om*t))/2-thr*t/2
vals = {thr: -sp.Rational(3, 10), ka: sp.Rational(4, 5), sig: sp.Rational(6, 5), t: sp.Rational(9, 10)}
numrep('二次: A\'=ka-2thA-s^2A^2', sp.diff(A, t)-(ka-2*thr*A-sig**2*A**2), vals)
numrep('二次: C\'=s^2A/2', sp.diff(C, t)-sig**2*A/2, vals)

# 9. 弾性BM（0で率κの局所時間消滅、x=0出発、sigma=1、反射BM。Robin u_x=kappa u）
S9 = 1-sp.erfc(x/sp.sqrt(2*t))+sp.exp(ka*x+ka**2*t/2)*sp.erfc(x/sp.sqrt(2*t)+ka*sp.sqrt(t/2))
rep('弾性BM: 熱方程式', sp.diff(S9, t)-sp.diff(S9, x, 2)/2)
rep('弾性BM: u_x=kappa u (x=0)', (sp.diff(S9, x)-ka*S9).subs(x, 0))
rep('弾性BM: u(0,x)=1', sp.limit(S9, t, 0)-1)

# 10. ショットノイズ dX=-de X dt+dJ（率 lam, 指数ジャンプ平均 m）、k=beta X
de, lam = sp.symbols('delta lambda', positive=True)
g10 = be*(1-sp.exp(-de*t))/de
integrand = be*m*(1-sp.exp(-de*t))/de/(1+be*m*(1-sp.exp(-de*t))/de)
rep('ショットノイズ: B\'=beta-delta B', sp.diff(g10, t)-be+de*g10)
c10 = be*m/de
I10 = lam*(c10/(1+c10)*t-1/(de*(1+c10))*sp.log(1+c10*(1-sp.exp(-de*t))))
rep('ショットノイズ: C\'の積分', sp.diff(I10, t)-lam*integrand)

# 11. クラメール・ルンドベリ、破産時刻のLT f(u)=(1-mR)e^{-Ru}
R, qq, c, lm, u = sp.symbols('R q c lambda_ u', positive=True)
A11 = 1-m*R
v = sp.symbols('v', positive=True)
f11 = A11*sp.exp(-R*u)
integ = sp.exp(-u/m)/m*A11*sp.simplify((sp.exp((1/m-R)*u)-1)/(1/m-R))
eq = c*sp.diff(f11, u)-lm*f11+lm*integ+lm*sp.exp(-u/m)-qq*f11
cond = sp.simplify(eq/(A11*sp.exp(-R*u)))
print('   CL条件:', sp.factor(sp.simplify(cond*(1-m*R))), ' （= -[c m R^2+(lam m+q m-c)R-q] か）')
rep('CL: 条件式', sp.simplify(cond*(1-m*R)-(c*m*R**2+(lm*m+qq*m-c)*R-qq)))
Q = sp.symbols('Q', real=True)
disc = (lm*m+Q*m-c)**2+4*c*m*Q
rep('CL: 判別式の根 -(sqrt(lam)-sqrt(c/m))^2', sp.expand(disc.subs(Q, -(sp.sqrt(lm)-sp.sqrt(c/m))**2)))

# 12. ライト・フィッシャー a=x(1-x)
rep('WF: L x(1-x)=-x(1-x)', x*(1-x)/2*sp.diff(x*(1-x), x, 2)+x*(1-x))
rep('WF: 一様密度 L*1=-1', sp.diff(x*(1-x)*1, x, 2)/2+1)

# 13. 2状態の点過程フィルタ（イベントなし）
k0, k1, on, off, P = sp.symbols('k0 k1 k_on k_off pi', positive=True)
q0, q1 = 1-P, P
dq0 = -on*q0+off*q1-k0*q0
dq1 = on*q0-off*q1-k1*q1
dP = dq1-P*(dq0+dq1)
rep('2状態フィルタ: dpi=on(1-pi)-off pi-(k1-k0)pi(1-pi)', dP-(on*(1-P)-off*P-(k1-k0)*P*(1-P)))
