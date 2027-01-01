# -*- coding: utf-8 -*-
# 査読E1: 記号検算（接続ノート・エルゴード性ノート）。元スクリプトは流用していない。
import sys
import sympy as sp
sys.stdout.reconfigure(encoding="utf-8")
R = sp.Rational
bad = 0


def chk(name, expr):
    global bad
    if isinstance(expr, (list, tuple, sp.MatrixBase)):
        ok = all(sp.simplify(sp.expand(e)) == 0 for e in expr)
    else:
        ok = sp.simplify(sp.expand(expr)) == 0
    bad += (not ok)
    print(("OK  " if ok else "NG  ") + name)


x, y, z, t, v = sp.symbols('x y z t v', real=True)
X = [x, y]
D, th, k, g, sg, mu, kap, w, om, eps, s, beta = sp.symbols(
    'D theta k gamma sigma mu kappa omega Omega epsilon s beta', positive=True)
F = lambda n, *a: sp.Function(n)(*a)

# ---------- 2次元・変係数の一般恒等式 ----------
f, h, p, U = (F(n, x, y) for n in ('f', 'h', 'p', 'U'))
b = [F('b1', x, y), F('b2', x, y)]
a12 = F('a12', x, y)
a = sp.Matrix([[F('a11', x, y), a12], [a12, F('a22', x, y)]])
dd = lambda e, i: sp.diff(e, X[i])
L = lambda u: sum(b[i]*dd(u, i) for i in (0, 1)) + R(1, 2)*sum(a[i, j]*dd(dd(u, i), j) for i in (0, 1) for j in (0, 1))
Ls = lambda q: -sum(dd(b[i]*q, i) for i in (0, 1)) + R(1, 2)*sum(dd(dd(a[i, j]*q, i), j) for i in (0, 1) for j in (0, 1))
J = lambda q: [b[i]*q - R(1, 2)*sum(dd(a[i, j]*q, j) for j in (0, 1)) for i in (0, 1)]
Gam = lambda u, w_: R(1, 2)*sum(a[i, j]*dd(u, i)*dd(w_, j) for i in (0, 1) for j in (0, 1))
chk("L*p = -div J", Ls(p) + sum(dd(J(p)[i], i) for i in (0, 1)))
chk("Gamma = (L(fh)-fLh-hLf)/2", Gam(f, h) - (L(f*h) - f*L(h) - h*L(f))/2)
S_ = R(1, 2)/p*sum(dd(p*sum(a[i, j]*dd(f, j) for j in (0, 1)), i) for i in (0, 1))
A_ = sum(J(p)[i]/p*dd(f, i) for i in (0, 1))
chk("命題7.4 L=S+A", L(f) - S_ - A_)
bbar = [-b[i] + sum(dd(a[i, j]*p, j) for j in (0, 1))/p for i in (0, 1)]
Lbar = sum(bbar[i]*dd(f, i) for i in (0, 1)) + R(1, 2)*sum(a[i, j]*dd(dd(f, i), j) for i in (0, 1) for j in (0, 1))
chk("定理11.1(1) L*(fp)-fL*p = p Lbar f", Ls(f*p) - f*Ls(p) - p*Lbar)
chk("Lbar = S - A (定常反転)", Lbar - S_ + A_)
chk("bbar - b = -2J/p", [bbar[i] - b[i] + 2*J(p)[i]/p for i in (0, 1)])
# §10.4 Green の恒等式の被積分関数（発散形）
flux = [f*J(p)[i] + R(1, 2)*p*sum(a[i, j]*dd(f, j) for j in (0, 1)) for i in (0, 1)]
chk("§10.4 (Lf)p - fL*p = div[f J + p a grad f/2]", L(f)*p - f*Ls(p) - sum(dd(flux[i], i) for i in (0, 1)))
# L log h, L e^u
chk("L log h = Lh/h - Gamma(h)/h^2", L(sp.log(h)) - L(h)/h + Gam(h, h)/h**2)
chk("L e^u = e^u(Lu+Gamma(u))", L(sp.exp(h))*sp.exp(-h) - L(h) - Gam(h, h))
# L(x_i x_j)
chk("L(xy)=b1 y+b2 x+a12", L(x*y) - b[0]*y - b[1]*x - a12)

# ---------- L = Lap - grad U grad の Gamma2 ----------
L0 = lambda u: sum(dd(dd(u, i), i) - dd(U, i)*dd(u, i) for i in (0, 1))
G0 = lambda u, w_: sum(dd(u, i)*dd(w_, i) for i in (0, 1))
G2 = (L0(G0(f, f)) - 2*G0(f, L0(f)))/2
HS = sum(dd(dd(f, i), j)**2 for i in (0, 1) for j in (0, 1))
HU = sum(dd(f, i)*dd(dd(U, i), j)*dd(f, j) for i in (0, 1) for j in (0, 1))
chk("Gamma2 = |Hess f|^2 + grad f Hess U grad f", G2 - HS - HU)
# 非可逆ドリフト c を足したときの Gamma2: 対称部分だけが入る
B1, B2 = F('c1', x, y), F('c2', x, y)
bn = [B1, B2]
Ln = lambda u: sum(dd(dd(u, i), i) + bn[i]*dd(u, i) for i in (0, 1))
G2n = (Ln(G0(f, f)) - 2*G0(f, Ln(f)))/2
chk("非可逆 b でも Gamma2 = |Hess f|^2 - grad f (grad b) grad f",
    G2n - HS + sum(dd(f, i)*dd(bn[j], i)*dd(f, j) for i in (0, 1) for j in (0, 1)))

# ---------- 基底状態変換（2次元） ----------
LD = lambda u: D*sum(dd(dd(u, i), i) for i in (0, 1)) - sum(dd(U, i)*dd(u, i) for i in (0, 1))
LDs = lambda q: D*sum(dd(dd(q, i), i) for i in (0, 1)) + sum(dd(dd(U, i)*q, i) for i in (0, 1))
VV = (dd(U, 0)**2 + dd(U, 1)**2)/(4*D) - (dd(dd(U, 0), 0) + dd(dd(U, 1), 1))/2
H = lambda q: -D*sum(dd(dd(q, i), i) for i in (0, 1)) + VV*q
E = sp.exp(U/(2*D))
chk("定理9.1 関数側(2D)", -LD(E*f)/E - H(f))
chk("定理9.1 密度側(2D)", -LDs(f/E)*E - H(f))
rp = F('r', x, y)  # sqrt(pi)
Srev = lambda u: R(1, 2)/rp**2*sum(dd(rp**2*sum(a[i, j]*dd(u, j) for j in (0, 1)), i) for i in (0, 1))
Vg = sum(dd(sum(a[i, j]*dd(rp, j) for j in (0, 1)), i) for i in (0, 1))/(2*rp)
chk("一般の可逆拡散の V（2次元・行列値 a）",
    -rp*Srev(f/rp) + R(1, 2)*sum(dd(sum(a[i, j]*dd(f, j) for j in (0, 1)), i) for i in (0, 1)) - Vg*f)

# ---------- 1次元: 定理7.1, 命題10.2, 例 ----------
Ph, S1, J0, C0 = F('Phi', x), F('S', x), *sp.symbols('J0 C0')
aa = F('a', x)
q = sp.exp(Ph)/aa*(C0 - 2*J0*S1)
fl = (aa*Ph.diff(x)/2)*q - sp.diff(aa*q, x)/2
chk("定理7.1 流束=J0", fl.subs(S1.diff(x), sp.exp(-Ph)) - J0)
xp = sp.symbols('x', positive=True)
flux1 = lambda bb, aa_, q_, var=xp: sp.simplify((bb*q_ - sp.diff(aa_*q_, var)/2)/q_)
chk("GBM", flux1(mu*xp, sg**2*xp**2, xp**(2*mu/sg**2 - 2)))
chk("CIR", flux1(kap*(th - xp), sg**2*xp, xp**(2*kap*th/sg**2 - 1)*sp.exp(-2*kap*xp/sg**2)))
chk("遺伝子発現", flux1(k - g*xp, k + g*xp, (k + g*xp)**(4*k/g - 1)*sp.exp(-2*xp)))
sh, rt = 4*k/g, 2/g
chk("遺伝子発現 平均=k/gamma", (sh/rt - k)/g - k/g)
chk("遺伝子発現 分散=k/gamma", sh/rt**2/g**2 - k/g)
chk("例3.3 pi_+", flux1(xp - xp**3, s**2*xp**2, xp**(2/s**2 - 2)*sp.exp(-xp**2/s**2)))
r_, K_ = sp.symbols('r K', positive=True)
chk("ロジスティック", flux1(r_*xp*(1 - xp/K_), sg**2*xp**2, xp**(2*r_/sg**2 - 2)*sp.exp(-2*r_*xp/(sg**2*K_))))
chk("ロジスティック 平均", (2*r_/sg**2 - 1)/(2*r_/(sg**2*K_)) - K_*(1 - sg**2/(2*r_)))
dl = sp.symbols('delta', positive=True)
chk("Bessel m=x^(delta-1)", flux1((dl - 1)/(2*xp), 1, xp**(dl - 1)))
chk("多項式の裾", flux1(-kap*x/(1 + x**2), 2, (1 + x**2)**(-kap/2), x))
# 例4.4 の LV と主要項
m = sp.symbols('m', positive=True)
V = (1 + x**2)**m
LV = V.diff(x, 2) - kap*x/(1 + x**2)*V.diff(x)
chk("例4.4 LV", LV/(1 + x**2)**(m - 2) - (-2*kap*m*x**2 + 2*m*(1 + x**2) + 4*m*(m - 1)*x**2))
chk("例4.4 主要項", sp.expand(-2*kap*m + 2*m + 4*m*(m - 1)) - 2*m*(2*m - 1 - kap))
# 例2.3 の exp(kappa<x>)（3次元で確認）
x1, x2, x3 = sp.symbols('x1:4', real=True)
br = sp.sqrt(1 + x1**2 + x2**2 + x3**2)
W = sp.exp(kap*br)
r2 = x1**2 + x2**2 + x3**2
chk("例2.3 Laplacian of exp(kappa<x>)", sum(W.diff(q_, 2) for q_ in (x1, x2, x3))/W - kap**2*r2/br**2 - kap*(3/br - r2/br**3))

# ---------- 規約表・ポテンシャル条件 ----------
u = F('u', x)
Vd = lambda Uu, DD: sp.diff(Uu, x)**2/(4*DD) - sp.diff(Uu, x, 2)/2
chk("規約表 dW", Vd(u, R(1, 2)) - (u.diff(x)**2/2 - u.diff(x, 2)/2))
chk("規約表 gamma", Vd(u/g, 1/(beta*g)) - (beta*u.diff(x)**2/4 - u.diff(x, 2)/2)/g)

# ---------- 低減衰 Langevin ----------
Ux = F('U', x)
kT = 1/beta
pi = sp.exp(-beta*(Ux + v**2/2))
FPk = -v*pi.diff(x) + sp.diff((g*v + Ux.diff(x))*pi, v) + g*kT*pi.diff(v, 2)
chk("低減衰 L*pi=0", FPk/pi)
fx = F('f', x, v)
Lk = lambda q_: v*q_.diff(x) - Ux.diff(x)*q_.diff(v) + g*(kT*q_.diff(v, 2) - v*q_.diff(v))
chk("[d_v, A] = d_x", sp.diff(v*fx.diff(x) - Ux.diff(x)*fx.diff(v), v) - (v*fx.diff(x, v) - Ux.diff(x)*fx.diff(v, 2)) - fx.diff(x))
# 命題7.2
xt, vt = x, v
Qf = xt**2 + vt**2 + 2*eps*xt*vt
dQ = Qf.diff(x)*v + Qf.diff(v)*(-x - g*v)
chk("命題7.2 dQ/dt", dQ - (-2*eps*x**2 - 2*(g - eps)*v**2 - 2*eps*g*x*v))
# Hairer-Mattingly の比較式
bt, Rr, g0, ss = sp.symbols('beta R gamma0 s_', positive=True)
g1 = (2 + bt*g0*Rr)/(2 + bt*Rr)
chk("Harris 比較", sp.simplify(g1*(2 + bt*ss) - (2 + bt*g0*ss) - 2*bt*(ss - Rr)*(1 - g0)/(2 + bt*Rr)))
# MSH の Lyapunov 関数（交差項つき）: 調和・一般 U
VL = v**2/2 + Ux + g/2*x*v + g**2/4*x**2 + 1
LVL = Lk(VL)
chk("MSH: LV = -gamma v^2/2 - gamma x U'/2 + gamma kT", LVL - (-g*v**2/2 - g*x*Ux.diff(x)/2 + g*kT))

# ---------- OU: 固有関数・Poisson・KL ----------
Ds = D
for n in range(6):
    He = sp.expand(sp.hermite_prob(n, y)) if hasattr(sp, 'hermite_prob') else sp.expand(2**R(-n, 2)*sp.hermite(n, y/sp.sqrt(2)))
    ph = He.subs(y, x*sp.sqrt(th/D))
    if sp.simplify(D*ph.diff(x, 2) - th*x*ph.diff(x) + n*th*ph) != 0:
        bad += 1; print("NG OU eig", n)
print("OK  OU 固有値 n*theta (n=0..5)")
s2 = sg**2/(2*th)
LOU = lambda q_: -th*x*q_.diff(x) + sg**2/2*q_.diff(x, 2)
gauss = lambda e: sp.integrate(sp.expand(e)*sp.exp(-x**2/(2*s2)), (x, -sp.oo, sp.oo))/sp.sqrt(2*sp.pi*s2)
chk("Poisson f=x", LOU(x/th) + x)
chk("Poisson f=x^2", LOU(x**2/(2*th)) + x**2 - s2)
chk("sigma_f^2 (x^2)", gauss(sg**2*(x/th)**2) - sg**4/(2*th**3))
m0, v0 = sp.symbols('m v', positive=True)
KL = (v0 + m0**2 - 1 - sp.log(v0))/2
I = (v0 - 1)**2/v0 + m0**2
fl_ = lambda e: e.diff(m0)*(-m0) + e.diff(v0)*(-2*(v0 - 1))
chk("OU dKL/dt=-I", fl_(KL) + I)
chk("OU dI/dt=-2[(v-1)^2(1+v)/v^2+m^2]", fl_(I) + 2*((v0 - 1)**2*(1 + v0)/v0**2 + m0**2))

# ---------- 回転 OU ----------
Rm = sp.Matrix([[0, -1], [1, 0]])
xv = sp.Matrix([x, y])
piG = sp.exp(-(x**2 + y**2)/2)/(2*sp.pi)
bb = -(sp.eye(2) + om*Rm)*xv
Jv = bb*piG - sp.Matrix([piG.diff(x), piG.diff(y)])
chk("例7.7 J=-om R x pi", list(Jv + om*Rm*xv*piG))
r, phi = sp.symbols('r phi', positive=True)
ep = sp.simplify((Jv.T*Jv)[0]/piG)
epi = sp.integrate(sp.integrate(sp.simplify(ep.subs({x: r*sp.cos(phi), y: r*sp.sin(phi)}))*r, (r, 0, sp.oo)), (phi, 0, 2*sp.pi))
chk("例7.7 e_p=2 om^2", epi - 2*om**2)
# 演習6: a^{-1}B 対称 <=> Ba 対称（2次元一般）
b11, b12, b21, b22, q11, q12, q22 = sp.symbols('b11 b12 b21 b22 q11 q12 q22')
Bm, Am = sp.Matrix([[b11, b12], [b21, b22]]), sp.Matrix([[q11, q12], [q12, q22]])
e1 = (Am.inv()*Bm); e2 = Bm*Am
chk("演習6 (a^-1B反対称部)*det a ∝ (Ba反対称部)", sp.simplify((e1[0, 1] - e1[1, 0])*Am.det() - (e2[0, 1] - e2[1, 0])))
# 例6.4
tt, ss1 = sp.symbols('t s', positive=True)
cov = sp.Matrix([[sp.integrate((tt-ss1)**2, (ss1, 0, tt)), sp.integrate(tt-ss1, (ss1, 0, tt))], [sp.integrate(tt-ss1, (ss1, 0, tt)), tt]])
chk("例6.4 det=t^4/12", cov.det() - tt**4/12)
# ULA
h_, s0 = sp.symbols('h s0', positive=True)
vst = s0**2/(1 - h_/(2*s0**2))
chk("ULA 定常分散", (1 - h_/s0**2)**2*vst + 2*h_ - vst)
# 平均初到達時刻 命題10.2: G'(y)=e^{-U/D}
G = F('G', x)
Tp = -sp.exp(Ux/D)*G/D
chk("命題10.2", (D*Tp.diff(x) - Ux.diff(x)*Tp + 1).subs(G.diff(x), sp.exp(-Ux/D)))
# 熱半群 E exp(i(x+sqrt t Z)^2)
zz = sp.symbols('zz', real=True)
lam = 1 - 2*sp.I*tt
print("info 熱半群の式は数値側(e1_num)で確認")
# GBM の不変測度, 非可逆 OU の漸近分散
dt_ = sp.symbols('dl', real=True)
Dm = sp.diag(1, R(1, 5)); Jm = sp.Matrix([[0, 1], [-1, 0]])
for sgn in (1, -1):
    M = (sp.eye(2) + sgn*dt_*Jm)*Dm
    cv = M.T.inv()*sp.Matrix([0, 1])
    chk("§7.5 漸近分散 f=x2: 50/(1+delta^2)", 2*(cv.T*cv)[0] - 50/(1 + dt_**2))
    Mi = (sp.eye(2) + sgn*dt_*Jm)
    ci = Mi.T.inv()*sp.Matrix([0, 1])
    print("info 等方的 D=I: sigma_f^2(x2) =", sp.simplify(2*(ci.T*ci)[0]), " 固有値=", Mi.eigenvals())
print("NG件数 =", bad)
