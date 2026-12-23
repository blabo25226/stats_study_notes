# 査読用: 設計書R1の記号計算とマスター方程式の照合
import sympy as sp, numpy as np, mpmath as mp
def h(s): print("\n##", s)
x, y, t, th, D, k, m, s, nu, e = sp.symbols('x y t theta D kappa m sigma nu epsilon', positive=True)

h("OU固有関数")
z = sp.symbols('z')
He = lambda n, q: sp.expand(sp.exp(q**2/2)*(-1)**n*sp.diff(sp.exp(-z**2/2), z, n).subs(z, q)) if n else sp.Integer(1)
X = sp.symbols('X', real=True)
for n in range(1, 5):
    f = sp.simplify(He(n, X*sp.sqrt(th/D)))
    print(n, sp.simplify(-th*X*sp.diff(f, X)+D*sp.diff(f, X, 2)+n*th*f))
h("CIR固有関数")
for n in range(1, 4):
    al = 2*k*m/s**2-1; f = sp.assoc_laguerre(n, al, 2*k*x/s**2)
    print(n, sp.simplify(k*(m-x)*sp.diff(f, x)+s**2*x/2*sp.diff(f, x, 2)+n*k*f))
h("H_n = 2^{n/2}He_n(sqrt2 x)")
for n in range(1, 5): print(sp.simplify(sp.hermite(n, X)-sp.sqrt(2)**n*He(n, sp.sqrt(2)*X)))
h("SL形: Lf=(1/ps)(a/2 ps f')'")
b, a, f = [sp.Function(c)(x) for c in 'baf']; ps = sp.Function('p')(x)
expr = sp.diff(a/2*ps*sp.diff(f, x), x)/ps
expr = expr.subs(sp.diff(ps, x), ps*(2*b/a-sp.diff(a, x)/a)); print(sp.simplify(expr-(b*sp.diff(f, x)+a/2*sp.diff(f, x, 2))))
h("Cole-Hopf")
ph = 1+sp.exp(-x+nu*t)+3*sp.exp(-2*x+4*nu*t); u = -2*nu*sp.diff(ph, x)/ph
print(sp.simplify(sp.diff(ph, t)-nu*sp.diff(ph, x, 2)), sp.simplify(sp.diff(u, t)+u*sp.diff(u, x)-nu*sp.diff(u, x, 2)))
h("衝撃波速度")
ul, ur = sp.symbols('ul ur'); print(sp.factor((sp.Rational(2, 3)*(ul**3-ur**3))/(ul**2-ur**2)))
h("Schnakenberg")
U, V, A, B, d = sp.symbols('U V A B d'); F = A-U+U**2*V; G = B-U**2*V
J = sp.Matrix([F, G]).jacobian([U, V]).subs({U: 1, V: sp.Rational(9, 10)}); print(J, J.det(), J.trace(), 40*J[0, 0]+J[1, 1], 2*sp.sqrt(40.*J.det()))
h("w=y+cx^2")
aa, c = sp.symbols('a c'); print(sp.solve(sp.expand(-y-x**2+2*aa*c*x**2+(y+c*x**2)).coeff(x, 2), c))
h("Toggle alpha=2: 縮約の3次係数（supercritical か）")
al, xi = sp.symbols('alpha xi')
g = lambda q: al/(1+q**2)
# 合成写像 F(x)=g(g(x))-x at x*=1, alpha=2
Fx = sp.series((g(g(1+xi))-1-xi).subs(al, 2), xi, 0, 4).removeO(); print(sp.expand(Fx))
xsol = [r for r in np.roots([1, 0, 1, -2.1]) if abs(r.imag) < 1e-9]
import itertools
from scipy.optimize import fsolve
for av in (1.9, 2.1, 3.):
    sols = set()
    for p, q in itertools.product(np.linspace(0.05, 3.5, 25), repeat=2):
        r, _, ok, _ = fsolve(lambda v: [av/(1+v[1]**2)-v[0], av/(1+v[0]**2)-v[1]], [p, q], full_output=True)
        if ok == 1: sols.add((round(r[0], 5), round(r[1], 5)))
    print(av, sorted(sols))
h("共鳴: 流れの厳密解")
x0, y0 = sp.symbols('x0 y0'); xs = (x0+t*y0**2)*sp.exp(2*t); ys = y0*sp.exp(t); print(sp.simplify(sp.diff(xs, t)-2*xs-ys**2))
h("サドルノード障壁"); print(sp.simplify((-(X**3)/3+e*X).subs(X, sp.sqrt(e))-(-(X**3)/3+e*X).subs(X, -sp.sqrt(e))))
h("telegraph: 式とマスター方程式")
def pm(n, a, b, L): return mp.mpf(L)**n/mp.factorial(n)*mp.rf(a, n)/mp.rf(a+b, n)*mp.hyp1f1(a+n, a+b+n, -L)
a_, b_, L = .7, 1.6, 12.; N = 90
Q = np.zeros((2*N, 2*N))  # state (g,n): idx g*N+n, g=1 on; gamma=1
for n in range(N):
    Q[N+n, n] += a_; Q[n, n] -= a_; Q[n, N+n] += b_; Q[N+n, N+n] -= b_
    if n+1 < N: Q[N+n+1, N+n] += L; Q[N+n, N+n] -= L
    if n > 0:
        for gg in (0, 1): Q[gg*N+n-1, gg*N+n] += n; Q[gg*N+n, gg*N+n] -= n
M = Q.copy(); M[0] = 1; r = np.zeros(2*N); r[0] = 1; p = np.linalg.solve(M, r); q = p[:N]+p[N:]
print(max(abs(q[n]-float(pm(n, a_, b_, L))) for n in range(40)))
h("Itoドリフト変換 vs 共変: Stratonovichがベクトル（1次元で確認）")
bb, ss, phi = [sp.Function(n_)(x) for n_ in ('b', 's', 'phi')]
bS = bb-sp.diff(ss, x)*ss/2; p1 = sp.diff(phi, x)
bt = bb*p1+ss**2*sp.diff(phi, x, 2)/2; st = ss*p1
# d st/dy = (d st/dx)/phi'
print(sp.simplify(bt-(st*sp.diff(st, x)/p1)/2-bS*p1))
h("極座標: Brown運動の動径"); r_, tt = sp.symbols('r t', positive=True); X1, X2 = sp.symbols('x1 x2', positive=True)
R = sp.sqrt(X1**2+X2**2); print(sp.simplify((sp.diff(R, X1, 2)+sp.diff(R, X2, 2))/2-1/(2*R)))
h("初到達時刻のLaplace変換、cos"); q = sp.symbols('q', positive=True)
print(mp.quad(lambda T: mp.exp(-.7*T)*1.3/mp.sqrt(2*mp.pi*T**3)*mp.exp(-1.3**2/(2*T)), [0, .1, 1, 5, 50, mp.inf]), mp.exp(-1.3*mp.sqrt(1.4)))
h("Poissonの和公式（正規化）"); S = 1.7
print(mp.nsum(lambda n: mp.exp(-n*n/(2*S)), [-mp.inf, mp.inf]), mp.nsum(lambda n: mp.sqrt(2*mp.pi*S)*mp.exp(-S*(2*mp.pi*n)**2/2), [-mp.inf, mp.inf]))
