"""第11章（二次形式とフリードリヒス拡張、摂動）の本文と演習の解答の検算。

使い方:
    PYTHONIOENCODING=utf-8 python check_ch11.py    # 不一致なら非0で終了

乱数は使わない。有限個の点・関数・基底での計算は、一般の主張の証明ではない。証明は本文にある。
"""
import numpy as np
import sympy as sp
from numpy.polynomial import legendre as L
import mpmath as mp
from scipy.integrate import quad, dblquad
from scipy.linalg import eigh, eigh_tridiagonal
from scipy.optimize import brentq

PI = np.pi


def ok(name):
    print(f"ok  {name}")


def close(a, b, tol=1e-8):
    assert abs(a - b) <= tol * max(1.0, abs(b)), (a, b)


def I(f, a=0.0, b=1.0, **kw):
    return quad(f, a, b, limit=400, epsabs=1e-13, epsrel=1e-12, **kw)[0]


# ---- 反例11.3: u_n = max(0,1-nx) ----
for n in (2, 10, 100):
    close(I(lambda x: (1 - n * x) ** 2, 0, 1 / n), 1 / (3 * n))
ok("cex delta: ||u_n||^2 = 1/(3n), u_n(0)=1")

# ---- 補題11.14: 点の値の評価 ----
funcs = [
    (lambda x: 1 + 0 * x, lambda x: 0 * x),
    (lambda x: x, lambda x: 1 + 0 * x),
    (lambda x: np.exp(-8 * x), lambda x: -8 * np.exp(-8 * x)),
    (lambda x: np.cos(5 * x), lambda x: -5 * np.sin(5 * x)),
    (lambda x: (x - 0.3) ** 3, lambda x: 3 * (x - 0.3) ** 2),
]
for u, du in funcs:
    nu = np.sqrt(I(lambda x: u(x) ** 2))
    nd = np.sqrt(I(lambda x: du(x) ** 2))
    for c in np.linspace(0, 1, 11):
        assert u(c) ** 2 <= nu**2 + 2 * nu * nd + 1e-10
ok("trace inequality")

# ---- ロビン形式の最小固有値: ルジャンドル基底のガレルキン法と公式 ----
N = 24
xg, wg = L.leggauss(60)
xq, wq = (xg + 1) / 2, wg / 2
basis = [L.Legendre.basis(j) for j in range(N)]
P = np.array([p(xg) for p in basis])
dP = np.array([2 * p.deriv()(xg) for p in basis])
M = (P * wq) @ P.T
K = (dP * wq) @ dP.T
v0 = np.array([p(-1.0) for p in basis])
v1 = np.array([p(1.0) for p in basis])


def robin_formula(al):
    if al > 0:
        k = brentq(lambda k: k * np.tan(k / 2) - al, 1e-9, PI - 1e-9)
        return k * k
    k = brentq(lambda k: k * np.tanh(k / 2) + al, 1e-9, 60)
    return -k * k


for al in (-6.0, -3.0, -1.0, -0.2, 0.5, 3.0, 50.0):
    A = K + al * (np.outer(v0, v0) + np.outer(v1, v1))
    close(eigh(A, M, eigvals_only=True)[0], robin_formula(al), 1e-7)
    if al < -2:  # 反対称な解の固有値は対称な解より上
        ko = brentq(lambda k: k / np.tanh(k / 2) + al, 1e-9, 60)
        assert -ko * ko > robin_formula(al)
assert PI**2 - robin_formula(1e4) < 0.02
ok("Robin lowest eigenvalue (both ends)")

# 演習B1: 片端のロビン alpha=-1
k = brentq(lambda k: k * np.tanh(k) - 1, 0.5, 3)
close(eigh(K - np.outer(v0, v0), M, eigvals_only=True)[0], -k * k, 1e-7)
assert abs(k - 1.20) < 0.005 and abs(k * k - 1.44) < 0.005 and -k * k > -2
ok("B1: k tanh k = 1, -k^2 = %.4f" % (-k * k))

# 演習A1: u(0)=0, u'(1)=0
T = np.linalg.svd(v0[None, :])[2][1:].T  # u(0)=0 を満たす部分空間
ev = eigh(T.T @ K @ T, T.T @ M @ T, eigvals_only=True)
for n in (1, 2, 3):
    close(ev[n - 1], ((n - 0.5) * PI) ** 2, 1e-7)
ok("A1 mixed boundary eigenvalues")


# ---- ハーディ: 試験関数の比 ----
def chi(s):
    return np.exp(-1 / (1 - s * s)) if abs(s) < 1 else 0.0


def dchi(s):
    return -2 * s / (1 - s * s) ** 2 * chi(s) if abs(s) < 1 else 0.0


base = I(lambda s: dchi(s) ** 2, -1, 1) / I(lambda s: chi(s) ** 2, -1, 1)
for n in (1, 3, 10):
    num = I(lambda s: (dchi(s / n) / n - chi(s / n) / 2) ** 2, -n, n)
    den = I(lambda s: chi(s / n) ** 2, -n, n)
    close(num / den, 0.25 + base / n**2, 1e-8)
    num1 = I(lambda s: (dchi(s / n) / n + chi(s / n) / 2) ** 2, -n, n)  # 1次元
    close(num1 / den, 0.25 + base / n**2, 1e-8)
ok("Hardy ratio 1/4 + C/n^2 (3D radial and 1D)")

# 恒等式 ||grad u + x u/(2r^2)||^2 = ||grad u||^2 - 1/4 ||u/r||^2 （非球対称な u）
r, th = sp.symbols("r th", positive=True)
g = sp.exp(-((r - 2) ** 2))
u = g * (1 + sp.cos(th) * r / 2)
ur, ut = sp.diff(u, r), sp.diff(u, th) / r
exprs = [(ur + u / (2 * r)) ** 2 + ut**2, ur**2 + ut**2 - u**2 / (4 * r**2)]
vals = []
for e in exprs:
    f = sp.lambdify((r, th), e * r**2 * sp.sin(th), "numpy")
    # g は r=0 で 0 でないが、(r^2 |u|^2/r) の境界項は r->0 で消える
    vals.append(dblquad(lambda rr, t: f(rr, t), 0, PI, 1e-9, 12, epsabs=1e-12, epsrel=1e-12)[0])
close(vals[0], vals[1], 1e-8)
ok("3D Hardy identity")

# 尺度変換の指数（演習A4）
k_, n_ = sp.symbols("k n", positive=True)
assert sp.simplify(k_**5 * k_**-3 - k_**2) == 0 and sp.simplify(k_**3 * k_**2 * k_**-3 - k_**2) == 0
ok("scaling exponents")


# ---- 例題11.2: sup|u|^2 <= eps^2/2 ||Au||^2 + (3/2+1/eps)||u||^2 ----
xs = np.linspace(0, 1, 4001)
for coeff in ([1], [0, 1], [1, 0, -1 / 9], [1, 0.5, 0.25, 0.125], [0] * 9 + [1]):
    c = np.array(coeff, float)
    m = np.arange(1, len(c) + 1)
    uu = np.sqrt(2) * (c[:, None] * np.sin(PI * m[:, None] * xs)).sum(0)
    n2, a2 = (c**2).sum(), (c**2 * (PI * m) ** 4).sum()
    for eps in (0.01, 0.1, 1.0, 10.0):
        assert (uu**2).max() <= eps**2 / 2 * a2 + (1.5 + 1 / eps) * n2
assert abs(I(lambda x: x**-0.5) - 2) < 1e-6
ok("L^2 potential bound")

# ---- 演習A3 ----
n = np.arange(1, 10**5, dtype=float)
for eps in (1e-3, 0.1, 1.0):
    assert np.all(n <= eps * n**2 + 1 / (4 * eps) + 1e-12)
ok("A3 relative bound")

# ---- 演習B3: u = e^{ix/2} sin(n pi x) は -u''+iu' の固有関数 ----
x = sp.symbols("x", real=True)
m = sp.symbols("m", integer=True, positive=True)
u = sp.exp(sp.I * x / 2) * sp.sin(m * sp.pi * x)
res = -sp.diff(u, x, 2) + sp.I * sp.diff(u, x) - ((m * sp.pi) ** 2 - sp.Rational(1, 4)) * u
assert sp.simplify(res) == 0
ok("B3 eigenfunctions")

# ---- 演習C1: デルタ相互作用 ----
for g_ in (-0.5, -2.0, -5.0):
    kap = -g_ / 2
    nu2 = 2 * I(lambda t: np.exp(-2 * kap * t), 0, np.inf)
    nd2 = kap**2 * nu2
    close((nd2 + g_) / nu2, -g_**2 / 4, 1e-8)
    close(1.0, np.sqrt(nu2 * nd2), 1e-8)  # |u(0)|^2 <= ||u|| ||u'|| は等号
ok("C1 delta interaction")

# ---- 定理11.24: <Lf,g> - <f,Lg> = int J (f' g - f g') ----
a = 2 + sp.sin(x)
b = sp.cos(2 * x) - x / 3
p = sp.exp(-(x**2) / 2)
J = b * p - sp.diff(a * p, x) / 2
f = sp.exp(-((x - 1) ** 2))
h = sp.exp(-2 * (x + sp.Rational(1, 2)) ** 2) * (1 + x)
Lop = lambda v: b * sp.diff(v, x) + a * sp.diff(v, x, 2) / 2
lhs = sp.lambdify(x, (Lop(f) * h - f * Lop(h)) * p, "numpy")
rhs = sp.lambdify(x, J * (sp.diff(f, x) * h - f * sp.diff(h, x)), "numpy")
close(I(lhs, -12, 12), I(rhs, -12, 12), 1e-9)
# J=0 のとき L^*(p h) = p L h
b0 = sp.diff(a * p, x) / (2 * p)
w = p * h
Lstar = -sp.diff(b0 * w, x) + sp.diff(a * w, x, 2) / 2
pLh = p * (b0 * sp.diff(h, x) + a * sp.diff(h, x, 2) / 2)
for t in (-1.3, 0.0, 0.7, 2.0):
    close(float((Lstar - pLh).subs(x, t).evalf(30)), 0.0, 1e-12)
# OU
th_, sg = sp.symbols("theta sigma", positive=True)
pou = sp.exp(-th_ * x**2 / sg**2)
assert sp.simplify(-th_ * x * pou - sp.diff(sg**2 * pou, x) / 2) == 0
ok("symmetry identity, Fokker-Planck relation, OU")

# 2次元の回転の例: 2c ∫ (Rx·∇x1) x2 dπ = -2c
y = sp.symbols("y", real=True)
phi = sp.exp(-(x**2 + y**2) / 2) / (2 * sp.pi)
Rx = (-y, x)
val = sp.integrate(sp.integrate(Rx[0] * y * phi, (x, -sp.oo, sp.oo)), (y, -sp.oo, sp.oo))
assert sp.simplify(val + 1) == 0
ok("2D rotation: difference = -2c")

# ---- 演習B6, C5: 基底状態変換 ----
U = sp.Function("U")(x)
G = sp.Function("G")(x)
fm = sp.exp(U / 2) * G
lhs = sp.exp(-U / 2) * (-sp.diff(fm, x, 2) + sp.diff(U, x) * sp.diff(fm, x))
rhs = -sp.diff(G, x, 2) + (sp.diff(U, x) ** 2 / 4 - sp.diff(U, x, 2) / 2) * G
assert sp.simplify(lhs - rhs) == 0
assert sp.simplify(x**2 / 4 - sp.Rational(1, 2) - (sp.diff(x**2 / 2, x) ** 2 / 4 - sp.diff(x**2 / 2, x, 2) / 2)) == 0
pq = sp.exp(-(x**4) / 4)
assert sp.simplify(sp.diff(2 * pq, x) / 2 - (-(x**3)) * pq) == 0
ok("ground state transformation, B6")

# 例題（OU の固有関数）と命題（エネルギー最小化の反例）
kap = sg**2 / (2 * th_)
for f_, lam in ((x, th_), (x**2 - kap, 2 * th_)):
    assert sp.simplify(th_ * x * sp.diff(f_, x) - sg**2 / 2 * sp.diff(f_, x, 2) - lam * f_) == 0
# ノイマン形式で f=1: E(t) = q[t]/2 - <f,t> = -t
for t_ in (0.5, 3.0, 100.0):
    close(0.5 * I(lambda y_: 0.0) - I(lambda y_: 1.0 * t_), -t_)
# |x-1/2|^{-3/2} は可積分でない: 打ち切った積分が発散する
vals = [2 * I(lambda t: t**-1.5, d, 0.5) for d in (1e-2, 1e-4, 1e-6)]
assert vals[1] > 9 * vals[0] and vals[2] > 9 * vals[1]
ok("OU eigenfunctions, nonintegrability of |x-1/2|^{-3/2}")

# 演習D1: r=e^s, u=r^{1/2} w
s, c = sp.symbols("s c", real=True)
W = sp.Function("W")
r_ = sp.symbols("r", positive=True)
u = sp.sqrt(r_) * W(sp.log(r_))
e = (-sp.diff(u, r_, 2) - c * u / r_**2) * r_ ** sp.Rational(3, 2)
e = sp.simplify(e.subs(r_, sp.exp(s)).doit())
target = -sp.diff(W(s), s, 2) + (sp.Rational(1, 4) - c) * W(s)
assert sp.simplify(e - target) == 0
ok("D1 change of variables")

# 例（L^1 のポテンシャル）: V=|x-1/2|^{-3/4} は L^1（積分は 8*(1/2)^{1/4}）
close(2 * quad(lambda t: 1.0, 0, 0.5, weight="alg", wvar=(-0.75, 0))[0], 8 * 0.5**0.25)

# 命題の反例（a が有界でない）: int a f'^2 dπ = 1, f(∞) = sqrt(pi)/2, 上界は 0 へ
close(I(lambda t: np.exp(2 * t**2) * np.exp(-2 * t**2) * np.exp(-(t**2)) / np.sqrt(PI), -12, 12), 1.0)
close(I(lambda t: np.exp(-(t**2)), 0, 12), np.sqrt(PI) / 2)
assert 2 * 0.5 * np.sqrt(PI) * I(lambda t: np.exp(-(t**2)), 5, 12) < 1e-10
ok("L^1 potential, counterexample for unbounded a")

# 演習D1: (h,1) の最小固有値。s=log r の差分で Kw = lam e^{2s} w
from scipy.linalg import cholesky_banded, cho_solve_banded


def lam1(c_, h_, n_=4000):
    ds = -np.log(h_) / (n_ + 1)
    m2 = np.exp(2 * (np.log(h_) + ds * np.arange(1, n_ + 1)))
    d0 = 2 / ds**2 + 0.25 - c_
    off = -1 / ds**2
    if c_ > 0.25:  # 負の固有値: 対称化して最小固有値を直接求める
        inv = 1 / np.sqrt(m2)
        return eigh_tridiagonal(d0 * inv**2, off * inv[:-1] * inv[1:], select="i", select_range=(0, 0))[0][0]
    ab = np.zeros((2, n_))
    ab[0, 1:], ab[1] = off, d0
    ch = (cholesky_banded(ab), False)
    w = np.ones(n_)
    mu_ = 0.0
    for _ in range(500):  # 逆反復
        v = cho_solve_banded(ch, m2 * w)
        new = (v @ (m2 * w)) / (v @ (m2 * v))
        w = v / np.sqrt(v @ (m2 * v))
        if abs(new - mu_) < 1e-12 * abs(new):
            break
        mu_ = new
    return new


for c_, lim in ((0.2, 7.52), (0.25, 5.78)):
    nu_ = mp.sqrt(0.25 - c_)
    j2 = float(mp.findroot(lambda t: mp.besselj(nu_, t), 2.6) ** 2)
    assert abs(j2 - lim) < 0.005
    vals = [lam1(c_, h_) for h_ in (1e-2, 1e-4, 1e-6, 1e-10)]
    assert all(a_ > b_ > j2 - 1e-3 for a_, b_ in zip(vals, vals[1:])), vals
    if c_ == 0.2:
        assert abs(vals[-1] - j2) < 2e-3, vals
    else:  # c=1/4: 差 × log(1/h) がほぼ一定
        sc = [(v - j2) * np.log(1 / h_) for v, h_ in zip(vals, (1e-2, 1e-4, 1e-6, 1e-10))]
        assert 7 < min(sc) and max(sc) < 10, sc
for c_, z_ref, thr_ref, h_ok in ((0.5, 0.00229, 0.0019, 1e-4), (1.0, 0.0373, 0.027, 1e-3)):
    mu_ = mp.sqrt(c_ - 0.25)
    z0 = mp.findroot(lambda t: mp.re(mp.besselk(1j * mu_, t)), z_ref)
    assert abs(float(z0) / z_ref - 1) < 2e-3
    # z0 より大きい側に零点がない
    assert all(mp.re(mp.besselk(1j * mu_, z0 * (1 + mp.mpf(k_) / 20))) > 0 for k_ in range(1, 400))
    thr = float(mp.exp(-mp.pi / mu_))
    assert abs(thr / thr_ref - 1) < 0.02
    assert lam1(c_, 0.9 * thr) < 0 < lam1(c_, 1.1 * thr)
    for h_ in (h_ok, h_ok / 100):
        close(h_**2 * lam1(c_, h_) / float(z0) ** 2, -1.0, 2e-3)
ok("D1 limits: Bessel zeros, threshold exp(-pi/mu), -z0^2/h^2")
print("all checks passed")
