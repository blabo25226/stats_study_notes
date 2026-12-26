"""第17章の本文と解答の数値・恒等式・有限の反例を確かめる（乱数は使わない）。

本文の式を写すだけでなく、差分法・有限要素法・数値積分など別の方法でも同じ値が出ることを調べる。
不一致があれば非0で終わる。
"""
import sys

import numpy as np
import scipy.linalg as sl
from scipy.integrate import quad, dblquad

FAIL = []


def check(name, cond):
    if not cond:
        FAIL.append(name)
    print(("ok  " if cond else "NG  ") + name)


def close(a, b, tol=1e-8):
    return np.all(np.abs(np.asarray(a) - np.asarray(b)) <= tol)


def fd1d(N, p=lambda x: 1 + 0 * x, b=0.0, q=lambda x: 0 * x, f=lambda x: 1 + 0 * x,
         left="D", right="D"):
    """(0,1) の P1 有限要素（係数は要素ごとに5点ガウス積分）。left/right は 'D' かロビン係数 kappa。"""
    h = 1.0 / N
    g, w = np.polynomial.legendre.leggauss(5)
    s, w = (g + 1) / 2, w / 2
    A = np.zeros((N + 1, N + 1))
    F = np.zeros(N + 1)
    phi = np.array([1 - s, s])
    d = np.array([-1.0, 1.0]) / h
    for e in range(N):
        x = e * h + h * s
        for i in range(2):
            F[e + i] += h * np.sum(w * f(x) * phi[i])
            for j in range(2):
                A[e + i, e + j] += h * np.sum(w * (p(x) * d[i] * d[j] + b * d[j] * phi[i]
                                                   + q(x) * phi[i] * phi[j]))
    free = np.ones(N + 1, bool)
    for end, bc in ((0, left), (N, right)):
        if bc == "D":
            free[end] = False
        else:
            A[end, end] += bc
    U = np.zeros(N + 1)
    U[free] = np.linalg.solve(A[np.ix_(free, free)], F[free])
    return np.linspace(0, 1, N + 1), U


# 冒頭の例：不連続な力
def u_load(x):
    return np.where(x <= 0.5, 3 * x / 8 - x ** 2 / 2, (1 - x) / 8)


x, U = fd1d(200, f=lambda x: (x < 0.5).astype(float))
check("load: FEM nodal values", close(U, u_load(x), 1e-10))
check("load: value 1/16 and slope -1/8 at 1/2",
      close(u_load(np.array(0.5)), 1 / 16) and close(3 / 8 - 0.5, -1 / 8))

# 例題: 係数が跳ぶ弦（境界値 0, 1）
N = 200
h = 1 / N
K = np.zeros((N + 1, N + 1))
for e in range(N):
    p = 1.0 if e < N / 2 else 2.0
    K[e:e + 2, e:e + 2] += p / h * np.array([[1, -1], [-1, 1]])
U = np.zeros(N + 1)
U[-1] = 1
U[1:-1] = np.linalg.solve(K[1:-1, 1:-1], -K[1:-1, -1])
x = np.linspace(0, 1, N + 1)
check("jump coefficient", close(U, np.where(x <= 0.5, 4 * x / 3, 2 / 3 + 2 * (x - 0.5) / 3), 1e-10))

# 反例: エルミート性を外す
x, U = fd1d(400, b=1.0)
exact = x - (np.exp(x) - 1) / (np.e - 1)
check("-u''+u'=1 exact solution", close(U, exact, 1e-5))
check("minimizer of J differs", np.max(np.abs(x * (1 - x) / 2 - exact)) > 1e-3)


# 例題: 共鳴
def up(t):
    return -t * np.sin(np.pi * t) / (2 * np.pi)


t = np.linspace(0.05, 0.95, 19)
d = 1e-4
res = -(up(t + d) - 2 * up(t) + up(t - d)) / d ** 2 - np.pi ** 2 * up(t) - np.cos(np.pi * t)
check("resonance particular solution", np.max(np.abs(res)) < 1e-5)
check("resonance condition cos", abs(quad(lambda t: np.cos(np.pi * t) * np.sin(np.pi * t), 0, 1)[0]) < 1e-12)
check("resonance condition 1", close(quad(lambda t: np.sin(np.pi * t), 0, 1)[0], 2 / np.pi))

# 例題: 長方形の固有値（差分法と比較）と試行関数
check("Rayleigh x(1-x) = 10", close(quad(lambda t: (1 - 2 * t) ** 2, 0, 1)[0]
                                    / quad(lambda t: (t * (1 - t)) ** 2, 0, 1)[0], 10))


def lap1(n, L):
    h = L / (n + 1)
    return (2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)) / h ** 2


a_, b_ = 1.0, 0.7
ev = np.linalg.eigvalsh(np.kron(lap1(60, a_), np.eye(60)) + np.kron(np.eye(60), lap1(60, b_)))[:3]
th = sorted(np.pi ** 2 * (j ** 2 / a_ ** 2 + k ** 2 / b_ ** 2) for j in range(1, 6) for k in range(1, 6))[:3]
check("rectangle eigenvalues", close(ev / np.array(th), 1, 3e-3))

# ガレルキンの反例
A = np.array([[0.0, 1], [1, 0]])
check("Galerkin cex: invertible, not coercive", abs(np.linalg.det(A)) == 1 and np.array([1, 0]) @ A @ np.array([1, 0]) == 0)

# 例題: 1個の基底
x, U = fd1d(2)
check("one hat: c=1/8", close(U[1], 1 / 8))
err = 2 * quad(lambda t: (0.5 - t - 0.25) ** 2, 0, 0.5)[0]
check("one hat: H1 error^2 = 1/48", close(err, 1 / 48))

# 補間の不等式（いくつかの関数で）
for fun, d1, d2 in ((lambda t: np.sin(3 * t), lambda t: 3 * np.cos(3 * t), lambda t: -9 * np.sin(3 * t)),
                    (lambda t: t ** 4, lambda t: 4 * t ** 3, lambda t: 12 * t ** 2)):
    n = 7
    h = 1 / n
    e1 = sum(quad(lambda t: (d1(t) - (fun((j + 1) * h) - fun(j * h)) / h) ** 2, j * h, (j + 1) * h)[0] for j in range(n))
    u2 = quad(lambda t: d2(t) ** 2, 0, 1)[0]
    check("interpolation H1 bound", np.sqrt(e1) <= h / np.pi * np.sqrt(u2))

# 凹角の関数
al = 2 / 3
om = np.pi / al
check("grad s integral", close(om * quad(lambda r: al ** 2 * r ** (2 * al - 1), 0, 1)[0], al * om / 2))


def chi(r):
    if r <= 0.5:
        return 1.0
    if r >= 0.75:
        return 0.0
    s = (r - 0.5) / 0.25
    a, b = np.exp(-1 / (1 - s)), np.exp(-1 / s)
    return a / (a + b)


def u_c(x, y):
    r = np.hypot(x, y)
    th = np.mod(np.arctan2(y, x), 2 * np.pi)
    return chi(r) * r ** al * np.sin(al * th)


for r, th in ((0.6, 1.0), (0.65, 3.5), (0.3, 2.0)):
    x0, y0 = r * np.cos(th), r * np.sin(th)
    d = 1e-4
    lap = (u_c(x0 + d, y0) + u_c(x0 - d, y0) + u_c(x0, y0 + d) + u_c(x0, y0 - d) - 4 * u_c(x0, y0)) / d ** 2
    e = 1e-4
    c1 = (chi(r + e) - chi(r - e)) / (2 * e)
    c2 = (chi(r + e) - 2 * chi(r) + chi(r - e)) / e ** 2
    f = -(c2 + (1 + 2 * al) / r * c1) * r ** al * np.sin(al * th)
    check(f"corner: -Laplacian formula r={r}", abs(-lap - f) < 1e-3 * (1 + abs(f)))


def s_(x, y):
    return (x + 1j * y) ** al


x0, y0, d = 0.2, 0.3, 1e-4
S = lambda x, y: s_(x, y).imag
Hxx = (S(x0 + d, y0) - 2 * S(x0, y0) + S(x0 - d, y0)) / d ** 2
Hyy = (S(x0, y0 + d) - 2 * S(x0, y0) + S(x0, y0 - d)) / d ** 2
Hxy = (S(x0 + d, y0 + d) - S(x0 + d, y0 - d) - S(x0 - d, y0 + d) + S(x0 - d, y0 - d)) / (4 * d * d)
r = np.hypot(x0, y0)
check("Hessian norm sqrt2 a(1-a) r^(a-2)",
      close(np.sqrt(Hxx ** 2 + Hyy ** 2 + 2 * Hxy ** 2), np.sqrt(2) * al * (1 - al) * r ** (al - 2), 1e-4))

# 最大値原理の反例（c>=0, M<0）
xs = np.linspace(0, 1, 101)
ex = -np.cosh(xs - 0.5) / np.cosh(0.5)
x, U = fd1d(100, q=lambda x: 1 + 0 * x, f=lambda x: 0 * x)
A_, = (None,)
Nn = 200
x = np.linspace(0, 1, Nn + 1)
L = lap1(Nn - 1, 1.0) + np.eye(Nn - 1)
rhs = np.zeros(Nn - 1)
rhs[0] = rhs[-1] = -Nn ** 2
V = np.linalg.solve(L, rhs)
check("-u''+u=0, u=-1 on boundary", close(V, -np.cosh(x[1:-1] - 0.5) / np.cosh(0.5), 1e-4))
check("max exceeds boundary value", V.max() > -1)

# 非可逆の例: a0(u,pv)=a(u,v), 反エルミート性, 重みなしの非強圧性
R, kap, lam = 3.0, 1.7, 0.0
g, w = np.polynomial.legendre.leggauss(60)
g, w = R * g, R * w
X, Y = np.meshgrid(g, g, indexing="ij")
W = np.outer(w, w)
k = np.pi / (2 * R)
p = np.exp(-(X ** 2 + Y ** 2) / 2)


def sm(mx, my, phase):
    sx, cx = np.sin(mx * k * (X + R)), np.cos(mx * k * (X + R))
    sy, cy = np.sin(my * k * (Y + R)), np.cos(my * k * (Y + R))
    ph = np.exp(1j * phase * X)
    u = sx * sy * ph
    return u, (mx * k * cx * sy + 1j * phase * sx * sy) * ph, mx * 0 + my * k * sx * cy * ph


u, ux, uy = sm(1, 2, 0.3)
v, vx, vy = sm(2, 1, -0.5)
B = lambda u_, ux_, uy_, v_: np.sum(W * p * (-Y * ux_ + X * uy_) * np.conj(v_))
check("skew-Hermitian first order term", abs(B(u, ux, uy, v) + np.conj(B(v, vx, vy, u))) < 1e-9)
a_w = np.sum(W * p * (ux * np.conj(vx) + uy * np.conj(vy) + lam * u * np.conj(v))) - kap * B(u, ux, uy, v)
pv = p * v
pvx, pvy = p * (vx - X * v), p * (vy - Y * v)
b1, b2 = X - kap * (-Y), Y - kap * X
a_0 = np.sum(W * (ux * np.conj(pvx) + uy * np.conj(pvy) + (b1 * ux + b2 * uy) * np.conj(pv) + lam * u * np.conj(pv)))
check("a0(u,pv)=a(u,v)", abs(a_w - a_0) < 1e-9)
u, ux, uy = sm(1, 1, 0.0)
re0 = np.sum(W * (np.abs(ux) ** 2 + np.abs(uy) ** 2 + ((X + kap * Y) * ux + (Y - kap * X) * uy) * np.conj(u))).real
gr = np.sum(W * (np.abs(ux) ** 2 + np.abs(uy) ** 2))
l2 = np.sum(W * np.abs(u) ** 2)
check("Re a0 = |grad|^2 - |u|^2 (lambda=0)", close(re0, gr - l2, 1e-9))
check("not coercive for R>pi/sqrt2", R > np.pi / np.sqrt(2) and re0 < 0)

# 演習 A3, A4
u3 = lambda t: -t ** 3 / 6 + t ** 2 / 4 - 1 / 24
check("A3 mean zero", abs(quad(u3, 0, 1)[0]) < 1e-12)
x, U = fd1d(400, f=lambda x: x - 0.5, left=1e-9, right=1e-9)
U -= np.trapz(U, x)
check("A3 Neumann solution", close(U, u3(x), 1e-4))
c = quad(lambda t: np.sin(np.pi * t), 0, 1)[0] / quad(lambda t: (np.pi * np.cos(np.pi * t)) ** 2, 0, 1)[0]
check("A4 coefficient 4/pi^3", close(c, 4 / np.pi ** 3))
e2 = quad(lambda t: (0.5 - t - c * np.pi * np.cos(np.pi * t)) ** 2, 0, 1)[0]
check("A4 error 1/12-8/pi^4", close(e2, 1 / 12 - 8 / np.pi ** 4))

# 演習 B1, C2
for kp in (0.1, 1.0, 50.0):
    x, U = fd1d(100, left=kp, right=kp)
    check(f"B1 kappa={kp}", close(U, -x ** 2 / 2 + x / 2 + 1 / (2 * kp), 1e-8))
    x, U = fd1d(100, left=kp, right=0.0)
    check(f"C2 kappa={kp}", close(U, x - x ** 2 / 2 + 1 / kp, 1e-8))

# 演習 B3, C1
check("B3 integral -2/pi^2", close(quad(lambda t: (t - 0.5) * np.cos(np.pi * t), 0, 1)[0], -2 / np.pi ** 2))
m = quad(lambda t: np.exp(-t), 0, 1)[0]
m1 = quad(lambda t: t * np.exp(-t), 0, 1)[0]
fc = lambda t: t - m1 / m                     # int f e^{-x} = 0
G = lambda s: quad(lambda t: np.exp(-t) * fc(t), 0, s)[0]
check("C1 u'(1)=0", abs(np.e * G(1.0)) < 1e-10)
up_ = lambda s: -np.exp(s) * G(s)
for s in (0.3, 0.7):
    d = 1e-4
    check("C1 equation", abs(-(up_(s + d) - up_(s - d)) / (2 * d) + up_(s) - fc(s)) < 1e-6)

# 演習 B5
n = 300
xx = np.linspace(0, 1, n + 2)[1:-1]
q = 5 * (np.sin(7 * xx) ** 2)
ev = np.linalg.eigvalsh(lap1(n, 1.0) + np.diag(q))[:5]
ev0 = np.linalg.eigvalsh(lap1(n, 1.0))[:5]
check("B5 monotonicity", np.all(ev >= ev0 - 1e-9) and np.all(ev <= ev0 + 5 + 1e-9))

# 演習 B7
fk = lambda j: quad(lambda t: (1.0 if t < 0.3 else -2.0) * np.sqrt(2) * np.sin(j * np.pi * t), 0, 1, points=[0.3])[0]
coef = np.array([fk(j) for j in range(1, 60)])
nf2 = 0.3 + 4 * 0.7
for Nn in (1, 3, 8):
    err = sum(coef[j - 1] ** 2 / (j * np.pi) ** 2 for j in range(Nn + 1, 60))
    check(f"B7 bound N={Nn}", err <= nf2 / ((Nn + 1) * np.pi) ** 2)

# 演習 C4
n = 12
h = 1 / n
K = (2 * np.eye(n - 1) - np.eye(n - 1, k=1) - np.eye(n - 1, k=-1)) / h
M = (4 * np.eye(n - 1) + np.eye(n - 1, k=1) + np.eye(n - 1, k=-1)) * h / 6
lam_h = sl.eigh(K, M, eigvals_only=True)
j = np.arange(1, n)
formula = 6 * (1 - np.cos(j * np.pi * h)) / (h ** 2 * (2 + np.cos(j * np.pi * h)))
check("C4 eigenvalues", close(lam_h, formula, 1e-7))
check("C4 upper bounds", np.all(formula >= (j * np.pi) ** 2))

# 演習 C5（フーリエの側で同じ恒等式）
xi = np.linspace(-40, 40, 4001)
fh = np.exp(-(xi - 1) ** 2 / 3)
uh = fh / (xi ** 2 + 1)
check("C5 identity", close(np.sum((xi ** 4 + 2 * xi ** 2 + 1) * uh ** 2), np.sum(fh ** 2), 1e-8))

# 演習 B8: 可積分になる p の境
al = 2 / 3
check("B8 threshold", close(2 / (2 - al), 1.5) and (al - 2) * 1.49 + 1 > -1 and (al - 2) * 1.51 + 1 < -1)

# 演習 B6: 単位球（n=2）で -ΔT=2 の解は (1-r^2)/2 に等しい（球のときは等号）
rr = np.linspace(0.1, 0.9, 9)
Tb = lambda r: (1 - r ** 2) / 2
d = 1e-4
lapT = (Tb(rr + d) - 2 * Tb(rr) + Tb(rr - d)) / d ** 2 + (Tb(rr + d) - Tb(rr - d)) / (2 * d * rr)
check("B6 barrier", close(-lapT, 2, 1e-5))

# 演習 D1: M = sqrt(eps^2 + 1/(4 pi^2))（P1 の離散化）、特性根の符号は h=2eps で変わる
N = 300
I1 = np.eye(N - 1)
S = N * (2 * I1 - np.eye(N - 1, k=1) - np.eye(N - 1, k=-1))
C = 0.5 * (np.eye(N - 1, k=1) - np.eye(N - 1, k=-1))
Li = np.linalg.inv(np.linalg.cholesky(S))
for eps in (0.1, 0.001):
    Md = np.linalg.norm(Li @ (eps * S + C) @ Li.T, 2)
    check(f"D1 M eps={eps}", close(Md, np.sqrt(eps ** 2 + 1 / (4 * np.pi ** 2)), 1e-4))
for ratio in (0.5, 1.8, 2.2, 10.0):
    P = ratio / 2
    r = max(np.roots([1 / ratio - 0.5, -2 / ratio, 1 / ratio + 0.5]), key=lambda z: abs(z - 1))
    check(f"D1 root h/eps={ratio}", close(r, (1 + P) / (1 - P), 1e-8) and (r.real < 0) == (ratio > 2))

# 例: -u''+beta u'=0 の解は境界の値の間にある
xs = np.linspace(0, 1, 101)
for beta in (-10.0, 3.0, 30.0):
    um = np.expm1(beta * xs) / np.expm1(beta)
    check(f"max example beta={beta}", um.min() >= 0 and um.max() <= 1 + 1e-12 and np.all(np.diff(um) > 0))

# 平均の脱出時間
x, U = fd1d(10, p=lambda x: 0.5 + 0 * x)
check("mean exit time x(1-x)", close(U, x * (1 - x), 1e-10))

if FAIL:
    print("FAILED:", FAIL)
    sys.exit(1)
print("all checks passed")
