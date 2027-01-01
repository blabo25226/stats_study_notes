"""関数解析I 第3章「ヒルベルト空間」の検算。

目的    : 本文と解答に現れる数値、有限個で確かめられる反例、恒等式を再計算し、assert で判定する。
使い方  : python verify/check_ch03.py    （不一致なら非0で終了する）
乱数    : numpy.random.default_rng(20261226)。恒等式と不等式を無作為な点で調べる項目だけに使う。
許容誤差: 有理数と数式の計算は誤差0。浮動小数点（倍精度）の計算は各項目に書く。
離散化  : ギブス現象は n=4,16,64,256、ルジャンドル展開は N=9,39,159,639 の4段階で計算する。
注意    : ここで調べるのは有限次元に切った場合や有限個の点だけで、定理の証明の代わりにはならない。
"""
import math
import platform

import numpy as np
import sympy as sp
from scipy.integrate import quad
from scipy.special import sici

rng = np.random.default_rng(20261226)
done = []
x, y, t, b = sp.symbols("x y t beta", real=True)
R = sp.Rational


def ok(name):
    done.append(name)
    print(f"ok  {name}")


def ip(u, v):
    """第1変数について線形な内積"""
    return np.sum(u * np.conj(v), axis=-1)


def nrm(u):
    return np.sqrt(ip(u, u).real)


def I01(f):
    return sp.integrate(sp.expand(f), (x, 0, 1))


# ---------------------------------------------------------------- 3.1 節
u = rng.normal(size=(500, 6)) + 1j * rng.normal(size=(500, 6))
v = rng.normal(size=(500, 6)) + 1j * rng.normal(size=(500, 6))
assert np.allclose(nrm(u + v) ** 2, nrm(u) ** 2 + 2 * ip(u, v).real + nrm(v) ** 2, atol=1e-10)
lam = ip(u, v) / nrm(v) ** 2
assert np.allclose(nrm(u - lam[:, None] * v) ** 2, nrm(u) ** 2 - abs(ip(u, v)) ** 2 / nrm(v) ** 2, atol=1e-10)
assert np.allclose(nrm(u + v) ** 2 + nrm(u - v) ** 2, 2 * nrm(u) ** 2 + 2 * nrm(v) ** 2, atol=1e-10)
assert np.allclose(sum(1j**k * nrm(u + 1j**k * v) ** 2 for k in range(4)) / 4, ip(u, v), atol=1e-10)
ok("3.1 展開、射影の残差、中線定理、複素の偏極恒等式（第1変数線形の規約）")

for p in (1, 1.5, 3, 10):  # l^p, x=e1, y=e2
    lhs = 2 * 2 ** (2 / p)
    assert abs(lhs - 4) > 0.1
assert 2 * 2 ** (2 / 2) == 4 and 1**2 + 1**2 == 2 != 4  # p=2、p=∞
g = np.linspace(0, 1, 1001)
assert np.max(abs(g + (1 - g))) ** 2 + np.max(abs(g - (1 - g))) ** 2 == 2
ok("反例3.5 l^p と C[0,1] で中線定理が壊れる")

# ---------------------------------------------------------------- 3.2 節
P = lambda z: np.maximum(z, 0)
a1, a2, zz = rng.normal(size=(500, 5)), rng.normal(size=(500, 5)), abs(rng.normal(size=(500, 5)))
assert np.all(ip(a1 - P(a1), zz - P(a1)) <= 1e-12)
assert np.all(nrm(P(a1) - P(a2)) <= nrm(a1 - a2) + 1e-12)
ok("3.2 K=[0,∞)^n の射影の特徴づけと非拡大性")
for n, m in ((1, 2), (10, 11), (1000, 5000)):
    assert (1 + 1 / n) ** 2 + (1 + 1 / m) ** 2 > 2
ok("反例3.11 (1+1/n)e_n どうしの距離は sqrt2 より大きい")

# ---------------------------------------------------------------- 3.3 節
c1, c2 = sp.symbols("c1 c2")


def lin_fit(f):
    s = sp.solve([I01((f - c1 - c2 * x)), I01((f - c1 - c2 * x) * x)], [c1, c2])
    r = f - s[c1] - s[c2] * x
    return s[c1], s[c2], sp.simplify(sp.integrate(sp.expand(r**2), (x, 0, 1)))


assert lin_fit(x**2) == (R(-1, 6), 1, R(1, 180))
assert abs(1 / (6 * math.sqrt(5)) - 0.0745) < 5e-5
ok("例題3.1 x^2 の最良近似 x-1/6、誤差^2 1/180")
N = 12  # 反例(2)：w_j=2^{-j}e1-2^{-1}e_j は phi=0、直交するのは z_j=2^{1-j}z_1 だけ
W = sp.Matrix(N - 1, N, lambda i, k: R(1, 2 ** (i + 2)) if k == 0 else (-R(1, 2) if k == i + 1 else 0))
phi = sp.Matrix(N, 1, lambda k, _: R(1, 2 ** (k + 1)))
assert W * phi == sp.zeros(N - 1, 1)
ns = W.nullspace()
assert len(ns) == 1 and all(ns[0][k] / ns[0][0] == R(1, 2**k) for k in range(N))
X = sp.randMatrix(1, N, -5, 5, seed=3)
X[0] = -2 * sum(R(1, 2 ** (k + 1)) * X[k] for k in range(1, N))  # phi(X)=0 にする
assert X == -2 * sum((X[j - 1] * W[j - 2, :] for j in range(2, N + 1)), sp.zeros(1, N))
ok("反例3.15(2)・3.20 の w_j（長さ12で確認）")

# ---------------------------------------------------------------- 3.4 節
assert sp.integrate(x**2, (x, -sp.pi, sp.pi)) / (2 * sp.pi) == 2 * sp.pi**2 / 6
for k in (1, 2, 5):
    c = sp.integrate(x * sp.exp(-sp.I * k * x), (x, -sp.pi, sp.pi)) / (2 * sp.pi)
    assert sp.simplify(c - sp.I * (-1) ** k / k) == 0
ok("3.4 f=x のフーリエ係数と sum 1/k^2")
p = [sp.sqrt(R(1, 2)), sp.sqrt(R(3, 2)) * x, sp.sqrt(R(5, 2)) * (3 * x**2 - 1) / 2]
assert all(sp.integrate(sp.expand(p[i] * p[j]), (x, -1, 1)) == (i == j) for i in range(3) for j in range(3))
assert sp.integrate((x**2 - R(1, 3)) ** 2, (x, -1, 1)) == R(8, 45)
ok("例3.23 ルジャンドル多項式 p0,p1,p2")
for n in (1, 4, 25, 200):  # pi/4 の級数の余りは 1/(2n+1) 以下
    assert abs(sum((-1) ** j / (2 * j + 1) for j in range(n)) - math.pi / 4) <= 1 / (2 * n + 1)
tr = [sp.Integer(1) / sp.sqrt(2 * sp.pi)] + [h(k * x) / sp.sqrt(sp.pi) for k in (1, 2, 3) for h in (sp.cos, sp.sin)]
assert all(sp.integrate(tr[i] * tr[j], (x, -sp.pi, sp.pi)) == (i == j) for i in range(7) for j in range(i, 7))
ok("3.4 実数値の三角関数系の正規直交性（k<=3）と、pi/4 の級数の余り")

G = 2 / math.pi * sici(math.pi)[0]
assert abs(G - 1.17898) < 5e-6 and abs((G - 1) / 2 - 0.0895) < 5e-5
Sn = lambda n, z: 4 / math.pi * sum(np.sin((2 * j - 1) * z) / (2 * j - 1) for j in range(1, n + 1))
table = {4: (0.5627, 0.5642, 0.18423), 16: (0.2820, 0.2821, 0.17931),
         64: (0.1410, 0.1410, 0.17900), 256: (0.0705, 0.0705, 0.17898)}
prev = 4 / math.pi
for n, (e2, up, over) in table.items():
    err2 = 16 / math.pi * (math.pi**2 / 8 - sum(1 / (2 * j - 1) ** 2 for j in range(1, n + 1)))
    q = quad(lambda s: 2 * (1 - Sn(n, s)) ** 2, 0, math.pi, limit=4000, epsabs=1e-9)[0]
    assert abs(err2 - q) < 1e-6  # パーセバルの式と直接の数値積分
    assert math.sqrt(err2) < 2 / math.sqrt(math.pi * n)
    assert abs(math.sqrt(err2) - e2) < 5.1e-5 and abs(2 / math.sqrt(math.pi * n) - up) < 5.1e-5
    z = np.unique(np.concatenate([np.linspace(0, math.pi, 40001)[1:-1], [math.pi / (2 * n)]]))
    s = Sn(n, z)
    assert abs(z[s.argmax()] - math.pi / (2 * n)) < 1e-12 or abs(z[s.argmax()] - math.pi + math.pi / (2 * n)) < 1e-9
    top = Sn(n, math.pi / (2 * n))
    assert abs(top - 1 - over) < 5.1e-6 and G <= top <= prev + 1e-12 and s.min() > 0
    prev = top
    # 導関数の式と積分表示
    z0 = 0.7
    assert abs(4 / math.pi * sum(math.cos((2 * j - 1) * z0) for j in range(1, n + 1))
               - 2 / math.pi * math.sin(2 * n * z0) / math.sin(z0)) < 1e-10
    assert 1 - Sn(n, 1e-7) > 0.999
    # (ii) の一様評価（delta=0.3）
    d = 0.3
    zz2 = np.linspace(d, math.pi / 2, 4001)
    bound = 2 / math.pi / (2 * n) * (2 / math.sin(d) + math.pi / (2 * math.sin(d) ** 2))
    assert np.max(abs(Sn(n, zz2) - Sn(n, math.pi / 2))) <= bound
ok("命題3.24・表3.1 矩形波の L2 誤差、行き過ぎ、一様評価（n=4,16,64,256）")

# ---------------------------------------------------------------- 3.6, 3.7 節
assert sp.summation(R(1, 4) ** y, (y, 1, sp.oo)) == R(1, 3)
n_ = sp.symbols("n", positive=True)
assert sp.simplify(sp.integrate((1 - n_ * x) ** 2, (x, 0, 1 / n_)) - 1 / (3 * n_)) == 0
ok("例3.29・反例3.30 1/sqrt3 と 1/(3n)")
A = np.array([[1, 1], [0, 0]])
assert np.array_equal(A @ A, A) and abs(np.linalg.norm(A, 2) - math.sqrt(2)) < 1e-12
B = rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5))
Bs = B.conj().T
z1, z2 = u[:, :5], v[:, :5]
assert np.allclose(ip(z1 @ B.T, z2), ip(z1, z2 @ Bs.T), atol=1e-10)
assert abs(np.linalg.norm(Bs @ B, 2) - np.linalg.norm(B, 2) ** 2) < 1e-9
ok("3.7 斜めの射影、随伴の規約、|T*T|=|T|^2（5次の行列）")

# ---------------------------------------------------------------- 3.8 節
U = (x - (sp.exp(b * x) - 1) / (sp.exp(b) - 1)) / b
assert sp.simplify(-sp.diff(U, x, 2) + b * sp.diff(U, x) - 1) == 0 and U.subs(x, 0) == 0 and sp.simplify(U.subs(x, 1)) == 0
for bv in (0.5, 3, 10, 40):
    du = lambda s: (1 - bv * math.exp(bv * s) / math.expm1(bv)) / bv
    uu = lambda s: (s - math.expm1(bv * s) / math.expm1(bv)) / bv
    e1 = quad(lambda s: du(s) ** 2, 0, 1, limit=400)[0]
    assert abs(e1 - quad(uu, 0, 1, limit=400)[0]) < 1e-8 and math.sqrt(e1) <= 1 / math.sqrt(2)
ok("例題3.2 解の式、|u'|^2=<1,u>、評価 1/sqrt2（beta=0.5,3,10,40）")
S = np.diag(np.ones(19), -1)
M = np.eye(20) - S / 2
assert np.linalg.eigvalsh((M + M.T) / 2).min() >= 0.5 and np.linalg.norm(M, 2) <= 1.5
sol = np.linalg.solve(M, np.eye(20)[:, 0])
assert np.allclose(sol, 0.5 ** np.arange(20))
ok("反例3.37 (H1)（長さ20で C=3/2, alpha=1/2, 解 2^{-(k-1)}）")

J2 = np.array([[0.0, -1.0], [1.0, 0.0]])
f2 = np.array([1.0, 2.0])
pt = rng.normal(size=(2000, 2))
E2 = lambda q: 0.5 * np.sum((q @ (np.eye(2) + J2).T) * q, axis=-1) - q @ f2
assert np.all(E2(pt) >= E2(f2) - 1e-12) and np.linalg.norm(np.linalg.solve(np.eye(2) + J2, f2) - f2) > 0.1
ok("系3.36 の後の (H5) を外した例")

# ---------------------------------------------------------------- 演習
assert R(1, 25) <= R(1, 24) and R(1, 3) - R(1, 25) / R(1, 8) == R(1, 75) and R(1, 5) / R(1, 8) == R(8, 5)
assert sp.integrate(4 - 8 * x, (x, 0, R(1, 2))) == 1
ok("演習3.1")
w = np.array([2.0, 1.0]); pp = w / math.sqrt(5)
assert abs(np.linalg.norm(w - pp) - (math.sqrt(5) - 1)) < 1e-12
ok("演習3.2（(2) の距離）")
assert lin_fit(sp.sqrt(x)) == (R(4, 15), R(4, 5), R(1, 450)) and abs(1 / (15 * math.sqrt(2)) - 0.0471) < 5e-5
ok("演習3.3")
for k in (1, 2, 3):
    assert sp.simplify(sp.integrate(x**2 * sp.cos(k * x), (x, 0, sp.pi)) / sp.pi - R(2 * (-1) ** k, k**2)) == 0
assert sp.zeta(4) == sp.pi**4 / 90 == (sp.pi**4 / 5 - sp.pi**4 / 9) / 8
ok("演習3.4")
av = rng.normal(size=7) + 1j * rng.normal(size=7)
T = np.zeros((8, 8), complex)
for k in range(7):
    T[k, k + 1] = av[k]
assert np.allclose(np.diag(T.conj().T @ T), np.r_[0, abs(av) ** 2]) and np.allclose(np.diag(T @ T.conj().T), np.r_[abs(av) ** 2, 0])
ok("演習3.5（長さ8に切った行列。最後の成分は切断の影響）")
gx = lambda X0: sp.integrate(sp.Min(X0, y) - X0 * y, (y, 0, 1))
for X0 in (R(1, 3), R(3, 4)):
    assert sp.simplify(gx(X0) - X0 * (1 - X0) / 2) == 0
    assert X0 * (1 - X0) ** 2 + (1 - X0) * X0**2 == X0 * (1 - X0)
ok("演習3.6（G の積分と G_x' のノルム）")
for n in range(7):
    Pn = sp.diff((x**2 - 1) ** n, x, n) / (2**n * sp.factorial(n))
    assert sp.integrate(sp.expand(Pn**2), (x, -1, 1)) == R(2, 2 * n + 1) and sp.expand(Pn).subs(x, 1) == 1
    assert all(sp.integrate(sp.expand(Pn * x**j), (x, -1, 1)) == 0 for j in range(n))
    assert sp.integrate(sp.expand((1 - x**2) ** n), (x, -1, 1)) == R(2 * (2**n * math.factorial(n)) ** 2, math.factorial(2 * n + 1))
gs = []  # 1,x,x^2,... をグラム・シュミットの手順で正規直交化し、sqrt(n+1/2)P_n と比べる
for n in range(6):
    un = x**n - sum((sp.integrate(sp.expand(x**n * e), (x, -1, 1)) * e for e in gs), sp.Integer(0))
    gs.append(sp.expand(un / sp.sqrt(sp.integrate(sp.expand(un**2), (x, -1, 1)))))
    Pn = sp.diff((x**2 - 1) ** n, x, n) / (2**n * sp.factorial(n))
    assert sp.simplify(gs[n] - sp.sqrt(n + R(1, 2)) * Pn) == 0
q = (15 * x**2 + 3) / 16
assert all(I01((x - q) * x**j) == 0 for j in (0, 2)) and 2 * I01((x - q) ** 2) == R(1, 96)
ok("演習3.7（n=0..6、P_n(1)=1、正規直交化との一致 n=0..5、(4)）")
rot = np.array([[0, -1], [1, 0]])
xc = np.array([1, 1j])
assert abs(ip(rot @ xc, xc) - (-2j)) < 1e-14
pol = sum(1j**k * ip((z1 + 1j**k * z2) @ B.T, z1 + 1j**k * z2) for k in range(4))
assert np.allclose(pol, 4 * ip(z1 @ B.T, z2), atol=1e-9)
ok("演習3.8")
PM, PN = sp.Matrix([[1, 0], [0, 0]]), sp.ones(2, 2) / 2
assert PM * PN == sp.Matrix([[1, 1], [0, 0]]) / 2 and PN * PM == sp.Matrix([[1, 0], [1, 0]]) / 2
assert (PM * PN) ** 2 == PM * PN / 2 != PM * PN
ok("演習3.9(3)")
for _ in range(200):  # B6：無作為な強圧的行列で (2)(3)
    Q = rng.normal(size=(6, 6)); K = Q - Q.T; D = Q @ Q.T + 0.3 * np.eye(6)
    for A6, sym in ((D + 2 * K, False), (D, True)):
        al, CC = np.linalg.eigvalsh((A6 + A6.T) / 2).min(), np.linalg.norm(A6, 2)
        f6 = rng.normal(size=6); full = np.linalg.solve(A6, f6)
        W6 = rng.normal(size=(6, 3))
        uw = W6 @ np.linalg.solve(W6.T @ A6 @ W6, W6.T @ f6)
        dist = np.linalg.norm(full - W6 @ np.linalg.lstsq(W6, full, rcond=None)[0])
        assert np.linalg.norm(full - uw) <= (math.sqrt(CC / al) if sym else CC / al) * dist * (1 + 1e-9) + 1e-9
ok("演習3.11（6次の行列、200組）")
nI = lambda z: float(np.max(abs(np.array(z))))
br = lambda p_, q_: (nI(np.add(p_, q_)) ** 2 - nI(np.subtract(p_, q_)) ** 2) / 4
assert br((1, 1), (1, 0)) == 0.75 and br((1, 0), (1, 0)) + br((0, 1), (1, 0)) == 1
ok("演習3.13（検算欄）")
th = 1.1
for N in (5, 50):
    s = sum(np.exp(1j * th * n) for n in range(N)) / N
    assert abs(s - (1 - np.exp(1j * N * th)) / (N * (1 - np.exp(1j * th)))) < 1e-12
    kbig = 10**9
    assert abs(sum((1 - 1 / kbig) ** n for n in range(N)) / N - 1) < 1e-6
assert np.array_equal(A.T @ np.array([1, 0]), [1, 1])
ok("演習3.14")
assert I01(sp.sin(sp.pi * x) ** 2) == R(1, 2)
assert sp.simplify(sp.diff(U, x) - (b * U - x + sp.diff(U, x).subs(x, 0))) == 0
ok("演習3.15（検算欄と (4) の積分）")
for f_ in (-2.0, 3.0):  # C4：H=R, K=[0,∞), a=2uv の反復
    uu_, rho = 5.0, 0.3
    for _ in range(200):
        uu_ = max(0.0, uu_ - rho * (2 * uu_ - f_))
    assert abs(uu_ - max(f_ / 2, 0)) < 1e-12
ok("演習3.16（検算欄）")

# D1(1) フェイェール平均。sigma_N の係数は (1-|k|/N)
grid = np.linspace(0, math.pi / 2, 20001)
for N, val in ((10, 0.9357), (40, 0.9841), (160, 0.9960)):
    sg = sum(4 / math.pi * (1 - k / N) * np.sin(k * grid) / k for k in range(1, N, 2))
    assert sg.max() < 1 and abs(sg.max() - val) < 5.1e-5, (N, sg.max())
    F = lambda s: (np.sin(N * s / 2) / np.sin(s / 2)) ** 2 / (2 * math.pi * N)
    mm = np.linspace(-math.pi, math.pi, 200001)
    mid = (mm[1:] + mm[:-1]) / 2
    assert abs(F(mid).mean() * 2 * math.pi - 1) < 1e-8
    # 核による表示との一致（x=0.4）
    sq = np.where(np.sin(0.4 - mid) > 0, 1.0, -1.0)
    assert abs((sq * F(mid)).mean() * 2 * math.pi
               - sum(4 / math.pi * (1 - k / N) * math.sin(k * 0.4) / k for k in range(1, N, 2))) < 1e-3
ok("演習3.17(1) フェイェール平均の最大値と核（N=10,40,160）")
# D1(2)
tab = {9: (1.1868, 2.66, 0.2461), 39: (1.1795, 3.02, 0.1254), 159: (1.1790, 3.11, 0.0630), 639: (1.1790, 3.13, 0.0315)}
for step in (1, 2):  # 格子の細かさを2通りに変える
    for N, (mx, pos, end) in tab.items():
        z = np.linspace(0, min(1.0, 8 / N), 40001 // step)
        z = np.r_[z, 1.0]
        at0 = [1.0, 0.0]
        for j in range(1, N + 1):
            at0.append(-j * at0[j - 1] / (j + 1))
        p0, p1, s = np.ones_like(z), z.copy(), np.zeros_like(z)
        for k in range(1, N + 1):
            if k % 2:
                s += (at0[k - 1] - at0[k + 1]) * p1
            p0, p1 = p1, ((2 * k + 1) * z * p1 - k * p0) / (k + 1)
        i = s[:-1][z[:-1] <= 0.7].argmax()
        assert abs(s[i] - mx) < 5.1e-5 and abs(N * z[i] - pos) < 6e-3, (N, s[i], N * z[i])
        assert abs(abs(1 - s[-1]) - end) < 5.1e-5 and abs(s[-1] - (1 - at0[N + 1])) < 1e-9
for m in (1, 5, 20, 320):
    P0 = float(sp.binomial(2 * m, m) / sp.Integer(4) ** m)
    assert abs(P0 * math.sqrt(math.pi * m) - 1) < 1 / (7 * m)
ok("演習3.17(2) 符号関数のルジャンドル展開（N=9,39,159,639、格子2通り）")

# D1(2) の証明に使った式。まず多項式として（誤差0）、次に大きい N で数値で調べる
LP = [sp.expand(sp.legendre(k, x)) for k in range(14)]
at = [q_.subs(x, 0) for q_ in LP]
for k in range(1, 13):
    d = lambda i: sp.diff(LP[i], x)
    assert sp.expand(d(k) - x * d(k - 1) - k * LP[k - 1]) == 0
    assert sp.expand(d(k + 1) - d(k - 1) - (2 * k + 1) * LP[k]) == 0
    assert sp.expand(sp.diff((1 - x**2) * d(k), x) + k * (k + 1) * LP[k]) == 0
    assert (k + 1) * at[k + 1] == -k * at[k - 1]
for N in (1, 3, 5, 7, 11):
    SN = sum((at[k - 1] - at[k + 1]) * LP[k] for k in range(1, N + 1, 2))
    n = N + 1
    assert sp.expand(x * sp.diff(SN, x) + at[n] * sp.diff(LP[n], x)) == 0
    assert sp.expand(sp.diff(SN - 1 - at[n] * (-LP[n] / x), x) + at[n] * LP[n] / x**2) == 0  # 第2式を微分した形
    assert SN.subs(x, 1) == 1 - at[n]
ok("演習3.17(2) 漸化式、微分方程式、S_N' の式（多項式として、N=1,3,5,7,11）")
Si = lambda s: sici(s)[0]
gap = []
for N in (39, 159, 639, 2559):
    n = N + 1
    z = np.unique(np.concatenate([np.linspace(0, 10 / n, 4001), np.linspace(10 / n, 1, 40001)]))
    a0 = [1.0, 0.0]
    for j in range(1, n):
        a0.append(-j * a0[j - 1] / (j + 1))
    p0, p1, s = np.ones_like(z), z.copy(), np.zeros_like(z)
    for k in range(1, n):
        if k % 2:
            s += (a0[k - 1] - a0[k + 1]) * p1
        p0, p1 = p1, ((2 * k + 1) * z * p1 - k * p0) / (k + 1)
    pn0 = abs(a0[n])  # p1 = P_n
    assert np.all(abs(p1) <= 1 + 1e-9) and np.all(abs(p1[:-1]) * np.sqrt(1 - z[:-1] ** 2) <= pn0 * (1 + 1e-9))
    for dl in (0.1, 0.5):
        assert np.max(abs(s[z >= dl] - 1)) <= (2 / dl - 1) * pn0 + 1e-9
    mid_ = (z >= 10 / n) & (z <= 0.5)
    bd = 4 / math.sqrt(3) / 10 * n * pn0**2 + pn0
    assert np.max(abs(s[mid_] - 1)) <= bd
    near = z <= 10 / n
    gap.append(np.max(abs(s[near] - 2 / math.pi * Si(n * z[near]))))
    assert abs(n * pn0**2 - 2 / math.pi) < 1 / n
assert all(g2 < g1 / 3 for g1, g2 in zip(gap, gap[1:])) and gap[-1] < 1e-3
assert 0.1465 < 8 / (math.sqrt(3) * math.pi * 10) < 0.1475 < G - 1
ok("演習3.17(2) P_n の評価、端点と中間の範囲の評価、S_N(s/n) の極限（N=39,159,639,2559、s<=10）")

print(f"\nすべて一致: {len(done)} 項目  (Python {platform.python_version()}, NumPy {np.__version__}, SymPy {sp.__version__})")
