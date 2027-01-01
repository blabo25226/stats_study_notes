"""第5章の数値、反例、恒等式、解答を検算する。乱数は使わない。"""
import cmath
import math
import pathlib
import re

import mpmath as mp
import numpy as np
import sympy as sp

mp.mp.dps = 20
pi = math.pi
count = 0


def ok(cond):
    global count
    assert cond
    count += 1


def near(x, y, tol=1e-9):
    global count
    assert abs(x - y) < tol, (x, y, tol)
    count += 1


# 円板内の格子点
grid = [r * cmath.exp(1j * th) for r in (0.1, 0.4, 0.7, 0.95) for th in np.linspace(0, 2 * pi, 13)[:-1]]

# ---- 冒頭 ----
ok([math.factorial(n) for n in (3, 2, 1)] == [6, 2, 1])
for n in (1, 2, 3):
    near(mp.quad(lambda t: t**n * mp.exp(-t), [0, mp.inf]), math.factorial(n))
near(mp.quad(lambda u: 2 * mp.exp(-u**2), [0, mp.inf]), mp.sqrt(mp.pi))

# ---- シュワルツの補題 ----
for z in grid:
    ok(abs(z**2) <= abs(z))
for fbad in (lambda z: 0.5, lambda z: 2 * z, lambda z: math.sqrt(abs(z))):
    ok(abs(fbad(0.25)) > 0.25)

# ---- phi_a ----
x, y, p, q = sp.symbols("x y p q", real=True)
Z, A = x + sp.I * y, p + sp.I * q
mod2 = lambda e: sp.expand(sp.re(sp.expand(e)) ** 2 + sp.im(sp.expand(e)) ** 2)
ok(sp.expand(mod2(1 - sp.conjugate(A) * Z) - mod2(Z - A) - (1 - mod2(A)) * (1 - mod2(Z))) == 0)
zs, as_, bs = sp.symbols("z a b")  # b は conj(a) の代わり
ph = lambda a, b, z: (z - a) / (1 - b * z)
ok(sp.simplify(ph(-as_, -bs, ph(as_, bs, zs)) - zs) == 0)
ok(sp.simplify(sp.diff(ph(as_, bs, zs), zs) - (1 - as_ * bs) / (1 - bs * zs) ** 2) == 0)
ok(sp.simplify(sp.diff(ph(as_, bs, zs), zs).subs(zs, as_) - 1 / (1 - as_ * bs)) == 0)


def phi(a, z):
    return (z - a) / (1 - complex(a).conjugate() * z)


near(phi(0.5, 0), -0.5)
near(phi(2, 0), -2)
near(1j * phi(0.5, 0), -0.5j)
for a in (0.3 + 0.5j, -0.8j):
    rot = cmath.exp(0.7j)
    f = lambda z: rot * phi(a, z)
    for z in grid:
        ok(abs(phi(a, z)) < 1)
        near(phi(-a, phi(a, z)), z)
        b = 0.2 - 0.3j
        near(abs(phi(f(b), f(z))), abs(phi(b, z)))
        g = lambda w: (w**2 + 0.3 * w) / 1.5
        ok(abs(phi(g(b), g(z))) <= abs(phi(b, z)) + 1e-12)
    b = 0.2 - 0.3j
    near(abs(mp.diff(lambda w: (w - a) / (1 - a.conjugate() * w), b)), (1 - abs(f(b)) ** 2) / (1 - abs(b) ** 2))
    near(mp.diff(lambda w: (w + b) / (1 + b.conjugate() * w), 0), 1 - abs(b) ** 2)
ok(sp.diff(sp.Rational(3, 2) * zs, zs) > 1)


# ---- 角の領域 ----
def L(beta, z):
    eta = beta + pi
    return cmath.log(cmath.exp(-1j * eta) * z) + 1j * eta


for alpha in (0.5, pi / 2, 2.5, 4.0, 6.0):
    beta = alpha / 2 - pi
    ok(beta < 0 and beta + 2 * pi > alpha)
    f = lambda z: cmath.exp(pi / alpha * L(beta, z))
    g = lambda w: cmath.exp(alpha / pi * L(-pi / 2, w))
    for r in (0.3, 1, 5):
        for s in (0.01, 0.3, 0.5, 0.99):
            z = cmath.rect(r, s * alpha)
            w = f(z)
            ok(w.imag > 0)
            near(w, cmath.rect(r ** (pi / alpha), s * pi))
            near(g(w), z)
near(cmath.exp(2 * L(-3 * pi / 4, cmath.exp(1j * pi / 4))), 1j)
near(cmath.exp(2j * pi / 8), cmath.exp(2j * 9 * pi / 8))
near(cmath.exp(L(0, -1j) / 2), cmath.exp(3j * pi / 4))

# ---- 調和関数 ----
lap = lambda e: sp.simplify(sp.diff(e, x, 2) + sp.diff(e, y, 2))
ok(lap(2 * x * y) == 0)
ok(sp.simplify(lap((x**2 - y**2) ** 2) - 8 * (x**2 + y**2)) == 0)
ok(lap(x**2 - y**2) == 0 and lap(x**2) == 2)
# 一般の合成の恒等式を具体的な f=e^z と u で
u = lambda P, Q: P**3 + P * Q**2 + sp.sin(Q)
P_, Q_ = sp.exp(x) * sp.cos(y), sp.exp(x) * sp.sin(y)
du = sp.diff(u(p, q), p, 2) + sp.diff(u(p, q), q, 2)
lhs = lap(u(P_, Q_))
rhs = sp.exp(2 * x) * du.subs({p: P_, q: Q_})
near(float((lhs - rhs).subs({x: 0.3, y: 0.7})), 0)

# ---- 境界値問題 ----
v = lambda w: cmath.phase((w - 1) / w) / pi
U = lambda z: v(z**2)
near(U(cmath.exp(1j * pi / 4)), 0.25)
near(((1j - 1) / 1j), 1 + 1j)
e = 1e-9
near(U(0.5 + 1j * e), 1, 1e-7)
near(U(1.7 + 1j * e), 0, 1e-7)
near(U(e + 0.8j), 0, 1e-7)
# 別の方法：上半平面のポアソン核の積分
for z in (0.4 + 0.3j, 1.2 + 0.5j, 0.2 + 1.5j):
    w = z**2
    pois = mp.quad(lambda t: w.imag / ((w.real - t) ** 2 + w.imag**2) / mp.pi, [0, 1])
    near(U(z), pois)
    ok(0 < U(z) < 1)
    h = 1e-3
    near((U(z + h) + U(z - h) + U(z + 1j * h) + U(z - 1j * h) - 4 * U(z)) / h**2, 0, 1e-4)
# 図の等値線
for val in (0.25, 0.5, 0.75):
    psi = val * pi
    c = 0.5 + 0.5j / math.tan(psi)
    near(v(c + 0.5j / math.sin(psi)), val)

# 図5.1に書いた座標を理論円と照合する（左は z、右は w=z^2 の座標。外側から 1/4, 1/2, 3/4）
tex = (pathlib.Path(__file__).resolve().parent.parent / "parts" / "ch05.tex").read_text(encoding="utf-8")
fig = tex[: tex.index("\\label{fig:05-sector}")]
fig = fig[fig.rindex("\\begin{tikzpicture}") :]
curves = [
    [complex(float(a), float(b)) / 1.6 for a, b in re.findall(r"\((-?[\d.]+),(-?[\d.]+)\)", line)]
    for line in fig.splitlines()
    if "\\draw[bkgray]" in line
]
ok(len(curves) == 6 and all(len(cv) == 61 for cv in curves))
for k, cv in enumerate(curves):
    val = (0.25, 0.5, 0.75)[k % 3]
    c = 0.5 + 0.5j / math.tan(val * pi)
    for z in cv:
        w = z**2 if k < 3 else z
        near(abs(w - c), 0.5 / math.sin(val * pi), 2e-3)

# ---- 円環 ----
near(mp.quad(lambda t: 1j, [0, 2 * mp.pi]), 2j * pi)


# ---- 鏡像原理 ----
def seg(F, a, b):
    return mp.quad(lambda t: F(a + (b - a) * t) * (b - a), [0, 1])


def tri(F, a, b, c):
    return seg(F, a, b) + seg(F, b, c) + seg(F, c, a)


logF = lambda z: mp.log(z) if mp.im(z) >= 0 else mp.conj(mp.log(mp.conj(z)))
for z in (mp.mpc(0.5, -1), mp.mpc(-2, -0.3)):
    near(logF(z), mp.log(z))
    near(mp.diff(lambda w: mp.conj(mp.log(mp.conj(w))), z), mp.conj(1 / mp.conj(z)), 1e-7)
A1, B1, C1 = mp.mpc(1, 0), mp.mpc(2, 0), mp.mpc(1.5, 1)
cen = (A1 + B1 + C1) / 3
eps = mp.mpf("0.01")
sh = [cen + (1 - eps) * (w - cen) for w in (A1, B1, C1)]
ok(all(mp.im(w) >= eps * mp.im(cen) - mp.mpf(10) ** -15 for w in sh))
near(tri(logF, A1, B1, C1), 0, 1e-8)
near(tri(logF, *sh), 0, 1e-8)
# 非正則な関数で差の恒等式と分割を確かめる
G = lambda z: mp.conj(z) * z + z**2 * 1j + mp.conj(z)
diff = sum(mp.quad(lambda t: (G(a + (b - a) * t) - G(cen + (1 - eps) * (a + (b - a) * t - cen)) * (1 - eps)) * (b - a), [0, 1])
           for a, b in ((A1, B1), (B1, C1), (C1, A1)))
near(tri(G, A1, B1, C1) - tri(G, *sh), diff, 1e-8)
T0, T1, T2 = mp.mpc(0, -1), mp.mpc(2, 1), mp.mpc(-2, 1)
m1, m2 = mp.mpc(1, 0), mp.mpc(-1, 0)
near(tri(G, T0, m1, m2) + tri(G, m1, T1, T2) + tri(G, m1, T2, m2), tri(G, T0, T1, T2), 1e-8)
near((0.3 + 1j).conjugate(), 0.3 - 1j)
ok(math.exp(1 / 0.3**2) > 1e4 and math.exp(-1 / 0.3**2) < 1e-4)

# ---- 対数の接続 ----
F1 = lambda z: cmath.log(-1j * z) + 1j * pi / 2
F2 = lambda z: cmath.log(1j * z) - 1j * pi / 2
for z in grid:
    w = 1 + 0.5 * z
    near(F1(w), cmath.log(w))
    near(F2(w), cmath.log(w))
near(F1(-1 + 0j), 1j * pi)
near(F2(-1 + 0j), -1j * pi)
# 道に沿った 1/z の積分
near(mp.quad(lambda t: 1j, [0, mp.pi]), 1j * pi)
near(mp.quad(lambda t: 1j, [0, -mp.pi]), -1j * pi)

# ---- 自然境界 ----
def lacunary(rho, j, qq, nmax=40):
    # 位相を整数演算で正確に求める
    tot = 0j
    for n in range(1, nmax):
        k = math.factorial(n)
        tot += rho**k * cmath.exp(2j * pi * ((j * k) % qq) / qq)
    return tot


for j, qq in ((1, 3), (2, 5), (3, 7)):
    ok(all(math.factorial(n) % qq == 0 for n in range(qq, 30)))
    N = 6
    # 倍精度では 1-1e-30 を表せないので対数で計算する
    lr = -1e-30
    head = sum(math.exp(lr * math.factorial(n)) * cmath.exp(2j * pi * ((j * math.factorial(n)) % qq) / qq) for n in range(1, qq))
    tail = sum(math.exp(lr * math.factorial(n)) for n in range(qq, 30))
    part = sum(math.exp(lr * math.factorial(n)) for n in range(qq, qq + N))
    ok(abs(head) <= qq - 1 + 1e-12)
    ok(abs(head + tail) >= part - (qq - 1) - 1e-9 and abs(head + tail) >= N - qq)
ok(abs(lacunary(0.999999, 1, 3)) > abs(lacunary(0.9, 1, 3)))
near(sum((-0.5) ** n for n in range(200)), 1 / 1.5)

# ---- 積分の正則性 ----
z0 = mp.mpc(0.7, 0.4)
near(mp.quad(lambda t: mp.exp(-z0 * t), [0, mp.inf]), 1 / z0)
near(mp.quad(lambda t: -t * mp.exp(-z0 * t), [0, mp.inf]), -1 / z0**2)

# ---- ガンマ関数 ----
for z in (mp.mpf(2.5), mp.mpc(1.3, 0.8)):
    val = mp.quad(lambda t: t ** (z - 1) * mp.exp(-t), [0, 1, mp.inf])
    near(val, mp.gamma(z), 1e-8)
    near(mp.gamma(z + 1), z * mp.gamma(z))
for n in range(1, 8):
    ok(sp.gamma(n) == sp.factorial(n - 1))
c_, d_, N_ = 0.5, 2.5, 3
for t in (1.1, 3, 10):
    ok(t ** (d_ - 1) * math.exp(-t) <= 2**N_ * math.factorial(N_) * math.exp(-t / 2))
ok(sp.integrate(1 / sp.Symbol("t", positive=True), (sp.Symbol("t", positive=True), 0, 1)) == sp.oo)


def gcont(z, N):
    den = mp.mpc(1)
    for k in range(N):
        den *= z + k
    return mp.gamma(z + N) / den


for z in (mp.mpc(-2.3, 0.6), mp.mpf("-0.4"), mp.mpc(0.8, 1)):
    near(gcont(z, 4), mp.gamma(z))
    near(gcont(z, 5), gcont(z, 4))
for n in range(7):
    res = (-1) ** n / mp.factorial(n)
    # 円周積分で留数を求める
    M = 64
    pts = [0.25 * mp.expjpi(mp.mpf(2 * k) / M) for k in range(M)]
    near(sum(w * mp.gamma(-n + w) for w in pts) / M, res)
    ok(sp.residue(sp.gamma(zs), zs, -n) == sp.Rational((-1) ** n, math.factorial(n)))
ok(sp.residue(sp.gamma(zs), zs, -2) == sp.Rational(1, 2))

# 相反公式
for b in (mp.mpf("0.3"), mp.mpf("0.5"), mp.mpf("0.8")):
    near(mp.gamma(b) * mp.gamma(1 - b), mp.pi / mp.sin(mp.pi * b))
    # 置換後の内側の積分
    xx = mp.mpf("1.7")
    near(mp.quad(lambda t: xx ** (b - 1) * mp.exp(-t * (1 + xx)), [0, mp.inf]), xx ** (b - 1) / (1 + xx))
    # 外側の積分を x=s/(1-s) で
    near(mp.betainc(b, 1 - b), mp.pi / mp.sin(mp.pi * b))
near(mp.quad(lambda t: 1 / (1 + t) / mp.sqrt(t), [0, 1, mp.inf]), mp.pi, 1e-6)
for z in (mp.mpc(-3.2, 1.1), mp.mpc(4.4, -2)):
    near(mp.gamma(z) * mp.gamma(1 - z), mp.pi / mp.sin(mp.pi * z))
ok(sp.limit(sp.gamma(zs) * sp.gamma(1 - zs) * sp.sin(sp.pi * zs), zs, 1) == sp.pi)
ok(mp.rgamma(0) == 0 and mp.rgamma(-2) == 0)
ok(sp.gamma(sp.S.Half) == sp.sqrt(sp.pi))
ok(sp.simplify(sp.pi / (sp.sin(-sp.pi / 2) * sp.gamma(sp.Rational(3, 2))) + 2 * sp.sqrt(sp.pi)) == 0)
ok(sp.gamma(-sp.S.Half) == -2 * sp.sqrt(sp.pi))

# 一意性とボーア・モレルップ
G1 = lambda z: sp.gamma(z) + sp.sin(sp.pi * z)
G2 = lambda z: mp.gamma(z) * (1 + mp.sin(2 * mp.pi * z) / 2)
for n in range(1, 6):
    ok(G1(n) == math.factorial(n - 1))
    near(G2(n), math.factorial(n - 1))
ok(G1(sp.S.Half) == sp.sqrt(sp.pi) + 1)
for xv in (0.2, 0.7, 3.3):
    near(G2(xv + 1), xv * G2(xv))
ok(any(mp.diff(lambda s: mp.log(G2(s)), s, 2) < 0 for s in (5.25, 5.75, 8.75)))
for xv in (mp.mpf("0.25"), mp.mpf("0.6")):
    for n in (1, 5, 50):
        Qn = mp.factorial(n) * mp.mpf(n) ** xv / mp.fprod([xv + k for k in range(n + 1)])
        ok(Qn - mp.mpf(10) ** -15 <= mp.gamma(xv) <= (1 + mp.mpf(1) / n) ** xv * Qn)
        sl = (mp.loggamma(n + 1 + xv) - mp.loggamma(n + 1)) / xv
        ok(mp.log(n) - 1e-12 <= sl <= mp.log(n + 1))
for (s1, s2, lam) in ((0.5, 3, 0.3), (2, 7, 0.5)):
    ok(mp.gamma((1 - lam) * s1 + lam * s2) <= mp.gamma(s1) ** (1 - lam) * mp.gamma(s2) ** lam)

# 積率母関数
near(mp.quad(lambda t: mp.exp(0.4j * t) * mp.exp(-t), [0, mp.inf]), 1 / (1 - 0.4j), 1e-7)
near(mp.quad(lambda t: mp.exp(0.3 * t) * mp.exp(-t), [0, mp.inf]), 1 / 0.7)
# r=1 では被積分関数が定数 1 になり、[0,R] の積分は R で増え続ける
for R in (10, 100):
    near(mp.quad(lambda t: mp.exp(t) * mp.exp(-t), [0, R]), R)

# ---- ゼータ ----
for s in (mp.mpf(2), mp.mpc(1.5, 3)):
    n = 3
    lhs = s * mp.quad(lambda t: (t - n) * t ** (-s - 1), [n, n + 1])
    near(lhs, -(n + 1) ** (-s) + mp.quad(lambda t: t ** (-s), [n, n + 1]))


def zeta_ext(s, N=2000):
    # 区間ごとの積分を厳密に足し、尾は平均 1/2 で近似する
    n = np.arange(1, N, dtype=float)
    s = complex(s)
    I = (-(n + 1) ** (-s) + ((n + 1) ** (1 - s) - n ** (1 - s)) / (1 - s)) / s
    tail = 0.5 * N ** (-s) / s
    return s / (s - 1) - s * (I.sum() + tail)


for s in (3, 0.5, 0.5 + 2j):
    near(zeta_ext(s), complex(mp.zeta(s)), 1e-5)
near(mp.quad(lambda t: (t - mp.floor(t)) * t ** mp.mpf(-3), list(range(1, 201))) + mp.mpf(1) / 4 / 200**2,
     (mp.mpf(2) - mp.zeta(2)) / 2, 1e-6)
near(mp.mpf(10) ** -8 * mp.zeta(1 + mp.mpf(10) ** -8), 1, 1e-6)
ok(sp.zeta(-1) == -sp.Rational(1, 12) and sp.bernoulli(2) == sp.Rational(1, 6))
ok(-sp.bernoulli(2) / 2 == sp.zeta(-1))
ok(sp.Sum(1 / sp.sqrt(sp.Symbol("n")), (sp.Symbol("n"), 1, sp.oo)).is_convergent() is sp.false)

# ---- 演習 ----
# A1
near(6 * 0.5, 3)
near(3 * 2 / 6, 1)
# A2
fA = lambda z: (2 * z - 1j) / (2 + 1j * z)
near(fA(0.5j), 0)
near(fA(0), -0.5j)
near(mp.diff(lambda z: (2 * z - 1j) / (2 + 1j * z), mp.mpc(0, 0.5)), mp.mpf(4) / 3)
# A3
ok(sp.sin(-3 * sp.pi / 2) == 1 and sp.gamma(sp.Rational(5, 2)) == 3 * sp.sqrt(sp.pi) / 4)
ok(sp.simplify(sp.pi / sp.gamma(sp.Rational(5, 2)) - 4 * sp.sqrt(sp.pi) / 3) == 0)
ok(sp.gamma(-sp.Rational(3, 2)) == 4 * sp.sqrt(sp.pi) / 3)
ok(sp.residue(sp.gamma(zs), zs, -3) == -sp.Rational(1, 6))
# B1
eta = (1 + Z) / (1 - Z)
den = (1 - x) ** 2 + y**2
ok(sp.simplify(sp.re(sp.expand_complex(eta)) - (1 - x**2 - y**2) / den) == 0)
ok(sp.simplify(sp.im(sp.expand_complex(eta)) - 2 * y / den) == 0)
for z in grid:
    z = complex(z.real, abs(z.imag) + 0.01) if abs(z) < 0.96 else None
    if z is None or abs(z) >= 1:
        continue
    w = ((1 + z) / (1 - z)) ** 2
    ok(w.imag > 0)
    r_ = cmath.sqrt(w)
    near((r_ - 1) / (r_ + 1), z)
# B2
for z in grid:
    near(cmath.sin(z.conjugate()), cmath.sin(z).conjugate())
    near(cmath.sin(-z.conjugate()).conjugate(), -cmath.sin(z))
    near(cmath.sin(-z), -cmath.sin(z))
# B3
z = 0.3 - 0.2j
near(sum(z**n / n for n in range(1, 100)), -cmath.log(1 - z))
near(-cmath.log(1 - (2 + 1j)), -0.5 * math.log(2) + 0.75j * pi)
near(mp.log(1 / (1 - mp.mpc(2, 1))), -mp.log(2) / 2 + 0.75j * mp.pi)
# C1
roots = [0.3 + 0.2j, 0.3 + 0.2j, -0.5, 0j]
Bl = lambda z: cmath.exp(1j) * np.prod([phi(a, z) for a in roots])
for th in np.linspace(0, 2 * pi, 20):
    near(abs(Bl(cmath.exp(1j * th))), 1)
# C2
C = lambda z: (z - 1j) / (z + 1j)
Ci = lambda w: 1j * (1 + w) / (1 - w)
ok(sp.expand(mod2(Z + sp.I) - mod2(Z - sp.I) - 4 * y) == 0)
a_, b_, c2, d2 = sp.symbols("a_ b_ c2 d2", real=True)
Tm = sp.expand_complex(sp.im((a_ * Z + b_) / (c2 * Z + d2)))
ok(sp.simplify(Tm - (a_ * d2 - b_ * c2) * y / ((c2 * x + d2) ** 2 + (c2 * y) ** 2)) == 0)
for w in grid:
    z = Ci(w)
    ok(z.imag > 0)
    near(C(z), w)
    g = Ci(cmath.exp(0.9j) * phi(0.4 - 0.3j, C(z)))
    ok(g.imag > 0)
# 本文の帰着の手順を数値でたどる
aut = lambda w: cmath.exp(0.9j) * phi(0.4 - 0.3j, w)
g = lambda z: Ci(aut(C(z)))
qinf = Ci(aut(1)).real
near(Ci(aut(1)).imag, 0)
Sg = lambda z: 1 / (qinf - g(z))
be = Sg(0).real
al = (Sg(1) - Sg(0)).real
ok(al > 0)
near((Sg(2) - Sg(1)), al)
for z in (0.5 + 1j, -2 + 0.3j):
    near((qinf * al * z + qinf * be - 1) / (al * z + be), g(z))
# C3
n_ = sp.Symbol("n", integer=True, nonnegative=True)
ok(sp.simplify(zs * sp.diff(2 ** (-n_) * zs ** (2**n_), zs) - zs ** (2**n_)) == 0)
m, j = 3, 5
ok(all((j * 2**n) % 2**m == 0 for n in range(m, 40)))
lr = -1e-12
head = sum(math.exp(lr * 2**n) * cmath.exp(2j * pi * ((j * 2**n) % 8) / 8) for n in range(m))
tail = sum(math.exp(lr * 2**n) for n in range(m, 80))
ok(abs(head + tail) > 30)
# C4
for z in (mp.mpf("-0.5"), mp.mpc(-0.4, 0.7)):
    J = mp.quad(lambda t: t ** (z - 1) * mp.expm1(-t), [0, 1, 10, mp.inf])
    near(J, mp.gamma(z), 1e-5)
z = mp.mpc(-1.3, 2.2)
near(mp.gamma(mp.conj(z)), mp.conj(mp.gamma(z)))
for yv in (0.5, 2, -1.3):
    near(abs(mp.gamma(1j * yv)) ** 2, mp.pi / (yv * mp.sinh(mp.pi * yv)))

print(f"check_ch05: {count} checks passed")
