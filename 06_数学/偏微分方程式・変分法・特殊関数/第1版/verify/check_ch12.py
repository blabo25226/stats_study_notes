"""第12章「直接法と弱解の入口」の数値・反例・恒等式の検算。乱数は使わない（決定論的）。

失敗条件: いずれかの assert が不成立。収束次数は、h を6段階に半分ずつにして
両対数の傾きを求め、理論の次数との差が 0.05 以下（跳ぶ係数の L2 は参考表示のみ）。
"""
import numpy as np
import sympy as sp

x, t = sp.symbols("x t", real=True)
R = sp.Rational
GX, GW = np.polynomial.legendre.leggauss(20)


def quad(f, a, b):
    m, r = (a + b) / 2, (b - a) / 2
    return r * np.sum(GW * f(m + r * GX))


# ---------- 弱微分 ----------
for poly in [1, x, x**2 + 3 * x, x**3 - x + 2]:
    phi = (1 - x**2) ** 2 * poly
    dphi = sp.diff(phi, x)
    lhs = sp.integrate(-x * dphi, (x, -1, 0)) + sp.integrate(x * dphi, (x, 0, 1))
    rhs = -(sp.integrate(-phi, (x, -1, 0)) + sp.integrate(phi, (x, 0, 1)))
    assert sp.simplify(lhs - rhs) == 0  # |x|' = sgn x
    assert sp.simplify(sp.integrate(dphi, (x, 0, 1)) + phi.subs(x, 0)) == 0  # 段差
# phi_eps = rho(x/eps) の L2 ノルムは sqrt(eps) 倍
rho = (1 - x**2) ** 2
n1 = sp.integrate(rho**2, (x, -1, 1))
e = sp.symbols("e", positive=True)
assert sp.simplify(sp.integrate(rho.subs(x, x / e) ** 2, (x, -e, e)) - e * n1) == 0


# ---------- H^1_0 の評価 ----------
def check_point_bound():
    n = 400
    h = 1 / n
    s = (np.arange(n) + 0.5) * h
    for du in [np.cos(2 * np.pi * s), np.sin(7 * np.pi * s) + s**2, (s < 0.3) * 1.0]:
        du = du - du.mean()
        u = np.concatenate([[0], np.cumsum(du) * h])
        nodes = np.arange(n + 1) * h
        nd = np.sqrt(np.sum(du**2) * h)
        assert np.all(np.abs(u) <= np.sqrt(nodes * (1 - nodes)) * nd + 1e-12)
        um = (u[1:] + u[:-1]) / 2
        assert np.sqrt(np.sum(um**2) * h) <= nd / np.pi + 1e-12
    for y in [0.2, 0.5, 0.8]:  # テント関数で等号
        nd2 = y * (1 - y) ** 2 + (1 - y) * y**2
        assert abs(y * (1 - y) - np.sqrt(y * (1 - y)) * np.sqrt(nd2)) < 1e-14


check_point_bound()

# ---------- 一意存在の仮定を外した例 ----------
C = sp.symbols("C")
eps = sp.symbols("eps", positive=True)
for c_val in [0, 1, -2]:
    I = sp.integrate(sp.expand((-1 / x + c_val / x**2) ** 2), (x, eps, 1))
    assert sp.limit(I, eps, 0, "+") == sp.oo
v = sp.sin(sp.pi * x)
for u in [x * (1 - x), x**2 * (1 - x), sp.sin(2 * sp.pi * x) + x * (1 - x)]:
    B = sp.integrate(sp.diff(u, x) * sp.diff(v, x) - sp.pi**2 * u * v, (x, 0, 1))
    assert abs(float(B.evalf())) < 1e-12
assert sp.integrate(v * v, (x, 0, 1)) == R(1, 2)

# ---------- 2種類の材料の棒 ----------
k1, k2 = sp.symbols("k1 k2", positive=True)
Cc = (3 * k1 + k2) / (4 * (k1 + k2))
uL = (Cc * x - x**2 / 2) / k1
uR = (Cc * x - x**2 / 2 - (Cc - R(1, 2))) / k2
assert sp.simplify(uL.subs(x, R(1, 2)) - uR.subs(x, R(1, 2))) == 0
assert uL.subs(x, 0) == 0 and sp.simplify(uR.subs(x, 1)) == 0
assert sp.simplify(k1 * sp.diff(uL, x) - (Cc - x)) == 0
assert sp.simplify(k2 * sp.diff(uR, x) - (Cc - x)) == 0
sub = {k1: 1, k2: 4}
assert Cc.subs(sub) == R(7, 20)
assert uL.subs(sub).subs(x, R(1, 2)) == R(1, 20)
assert sp.diff(uL, x).subs(sub).subs(x, R(1, 2)) == R(-3, 20)
assert sp.diff(uR, x).subs(sub).subs(x, R(1, 2)) == R(-3, 80)

# ---------- 弱下半連続性 ----------
for n in [1, 3, 10]:
    assert sp.integrate(2 * sp.sin(n * sp.pi * x) ** 2, (x, 0, 1)) == 1
for k in [1, 2, 4, 7]:  # 折れ線の J = 1/(12 k^2)
    h = R(1, k)
    val = k * 2 * sp.integrate(t**2, (t, 0, h / 2))
    assert val == R(1, 12 * k**2)
s = sp.symbols("s")
assert sp.expand((s - 1) ** 2 - (s - R(5, 4)) - (s - R(3, 2)) ** 2) == 0

# ワイエルシュトラス: 2 <= sqrt(2 d) M + sqrt(2 J / d)
for ep in [0.3, 0.1, 0.01, 0.001]:
    A = np.sqrt(1 + ep**2)
    dy = lambda z: A * ep**2 / (z**2 + ep**2) ** 1.5
    brk = np.concatenate([[0], ep * np.logspace(-2, np.log10(1 / ep), 60)])
    M2 = 2 * sum(quad(lambda z: dy(z) ** 2, a, b) for a, b in zip(brk[:-1], brk[1:]))
    J = 2 * sum(quad(lambda z: z**2 * dy(z) ** 2, a, b) for a, b in zip(brk[:-1], brk[1:]))
    for d in [0.01, 0.1, 0.5]:
        assert 2 <= np.sqrt(2 * d * M2) + np.sqrt(2 * J / d) + 1e-9
    if ep <= 0.01:
        assert abs(M2 * ep / (3 * np.pi / 8) - 1) < 0.02

# ---------- セアの補題 ----------
for g in [0.5, 2.0, 10.0]:
    A = np.array([[1.0, -g], [g, 1.0]])
    e1 = np.array([1.0, 0.0])
    u = np.array([0.0, 1.0])
    uh = e1 * (e1 @ A @ u) / (e1 @ A @ e1)
    ratio = np.linalg.norm(u - uh) / 1.0
    M = np.linalg.norm(A, 2)
    assert abs(ratio - M) < 1e-12 and abs(M - np.sqrt(1 + g * g)) < 1e-12
    assert ratio > np.sqrt(M)
A = np.array([[0.0, 1.0], [1.0, 0.0]])
assert A[0, 0] == 0 and abs(np.linalg.det(A)) == 1


# ---------- 有限要素法 ----------
def assemble(N, a, c, f, breaks=()):
    """-(a u')' + c u = f を区分1次要素で解く。breaks は係数が跳ぶ点。"""
    nodes = np.linspace(0, 1, N + 1)
    K = np.zeros((N + 1, N + 1))
    F = np.zeros(N + 1)
    for i in range(N):
        l, r = nodes[i], nodes[i + 1]
        h = r - l
        pts = [l] + [b for b in breaks if l < b < r] + [r]
        for p, q in zip(pts[:-1], pts[1:]):
            m, hw = (p + q) / 2, (q - p) / 2
            z = m + hw * GX
            w = hw * GW
            phi = np.array([(r - z) / h, (z - l) / h])
            dphi = np.array([-1 / h, 1 / h])
            K[i : i + 2, i : i + 2] += np.outer(dphi, dphi) * np.sum(w * a(z))
            K[i : i + 2, i : i + 2] += (phi * (w * c(z))) @ phi.T
            F[i : i + 2] += phi @ (w * f(z))
    U = np.zeros(N + 1)
    U[1:-1] = np.linalg.solve(K[1:-1, 1:-1], F[1:-1])
    return nodes, U


def errors(nodes, U, u, du, breaks=(), skip_first=False):
    e1 = e0 = 0.0
    for i in range(len(nodes) - 1):
        l, r = nodes[i], nodes[i + 1]
        sl = (U[i + 1] - U[i]) / (r - l)
        pts = [l] + [b for b in breaks if l < b < r] + [r]
        for p, q in zip(pts[:-1], pts[1:]):
            e1 += quad(lambda z: (du(z) - sl) ** 2, p, q)
            e0 += quad(lambda z: (u(z) - U[i] - sl * (z - l)) ** 2, p, q)
    return np.sqrt(e1), np.sqrt(e0)


one = lambda z: np.ones_like(z)
zero = lambda z: np.zeros_like(z)
# a=1, c=0: 節点で一致
u = lambda z: np.sin(3 * np.pi * z) + z * (1 - z) * np.exp(z)
f = lambda z: 9 * np.pi**2 * np.sin(3 * np.pi * z) + (z**2 + 3 * z) * np.exp(z)
for N in [2, 5, 16]:
    nd, U = assemble(N, one, zero, f)
    assert np.max(np.abs(U - u(nd))) < 1e-9
# c=12 だけを変えると一致しない
nd, U = assemble(2, one, lambda z: 12 * one(z), lambda z: 2 + 12 * z * (1 - z))
assert abs(U[1] - 9 / 32) < 1e-13 and abs(U[1] - 0.25) > 0.02
phi = 2 * x
assert 2 * sp.integrate(2**2, (x, 0, R(1, 2))) == 4
assert 2 * sp.integrate(phi**2, (x, 0, R(1, 2))) == R(1, 3)
assert 2 * sp.integrate((2 + 12 * x * (1 - x)) * phi, (x, 0, R(1, 2))) == R(9, 4)

levels = [8, 16, 32, 64, 128, 256]


def slope(errs):
    return -np.polyfit(np.log(levels), np.log(errs), 1)[0]


table = {}
# 滑らかな解 a=1+x, c=1
a = lambda z: 1 + z
u = lambda z: np.sin(np.pi * z)
du = lambda z: np.pi * np.cos(np.pi * z)
f = lambda z: -np.pi * np.cos(np.pi * z) + (1 + z) * np.pi**2 * np.sin(np.pi * z) + np.sin(np.pi * z)
E1, E0 = [], []
ddu = np.pi**2 / np.sqrt(2)  # ||u''||
K2 = (2 + 1 / np.pi**2 / 4) / 1.0  # (||a|| + ||c|| h^2/pi^2)/a0, h<=1/2
Cr = (1 + 1 / np.pi**2 + 1 / np.pi) / 1.0
for N in levels:
    nd, U = assemble(N, a, one, f)
    e1, e0 = errors(nd, U, u, du)
    E1.append(e1)
    E0.append(e0)
    h = 1 / N
    assert e1 <= np.sqrt(K2) * h / np.pi * ddu
    assert e0 <= 1.0 * K2 * Cr * (h / np.pi) ** 2 * ddu
table["smooth"] = (E1, E0)
assert abs(slope(E1) - 1) < 0.05 and abs(slope(E0) - 2) < 0.05


# 特異な解 x^alpha - x（節点で一致するので補間の誤差を直接に積分する）
def sing(alpha, N):
    h = 1 / N
    e1 = h ** (2 * alpha - 1) * (alpha - 1) ** 2 / (2 * alpha - 1)  # 最初の要素
    s0 = h ** (alpha - 1)
    T = (1 / (2 * alpha + 1)) - 2 / (alpha + 2) + 1 / 3
    e0 = h ** (2 * alpha + 1) * T
    for j in range(1, N):
        l, r = j * h, (j + 1) * h
        sl = (r**alpha - l**alpha) / h
        e1 += quad(lambda z: (alpha * z ** (alpha - 1) - sl) ** 2, l, r)
        e0 += quad(lambda z: (z**alpha - l**alpha - sl * (z - l)) ** 2, l, r)
    assert abs(s0 * h - h**alpha) < 1e-15
    return np.sqrt(e1), np.sqrt(e0)


ta = sp.symbols("alpha", positive=True)
for al in [R(3, 4), R(5, 4), R(3, 2)]:
    assert sp.integrate((al * t ** (al - 1) - 1) ** 2, (t, 0, 1)) == (al - 1) ** 2 / (2 * al - 1)
for al in [0.75, 1.25]:
    E1 = [sing(al, N)[0] for N in levels]
    E0 = [sing(al, N)[1] for N in levels]
    table[al] = (E1, E0)
    assert abs(slope(E1) - (al - 0.5)) < 0.05, (al, slope(E1))
    assert abs(slope(E0) - (al + 0.5)) < 0.05, (al, slope(E0))
    Cup = (al - 1) ** 2 / (2 * al - 1) + al**2 * (al - 1) ** 2 / np.pi**2 * sum(
        j ** (2 * al - 4) for j in range(1, 100000)
    )
    for N, e in zip(levels, E1):
        low = (al - 1) ** 2 / (2 * al - 1) * (1 / N) ** (2 * al - 1)
        assert low <= e**2 <= Cup * (1 / N) ** (2 * al - 1)
# alpha = 3/2 の上下の評価（演習）
for N in levels + [1024, 4096]:
    h = 1 / N
    e2 = sing(1.5, N)[0] ** 2
    assert e2 <= h**2 * (1 / 8 + 9 * (1 + np.log(N)) / (16 * np.pi**2))
    assert e2 >= h**2 * (1 / 8 + 3 / 64 * (np.log(N + 1) - np.log(2)))

# 係数が要素の中で跳ぶ（k1=1, k2=4、N は奇数）
ak = lambda z: np.where(z < 0.5, 1.0, 4.0)
ue = lambda z: np.where(z < 0.5, 0.35 * z - z**2 / 2, (0.35 * z - z**2 / 2 + 0.15) / 4)
due = lambda z: np.where(z < 0.5, 0.35 - z, (0.35 - z) / 4)
odd = [65, 129, 257, 513, 1025, 2049]  # 粗い N では O(h) の滑らかな部分が残るので細かくとる
J1, J0 = [], []
for N in odd:
    nd, U = assemble(N, ak, zero, one, breaks=(0.5,))
    e1, e0 = errors(nd, U, ue, due, breaks=(0.5,))
    assert e1 >= np.sqrt(1 / N) / 40
    J1.append(e1)
    J0.append(e0)
s1 = -np.polyfit(np.log(odd), np.log(J1), 1)[0]
assert abs(s1 - 0.5) < 0.05, s1
s0 = -np.polyfit(np.log(odd), np.log(J0), 1)[0]
assert abs(s0 - 1) < 0.1, s0
h = sp.symbols("h", positive=True)
mL = sp.integrate(R(7, 20) - x, (x, R(1, 2) - h / 2, R(1, 2))) / (h / 2)
mR = sp.integrate((R(7, 20) - x) / 4, (x, R(1, 2), R(1, 2) + h / 2)) / (h / 2)
assert sp.expand(mL - mR - (R(-9, 80) + 5 * h / 16)) == 0

# ---------- アダマール ----------
for n in range(1, 8):
    m, cn = 4**n, R(1, 2**n)
    assert m * cn**2 == 1
for beta in [R(1, 2), R(1, 1), R(3, 2)]:
    assert 4**1 * R(1, 1) * 2 ** (-2 * beta) == 2 ** (2 * (1 - beta))
r = sp.symbols("r", positive=True)
for m in [1, 3, 8]:  # ∫|∇(r^m cos mθ)|^2 = π m
    val = sp.integrate((m * r ** (m - 1)) ** 2 * r, (r, 0, 1)) * 2 * sp.pi
    assert sp.simplify(val - sp.pi * m) == 0

# ---------- 演習 ----------
assert 2 * sp.integrate(x**2, (x, 0, R(1, 2))) == R(1, 12)  # A1
assert R(1, 12) ** 0.5 <= 1 / np.pi
tent = lambda y: (R(2, 3), R(1, 3))
assert R(1, 3) * R(2, 3) ** 2 + R(2, 3) * R(1, 3) ** 2 == R(2, 9)  # A2
for poly in [x * (1 - x), x**2 * (1 - x)]:
    lhs = sp.integrate(R(2, 3) * sp.diff(poly, x), (x, 0, R(1, 3))) + sp.integrate(
        -R(1, 3) * sp.diff(poly, x), (x, R(1, 3), 1)
    )
    assert sp.simplify(lhs - poly.subs(x, R(1, 3))) == 0
p = x * (1 - x)  # A3
Bpp = sp.integrate(sp.diff(p, x) ** 2 + p**2, (x, 0, 1))
Fp = sp.integrate(p, (x, 0, 1))
assert Bpp == R(11, 30) and Fp == R(1, 6) and Fp / Bpp == R(5, 11)
exact = 1 - 1 / np.cosh(0.5)
assert abs(exact - 0.11318) < 5e-5 and abs(5 / 44 - 0.11364) < 5e-5
assert abs((1 - 2 / (1.6487 + 0.6065)) - 0.1132) < 1e-4
ex = 1 - sp.cosh(x - R(1, 2)) / sp.cosh(R(1, 2))
assert sp.simplify(-sp.diff(ex, x, 2) + ex - 1) == 0 and sp.simplify(ex.subs(x, 0)) == 0

# C1: -u'' + b u' = f
for b in [1.0, 5.0, 30.0]:
    u = lambda z: np.sin(2 * np.pi * z)
    du = lambda z: 2 * np.pi * np.cos(2 * np.pi * z)
    f = lambda z: 4 * np.pi**2 * np.sin(2 * np.pi * z) + b * du(z)
    ddu = 4 * np.pi**2 / np.sqrt(2)
    M = 1 + b / np.pi
    for N in [8, 32, 128]:
        nodes = np.linspace(0, 1, N + 1)
        h = 1 / N
        K = (np.diag(2 * np.ones(N - 1)) - np.diag(np.ones(N - 2), 1) - np.diag(np.ones(N - 2), -1)) / h
        K = K + b * (np.diag(0.5 * np.ones(N - 2), 1) - np.diag(0.5 * np.ones(N - 2), -1))
        F = assemble(N, one, zero, f)[1]  # 荷重だけを作り直す
        load = np.array(
            [
                quad(lambda z: f(z) * (z - nodes[i - 1]) / h, nodes[i - 1], nodes[i])
                + quad(lambda z: f(z) * (nodes[i + 1] - z) / h, nodes[i], nodes[i + 1])
                for i in range(1, N)
            ]
        )
        U = np.zeros(N + 1)
        U[1:-1] = np.linalg.solve(K, load)
        e1, e0 = errors(nodes, U, u, du)
        assert e1 <= M * h / np.pi * ddu
        assert e0 <= M**3 * (h / np.pi) ** 2 * ddu
        assert np.sqrt(quad(lambda z: f(z) ** 2, 0, 0.5) + quad(lambda z: f(z) ** 2, 0.5, 1)) * M >= ddu

# ---------- 円周の H^{1/2} の二重積分（フェイェール核） ----------
tt = 2 * np.pi * (np.arange(4096) + 0.5) / 4096
for m in [1, 2, 4, 16, 64]:
    val = np.mean(np.sin(m * tt / 2) ** 2 / np.sin(tt / 2) ** 2) * 2 * np.pi
    assert abs(val - 2 * np.pi * m) < 1e-8 * m
assert all(4**n * (2.0**-n) ** 2 == 1 for n in range(1, 12))

# ---------- 長方形でのポアンカレの不等式とポアソン方程式 ----------
for l1, l2 in [(1.0, 1.0), (0.5, 3.0), (4.0, 0.2)]:
    for j in [1, 2, 3]:
        for k in [1, 2, 3]:
            lam = (j * np.pi / l1) ** 2 + (k * np.pi / l2) ** 2  # 固有値
            assert 1 / np.sqrt(lam) <= min(l1, l2) / np.pi

if __name__ == "__main__":
    for key, (E1, E0) in table.items():
        print(key, "H1", " ".join(f"({n},{v:.4e})" for n, v in zip(levels, E1)), f"slope={slope(E1):.3f}")
        print(key, "L2", " ".join(f"({n},{v:.4e})" for n, v in zip(levels, E0)), f"slope={slope(E0):.3f}")
    print("jump H1", " ".join(f"({n},{v:.4e})" for n, v in zip(odd, J1)), f"slope={s1:.3f} L2 slope={s0:.3f}")
    print("all assertions passed")
