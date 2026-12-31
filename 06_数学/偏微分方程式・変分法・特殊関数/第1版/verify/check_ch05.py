"""第5章の数値・恒等式・反例の点検。乱数は使わない。不一致があれば非0で終了する。

5点公式の次数の合否基準（誤差は内部格子点の最大値）:
  滑らかな解は次数2（本文で証明）。z^2 log z は2、sqrt(z) は0.5、L字形は2/3（尺度の議論による目安）。
  いずれも実測の次数が目安から0.2以内なら合格とする。
  この基準の数値は、予備計算の結果を見た後に書いた（予想の次数は計算の前に考えたが、固定して記録していない）。
"""
import numpy as np
import scipy.sparse as sp
import sympy as sy
from scipy.integrate import quad
from scipy.sparse.linalg import spsolve

PI = np.pi


def circle_mean(f, x, y, r, n=4000):
    t = 2 * PI * (np.arange(n) + 0.5) / n
    return f(x + r * np.cos(t), y + r * np.sin(t)).mean()


def lap(e, vs):
    return sy.simplify(sum(sy.diff(e, v, 2) for v in vs))


X, Y, Z = sy.symbols("x y z", real=True)
rho = sy.sqrt(X**2 + Y**2 + Z**2)
# 調和・非調和の例
assert lap(sy.log(sy.sqrt(X**2 + Y**2)), [X, Y]) == 0
assert lap(1 / rho, [X, Y, Z]) == 0
assert sy.simplify(lap(sy.log(rho), [X, Y, Z]) - 1 / rho**2) == 0
# 基本解の流束 = -1
assert abs(2 * PI * 0.7 * (-1 / (2 * PI * 0.7)) + 1) < 1e-12
assert abs(4 * PI * 0.7**2 * (-1 / (4 * PI * 0.7**2)) + 1) < 1e-12
# 平均値の性質と (H2) を外した反例
u = lambda a, b: a**2 - b**2
assert abs(circle_mean(u, 0.3, -1.2, 2.0) - u(0.3, -1.2)) < 1e-10
assert abs(circle_mean(lambda a, b: a**2 + b**2, 0.3, -1.2, 2.0) - (0.09 + 1.44 + 4)) < 1e-10
lg = lambda a, b: 0.5 * np.log(a**2 + b**2)
for r in (0.2, 0.9):
    assert abs(circle_mean(lg, 0.5, 0.0, r) - np.log(max(0.5, r))) < 1e-8
# 1点だけ不連続な反例
P0 = (1 - X**2 - Y**2) / ((X - 1) ** 2 + Y**2)
assert lap(P0, [X, Y]) == 0
assert sy.simplify(P0.subs({X: sy.Rational(1, 2), Y: 0})) == 3
# x1x2, ハルナックの反例 u=x1
assert lap(X * Y, [X, Y]) == 0
# ポアソン核: Δ=0, 総和1, 表示
R = 1.7
x1, x2, x3 = sy.symbols("a b c", real=True)
for n, vs, xi in ((2, [x1, x2], [sy.Rational(3, 5), sy.Rational(4, 5)]),
                  (3, [x1, x2, x3], [sy.Rational(2, 3), sy.Rational(2, 3), sy.Rational(1, 3)])):
    r2 = sum(v**2 for v in vs)
    K = (1 - r2) / sum((v - s) ** 2 for v, s in zip(vs, xi)) ** sy.Rational(n, 2)
    assert lap(K, vs) == 0


def pois2(g, x, y, R, m=4000):
    t = 2 * PI * (np.arange(m) + 0.5) / m
    xi, et = R * np.cos(t), R * np.sin(t)
    P = (R**2 - x**2 - y**2) / (2 * PI * R * ((x - xi) ** 2 + (y - et) ** 2))
    return np.sum(P * g(t)) * R * 2 * PI / m


assert abs(pois2(lambda t: np.ones_like(t), 0.5, 0.3, R) - 1) < 1e-10
assert abs(pois2(lambda t: np.cos(2 * t), 0.5, 0.3, R) - (0.25 - 0.09) / R**2) < 1e-10
# 跳びのある境界値: 直径上で 1/2（対称な点列で評価）
assert abs(pois2(lambda t: (np.sin(t) > 0).astype(float), 0.6, 0.0, 1.0, 20000) - 0.5) < 1e-8
# 3次元: 総和1 と g=xi_3
for rr in (0.2, 0.8):
    K = lambda c: (1 - rr**2) / (4 * PI * (1 + rr**2 - 2 * rr * c) ** 1.5)
    assert abs(quad(lambda c: 2 * PI * K(c), -1, 1)[0] - 1) < 1e-10
    assert abs(quad(lambda c: 2 * PI * K(c) * c, -1, 1)[0] - rr) < 1e-10
# 鏡像の点とグリーン関数
R = 1.3
for n in (2, 3):
    E = (lambda d: -np.log(d) / (2 * PI)) if n == 2 else (lambda d: 1 / (4 * PI * d))
    x = np.array([0.3, -0.5, 0.2][:n])
    y = np.array([-0.4, 0.1, 0.6][:n])
    Qf = lambda a, b: a @ a * (b @ b) / R**2 - 2 * a @ b + R**2
    G = lambda a, b: E(np.linalg.norm(a - b)) - E(np.sqrt(Qf(a, b)))
    assert abs(Qf(x, y) - np.sum((x - y) ** 2) - (R**2 - x @ x) * (R**2 - y @ y) / R**2) < 1e-12
    assert G(x, y) > 0 and abs(G(x, y) - G(y, x)) < 1e-12
    b = y / np.linalg.norm(y) * R
    assert abs(G(x, b)) < 1e-12
    e = 1e-5
    dn = (G(x, b * (1 - 0 * e)) - G(x, b * (1 - e))) / (R * e)
    P = (R**2 - x @ x) / ((2 * PI if n == 2 else 4 * PI) * R * np.linalg.norm(x - b) ** n)
    assert abs(-dn - P) < 1e-4
    xs = R**2 * x / (x @ x)
    assert abs(np.linalg.norm(b - xs) / np.linalg.norm(b - x) - R / np.linalg.norm(x)) < 1e-12
# 1次元との一致
for a in np.linspace(0.05, 0.95, 7):
    for b in np.linspace(0.05, 0.95, 7):
        assert abs(-abs(a - b) / 2 + (a + b - 2 * a * b) / 2 - min(a, b) * (1 - max(a, b))) < 1e-12
# 基本解の表示: f=(1-s^2)^3_+ （3次元・演習B4、2次元の遠方）
phi = lambda s: (1 - s * s) ** 3 if s < 1 else 0.0


def u3(r):
    a = quad(lambda s: phi(s) * s * s, 0, min(r, 1))[0] / r if r > 0 else 0
    return a + quad(phi, min(r, 1), 1, weight=None)[0] * 0 + quad(lambda s: phi(s) * s, min(r, 1), 1)[0]


assert abs(u3(1e-9) - 1 / 8) < 1e-7 and abs(u3(2.0) - 16 / (315 * 2)) < 1e-12
assert sy.integrate((1 - X**2) ** 3 * X, (X, 0, 1)) == sy.Rational(1, 8)
assert sy.integrate((1 - X**2) ** 3 * X**2, (X, 0, 1)) == sy.Rational(16, 315)
for r in (0.3, 0.7):  # -Δu = f
    d = 1e-3
    l = (u3(r + d) - 2 * u3(r) + u3(r - d)) / d**2 + 2 / r * (u3(r + d) - u3(r - d)) / (2 * d)
    assert abs(-l - phi(r)) < 1e-4
m = 2 * PI * quad(lambda s: phi(s) * s, 0, 1)[0]
r = 5.0
u2 = quad(lambda s: -np.log(max(r, s)) * phi(s) * s, 0, 1)[0]
assert abs(u2 + m / (2 * PI) * np.log(r)) < 1e-12
# 定理の例: φ=(1-r^2)^5, f=-Δφ
_r = sy.Symbol("r", positive=True)
_phi = (1 - _r**2) ** 5
assert sy.simplify(-(_phi.diff(_r, 2) + 2 / _r * _phi.diff(_r)) - 10 * (1 - _r**2) ** 3 * (3 - 11 * _r**2)) == 0
_f = 10 * (1 - _r**2) ** 3 * (3 - 11 * _r**2)
assert sy.integrate(_f * _r, (_r, 0, 1)) == 1  # u(0)=∫f(s)s ds
assert sy.integrate(_f * _r**2, (_r, 0, 1)) == 0  # 総量0（外で u=0）
# 発散する例: ∫_{B_R} E
for Rb in (10.0, 100.0):
    assert abs(quad(lambda s: s, 0, Rb)[0] - Rb**2 / 2) < 1e-6
    assert abs(quad(lambda s: -np.log(s) * s, 0, Rb)[0] + Rb**2 / 2 * (np.log(Rb) - 0.5)) < 1e-5
assert lap(-(X**2 + Y**2) / 4, [X, Y]) == -1 and lap(-(X**2 + Y**2 + Z**2) / 6, [X, Y, Z]) == -1
# ノイマン
w = -X**2 - Y**2 + X * Y
assert lap(w, [X, Y]) == -4
th = sy.symbols("t")
dr = (X * sy.diff(w, X) + Y * sy.diff(w, Y)).subs({X: sy.cos(th), Y: sy.sin(th)})
assert sy.simplify(dr - (-2 + sy.sin(2 * th))) == 0
assert sy.solve(4 * sy.pi + 2 * sy.pi * sy.Symbol("k"))[0] == -2
# 特異点と膜
for d in (1e-1, 1e-3):
    en = quad(lambda s: 2 * PI * s / (s * np.log(1 / d)) ** 2, d, 1)[0]
    assert abs(en - 2 * PI / np.log(1 / d)) < 1e-9
assert abs(np.log10(2) / 2 - 0.1505) < 1e-4 and abs((2 - 1) / (100 - 1) - 1 / 99) < 1e-15
# 演習
uA = X**2 - Y**2 + 3 * X + 1
assert lap(uA, [X, Y]) == 0 and uA.subs({X: 1, Y: 2}) == 1
tt = np.linspace(0, 2 * PI, 2000001)
vals = np.cos(tt) ** 2 - np.sin(tt) ** 2 + 3 * np.cos(tt) + 1
assert abs(vals.max() - 5) < 1e-9 and abs(vals.min() + 9 / 8) < 1e-9
uA2 = sy.Rational(1, 2) - (X**2 - Y**2) / 2
assert lap(uA2, [X, Y]) == 0
assert sy.simplify(uA2.subs({X: sy.cos(th), Y: sy.sin(th)}) - sy.sin(th) ** 2) == 0
for k in (1, 3, 5):
    assert lap(sy.expand((X + sy.I * Y) ** k).as_real_imag()[0], [X, Y]) == 0
w1 = sy.sin(sy.pi * X) * sy.sin(sy.pi * Y)
assert sy.simplify(lap(w1, [X, Y]) + 2 * sy.pi**2 * w1) == 0


# 5点公式
def solve(N, g, inside, x0, x1):
    xs = x0 + (x1 - x0) / N * np.arange(N + 1)
    A, B = np.meshgrid(xs, xs, indexing="ij")
    I = inside(A, B)
    idx = -np.ones(A.shape, int)
    idx[I] = np.arange(I.sum())
    U = g(A, B)
    rows, cols, vals, rhs = [], [], [], np.zeros(I.sum())
    for i, j in zip(*np.nonzero(I)):
        k = idx[i, j]
        rows.append(k), cols.append(k), vals.append(4)
        for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
            if I[a, b]:
                rows.append(k), cols.append(idx[a, b]), vals.append(-1)
            else:
                rhs[k] += U[a, b]
    M = sp.csr_matrix((vals, (rows, cols)), shape=(len(rhs),) * 2)
    return np.abs(spsolve(M, rhs) - U[I]).max()


square = lambda a, b: (a > 1e-12) & (a < 1 - 1e-12) & (b > 1e-12) & (b < 1 - 1e-12)


def lshape(a, b):
    return (np.abs(a) < 1 - 1e-12) & (np.abs(b) < 1 - 1e-12) & ~((a > -1e-12) & (b < 1e-12))


def g_smooth(a, b):
    return np.sin(PI * a) * np.sinh(PI * b) / np.sinh(PI)


def g_log(a, b):
    r = np.hypot(a, b)
    t = np.arctan2(b, a)
    return r**2 * (t * np.cos(2 * t) + np.log(np.where(r > 0, r, 1)) * np.sin(2 * t))


def g_sqrt(a, b):
    return np.sqrt(np.hypot(a, b)) * np.sin(np.arctan2(b, a) / 2)


def g_L(a, b):
    t = np.mod(np.arctan2(b, a), 2 * PI)
    return np.hypot(a, b) ** (2 / 3) * np.sin(2 * t / 3)


cases = [("smooth", g_smooth, square, 0, 1, [16, 32, 64], 2.0, [1.11e-3, 2.78e-4, 6.96e-5]),
         ("z2logz", g_log, square, 0, 1, [16, 32, 64], 2.0, [3.05e-4, 7.88e-5, 2.00e-5]),
         ("sqrtz", g_sqrt, square, 0, 1, [16, 32, 64], 0.5, [1.37e-3, 9.72e-4, 6.87e-4]),
         ("Lshape", g_L, lshape, -1, 1, [32, 64, 128, 256], 2 / 3, [1.30e-2, 8.30e-3, 5.25e-3, 3.31e-3])]
for name, g, reg, a, b, Ns, order, table in cases:
    e = [solve(N, g, reg, a, b) for N in Ns]
    p = [np.log2(e[i] / e[i + 1]) for i in range(len(e) - 1)]
    print(name, ["%.4e" % v for v in e], ["%.3f" % v for v in p])
    assert all(abs(q - order) < 0.2 for q in p), name
    assert all(abs(v / t - 1) < 6e-3 for v, t in zip(e, table)), name
    if name == "smooth":
        assert all(v <= PI**4 / (12 * N**2) for v, N in zip(e, Ns))
print("check_ch05: OK")
