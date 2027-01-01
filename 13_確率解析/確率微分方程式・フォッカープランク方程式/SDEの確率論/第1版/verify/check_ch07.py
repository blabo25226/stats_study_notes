"""第7章の式の検算。どれか1つでも合わなければ assert で止まる。

記号計算に加えて、差分商、数値積分、連立方程式の数値解など、別の方法でも確かめる。
"""
import numpy as np
import sympy as sp
from scipy.integrate import quad, solve_ivp
from scipy.stats import norm


def Lnum(V, b, s, x, h=1e-4):
    """1次元の LV を差分商で計算する。"""
    d1 = (V(x + h) - V(x - h)) / (2 * h)
    d2 = (V(x + h) - 2 * V(x) + V(x - h)) / h**2
    return b(x) * d1 + 0.5 * s(x) ** 2 * d2


def close(a, b, tol=1e-5):
    assert abs(a - b) <= tol * (1 + abs(b)), (a, b)


pts = [-1.7, -0.4, 0.3, 0.9, 2.1]

for x in pts:
    # べき V=|x|^p（線形）
    mu, sg, p = 0.25, 1.0, 0.3
    close(Lnum(lambda y: abs(y) ** p, lambda y: mu * y, lambda y: sg * y, x),
          p * (mu + (p - 1) * sg**2 / 2) * abs(x) ** p)
    # |x|^{3/2} の例
    close(Lnum(lambda y: abs(y) ** 1.5, lambda y: -y, lambda y: y, x), -9 / 8 * abs(x) ** 1.5)
    # sigma(0)=0 を外した反例
    close(Lnum(lambda y: abs(y) ** 0.5, lambda y: 0, lambda y: 1, x), -abs(x) ** -1.5 / 8)
    close(Lnum(lambda y: abs(y) ** 0.5, lambda y: -y, lambda y: 1, x),
          -0.5 * abs(x) ** 0.5 - abs(x) ** -1.5 / 8)
    # 例題（3次）と演習A2
    close(Lnum(lambda y: y * y, lambda y: -y + y**3, lambda y: y, x), -x**2 + 2 * x**4)
    close(Lnum(lambda y: y * y, lambda y: -y**3, lambda y: y, x), x**2 * (1 - 2 * x**2))
    close(Lnum(lambda y: abs(y) ** 0.5, lambda y: -y**3, lambda y: y, x),
          (-x**2 / 2 - 1 / 8) * abs(x) ** 0.5)
    # arctan の反例
    b = lambda y: y**3 / (1 + y**2)
    close(Lnum(lambda y: np.arctan(abs(y)), b, lambda y: y, x), 0.0)
    close(Lnum(lambda y: np.sqrt(np.arctan(abs(y))), b, lambda y: y, x),
          -x**2 / (8 * (1 + x**2) ** 2 * np.arctan(abs(x)) ** 1.5))

# 原点に着かない補題の不等式（係数を線形にとって確かめる）
rng = np.random.default_rng(7)
for _ in range(2000):
    d, m = 3, 2
    A = rng.normal(size=(d, d))
    B = rng.normal(size=(m, d, d))
    y = rng.normal(size=d)
    bb = A @ y
    S = np.stack([B[k] @ y for k in range(m)], axis=1)
    K = max(np.linalg.norm(bb), np.linalg.norm(S)) / np.linalg.norm(y)
    n2 = y @ y
    LV = -2 * y @ bb / n2**2 - np.sum(S**2) / n2**2 + 4 * np.sum((S.T @ y) ** 2) / n2**3
    assert LV <= (2 * K + 4 * K**2) / n2 + 1e-9

# 指数 Lambda(p)：数値積分で E|X_t|^p
mu, sg, t = 0.25, 1.0, 2.0
for p in [0.2, 0.5, 1.0]:
    val = quad(lambda z: np.exp(p * ((mu - sg**2 / 2) * t + sg * np.sqrt(t) * z)) * norm.pdf(z), -12, 12)[0]
    close(np.log(val) / t, p * mu + p * (p - 1) * sg**2 / 2, 1e-8)
assert abs(0.5 * mu + 0.5 * (-0.5) * sg**2 / 2 * 1) < 1 and abs(0.5 * mu + 0.5 * (-0.5) * sg**2 / 2) < 1e-12
close(1 - 2 * 0.06 / 0.4**2, 0.25, 1e-12)
close(0.06 - 0.4**2 / 2, -0.02, 1e-12)

# (E) であって (D) でない常微分方程式
for x0 in [2.0, 5.0, 10.0]:
    T = x0**2 / 4
    sol = solve_ivp(lambda _, x: -x / (1 + x**2), (0, T), [x0], rtol=1e-10, atol=1e-12)
    xT = sol.y[0, -1]
    close(xT**2 / 2 + np.log(xT), x0**2 / 2 + np.log(x0) - T, 1e-7)
    assert xT**2 >= x0**2 / 2

# 回転の雑音：定常密度の数値積分と、前進方程式の差分行列で2通り
for nu in [2.5, 3.0, 6.0]:
    k = 2 / nu**2
    num = quad(lambda f: np.cos(f) * np.exp(k * np.cos(f)), 0, 2 * np.pi)[0]
    den = quad(lambda f: np.exp(k * np.cos(f)), 0, 2 * np.pi)[0]
    m = num / den
    n = 400
    h = 2 * np.pi / n
    f = h * np.arange(n)
    G = np.zeros((n, n))
    for i in range(n):
        drift = -4 * np.sin(f[i])
        diff = 2 * nu**2
        G[i, (i + 1) % n] += diff / h**2 + drift / (2 * h)
        G[i, (i - 1) % n] += diff / h**2 - drift / (2 * h)
        G[i, i] -= 2 * diff / h**2
    M = G.T.copy()
    M[0, :] = 1
    rhs = np.zeros(n)
    rhs[0] = 1
    pi = np.linalg.solve(M, rhs)
    close(pi @ np.cos(f), m, 1e-3)
    assert m <= k and -1 + 2 * m <= -1 + 4 / nu**2 < 0
close(-1 + 4 / 9, -5 / 9, 1e-12)

# 回転の系：伊藤型への書き直しと極座標（記号計算）
th, nu_, R = sp.symbols("theta nu R")
A = sp.diag(1, -3)
J = sp.Matrix([[0, -1], [1, 0]])
u = sp.Matrix([sp.cos(th), sp.sin(th)])
rho_d = -1 + 2 * sp.cos(2 * th)
th_d = -2 * sp.sin(2 * th)
drift = rho_d * u + th_d * u.diff(th) + nu_**2 / 2 * u.diff(th, 2)
assert sp.simplify(sp.expand_trig(drift - (A - nu_**2 / 2 * sp.eye(2)) * u)) == sp.zeros(2, 1)
assert sp.simplify(u.diff(th) - J * u) == sp.zeros(2, 1)

# 演習B1：det の伊藤の公式の係数
a11, a12, a21, a22, u1, u2, v1, v2 = sp.symbols("a11 a12 a21 a22 u1 u2 v1 v2")
M_ = sp.Matrix([[a11, a12], [a21, a22]]) - nu_**2 / 2 * sp.eye(2)
uu, vv = sp.Matrix([u1, u2]), sp.Matrix([v1, v2])
det = lambda a, b: sp.Matrix.hstack(a, b).det()
dr = det(M_ * uu, vv) + det(uu, M_ * vv) + nu_**2 * det(J * uu, J * vv)
assert sp.simplify(dr - (a11 + a22) * det(uu, vv)) == 0
assert sp.simplify(det(J * uu, vv) + det(uu, J * vv)) == 0

# 演習B2：リヤプノフ型の方程式を数値で解いて式と比べる
for s in [0.0, 0.7, 1.3]:
    A_ = np.array([[0, 1], [-1, -1.0]])
    B_ = np.array([[0, 0], [s, 0.0]])
    op = np.kron(A_.T, np.eye(2)) + np.kron(np.eye(2), A_.T) + np.kron(B_.T, B_.T)
    Q = np.linalg.solve(op, -np.eye(2).ravel()).reshape(2, 2)
    s2 = s * s
    F = np.array([[(6 + s2) / (2 * (2 - s2)), (2 + s2) / (2 * (2 - s2))],
                  [(2 + s2) / (2 * (2 - s2)), 2 / (2 - s2)]])
    assert np.allclose(Q, F)
    assert np.all(np.linalg.eigvalsh(F) > 0)
    close(np.linalg.det(F), (20 - s**4) / (4 * (2 - s2) ** 2))
    for x in np.linspace(-1, 1, 41):
        assert abs(np.sin(x) - x) <= x * x + 1e-15

# 例題（2次の剰余）：q=1
q = sp.symbols("q")
assert sp.solve(-2 * q + q + 1, q) == [1]

# 標本数の例題。付表の値（4桁）と正確な値の両方で
assert round(norm.sf(3), 4) == 0.0013 and round(norm.sf(2), 4) == 0.0228
assert norm.sf(3) <= 0.00135 and norm.sf(2) <= 0.02285
close(100 * 0.00135 + 2 * 0.02285, 0.1807, 1e-12)
assert 100 * norm.sf(3) + 2 * norm.sf(2) <= 0.1807
assert int(np.ceil((0.5 - 2 * 0.02285) / 0.00135)) == 337
assert 740 < 1 / 0.00135 and 1 / 0.00125 <= 800 + 1e-9
# 期待値の分解 E[X; F^c] = e^{mu t} P(Z<-k)
t, k = 25.0, 2.0
w = t - k * np.sqrt(t)  # sigma=1
val = quad(lambda z: np.exp(-t / 2 + np.sqrt(t) * z) * norm.pdf(z), -40, w / np.sqrt(t))[0]
close(val, norm.cdf(-k), 1e-8)
B = 1000 * norm.sf(4) + 2 * norm.cdf(-2)
close(B, 0.077, 1e-2)

# 演習C2：log I と log U のドリフト
I, be, de, s = sp.symbols("I beta delta sigma")
bI = be * I * (1 - I) - de * I
sI = s * I * (1 - I)
f = lambda uu_: be * uu_ - de - s**2 / 2 * uu_**2
assert sp.simplify(bI / I - (sI / I) ** 2 / 2 - f(1 - I)) == 0
U = 1 - I
assert sp.simplify(-bI / U - (sI / U) ** 2 / 2 - (-be * I + de * I / U - s**2 * I**2 / 2)) == 0

# 演習C1：負のべき
x, p, mu_, r, qq = sp.symbols("x p mu r q", positive=True)
V = x ** (-p)
LV = (mu_ * x + r) * V.diff(x) + (s * x + qq) ** 2 / 2 * V.diff(x, 2)
assert sp.simplify(LV - p * V * (-mu_ - r / x + (p + 1) / 2 * (s + qq / x) ** 2)) == 0

# 例題（長さの2乗では判定できない行列）：式の Q と数値解を比べる
for s_ in [0.0, 0.8, 1.3]:
    A_ = np.array([[-1, 4], [0, -1.0]])
    al = 1 - s_**2 / 2
    op = np.kron(A_.T, np.eye(2)) + np.kron(np.eye(2), A_.T) + s_**2 * np.eye(4)
    Qn = np.linalg.solve(op, -np.eye(2).ravel()).reshape(2, 2)
    Qf = np.array([[1 / (2 * al), 1 / al**2], [1 / al**2, 1 / (2 * al) + 4 / al**3]])
    assert np.allclose(Qn, Qf) and np.all(np.linalg.eigvalsh(Qf) > 0)
    close(np.linalg.det(Qf), 1 / (4 * al**2) + 1 / al**4)
    assert -1 - s_**2 / 2 <= -1 / (2 * np.linalg.eigvalsh(Qf)[-1])
assert np.allclose(np.linalg.eigvalsh(np.array([[-2, 4], [4, -2.0]])), [-6, 2])
# 尺度関数による V：LV=0 を差分商で確かめる
from scipy.integrate import quad as _q
V_ = lambda y: _q(lambda z: z**2 * np.exp(-z**2), 0, abs(y), epsabs=1e-14, epsrel=1e-14)[0]
for x_ in [0.4, 1.1]:
    close(Lnum(V_, lambda y: -y + y**3, lambda y: y, x_, h=1e-3), 0.0, 1e-4)
assert [round(1 / norm.sf(v)) for v in (0, 2, 3)][:2] == [2, 44]

# (H1)の上からの評価を外した反例：V=|x|exp(x^2/2) で LV=-V
for x_ in pts:
    V_ = lambda y: abs(y) * np.exp(y * y / 2)
    close(Lnum(V_, lambda y: -y / (1 + y * y), lambda y: 0, x_), -V_(x_))
    assert V_(x_) >= abs(x_)
    # (H2)を外した例：xdot=x, V=x^2
    close(Lnum(lambda y: y * y, lambda y: y, lambda y: 0, x_), 2 * x_**2)
    # V=|x| の g=sigma V'/V（線形では sigma、演習7.2では 1）
    close(x_ * (abs(x_ + 1e-6) - abs(x_ - 1e-6)) / 2e-6 / abs(x_), 1.0)
# 演習B3(3)：N(t,t) から抽出して重みを掛けた値は定数 e^{t/4}
t = 25.0
for w_ in [10.0, 25.0, 40.0]:
    ratio = norm.pdf(w_, 0, np.sqrt(t)) / norm.pdf(w_, t, np.sqrt(t))
    close(np.log(ratio), -w_ + t / 2, 1e-9)
    close(np.log(ratio) - t / 4 + w_, t / 4, 1e-9)
# 乱数実験の割合の95%信頼区間
half = 1.96 * np.sqrt(0.025 * 0.975 / 400)
assert round(0.025 - half, 3) == 0.01 and round(0.025 + half, 3) == 0.04

print("check_ch07: all assertions passed")
