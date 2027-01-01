"""第3章の本文と解答の数値・恒等式・有限の反例を確かめる。

方針：本文の式を写すだけでなく、公式の1歩を数値的に解く、固有値を直接計算する、
総当たりで根を調べる、適応刻みの参照解と比べる、などの別の方法で同じ値を確かめる。
合否：assert がすべて通れば 0、そうでなければ非0で終わる。乱数は種 20270102 を固定する。
許容誤差は各 assert に書く。
"""
import platform
import warnings

import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve

print("python", platform.python_version(), "numpy", np.__version__, "scipy", scipy.__version__)
rng = np.random.default_rng(20270102)
# fsolve の「これ以上改善できない」という警告は無視する（残差は下で assert する）
warnings.filterwarnings("ignore", message="xtol")
warnings.filterwarnings("ignore", message="The iteration is not making")


def theta_step(f, t, y, h, th):
    """theta 法の1歩を、公式を使わず方程式を数値的に解いて求める。"""
    y = np.atleast_1d(np.asarray(y, float))
    g = lambda u: u - y - h * ((1 - th) * np.asarray(f(t, y)) + th * np.asarray(f(t + h, u)))
    u = fsolve(g, y, xtol=1e-14)
    assert np.linalg.norm(g(u)) < 1e-8 * (1 + np.linalg.norm(u))
    return u


def run(f, y0, h, n, th, t0=0.0):
    ys = [np.atleast_1d(np.asarray(y0, float))]
    for k in range(n):
        ys.append(theta_step(f, t0 + k * h, ys[-1], h, th))
    return np.array(ys)


def test_problem(lam):
    return lambda t, y: -lam * (y - np.cos(t)) - np.sin(t)


# ---- 最初の問い ----
for y0 in (1.0, 1.5):
    s = solve_ivp(test_problem(50), (0, 2), [y0], method="Radau", rtol=1e-11, atol=1e-13,
                  dense_output=True)
    t = np.linspace(0, 2, 301)
    assert np.max(np.abs(s.sol(t)[0] - np.cos(t) - (y0 - 1) * np.exp(-50 * t))) < 1e-7
errs = []
for h in (0.038, 0.042):
    n = int(round(4 / h))
    y, e = 1.0, 0.0
    worst = 0.0
    for k in range(n):
        t = k * h
        y = y + h * test_problem(50)(t, y)
        e = (1 - h * 50) * e + (np.cos(t) - h * np.sin(t) - np.cos(t + h))  # 誤差の漸化式
        assert abs(e - (y - np.cos(t + h))) < 1e-9 * (1 + abs(e))
        worst = max(worst, abs(y - np.cos(t + h)))
    errs.append(worst)
assert abs(errs[0] - 7.2e-4) < 0.05e-4 and abs(errs[1] - 3.6) < 0.05, errs

# ---- 陽的オイラー法の刻みの上限（複素固有値を含む行列の累乗で確かめる） ----
B = np.array([[-0.5, 3.0, 0, 0], [-3.0, -0.5, 0, 0], [0, 0, -4.0, 0], [0, 0, 0, -10.0]])
V = rng.normal(size=(4, 4))
A = V @ B @ np.linalg.inv(V)
lam = np.linalg.eigvals(A)
hb = min(2 * abs(lam.real) / abs(lam) ** 2)
assert abs(hb - 2 * 0.5 / 9.25) < 1e-9  # 最大の |lambda|=10 ではない固有値が決める
assert hb < 2 / max(abs(lam))
for fac, big in ((0.99, False), (1.01, True)):
    P = np.linalg.matrix_power(np.eye(4) + fac * hb * A, 40000)
    assert (np.linalg.norm(P) > 1e6) == big and (big or np.linalg.norm(P) < 1e-2)
J = np.array([[-1.0, 1.0], [0.0, -1.0]])
for n in (10, 11, 1000):
    P = np.linalg.matrix_power(np.eye(2) + 2 * J, n)
    assert np.allclose(P, (-1) ** n * np.array([[1, -2 * n], [0, 1]]))

# ---- theta 法 ----
for th in (0.0, 0.25, 0.5, 1.0):
    for z in (-3.0, -0.7, 0.4):
        y1 = theta_step(lambda t, y: z * y, 0, 1.0, 1.0, th)[0]
        assert abs(y1 - (1 + (1 - th) * z) / (1 - th * z)) < 1e-10
X, Y = np.meshgrid(-np.logspace(-4, 5, 300), np.concatenate([[0], np.logspace(-3, 5, 200)]))
Z = X + 1j * Y
for th in (0.5, 0.6, 1.0, 1.5):
    assert np.max(np.abs((1 + (1 - th) * Z) / (1 - th * Z))) <= 1 + 1e-12
for th in (0.0, 0.25, 0.49):
    assert np.max(np.abs((1 + (1 - th) * Z) / (1 - th * Z))) > 1
    x = 2 / (1 - 2 * th) * 1.01
    assert abs((1 - (1 - th) * x) / (1 + th * x)) > 1
for th in (0.5, 0.75, 1.0):
    lim = (1 - (1 - th) * 1e9) / (1 + th * 1e9)
    assert abs(lim + (1 - th) / th) < 1e-7
# 次数（非線形の問題 y'=-y^2+... を創成解 y=sin t+2 で）
fn = lambda t, y: -(y ** 2) + (np.sin(t) + 2) ** 2 + np.cos(t)
for th, p in ((0.25, 1), (0.5, 2), (1.0, 1)):
    E = [abs(run(fn, 2.0, 1 / n, n, th)[-1, 0] - np.sin(1) - 2) for n in (80, 160)]
    assert abs(np.log2(E[0] / E[1]) - p) < 0.1, (th, E)
for h in (0.1, 0.05):  # ずれ d の最初の項（f が y によらない例）
    assert abs(run(lambda t, y: np.array([3 * t ** 2]), 1.0, h, 1, 0.5, t0=1.0)[1, 0]
               - (1 + h) ** 3 - h ** 3 / 2) < 1e-10
    assert abs(run(lambda t, y: np.array([2 * t]), 1.0, h, 1, 0.25, t0=1.0)[1, 0]
               - (1 + h) ** 2 - (0.25 - 0.5) * 2 * h ** 2) < 1e-10

# ---- 陽的な方法は A 安定でない ----
for z in (-10.0, -100.0):
    rk = 1 + z + z ** 2 / 2 + z ** 3 / 6 + z ** 4 / 24
    assert abs(rk) > 1
    ab2 = np.roots([1, -1 - 1.5 * z, 0.5 * z])
    assert max(abs(ab2)) > 1

# ---- 陰的オイラー法の誤差の上界 ----
for lamv, h in ((1, 0.1), (50, 0.1), (1e6, 0.01)):
    n = int(round(2 / h))
    t = h * np.arange(n + 1)
    y = [1.0]
    for k in range(n):
        y.append((y[-1] + h * (lamv * np.cos(t[k + 1]) - np.sin(t[k + 1]))) / (1 + h * lamv))
    assert np.all(np.abs(np.array(y) - np.cos(t)) <= t * h / 2 + 1e-14)
s_ = np.linspace(0, 2, 200001)
assert abs(np.max(np.abs(-np.cos(s_) + 0.5 * 2500 * np.exp(-50 * s_))) - 1249) < 1e-9
for h in (0.5, 0.1, 0.001):  # nu>0 では上界を超える
    n = int(round(1 / h))
    err = run(lambda t, y: y, 1.0, h, n, 1.0)[-1, 0] - np.e
    assert err > np.e * h / 2

# ---- 不動点反復 ----
for hl, conv in ((0.9, True), (1.1, False)):
    u = 5.0
    for _ in range(300):
        u = 1.0 - hl * u
    assert (abs(u - 1 / (1 + hl)) < 1e-10) == conv
for u0 in (-3.0, 0.0, 5.0):  # h*theta*A=1: どの出発値でも収束するが極限は出発値ごとに違う
    u = u0
    for _ in range(50):
        u = 0.1 * 10 * u
    assert u == u0


# ---- BDF ----
def bdf_rho(k):
    """後退差分 sum_{j=1}^k (nabla^j y)/j の特性多項式の係数（zeta^k から）。"""
    c = np.zeros(k + 1)
    for j in range(1, k + 1):
        for i in range(j + 1):
            from math import comb
            c[i] += (-1) ** i * comb(j, i) / j
    return c


assert np.allclose(bdf_rho(2), [1.5, -2, 0.5])
for k in range(1, 10):
    r = np.roots(bdf_rho(k))
    r = np.delete(r, np.argmin(abs(r - 1)))
    assert (len(r) == 0 or max(abs(r)) < 1) == (k <= 6), k
for z in (X[::4, ::4] + 1j * Y[::4, ::4]).ravel():
    assert max(abs(np.roots([1.5 - z, -2, 0.5]))) <= 1 + 1e-9
    assert max(abs(np.roots([1.5 - np.conj(z), -2, 0.5]))) <= 1 + 1e-9
assert max(abs(np.roots([1.5 + 1e8, -2, 0.5]))) < 1e-3
for h in (0.02, 0.01):  # 局所打ち切り誤差 (2/9) h^3 y'''（y=t^3, y'''=6）
    t = 1.0
    tau = 2 / 3 * h * 3 * t ** 2 - (t ** 3 - 4 / 3 * (t - h) ** 3 + 1 / 3 * (t - 2 * h) ** 3)
    assert abs(tau / (h ** 3 * 6) - 2 / 9) < 1e-6

# ---- 拡散方程式 ----


def lap(m):
    dx = 1 / (m + 1)
    return (np.diag(-2.0 * np.ones(m)) + np.diag(np.ones(m - 1), 1)
            + np.diag(np.ones(m - 1), -1)) / dx ** 2


for m in (1, 3, 99):
    ev = np.sort(np.linalg.eigvalsh(lap(m)))
    k = np.arange(1, m + 1)
    assert np.allclose(ev, np.sort(-4 * (m + 1) ** 2 * np.sin(k * np.pi / (2 * (m + 1))) ** 2))
    hmax = 2 / abs(ev[0])
    r = hmax * (m + 1) ** 2
    assert r > 0.5
    for fac, big in ((0.98, False), (1.02, True)):
        g = max(abs(1 + fac * hmax * ev))
        assert (g > 1) == big
    if m == 1:
        assert abs(r - 1) < 1e-12
    if m == 99:
        assert abs(hmax - 5.0e-5) < 0.01e-5
        assert abs(ev[0] / ev[-1] - 4053) < 3
        assert abs(ev[0] / ev[-1] - 1 / np.tan(np.pi / 200) ** 2) < 1e-5
steps_exp = 0.5 / 5.0e-5
assert abs(steps_exp - 1e4) < 1 and 90 < steps_exp * 5 / (50 * 8) < 150
# 台形則の倍率は、固有ベクトルに1歩作用させて確かめる
m, h = 99, 0.01
Am = lap(m)
T = np.linalg.solve(np.eye(m) - h / 2 * Am, np.eye(m) + h / 2 * Am)
j = np.arange(1, m + 1)
for k in (1, 50, 99):
    v = np.sin(k * np.pi * j / 100)
    rs = h * 1e4 * np.sin(k * np.pi / 200) ** 2
    assert np.allclose(T @ v, (1 - 2 * rs) / (1 + 2 * rs) * v)

# ---- 保存量と正の値 ----


def rober(t, y):
    a, b, c = 0.04 * y[0], 1e4 * y[1] * y[2], 3e7 * y[1] ** 2
    return np.array([-a + b, a - b - c, c])


def jac(y):
    return np.array([[-0.04, 1e4 * y[2], 1e4 * y[1]],
                     [0.04, -1e4 * y[2] - 6e7 * y[1], -1e4 * y[1]],
                     [0, 6e7 * y[1], 0]])


for th in (0.5, 1.0):  # ニュートン法を1回だけ（収束していない）でも合計は保たれる
    y = np.array([1.0, 0, 0])
    for n in range(20):
        h = 0.1
        u = y + rng.normal(size=3) * 1e-3
        F = u - y - h * ((1 - th) * rober(0, y) + th * rober(0, u))
        u1 = u + np.linalg.solve(np.eye(3) - h * th * jac(u), -F)
        y = u1
        assert abs(y.sum() - 1) < 1e-12
c = np.array([1.0, 1.0])
M = np.array([[-2.0, 0], [2.0, 0]])
ys = [np.array([1.0, 0]), np.array([0.9, 0.3])]
for n in range(1, 30):
    ys.append(np.linalg.solve(1.5 * np.eye(2) - 0.3 * M, 2 * ys[n] - 0.5 * ys[n - 1]))
d1 = c @ ys[1] - c @ ys[0]
for n in range(31):
    assert abs(c @ ys[n] - 1 - 1.5 * (1 - 3.0 ** (-n)) * d1) < 1e-12
y1 = theta_step(lambda t, y: M @ y, 0, [1.0, 0], 1.5, 0.5)
assert y1[0] < 0 and abs(y1.sum() - 1) < 1e-12
ref = solve_ivp(rober, (0, 40), [1, 0, 0], method="Radau", rtol=1e-11, atol=1e-14,
                jac=lambda t, y: jac(y))
e0 = np.sort(np.linalg.eigvals(jac(np.array([1.0, 0, 0]))).real)
e40 = np.sort(np.linalg.eigvals(jac(ref.y[:, -1])).real)
assert np.allclose(e0, [-0.04, 0, 0])
assert abs(e40[0] + 3.4e3) < 50 and abs(e40[1] + 0.021) < 0.001 and abs(e40[2]) < 1e-8

# ---- 誤りやすい所 ----
assert abs(2 * np.pi / 50 - 0.126) < 0.001
r = theta_step(lambda t, y: -100 * y, 0, 1.0, 1.0, 0.5)[0]
assert abs(r + 49 / 51) < 1e-12 and abs(abs(r) ** 10 - 0.67) < 0.005
assert abs(theta_step(lambda t, y: -y, 0, 1.0, 1.0, 1.0)[0] - 0.5) < 1e-12
assert abs(0.5 - np.exp(-1) - 0.13) < 0.005
assert abs(theta_step(lambda t, y: 3 * y, 0, 1.0, 1.0, 1.0)[0] + 0.5) < 1e-12
h = 0.1
lt = lambda t: -1000 * max(0.0, 1 - t / h)
ft = lambda t, y: lt(t) * y
assert abs(theta_step(ft, 0, 1.0, h, 0.5)[0] + 49) < 1e-9
assert abs(theta_step(ft, 0, 1.0, h, 1.0)[0] - 1) < 1e-9
exact = solve_ivp(ft, (0, h), [1.0], method="Radau", rtol=1e-10, atol=1e-30).y[0, -1]
assert abs(np.log(exact) + 50) < 1e-5

# ---- 演習 ----
# A1
want = {0.0: (-2, 4), 1.0: (0.25, 0.0625), 0.5: (-0.2, 0.04)}
for th, w in want.items():
    assert np.allclose(run(lambda t, y: -10 * y, 1.0, 0.3, 2, th)[1:, 0], w)
assert abs(np.exp(-6) - 0.0025) < 5e-5
# A2
A = np.array([[-501.0, 499], [499, -501]])
assert np.allclose(np.sort(np.linalg.eigvalsh(A)), [-1000, -2])
assert max(abs(np.linalg.eigvals(np.eye(2) + 0.002 * A))) <= 1 + 1e-12
assert max(abs(np.linalg.eigvals(np.eye(2) + 0.00201 * A))) > 1
assert round(3 / 0.002) == 1500
assert np.allclose(theta_step(lambda t, y: A @ y, 0, [1.0, 0], 0.1, 1.0),
                   [511 / 1212, 499 / 1212])
# A3
for x in (0.5, 2.0, 3.0, 4.0):
    y1 = theta_step(lambda t, y: -x * y, 0, 1.0, 1.0, 1.0)[0]
    y2 = fsolve(lambda u: 1.5 * u - 2 * y1 + 0.5 + x * u, 0.0, xtol=1e-14)[0]
    assert abs(y2 - (3 - x) / ((1 + x) * (3 + 2 * x))) < 1e-10
assert abs((3 - 2) / (3 * 7) - 1 / 21) < 1e-15
# B1
fb = lambda t, y: -50 * (y - np.sin(t)) - (y - np.sin(t)) ** 3 + np.cos(t)
u, v = rng.normal(size=(2, 10000)) * 3
t = rng.uniform(0, 2, 10000)
assert np.all((fb(t, u) - fb(t, v)) * (u - v) <= -50 * (u - v) ** 2 + 1e-9)
for h in (0.01, 0.1):
    ys = run(fb, 0.0, h, int(round(2 / h)), 1.0)[:, 0]
    assert np.max(np.abs(ys - np.sin(h * np.arange(len(ys))))) <= h
for h, big in ((0.039, False), (0.042, True)):
    y, worst = 1e-4, 0.0
    for k in range(400):
        y = y + h * fb(k * h, y)
        worst = max(worst, abs(y - np.sin((k + 1) * h)))
        if worst > 1:
            break
    assert (worst > 0.05) == big, (h, worst)
# B2
H = 0.1
lt2 = lambda t: -1000 * max(0.0, 1 - t / H)
w = fsolve(lambda w: w - 1 - H * lt2(H / 2) * (1 + w) / 2, 0.0, xtol=1e-14)[0]
assert abs(w + 12 / 13) < 1e-10
# B3
ev = np.sort(np.linalg.eigvalsh(lap(3)))[::-1]
assert np.allclose(ev, [-16 * (2 - np.sqrt(2)), -32, -16 * (2 + np.sqrt(2))])
assert abs(2 / abs(ev[-1]) - (2 - np.sqrt(2)) / 16) < 1e-14
assert abs((2 - np.sqrt(2)) / 16 - 0.0366) < 5e-5
for th, w in ((0.5, [-0.402, -0.778, -0.864]), (1.0, [0.176, 0.059, 0.035])):
    S = np.array([theta_step(lambda t, y: lap(3) @ y, 0, e, 0.5, th) for e in np.eye(3)]).T
    got = np.sort(np.linalg.eigvals(S).real)
    assert np.allclose(got, np.sort(w), atol=6e-4), got
# C1
for a, b, s in ((5.0, 1.0, 2.0), (3.0, 2.5, 1.0), (1.0, 4.0, 1.0)):
    K = np.array([[-a, b], [a, -b]])
    for h in (0.01, 1.0, 100.0):
        ys = run(lambda t, y: K @ y, [s, 0.0], h, 5, 1.0)
        assert ys.min() >= -1e-12 and np.allclose(ys.sum(axis=1), s)
    if a > b:
        for fac, neg in ((0.99, False), (1.01, True)):
            x1 = theta_step(lambda t, y: K @ y, 0, [s, 0.0], fac * 2 / (a - b), 0.5)[0]
            assert (x1 < 0) == neg
    else:
        assert theta_step(lambda t, y: K @ y, 0, [s, 0.0], 1e4, 0.5)[0] > 0
# ---- 追加の演習（A4, B1(2), B4, B5, C2, C3）と本文に足した数値 ----
for hl in (0.1, 4.0, 1e6):  # A4
    u = theta_step(lambda t, y: -(y - 3.0), 0, 5.0, hl, 1.0)[0]
    assert abs(u - (5 + 3 * hl) / (1 + hl)) < 1e-7
assert abs(1 - 4 * 0.5) <= 1 < abs(1 - 4.01 * 0.5)
for h in (0.1, 0.5, 1.0):  # B1(2): 誤差は h/100 以下
    ys = run(fb, 0.0, h, int(round(2 / h)), 1.0)[:, 0]
    assert np.max(np.abs(ys - np.sin(h * np.arange(len(ys))))) <= h / 100
for x, ok_ in ((0.01, True), (1.99, True), (2.01, False)):  # B4
    y1 = 1 + (-x) * (1 + (1 - x)) / 2
    assert (abs(y1) <= 1) == ok_
assert max(abs(np.roots([1, 2, -1]))) > 2.41
for x in (0.01, 0.3, 0.5, 0.7, 100.0):  # B5
    m_ = max(abs(np.roots([1.5 + x, -2, 0.5])))
    assert m_ < 1
    if x > 0.5:
        assert abs(m_ ** 2 - 1 / (3 + 2 * x)) < 1e-12
assert abs(1 / np.sqrt(203) - 0.070) < 5e-4
assert abs(max(np.roots([1.5 + 1e-4, -2, 0.5]).real) - (1 - 1e-4)) < 5e-8
h = 0.3  # C2
for eps in (1e-8,):
    K = np.array([[0.0, 1.0], [-1 / eps, -1 / eps]])
    y0, w0 = 1.0, 0.5
    be = np.linalg.solve(np.eye(2) - h * K, [y0, w0])
    tr = np.linalg.solve(np.eye(2) - h / 2 * K, (np.eye(2) + h / 2 * K) @ [y0, w0])
    assert abs(be.sum()) < 1e-6 and abs(be[0] - y0 / (1 + h)) < 1e-6
    assert abs(tr.sum() + (y0 + w0)) < 1e-6 and abs(tr[0] - (1 - h / 2) / (1 + h / 2) * y0) < 1e-6
for eps in (0.2, 1e-3, 1e-6):
    K = np.array([[0.0, 1.0], [-1 / eps, -1 / eps]])
    hb_ = 2 / max(abs(np.linalg.eigvals(K)))
    assert abs(hb_ / (4 * eps / (1 + np.sqrt(1 - 4 * eps))) - 1) < 1e-8
for _ in range(1000):  # C3 の恒等式
    a_, b_, c_ = rng.normal(size=(3, 3))
    lhs = (1.5 * a_ - 2 * b_ + 0.5 * c_) @ a_
    sq = lambda v: v @ v
    rhs = (sq(a_) + sq(2 * a_ - b_) - sq(b_) - sq(2 * b_ - c_) + sq(a_ - 2 * b_ + c_)) / 4
    assert abs(lhs - rhs) < 1e-10
d_ = [np.array([1.0, 0.0]), np.array([-2.0, 1.0])]  # C3 の単調性（回転と減衰の線形の例）
K = np.array([[-0.1, 7.0], [-7.0, -0.1]])
for n in range(1, 40):
    d_.append(np.linalg.solve(1.5 * np.eye(2) - 0.5 * K, 2 * d_[n] - 0.5 * d_[n - 1]))
V_ = [d_[n] @ d_[n] + np.sum((2 * d_[n] - d_[n - 1]) ** 2) for n in range(1, 41)]
assert np.all(np.diff(V_) <= 1e-12)
assert abs(100 * np.sin(99 * np.pi / 200) ** 2 - 100) < 0.05  # 台形則の k=99
assert abs((1 - 2 * 99.975) / (1 + 2 * 99.975) + 0.99) < 5e-4
print("all checks passed")
