"""第20章の本文・解答の数値、有限の反例、恒等式の確認（乱数なし）。不一致なら非0で終わる。"""
import sys

import numpy as np
from scipy.integrate import quad
from scipy.linalg import solve_banded
from scipy.optimize import brentq

PI = np.pi
count = 0


def ok(cond, msg):
    global count
    assert cond, msg
    count += 1


# グリーン核 min(1-max) が -w''=h を解く（h=cos3x+x。差分で別に解いた解と比較）
N = 2000
x = np.linspace(0, 1, N + 1)
h = lambda t: np.cos(3 * t) + t


def lap_solve(n, diag, rhs, length=1.0):
    dx = length / n
    ab = np.zeros((3, n - 1))
    ab[0, 1:] = -1 / dx**2
    ab[1] = 2 / dx**2 + diag
    ab[2, :-1] = -1 / dx**2
    return solve_banded((1, 1), ab, rhs)


fd = lap_solve(N, 0.0, h(x[1:-1]))
for i in (300, 1000, 1700):
    xi = x[i]
    g = (1 - xi) * quad(lambda y: y * h(y), 0, xi)[0] + xi * quad(lambda y: (1 - y) * h(y), xi, 1)[0]
    ok(abs(g - fd[i - 1]) < 1e-6, "Green")

# 反例: x^3 y/(x^6+y^2)
f = lambda a, b: a**3 * b / (a**6 + b**2)
for t in (1e-1, 1e-3):
    ok(abs(f(t, t**3) - 0.5) < 1e-12, "curve 1/2")
    ok(abs(f(t * 0.7, t * 1.3) / t) < 1.1 * t, "directional 0")

# 平均値の等式: |F'(xi) 2pi| = 2pi
for xi in np.linspace(0, 2 * PI, 7):
    ok(abs(np.linalg.norm(2 * PI * np.array([-np.sin(xi), np.cos(xi)])) - 2 * PI) < 1e-12, "circle")

# 混合偏導関数 -1, 1
fm = lambda a, b: 0.0 if a == b == 0 else a * b * (a * a - b * b) / (a * a + b * b)
e, d = 1e-6, 1e-3
fx = lambda y: (fm(e, y) - fm(-e, y)) / (2 * e)
fy = lambda s: (fm(s, e) - fm(s, -e)) / (2 * e)
ok(abs((fx(d) - fx(-d)) / (2 * d) + 1) < 1e-4, "dydx")
ok(abs((fy(d) - fy(-d)) / (2 * d) - 1) < 1e-4, "dxdy")

# sin の剰余: 2次形式の最小固有値 >= kappa、いくつかの u で比を直接積分
M = np.array([[2, 2 / PI], [2 / PI, 4 / PI**2]])
kappa = 2 / (PI**2 + 2)
ok(np.linalg.eigvalsh(M)[0] >= kappa, "kappa")
for u in (lambda t: 0 * t, lambda t: PI / 2 + 0 * t, lambda t: np.sin(7 * t) + t):
    for k in (10, 1000):
        s = 0.0
        for c in (PI, 2 * PI):
            r2 = quad(lambda t: (np.sin(u(t) + c) - np.sin(u(t)) - np.cos(u(t)) * c) ** 2, 0, 1 / k)[0]
            s += r2 / (c**2 / k)
        ok(s >= kappa - 1e-10, "sin ratios")

# 角谷: ||Tx||=1
for v in (np.array([0.3, -0.5, 0.1]), np.zeros(3), np.array([1.0, 0, 0])):
    Tv = np.concatenate(([np.sqrt(max(0, 1 - v @ v))], v))
    ok(abs(np.linalg.norm(Tv) - 1) < 1e-12, "Kakutani")

# パラメータの反例: T(1/k, e_k)=e_k
for k in (1, 2, 10):
    ok(abs((1 - 1 / k) * 1 + 1 / k - 1) < 1e-15, "param")

# 縮小の範囲
ok(abs((16 / 3) * np.sqrt(8 / 3) - 8.709) < 5e-4, "lambda max")
r = np.sqrt(8 / 3)
ok(abs(8 * r - r**3 - (16 / 3) * r) < 1e-12, "max of 8R-R^3")

# リプシッツの境目: -u''=u+sin x は解なし（差分の固有方向の右辺が直交しない）
n = 200
s = np.sin(np.linspace(0, PI, n + 1)[1:-1])
ok(abs(np.sum(s * s) * PI / n - PI / 2) < 1e-10, "int sin^2")
# clamp の例: u=c sin x
for c in (-1, -0.3, 0.8):
    u = c * s
    ok(np.allclose(np.clip(u, -1, 1), c * s), "clamp")

# (iii) u(lam) - lam K f = O(lam^3)（f=1、(0,1)）
n = 400
def newton(lam, n, length, nl, dnl, src, u0=None):
    u = np.zeros(n - 1) if u0 is None else u0.copy()
    dx = length / n
    for _ in range(40):
        v = np.concatenate(([0], u, [0]))
        res = (2 * v[1:-1] - v[:-2] - v[2:]) / dx**2 + nl(u, lam) - src
        step = lap_solve(n, dnl(u, lam), res, length)
        u = u - step
        if np.max(np.abs(step)) < 1e-12:
            break
    return u


one = np.ones(n - 1)
Kf = lap_solve(n, 0.0, one)
rat = []
for lam in (2.0, 1.0, 0.5):
    u = newton(lam, n, 1.0, lambda u, l: u**3, lambda u, l: 3 * u**2, lam * one)
    rat.append(np.max(np.abs(u - lam * Kf)) / lam**3)
ok(max(rat) < 2 * min(rat) and max(rat) < 1e-2, "cubic remainder")

# 演習 C2: u(lam) - lam sin x/2 = O(lam^3)
xs = np.linspace(0, PI, n + 1)[1:-1]
rat = []
for lam in (0.4, 0.2, 0.1):
    u = newton(lam, n, PI, lambda u, l: np.sin(u), lambda u, l: np.cos(u), lam * np.sin(xs))
    ud = lap_solve(n, 1.0, np.sin(xs), PI)
    ok(np.max(np.abs(ud - np.sin(xs) / 2)) < 1e-4, "linearised")
    rat.append(np.max(np.abs(u - lam * ud)) / lam**3)
ok(max(rat) / min(rat) < 1.05, "C2 remainder order 3")

# 演習 A1, A2, A3, B2, B3
u0 = lambda t: np.cos(t) - 0.3
hh = lambda t: t**2
J = lambda s: quad(lambda t: (u0(t) + s * hh(t)) ** 3, 0, 1)[0]
ok(abs((J(1e-5) - J(-1e-5)) / 2e-5 - quad(lambda t: 3 * u0(t) ** 2 * hh(t), 0, 1)[0]) < 1e-8, "A1")
f2 = lambda a, b: a * a * b / (a * a + b * b)
ok(abs(f2(1e-6, 1e-6) / 1e-6 - 0.5) < 1e-12 and f2(1e-6, 0) == 0, "A2")
gg = lambda t: brentq(lambda y: y**3 + y - t, -10, 10, xtol=1e-14)
ok(abs(gg(2) - 1) < 1e-10, "A3 g(2)")
for t, val in ((0, 1.0), (2, 0.25)):
    ok(abs((gg(t + 1e-5) - gg(t - 1e-5)) / 2e-5 - val) < 1e-6, "A3")
ok(3 * 1 / 5 < 1 and 6 * 1 / 5 > 1 and 4 / 5 < 1, "B2 exponents")
xl = lambda l: brentq(lambda t: t - np.cos(t) / 2 - l, -20, 20, xtol=1e-14)
for l in (-2.0, 0.3, 4.0):
    ok(abs((xl(l + 1e-5) - xl(l - 1e-5)) / 2e-5 - 1 / (1 + np.sin(xl(l)) / 2)) < 1e-6, "B3")

# 演習 C3 の確認 h=theta x
ok(abs(1 / (1 + 0.6)) <= 1 / (1 - 0.6), "C3")

# 演習 D1: 分岐した解の振幅
n = 400
xs = np.linspace(0, 1, n + 1)[1:-1]
ratios = []
for mu in (0.4, 0.2, 0.1, 0.05):
    lam = PI**2 + mu
    a0 = np.sqrt(8 * mu) / PI
    u = newton(lam, n, 1.0, lambda u, l: -l * np.sin(u), lambda u, l: -l * np.cos(u),
               np.zeros(n - 1), a0 * np.sin(PI * xs))
    a = 2 * np.sum(u * np.sin(PI * xs)) / n
    ok(a > 0.5 * a0, "nonzero branch")
    ratios.append(a * a / mu)
err = np.abs(np.array(ratios) - 8 / PI**2)
print("D1 a^2/mu:", " ".join(f"{v:.5f}" for v in ratios), "limit", f"{8 / PI**2:.5f}")
ok(np.all(np.diff(err) < 0) and err[-1] < 0.01, "D1 approaches 8/pi^2")

# 後から足した例題・例の数値
for f in (-0.099, 0.0, 0.099):
    u = (-1 + np.sqrt(1 + 4 * f)) / 2
    ok(abs(u + u * u - f) < 1e-12 and abs(u) <= 0.25, "reidai-size root")
for lam in (2.0, 12.0):  # 振り子型の2階変分
    v = quad(lambda t: (PI * np.cos(PI * t)) ** 2 - lam * np.sin(PI * t) ** 2, 0, 1)[0]
    ok(abs(v - (PI**2 - lam) / 2) < 1e-9, "pendulum second variation")
for a1, a2 in ((0.05, 0.0), (0.5, 0.0), (2.0, 0.3), (8.0, -1.0), (30.0, 5.0)):  # lam=pi^2 でも J>0
    def dens(t):
        u = a1 * np.sin(PI * t) + a2 * np.sin(2 * PI * t)
        du = PI * (a1 * np.cos(PI * t) + 2 * a2 * np.cos(2 * PI * t))
        return du**2 / 2 - PI**2 * (1 - np.cos(u))
    ok(quad(dens, 0, 1, limit=400, epsabs=1e-12)[0] > 1e-8, "pendulum at lam=pi^2")
for d in (1e-2, 1e-4, 1e-6):  # x^{-1/4} の重み（p=4 の反例）: 下端 d の積分
    L = 1 - np.log(d)
    a = quad(lambda s: 1 / s**2, 1, L)[0]
    b = quad(lambda s: 1 / s, 1, L)[0]
    ok(abs(a - (1 - 1 / L)) < 1e-9 and abs(b - np.log(L)) < 1e-9, "weight integrals")
for t in (0.0, 0.5, 1.0):  # x'=min(sqrt|x|,1) の2つの解
    ok(abs(t / 2 - min(np.sqrt(t * t / 4), 1)) < 1e-12, "peano two solutions")

print(f"check_ch20: {count} assertions passed")
sys.exit(0)
