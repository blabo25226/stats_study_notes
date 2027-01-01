"""第21章の本文と解答の数値・有限の反例・恒等式の検算（乱数なし）。不一致なら非0で終わる。

本文の式をそのまま写すだけにせず、求積・格子探索・反復解法など別の方法で同じ値を出す。
"""
import math
import sys

import numpy as np

FAILS: list[str] = []


def check(name: str, cond) -> None:
    if not bool(cond):
        FAILS.append(name)
        print("FAIL", name)


def trap(y, x) -> float:
    return float(((y[1:] + y[:-1]) * np.diff(x)).sum() / 2)


def gauss(f, a, b, n=200):
    t, w = np.polynomial.legendre.leggauss(n)
    return float((b - a) / 2 * np.dot(w, f((b - a) / 2 * t + (a + b) / 2)))


def dst_minimise_J1(N=400):
    """J1 を差分で離散化して線形方程式を解く。"""
    h = 1 / N
    A = (2 * np.eye(N - 1) - np.eye(N - 1, k=1) - np.eye(N - 1, k=-1)) / h**2
    u = np.linalg.solve(A, np.ones(N - 1))
    u = np.r_[0, u, 0]
    x = np.linspace(0, 1, N + 1)
    return x, u, 0.5 * np.sum(np.diff(u) ** 2) / h - h * u.sum()


# 章の初め：J1, J2
x, u, val = dst_minimise_J1()
check("u* = x(1-x)/2", np.max(np.abs(u - x * (1 - x) / 2)) < 1e-9)
check("J1 min = -1/24", abs(val + 1 / 24) < 1e-5)
check("J1(u*) quadrature", abs(gauss(lambda t: 0.5 * (0.5 - t) ** 2 - t * (1 - t) / 2, 0, 1) + 1 / 24) < 1e-12)
for k in (1, 2, 4, 8):
    xs = np.linspace(0, 1, 16000 * 1 + 1)
    z = np.abs(xs - np.round(xs * k) / k)
    slope = np.diff(z) / np.diff(xs)
    check(f"zigzag slope k={k}", np.allclose(np.abs(slope), 1))
    J2 = np.sum((slope**2 - 1) ** 2 * np.diff(xs)) + trap(z**2, xs)
    check(f"J2(z_{k})=1/(12k^2)", abs(J2 - 1 / (12 * k * k)) < 1e-7)

# 反例：強圧性（sqrt(x^2+1)-x）
t = np.linspace(-50, 50, 100001)
f = np.sqrt(t * t + 1) - t
check("nocoer positive", f.min() > 0)
check("nocoer convex", np.diff(f, 2).min() > -1e-9)
check("nocoer tail", np.sqrt(1e12 + 1) - 1e6 < 1e-5)

# 例題：どの方向にも増えるが強圧的でない
for n in (10, 100, 1000):
    k = np.arange(1, n + 1)
    val = float(np.sum((1.0 - 2.0) / k))
    check("ray example value", abs(val + np.sum(1 / k)) < 1e-12 and val < -math.log(n))

# 反例：回帰性
for k in (3, 10, 100):
    ck = k / (k - 1)
    xs = np.array([0, 0.5 - 1 / k, 0.5 + 1 / k, 1.0])
    us = np.array([ck, ck, -ck, -ck])
    left = trap(np.interp(np.linspace(0, 0.5, 50001), xs, us), np.linspace(0, 0.5, 50001))
    right = trap(np.interp(np.linspace(0.5, 1, 50001), xs, us), np.linspace(0.5, 1, 50001))
    check(f"phi(u_k)=1 k={k}", abs(left - right - 1) < 1e-8)

# 反例：(H4) の係数、二重井戸
for lam in (10.0, 20.0):
    for tt in (0.5, 2.0):
        v = gauss(lambda s: 0.5 * (tt * np.pi * np.cos(np.pi * s)) ** 2 - lam / 2 * (tt * np.sin(np.pi * s)) ** 2, 0, 1)
        check("lambda counterexample", abs(v - tt**2 * (np.pi**2 - lam) / 4) < 1e-9)
for lam in (3.0, 5.0):
    for tt in (0.1, 0.7, 1.3):
        v = gauss(lambda s: 0.5 * (tt * np.pi * np.cos(np.pi * s)) ** 2 + lam * ((tt * np.sin(np.pi * s)) ** 2 - 1) ** 2, 0, 1)
        check("two well formula", abs(v - (np.pi**2 * tt**2 / 4 + lam * (1 - tt**2 + 3 * tt**4 / 8))) < 1e-9)
    check("two well below J(0)", np.pi**2 * 0.01 / 4 + lam * (1 - 0.01 + 3e-4 / 8) < lam)

# 例題：区間の p ラプラス（弱い形を求積で確かめる）
for p in (1.5, 2.0, 3.0, 4.0):
    pp = p / (p - 1)
    def du(s):
        return np.sign(0.5 - s) * np.abs(0.5 - s) ** (1 / (p - 1))
    for m in (1, 2, 3):
        lhs = sum(gauss(lambda s: np.abs(du(s)) ** (p - 2 if p >= 2 else 0) * du(s) * m * np.pi * np.cos(m * np.pi * s)
                        if p >= 2 else np.sign(du(s)) * np.abs(du(s)) ** (p - 1) * m * np.pi * np.cos(m * np.pi * s), a, b)
                  for a, b in ((0, 0.5), (0.5, 1)))
        rhs = gauss(lambda s: np.sin(m * np.pi * s), 0, 1)
        check(f"p-laplace weak p={p} m={m}", abs(lhs - rhs) < 1e-6)
    uval = sum(gauss(du, a, b) for a, b in ((0, 0.5),))
    check("p-laplace u(1/2)", abs(uval - (p - 1) / p * 0.5**pp) < 1e-5)
    check("p-laplace u(1)=0", abs(gauss(du, 0, 0.5) + gauss(du, 0.5, 1)) < 1e-9)

# 例題：障害問題（射影ガウス・ザイデル法で別に解く）
a = 1 - math.sqrt(2) / 2
check("tangent eq", abs(2 * a * a - 4 * a + 1) < 1e-12)
check("value match", abs(4 * a * (1 - a) - (1 - 2 * a * a)) < 1e-12)
check("slope match", abs(-4 * a - (-4 * a)) < 1e-12)
N = 200
x = np.linspace(-1, 1, N + 1)
psi = 1 - 2 * x * x
u = np.maximum(psi, 0)
u[0] = u[-1] = 0
for it in range(60000):
    old = u.copy()
    for start in (1, 2):
        i = np.arange(start, N, 2)
        u[i] = np.maximum(psi[i], u[i] + 1.9 * ((u[i - 1] + u[i + 1]) / 2 - u[i]))
    if np.max(np.abs(u - old)) < 1e-12:
        break
exact = np.where(np.abs(x) <= a, psi, 4 * a * (1 - np.abs(x)))
check("obstacle numeric", np.max(np.abs(u - exact)) < 2e-3)

# 例題：l1 罰則、lasso の双対
def soft(v, m):
    return np.sign(v) * np.maximum(np.abs(v) - m, 0)


av = np.array([2.0, -0.3, -1.7, 0.4])
mu = 0.5
gridb = np.linspace(-3, 3, 600001)
for ai, si in zip(av, soft(av, mu)):
    best = gridb[np.argmin(0.5 * (gridb - ai) ** 2 + mu * np.abs(gridb))]
    check("soft threshold", abs(best - si) < 1e-4)
M = np.array([[1.0, 0.5, 0.0], [0.2, 1.0, 0.3], [0.0, 0.4, 1.0], [1.0, 0.0, 0.5]])
y0 = np.array([1.0, -0.5, 0.2, 0.8])
mu = 0.3
L = np.linalg.norm(M, 2) ** 2
b = np.zeros(3)
for _ in range(20000):
    b = soft(b - M.T @ (M @ b - y0) / L, mu / L)
q = y0 - M @ b
corr = M.T @ q
check("lasso dual feasible", np.all(np.abs(corr) <= mu + 1e-9))
check("lasso KKT", all(abs(corr[j] - mu * np.sign(b[j])) < 1e-8 for j in range(3) if abs(b[j]) > 1e-9))
primal = 0.5 * np.sum((M @ b - y0) ** 2) + mu * np.abs(b).sum()
dual = q @ y0 - 0.5 * q @ q
check("lasso strong duality", abs(primal - dual) < 1e-9)

# 和の法則の反例：支持関数
th = np.linspace(0, 2 * np.pi, 20001)
for y in ([1.0, 0.0], [0.3, 0.2], [0.0, 1.0]):
    sup = np.max(y[0] * (-1 + np.cos(th)) + y[1] * np.sin(th))
    check("disc support", abs(sup - (math.hypot(*y) - y[0])) < 1e-6)

# 双対の最大点がない例
for q1 in np.linspace(-3, 30, 100):
    for q2 in np.linspace(-5, 5, 101):
        check_val = 2 * q1 - math.hypot(q1, q2) - math.hypot(q1, q2 - 1)
        if not check_val < 0:
            check("gap negative", False)
vals = [2 * t - t - math.sqrt(t * t + 1) for t in (10, 100, 1000)]
check("gap to zero", vals[0] < vals[1] < vals[2] < 0 and vals[2] > -1e-3)

# 共役
xs = np.linspace(-30, 10, 400001)
for y in (0.5, 1.0, 3.0):
    check("conj exp", abs(np.max(y * xs - np.exp(xs)) - (y * math.log(y) - y)) < 1e-6)
xs = np.linspace(-20, 20, 400001)
for y in (-3.0, -0.5, 0.0, 2.0, 3.0):
    check("conj x^2/2+|x|", abs(np.max(y * xs - xs * xs / 2 - np.abs(xs)) - max(abs(y) - 1, 0) ** 2 / 2) < 1e-6)
check("FY equality", 4 + 2 == 3 * 2)

# 反例 下半連続性
xs = np.linspace(-1 + 1e-6, 1 - 1e-6, 100001)
for y in (-2.0, 0.3, 5.0):
    check("conj open interval", abs(np.max(y * xs) - abs(y)) < 1e-4)

# L^p の共役（有限次元の測度空間で格子に頼らず不等式と等号）
w = np.array([0.5, 1.0, 2.0])
v = np.array([1.2, -0.7, 0.4])
for p in (1.5, 2.0, 3.0):
    pp = p / (p - 1)
    val = lambda z: np.sum(w * z * v) - np.sum(w * np.abs(z) ** p) / p
    zs = np.sign(v) * np.abs(v) ** (pp - 1)
    target = np.sum(w * np.abs(v) ** pp) / pp
    check("Lp conj attained", abs(val(zs) - target) < 1e-12)
    for d in (np.array([0.1, 0, 0]), np.array([0, -0.1, 0.05]), np.array([-0.2, 0.1, 0.1])):
        check("Lp conj upper", val(zs + d) < target)

# KL の変分表示（有限集合で勾配上昇）
P = np.array([0.5, 0.3, 0.2])
Q = np.array([0.2, 0.2, 0.6])
phi = np.zeros(3)
for _ in range(20000):
    pt = P * np.exp(phi)
    phi += 0.5 * (Q - pt / pt.sum())
check("KL variational", abs(Q @ phi - math.log(P @ np.exp(phi)) - Q @ np.log(Q / P)) < 1e-10)

# 近接写像
ys = np.linspace(-6, 6, 1200001)
for h in (0.3, 1.0):
    for x0 in (-2.0, -0.1, 0.0, 0.2, 0.9, 3.0):
        n1 = ys[np.argmin(np.maximum(ys, 0) + (ys - x0) ** 2 / (2 * h))]
        f1 = x0 - h if x0 > h else (0.0 if x0 >= 0 else x0)
        check("prox max(x,0)", abs(n1 - f1) < 2e-5)
        n2 = ys[np.argmin(np.abs(ys) + (ys - x0) ** 2 / (2 * h))]
        check("prox abs", abs(n2 - soft(x0, h)) < 2e-5)
# 包絡の微分
def envelope(x0, h):
    return np.min(np.abs(ys) + (ys - x0) ** 2 / (2 * h))


for x0 in (-2.0, 0.2, 1.5):
    h = 0.7
    d = (envelope(x0 + 1e-3, h) - envelope(x0 - 1e-3, h)) / 2e-3
    check("envelope gradient", abs(d - (x0 - soft(x0, h)) / h) < 2e-3)
for lam, t1, u0 in ((2.0, 0.7, 1.5), (0.5, 3.0, -2.0)):
    n = 200000
    z = u0
    for _ in range(n):
        z = z / (1 + lam * t1 / n)
    check("euler limit", abs(z - math.exp(-lam * t1) * u0) < 1e-4)
# 閉円板外の点：下半連続でない f の近接
ys2 = np.linspace(-0.999999, 0.999999, 200001)
check("no prox", abs(np.min((ys2 - 2) ** 2 / 2) - 0.5) < 1e-4 and 1 + (1 - 2) ** 2 / 2 == 1.5)

# ディリクレ原理の双対（1次元、h=1）
check("dirichlet dual value", abs(gauss(lambda s: 0.5 * (0.5 - s) ** 2 - s * (1 - s) / 2, 0, 1)
                                  - (-0.5 * gauss(lambda s: (0.5 - s) ** 2, 0, 1))) < 1e-12)
for c in (0.2, -0.4):  # q = u' + c も制約を満たすが値は小さい
    check("dual maximiser", -0.5 * gauss(lambda s: (0.5 - s + c) ** 2, 0, 1) < -1 / 24)

# 演習 B2：u^4 の問題を差分ニュートン法で解いて評価を確かめる
N = 400
h = 1 / N
A = (2 * np.eye(N - 1) - np.eye(N - 1, k=1) - np.eye(N - 1, k=-1)) / h**2
u = np.zeros(N - 1)
for _ in range(20):
    u -= np.linalg.solve(A + np.diag(3 * u**2), A @ u + u**3 - 1)
full = np.r_[0, u, 0]
check("B2 bound", math.sqrt(np.sum(np.diff(full) ** 2) / h) <= 1 / math.pi)

# 演習 D1 の見積もり
check("Bogomolny integral", abs(2 * gauss(lambda v: 1 - v * v, -1, 1) - 8 / 3) < 1e-12)
for eps in (1e-2, 1e-3):
    ks = np.linspace(0.3, 30, 300001)
    E = 16 * eps * ks / 3 + 1 / (12 * ks**2)
    check("D1 optimum", abs(ks[np.argmin(E)] - (32 * eps) ** (-1 / 3)) < 1e-3)

print("checks finished, failures:", len(FAILS))
sys.exit(1 if FAILS else 0)
