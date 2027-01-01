"""第8章の本文・解答の数値、恒等式、有限の反例を、本文の式とは別の方法で確かめる。

合格の基準：各 assert の許容誤差以内。1つでも外れれば非0で終わる。乱数は種を固定して使う。
別の方法とは、行列を作って固有値や指数行列を計算する、数値積分、別の解法で解く、
記号計算で展開する、総当たり、を指す。
"""
import platform

import numpy as np
import scipy
import sympy as sp
from scipy.integrate import quad, solve_ivp
from scipy.linalg import eig, eigh, eigh_tridiagonal, expm, qr
from scipy.optimize import brentq

print(f"Python {platform.python_version()}, numpy {np.__version__}, scipy {scipy.__version__}, sympy {sp.__version__}")
pi = np.pi
count = 0


def ok(cond, msg):
    global count
    assert cond, msg
    count += 1


def close(a, b, tol, msg):
    ok(abs(a - b) <= tol, f"{msg}: {a} != {b}")


# ---------- 定理の総当たり（乱数の対称行列） ----------
rng = np.random.default_rng(8)
for _ in range(400):
    n = int(rng.integers(2, 7))
    M = rng.standard_normal((n, n))
    A = (M + M.T) / 2
    w, V = eigh(A)
    u = V[:, 0] + rng.uniform(0, 1.5) * rng.standard_normal(n)
    u /= np.linalg.norm(u)
    mu = u @ A @ u
    r = np.linalg.norm(A @ u - mu * u)
    j = np.argmin(abs(w - mu))
    d = np.min(abs(np.delete(w, j) - mu))
    ok(abs(w[j] - mu) <= r + 1e-12, "residual (a)")
    s = np.sqrt(max(0, 1 - (V[:, j] @ u) ** 2))
    ok(s <= r / d + 1e-9 and abs(mu - w[j]) <= r * r / d + 1e-9, "residual (b)")
    m2 = rng.uniform(-3, 3)
    ok(np.min(abs(w - m2)) <= np.linalg.norm(A @ u - m2 * u) + 1e-12, "residual any mu")
    # バウアー・ファイク（非対称）
    X = rng.standard_normal((n, n))
    lam = rng.standard_normal(n)
    B = X @ np.diag(lam) @ np.linalg.inv(X)
    E = 0.01 * rng.standard_normal((n, n))
    bound = np.linalg.cond(X) * np.linalg.norm(E, 2)
    for z in np.linalg.eigvals(B + E):
        ok(np.min(abs(lam - z)) <= bound + 1e-9, "Bauer-Fike")

# べき乗法とレイリー商反復の上界
for t in range(200):
    w = np.array([2.0, *rng.uniform(-1, 1, 4)])
    S, delta = np.max(abs(w - 2)), np.min(abs(w[1:] - 2))
    c = rng.standard_normal(5)
    c /= np.linalg.norm(c)
    tan = lambda v: np.linalg.norm(v[1:]) / abs(v[0])
    rho = np.max(abs(w[1:] / 2))
    v = c.copy()
    for k in range(1, 6):
        v = w * v
        v /= np.linalg.norm(v)
        ok(tan(v) <= rho**k * tan(c) * (1 + 1e-9), "power")
        ok(abs(v @ (w * v) - 2) <= S * np.sum(v[1:] ** 2) + 1e-12, "rayleigh power")
    s2 = 0.49 * delta / S
    v = np.concatenate([[np.sqrt(1 - s2)], c[1:] * np.sqrt(s2) / np.linalg.norm(c[1:])])
    for k in range(3):
        mu = v @ (w * v)
        if np.min(abs(w - mu)) < 1e-14:
            break
        ss = np.sum(v[1:] ** 2)
        y = np.linalg.solve(np.diag(w) - mu * np.eye(5), v)
        y /= np.linalg.norm(y)
        ok(tan(y) <= S * ss / (delta - S * ss) * tan(v) * (1 + 1e-6) + 1e-13, "RQI bound")
        v = y

# ---------- 例と反例 ----------
A = np.array([[2.0, 1], [1, 2]])
u = np.array([4.0, 3]) / 5
mu = u @ A @ u
r = A @ u - mu * u
close(mu, 2.96, 1e-14, "ex mu")
close(np.linalg.norm(r), 0.28, 1e-14, "ex r")
w, V = eigh(A)
close(np.sqrt(1 - (V[:, 1] @ u) ** 2), 1 / (5 * np.sqrt(2)), 1e-14, "ex sin")
close(0.28**2 / 1.96, abs(mu - w[1]), 1e-12, "ex bound is attained")
for e in (1e-4, 0.25):
    B = np.array([[0, 1], [e, 0]])
    x = np.array([1.0, 0])
    close(np.linalg.norm(B @ x), e, 1e-16, "nonsym residual")
    ok(np.min(abs(np.linalg.eigvals(B))) > e, "nonsym counterexample")
J = np.eye(10, k=1)
J[9, 0] = 1e-10
ok(np.allclose(abs(np.linalg.eigvals(J)), 0.1, rtol=1e-4), "Jordan")
v = np.array([1.0, 1]) / np.sqrt(2)
for k in range(1, 6):
    v = np.diag([1.0, -1]) @ v
    close(v @ np.diag([1.0, -1]) @ v, 0, 1e-15, "equal modulus")
    close(v[1], (-1) ** k / np.sqrt(2), 1e-15, "oscillation")
for th in (0.3, 0.7, 1.0, pi / 4):
    D = np.diag([3.0, 1.0])
    x = np.array([np.cos(th), np.sin(th)])
    y = np.linalg.solve(D - (x @ D @ x) * np.eye(2), x)
    close(y[1] / y[0], -np.tan(th) ** 3, 1e-9, "cubic 2x2")
Q, R = qr(np.array([[0.0, 1], [1, 0]]))
ok(np.allclose(R @ Q, [[0, 1], [1, 0]]), "QR stagnation")
# QR の恒等式
B = rng.standard_normal((4, 4))
Ak, QQ, RR = B.copy(), np.eye(4), np.eye(4)
for k in range(1, 5):
    Q, R = qr(Ak)
    Ak = R @ Q
    QQ, RR = QQ @ Q, R @ RR
    ok(np.allclose(Ak, QQ.T @ B @ QQ) and np.allclose(np.linalg.matrix_power(B, k), QQ @ RR), "QR identity")
# ランチョス：クリロフ基底を直接直交化したものと比べる
d = np.diag([3.0, 2, 1])
K = np.column_stack([np.ones(3), d @ np.ones(3)])
Qk = qr(K, mode="economic")[0]
T = Qk.T @ d @ Qk
ok(np.allclose(eigh(T)[0], [2 - np.sqrt(2 / 3), 2 + np.sqrt(2 / 3)]), "T2 Ritz")
K = np.column_stack([np.linalg.matrix_power(d, j) @ np.array([0.0, 1, 1]) for j in range(2)])
Qk = qr(K, mode="economic")[0]
ok(eigh(Qk.T @ d @ Qk)[0].max() <= 2 + 1e-12, "b orthogonal to v1")

# ---------- 離散化 ----------
for N in (2, 5, 40):
    h = 1 / N
    n = N - 1
    K = (2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)) / h
    Mm = h * (4 * np.eye(n) + np.eye(n, k=1) + np.eye(n, k=-1)) / 6
    k = np.arange(1, N)
    fdv = eigh(K / h)[0]
    fem = eigh(K, Mm)[0]
    ok(np.allclose(fdv, 4 / h**2 * np.sin(k * pi * h / 2) ** 2), "fd eig")
    ok(np.allclose(fem, 6 * (1 - np.cos(k * pi * h)) / (h**2 * (2 + np.cos(k * pi * h)))), "fem eig")
    ok(np.all(fdv < (k * pi) ** 2) and np.all(fem > (k * pi) ** 2), "bracket")
    if N == 2:
        close(fem[0], 12, 1e-12, "cex 7.22")
t = sp.symbols("t")
h_, k_ = sp.symbols("h k", positive=True)
fd_s = sp.series((2 - 2 * sp.cos(k_ * sp.pi * h_)) / h_**2, h_, 0, 4).removeO()
fem_s = sp.series(6 * (1 - sp.cos(k_ * sp.pi * h_)) / (h_**2 * (2 + sp.cos(k_ * sp.pi * h_))), h_, 0, 4).removeO()
ok(sp.simplify(fd_s - (k_**2 * sp.pi**2 - k_**4 * sp.pi**4 * h_**2 / 12)) == 0, "fd series")
ok(sp.simplify(fem_s - (k_**2 * sp.pi**2 + k_**4 * sp.pi**4 * h_**2 / 12)) == 0, "fem series")
close((np.sin(pi / 4) / (pi / 4)) ** 2, 8 / pi**2, 1e-15, "half band")
# 高い番号：行列の固有値で相対誤差
n = 399
w = eigh_tridiagonal(np.full(n, 2 * 400.0**2), np.full(n - 1, -(400.0**2)))[0]
close(w[199] / (200 * pi) ** 2, 8 / pi**2, 1e-12, "k=N/2")

# 有限の井戸：波動関数を初期値問題として解き、裾の条件で準位を出す
def mismatch(E):
    sol = solve_ivp(lambda x, y: [y[1], 2 * (-5 - E) * y[0]], (0, 1), [1.0, 0.0], rtol=1e-12, atol=1e-14)
    return sol.y[1, -1] + np.sqrt(-2 * E) * sol.y[0, -1]


E0 = brentq(mismatch, -4.9, -3.5)
close(E0, -4.29639, 1e-5, "well ground")
E2 = brentq(mismatch, -0.1, -1e-6)
close(E2, -0.0020096, 1e-6, "shallow state (continuum value)")
ok(int(np.ceil(2 * np.sqrt(10) / pi)) == 3, "number of bound states")
for L, h, target in ((10.0, 0.04, 0.021), (10.02, 0.04, -7.1e-4)):
    N = int(round(2 * L / h))
    x = -L + h * np.arange(1, N)
    val = eigh_tridiagonal(1 / h**2 + np.where(np.abs(x) < 1 - 1e-9, -5.0, 0), np.full(N - 2, -0.5 / h**2),
                           select="i", select_range=(0, 0))[0][0]
    close(val - E0, target, 0.03 * abs(target), "fd well error sign")

# ---------- ヌメロフ ----------
x0 = sp.symbols("x0")
h = sp.symbols("h")
cs = sp.symbols("c0:9")
upoly = lambda s: sum(cs[i] * s**i / sp.factorial(i) for i in range(9))
s = sp.symbols("s")
g = sp.diff(upoly(s), s, 2)
expr = (upoly(h) - 2 * upoly(0) + upoly(-h)
        - h**2 / 12 * (g.subs(s, h) + 10 * g.subs(s, 0) + g.subs(s, -h)))
expr = sp.Poly(sp.expand(expr), h)
for p in range(6):
    ok(expr.coeff_monomial(h**p) == 0, "numerov low order")
ok(sp.simplify(expr.coeff_monomial(h**6) + cs[6] / 240) == 0, "numerov h^6")
# 漸化式をそのまま解き、箱の固有値（行列の固有値）と一致するか
def numerov_shoot(E, N=160, L=6.0):
    hh = 2 * L / N
    x = -L + hh * np.arange(N + 1)
    f = 2 * (0.5 * x**2 - E)
    y0, y1 = 0.0, 1e-6
    for j in range(1, N):
        y0, y1 = y1, (2 * (1 + 5 * hh**2 * f[j] / 12) * y1 - (1 - hh**2 * f[j - 1] / 12) * y0) / (1 - hh**2 * f[j + 1] / 12)
    return y1


Es = brentq(numerov_shoot, 0.3, 0.7, xtol=1e-13)
N, L = 160, 6.0
hh = 2 * L / N
x = -L + hh * np.arange(1, N)
n = N - 1
D2 = (np.eye(n, k=1) + np.eye(n, k=-1) - 2 * np.eye(n)) / hh**2
Bm = (np.eye(n, k=1) + np.eye(n, k=-1) + 10 * np.eye(n)) / 12
H = np.linalg.solve(Bm, -0.5 * D2) + np.diag(0.5 * x**2)
ok(np.max(abs(H - H.T)) < 1e-9, "Hh symmetric")
close(eigh((H + H.T) / 2, eigvals_only=True)[0], Es, 1e-9, "shooting = matrix")
ok(np.linalg.norm(np.linalg.inv(Bm), 2) <= 1.5 + 1e-12, "B inverse norm")

# ---------- 2重井戸の間隔 ----------
for a, val in ((2.0, 4.8e-2), (2.5, 6.0e-4), (3.0, 5.1e-7)):
    L = a + 5
    N = 2800
    hh = 2 * L / N
    x = -L + hh * np.arange(1, N)
    w = eigh_tridiagonal(1 / hh**2 + (x**2 - a**2) ** 2 / 8, np.full(N - 2, -0.5 / hh**2),
                         select="i", select_range=(0, 1))[0]
    close(w[1] - w[0], val, 0.02 * val, "double well gap")

# ---------- OU の緩和（本文の率の連鎖。対称化しない生成行列で計算する） ----------
for N, val in ((200, 0.99955), (400, 0.99989)):
    hh = 12 / N
    x = -6 + hh * (np.arange(N) + 0.5)
    U = x**2 / 2
    G = np.zeros((N, N))
    for j in range(N - 1):
        G[j, j + 1] = np.exp(-(U[j + 1] - U[j]) / 2) / hh**2
        G[j + 1, j] = np.exp(-(U[j] - U[j + 1]) / 2) / hh**2
    G -= np.diag(G.sum(1))
    w = np.sort(-eig(G, right=False).real)
    ok(abs(w[0]) < 1e-8, "lambda0")
    close(w[1], val, 2e-5, "OU lambda1")

# ---------- 途中で大きくなる例、連鎖 ----------
M = np.array([[-1.0, 100], [0, -2]])
close(expm(np.log(2) * M)[0, 1], 25, 1e-10, "transient")
G = np.array([[-3.0, 2, 1], [1, -3, 2], [2, 1, -3]])
w = np.linalg.eigvals(G)
for z in (0, -4.5 + np.sqrt(3) / 2 * 1j, -4.5 - np.sqrt(3) / 2 * 1j):
    ok(np.min(abs(w - z)) < 1e-12, "cycle eig")
ok(np.allclose(np.ones(3) @ G, 0), "uniform stationary")
ok(np.allclose(eigh(G, eigvals_only=True), [-5, -3.73, -0.27], atol=5e-3), "eigh wrong values")

# ---------- 演習 ----------
A = np.array([[5, .1, .2], [.1, 2, 0], [.2, 0, 1]])
w, V = eigh(A)
u = np.array([1.0, 0, 0])
j = np.argmin(abs(w - 5))
ok(np.sum(abs(w - 5) <= .3) == 1 and np.all(np.delete(w, j) <= 2.1), "A1 location")
ok(abs(w[j] - 5) <= 0.05 / 2.9 and np.sqrt(1 - V[0, j] ** 2) <= np.sqrt(.05) / 2.9, "A1 bounds")
u = np.array([1, 0])
A = np.array([[2, 1], [1, 2]])
vals = []
for k in range(4):
    vals.append(sp.Rational(int(u @ A @ u), int(u @ u)))
    u = A @ u
ok(vals == [2, sp.Rational(14, 5), sp.Rational(122, 41), sp.Rational(1094, 365)], "A2")
w = eigh((2 * np.eye(3) - np.eye(3, k=1) - np.eye(3, k=-1)) * 16)[0]
ok(np.allclose(w, [32 - 16 * np.sqrt(2), 32, 32 + 16 * np.sqrt(2)]), "A3")
rel = 1 - w / (np.arange(1, 4) * pi) ** 2
ok(np.allclose(rel, [0.050, 0.19, 0.385], atol=6e-3), "A3 rel")
for rho, kmin in ((2 / 3, 36), (1 / 6, 9), (0.4, 16)):
    k = next(k for k in range(1, 100) if rho**k * np.sqrt(3) <= 1e-6)
    ok(k == kmin, f"B1 {rho} {k}")
J = 2 * np.eye(4) + np.eye(4, k=1)
J[3, 0] = 1e-8
z = np.linalg.eigvals(J)
for t_ in (2.01, 1.99, 2 + .01j, 2 - .01j):
    ok(np.min(abs(z - t_)) < 1e-6, "B2")
B = np.array([[3.0, 2], [4, 5]])
Q, R = qr(B)
S = np.diag(np.sign(np.diag(R)))
A1 = (S @ R) @ (Q @ S)
ok(np.allclose(A1, np.array([[179, -22], [28, 21]]) / 25), "B3")
for L, vals_ in ((10, (0.012, 0.049)), (20, (0.0031, 0.012)), (40, (0.00077, 0.0031))):
    N = 4000
    hh = 2 * L / N
    w = eigh_tridiagonal(np.full(N - 1, 1 / hh**2), np.full(N - 2, -.5 / hh**2), select="i", select_range=(0, 1))[0]
    ok(np.allclose(w, vals_, rtol=0.03), f"B4 {L} {w}")
for f, df, val in ((lambda x: x * (1 - x), lambda x: 1 - 2 * x, 10),
                   (lambda x: x * (1 - x) * (1 - 2 * x), lambda x: 1 - 6 * x + 6 * x**2, 42)):
    close(quad(lambda x: df(x) ** 2, 0, 1)[0] / quad(lambda x: f(x) ** 2, 0, 1)[0], val, 1e-9, "C2")
    kk = np.arange(1, 60)
    c = np.array([quad(lambda x: f(x) * np.sqrt(2) * np.sin(k * pi * x), 0, 1, limit=200)[0] for k in kk])
    close(np.sum((kk * pi * c) ** 2), quad(lambda x: df(x) ** 2, 0, 1)[0], 2e-4, "C2 parseval")
# D1：U が定数なら固有値は -D k^2 + i F k（周期の中心差分の行列と比べる）
n, F, D = 400, 2.0, 1.0
hh = 2 * pi / n
P = np.roll(np.eye(n), 1, axis=1)
Lg = F * (P - P.T) / (2 * hh) + D * (P + P.T - 2 * np.eye(n)) / hh**2
z = np.linalg.eigvals(Lg)
for k in (1, -1, 2):
    ok(np.min(abs(z - (-D * k * k + 1j * F * k))) < 2e-3, "D1 U const")

print(f"all {count} checks passed")
