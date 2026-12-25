"""第14章の本文と解答の数値、有限次元の反例、恒等式を確かめる。不一致なら非0で終わる。

数値の許容誤差は、行列の指数関数などの浮動小数点の丸めを見込んだ相対 1e-9 を基本とする。
"""
import sys

import numpy as np
from scipy.integrate import quad, quad_vec
from scipy.linalg import expm

fails = []


def ok(cond, msg):
    if not cond:
        fails.append(msg)
        print("FAIL", msg)


def close(a, b, msg, tol=1e-9):
    a, b = np.asarray(a), np.asarray(b)
    ok(np.max(np.abs(a - b)) <= tol * max(1.0, np.max(np.abs(b))), msg)


nrm = lambda M: np.linalg.norm(M, 2)
comm = lambda X, Y: X @ Y - Y @ X
e = np.e

# sup λ^α e^{-tλ} = (α/(et))^α
for al in (0.5, 1.0, 1.7):
    for t in (0.1, 1.0, 3.0):
        lam = np.linspace(0, 60 / t, 400001)
        close(np.max(lam**al * np.exp(-t * lam)), (al / (e * t)) ** al, "frac max", 1e-6)

# 1-e^{-x} <= x^α (0<α<=1), 破れる α>1
x = np.logspace(-6, 3, 2000)
for al in (0.3, 0.7, 1.0):
    ok(np.all(-np.expm1(-x) <= x**al * (1 + 1e-12)), "moment iv")
ok(-np.expm1(-0.01) > 0.01**2, "alpha>1 fails")

# ダンフォード積分: C_θ の評価とジョルダンブロック
A = np.array([[-1, 1], [0, -1]], float)


def dunford(M, t, theta, r):
    I = np.eye(len(M))
    res = lambda lam: np.linalg.inv(lam * I - M)
    ray = lambda s, sg: np.exp(t * s * np.exp(sg * 1j * theta)) * res(s * np.exp(sg * 1j * theta)) * np.exp(sg * 1j * theta)
    up = quad_vec(lambda s: ray(s, 1), r, 200 / t, epsrel=1e-12)[0]
    dn = quad_vec(lambda s: ray(s, -1), r, 200 / t, epsrel=1e-12)[0]
    arc = quad_vec(lambda p: np.exp(t * r * np.exp(1j * p)) * res(r * np.exp(1j * p)) * 1j * r * np.exp(1j * p),
                   -theta, theta, epsrel=1e-12)[0]
    return (up - dn + arc) / (2j * np.pi)


for t in (0.3, 1.0, 2.0):
    close(dunford(A, t, 2.2, 2.0), expm(t * A), f"dunford t={t}", 1e-8)

# スカラー a<=0 の扇形定数 1/sinθ で ||T||<=C, ||AT||<=C/t
for theta in (1.8, 2.3, 2.9):
    M = 1 / np.sin(theta)
    c = abs(np.cos(theta))
    C = M / np.pi * (e * theta + np.exp(-c) / c)
    for a in (0.0, -0.5, -3.0, -40.0):
        for t in (0.01, 1.0, 10.0):
            ok(np.exp(t * a) <= C and abs(a) * np.exp(t * a) <= C / t, "sector bound")

# 形式: |a_λ(u,u)| の下界に使う回転角
rng_phi0 = [0.0, 0.3, 1.0, 1.4]
for phi0 in rng_phi0:
    for theta in np.linspace(np.pi / 2 + 1e-3, np.pi - phi0 - 1e-3, 7):
        gam = (theta + phi0) / 2
        ok(gam < np.pi / 2, "gamma")
        for phi in np.linspace(-theta, theta, 201):
            psi = np.sign(phi) * (abs(phi) - phi0) / 2 if abs(phi) >= phi0 else 0.0
            ok(abs(phi - psi) <= gam + 1e-12 and max(abs(phi0 - psi), abs(-phi0 - psi)) <= gam + 1e-12, "rotation")

# 非可換な指数と和の反例
A = np.array([[0, 1], [0, 0]], float)
B = A.T.copy()
for t in (0.2, 1.3):
    close(expm(t * A) @ expm(t * B), [[1 + t * t, t], [t, 1]], "product")
    close(expm(t * (A + B)), [[np.cosh(t), np.sinh(t)], [np.sinh(t), np.cosh(t)]], "sum exp")
A1 = np.array([[-1, 4], [0, -1]], float)
B1 = np.array([[-1, 0], [4, -1]], float)
close(sorted(np.linalg.eigvals(A1 + B1).real), [-6, 2], "cex sum")
for t in (0.3, 1.0):
    ok(nrm(expm(t * A1)) >= 4 * t * np.exp(-t), "jordan lower")

# 分割法: 上界、主要項、定数
C = comm(A, B)
close(comm(A, C), -2 * A, "[A,C]")
close(comm(B, C), 2 * B, "[B,C]")
close(nrm(C), 1, "normC")
for h in (1e-2, 5e-3):
    S = expm(h * A / 2) @ expm(h * B) @ expm(h * A / 2)
    D = (S - expm(h * (A + B))) / h**3
    ok(nrm(D - (A / 12 - B / 6)) <= 2 * h, "strang leading")
rng = np.random.default_rng(20261225)
for k in range(200):
    X = rng.standard_normal((3, 3)) * rng.uniform(0.1, 1.5)
    Y = rng.standard_normal((3, 3)) * rng.uniform(0.1, 1.5)
    t, n = rng.uniform(0.1, 2), int(rng.integers(1, 30))
    a, b = nrm(X), nrm(Y)
    Cm = comm(X, Y)
    G = expm(t * (X + Y))
    lie = np.linalg.matrix_power(expm(t / n * X) @ expm(t / n * Y), n)
    st = np.linalg.matrix_power(expm(t / (2 * n) * X) @ expm(t / n * Y) @ expm(t / (2 * n) * X), n)
    ok(nrm(lie - G) <= t * t / (2 * n) * np.exp(t * (a + b)) * nrm(Cm) * (1 + 1e-9), "lie bound")
    ok(nrm(st - G) <= t**3 / n**2 * np.exp(t * (a + b)) * (nrm(comm(X, Cm)) / 24 + nrm(comm(Y, Cm)) / 12) * (1 + 1e-9),
       "strang bound")

# 例題: 刻みの数（付表の e=2.7183）
e2 = 7.389
ok(abs(2.7183**2 - e2) < 1e-3, "e^2")
ok(e2 / (2 * 370) <= 0.01 < e2 / (2 * 369), "lie steps")
ok(e2 / (4 * 14**2) <= 0.01 < e2 / (4 * 13**2), "strang steps")
ok(np.e**2 / (4 * 14**2) <= 0.01 and np.e**2 / (2 * 370) <= 0.01, "steps with true e")

# トロッター・加藤の反例
for n in (5, 50, 500):
    N = np.array([[0, 1], [0, 0]], float)
    lam = 1.0
    Bn = 1j * n * np.eye(2) + n * N
    diff = np.linalg.inv(lam * np.eye(2) - Bn) - np.linalg.inv((lam - 1j * n) * np.eye(2))
    close(nrm(diff), n / (lam**2 + n**2), "resolvent diff")
    t = 0.5
    v = np.array([0, n ** (-0.75)])
    d = (expm(t * Bn) - np.exp(1j * n * t) * np.eye(2)) @ v
    close(np.linalg.norm(d), t * n**0.25, "blow", 1e-7)

# 吉田近似のレゾルベントの公式
M = -np.diag([0.0, 1.0, 5.0]) + np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 0]])
I = np.eye(3)
R = lambda lam, X: np.linalg.inv(lam * I - X)
for n in (3, 40):
    for lam in (0.7, 4.0):
        An = n * M @ R(n, M)
        mu = n * lam / (n + lam)
        close(R(lam, An), n**2 / (lam + n) ** 2 * R(mu, M) + I / (lam + n), "yosida")

# 書き換えの恒等式（例題 14 の大域解）
M = np.array([[-1.0, 0.5], [-0.5, -0.2]])
u0 = np.array([1.0, -2.0])
f = lambda s: np.array([np.sin(3 * s), s])
w = lambda t: expm(t * M) @ u0 + quad_vec(lambda s: expm((t - s) * M) @ f(s), 0, t, epsabs=1e-13)[0]
t, c = 1.1, 2.0
rhs = np.exp(-c * t) * expm(t * M) @ u0 + quad_vec(
    lambda s: np.exp(-c * (t - s)) * expm((t - s) * M) @ (f(s) + c * w(s)), 0, t, epsabs=1e-12)[0]
close(rhs, w(t), "shift identity", 1e-7)

# g(u)=3u-u^3
uu = np.linspace(-1, 1, 2001)
ok(np.max(np.abs(3 * uu - uu**3)) <= 2 + 1e-12 and np.all(np.diff(3 * uu - uu**3) >= 0), "g")

# 離散ラプラシアンの下界 0.79
g = lambda y: y * np.exp(1 - y)
ys = np.log(4) / 3
close(g(ys), g(4 * ys), "crossing")
ok(0.791 < g(ys) < 0.792, "value 0.791")

# 演習 B6, A3, C4, C5
A = np.diag([0.0, -1.0])
B = np.array([[0, 1], [0, 0]], float)
for t in (0.4, 2.0):
    close(expm(t * (A + B)), [[1, 1 - np.exp(-t)], [0, np.exp(-t)]], "B6")
for al in (0.5, 2.3):
    lam = 1.7
    val = quad(lambda t: t ** (al - 1) * np.exp(-t * lam), 0, np.inf)[0]
    from math import gamma
    close(val / gamma(al), lam ** (-al), "C4", 1e-7)
for beta in (-3.0, 0.0, 8.0):
    N = 400
    h = 1 / (N + 1)
    D2 = (np.diag(-2 * np.ones(N)) + np.diag(np.ones(N - 1), 1) + np.diag(np.ones(N - 1), -1)) / h**2
    D1 = (np.diag(np.ones(N - 1), 1) - np.diag(np.ones(N - 1), -1)) / (2 * h)
    ev = np.sort(np.linalg.eigvals(D2 - beta * D1).real)[::-1][:2]
    close(ev, [-(np.pi**2 + beta**2 / 4), -(4 * np.pi**2 + beta**2 / 4)], "C5 eig", 1e-3)

# 演習 C3 の積分の上界に使う不等式 (‖x‖²+(‖x'‖+s v1‖x‖)²)^{1/2} <= (1+s v1)‖x‖_{H1}
for k in range(1000):
    p, q, sv = rng.uniform(0, 5, 3)
    ok(np.hypot(p, q + sv * p) <= (1 + sv) * np.hypot(p, q) + 1e-12, "C3 ineq")

# 定理14.9 の後の例：(H1) を外すと α=1, t=1/2 で評価が破れる
A = np.array([[-1, 4], [0, -1]], float)
M = A @ expm(0.5 * A)
close(M, np.exp(-0.5) * np.array([[-1, 2], [0, -1]]), "frac ex matrix")
close(nrm(M), np.exp(-0.5) * (1 + np.sqrt(2)), "frac ex norm")
ok(nrm(M) > 1.4 and 2 / e < 0.75, "frac ex bound")

# 例題14.4：定理14.16 の τ（M=1, ω=0, ρ=2, L=1+3ρ²）
L = 1 + 3 * 2**2
ok(min(1, 1 / (L * 2 + 1), 1 / (2 * (L + 1))) == 1 / 28, "tau")

# 例14.2：|λ|/|λ+s| = 1/|1+e^{iφ}|
for phi in (2.0, 3.0, 3.14):
    lam = 2.5 * np.exp(1j * phi)
    close(abs(lam) / abs(lam + 2.5), 1 / abs(1 + np.exp(1j * phi)), "sector const")

if fails:
    sys.exit(f"{len(fails)} failures")
print("check_ch14: all passed")
