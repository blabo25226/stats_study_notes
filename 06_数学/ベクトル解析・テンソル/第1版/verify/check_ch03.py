"""第3章の本文と解答の数値・恒等式・反例を確かめる。失敗すれば非0で終わる。

式を微分して写すだけにならないように、数値積分、有限差分、別の座標での計算を使う。
乱数は使わない（有限差分の評価点は固定）。
"""
import numpy as np
from numpy import cos, sin, pi, exp, sqrt

TOL = 1e-6


def close(a, b, tol=TOL, msg=""):
    assert np.allclose(a, b, atol=tol, rtol=0), f"{msg}: {a} != {b}"


def gl(a, b, n=80):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (b - a) * x + 0.5 * (a + b), 0.5 * (b - a) * w


def line(F, gamma, a, b, n=400, pieces=1, h=1e-6):
    """区分的に滑らかな曲線の線積分。速度は中心差分。"""
    total = 0.0
    edges = np.linspace(a, b, pieces + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        t, w = gl(lo, hi, n)
        p = np.array(gamma(t))
        v = (np.array(gamma(t + h)) - np.array(gamma(t - h))) / (2 * h)
        total += np.sum(w * np.sum(np.array(F(*p)) * v, axis=0))
    return total


def surf(F, r, u0, u1, v0, v1, n=80, h=1e-6):
    """流束。r_u, r_v は中心差分。"""
    u, wu = gl(u0, u1, n)
    v, wv = gl(v0, v1, n)
    U, V = np.meshgrid(u, v, indexing="ij")
    W = np.outer(wu, wv)
    ru = (np.array(r(U + h, V)) - np.array(r(U - h, V))) / (2 * h)
    rv = (np.array(r(U, V + h)) - np.array(r(U, V - h))) / (2 * h)
    N = np.cross(ru, rv, axis=0)
    return np.sum(W * np.sum(np.array(F(*r(U, V))) * N, axis=0))


def jac(F, x, h=1e-5):
    x = np.array(x, float)
    cols = []
    for i in range(len(x)):
        e = np.zeros_like(x)
        e[i] = h
        cols.append((np.array(F(*(x + e))) - np.array(F(*(x - e)))) / (2 * h))
    return np.array(cols).T  # J[i,j] = d_j F_i


def curl(F, x):
    J = jac(F, x)
    return np.array([J[2, 1] - J[1, 2], J[0, 2] - J[2, 0], J[1, 0] - J[0, 1]])


def div(F, x):
    return np.trace(jac(F, x))


def disk(f, R=1.0, r0=0.0, n=80):
    r, wr = gl(r0, R, n)
    t = 2 * pi * np.arange(200) / 200
    RR, T = np.meshgrid(r, t, indexing="ij")
    return np.sum(wr[:, None] * f(RR * cos(T), RR * sin(T)) * RR) * 2 * pi / 200


circle = lambda t: (cos(t), sin(t))
vortex = lambda x, y: (-y / (x * x + y * y), x / (x * x + y * y))
sphere = lambda th, ph: (sin(th) * cos(ph), sin(th) * sin(ph), cos(th))
source = lambda x, y, z: tuple(np.array([x, y, z]) / (x * x + y * y + z * z) ** 1.5)

# --- 例題3.1 楕円の面積と循環、反例（渦） ---
a, b = 2.3, 0.7
ell = lambda t: (a * cos(t), b * sin(t))
close(0.5 * line(lambda x, y: (-y, x), ell, 0, 2 * pi), pi * a * b, msg="ellipse area")
F = lambda x, y: (-y ** 3, x ** 3)
close(line(F, circle, 0, 2 * pi), 1.5 * pi, msg="ex3.1 line")
close(disk(lambda x, y: 3 * (x * x + y * y)), 1.5 * pi, msg="ex3.1 area")
close(line(vortex, circle, 0, 2 * pi), 2 * pi, msg="vortex")
for p in [(0.3, 0.4), (-1.2, 0.5)]:
    J = jac(vortex, p)
    close(J[1, 0] - J[0, 1], 0, 1e-5, "vortex curl")
# 円環（穴を含まない）：外は左回り、内は右回り
close(line(vortex, lambda t: (2 * cos(t), 2 * sin(t)), 0, 2 * pi)
      - line(vortex, circle, 0, 2 * pi), 0, msg="annulus")

# --- 発散定理：球面の流束と反例、球殻 ---
for R in (0.5, 1.0, 3.0):
    close(surf(source, lambda t, p: tuple(R * np.array(sphere(t, p))), 0, pi, 0, 2 * pi), 4 * pi, 1e-5, "source flux")
close(div(source, (0.3, -0.5, 0.8)), 0, 1e-5)
# 特異点を含まない球（中心(3,0,0)）では流束0
close(surf(source, lambda t, p: (3 + np.array(sphere(t, p))[0], np.array(sphere(t, p))[1], np.array(sphere(t, p))[2]),
           0, pi, 0, 2 * pi), 0, 1e-5, "no singularity")
close(surf(lambda x, y, z: (x, y, z), sphere, 0, pi, 0, 2 * pi), 4 * pi, 1e-5)


# 本文「数値での確かめ」：半径1の球（中心(c,0,0)）の面の流束と体積積分
def ball_check(c, n):
    th, wt = gl(0, pi, n)
    ph = 2 * pi * np.arange(2 * n) / (2 * n)
    T, P = np.meshgrid(th, ph, indexing="ij")
    W = wt[:, None] * sin(T) * 2 * pi / (2 * n)
    om = np.array(sphere(T, P))
    C = np.array([c, 0, 0])[:, None, None]
    X = C + om
    fn = (X * om).sum(0) / np.sqrt((X ** 2).sum(0)) ** 3
    vol = 0.0
    for rho, wr in zip(*gl(0, 1, n)):
        Y = C + rho * om
        s = np.sqrt((Y ** 2).sum(0))
        dv = sum(s ** -3 - 3 * Y[i] ** 2 * s ** -5 for i in range(3))
        vol += wr * rho ** 2 * np.sum(W * dv)
    return np.sum(W * fn), vol, np.sum(W * np.abs(fn))


for n, bound in ((8, 1.35e-4), (16, 4.15e-9), (32, 1e-12)):
    flux, vol, total = ball_check(3, n)
    assert abs(flux) < bound and abs(vol) < 1e-16, (n, flux, vol)
    close(total, 0.72, 5e-3, "abs flux")
    flux0, vol0, _ = ball_check(0, n)
    close(flux0, 4 * pi, 1e-12)
    assert abs(vol0) < 1e-13, (n, vol0)
assert abs(ball_check(3, 8)[0]) > 1.25e-4 and abs(ball_check(3, 16)[0]) > 4.05e-9
# 8分の1の面のヤコビアンの符号
th, ph = 0.7, 0.4
assert sin(th) * cos(th) > 0 and sin(th) ** 2 * cos(ph) > 0

# --- ストークス：半球面 ---
F = lambda x, y, z: (-y, x, 0 * x)
equator = lambda t: (cos(t), sin(t), 0 * t)
close(line(F, equator, 0, 2 * pi), 2 * pi)
close(curl(F, (0.2, 0.3, 0.4)), [0, 0, 2], 1e-6)
close(surf(lambda x, y, z: (0 * x, 0 * x, 2 + 0 * x), sphere, 0, pi / 2, 0, 2 * pi), 2 * pi, 1e-5)
# 合成した P, Q の恒等式（曲がった曲面と多項式でない場）
G = lambda x, y, z: (sin(y * z), x * x * z, exp(x) * y)
r = lambda u, v: (u + v * v, u * v, sin(u) + v)


def PQ(u, v, h=1e-5):
    x = np.array(r(u, v))
    ru = (np.array(r(u + h, v)) - np.array(r(u - h, v))) / (2 * h)
    rv = (np.array(r(u, v + h)) - np.array(r(u, v - h))) / (2 * h)
    g = np.array(G(*x))
    return g @ ru, g @ rv


u0, v0, h = 0.4, -0.3, 1e-4
lhs = (PQ(u0 + h, v0)[1] - PQ(u0 - h, v0)[1]) / (2 * h) - (PQ(u0, v0 + h)[0] - PQ(u0, v0 - h)[0]) / (2 * h)
ru = (np.array(r(u0 + h, v0)) - np.array(r(u0 - h, v0))) / (2 * h)
rv = (np.array(r(u0, v0 + h)) - np.array(r(u0, v0 - h))) / (2 * h)
close(lhs, curl(G, r(u0, v0)) @ np.cross(ru, rv), 1e-5, "Stokes identity")

# --- メビウスの帯：つなぎ目が足される ---
mob = lambda u, v: np.array([(1 + v * cos(u / 2)) * cos(u), (1 + v * cos(u / 2)) * sin(u), v * sin(u / 2)])
for v in (-0.4, 0.1, 0.5):
    close(mob(2 * pi, v), mob(0, -v), 1e-12)
# 境界の線積分 = 面積分、ただし境界は D の4辺の和
G = lambda x, y, z: (x + z - y, x * z, y + x * x)
bd = (line(G, lambda u: tuple(mob(u, -0.5 + 0 * u)), 0, 2 * pi)
      + line(G, lambda v: tuple(mob(2 * pi + 0 * v, v)), -0.5, 0.5)
      - line(G, lambda u: tuple(mob(u, 0.5 + 0 * u)), 0, 2 * pi)
      - line(G, lambda v: tuple(mob(0 * v, v)), -0.5, 0.5))


def curlG(x, y, z):
    return (1 - x, 1 - 2 * x, z + 1)


close(bd, surf(curlG, lambda u, v: tuple(mob(u, v)), 0, 2 * pi, -0.5, 0.5), 1e-5, "Mobius")
right = line(G, lambda v: tuple(mob(2 * pi + 0 * v, v)), -0.5, 0.5)
left = -line(G, lambda v: tuple(mob(0 * v, v)), -0.5, 0.5)
close(right, left, 1e-6, "seams add")
assert abs(right) > 1e-3

# --- ポテンシャル：例題3.3、星形の式 ---
F = lambda x, y: (2 * x * y, x * x + 3 * y * y)
t, w = gl(0, 1)
for p in [(0.7, -1.1), (2.0, 0.5)]:
    f = np.sum(w * (F(t * p[0], t * p[1])[0] * p[0] + F(t * p[0], t * p[1])[1] * p[1]))
    close(f, p[0] ** 2 * p[1] + p[1] ** 3, msg="ex3.3")
close(line(lambda x, y: (-y, x), circle, 0, 2 * pi), 2 * pi)
# 単位円と中心(3,0)の円
close(line(vortex, lambda t: (3 + cos(t), sin(t)), 0, 2 * pi), 0)

# --- 星形の領域のベクトルポテンシャル（多項式でない発散0の場） ---
F = lambda x, y, z: (sin(y) * z, exp(x * z), x * y + cos(x))


def A(x, y, z):
    p = np.array([x, y, z])
    vals = np.array(F(*np.outer(p, t)))
    return tuple(np.sum(w * t * np.cross(vals, p[:, None], axis=0), axis=1))


for p in [(0.3, -0.7, 0.9), (1.1, 0.4, -0.5)]:
    close(div(F, p), 0, 1e-6)
    close(curl(A, p), F(*p), 1e-5, "vector potential")
# 半球2つの流束は 2pi ずつ
close(surf(source, sphere, 0, pi / 2, 0, 2 * pi), 2 * pi, 1e-5)
close(surf(source, sphere, pi / 2, pi, 0, 2 * pi), 2 * pi, 1e-5)

# --- グリーンの恒等式の例 ---
close(surf(lambda x, y, z: (x * x * x, x * x * y, x * x * z), sphere, 0, pi, 0, 2 * pi), 4 * pi / 3, 1e-5)

# --- ニュートン・ポテンシャル：u=(1-r^2)^5 を -Δu から取り戻す（動径の公式） ---
u = lambda r: np.where(r < 1, np.clip(1 - r ** 2, 0, None) ** 5, 0.0)


def f(r):
    s = np.clip(1 - r ** 2, 0, None)
    return 30 * s ** 4 - 80 * r ** 2 * s ** 3  # -Δu


for r0 in (0.1, 0.5, 0.9, 1.5):
    s1, w1 = gl(0, min(r0, 1.0))
    inner = np.sum(w1 * f(s1) * s1 ** 2) / r0
    outer = 0.0
    if r0 < 1:
        s2, w2 = gl(r0, 1)
        outer = np.sum(w2 * f(s2) * s2)
    close(inner + outer, u(r0), 1e-8, "Newton")
    # 有限差分のラプラシアンでも -Δu = f
    h = 1e-4
    lap = (u(r0 + h) - 2 * u(r0) + u(r0 - h)) / h ** 2 + 2 / r0 * (u(r0 + h) - u(r0 - h)) / (2 * h)
    close(-lap, f(r0), 1e-4, "laplacian")

# --- ∇×(∇×U) の恒等式（第1成分の式） ---
U = lambda x, y, z: (sin(x * y) * z, exp(y - z) * x, cos(x + y * z))


def D2(F, p, h=1e-3):
    return lambda i, j, k: _d2(F, np.array(p, float), i, j, k, h)


def _d2(F, p, i, j, k, h):
    ei = np.eye(3)[j] * h
    ej = np.eye(3)[k] * h
    g = lambda q: F(*q)[i]
    return (g(p + ei + ej) - g(p + ei - ej) - g(p - ei + ej) + g(p - ei - ej)) / (4 * h * h)


p = (0.3, 0.2, -0.4)
cc = curl(lambda *q: tuple(curl(U, q)), p)
d = D2(U, p)
graddiv = np.array([sum(d(j, i, j) for j in range(3)) for i in range(3)])
lap = np.array([sum(d(i, j, j) for j in range(3)) for i in range(3)])
close(cc, graddiv - lap, 1e-3, "curl curl")
close(curl(lambda x, y, z: (0, 0, y), p), [1, 0, 0])
close(curl(lambda x, y, z: (0, 0, -y), p), [-1, 0, 0])

# --- 回転する OU ---
c = 1.7
pdf = lambda x, y: exp(-(x * x + y * y) / 2) / (2 * pi)


def J(x, y):
    h = 1e-6
    b = (-x - c * y, -y + c * x)
    gx = (pdf(x + h, y) - pdf(x - h, y)) / (2 * h)
    gy = (pdf(x, y + h) - pdf(x, y - h)) / (2 * h)
    return (b[0] * pdf(x, y) - gx, b[1] * pdf(x, y) - gy)


close(div(J, (0.4, -0.9)), 0, 1e-4)
rad = 1.3
close(line(J, lambda t: (rad * cos(t), rad * sin(t)), 0, 2 * pi), c * rad ** 2 * exp(-rad ** 2 / 2), 1e-6, "circulation")
s, ws = gl(0, 12, 200)
close(np.sum(ws * J(s, 0 * s)[1]), c / (2 * pi), 1e-6, "half line")
# 定常共分散：リヤプノフ方程式
A2 = np.array([[-1, -c], [c, -1]])
close(A2 + A2.T + 2 * np.eye(2), 0)

# --- 演習 ---
close(line(lambda x, y: (x ** 2 - y ** 3, x ** 3 + y ** 2), circle, 0, 2 * pi), 1.5 * pi, msg="A1")
close(surf(lambda x, y, z: (x ** 3, y ** 3, z ** 3), sphere, 0, pi, 0, 2 * pi), 12 * pi / 5, 1e-5, "A2")
F = lambda x, y, z: (2 * x * y + z, x * x, x + 3 * z * z)
close(curl(F, (0.3, 0.4, 0.5)), 0, 1e-5)
close(line(F, lambda t: (t, 2 * t ** 2, t ** 3), 0, 1), 4, msg="A3")
close(line(vortex, lambda t: (2 * cos(t), sin(t)), 0, 2 * pi), 2 * pi, msg="B1")
tt = 2 * pi * np.arange(400) / 400
close(np.mean(1 / (4 * cos(tt) ** 2 + sin(tt) ** 2)) * 2 * pi, pi, msg="B1(3)")
# B2
close(disk(lambda x, y: x * x + y * y), pi / 2)
uu = lambda x, y: -(x * x + y * y) ** 2 / 16
h = 1e-4
p = (0.3, 0.5)
lapu = (uu(p[0] + h, p[1]) + uu(p[0] - h, p[1]) + uu(p[0], p[1] + h) + uu(p[0], p[1] - h) - 4 * uu(*p)) / h ** 2
close(-lapu, p[0] ** 2 + p[1] ** 2, 1e-5, "B2")
close((uu(1 + h, 0) - uu(1 - h, 0)) / (2 * h), -0.25, 1e-6)
# B3
F = lambda x, y, z: (y, z, x + 1)
A = lambda x, y, z: ((z * z - x * y) / 3 - y / 2, (x * x - y * z) / 3 + x / 2, (y * y - z * x) / 3)
close(curl(A, (0.2, -0.6, 0.7)), F(0.2, -0.6, 0.7), 1e-6, "B3 curl")
close(line(A, equator, 0, 2 * pi), pi, msg="B3 line")
close(surf(F, sphere, 0, pi / 2, 0, 2 * pi), pi, 1e-5, "B3 flux")
# B4
M = np.array([[-1.0, 2], [0, -1]])
S = np.array([[3.0, 1], [1, 1]])
close(M @ S + S @ M.T + 2 * np.eye(2), 0)
Si = np.linalg.inv(S)
pdf = lambda x, y: exp(-0.5 * (Si[0, 0] * x * x + 2 * Si[0, 1] * x * y + Si[1, 1] * y * y)) / (2 * pi * sqrt(2))


def J4(x, y, h=1e-6):
    gx = (pdf(x + h, y) - pdf(x - h, y)) / (2 * h)
    gy = (pdf(x, y + h) - pdf(x, y - h)) / (2 * h)
    return (M[0, 0] * x * pdf(x, y) + M[0, 1] * y * pdf(x, y) - gx,
            M[1, 0] * x * pdf(x, y) + M[1, 1] * y * pdf(x, y) - gy)


close(div(J4, (0.8, -0.3)), 0, 1e-4)
close(J4(0.8, -0.3), ((-0.8 - 0.9) / 2 * pdf(0.8, -0.3), (-0.8 - 0.3) / 2 * pdf(0.8, -0.3)), 1e-8)
s, ws = gl(0, 20, 300)
close(np.sum(ws * J4(s, 0 * s)[1]), -1 / (2 * pi * sqrt(2)), 1e-6, "B4 half line")
L = np.linalg.cholesky(S)
for q in (0.5, 2.0):
    ell = lambda t: tuple(sqrt(q) * (L @ np.array([cos(t), sin(t)])))
    close(line(J4, ell, 0, 2 * pi), -q * exp(-q / 2), 1e-6, "B4 circulation")

# C1 平均値の性質（調和な多項式と点の湧き出し）
u = lambda x, y, z: x * x - z * z + x * y + 2
a0 = np.array([0.3, -0.2, 0.5])
for rr in (0.2, 1.7):
    t1, w1 = gl(0, pi)
    t2 = 2 * pi * np.arange(100) / 100
    T, P = np.meshgrid(t1, t2, indexing="ij")
    X = [a0[i] + rr * sphere(T, P)[i] for i in range(3)]
    m = np.sum(w1[:, None] * u(*X) * sin(T)) * 2 * pi / 100 / (4 * pi)
    close(m, u(*a0), 1e-8, "C1")
# C2
V = vortex
F = lambda x, y: (2.5 * V(x, y)[0] + 2 * x * y, 2.5 * V(x, y)[1] + x * x)
close(line(F, circle, 0, 2 * pi) / (2 * pi), 2.5, msg="C2 kappa")
close(line(F, lambda t: ((2 + cos(3 * t)) * cos(t), (2 + cos(3 * t)) * sin(t)), 0, 2 * pi), 5 * pi, 1e-6, "C2 loop")
# C3
phi = lambda x, y: y / 4 + (3 * x * x * y - y ** 3) / 12
F = lambda x, y: (0 * x, x * x)


def grad(f, x, y, h=1e-5):
    return ((f(x + h, y) - f(x - h, y)) / (2 * h), (f(x, y + h) - f(x, y - h)) / (2 * h))


wf = lambda x, y: tuple(np.array(F(x, y)) - np.array(grad(phi, x, y)))
p = (0.3, 0.6)
close(wf(*p), (-p[0] * p[1] / 2, (3 * p[0] ** 2 + p[1] ** 2 - 1) / 4), 1e-8)
close(div(wf, p), 0, 1e-4)
for th in np.linspace(0, 6, 7):
    x, y = cos(th), sin(th)
    close(x * wf(x, y)[0] + y * wf(x, y)[1], 0, 1e-8, "C3 normal")
    close(x * grad(phi, x, y)[0] + y * grad(phi, x, y)[1], x * x * y, 1e-8)
gp = lambda x, y: np.array(grad(phi, x, y))
close(disk(lambda x, y: np.sum(gp(x, y) * np.array(wf(x, y)), axis=0)), 0, 1e-6, "orthogonal")
# 別の psi では値が大きくなる
for psi in (lambda x, y: phi(x, y) + 0.1 * x * y, lambda x, y: phi(x, y) + 0.2 * x ** 2, lambda x, y: 0 * x):
    val = disk(lambda x, y: np.sum((np.array(F(x, y)) - np.array(grad(psi, x, y))) ** 2, axis=0))
    base = disk(lambda x, y: np.sum(np.array(wf(x, y)) ** 2, axis=0))
    assert val > base + 1e-4
# D1(2)
h_ = lambda s: 1 / (1 + s ** 4)
d = lambda s, e=1e-6: (h_(s + e) - h_(s - e)) / (2 * e)
close(d(1.0), -1.0, 1e-6)
close(d(2.0), -32 / 289, 1e-6)

print("check_ch03: all assertions passed")
