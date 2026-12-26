"""第2章の本文と解答の数値・恒等式・反例を確かめる。失敗すれば非0で終わる。

本文の式を写すだけにならないように、折れ線の長さ、内接三角形の面積の総和、
有限差分で作った法線、別の助変数表示を使う。乱数は使わない。
"""
import numpy as np
from numpy import cos, sin, pi, sqrt, exp

TOL = 1e-6


def close(a, b, tol=TOL, msg=""):
    assert np.allclose(a, b, atol=tol, rtol=0), f"{msg}: {a} != {b}"


def gl(a, b, n=80, pieces=1):
    x, w = np.polynomial.legendre.leggauss(n)
    e = np.linspace(a, b, pieces + 1)
    lo, hi = e[:-1, None], e[1:, None]
    return (0.5 * (hi - lo) * x + 0.5 * (hi + lo)).ravel(), (0.5 * (hi - lo) * w).ravel()


def polylen(g, a, b, n):
    p = np.array(g(np.linspace(a, b, n + 1)))
    return np.sqrt((np.diff(p, axis=1) ** 2).sum(0)).sum()


def vel(g, t, h=1e-6):
    return (np.array(g(t + h)) - np.array(g(t - h))) / (2 * h)


def work(F, g, a, b, n=80, pieces=8):
    t, w = gl(a, b, n, pieces)
    return np.sum(w * (np.array(F(*g(t))) * vel(g, t)).sum(0))


def cross_flux(F, g, a, b):
    t, w = gl(a, b)
    Fx, Fy = F(*g(t))
    v = vel(g, t)
    return np.sum(w * (Fx * v[1] - Fy * v[0]))


def surf(r, u0, u1, v0, v1, F=None, n=60, pieces=4, h=1e-6):
    """面積（F=None）か流束。偏微分は中心差分。"""
    u, wu = gl(u0, u1, n, pieces)
    v, wv = gl(v0, v1, n, pieces)
    U, V = np.meshgrid(u, v, indexing="ij")
    W = np.outer(wu, wv)
    ru = (np.array(r(U + h, V)) - np.array(r(U - h, V))) / (2 * h)
    rv = (np.array(r(U, V + h)) - np.array(r(U, V - h))) / (2 * h)
    c = np.cross(ru, rv, axis=0)
    if F is None:
        return np.sum(W * np.sqrt((c ** 2).sum(0)))
    return np.sum(W * (np.array(F(*r(U, V))) * c).sum(0))


# --- 2.1 単位円の2つの風 ---
circ = lambda t: (cos(t), sin(t))
rot = lambda x, y: (-y, x)
src = lambda x, y: (x, y)
close(work(rot, circ, 0, 2 * pi), 2 * pi)
close(cross_flux(rot, circ, 0, 2 * pi), 0)
close(work(src, circ, 0, 2 * pi), 0)
close(cross_flux(src, circ, 0, 2 * pi), 2 * pi)

# --- 長さ ---
cyc = lambda t: (t - sin(t), 1 - cos(t))
close(polylen(cyc, 0, 2 * pi, 20000), 8, 1e-6)
# 反例：折れ線の長さは下界 sum 4/(2k+3) 以上で、増え続ける
prev = 0
for K in (10, 100, 1000, 10000):
    k = np.arange(K, 0, -1)
    t = np.concatenate([[0], 2 / (2 * k + 1), [1]])
    y = np.concatenate([[0], t[1:] * sin(pi / t[1:])])
    ell = np.hypot(np.diff(t), np.diff(y)).sum()
    assert ell >= np.sum(4 / (2 * np.arange(1, K) + 3)) and ell > prev + 3
    prev = ell
# A1
close(polylen(lambda t: (t ** 2, t ** 3), 0, 1, 20000), (13 * sqrt(13) - 8) / 27, 1e-7)
# B3 (t, t^2 sin(pi/t)) は Lipschitz の上界以下
g = lambda t: (t, t ** 2 * sin(pi / np.where(t == 0, 1, t)))
assert polylen(g, 0, 1, 200000) <= sqrt(1 + (2 + pi) ** 2)
# C2
for k in (1, 7, 50):
    gk = lambda t, k=k: (t, np.abs(k * t - np.round(k * t)) / k)
    close(polylen(gk, 0, 1, 4 * k * 100), sqrt(2), 1e-9)

# --- 取り替え ---
tau = lambda s: 16 * s ** 3 - 24 * s ** 2 + 9 * s
close([tau(0), tau(.25), tau(.75), tau(1)], [0, 1, 0, 1])
close(polylen(lambda s: (tau(s), 0 * s), 0, 1, 4000), 3, 1e-9)
close(work(lambda x, y: (x ** 2 + 1, y), lambda s: (tau(s), 0 * s), 0, 1),
      work(lambda x, y: (x ** 2 + 1, y), lambda t: (t, 0 * t), 0, 1))

# --- 提灯：頂点を実際に作って三角形の面積を足す ---
def lantern(M, N):
    j = np.arange(M)[:, None]
    i = np.arange(N)[None, :]
    def P(jj, ang):
        jj = np.broadcast_to(jj, ang.shape)
        return np.stack([cos(ang), sin(ang), jj / M], -1)
    off = (j % 2) * pi / N
    a = 2 * pi * i / N + off
    tot = 0
    # 下の辺を底とする三角形と、上の辺を底とする三角形
    for A, B, C in ((P(j, a), P(j, a + 2 * pi / N), P(j + 1, a + pi / N)),
                    (P(j + 1, a - pi / N), P(j + 1, a + pi / N), P(j, a))):
        tot += 0.5 * np.linalg.norm(np.cross(B - A, C - A), axis=-1).sum()
    return tot


formula = lambda M, N: 2 * N * sin(pi / N) * sqrt(1 + M ** 2 * (1 - cos(pi / N)) ** 2)
for M, N in ((1, 3), (3, 8), (7, 5), (50, 20)):
    close(lantern(M, N), formula(M, N), 1e-9)
c = 1.3
close(formula(int(c * 4000 ** 2), 4000), 2 * pi * sqrt(1 + c ** 2 * pi ** 4 / 4), 1e-4)
assert formula(400 ** 3, 400) > 1000

# --- 曲面 ---
sph = lambda a: (lambda t, p: (a * sin(t) * cos(p), a * sin(t) * sin(p), a * cos(t)))
pos = lambda x, y, z: (x, y, z)
close(surf(sph(1.5), 0, pi, 0, 2 * pi), 4 * pi * 1.5 ** 2, 1e-5)
close(surf(sph(1.5), 0, pi, 0, 2 * pi, pos), 4 * pi * 1.5 ** 3, 1e-5)
al, L = 0.7, 2.0
cone = lambda t, p: (t * sin(al) * cos(p), t * sin(al) * sin(p), t * cos(al))
close(surf(cone, 0, L, 0, 2 * pi), pi * L ** 2 * sin(al), 1e-5)
up = lambda x, y, z: (0 * x, 0 * x, 1 + 0 * x)
c1 = lambda t, p: (t * cos(p), t * sin(p), t)
close(surf(c1, 0, 1, 0, 2 * pi, up), pi)
close(surf(lambda p, t: c1(t, p), 0, 2 * pi, 0, 1, up), -pi)
# 反例 cex:02-surf (2)：2対1の取り替えは2倍
plane = lambda u, v: (u, v, 0 * u)
sq = lambda rr, th: plane((rr * cos(th)) ** 2 - (rr * sin(th)) ** 2, 2 * rr ** 2 * cos(th) * sin(th))
close(surf(sq, 1, 2, 0, 2 * pi), 30 * pi, 1e-4)  # 極座標 (rr,th) の表示
close(pi * (16 - 1), 15 * pi)
# (1) 鏡像の正方形
tl = lambda s, t: plane(-3 - s, t)
close(surf(plane, 1, 2, 0, 1, up) + surf(tl, -2, -1, 0, 1, up), 0)
close(surf(plane, 1, 2, 0, 1) + surf(tl, -2, -1, 0, 1), 2)
# A3, A4
par = lambda s, p: (s * cos(p), s * sin(p), s ** 2 / 2)
close(surf(par, 0, 1, 0, 2 * pi), 2 * pi * (2 * sqrt(2) - 1) / 3, 1e-6)
a, H = 1.7, 0.9
cyl = lambda p, z: (a * cos(p), a * sin(p), z)
close(surf(cyl, 0, 2 * pi, 0, H, pos), 2 * pi * a ** 2 * H, 1e-5)
# B1
a, R = 0.6, 2.0
tor = lambda t, p: ((R + a * cos(t)) * cos(p), (R + a * cos(t)) * sin(p), a * sin(t))
close(surf(tor, 0, 2 * pi, 0, 2 * pi), 4 * pi ** 2 * a * R, 1e-5)
close(surf(tor, 0, 2 * pi, 0, 2 * pi, pos), -6 * pi ** 2 * a ** 2 * R, 1e-5)
# B2
a, h1, h2 = 1.3, -0.4, 0.9
close(surf(sph(a), np.arccos(h2 / a), np.arccos(h1 / a), 0, 2 * pi), 2 * pi * a * (h2 - h1), 1e-6)
close(2 * surf(sph(1), 0, pi / 6, 0, 2 * pi), 2 * pi * (2 - sqrt(3)), 1e-6)

# --- メビウスの帯 ---
mob = lambda u, v: ((1 + v * cos(u / 2)) * cos(u), (1 + v * cos(u / 2)) * sin(u), v * sin(u / 2))
u, v = np.meshgrid(np.linspace(-7, 13, 101), np.linspace(-.49, .49, 21))
close(mob(u + 2 * pi, v), mob(u, -v))
h = 1e-6
ru = (np.array(mob(u + h, v)) - np.array(mob(u - h, v))) / (2 * h)
rv = (np.array(mob(u, v + h)) - np.array(mob(u, v - h))) / (2 * h)
close((ru * rv).sum(0), 0)
close((np.cross(ru, rv, axis=0) ** 2).sum(0), (1 + v * cos(u / 2)) ** 2 + v ** 2 / 4)
c0 = np.cross(ru[:, 10, :], rv[:, 10, :], axis=0)  # v=0 の行
close(v[10, :], 0)
uu = u[10, :]
close(c0, [cos(uu) * sin(uu / 2), sin(uu) * sin(uu / 2), -cos(uu / 2)])
areas = []
for u0 in (0, 0.8, pi, 4.5):
    close(surf(mob, u0, u0 + 2 * pi, -.5, .5, up), 4 * sin(u0 / 2))
    areas.append(surf(mob, u0, u0 + 2 * pi, -.5, .5))
close(areas, areas[0])
F = lambda x, y, z: (y * z + exp(x), x ** 2, x + z ** 3 + 1)
close(surf(mob, 0, 4 * pi, -.5, .5, F, pieces=8), 0)

# --- 確率の流れ（有限差分で J と方程式を確かめる） ---
cc, t0, a = 0.8, 0.6, 1.4
p = lambda t, x, y: exp(-(x ** 2 + y ** 2) / (2 * (1 + t))) / (2 * pi * (1 + t))


def J(t, x, y, h=1e-5):
    q = p(t, x, y)
    return (-cc * y * q - (p(t, x + h, y) - p(t, x - h, y)) / (4 * h),
            cc * x * q - (p(t, x, y + h) - p(t, x, y - h)) / (4 * h))


x, y = np.meshgrid(np.linspace(-2, 2, 9), np.linspace(-2, 2, 9))
h = 1e-4
res = ((p(t0 + h, x, y) - p(t0 - h, x, y)) / (2 * h)
       + (J(t0, x + h, y)[0] - J(t0, x - h, y)[0]) / (2 * h)
       + (J(t0, x, y + h)[1] - J(t0, x, y - h)[1]) / (2 * h))
close(res, 0, 1e-6)
ca = lambda th: (a * cos(th), a * sin(th))
s = 1 + t0
out = a ** 2 / (2 * s ** 2) * exp(-a ** 2 / (2 * s))
close(cross_flux(lambda x, y: J(t0, x, y), ca, 0, 2 * pi), out)
close(work(lambda x, y: J(t0, x, y), ca, 0, 2 * pi), cc * a ** 2 / s * exp(-a ** 2 / (2 * s)))
P = lambda t: 1 - exp(-a ** 2 / (2 * (1 + t)))
close((P(t0 + h) - P(t0 - h)) / (2 * h), -out)
# 例題2.3（ブラウン運動、t=0.6）
pb = lambda x, y: exp(-(x ** 2 + y ** 2) / (2 * t0)) / (2 * pi * t0)
close(cross_flux(lambda x, y: (x * pb(x, y) / (2 * t0), y * pb(x, y) / (2 * t0)), ca, 0, 2 * pi),
      a ** 2 / (2 * t0 ** 2) * exp(-a ** 2 / (2 * t0)))

# A2
F2 = lambda x, y: (y, -x)
seg = lambda t: (t, t)
par2 = lambda t: (t, t ** 2)
close([work(F2, seg, 0, 1), work(F2, par2, 0, 1)], [0, -1 / 3])
close([cross_flux(F2, seg, 0, 1), cross_flux(F2, par2, 0, 1)], [1, 1])

print("check_ch02: すべて合格")
