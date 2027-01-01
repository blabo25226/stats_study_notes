"""第4章の本文と解答の数値・恒等式・反例を確かめる。失敗すれば非0で終わる。

曲線座標の公式の側と、直交座標の有限差分や数値積分の側を、別々に計算して比べる。
乱数は使わない（評価点は固定）。
"""
import numpy as np
from numpy import cos, sin, pi, exp, sqrt, log


def close(a, b, tol, msg):
    assert np.allclose(a, b, atol=tol, rtol=0), f"{msg}: {a} != {b}"


def grad(f, p, h=1e-5):
    p = np.asarray(p, float)
    return np.array([(np.asarray(f(p + h * e)) - np.asarray(f(p - h * e))) / (2 * h)
                     for e in np.eye(len(p))])


def lap(f, p, h=1e-4):
    p = np.asarray(p, float)
    return sum((np.asarray(f(p + h * e)) - 2 * np.asarray(f(p)) + np.asarray(f(p - h * e))) / h**2
               for e in np.eye(len(p)))


def gl(a, b, n):
    """[a,b] を等分し、各区間で20点のガウス求積を使う（全部で約 n 点）。高次の節点の計算を避ける。"""
    x, w = np.polynomial.legendre.leggauss(20)
    m = max(1, n // 20)
    edges = np.linspace(a, b, m + 1)
    mid, half = 0.5 * (edges[1:] + edges[:-1]), 0.5 * (edges[1:] - edges[:-1])
    return (mid[:, None] + half[:, None] * x).ravel(), (half[:, None] * w).ravel()


# ---------- 座標の写像、逆写像、計量 ----------
polar = lambda q: np.array([q[0] * cos(q[1]), q[0] * sin(q[1])])
polar_inv = lambda x: np.array([np.hypot(x[0], x[1]), 2 * np.arctan(x[1] / (np.hypot(x[0], x[1]) + x[0]))])
cyl = lambda q: np.array([q[0] * cos(q[1]), q[0] * sin(q[1]), q[2]])
sph = lambda q: q[0] * np.array([sin(q[1]) * cos(q[2]), sin(q[1]) * sin(q[2]), cos(q[1])])
sph_inv = lambda x: np.array([np.linalg.norm(x), np.arccos(x[2] / np.linalg.norm(x)),
                              2 * np.arctan(x[1] / (np.hypot(x[0], x[1]) + x[0]))])
cyl_inv = lambda x: np.array([*polar_inv(x[:2]), x[2]])

for name, Phi, inv, q, h_true in [
        ("polar", polar, polar_inv, np.array([1.7, 2.5]), [1, 1.7]),
        ("cyl", cyl, cyl_inv, np.array([0.8, -2.0, 0.3]), [1, 0.8, 1]),
        ("sph", sph, sph_inv, np.array([1.3, 0.7, -2.4]), [1, 1.3, 1.3 * sin(0.7)])]:
    close(inv(Phi(q)), q, 1e-10, name + " inverse")
    e = grad(Phi, q)  # 行が e_i
    g = e @ e.T
    close(g, np.diag(np.array(h_true, float)**2), 1e-8, name + " metric")
    unit = e / np.array(h_true)[:, None]
    if len(q) == 3:
        close(np.cross(unit[0], unit[1]), unit[2], 1e-8, name + " right-handed")

# 例題: 3種類の成分
e = grad(polar, [2, pi / 2])
F = np.array([-3.0, 1.0])
close(e @ F, [1, 6], 1e-8, "covariant")
close(np.linalg.solve(e.T, F), [1, 1.5], 1e-8, "contravariant")


# ---------- 一般の座標のラプラシアン（公式側）と直交座標の有限差分 ----------
def lb(Phi, ft, q, h=1e-4):
    """(1/sqrt g) d_i(sqrt g g^ij d_j f~) を入れ子の中心差分で計算する。"""
    def flux(p):
        e = grad(Phi, p, 1e-6)
        g = e @ e.T
        return sqrt(np.linalg.det(g)) * np.linalg.solve(g, grad(ft, p, 1e-6))
    d = sum((flux(q + h * u)[i] - flux(q - h * u)[i]) / (2 * h) for i, u in enumerate(np.eye(len(q))))
    e = grad(Phi, q)
    return d / sqrt(np.linalg.det(e @ e.T))


f3 = lambda x: exp(0.3 * x[0]) * sin(x[1]) + x[0] * x[1] * x[-1]
f2 = lambda x: exp(0.3 * x[0]) * sin(x[1]) + x[0]**2 * x[1]
al = 1.1
skew = lambda q: np.array([q[0] + q[1] * cos(al), q[1] * sin(al)])
parab = lambda q: np.array([q[0]**2 - q[1]**2, 2 * q[0] * q[1]])
A, B = 2.0, 0.7
ell = lambda q: np.array([A * q[0] * cos(q[1]), B * q[0] * sin(q[1])])
inv3 = lambda u: u / (u @ u)
for Phi, f, q in [(polar, f2, [1.2, 0.8]), (cyl, f3, [0.9, 1.0, 0.4]), (sph, f3, [1.1, 0.9, 0.5]),
                  (skew, f2, [0.4, 0.7]), (parab, f2, [0.8, 0.3]), (ell, f2, [0.7, 1.3]),
                  (inv3, f3, [0.9, 0.5, -0.6])]:
    q = np.array(q, float)
    close(lb(Phi, lambda p: f(Phi(p)), q), lap(f, Phi(q)), 2e-4, "Laplace-Beltrami")

# 斜交座標: f=q1 q2 の正しい値は -2c/s^2、直交系の式は 0
q = np.array([0.4, 0.7])
close(lb(skew, lambda p: p[0] * p[1], q), -2 * cos(al) / sin(al)**2, 2e-4, "skew q1q2")
# 放物座標の式
q = np.array([0.8, 0.3])
ft = lambda p: f2(parab(p))
close(lap(ft, q) / (4 * q @ q), lap(f2, parab(q)), 1e-4, "parabolic")
# 楕円型の座標（演習B1）
close(lb(ell, lambda p: p[0]**2, np.array([0.7, 1.3])), 2 / A**2 + 2 / B**2, 2e-4, "B1")
hr = lambda th: sqrt(A**2 * cos(th)**2 + B**2 * sin(th)**2)
ht = lambda r, th: r * sqrt(A**2 * sin(th)**2 + B**2 * cos(th)**2)
r0, h = 0.7, 1e-5
wrong = (ht(r0 + h, 0) / hr(0) * 2 * (r0 + h) - ht(r0 - h, 0) / hr(0) * 2 * (r0 - h)) / (2 * h) / (hr(0) * ht(r0, 0))
close(wrong, 4 / A**2, 1e-6, "B1 wrong formula")

# 連鎖律の系: Delta r = 1/r, Delta theta = 0
x0 = np.array([0.6, 1.1])
close(lap(lambda x: polar_inv(x), x0), [1 / np.linalg.norm(x0), 0], 1e-6, "coordinate laplacians")


# ---------- 発散と回転の表（円柱・球）を直交座標の差分と比べる ----------
Fc = lambda x: np.array([x[1] * x[2] + sin(x[0]), x[0]**2 - x[2], exp(0.2 * x[0]) * x[1]])


def cart_div_curl(F, x):
    J = grad(F, x)  # J[a,b] = d_a F_b
    return np.trace(J), np.array([J[1, 2] - J[2, 1], J[2, 0] - J[0, 2], J[0, 1] - J[1, 0]])


for Phi, hs, q in [(cyl, lambda p: np.array([1, p[0], 1.0]), [0.9, 1.0, 0.4]),
                   (sph, lambda p: np.array([1, p[0], p[0] * sin(p[1])]), [1.1, 0.9, 0.5])]:
    q = np.array(q, float)

    def unit(p):
        e = grad(Phi, p, 1e-6)
        return e / np.linalg.norm(e, axis=1)[:, None]

    comp = lambda p: unit(p) @ Fc(Phi(p))
    hq = hs(q)
    V = np.prod(hq)
    div = sum(grad(lambda p: np.prod(hs(p)) / hs(p)[i] * comp(p)[i], q)[i] for i in range(3)) / V
    D = grad(lambda p: hs(p) * comp(p), q)  # D[k,j] = d_k(h_j F_j)
    curl = np.array([(D[1, 2] - D[2, 1]) / (hq[1] * hq[2]),
                     (D[2, 0] - D[0, 2]) / (hq[2] * hq[0]),
                     (D[0, 1] - D[1, 0]) / (hq[0] * hq[1])])
    dc, cc = cart_div_curl(Fc, Phi(q))
    close(div, dc, 1e-5, "div table")
    close(curl, unit(q) @ cc, 1e-5, "curl formula")

# 枠内に書いた球座標の回転 theta 成分と発散を、そのままの形でもう一度
q = np.array([1.1, 0.9, 0.5])
r, th, ph = q


def comps(p):
    r_, t_, f_ = p
    er = np.array([sin(t_) * cos(f_), sin(t_) * sin(f_), cos(t_)])
    et = np.array([cos(t_) * cos(f_), cos(t_) * sin(f_), -sin(t_)])
    ef = np.array([-sin(f_), cos(f_), 0])
    v = Fc(sph(p))
    return np.array([er @ v, et @ v, ef @ v]), np.array([er, et, ef])


c_r = grad(lambda p: comps(p)[0][0], q)
curl_t = (c_r[2] / sin(th) - grad(lambda p: p[0] * comps(p)[0][2], q)[0]) / r
curl_r = (grad(lambda p: sin(p[1]) * comps(p)[0][2], q)[1] - grad(lambda p: comps(p)[0][1], q)[2]) / (r * sin(th))
curl_f = (grad(lambda p: p[0] * comps(p)[0][1], q)[0] - c_r[1]) / r
dc, cc = cart_div_curl(Fc, sph(q))
close([curl_r, curl_t, curl_f], comps(q)[1] @ cc, 1e-5, "spherical curl box")

# A2
for G, d, c in [(lambda x: np.array([-x[1], x[0], 0]), 0, 2),
                (lambda x: np.array([x[0], x[1], 0]) / np.hypot(x[0], x[1]), 1 / np.hypot(0.6, 0.8), 0)]:
    dv, cu = cart_div_curl(G, np.array([0.6, 0.8, 0.2]))
    close(dv, d, 1e-7, "A2 div")
    close(cu, [0, 0, c], 1e-7, "A2 curl")


# ---------- ベクトルのラプラシアン ----------
Fv = lambda x: np.array([sin(x[0] * x[1]) + x[1], x[0]**3 - exp(0.4 * x[1])])


def pcomp(F, q):
    th = q[1]
    R = np.array([[cos(th), sin(th)], [-sin(th), cos(th)]])
    return R @ F(polar(q))


q = np.array([1.3, 0.6])
r = q[0]
lapF = lap(Fv, polar(q))
lhs = np.array([[cos(q[1]), sin(q[1])], [-sin(q[1]), cos(q[1])]]) @ lapF
lp = [lb(polar, lambda p: pcomp(Fv, p)[k], q) for k in (0, 1)]
c = pcomp(Fv, q)
dth = grad(lambda p: pcomp(Fv, p), q)[1]
rhs = [lp[0] - c[0] / r**2 - 2 / r**2 * dth[1], lp[1] - c[1] / r**2 + 2 / r**2 * dth[0]]
close(lhs, rhs, 5e-4, "vector laplacian")
assert abs(lhs[0] - lp[0]) > 0.05, "成分のラプラシアンと違うはず"
const = lambda x: np.array([1.0, 0.0])
close(lb(polar, lambda p: pcomp(const, p)[0], q), -cos(q[1]) / r**2, 1e-4, "cex vector")
# B3
q = np.array([1.4, 0.8, 0.3])
r, th = q[0], q[1]
close(lb(sph, lambda p: cos(p[1]), q), -2 * cos(th) / r**2, 1e-4, "B3 r")
close(lb(sph, lambda p: -sin(p[1]), q), -cos(2 * th) / (r**2 * sin(th)), 1e-4, "B3 theta")
# A3
close(lb(sph, lambda p: p[0]**2, q), 6, 1e-4, "A3")
close(lb(sph, lambda p: p[0] * cos(p[1]), q), 0, 1e-4, "A3")

# ---------- 原点: int log r Δφ = 2π φ(0), int Δφ / r = -4π φ(0) ----------
x0 = np.array([0.3, -0.2])
bump = lambda x, c: np.maximum(1 - np.sum((x - c)**2, axis=0), 0)**4


def bump_lap(x, c):
    """(1-s)^4, s=|x-c|^2 のラプラシアン（直交座標）。"""
    d = x - c
    s = np.sum(d**2, axis=0)
    n = x.shape[0]
    return np.where(s < 1, 48 * (1 - s)**2 * s - 8 * n * (1 - s)**3, 0)


y = np.array([0.1, 0.2])
close(bump_lap(y[:, None], x0[:, None])[0], lap(lambda z: bump(z, x0), y), 1e-5, "bump lap")
rs, wr = gl(0, 2.0, 1000)
ts = np.linspace(0, 2 * pi, 800, endpoint=False)
Rg, Tg = np.meshgrid(rs, ts, indexing="ij")
X = np.array([Rg * cos(Tg), Rg * sin(Tg)])
val = np.sum(wr[:, None] * log(Rg) * bump_lap(X, x0[:, None, None]) * Rg) * 2 * pi / len(ts)
close(val, 2 * pi * (1 - x0 @ x0)**4, 1e-4, "log r")

c3 = np.array([0.2, -0.1, 0.25])
rs, wr = gl(0, 2.0, 400)
ct, wt = gl(-1, 1, 100)
ph = np.linspace(0, 2 * pi, 100, endpoint=False)
tot = 0.0
for rr, w in zip(rs, wr):
    st = sqrt(1 - ct**2)
    X = rr * np.array([np.outer(st, cos(ph)), np.outer(st, sin(ph)), np.outer(ct, np.ones_like(ph))])
    tot += w * rr * np.sum(wt[:, None] * bump_lap(X, c3[:, None, None])) * 2 * pi / len(ph)
close(tot, -4 * pi * (1 - c3 @ c3)**4, 1e-3, "1/r")

# C1(3): -∫u_C Δφ = ∫φ - 2πC φ(0)
a, C = 3.0, 0.8
D = a**2 / 4 - C * log(a)
rs, wr = gl(0, a, 1200)
ts = np.linspace(0, 2 * pi, 800, endpoint=False)
Rg, Tg = np.meshgrid(rs, ts, indexing="ij")
X = np.array([Rg * cos(Tg), Rg * sin(Tg)])
W = wr[:, None] * Rg * 2 * pi / len(ts)
lhsv = -np.sum(W * (-Rg**2 / 4 + C * log(Rg) + D) * bump_lap(X, x0[:, None, None]))
rhsv = np.sum(W * bump(X, x0[:, None, None])) - 2 * pi * C * (1 - x0 @ x0)**4
close(lhsv, rhsv, 1e-4, "C1")

# 距離だけの関数
for n in (2, 3, 5):
    x = np.arange(1, n + 1) * 0.3
    r = np.linalg.norm(x)
    close(lap(lambda z: sin(np.linalg.norm(z)), x), -sin(r) + (n - 1) / r * cos(r), 1e-5, "radial")

# ---------- ブラウン運動 ----------
# E f(|x+W_t|) を平面のガウス求積で計算し、時間微分を Lf の平均と比べる（台が原点と無限遠を避ける f）
f = lambda s: np.where((s > 0.5) & (s < 3), ((s - 0.5) * (3 - s))**4, 0.0)


def Lf(s, n=2):
    h = 1e-5
    return 0.5 * ((f(s + h) - 2 * f(s) + f(s - h)) / h**2 + (n - 1) / np.maximum(s, 0.1) * (f(s + h) - f(s - h)) / (2 * h))


rs, wr = gl(0.5, 3.0, 400)
ts = np.linspace(0, 2 * pi, 400, endpoint=False)
x = np.array([1.2, 0.5])
Rg, Tg = np.meshgrid(rs, ts, indexing="ij")
d2 = (Rg * cos(Tg) - x[0])**2 + (Rg * sin(Tg) - x[1])**2


def Ex(g, t):
    return np.sum(wr[:, None] * Rg * exp(-d2 / (2 * t)) / (2 * pi * t) * g(Rg)) * 2 * pi / len(ts)


t, h = 0.4, 1e-4
close((Ex(f, t + h) - Ex(f, t - h)) / (2 * h), Ex(Lf, t), 1e-4, "generator")

# 反例 n=1: E|x+W_t| > |x|
z, wz = gl(-10, 10, 1000)
dens = exp(-z**2 / 2) / sqrt(2 * pi)
assert np.sum(wz * np.abs(0.7 + z) * dens) > 0.7 + 0.1
# B2: E R^2 = r^2 + n t（n=2）
rr, wrr = gl(0, 12, 800)
Rg2, Tg2 = np.meshgrid(rr, ts, indexing="ij")
d2b = (Rg2 * cos(Tg2) - x[0])**2 + (Rg2 * sin(Tg2) - x[1])**2
close(np.sum(wrr[:, None] * Rg2 * exp(-d2b / 1.4) / (1.4 * pi) * Rg2**2) * 2 * pi / len(ts), x @ x + 2 * 0.7, 1e-6, "B2")

# 動径の前進方程式（レイリー分布）と、平面の密度にそのまま使うと成り立たないこと
q_ = lambda t, r: r / t * exp(-r**2 / (2 * t))
p_ = lambda t, r: exp(-r**2 / (2 * t)) / (2 * pi * t)
t, r, h = 0.8, 1.1, 1e-4


def resid(u):
    ut = (u(t + h, r) - u(t - h, r)) / (2 * h)
    flux = lambda s: u(t, s) / (2 * s)
    return ut - (-(flux(r + h) - flux(r - h)) / (2 * h) + 0.5 * (u(t, r + h) - 2 * u(t, r) + u(t, r - h)) / h**2)


close(resid(q_), 0, 1e-6, "forward q")
assert abs(resid(p_)) > 1e-3
close((q_(t + h, r) - q_(t - h, r)) / (2 * h), q_(t, r) * (r**2 - 2 * t) / (2 * t**2), 1e-6, "dq/dt")

# x != 0 の R_t の密度は角度の積分。E g(|x+W_t|) と一致し、距離だけの密度の式とは違う
tt = 0.4
rr, wrr = gl(0, 8, 400)
Rg3, Tg3 = np.meshgrid(rr, ts, indexing="ij")
qx = rr * np.sum(exp(-((Rg3 * cos(Tg3) - x[0])**2 + (Rg3 * sin(Tg3) - x[1])**2) / (2 * tt)) / (2 * pi * tt), axis=1) * 2 * pi / len(ts)
close(np.sum(wrr * qx), 1, 1e-8, "q total")
close(np.sum(wrr * qx * rr**2), x @ x + 2 * tt, 1e-8, "q second moment")


# 演習D1: r_j=(j-1/2)h の流束形の差分。h=2/(2N+1) で r_{N+1}=1
def disk_err(N, h, f, exact):
    j = np.arange(1, N + 1)
    r = (j - 0.5) * h
    lo, up = (j - 1) * h / (r * h**2), j * h / (r * h**2)
    M = np.diag(lo + up) - np.diag(up[:-1], 1) - np.diag(lo[1:], -1)
    return np.max(np.abs(np.linalg.solve(M, f(r)) - exact(r)))


u_c = lambda r: cos(pi * r**2 / 2)
f_c = lambda r: 2 * pi * sin(pi * r**2 / 2) + pi**2 * r**2 * cos(pi * r**2 / 2)
x0c = np.array([0.3, 0.4])
close(-lap(lambda z: u_c(np.linalg.norm(z)), x0c), f_c(0.5), 1e-4, "D1 rhs")
Ns = [20, 40, 80, 160]
for N in Ns:
    close(disk_err(N, 2 / (2 * N + 1), lambda r: np.ones_like(r), lambda r: (1 - r**2) / 4), 0, 1e-10, "D1 quadratic")
for label, hh, want in [("aligned", lambda N: 2 / (2 * N + 1), 2), ("naive", lambda N: 1 / N, 1)]:
    errs = [disk_err(N, hh(N), f_c, u_c) for N in Ns]
    order = -np.polyfit(np.log(Ns), np.log(errs), 1)[0]
    close(order, want, 0.1, "D1 order " + label)

# C2: 反転
u = np.array([0.9, 0.5, -0.6])
ft = lambda v: v[0] / (v @ v)
close(lap(ft, u), -2 * u[0] / (u @ u)**2, 1e-5, "Kelvin 1")
close(lap(lambda v: ft(v) / np.linalg.norm(v), u), 0, 1e-5, "Kelvin 2")
e = grad(inv3, u)
close(e @ e.T, np.eye(3) * (u @ u)**-2, 1e-8, "inversion metric")

print("check_ch04: OK")

# 回転の公式: 直交でない右手系（斜交座標 + z）では合わない
sk3 = lambda q: np.array([q[0] + q[1] * cos(al), q[1] * sin(al), q[2]])
qq = np.array([0.4, 0.7, 0.1])


def comp_sk(p):
    e = grad(sk3, p)
    unit = e / np.linalg.norm(e, axis=1)[:, None]
    x = sk3(p)
    return unit @ np.array([0.0, x[0], 0.0])


D = grad(comp_sk, qq)  # D[k,j] = d_k F_j
close(D[0, 1] - D[1, 0], sin(al), 1e-5, "skew curl")
assert np.linalg.det(grad(sk3, qq)) > 0 and abs(sin(al) - 1) > 0.05
print("check_ch04 (curl counterexample): OK")
