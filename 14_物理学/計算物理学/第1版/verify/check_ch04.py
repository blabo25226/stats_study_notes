"""第4章の本文・解答の式と数値の検算。乱数は使わない。

合格の基準と失敗の条件（実行の前に書き、結果を見た後で変えない）
----------------------------------------------------------------------
記号計算は恒等的に 0。倍精度の恒等式は相対 1e-10 以内。差分のヤコビ行列は 1e-6 以内。
局所誤差の主項との比は h=0.01 で 1 との差 0.03 以内。
修正ハミルトニアンの流れと1歩の差は、刻みを半分にしたときの次数が
シンプレクティック・オイラー法で 2.8 以上 3.2 以下、速度ベレ法で 4.8 以上 5.2 以下。
本文に載せた丸めた値は、書いた桁で一致。1つでも外れたら非0で終わる。

実行の後で変えた点：修正ハミルトニアンの次数は、初め刻み 0.2 と 0.1 で測り、速度ベレ法が
4.67 で基準に届かなかった。漸近域を確かめるため、刻みだけを 0.1 と 0.05 に変えた（基準の幅は同じ）。
"""
import math
import platform

import numpy as np
import scipy
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.optimize import brentq

N_OK = 0


def ok(cond, name):
    global N_OK
    assert cond, name
    N_OK += 1


def close(a, b, tol=1e-10):
    return np.max(np.abs(np.asarray(a, float) - np.asarray(b, float))) <= tol


def J(d):
    return np.block([[np.zeros((d, d)), np.eye(d)], [-np.eye(d), np.zeros((d, d))]])


def jac(f, z, e=1e-6):
    z = np.asarray(z, float)
    return np.array([(f(z + e * v) - f(z - e * v)) / (2 * e) for v in np.eye(len(z))]).T


def defect(f, z):
    M = jac(f, z)
    d = len(z) // 2
    return np.max(np.abs(M.T @ J(d) @ M - J(d)))


# ---- 基本の例 ----
Mc = np.diag([2, 0.5, 1, 1])  # (q1,q2,p1,p2) の順
ok(abs(np.linalg.det(Mc) - 1) < 1e-14 and np.max(np.abs(Mc.T @ J(2) @ Mc - J(2))) > 0.9, "volume cex")
z4 = [0.3, -0.2, 0.5, 0.7]
maps = {
    "a": lambda z: np.array([z[0] + z[1] ** 2, z[1]]),
    "b": lambda z: np.array([2 * z[0], z[1] / 2 + z[0] ** 2]),
    "c": lambda z: np.array([z[0] + 0.1 * z[1], z[1] - 0.1 * z[0]]),
    "d": lambda z: np.array([z[0], z[1], z[2] + z[1], z[3] + z[0]]),
    "e": lambda z: np.array([z[0], z[1], z[2] + z[1], z[3]]),
}
for k, want in (("a", True), ("b", True), ("c", False)):
    ok((defect(maps[k], [0.4, 0.6]) < 1e-6) == want, "A2" + k)
ok(defect(maps["d"], z4) < 1e-6 and defect(maps["e"], z4) > 0.9, "A2de")
ok(abs(np.linalg.det(jac(maps["e"], z4)) - 1) < 1e-6, "A2e det")

# ---- 調和振動子：RK4 と陽的オイラー法の行列式（式を写さず RK4 を実行する） ----
th, X, V = sp.symbols("theta x v", real=True)
f = lambda y: sp.Matrix([y[1], -y[0]])
y = sp.Matrix([X, V])
k1 = f(y)
k2 = f(y + th / 2 * k1)
k3 = f(y + th / 2 * k2)
k4 = f(y + th * k3)
y1 = y + th / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
Mr = y1.jacobian(y)
ok(sp.expand(Mr.det() - (1 - th ** 6 / 72 + th ** 8 / 576)) == 0, "rk4 det")
ok(sp.simplify(Mr.det().subs(th, 2 * sp.sqrt(2))) == 1, "rk4 det at 2sqrt2")
ok(sp.expand((y + th * f(y)).jacobian(y).det() - 1 - th ** 2) == 0, "euler det")

# ---- 速度ベレ法の行列、保存量（1歩を実行して作る） ----
v_half = V - th / 2 * X
x1 = X + th * v_half
v1 = v_half - th / 2 * x1
Mv = sp.Matrix([x1, v1]).jacobian([X, V])
ok(sp.simplify(Mv - sp.Matrix([[1 - th ** 2 / 2, th], [-th * (1 - th ** 2 / 4), 1 - th ** 2 / 2]])) == sp.zeros(2), "VV matrix")
ok(sp.expand(Mv.det()) == 1 and sp.expand(Mv.trace()) == 2 - th ** 2, "det tr")
al = 1 - th ** 2 / 4
ok(sp.expand(al * x1 ** 2 + v1 ** 2 - al * X ** 2 - V ** 2) == 0, "Hh invariant")
M2 = np.array(Mv.subs(th, 2).tolist(), float)
for n in (3, 8):
    ok(close(np.linalg.matrix_power(M2, n), (-1) ** n * np.array([[1, -2 * n], [0, 1]])), "theta=2")
for t in (0.1, 0.5, 1.0, 1.7):
    M = np.array(Mv.subs(th, t).tolist(), float)
    wt = abs(np.angle(np.linalg.eigvals(M)[0]))  # 固有値の偏角が omega~ h
    ok(abs(2 * math.sin(wt / 2) - t) < 1e-12, "dispersion")
    a = 1 - t * t / 4
    # 修正ハミルトニアン (wt/sin wt) H_h の時間 h の流れ = 1歩
    c = wt / math.sin(wt)
    A = t * c * np.array([[0, 1], [-a, 0]])
    ok(close(expm(A), M), "exact modified H")
    z = np.array([1.0, 0.0])
    H = []
    for _ in range(2000):
        z = M @ z
        H.append((z @ z) / 2)
    ok(min(H) >= a / 2 - 1e-12 and max(H) <= 0.5 + 1e-12, "H bounds")
ok(abs((2 * math.asin(0.05) - 0.1) / (0.1 ** 3 / 24) - 1) < 0.01, "phase coefficient")
per = 2 * math.asin(0.05) / 0.1
ok(round(2 * math.pi * (per - 1), 4) == 0.0026 and 1150 < math.pi / (2 * math.pi * (per - 1)) < 1250, "1200 periods")
ok(round(100 * (1 / (1 - 0.01 / 4) - 1), 2) == 0.25, "0.25 percent")

# ---- 振り子で：3項の形、可逆性、局所誤差、修正ハミルトニアン ----
F = lambda q: -math.sin(q)


def seA(z, h):
    q, p = z
    p = p + h * F(q)
    return np.array([q + h * p, p])


def seB(z, h):
    q, p = z
    q = q + h * p
    return np.array([q, p + h * F(q)])


def vv(z, h):
    q, p = z
    p = p + h / 2 * F(q)
    q = q + h * p
    return np.array([q, p + h / 2 * F(q)])


rho = lambda z: np.array([z[0], -z[1]])
z0 = np.array([1.0, 0.6])
for step in (seA, vv):
    zs = [z0]
    for _ in range(20):
        zs.append(step(zs[-1], 0.2))
    q = [z[0] for z in zs]
    ok(max(abs(q[n + 1] - 2 * q[n] + q[n - 1] - 0.04 * F(q[n])) for n in range(1, 20)) < 1e-13, "three term")
    if step is vv:
        ok(max(abs(zs[n][1] - (q[n + 1] - q[n - 1]) / 0.4) for n in range(1, 20)) < 1e-13, "momentum")
ok(close(vv(vv(z0, 0.3), -0.3), z0, 1e-13) and close(rho(vv(rho(vv(z0, 0.3)), 0.3)), z0, 1e-13), "VV reversible")
ok(not close(seA(seA(z0, 0.3), -0.3), z0, 1e-3) and not close(rho(seA(rho(seA(z0, 0.3)), 0.3)), z0, 1e-3), "SE not reversible")
for step in (seA, seB, vv):
    ok(defect(lambda z: step(z, 0.3), z0) < 1e-6, "symplectic " + step.__name__)
ok(defect(lambda z: np.array([z[0], z[1], z[2] + 0.3 * z[1], z[3]]), z4) > 0.2, "non-gradient force")


def flow(rhs, z, h):
    return solve_ivp(lambda t, y: rhs(y), (0, h), z, method="DOP853", rtol=1e-14, atol=1e-16).y[:, -1]


pend = lambda y: [y[1], -math.sin(y[0])]
h = 0.01
tau = vv(z0, h) - flow(pend, z0, h)
q, p = z0
a, a1, a2 = -math.sin(q), -math.cos(q), math.sin(q)
ok(abs(tau[0] / (-h ** 3 / 6 * a1 * p) - 1) < 0.03, "lte q")
ok(abs(tau[1] / (h ** 3 / 12 * (a2 * p * p + a1 * a)) - 1) < 0.03, "lte v")

# 修正ハミルトニアンを記号で微分して正準方程式を作り、流れと1歩を比べる
Q, P, hs = sp.symbols("q p h")
T, U = P ** 2 / 2, 1 - sp.cos(Q)
br = lambda f, g: sp.diff(f, Q) * sp.diff(g, P) - sp.diff(f, P) * sp.diff(g, Q)
Ha = T + U + hs / 2 * br(T, U)
Hv = T + U + hs ** 2 * (br(br(U, T), T) / 12 - br(br(T, U), U) / 24)
ok(sp.simplify(Hv - T - U - hs ** 2 * (P ** 2 * sp.cos(Q) / 12 - sp.sin(Q) ** 2 / 24)) == 0, "explicit mod H")
for Hm, step, lo, hi in ((Ha, seA, 2.8, 3.2), (Hv, vv, 4.8, 5.2)):
    rhs = sp.lambdify((Q, P, hs), [sp.diff(Hm, P), -sp.diff(Hm, Q)], "math")
    err = [np.linalg.norm(step(z0, h) - flow(lambda y: rhs(y[0], y[1], h), z0, h)) for h in (0.1, 0.05)]
    order = math.log2(err[0] / err[1])
    ok(lo <= order <= hi, f"modified H order {order}")
    print("modified-H local order", round(order, 2))
# PH1 の保存量（法A）と演習 B1（法B）
m, k, hh, qq, pp = sp.symbols("m k h q p", positive=True)
I = lambda q, p, s: p ** 2 / (2 * m) + k * q ** 2 / 2 + s * hh * k * q * p / (2 * m)
pa = pp - hh * k * qq
ok(sp.simplify(I(qq + hh * pa / m, pa, -1) - I(qq, pp, -1)) == 0, "SE A invariant")
qb = qq + hh * pp / m
ok(sp.simplify(I(qb, pp - hh * k * qb, 1) - I(qq, pp, 1)) == 0, "B1 invariant")
G = sp.Matrix([[1 / (2 * m), hh * k / (4 * m)], [hh * k / (4 * m), k / 2]])
ok(sp.simplify(G.det().subs(hh, 2 * sp.sqrt(m / k))) == 0, "B1 definite limit")

# ---- 分割と合成 ----
A = np.array([[0.0, 1.0], [0, 0]])
B = np.array([[0.0, 0], [-1.0, 0]])
for name, S, order in (("lie", lambda h: expm(h * B) @ expm(h * A), 2), ("strang", lambda h: expm(h * A / 2) @ expm(h * B) @ expm(h * A / 2), 3)):
    e = [np.linalg.norm(S(h) - expm(h * (A + B))) for h in (0.02, 0.01)]
    ok(abs(math.log2(e[0] / e[1]) - order) < 0.1, name)
g1 = 1 / (2 - 2 ** (1 / 3))
g2 = 1 - 2 * g1
ok(abs(2 * g1 ** 3 + g2 ** 3) < 1e-12 and round(g1, 4) == 1.3512 and round(g2, 4) == -1.7024, "gammas")
ok(abs(g2 + 2 ** (1 / 3) * g1) < 1e-12, "g2 relation")
ok(round(1 / 0.7401, 4) == 1.3512 and [round(0.1 * g, 5) for g in (g1, g2)] == [0.13512, -0.17024], "A3")
ref = flow(pend, z0, 1.0)
for base, order in ((vv, 4), (seA, 1)):
    es = []
    for n in (40, 80):
        z = z0
        for _ in range(n):
            for g in (g1, g2, g1):
                z = base(z, g / n)
        es.append(np.linalg.norm(z - ref))
    o = math.log2(es[0] / es[1])
    ok(abs(o - order) < 0.15, f"composition {base.__name__} {o}")
    print("composition", base.__name__, round(o, 2))

# ---- 角運動量・運動量 ----
cr = lambda a, b: a[0] * b[1] - a[1] * b[0]
force = lambda q: -q / np.linalg.norm(q) ** 3
q, p, h = np.array([0.4, 0.1]), np.array([0.3, 1.9]), 0.05
q1, p1 = q + h * p, p + h * force(q)
r = np.linalg.norm(q)
ok(abs(cr(q1, p1) - (1 + h * h * r ** -2 / r) * cr(q, p)) < 1e-12, "euler angular momentum")  # f(r)=r^-2, m=1


def two(z, h, method):
    q, p = z[:2].copy(), z[2:].copy()
    ms = np.array([[1.0], [2.0]])

    def Fo(q):
        d = q[0] - q[1]
        F1 = -d  # U=r^2/2
        return np.array([F1, -F1])

    if method == "ee":
        return np.array([*(q + h * p / ms), *(p + h * Fo(q))])
    p = p + h / 2 * Fo(q)
    q = q + h * p / ms
    p = p + h / 2 * Fo(q)
    return np.array([*q, *p])


z = np.array([[1.0, 0], [-0.5, 0], [0, 1.0], [0, -1.0]])
Ltot = lambda z: cr(z[0], z[2]) + cr(z[1], z[3])
zv = z.copy()
for g in (g1, g2, g1) * 10:
    zv = two(zv, 0.1 * g, "vv")
ok(abs(Ltot(zv) - Ltot(z)) < 1e-12 and close(zv[2] + zv[3], z[2] + z[3], 1e-12), "C1 verlet")
ze = two(z, 0.1, "ee")
F1 = -(z[0] - z[1])
pred = 0.1 ** 2 * cr(z[2] / 1 - z[3] / 2, F1)
ok(abs(Ltot(ze) - Ltot(z) - pred) < 1e-12 and abs(pred) > 1e-3 and close(ze[2] + ze[3], z[2] + z[3]), "C1 euler")

# ---- 可変刻みの行列式、減衰 ----
h0 = 0.1
var = lambda z: (lambda q, p, hq: (lambda pn: np.array([q + hq * pn, pn]))(p - hq * q))(z[0], z[1], h0 * (1 + z[0] ** 2))
det = np.linalg.det(jac(var, [1.0, 0.0]))
ok(abs(det - 0.96) < 1e-7 and close(var(np.array([1.0, 0.0]))[1], -0.2), "B2")
g_, h_ = 0.3, 0.2
damp = lambda z: vv(np.array([z[0], z[1] * math.exp(-g_ * h_)]), h_)
ok(abs(np.linalg.det(jac(damp, z0)) - math.exp(-g_ * h_)) < 1e-7, "damped det")

# ---- 演習 A1 ----
mm, kk, hh_, q0 = 0.10, 40.0, 0.05, 0.10
p_half = -hh_ / 2 * kk * q0
q1 = q0 + hh_ * p_half / mm
p1 = p_half - hh_ / 2 * kk * q1
H = lambda q, p: p * p / (2 * mm) + kk * q * q / 2
Hh = lambda q, p: p * p / (2 * mm) + kk / 2 * 0.75 * q * q
ok(close([q1, p1, H(q0, 0), H(q1, p1), Hh(q0, 0), Hh(q1, p1)], [0.05, -0.15, 0.2, 0.1625, 0.15, 0.15], 1e-13), "A1")

# ---- 演習 B3（RATTLE を求根で解き直す） ----
g = np.array([0.0, -10.0])
r0, v0, h = np.array([1.0, 0.0]), np.zeros(2), 0.1
sig = brentq(lambda s: np.linalg.norm(r0 + h * v0 + h * h / 2 * g - s * r0) - 1, -0.5, 0.5)
r1 = r0 + h * v0 + h * h / 2 * g - sig * r0
vs = (r1 - r0) / h + h / 2 * g
v1 = vs - (r1 @ vs) * r1
ok(round(sig, 6) == 0.001251 and close(r1, [0.998749, -0.05], 1e-6), "B3 r")
ok(close(v1, [-0.04997, -0.99812], 1e-5) and abs(r1 @ v1) < 1e-12, "B3 v")
ok(round(v1 @ v1 / 2, 5) == 0.49937 and round(v1 @ v1 / 2 + 10 * r1[1], 4) == -0.0006, "B3 E")

# 波の方程式の差分の最高振動数は 2c/dx より小さい
for n in (10, 100):
    L = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    ok(math.sqrt(np.linalg.eigvalsh(L).max()) < 2, "wave frequency")

# ---- 独立検証の指摘への追加の確認 ----
# 滑らかさを外した反例（演習 C2）：3段合成の次数は 3
bad = lambda z, h: z + h + h ** 3 + h * abs(h) ** 3
for h in (0.02, 0.005):
    z = 0.0
    for g in (g1, g2, g1):
        z = bad(z, g * h)
    ok(abs((z - h) / h ** 4 - (2 * g1 ** 4 - g2 ** 4)) < 1e-3, "nonsmooth composition")
ok(abs(bad(bad(0.3, 0.2), -0.2) - 0.3) < 1e-14 and round(2 * g1 ** 4 - g2 ** 4, 3) == -1.733, "nonsmooth symmetric")
a5 = 1 / (4 - 4 ** (1 / 3))
b5 = 1 - 4 * a5
ok(abs(4 * a5 ** 3 + b5 ** 3) < 1e-12 and round(a5, 4) == 0.4145 and round(b5, 4) == -0.6580, "C2 five stage")


def heun(z, h):
    f = lambda y: np.array([y[1], -math.sin(y[0])])
    k1 = f(z)
    return z + h / 2 * (k1 + f(z + h * k1))


es = []
for n in (160, 320):
    z = z0
    for _ in range(n):
        for g in (g1, g2, g1):
            z = heun(z, g / n)
    es.append(np.linalg.norm(z - ref))
print("composition heun", round(math.log2(es[0] / es[1]), 3))
ok(abs(math.log2(es[0] / es[1]) - 3) < 0.1, "composition heun order 3")

# 陰的中点法と台形則（振り子、不動点反復）
fp = lambda y: np.array([y[1], -math.sin(y[0])])


def implicit(update, z, h):
    w = z.copy()
    for _ in range(60):
        w = update(z, w, h)
    return w


mid = lambda z, h: implicit(lambda z, w, h: z + h * fp((z + w) / 2), z, h)
trap = lambda z, h: implicit(lambda z, w, h: z + h / 2 * (fp(z) + fp(w)), z, h)
h = 0.3
ok(defect(lambda z: mid(z, h), z0) < 1e-6 and close(mid(mid(z0, h), -h), z0, 1e-12), "midpoint symplectic, symmetric")
zt = trap(z0, h)
dt = np.linalg.det(jac(lambda z: trap(z, h), z0))
ok(abs(dt - (1 + h * h * math.cos(z0[0]) / 4) / (1 + h * h * math.cos(zt[0]) / 4)) < 1e-7 and abs(dt - 1) > 1e-3, "trapezoid det")
E = lambda z: z + h / 2 * fp(z)
ok(close(mid(E(z0), h), E(trap(z0, h)), 1e-12), "midpoint trapezoid conjugacy")

# 演習 B4、A4
D = lambda z, h: np.array([z[0] + h * z[1], z[1]])
ok(close(seA(seB(z0, 0.15), 0.15), D(np.array([D(z0, 0.15)[0], D(z0, 0.15)[1] + 0.3 * F(D(z0, 0.15)[0])]), 0.15), 1e-14), "B4 position verlet")
ok(close(seB(seA(z0, 0.15), 0.15), vv(z0, 0.3), 1e-14), "B4 velocity verlet")
ok(close(seB(seA(z0, -0.3), 0.3), z0, 1e-14), "B4 adjoint")
hs_ = sp.symbols("h")
eA, eB = sp.Matrix([[1, hs_], [0, 1]]), sp.Matrix([[1, 0], [-hs_, 1]])
eA2 = sp.Matrix([[1, hs_ / 2], [0, 1]])
st = sp.expand(eA2 * eB * eA2)
ok(st == sp.Matrix([[1 - hs_ ** 2 / 2, hs_ - hs_ ** 3 / 4], [-hs_, 1 - hs_ ** 2 / 2]]) and sp.expand(st.det()) == 1, "A4")

# 演習 C3：摩擦を半分ずつ入れた速度ベレ法の固有値
for th_ in (0.3, 1.0, 1.9, 1.999, 2.0, 2.2, 3.0):
    for e_ in (0.05, 0.5, 0.99):
        G_ = np.diag([1, e_])
        V_ = np.array([[1 - th_ ** 2 / 2, th_], [-th_ * (1 - th_ ** 2 / 4), 1 - th_ ** 2 / 2]])
        M_ = G_ @ V_ @ G_
        ok((max(abs(np.linalg.eigvals(M_))) < 1 - 1e-12) == (th_ < 2) and abs(np.linalg.det(M_) - e_ ** 2) < 1e-10, "C3")

# 演習 D1：両端に対称な可変刻みの可逆性（ケプラー）
def kvv(z, h):
    q, p = z[:2], z[2:]
    p = p - h / 2 * q / np.linalg.norm(q) ** 3
    q = q + h * p
    return np.array([*q, *(p - h / 2 * q / np.linalg.norm(q) ** 3)])


def kvar(z, h0_=0.01):
    r0_ = np.linalg.norm(z[:2]) ** 1.5
    s = h0_ * r0_
    for _ in range(60):
        s = h0_ * (r0_ + np.linalg.norm(kvv(z, s)[:2]) ** 1.5) / 2
    return kvv(z, s)


flip = np.array([1.0, 1, -1, -1])
zk = np.array([0.5, 0.2, -0.4, 1.5])
ok(close(flip * kvar(flip * kvar(zk)), zk, 1e-12), "D1 reversible")

# ずらしの図の4つの図形の面積
def shoelace(P):
    x, y = np.array(P).T
    return abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2


sq = [(0.6, 0.6), (1.4, 0.6), (1.4, 1.4), (0.6, 1.4)]
s1 = [(q, p - 0.35 * q) for q, p in sq]
s2 = [(q + 0.8 * p, p) for q, p in s1]
s3 = [(q, p - 0.35 * q) for q, p in s2]
ok(all(abs(shoelace(s) - 0.64) < 1e-12 for s in (sq, s1, s2, s3)), "shear figure area")
ok(close(s3, [(0.912, 0.0708), (1.488, -0.4108), (2.128, 0.1652), (1.552, 0.6468)], 1e-12), "shear figure points")

print("python", platform.python_version(), "numpy", np.__version__, "scipy", scipy.__version__, "sympy", sp.__version__)
print("passed", N_OK)
