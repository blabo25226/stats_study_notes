"""第5章の本文と解答の恒等式・数値・反例を確かめる。失敗すれば非0で終わる。

本文の式を写すだけにならないように、外積は全置換の反対称化（本文とは別の定義）、
外微分は有限差分、積分はガウス・ルジャンドル求積で計算する。乱数は使わない。
"""
import itertools
from math import factorial

import numpy as np
from numpy import cos, sin, exp, sqrt, pi

N_CHECK = 0


def close(a, b, tol=1e-6, msg=""):
    global N_CHECK
    N_CHECK += 1
    assert np.allclose(a, b, atol=tol, rtol=0), f"{msg}: {a} != {b}"


def sign(p):
    s = 1
    p = list(p)
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            if p[i] > p[j]:
                s = -s
    return s


def vecs(k, n, seed=0):
    return [np.sin(np.arange(1, n + 1) * (1.7 * q + 2.3 + seed) + q * q) for q in range(k)]


def gl(a, b, m=30):
    x, w = np.polynomial.legendre.leggauss(m)
    return 0.5 * (b - a) * x + 0.5 * (a + b), 0.5 * (b - a) * w


def cube(f, k, m=14):
    """[0,1]^k の積分（積の求積）。"""
    if k == 0:
        return f(np.zeros(0))
    x, w = gl(0, 1, m)
    return sum(np.prod([w[i] for i in idx]) * f(np.array([x[i] for i in idx]))
               for idx in itertools.product(range(m), repeat=k))


def partial(f, x, i, h=1e-5):
    e = np.zeros(len(x))
    e[i] = h
    return (np.asarray(f(x + e)) - np.asarray(f(x - e))) / (2 * h)


def jac(f, x, h=1e-5):
    return np.stack([partial(f, x, i, h) for i in range(len(x))], axis=-1)


# ---- 形式は {昇順の添字: 係数関数} で表す
def ev(form, x, vs):
    return sum(c(x) * (np.linalg.det(np.array([[v[i] for v in vs] for i in I])) if I else 1.0)
               for I, c in form.items())


def d_num(form, x, vs, h=1e-5):
    """外微分を、座標によらない公式 sum (-1)^q D_{v_q} w(残り)（定数の場）で有限差分計算する。"""
    total = 0.0
    for q, v in enumerate(vs):
        rest = vs[:q] + vs[q + 1:]
        total += (-1) ** q * (ev(form, x + h * v, rest) - ev(form, x - h * v, rest)) / (2 * h)
    return total


def pull(phi, form):
    """引き戻しを定義どおりに値で返す関数。"""
    def f(y, vs):
        J = jac(phi, y)
        return ev(form, phi(y), [J @ v for v in vs])
    return f


# ---- 外積：全置換の反対称化（シャッフル公式）と、添字をつなぐ定義の一致
def alt_wedge(a, k, b, l):
    def f(vs):
        return sum(sign(p) * a([vs[i] for i in p[:k]]) * b([vs[i] for i in p[k:]])
                   for p in itertools.permutations(range(k + l))) / (factorial(k) * factorial(l))
    return f


def const(n, k, seed):
    return {I: (lambda x, c=np.cos(seed + 1.3 * j + 0.2 * j * j): c)
            for j, I in enumerate(itertools.combinations(range(n), k))}


def concat_wedge(a, b):
    out = {}
    for I, ca in a.items():
        for J, cb in b.items():
            K = I + J
            if len(set(K)) < len(K):
                continue
            S = tuple(sorted(K))
            s = sign(K)
            prev = out.get(S, lambda x: 0.0)
            out[S] = lambda x, p=prev, s=s, ca=ca, cb=cb: p(x) + s * ca(x) * cb(x)
    return out


n = 5
for k, l in [(1, 1), (1, 2), (2, 2), (2, 3), (3, 1)]:
    a, b = const(n, k, 1), const(n, l, 4)
    vs = vecs(k + l, n)
    w1 = ev(concat_wedge(a, b), None, vs)
    w2 = alt_wedge(lambda u: ev(a, None, u), k, lambda u: ev(b, None, u), l)(vs)
    close(w1, w2, msg=f"wedge {k},{l}")
    close(ev(concat_wedge(b, a), None, vs), (-1) ** (k * l) * w1, msg="graded")
a, b, c = const(n, 1, 1), const(n, 2, 2), const(n, 2, 7)
vs = vecs(5, n)
close(ev(concat_wedge(concat_wedge(a, b), c), None, vs), ev(concat_wedge(a, concat_wedge(b, c)), None, vs), msg="assoc")
ones = [const(n, 1, s) for s in (2, 5, 9)]
vs = vecs(3, n)
close(ev(concat_wedge(concat_wedge(ones[0], ones[1]), ones[2]), None, vs),
      np.linalg.det([[ev(o, None, [v]) for v in vs] for o in ones]), msg="det formula")
al = {(0, 1): lambda x: 1.0, (2, 3): lambda x: 1.0}
close(ev(concat_wedge(al, al), None, list(np.eye(4))), 2.0, msg="alpha^alpha=2vol")


# ---- R^3 の対応
def alpha(F):
    return {(i,): (lambda x, i=i: F(x)[i]) for i in range(3)}


def beta(F):
    return {(1, 2): lambda x: F(x)[0], (0, 2): lambda x: -F(x)[1], (0, 1): lambda x: F(x)[2]}


A = np.array([0.3, -1.2, 0.7])
B = np.array([1.1, 0.4, -0.9])
u, v, w = vecs(3, 3)
close(ev(beta(lambda x: A), None, [u, v]), np.linalg.det(np.array([A, u, v])), msg="beta=det")
close(ev(concat_wedge(alpha(lambda x: A), alpha(lambda x: B)), None, [u, v]), ev(beta(lambda x: np.cross(A, B)), None, [u, v]))
close(ev(concat_wedge(alpha(lambda x: A), beta(lambda x: B)), None, [u, v, w]), A @ B * np.linalg.det(np.array([u, v, w])))

F = lambda x: np.array([sin(x[1] * x[2]), x[0] ** 2 * x[2], exp(x[0]) * cos(x[1])])
p = np.array([0.4, -0.3, 0.8])
J = jac(F, p)
rot = np.array([J[2, 1] - J[1, 2], J[0, 2] - J[2, 0], J[1, 0] - J[0, 1]])
close(d_num(alpha(F), p, [u, v]), np.dot(rot, np.cross(u, v)), msg="d alpha = beta rot")
close(d_num(beta(F), p, [u, v, w]), np.trace(J) * np.linalg.det(np.array([u, v, w])), msg="d beta = div")

# 平面の形（定理の (b)）：d(P dx1 + Q dx2) と d j_F
F2 = lambda x: np.array([sin(x[0] * x[1]) + x[0] ** 2, exp(x[0]) * cos(x[1])])
p2 = np.array([0.4, -0.3])
u2, v2 = vecs(2, 2)
J2 = jac(F2, p2)
vol2 = np.linalg.det(np.array([u2, v2]))
close(d_num({(0,): lambda x: F2(x)[0], (1,): lambda x: F2(x)[1]}, p2, [u2, v2]), (J2[1, 0] - J2[0, 1]) * vol2, msg="d 1-form = rot (R^2)")
close(d_num({(1,): lambda x: F2(x)[0], (0,): lambda x: -F2(x)[1]}, p2, [u2, v2]), np.trace(J2) * vol2, msg="d j_F = div (R^2)")

# 積の公式（次数1と1）
w1 = alpha(F)
G = lambda x: np.array([x[1], x[2] * x[0], sin(x[0])])
w2 = alpha(G)
prod = concat_wedge(w1, w2)
dw1 = lambda y, vs: d_num(w1, y, vs)
dw2 = lambda y, vs: d_num(w2, y, vs)
rhs = (alt_wedge(lambda q: dw1(p, q), 2, lambda q: ev(w2, p, q), 1)([u, v, w])
       - alt_wedge(lambda q: ev(w1, p, q), 1, lambda q: dw2(p, q), 2)([u, v, w]))
close(d_num(prod, p, [u, v, w]), rhs, 1e-6, "Leibniz")


# ---- 反例 (d^2)：混合偏導関数
def fc(x):
    r = x[0] ** 2 + x[1] ** 2
    return 0.0 if r == 0 else x[0] * x[1] * (x[0] ** 2 - x[1] ** 2) / r


h = 1e-3
d21 = (partial(fc, np.array([0.0, h]), 0, 1e-7) - partial(fc, np.array([0.0, -h]), 0, 1e-7)) / (2 * h)  # d2 d1 f
d12 = (partial(fc, np.array([h, 0.0]), 1, 1e-7) - partial(fc, np.array([-h, 0.0]), 1, 1e-7)) / (2 * h)  # d1 d2 f
close(d21, -1, 1e-4)
close(d12, 1, 1e-4)
close(d12 - d21, 2, 1e-4, "d(df)=2")

# ---- 引き戻しと d の交換（C^2 の写像 R^2 -> R^3）
phi = lambda y: np.array([y[0] * cos(y[1]), y[0] ** 2 + y[1], sin(y[0] * y[1])])
y0 = np.array([0.7, -0.4])
s, t = vecs(2, 2)
pf = pull(phi, alpha(F))
h = 1e-4
lhs = (pf(y0 + h * s, [t]) - pf(y0 - h * s, [t]) - pf(y0 + h * t, [s]) + pf(y0 - h * t, [s])) / (2 * h)
J = jac(phi, y0)
close(lhs, d_num(alpha(F), phi(y0), [J @ s, J @ t]), 1e-5, "d pull = pull d")

# ---- 極座標と演習A2
polar = lambda q: np.array([q[0] * cos(q[1]), q[0] * sin(q[1])])
q0 = np.array([1.3, 0.8])
e1, e2 = np.eye(2)
area = {(0, 1): lambda x: 1.0}
close(pull(polar, area)(q0, [e1, e2]), q0[0], msg="rho")
vort = {(0,): lambda x: -x[1] / (x @ x), (1,): lambda x: x[0] / (x @ x)}
close([pull(polar, vort)(q0, [e]) for e in (e1, e2)], [0, 1], msg="dtheta")
sq = lambda z: np.array([z[0] ** 2 - z[1] ** 2, 2 * z[0] * z[1]])
z = np.array([0.9, -0.6])
r2 = z @ z
close(pull(sq, area)(z, [e1, e2]), 4 * r2, 1e-5)
xdy = {(0,): lambda x: -x[1], (1,): lambda x: x[0]}
close([pull(sq, xdy)(z, [e]) for e in (e1, e2)], [-2 * r2 * z[1], 2 * r2 * z[0]], 1e-5)

# ---- 反例 (符号)：(0,1) で y、(2,3) で 5-y
x, wt = gl(0, 1)
close(np.sum(wt * 1.0) + np.sum(wt * -1.0), 0.0)

# ---- 流れの形式の引き戻し j_J
psi = lambda y: np.array([y[0] + 0.2 * y[1] ** 2, -y[1] + 0.1 * sin(y[0]), y[2] + 0.3 * y[0] * y[1]])
Jv = np.array([0.5, -1.0, 2.0])
jf = beta(lambda x: Jv)
D = jac(psi, p)
close(np.linalg.det(np.array([Jv, u, v])), ev(jf, None, [u, v]))
close(pull(psi, jf)(p, [u, v]), np.linalg.det(D) * np.linalg.det(np.array([np.linalg.solve(D, Jv), u, v])), 1e-6, "flux pull")


# ---- 箱のストークス（k=1..4、非多項式の係数）
def stokes(k):
    eta = {}
    for i in range(k):
        I = tuple(j for j in range(k) if j != i)
        eta[I] = lambda x, i=i: sin(x.sum() * (i + 1) * 0.6 + i) * exp(0.3 * x[i])
    basis = list(np.eye(k))
    lhs = cube(lambda x: d_num(eta, x, basis), k, 8)
    rhs = 0.0
    for i in range(k):
        for side in (0, 1):
            iota = lambda q, i=i, side=side: np.insert(q, i, side)
            tang = [b for j, b in enumerate(basis) if j != i]
            rhs += (-1) ** (i + 1 + side) * cube(lambda q: ev(eta, iota(q), tang), k - 1, 8)
    close(lhs, rhs, 1e-6, f"stokes k={k}")


for k in (1, 2, 3, 4):
    stokes(k)

# 写像で写した箱（系）：2次元の箱を R^3 へ
r = lambda q: np.array([q[0] + q[1] ** 2, sin(q[0] * q[1]), exp(q[0] - q[1])])
omega = alpha(F)
lhs = cube(lambda q: d_num(omega, r(q), [jac(r, q) @ e1, jac(r, q) @ e2]), 2, 16)
rhs = 0.0
for i in (0, 1):
    for side in (0, 1):
        c_ = lambda t, i=i, side=side: r(np.insert(np.array([t]), i, side))
        t, wt = gl(0, 1, 20)
        rhs += (-1) ** (i + 1 + side) * sum(wi * (F(c_(ti)) @ partial(lambda a: c_(a[0]), np.array([ti]), 0)) for ti, wi in zip(t, wt))
close(lhs, rhs, 1e-6, "kei param")

# 反例：r(Q) が原点を含むと左辺0、右辺2π
r = lambda q: 2 * q - 1
total = 0.0
for i in (0, 1):
    for side in (0, 1):
        t, wt = gl(0, 1, 60)
        for ti, wi in zip(t, wt):
            q = np.insert(np.array([ti]), i, side)
            total += (-1) ** (i + 1 + side) * wi * ev(vort, r(q), [2 * np.eye(2)[1 - i]])
close(total, 2 * pi, 1e-8)
close(d_num(vort, np.array([0.4, 0.3]), [e1, e2]), 0.0, 1e-6)

# 非コンパクト台の反例
t, wt = gl(0, 1, 60)  # x = t/(1-t) で [0, inf)
xx = t / (1 - t)
close(np.sum(wt / (1 - t) ** 2 / (1 + xx) ** 2), 1.0)


# ---- ポアンカレの補題：公式 (K w)_x(v..) = ∫ t^{k-1} w_{tx}(x, v..) dt で dKw = w
def K(form, k):
    t, wt = gl(0, 1, 30)

    def f(x, vs):
        return sum(wi * ti ** (k - 1) * ev(form, ti * x, [x] + vs) for ti, wi in zip(t, wt))
    return f


def d_of(f, x, vs, h=1e-5):
    return sum((-1) ** q * (f(x + h * v, vs[:q] + vs[q + 1:]) - f(x - h * v, vs[:q] + vs[q + 1:])) / (2 * h)
               for q, v in enumerate(vs))


def exact(pot, k, n=4):
    """pot の外微分を係数で（中心差分で）作る。閉形式になる。"""
    out = {}
    for I in itertools.combinations(range(n), k):
        out[I] = lambda x, I=I: d_num(pot, x, [np.eye(n)[i] for i in I], 1e-4)
    return out


x4 = np.array([0.5, -0.4, 0.3, 0.6])
pots = {1: {(): lambda x: sin(x[0] * x[1]) + exp(x[2] - x[3])},
        2: {(0,): lambda x: sin(x[1] * x[2]), (1,): lambda x: x[0] * x[3], (3,): lambda x: exp(x[0] * x[2])},
        3: {(0, 1): lambda x: sin(x[2] + x[3] ** 2), (1, 2): lambda x: x[0] ** 2 * x[3], (2, 3): lambda x: cos(x[0] * x[1])}}
for k in (1, 2, 3):
    om = exact(pots[k], k)
    vs = vecs(k, 4, 1)
    close(d_of(K(om, k), x4, vs, 1e-4), ev(om, x4, vs), 1e-4, f"poincare k={k}")

# 演習B2
omB2 = {(0, 1): lambda x: x[2], (1, 2): lambda x: -x[0], (2, 3): lambda x: 1.0}
eta = {(0,): lambda x: -x[1] * x[2] / 3, (1,): lambda x: 2 * x[0] * x[2] / 3,
       (2,): lambda x: -x[0] * x[1] / 3 - x[3] / 2, (3,): lambda x: x[2] / 2}
vs = vecs(2, 4)
close(d_num(eta, x4, vs), ev(omB2, x4, vs))
close(K(omB2, 2)(x4, [vs[0]]), ev(eta, x4, [vs[0]]))
close(d_num(omB2, x4, vecs(3, 4)), 0.0)


# ---- 流束（C1）：点 p のまわりの球面
def flux(center, rho, src):
    th, wth = gl(0, pi, 60)
    ph = np.linspace(0, 2 * pi, 121)[:-1]
    total = 0.0
    for a, wa in zip(th, wth):
        nrm = np.stack([sin(a) * cos(ph), sin(a) * sin(ph), cos(a) * np.ones_like(ph)], axis=1)
        d = center + rho * nrm - src
        E = d / np.linalg.norm(d, axis=1)[:, None] ** 3
        total += wa * np.sum(np.sum(E * nrm, axis=1)) * rho ** 2 * sin(a) * (2 * pi / len(ph))
    return total


P, Q = np.array([0.0, 0, 0]), np.array([1.0, 0.5, 0.2])
close(flux(P, 0.5, P), 4 * pi, 1e-8)
close(flux(P, 0.5, Q), 0.0, 1e-8)

# ---- 積分因子（本文の例、演習B1）
contact = lambda x: np.array([-x[1], 0.0, 1.0])
close(ev(concat_wedge(alpha(contact), beta(lambda x: np.array([0, 0, 1.0]))), p, list(np.eye(3))), 1.0)
close(d_num(alpha(contact), p, [u, v]), np.cross(u, v)[2])
Fb = lambda x: np.array([x[1] * x[2], 2 * x[2] * x[0], 3 * x[0] * x[1]])
q = np.array([0.6, 1.4, 0.9])
J = jac(Fb, q)
rot = np.array([J[2, 1] - J[1, 2], J[0, 2] - J[2, 0], J[1, 0] - J[0, 1]])
close(rot, [q[0], -2 * q[1], q[2]])
close(Fb(q) @ rot, 0.0)
close(q[1] * q[2] ** 2 * Fb(q), jac(lambda x: x[0] * x[1] ** 2 * x[2] ** 3, q))

# ---- ハミルトンの面積：摩擦のある振動子は det = exp(-γt/m)
m, k_, g, tt = 1.3, 2.0, 0.7, 1.9
M = np.array([[0, 1 / m], [-k_, -g / m]])
step = np.eye(2)
nstep = 2000
h = tt / nstep
S = np.eye(2) + h * M + (h * M) @ (h * M) / 2 + np.linalg.matrix_power(h * M, 3) / 6 + np.linalg.matrix_power(h * M, 4) / 24
step = np.linalg.matrix_power(S, nstep)
close(np.linalg.det(step), exp(-g * tt / m), 1e-9)

# ---- 演習 A1, A3, B3, C2
x3 = np.array([0.3, 0.7, -0.5])
a_ = lambda x: np.array([x[1], x[0], x[2]])
b_ = lambda x: x.copy()
close(ev(concat_wedge(alpha(a_), beta(b_)), x3, list(np.eye(3))), 2 * x3[0] * x3[1] + x3[2] ** 2)
close([d_num(alpha(a_), x3, [u, v]), d_num(beta(b_), x3, list(np.eye(3)))], [0, 3])
etaA3 = {(0,): lambda x: -x[1] ** 2, (1,): lambda x: x[0] * x[1]}
close(cube(lambda x: d_num(etaA3, x, [e1, e2]), 2), 1.5)
psiB = lambda y: np.array([y[0] * y[1], y[0] * (1 - y[1])])
yb = np.array([1.7, 0.3])
close(np.linalg.det(jac(psiB, yb)), -yb[0])
lam = 1.4
s_, ws = gl(0, 40, 200)
close(np.sum(ws * lam ** 2 * s_ * exp(-lam * s_)), 1.0)
# 密度の別の確かめ: P(S<=1) を元の変数の2重積分で
x, wx = gl(0, 1, 60)
direct = sum(wi * lam * exp(-lam * xi) * (1 - exp(-lam * (1 - xi))) for xi, wi in zip(x, wx))
s_, ws = gl(0, 1, 60)
close(direct, np.sum(ws * lam ** 2 * s_ * exp(-lam * s_)))
Phi = lambda z: z * sqrt(1 + 1 / (z @ z))
for z in (np.array([0.3, 0.4]), np.array([-1.2, 0.5])):
    close(np.linalg.det(jac(Phi, z)), 1.0)
pdq = {(0,): lambda x: x[1]}
th = np.linspace(0, 2 * pi, 401)[:-1]
for rho in (0.5, 2.0):
    tot = 0.0
    for a in th:
        z = rho * np.array([cos(a), sin(a)])
        dz = rho * np.array([-sin(a), cos(a)])
        tot += (pull(Phi, pdq)(z, [dz]) - ev(pdq, z, [dz])) * 2 * pi / len(th)
    close(tot, -pi, 1e-5)

print(f"check_ch05: {N_CHECK} checks passed")
