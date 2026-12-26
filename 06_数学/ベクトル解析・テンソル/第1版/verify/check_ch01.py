"""第1章の本文と解答の値、恒等式、反例を確かめる。失敗すれば非0で終わる。

式を写すだけにならないように、総当たり（置換の符号から作ったイプシロン）、
有限差分、円周の上の数値積分、記号計算を組み合わせる。乱数の点は固定のシードで作る
（合否は丸め誤差と打ち切り誤差の範囲で決まり、乱数の実験ではない）。
"""
import itertools

import numpy as np
import sympy as sp

rng = np.random.default_rng(1)


def close(a, b, tol=1e-6, msg=""):
    assert np.allclose(a, b, atol=tol, rtol=0), f"{msg}: {a} != {b}"


# ---------- イプシロン：置換の転倒数から作る ----------
def sign(p):
    if len(set(p)) < 3:
        return 0
    return (-1) ** sum(p[i] > p[j] for i in range(3) for j in range(i + 1, 3))


eps = np.array([[[sign((i, j, k)) for k in range(3)] for j in range(3)] for i in range(3)], float)
d = np.eye(3)
for i, j, k in itertools.product(range(3), repeat=3):
    close(eps[i, j, k], np.linalg.det(np.column_stack([d[i], d[j], d[k]])), msg="det def")
for i, j, k, l, m, q in itertools.product(range(3), repeat=6):
    M = [[d[a, b] for b in (l, m, q)] for a in (i, j, k)]
    close(eps[i, j, k] * eps[l, m, q], np.linalg.det(M), msg="eps det")
for j, k, l, m in itertools.product(range(3), repeat=4):
    s = sum(eps[i, j, k] * eps[i, l, m] for i in range(3))
    assert s == d[j, l] * d[k, m] - d[j, m] * d[k, l]
    assert sum(eps[i, j, k] * eps[l, i, m] for i in range(3)) == -s
close(np.einsum("ijk,ijm->km", eps, eps), 2 * d)
close(np.einsum("ijk,ijk->", eps, eps), 6)
close(np.einsum("ijk,ljk->il", eps, eps), 2 * d)

# ---------- 行列式のイプシロン表示、外積の公式 ----------
for _ in range(50):
    A = rng.integers(-4, 5, (3, 3)).astype(float)
    close(np.einsum("ijk,il,jm,kq->lmq", eps, A, A, A), np.linalg.det(A) * eps, tol=1e-8)
    a, b, c, e = rng.integers(-5, 6, (4, 3)).astype(float)
    close(np.cross(a, b), np.einsum("ijk,j,k->i", eps, a, b))
    det = lambda x, y, z: np.linalg.det(np.column_stack([x, y, z]))
    close(a @ np.cross(b, c), det(a, b, c))
    close(np.cross(a, np.cross(b, c)), (a @ c) * b - (a @ b) * c)
    close(np.cross(a, b) @ np.cross(c, e), (a @ c) * (b @ e) - (a @ e) * (b @ c))
    close(np.cross(a, np.cross(b, c)) + np.cross(b, np.cross(c, a)) + np.cross(c, np.cross(a, b)), 0)
    close(np.cross(np.cross(a, b), np.cross(c, e)), det(a, b, e) * c - det(a, b, c) * e)
    W = A - A.T
    om = -0.5 * np.einsum("ijk,jk->i", eps, W)
    close(W, -np.einsum("ijk,k->ij", eps, om))
    close(W @ a, np.cross(om, a))
a, b = np.array([1.0, 2, 0]), np.array([0.0, 1, 1])
close(np.cross(a, b), [2, -1, 1])
close(np.sum(np.cross(a, b) ** 2), 6)
e1, e2 = d[0], d[1]
close(np.cross(np.cross(e1, e1), e2), 0)
close(np.cross(e1, np.cross(e1, e2)), -e2)


# ---------- 有限差分 ----------
def jac(F, x, h=1e-5):
    """DF[i,j] = d_j F_i（中心差分）。"""
    n = len(x)
    return np.array([(np.atleast_1d(F(x + h * np.eye(n)[j])) - np.atleast_1d(F(x - h * np.eye(n)[j]))) / (2 * h)
                     for j in range(n)]).T


def curl_of(DF):
    return np.einsum("ijk,kj->i", eps, DF)


# 3つの風（表の値）
winds = [(lambda p: np.array([p[0], p[1]]), 2, 0),
         (lambda p: np.array([-p[1], p[0]]), 0, 2),
         (lambda p: np.array([p[1], 0.0]), 0, -1)]
for F, dv, rt in winds:
    for x in rng.uniform(-2, 2, (5, 2)):
        J = jac(F, x)
        close(np.trace(J), dv)
        close(J[1, 0] - J[0, 1], rt)


# 定理（羽根車）：円周の上の台形則
def omega_phi(F, x, r, n=2000):
    th = np.arange(n) * 2 * np.pi / n
    nu = np.stack([np.cos(th), np.sin(th)])
    tau = np.stack([-np.sin(th), np.cos(th)])
    v = F(x[:, None] + r * nu)
    om = np.mean(np.sum(v * tau, 0)) * 2 * np.pi / (2 * np.pi * r)
    ph = np.mean(np.sum(v * nu, 0)) * 2 * np.pi * r / (np.pi * r ** 2)
    return om, ph


G = lambda p: np.stack([np.sin(p[0] * p[1]) + p[1] ** 2, np.exp(p[0]) * np.cos(p[1])])
x0 = np.array([0.4, -0.7])
J = jac(G, x0)
errs = []
for r in (0.1, 0.05, 0.025):
    om, ph = omega_phi(G, x0, r)
    errs.append([abs(om - 0.5 * (J[1, 0] - J[0, 1])), abs(ph - np.trace(J))])
errs = np.array(errs)
assert np.all(errs[-1] < 2e-3) and np.all(errs[1] < 0.5 * errs[0]) and np.all(errs[2] < 0.5 * errs[1])

vortex = lambda p: np.stack([-p[1], p[0]]) / (p[0] ** 2 + p[1] ** 2)
for r in (0.5, 0.1):
    close(omega_phi(vortex, np.array([0.0, 0.0]), r)[0], 1 / r ** 2, tol=1e-8)
    close(omega_phi(vortex, np.array([1.0, 0.0]), r)[0], 0, tol=1e-10)
for dd in (1.0, 2.5):
    close(jac(vortex, np.array([dd, 0.0])), [[0, -1 / dd ** 2], [-1 / dd ** 2, 0]])
    for s in (0.6, 0.2, 0.01):
        tips = [((dd + s, 0), (0, 1)), ((dd, s), (-1, 0)), ((dd - s, 0), (0, -1)), ((dd, -s), (1, 0))]
        val = np.mean([vortex(np.array(p, float)) @ np.array(t, float) for p, t in tips]) / s
        close(val, -s ** 2 / (dd ** 4 - s ** 4), tol=1e-10)

# det(I + tDF) の展開
for _ in range(10):
    A = rng.integers(-3, 4, (2, 2)).astype(float)
    t = 0.37
    close(np.linalg.det(np.eye(2) + t * A), 1 + t * np.trace(A) + t * t * np.linalg.det(A))
    B = rng.integers(-3, 4, (3, 3)).astype(float)
    close((np.linalg.det(np.eye(3) + 1e-6 * B) - 1) / 1e-6, np.trace(B), tol=1e-3)

# ---------- 微分の公式：記号計算 ----------
X = sp.symbols("x1 x2 x3", real=True)
x1, x2, x3 = X
grad = lambda f: sp.Matrix([sp.diff(f, v) for v in X])
div = lambda F: sum(sp.diff(F[i], X[i]) for i in range(3))
rot = lambda F: sp.Matrix([sp.diff(F[2], x2) - sp.diff(F[1], x3),
                           sp.diff(F[0], x3) - sp.diff(F[2], x1),
                           sp.diff(F[1], x1) - sp.diff(F[0], x2)])
lap = lambda F: F.applyfunc(lambda f: div(grad(f)))
adv = lambda F, H: sp.Matrix([sum(F[j] * sp.diff(H[i], X[j]) for j in range(3)) for i in range(3)])
zero = lambda M: all(sp.simplify(v) == 0 for v in (M if isinstance(M, sp.MatrixBase) else [M]))

f = sp.sin(x1 * x2) + x3 ** 2 * x1
g = sp.exp(x2 - x3) + x1 ** 2
F = sp.Matrix([x2 ** 2 * x3, sp.sin(x1 + x3), x1 * x2 * x3])
H = sp.Matrix([sp.cos(x2), x3 * x1 ** 2, sp.exp(x1) + x2])
assert zero(grad(f * g) - f * grad(g) - g * grad(f))
assert zero(div(f * F) - grad(f).dot(F) - f * div(F))
assert zero(rot(f * F) - grad(f).cross(F) - f * rot(F))
assert zero(div(F.cross(H)) - H.dot(rot(F)) + F.dot(rot(H)))
assert zero(rot(F.cross(H)) - (F * div(H) - H * div(F) + adv(H, F) - adv(F, H)))
assert zero(grad(F.dot(H)) - (adv(F, H) + adv(H, F) + F.cross(rot(H)) + H.cross(rot(F))))
assert zero(rot(grad(f)))
assert zero(div(rot(F)))
assert zero(rot(rot(F)) - grad(div(F)) + lap(F))

F = sp.Matrix([x2 ** 2, x3 ** 2, x1 ** 2])
assert rot(F) == sp.Matrix([-2 * x3, -2 * x1, -2 * x2])
assert rot(rot(F)) == sp.Matrix([-2, -2, -2]) and div(F) == 0 and lap(F) == sp.Matrix([2, 2, 2])
# 演習A1
F = sp.Matrix([x1 * x2, x2 * x3, x3 * x1])
assert div(F) == x1 + x2 + x3
assert rot(F) == sp.Matrix([-x2, -x3, -x1])
assert rot(rot(F)) == sp.Matrix([1, 1, 1]) and div(rot(F)) == 0 and lap(F) == sp.zeros(3, 1)

# 動径の場（例題と演習B1）
r = sp.sqrt(x1 ** 2 + x2 ** 2 + x3 ** 2)
xv = sp.Matrix(X)
pt = {x1: sp.Rational(3, 7), x2: sp.Rational(-5, 4), x3: sp.Rational(2, 3)}
for s in (-3, -1, 0, sp.Rational(1, 2), 2, sp.Rational(-7, 3)):
    e1_ = div(r ** s * xv) - (3 + s) * r ** s
    e2_ = div(grad(r ** s)) - s * (s + 1) * r ** (s - 2)
    for ex in [e1_, e2_, *rot(r ** s * xv)]:
        assert abs(sp.N(ex.subs(pt), 30)) < 1e-20

# ---------- 反例 f = xy(x^2-y^2)/(x^2+y^2)：有限差分 ----------
def fm(p):
    a, b = p[0], p[1]
    q = a * a + b * b
    return 0.0 if q == 0 else a * b * (a * a - b * b) / q


h, k = 1e-3, 1e-7
d1 = lambda p: (fm(p + k * d[0]) - fm(p - k * d[0])) / (2 * k)
d2 = lambda p: (fm(p + k * d[1]) - fm(p - k * d[1])) / (2 * k)
o = np.zeros(3)
d21 = (d1(o + h * d[1]) - d1(o - h * d[1])) / (2 * h)  # d_2 d_1 f
d12 = (d2(o + h * d[0]) - d2(o - h * d[0])) / (2 * h)  # d_1 d_2 f
close([d21, d12], [-1, 1], tol=1e-4, msg="mixed")
close((d1(o + h * d[0]) - d1(o - h * d[0])) / (2 * h), 0, tol=1e-6)
close((d2(o + h * d[1]) - d2(o - h * d[1])) / (2 * h), 0, tol=1e-6)
for rr in (1e-2, 1e-4):
    for th in np.linspace(0, 2 * np.pi, 17):
        p = rr * np.array([np.cos(th), np.sin(th), 0])
        assert max(abs(d1(p)), abs(d2(p))) <= 3 * rr
# (0,f,0) の回転の回転の第1成分は d_2 d_1 f、右辺は d_1 d_2 f - Δ0
assert d21 < 0 < d12

# ---------- 直交変換と、直交でない線形変換 ----------
def Fs(p):
    return np.array([p[1] * p[2] + p[0] ** 2, np.sin(p[0]) + p[2], p[0] * p[1] ** 2])


fs = lambda p: np.sin(p[0]) * p[1] + p[2] ** 2 * p[0]
Qr, _ = np.linalg.qr(rng.normal(size=(3, 3)))
cvec = np.array([0.3, -1.0, 0.5])
for Q in (Qr, Qr @ np.diag([-1.0, 1, 1])):
    x = np.array([0.2, 0.5, -0.4])
    y = Q @ x + cvec
    Ft = lambda yy, Q=Q: Q @ Fs(Q.T @ (yy - cvec))
    ft = lambda yy, Q=Q: fs(Q.T @ (yy - cvec))
    J, Jt = jac(Fs, x), jac(Ft, y)
    close(jac(ft, y)[0], Q @ jac(fs, x)[0], tol=1e-6)
    close(np.trace(Jt), np.trace(J), tol=1e-6)
    close(curl_of(Jt), np.linalg.det(Q) * Q @ curl_of(J), tol=1e-6)
    hh = 1e-4
    lp = lambda fun, z: sum((fun(z + hh * d[i]) - 2 * fun(z) + fun(z - hh * d[i])) / hh ** 2 for i in range(3))
    close(lp(ft, y), lp(fs, x), tol=1e-5)

refl = np.diag([-1.0, 1, 1])
rigid = lambda p: np.array([-p[1], p[0], 0.0])
Jt = jac(lambda y: refl @ rigid(refl.T @ y), np.array([0.3, 0.2, 0.1]))
close(curl_of(Jt), [0, 0, -2])

Am = np.diag([2.0, 1, 1])
Ai = np.linalg.inv(Am)
y = np.array([0.7, -0.2, 0.9])
close(jac(lambda z: (Ai @ z)[0], y)[0], [0.5, 0, 0])
Jt = jac(lambda z: Am @ rigid(Ai @ z), y)
close(curl_of(Jt)[2], 2.5)
close((np.linalg.det(Am) * Am @ curl_of(jac(rigid, Ai @ y)))[2], 4)
close(np.trace(jac(lambda z: Am @ Fs(Ai @ z), y)), np.trace(jac(Fs, Ai @ y)))

# ---------- 行列の式、A4、B2 ----------
for n in (2, 3, 4):
    M = rng.integers(-3, 4, (n, n)).astype(float)
    x = rng.uniform(-1, 1, n)
    q = lambda z, M=M: z @ M @ z
    close(jac(q, x)[0], (M + M.T) @ x)
    hh = 1e-4
    close(sum((q(x + hh * e) - 2 * q(x) + q(x - hh * e)) / hh ** 2 for e in np.eye(n)), 2 * np.trace(M), tol=1e-5)
    close(np.trace(jac(lambda z, M=M: M @ z, x)), np.trace(M))
N = np.array([[0.0, 1], [0, 0]])
x = np.array([0.3, 0.8])
close(jac(lambda z: z @ N @ z, x)[0], [x[1], x[0]])
M = np.array([[1.0, 3, 0], [-1, 2, 0], [0, 0, 3]])
E, W = (M + M.T) / 2, (M - M.T) / 2
close(2 * d + (E - 2 * d) + W, M)
close(np.trace(E - 2 * d), 0)
close(E - 2 * d, [[-1, 1, 0], [1, 0, 0], [0, 0, 1]])
om = -0.5 * np.einsum("ijk,jk->i", eps, W)
close(om, [0, 0, -2])
close(curl_of(jac(lambda z: M @ z, np.zeros(3))), [0, 0, -4])
for _ in range(5):
    c, x = rng.uniform(-2, 2, (2, 3))
    u = lambda z: np.cross(c, z)
    J = jac(u, x)
    close(np.trace(J), 0)
    close(curl_of(J), 2 * c)
    close(J @ u(x), -jac(lambda z: 0.5 * u(z) @ u(z), x)[0])

# ---------- 確率流 ----------
a11 = sp.Function("a11")(x1, x2)
a12 = sp.Function("a12")(x1, x2)
a22 = sp.Function("a22")(x1, x2)
b1, b2 = sp.Function("b1")(x1, x2), sp.Function("b2")(x1, x2)
p = sp.Function("p")(x1, x2)
a = sp.Matrix([[a11, a12], [a12, a22]])
b = [b1, b2]


def flux(b, a, p):
    return [b[i] * p - sum(sp.diff(a[i, j] * p, X[j]) for j in range(2)) / 2 for i in range(2)]


def expanded(b, a, p):
    return (sum(sp.diff(b[i], X[i]) * p + b[i] * sp.diff(p, X[i]) for i in range(2))
            - sum(sp.diff(a[i, j], X[i], X[j]) * p / 2 + sp.diff(a[i, j], X[j]) * sp.diff(p, X[i])
                  + a[i, j] * sp.diff(p, X[i], X[j]) / 2 for i in range(2) for j in range(2)))


J = flux(b, a, p)
assert sp.expand(sum(sp.diff(J[i], X[i]) for i in range(2)) - expanded(b, a, p)) == 0
# 対称性を外した例
an = sp.Matrix([[0, x1], [0, 0]])
Jn = flux([0, 0], an, x2)
assert sum(sp.diff(Jn[i], X[i]) for i in range(2)) == sp.Rational(-1, 2)
assert expanded([0, 0], an, x2) == 0
# 1次元の例
pp = (1 + x1 ** 2) ** -2
assert sp.simplify(-x1 * pp - sp.diff((1 + x1 ** 2) * pp, x1) / 2) == 0
# 演習B4
c = sp.symbols("c")
pg = sp.exp(-(x1 ** 2 + x2 ** 2) / 2) / (2 * sp.pi)
ag = sp.diag(1 + x1 ** 2, 1)
bg = [(x1 - x1 ** 3) / 2, -x2 / 2]
assert all(sp.simplify(v) == 0 for v in flux(bg, ag, pg))
bc = [bg[0] - c * x2, bg[1] + c * x1]
Jc = flux(bc, ag, pg)
assert sp.simplify(Jc[0] + c * x2 * pg) == 0 and sp.simplify(Jc[1] - c * x1 * pg) == 0
assert sp.simplify(sp.diff(Jc[0], x1) + sp.diff(Jc[1], x2)) == 0
assert sp.simplify(sp.diff(bc[1], x1) - sp.diff(bc[0], x2)) == 2 * c

# ---------- 演習C1 ----------
psi = sp.Matrix([x2 ** 2 * x3 + sp.sin(x3), x1 * x3 ** 2, x1 ** 2 * x2])
for u in (rot(psi), sp.Matrix([x1 * x2, x2 ** 2 + x3, sp.sin(x1) * x3])):
    w = rot(u)
    conv = adv(u, u)
    assert zero(conv - grad(u.dot(u) / 2) + u.cross(w))
    Du = u.jacobian(sp.Matrix(X))
    E = (Du + Du.T) / 2
    E2 = sum(E[i, j] ** 2 for i in range(3) for j in range(3))
    if sp.simplify(div(u)) == 0:
        assert zero(rot(conv) - adv(u, w) + adv(w, u))
        assert sp.simplify(div(conv) - E2 + w.dot(w) / 2) == 0
assert sp.simplify(div(rot(psi))) == 0

# ---------- 1.7節：定常な密度が同じで、ドリフトが違う例 ----------
t, s = sp.symbols("t s", positive=True)
Rm = sp.Matrix([[0, -1], [1, 0]])
Ac = -sp.eye(2) / 2 + c * Rm
rotm = sp.Matrix([[sp.cos(c * t), -sp.sin(c * t)], [sp.sin(c * t), sp.cos(c * t)]])
eAt = sp.exp(-t / 2) * rotm
assert sp.simplify(eAt.diff(t) - Ac * eAt) == sp.zeros(2) and eAt.subs(t, 0) == sp.eye(2)
cov = sp.simplify(eAt * eAt.T)
assert cov == sp.exp(-t) * sp.eye(2)
assert sp.simplify(cov + cov.subs(t, s).applyfunc(lambda v: sp.integrate(v, (s, 0, t))) - sp.eye(2)) == sp.zeros(2)
drift = list(Ac * sp.Matrix([x1, x2]))
Jou = flux(drift, sp.eye(2), pg)
assert sp.simplify(Jou[0] + c * x2 * pg) == 0 and sp.simplify(Jou[1] - c * x1 * pg) == 0
assert sp.simplify(sp.diff(Jou[0], x1) + sp.diff(Jou[1], x2)) == 0

print("check_ch01: all passed")
