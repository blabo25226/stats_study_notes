"""第6章の本文と解答の恒等式・数値・反例の確認（乱数なし）。不一致は assert で非0終了。"""
import numpy as np
import sympy as sp
from scipy.linalg import expm, solve_continuous_lyapunov
from scipy.stats import multivariate_normal, norm

x, y, v, w, k, c, th, sg, t, h, x0, ka, gm, vt = sp.symbols("x y v w k c theta sigma t h x0 kappa gamma vartheta")
al = sp.symbols("alpha")
S = sp.simplify


def flux(b, a, p, X):
    d = len(X)
    return [S(b[i] * p - sum(sp.diff(a[i][j] * p, X[j]) for j in range(d)) / 2) for i in range(d)]


def refl(f, X, eps):
    return f.subs({X[i]: eps[i] * X[i] for i in range(len(X))}, simultaneous=True)


def gdb_defect(b, a, p, X, eps):
    """(G1), (G2) の左辺 - 右辺"""
    d = len(X)
    out = []
    for i in range(d):
        for j in range(d):
            out.append(S(eps[i] * eps[j] * refl(sp.sympify(a[i][j]), X, eps) - a[i][j]))
        rhs = -b[i] * p + sum(sp.diff(a[i][j] * p, X[j]) for j in range(d))
        out.append(S((eps[i] * refl(b[i], X, eps) * p - rhs) / p))
    return out


def div(J, X):
    return S(sum(sp.diff(J[i], X[i]) for i in range(len(X))))


# 回るOU過程: J = w G x p, 定常, eps=diag(1,-1) で (G1),(G2)
p = sp.exp(-(x**2 + y**2) / 2) / (2 * sp.pi)
b = [-x - w * y, -y + w * x]
a = [[2, 0], [0, 2]]
J = flux(b, a, p, [x, y])
assert S(J[0] + w * y * p) == 0 and S(J[1] - w * x * p) == 0 and div(J, [x, y]) == 0
assert all(e == 0 for e in gdb_defect(b, a, p, [x, y], [1, -1]))
assert any(e != 0 for e in gdb_defect(b, a, p, [x, y], [1, 1]))
assert S(2 * (J[0]**2 + J[1]**2) / 2 / p - w**2 * (x**2 + y**2) * p) == 0  # e_p = w^2 E|x|^2 = 2 w^2

# クラマース方程式 (一般の U)
U = sp.Function("U")(x)
pk = sp.exp(-(v**2 / 2 + U) / vt)
bk = [v, -sp.diff(U, x) - gm * v]
ak = [[0, 0], [0, 2 * gm * vt]]
Jk = flux(bk, ak, pk, [x, v])
assert S(Jk[0] - v * pk) == 0 and S(Jk[1] + sp.diff(U, x) * pk) == 0 and div(Jk, [x, v]) == 0
# v だけの反転 (U は x の関数なので置き換えの影響を受けない)
for i, e in enumerate([1, -1]):
    lhs = e * bk[i].subs(v, -v)
    rhs = -bk[i] + sum(sp.diff(ak[i][j] * pk, [x, v][j]) for j in range(2)) / pk
    assert S(lhs - rhs) == 0

# 反例: 定常の条件を外す (d=1, eps=-1)
p1 = sp.exp(-x**2 / 2) / sp.sqrt(2 * sp.pi)
b1 = [-x / 2 + c]
assert all(e == 0 for e in gdb_defect(b1, [[1]], p1, [x], [-1]))
assert S(div(flux(b1, [[1]], p1, [x]), [x])) != 0
p2 = sp.exp(-(x - 2 * c)**2 / 2) / sp.sqrt(2 * sp.pi)
assert S(flux(b1, [[1]], p2, [x])[0]) == 0

# 演習B4
bb = [-x + ka * y, -y - ka * x + c]
assert all(e == 0 for e in gdb_defect(bb, a, p, [x, y], [1, -1]))
assert S(div(flux(bb, a, p, [x, y]), [x, y]) + c * y * p) == 0

# 時間反転: 1点から出たOU
m = x0 * sp.exp(-th * t)
V = sg**2 * (1 - sp.exp(-2 * th * t)) / (2 * th)
Vh = V.subs(t, t - h)
mu = m.subs(t, t - h) + sp.exp(-th * h) * Vh / V * (x - m)
drift = th * x - sg**2 / V * (x - m)
assert S(sp.diff(mu, h).subs(h, 0) - drift) == 0
cv = Vh - sp.exp(-2 * th * h) * Vh**2 / V
assert S(cv.subs(h, 0)) == 0 and S(sp.diff(cv, h).subs(h, 0) - sg**2) == 0
assert S((th * x - sg**2 / (sg**2 / (2 * th)) * x) - (-th * x)) == 0

# 逆向きの生成作用素の恒等式 L*(fp) - f L*p = p Lbar f (1次元, 一般の関数)
bf, af, pf, ff = [sp.Function(n)(x) for n in ("b", "a", "p", "f")]
Ls = lambda q: -sp.diff(bf * q, x) + sp.diff(af * q, x, 2) / 2
rhs = pf * ((-bf + sp.diff(af * pf, x) / pf) * sp.diff(ff, x) + af * sp.diff(ff, x, 2) / 2)
assert S(sp.expand(Ls(ff * pf) - ff * Ls(pf) - rhs)) == 0

# 詳細釣り合い (OU の2次元正規密度の対称性) と演習 A1
for (u1, u2, tt, th_, sg_) in [(0.3, -1.2, 0.5, 1.0, 1.0), (2.0, 0.1, 1.7, 0.4, 2.0)]:
    s2 = sg_**2 / (2 * th_)
    r = np.exp(-th_ * tt)
    f = lambda q, z: norm.pdf(q, 0, np.sqrt(s2)) * norm.pdf(z, r * q, np.sqrt(s2 * (1 - r * r)))
    assert np.isclose(f(u1, u2), f(u2, u1), rtol=1e-12)
    assert np.isclose(f(u1, u2), multivariate_normal([0, 0], s2 * np.array([[1, r], [r, 1]])).pdf([u1, u2]))

# 反対称な相関: 行列指数と 2 e^{-tau} sin(w tau)
G = np.array([[0.0, -1.0], [1.0, 0.0]])
for om in (2.0, -0.7):
    for tau in (0.25, 1.0, 2.0):
        C = expm((-np.eye(2) + om * G) * tau)
        assert np.isclose(C[1, 0] - C[0, 1], 2 * np.exp(-tau) * np.sin(om * tau))
# 表の連続時間の値と、連鎖の値
for tau, cont, ch in [(0.25, 0.7468, 0.7759), (0.5, 1.0208, 1.0617), (1, 0.6690, 0.6903), (2, -0.2048, -0.2239)]:
    assert abs(2 * np.exp(-tau) * np.sin(2 * tau) - cont) < 6e-5
    M = 0.99 * np.eye(2) + 0.02 * G
    r2 = 0.99**2 + 0.02**2
    Ch = np.linalg.matrix_power(M, int(round(tau / 0.01))) * 0.02 / (1 - r2)
    assert abs(Ch[1, 0] - Ch[0, 1] - ch) < 6e-5
    assert np.allclose(M @ (np.eye(2) * 0.02 / (1 - r2)) @ M.T + 0.02 * np.eye(2), np.eye(2) * 0.02 / (1 - r2))

# 演習A2: alpha, beta=2alpha で J=0, alpha^2<1/2 が安定の境目
pa = sp.exp(-x**2 / 2 + al * x * y - y**2 / 4)
Ja = flux([-x + al * y, 2 * al * x - y], [[2, 0], [0, 4]], pa, [x, y])
assert Ja == [0, 0]
# 解答の精度行列 P と正規化定数 sqrt(det P)/(2 pi)
P = sp.Matrix([[1, -al], [-al, sp.Rational(1, 2)]])
v = sp.Matrix([x, y])
assert sp.expand(-(v.T * P * v)[0] / 2 - (-x**2 / 2 + al * x * y - y**2 / 4)) == 0
assert sp.expand(P.det() - (sp.Rational(1, 2) - al**2)) == 0
for val, stable in [(0.7, True), (0.71, False)]:
    A = np.array([[-1, val], [2 * val, -1]])
    assert (np.linalg.eigvals(A).real.max() < 0) == stable == (val**2 < 0.5)

# 演習C2: Q は交代, J=0 <=> A S 対称, e_p のトレース式と C(tau)
A = np.array([[-1.0, 0.8], [-0.3, -2.0]])
sig = np.array([[1.0, 0.0], [0.5, 0.7]])
a_ = sig @ sig.T
Sg = solve_continuous_lyapunov(A, -a_)
Q = A @ Sg + a_ / 2
assert np.allclose(Q + Q.T, 0) and not np.allclose(Q, 0)
ai, Si = np.linalg.inv(a_), np.linalg.inv(Sg)
K = Q @ Si
assert np.allclose(A + a_ @ Si / 2, K)
assert np.isclose(2 * np.trace(K.T @ ai @ K @ Sg), 2 * np.trace(Q.T @ ai @ Q @ Si))
Cm = expm(A * 0.7) @ Sg
assert not np.allclose(Cm, Cm.T)
G2 = np.array([[2.0, 0.3], [0.3, 1.0]])
A2 = -a_ / 2 @ np.linalg.inv(G2)
assert np.allclose(solve_continuous_lyapunov(A2, -a_), G2)
assert np.allclose(expm(A2 * 0.7) @ G2, (expm(A2 * 0.7) @ G2).T)

# 演習A3: 3状態
kk, ll = 2.0, 0.5
Qm = np.array([[-(kk + ll), kk, ll], [ll, -(kk + ll), kk], [kk, ll, -(kk + ll)]])
pi = np.ones(3) / 3
assert np.allclose(pi @ Qm, 0)
Qh = (pi[None, :] * Qm.T) / pi[:, None]
assert np.allclose(Qh, Qm.T) and np.isclose(pi[0] * Qm[0, 1] - pi[1] * Qm[1, 0], (kk - ll) / 3)

# 演習B1: 円周の遷移密度
dens = lambda tt, q, z, cc: norm.pdf(z - q - cc * tt + np.arange(-30, 31), 0, np.sqrt(tt)).sum()
assert np.isclose(dens(0.2, 0.1, 0.6, 0.0), dens(0.2, 0.6, 0.1, 0.0))
assert not np.isclose(dens(0.2, 0.1, 0.4, 1.0), dens(0.2, 0.4, 0.1, 1.0))
assert np.isclose(dens(0.2, 0.1, 0.4, 1.0), dens(0.2, -0.4, -0.1, 1.0))

# 演習B2: クラマース (調和) の相関  E X0 V_tau = -E V0 X_tau, その微分
kk, g_, vt_ = 1.3, 0.7, 0.9
Ak = np.array([[0, 1], [-kk, -g_]])
Sk = np.diag([vt_ / kk, vt_])
assert np.allclose(Ak @ Sk + Sk @ Ak.T + np.diag([0, 2 * g_ * vt_]), 0)
cov = lambda tau: expm(Ak * tau) @ Sk  # E Z_tau Z_0^T
for tau in (0.4, 1.5):
    assert np.isclose(cov(tau)[1, 0], -cov(tau)[0, 1])
    d = (cov(tau + 1e-5)[1, 0] - cov(tau - 1e-5)[1, 0]) / 2e-5
    assert np.isclose(d, -cov(tau)[1, 1], rtol=1e-6)

# 演習B3
v0, s2 = sp.symbols("v0 s2", positive=True)
vv = s2 + (v0 - s2) * sp.exp(-2 * th * t)
assert S(sp.diff(vv, t) - (2 * th * s2 - 2 * th * vv)) == 0
# 追加: 部分積分の式 (6.3) を1次元で記号確認（被積分関数の差が全微分）
_x = sp.symbols("x")
_a, _b, _p, _f, _g = (sp.Function(n)(_x) for n in "abpfg")
_J = _b * _p - sp.diff(_a * _p, _x) / 2
_lhs = _g * (_b * sp.diff(_f, _x) + _a * sp.diff(_f, _x, 2) / 2) * _p
_rhs = -_p * _a * sp.diff(_f, _x) * sp.diff(_g, _x) / 2 + _g * _J * sp.diff(_f, _x)
assert sp.simplify(_lhs - _rhs - sp.diff(_g * _p * _a * sp.diff(_f, _x) / 2, _x)) == 0
# 反射・吸収の境界項
for _n, _m in [(1, 2), (2, 3)]:
    for _fn in (sp.sin, sp.cos):
        _u, _v = _fn(_n * sp.pi * _x), _fn(_m * sp.pi * _x)
        _bt = _v * sp.diff(_u, _x) - _u * sp.diff(_v, _x)
        assert sp.simplify(_bt.subs(_x, 1) - _bt.subs(_x, 0)) == 0
# ブラウン橋のドリフト（theta -> 0 の極限）
_th, _sg, _t, _x0 = sp.symbols("th sg t x0", positive=True)
_vt = _sg**2 * (1 - sp.exp(-2 * _th * _t)) / (2 * _th)
_bb = _th * _x - _sg**2 / _vt * (_x - _x0 * sp.exp(-_th * _t))
assert sp.simplify(sp.limit(_bb, _th, 0) + (_x - _x0) / _t) == 0
# 回転する OU の逆向きドリフトと A'(0)=2w
_w, _x1, _x2 = sp.symbols("w x1 x2", real=True)
_X = sp.Matrix([_x1, _x2])
_G = sp.Matrix([[0, -1], [1, 0]])
_bv = -_X + _w * _G * _X
assert sp.simplify(_bv - 2 * _w * _G * _X - (-_X - _w * _G * _X)) == sp.zeros(2, 1)
_E = {_x1**2: 1, _x2**2: 1, _x1 * _x2: 0}
_mean = lambda e: sum(cf * _E[mon] for mon, cf in ((_x1**i * _x2**j, k) for (i, j), k in sp.Poly(e, _x1, _x2).terms()))
assert sp.simplify(_mean(_x1 * _bv[1]) - _mean(_x2 * _bv[0]) - 2 * _w) == 0
print("check_ch06: ALL PASS")
