"""M1 第10章「行列の解析学」の本文と解答に出る数値・有限の反例・恒等式を assert で確かめる。

使い方: python verify/check_ch10.py   （不一致があれば AssertionError で非0終了）

記号計算は SymPy で厳密に、一般の恒等式は固定シードの行列で数値的に調べる（統計的な判定はしない）。
有限個の行列で成り立つことは証明の代わりにならない。乱数を使う数値実験は sim_ch10.py に分けた。
"""
from math import e, exp, factorial, log, sqrt

import numpy as np
import sympy as sp
from scipy.integrate import quad_vec
from scipy.linalg import expm, expm_frechet, logm, solve_continuous_lyapunov
from scipy.optimize import minimize

rng = np.random.default_rng(20261213)
t, s, u, w = sp.symbols("t s u w", real=True)
M = sp.Matrix
near = lambda a, b, tol=1e-9: np.max(np.abs(np.asarray(a, float) - np.asarray(b, float))) <= tol * (1 + np.max(np.abs(np.asarray(b, float))))
zero = lambda m: sp.simplify(m) == sp.zeros(*m.shape)


def diff_dir(f, x, h, eps=1e-5):
    """方向微分（中心差分）"""
    return (f(x + eps * h) - f(x - eps * h)) / (2 * eps)


# ---- 10.1 節：微分 ----
x, y, z = sp.symbols("x y z", real=True)
X2 = M([[x, y], [z, w]])
dX = M(2, 2, sp.symbols("d1:5"))
ddet = sum(sp.diff(X2.det(), v) * d for v, d in zip((x, y, z, w), dX))
assert sp.simplify(ddet - X2.det() * (X2.inv() * dX).trace()) == 0
assert sp.expand(ddet - (w * dX[0] - z * dX[1] - y * dX[2] + x * dX[3])) == 0
assert zero(X2.det() * X2.inv() - M([[w, -y], [-z, x]]))
for n in (2, 3, 5):
    X = rng.standard_normal((n, n)) + 3 * np.eye(n)
    H = rng.standard_normal((n, n))
    Xi = np.linalg.inv(X)
    assert near(diff_dir(np.linalg.inv, X, H), -Xi @ H @ Xi, 1e-7)
    assert near(diff_dir(np.linalg.det, X, H), np.linalg.det(X) * np.trace(Xi @ H), 1e-7)
    assert near(diff_dir(lambda q: np.linalg.slogdet(q)[1], X, H), np.trace(Xi @ H), 1e-7)
    # det の 1 次近似の誤差が 2 次であること
    r = [abs(np.linalg.det(np.eye(n) + q * H) - 1 - q * np.trace(H)) for q in (1e-2, 1e-3)]
    assert 60 < r[0] / r[1] < 160
# 反例：(det X)^{1/3}
f = lambda m: np.cbrt(np.linalg.det(m))
assert f(np.diag([1., 0, 0])) == 0 == f(np.diag([0., 1, 1])) and f(np.eye(3)) == 1
# 対称行列の成分ごとの偏微分
L = sp.log(s * u - t ** 2)
Si = M([[s, t], [t, u]]).inv()
assert sp.simplify(sp.diff(L, t) - 2 * Si[0, 1]) == 0 and sp.simplify(sp.diff(L, s) - Si[0, 0]) == 0


# ---- 例題（多変量正規の最尤推定）と演習 B1 ----
def loglik(xs, mu, sig):
    d = xs - mu
    return -0.5 * (d.size * log(2 * np.pi) + len(xs) * np.linalg.slogdet(sig)[1] + np.einsum("ij,jk,ik->", d, np.linalg.inv(sig), d))


def spd(p):
    g = rng.standard_normal((p, p))
    return g @ g.T + 0.1 * np.eye(p)


xs, ys = rng.standard_normal((12, 3)) @ rng.standard_normal((3, 3)), rng.standard_normal((9, 3)) + 1
scat = lambda q: (q - q.mean(0)).T @ (q - q.mean(0))
S = scat(xs) / 12
best = loglik(xs, xs.mean(0), S)
W = (scat(xs) + scat(ys)) / 21
best2 = loglik(xs, xs.mean(0), W) + loglik(ys, ys.mean(0), W)
for _ in range(300):
    c = 10 ** rng.uniform(-3, 0)
    sig = (1 - c) * S + c * spd(3)
    mu = xs.mean(0) + c * rng.standard_normal(3)
    assert loglik(xs, mu, sig) < best
    nu = np.linalg.eigvals(np.linalg.solve(sig, S)).real
    assert near(best - loglik(xs, xs.mean(0), sig), 6 * np.sum(nu - np.log(nu) - 1), 1e-8)
    sg = (1 - c) * W + c * spd(3)
    assert loglik(xs, xs.mean(0) + c * rng.standard_normal(3), sg) + loglik(ys, ys.mean(0), sg) < best2
assert not near(best, loglik(xs, xs.mean(0), S * 12 / 11), 1e-9)  # 除数 n-1 では最大にならない

# 標本の偏差の行列の階数と、演習 B1(2) の期待値：W = Z^T C Z（C は群ごとの中心化）で E[W] = tr(C) Σ
cen = lambda *ns: np.block([[(np.eye(a) - np.ones((a, a)) / a) if i == j else np.zeros((a, b)) for j, b in enumerate(ns)] for i, a in enumerate(ns)])
for n1, n2, p in [(2, 1, 2), (2, 2, 2), (3, 3, 2), (1, 5, 4), (3, 1, 5), (4, 4, 5)]:
    N, C = n1 + n2, cen(n1, n2)
    assert near(np.trace(C), N - 2)
    for _ in range(50):
        Z = rng.standard_normal((N, p)) @ spd(p)
        assert np.linalg.matrix_rank(Z.T @ C @ Z, tol=1e-9) == min(N - 2, p)  # N>=p+2 なら正定値、N<p+2 なら特異
        assert np.linalg.matrix_rank(Z.T @ cen(N) @ Z, tol=1e-9) == min(N - 1, p)  # 例題：n>=p+1 なら S は正定値

# ---- 10.2、10.3 節：指数関数 ----
A, B = M([[0, 1], [0, 0]]), M([[0, 0], [1, 0]])
assert A.exp() * B.exp() == M([[2, 1], [1, 1]])
assert zero(((A + B).exp() - M([[sp.cosh(1), sp.sinh(1)], [sp.sinh(1), sp.cosh(1)]])).applyfunc(lambda q: q.rewrite(sp.exp)))
Ac, Bc = np.array([[0, 0], [0, 2j * np.pi]]), np.array([[0, 1], [0, 2j * np.pi]])  # 可換でないのに等しい例
assert np.abs(Ac @ Bc - Bc @ Ac).max() > 1 and all(np.abs(expm(q) - np.eye(2)).max() < 1e-12 for q in (Ac, Bc, Ac + Bc))
for n in (2, 4):
    P, E = rng.standard_normal((2, n, n))
    assert near(np.linalg.det(expm(P)), exp(np.trace(P)))
    fre = quad_vec(lambda q: expm(q * P) @ E @ expm((1 - q) * P), 0, 1, epsabs=1e-12)[0]
    assert near(fre, diff_dir(expm, P, E), 1e-7) and near(fre, expm_frechet(P, E, compute_expm=False))
    assert near(np.trace(fre), np.trace(expm(P) @ E))
    # デュアメルの等式（近似なし）
    assert near(quad_vec(lambda q: expm(q * (P + E)) @ E @ expm((1 - q) * P), 0, 1, epsabs=1e-12)[0], expm(P + E) - expm(P))
    # D2(1) ブロック行列
    blk = expm(np.block([[P, E], [np.zeros((n, n)), P]]))
    assert near(blk[:n, n:], fre)
T = sp.symbols("T", positive=True)
At = M([[T, 1], [0, 0]])
eAt = M([[sp.exp(T), (sp.exp(T) - 1) / T], [0, 1]])
assert zero(At.exp() - eAt)
d1 = sp.simplify(eAt.diff(T).subs(T, 1))
Ap, e1 = M([[1, 0], [0, 0]]), eAt.subs(T, 1)
assert zero(d1 - M([[sp.E, 1], [0, 0]])) and zero(Ap * e1 - M([[sp.E, sp.E - 1], [0, 0]])) and zero(e1 * Ap - M([[sp.E, 0], [0, 0]]))
assert sp.simplify(sp.integrate(sp.exp(t) * (sp.exp(1 - t) - 1), (t, 0, 1)) - 1) == 0
x1 = 2 * (sp.exp(t) - 1 - t)
assert sp.simplify(x1.diff(t) - x1 - 2 * t) == 0 and x1.subs(t, 0) == 0 and sp.simplify(x1.subs(t, 1) - 2 * (sp.E - 2)) == 0
assert zero(M([[1, 1], [0, 0]]).exp() - M([[sp.E, sp.E - 1], [0, 1]]))
# 10.3 節の末尾：連続で可換な A(t)=[[1,t],[0,1]] では e^{B(t)} が解になる
Bt = M([[t, t ** 2 / 2], [0, t]])
assert zero(Bt.exp().diff(t) - M([[1, t], [0, 1]]) * Bt.exp())

# ---- 10.4 節：減衰とリヤプノフ方程式 ----
nrm = lambda q: (q + sqrt(q * q + 4)) / 2
for q in (0, 0.3, 2, 10):
    assert near(np.linalg.norm([[1, q], [0, 1]], 2), nrm(q))
for q in (0.2, 1.0, 3.0):
    assert near(np.linalg.norm(expm(q * np.array([[-1, 10], [0, -1.]])), 2), exp(-q) * nrm(10 * q))
assert max(exp(-q) * nrm(10 * q) for q in np.linspace(0, 6, 601)) > 10 / e > 3
for q in (1, 10, 100, 1000):  # β=α(A) とはできない：e^t‖e^{tA}‖ >= |K|t
    assert np.linalg.norm([[1, 2 * q], [0, 1]], 2) >= 2 * q
# 補題の構成（C = cond(UM)、Σ のスケーリング）
from scipy.linalg import schur  # noqa: E402
for _ in range(20):
    G = rng.standard_normal((4, 4)) * 3
    TT, UU = schur(G, output="complex")
    al, rho = np.linalg.eigvals(G).real.max(), np.abs(np.linalg.eigvals(G)).max()
    eta = 0.5
    de = min(1, eta / np.linalg.norm(TT))
    V = UU @ np.diag(de ** np.arange(4))
    C = np.linalg.norm(V, 2) * np.linalg.norm(np.linalg.inv(V), 2)
    assert near(C, de ** -3, 1e-6)
    BB = np.linalg.inv(V) @ G @ V
    assert np.linalg.norm(BB - np.diag(np.diag(TT)), 2) <= eta + 1e-6
    for q in (0.1, 1, 4):
        assert np.linalg.norm(expm(q * G), 2) <= C * exp((al + eta) * q) * (1 + 1e-9)
    for k in (1, 3, 10):
        assert np.linalg.norm(np.linalg.matrix_power(G, k), 2) <= C * (rho + eta) ** k * (1 + 1e-9)
for _ in range(10):
    G = rng.standard_normal((3, 3))
    G -= (np.linalg.eigvals(G).real.max() + 0.5) * np.eye(3)
    a = rng.standard_normal((3, 3))
    sol = solve_continuous_lyapunov(G, -a)
    assert near(G @ sol + sol @ G.T + a, 0 * a, 1e-9)
    assert near(quad_vec(lambda q: expm(q * G) @ a @ expm(q * G.T), 0, 80, epsabs=1e-11, limit=400)[0], sol, 1e-6)
    assert np.linalg.eigvalsh(solve_continuous_lyapunov(G, -a @ a.T)).min() > 0
c = sp.symbols("c", real=True)
R = M([[-1, c], [-c, -1]])
assert R + R.T + 2 * sp.eye(2) == sp.zeros(2)
# 演習 A3、C1(4)
A3, S3 = M([[-1, 1], [0, -2]]), M([[sp.Rational(7, 6), sp.Rational(1, 6)], [sp.Rational(1, 6), sp.Rational(1, 2)]])
assert A3 * S3 + S3 * A3.T + 2 * sp.eye(2) == sp.zeros(2) and S3.det() == sp.Rational(5, 9)
C4, S4 = sp.diag(1, -2), sp.diag(-sp.Rational(1, 2), sp.Rational(1, 4))
assert C4 * S4 + S4 * C4 + sp.eye(2) == sp.zeros(2)
# C1：L の行列式と固有値の和の積
for _ in range(10):
    G = rng.standard_normal((3, 3))
    K = np.kron(G, np.eye(3)) + np.kron(np.eye(3), G)
    lam = np.linalg.eigvals(G)
    assert near(np.linalg.det(K), np.prod(lam[:, None] + lam[None, :]).real, 1e-7)
assert np.linalg.matrix_rank(np.kron(np.diag([1, -1.]), np.eye(2)) + np.kron(np.eye(2), np.diag([1, -1.]))) == 2

# ---- 10.5 節：ペロン・フロベニウス ----
cyc = np.array([[0, 1], [1, 0]])
assert np.array_equal(cyc @ cyc, np.eye(2)) and set(np.round(np.linalg.eigvals(cyc)).real) == {1, -1}
assert (np.linalg.matrix_power(np.array([[1, 1], [1, 0]]), 2) > 0).all()
# 反例：(H2) を外す、(H1) を外す
jor, rot = M([[1, 1], [0, 1]]), M([[0, -1], [1, 0]])
assert jor.eigenvals() == {1: 2} and [v[2] for v in jor.eigenvects()] == [[M([1, 0])]]
assert set(rot.eigenvals()) == {sp.I, -sp.I} and rot ** 2 == -sp.eye(2) and rot ** 3 == -rot and rot ** 4 == sp.eye(2)
assert rot[1, 0] > 0 and (rot ** 3)[0, 1] > 0 and (rot ** 4)[0, 0] > 0 and (rot ** 4)[1, 1] > 0
p, q = sp.symbols("p q", positive=True)
P2 = M([[1 - p, p], [q, 1 - q]])
assert set(map(sp.simplify, P2.eigenvals())) == {1, sp.simplify(1 - p - q)} and zero(M([[q, p]]) * P2 - M([[q, p]]))
for n in (1, 2, 4, 6):
    for _ in range(20):
        G = rng.random((n, n)) * (rng.random((n, n)) < 0.6)
        G += np.roll(np.eye(n), 1, axis=1) * 0.2  # 既約にする
        assert (np.linalg.matrix_power(np.eye(n) + G, n - 1) > 0).all()
        lam, V = np.linalg.eig(G)
        i = np.argmax(lam.real)
        r, v = lam[i].real, np.abs(V[:, i])
        assert r > 0 and near(np.abs(lam).max(), r) and near(G @ v, r * v) and v.min() > 0
        for _ in range(20):  # コラッツ・ヴィーラント関数は r 以下
            xx = rng.random(n) * (rng.random(n) < 0.7)
            if xx.any():
                assert np.min((G @ xx)[xx > 0] / xx[xx > 0]) <= r * (1 + 1e-9)
        if np.trace(G) > 0:  # 既約で対角に正の成分があれば原始的
            ww = np.linalg.eig(G.T)[1][:, np.argmax(np.linalg.eigvals(G.T).real)]
            ww = np.abs(ww) / (np.abs(ww) @ v)
            assert near(np.linalg.matrix_power(G / r, 4096), np.outer(v, ww), 1e-6)
# 演習 A4
a1, a2 = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]]), np.array([[0, 1, 0], [0, 0, 1], [1, 1, 0]])
mp = np.linalg.matrix_power
assert np.array_equal(mp(a1, 3), np.eye(3)) and all((mp(a1, k) == 0).any() for k in range(1, 10))
assert np.array_equal(mp(a2, 2), [[0, 0, 1], [1, 1, 0], [0, 1, 1]]) and np.array_equal(mp(a2, 3), [[1, 1, 0], [0, 1, 1], [1, 1, 1]])
assert np.array_equal(mp(a2, 5), [[1, 1, 1], [1, 2, 1], [1, 2, 2]])

# ---- 10.6 節：生成行列 ----
kon, koff = sp.symbols("k_on k_off", positive=True)
k = kon + koff
Q = M([[-kon, kon], [koff, -koff]])
Pt = M([[koff, kon], [koff, kon]]) / k + sp.exp(-k * t) / k * M([[kon, -kon], [-koff, koff]])
assert zero(Q * Q + k * Q) and zero(Pt.diff(t) - Pt * Q) and zero(Pt.subs(t, 0) - sp.eye(2)) and zero(sp.eye(2) + (1 - sp.exp(-k * t)) / k * Q - Pt)
Qb = M([[1, -1], [0, 0]])
assert Qb * Qb == Qb and zero((t * Qb).exp() - M([[sp.exp(t), 1 - sp.exp(t)], [0, 1]]))
assert zero((t * M([[-1]])).exp() - M([[sp.exp(-t)]])) and (t * sp.zeros(2)).exp() == sp.eye(2)  # (H2)、(H3) を外す
for n in (2, 5):
    for _ in range(20):
        q0 = rng.random((n, n)) * 3
        np.fill_diagonal(q0, 0)
        q0 -= np.diag(q0.sum(1))
        cc = 1.1 * np.abs(np.diag(q0)).max()
        Rr = np.eye(n) + q0 / cc
        for tt in (0.01, 1.3):
            Pn = expm(tt * q0)
            assert Pn.min() > 0 and near(Pn.sum(1), np.ones(n))
            term, tot = exp(-cc * tt), 0
            for m in range(120):
                tot = tot + term * mp(Rr, m)
                term *= cc * tt / (m + 1)
            assert near(tot, Pn)
        lim = expm(200 * q0)
        assert near(lim, np.outer(np.ones(n), lim[0])) and near(lim[0] @ q0, np.zeros(n))

# ---- 10.7 節：e^{-20} の説明 ----
big = 20.0 ** 20 / factorial(20)
assert f"{big:.1e}" == "4.3e+07" and f"{exp(-20):.1e}" == "2.1e-09" and round(big * 2.0 ** -53 * 1e9) == 5 and big * 2.0 ** -53 > exp(-20)
for dl in (1e-2, 1e-4):
    v = np.linalg.eig(np.array([[-1, 1], [0, -1 - dl]]))[1]
    assert abs(np.linalg.cond(v) * dl / 2 - 1) < 0.02

# ---- 演習 A1、A2 ----
A0, X, H = rng.standard_normal((3, 4, 4))
Xi = np.linalg.inv(X)
for f, G in [(lambda m: np.trace(A0 @ m), A0.T), (lambda m: np.trace(m.T @ A0 @ m), (A0 + A0.T) @ X),
             (lambda m: np.trace(A0 @ np.linalg.inv(m)), -(Xi @ A0 @ Xi).T)]:
    assert near(diff_dir(f, X, H, 1e-6), np.sum(G * H), 1e-6)
Xr, Hr = rng.standard_normal((2, 5, 3))
assert near(diff_dir(lambda m: np.linalg.slogdet(m.T @ m)[1], Xr, Hr), np.sum(2 * Xr @ np.linalg.inv(Xr.T @ Xr) * Hr), 1e-7)
om, bb = sp.symbols("omega b", real=True)
for m, ex in [(M([[0, -om], [om, 0]]), M([[sp.cos(om * t), -sp.sin(om * t)], [sp.sin(om * t), sp.cos(om * t)]])),
              (M([[bb, 1], [0, bb]]), sp.exp(bb * t) * M([[1, t], [0, 1]])),
              (M([[0, 1, 0], [0, 0, 1], [0, 0, 0]]), M([[1, t, t ** 2 / 2], [0, 1, t], [0, 0, 1]]))]:
    assert zero(ex.diff(t) - m * ex) and ex.subs(t, 0) == sp.eye(m.rows) and sp.simplify(ex.det() - sp.exp(t * m.trace())) == 0

# ---- 演習 B2 ----
for _ in range(50):
    s1, s2 = spd(3), spd(3)
    h = s2 - s1
    i1 = np.linalg.inv(s1)
    ph = lambda q: np.linalg.slogdet(s1 + q * h)[1]
    ep = 1e-3 * np.linalg.eigvalsh(s1).min() / np.linalg.norm(h, 2)
    second = (ph(ep) - 2 * ph(0) + ph(-ep)) / ep ** 2
    assert abs(second / -np.trace(i1 @ h @ i1 @ h) - 1) < 1e-2
    assert np.linalg.det((s1 + s2) / 2) > sqrt(np.linalg.det(s1) * np.linalg.det(s2))
v, sv = sp.symbols("v s0", positive=True)
assert sp.simplify(sp.diff(-sp.log(v) - sv / v, v, 2) - (v - 2 * sv) / v ** 3) == 0

# ---- 演習 B3 ----
k1, k2, k3 = sp.symbols("k1:4", positive=True)
K = k1 + k2
Q3 = M([[-K, k1, k2], [0, -k3, k3], [0, 0, 0]])
P12 = k1 * (sp.exp(-k3 * t) - sp.exp(-K * t)) / (K - k3)
P3 = M([[sp.exp(-K * t), P12, 1 - sp.exp(-K * t) - P12], [0, sp.exp(-k3 * t), 1 - sp.exp(-k3 * t)], [0, 0, 1]])
assert zero(P3.diff(t) - P3 * Q3) and zero(P3.subs(t, 0) - sp.eye(3))
assert sp.simplify(sp.limit(P12, k3, K) - k1 * t * sp.exp(-K * t)) == 0
assert sp.simplify(k1 / (K - k3) * (1 / k3 - 1 / K) - k1 / (K * k3)) == 0
assert sp.integrate(k1 * w * sp.exp(-3 * w), (w, 0, sp.oo)) == k1 / 9

# ---- 演習 B4 ----
P, E = rng.standard_normal((2, 4, 4))
lam, V = np.linalg.eig(P.astype(complex))
dl = lam[:, None] - lam[None, :] + np.eye(4)
Gam = np.where(np.eye(4) > 0, np.exp(lam)[:, None], (np.exp(lam)[:, None] - np.exp(lam)[None, :]) / dl)
val = V @ (Gam * (np.linalg.inv(V) @ E @ V)) @ np.linalg.inv(V)
assert np.abs(val.imag).max() < 1e-10 and near(val.real, expm_frechet(P, E, compute_expm=False))
E2, eA2 = np.array([[0, 1], [1, 0.]]), np.diag([1, 2.])
assert near(expm_frechet(np.diag([0, log(2)]), E2, compute_expm=False), E2 / log(2))
assert np.array_equal(E2 @ eA2, [[0, 2], [1, 0]]) and np.array_equal(eA2 @ E2, [[0, 1], [2, 0]])
assert round(2.3026 * 0.3010, 4) == 0.6931 and round(1 / 0.6931, 3) == 1.443
for _ in range(50):
    sy, E = rng.standard_normal((2, 3, 3))
    sy = sy + sy.T
    assert np.linalg.norm(expm_frechet(sy, E, compute_expm=False)) <= exp(np.linalg.eigvalsh(sy).max()) * np.linalg.norm(E) * (1 + 1e-12)

# ---- 演習 C2 ----
for _ in range(20):
    pi = rng.random(4) + 0.1
    pi /= pi.sum()
    fl = rng.random((4, 4))
    fl = np.triu(fl, 1) + np.triu(fl, 1).T  # 対称な流れ π_i q_ij
    qd = fl / pi[:, None]
    qd -= np.diag(qd.sum(1))
    assert near(pi @ qd, np.zeros(4))
    CC = np.sqrt(pi)[:, None] * qd / np.sqrt(pi)
    assert near(CC, CC.T)
    ff = rng.standard_normal(4)
    assert near(-np.sum(pi * ff * (qd @ ff)), 0.5 * np.sum(fl * (ff[:, None] - ff) ** 2))
    ev = np.linalg.eigvalsh(CC)
    assert abs(ev[-1]) < 1e-10 and ev[-2] < -1e-3
    p0 = rng.random(4)
    p0 /= p0.sum()
    chi = lambda r: np.sum((r - pi) ** 2 / pi)
    for tt in (0.1, 1, 3):
        assert chi(p0 @ expm(tt * qd)) <= exp(2 * ev[-2] * tt) * chi(p0) * (1 + 1e-9) + 1e-15
Q3c = M([[-1, 1, 0], [0, -1, 1], [1, 0, -1]])
assert set(Q3c.eigenvals()) == {0, -sp.Rational(3, 2) + sp.sqrt(3) * sp.I / 2, -sp.Rational(3, 2) - sp.sqrt(3) * sp.I / 2}

# ---- 演習 C3 ----
xs = rng.standard_normal((3, 5))  # n=3 <= p=5
S = scat(xs) / 3
lo, O = np.linalg.eigh(S)
assert np.linalg.matrix_rank(S) == 2
prev = -np.inf
for ep in (1e-1, 1e-3, 1e-5, 1e-7):
    lam = np.where(lo > 1e-9, lo, ep)
    inv = O @ np.diag(1 / lam) @ O.T
    assert near(np.trace(inv @ S), 2, 1e-6)
    val = -1.5 * (np.log(lam).sum() + np.trace(inv @ S))
    assert val > prev
    prev = val
xs = rng.standard_normal((10, 3)) @ rng.standard_normal((3, 3))
S = scat(xs) / 10
dd = np.sqrt(np.diag(S))
Rc = S / np.outer(dd, dd)
lr = -2 * (loglik(xs, xs.mean(0), np.diag(np.diag(S))) - loglik(xs, xs.mean(0), S))
assert near(lr, -10 * np.linalg.slogdet(Rc)[1]) and np.linalg.det(Rc) < 1

# C3(3) 対角のモデル：s_jj>0 なら diag(s_jj) で最大。s_jj=0 があれば上に有界でない
for _ in range(300):
    vd = np.diag(S) * np.exp(rng.standard_normal(3) * 10 ** rng.uniform(-3, 0))
    assert loglik(xs, xs.mean(0), np.diag(vd)) < loglik(xs, xs.mean(0), np.diag(np.diag(S)))
xz = xs.copy()
xz[:, 1] = 2.0
vals = [loglik(xz, xz.mean(0), np.diag([1, ep, 1])) for ep in (1, 1e-2, 1e-4, 1e-8)]
assert all(np.diff(vals) > 20)

# ---- 演習 D1、D2 ----
wm, ga, sg = sp.symbols("omega gamma s", positive=True)
A1, aa = M([[0, 1], [-wm ** 2, -ga]]), sp.diag(0, sg ** 2)
S1 = sp.diag(sg ** 2 / (2 * ga * wm ** 2), sg ** 2 / (2 * ga))
assert zero(A1 * S1 + S1 * A1.T + aa)
assert M([[0, sg], [sg, -ga * sg]]).rank() == 2 and zero((A1 * M([0, sg])) - M([sg, -ga * sg]))
G, a, S0 = rng.standard_normal((3, 3)), spd(3), spd(3)
G -= (np.linalg.eigvals(G).real.max() + 0.3) * np.eye(3)
Sg = lambda q: expm(q * G) @ S0 @ expm(q * G.T) + quad_vec(lambda z: expm(z * G) @ a @ expm(z * G.T), 0, q, epsabs=1e-12)[0]
assert near((Sg(1 + 1e-4) - Sg(1 - 1e-4)) / 2e-4, G @ Sg(1) + Sg(1) @ G.T + a, 1e-6)
for _ in range(20):
    Z = rng.standard_normal((3, 3)) * 3
    G = (-a / 2 + Z - Z.T) @ np.linalg.inv(S0)
    assert near(G @ S0 + S0 @ G.T + a, 0 * a) and np.linalg.eigvals(G).real.max() < 0
for ta in (0.5, 1.0, 2.0):  # D1(4) 1 つの τ では A が決まらない例
    Jc = np.array([[0, 1], [-1, 0.]])
    pair = [-np.eye(2) + cv * Jc for cv in (1.0, 1.0 + 2 * np.pi / ta)]
    assert all(near(G + G.T + 2 * np.eye(2), np.zeros((2, 2))) for G in pair) and near(expm(ta * pair[0]), expm(ta * pair[1]))
    assert not near(expm(0.3 * ta * pair[0]), expm(0.3 * ta * pair[1]), 1e-2)  # ほかの時間差では違う
# D2(3) p^+q^<1 なら (p^,q^) で最大。p^+q^>=1 なら k とともに上限へ近づき、達成されない（Δ=1）
l2 = lambda N, pp, qq: N[0][1] * np.log(pp) + N[0][0] * np.log(1 - pp) + N[1][0] * np.log(qq) + N[1][1] * np.log(1 - qq)
N = [[7, 3], [2, 8]]
for _ in range(300):
    pp, qq = rng.random(2)
    assert pp + qq >= 1 or l2(N, pp, qq) <= l2(N, 0.3, 0.2)
fr = np.linspace(0, 1, 200001)[1:-1]
for N in ([[3, 7], [6, 4]], [[1, 9], [9, 1]], [[4, 6], [4, 6]]):
    prof = [l2(N, fr * z, (1 - fr) * z).max() for z in (1 - np.exp(-np.array([1, 3, 10, 30.])))]
    top = l2(N, fr, 1 - fr).max()
    assert all(np.diff(prof) > 0) and prof[0] < top - 0.1 and abs(prof[-1] - top) < 1e-8
assert round(l2([[3, 7], [6, 4]], fr, 1 - fr).max(), 3) == -13.763
# D2(4) n=3 の例：割合の行列は生成行列の指数関数でないが、最尤推定量は q13=0 の境界にある
Ph = np.array([[0.6, 0.399, 0.001], [0.2, 0.6, 0.2], [0.1, 0.3, 0.6]])
ev, off = np.linalg.eigvals(Ph), [(i, j) for i in range(3) for j in range(3) if i != j]
assert np.isreal(ev).all() and ev.min() > 0 and np.min(np.abs(np.diff(np.sort(ev)))) > 0.1 and f"{logm(Ph)[0, 2]:.3f}" == "-0.135"


def gen(xv):
    m = np.zeros((3, 3))
    for (i, j), val in zip(off, xv):
        m[i, j] = val
    return m - np.diag(m.sum(1))


nll = lambda xv: -1000 * np.sum(Ph * np.log(np.maximum(expm(gen(xv)), 1e-300)))
fits = [minimize(nll, rng.random(6) * 2, bounds=[(0, 50)] * 6, method="L-BFGS-B") for _ in range(6)]
fit = min(fits, key=lambda o: o.fun)
assert f"{fit.fun:.1f}" == "2579.5" and fit.x[1] == 0 and np.delete(fit.x, 1).min() > 0.05 and fit.x.max() < 1


def row_kl(pr, xv):
    """q・xv=0 となる確率ベクトル q での KL(pr||q) の最小値。最小点は q=pr/(1+c xv)"""
    if xv.min() >= 0 or xv.max() <= 0:
        return np.inf
    lo, hi = -1 / xv.max() + 1e-13, -1 / xv.min() - 1e-13
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if np.sum(pr * xv / (1 + mid * xv)) > 0 else (lo, mid)
    return np.sum(pr * np.log(1 + lo * xv))


# det P=0 の確率行列（P xv=0 となる xv がある）での -ℓ の最小値。xv は球面の上を探す
sph = lambda o: np.array([np.cos(o[0]), np.sin(o[0]) * np.cos(o[1]), np.sin(o[0]) * np.sin(o[1])])
sing = lambda o: -1000 * np.sum(Ph * np.log(Ph)) + 1000 * sum(row_kl(pr, sph(o)) for pr in Ph)
starts = sorted((sing((o1, o2)), o1, o2) for o1 in np.linspace(0.01, 3.13, 24) for o2 in np.linspace(0, 6.28, 48))[:4]
smin = min(minimize(sing, o[1:], method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-9}).fun for o in starts)
assert f"{smin:.1f}" == "2612.9"
# 探索によらない下界。ピンスカーの不等式より KL の和は 2|Ph xv|^2/(max xv - min xv)^2 以上。xv=m1+e_hi+z e_mid（0<=z<=1）と正規化する
zz = np.linspace(0, 1, 2001)
low = min(np.sum((bv - bv.mean(0)) ** 2, axis=0).min() for i, j in off for bv in [Ph[:, [i]] + zz * Ph[:, [j]]])
assert -1000 * np.sum(Ph * np.log(Ph)) + 2000 * low > fit.fun + 15
for pp, qq in [(0.2, 0.5), (0.6, 0.3), (0.05, 0.05)]:
    De = 0.7
    kk = -log(1 - pp - qq) / De
    g2 = np.array([[-pp, pp], [qq, -qq]]) * kk / (pp + qq)
    assert near(expm(De * g2), [[1 - pp, pp], [qq, 1 - qq]])
q0 = np.array([[-1.1, 0.7, 0.4], [0.2, -0.5, 0.3], [0.6, 0.9, -1.5]])
N = rng.integers(1, 50, (3, 3))
ll = lambda m: np.sum(N * np.log(expm(0.8 * m)))
for i in range(3):
    for j in range(3):
        if i != j:
            Ed = np.zeros((3, 3))
            Ed[i, j], Ed[i, i] = 1, -1
            assert near(np.sum(N / expm(0.8 * q0) * expm_frechet(0.8 * q0, 0.8 * Ed, compute_expm=False)), diff_dir(ll, q0, Ed), 1e-7)

print("第10章: すべての検算が一致")
