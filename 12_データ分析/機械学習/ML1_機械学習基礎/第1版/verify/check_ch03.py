"""第3章の数値・恒等式・反例・演習の解答の確認。
符号の組合せの総当たり、別の最適化法（正負に分けた2次計画）、数値積分、sympy の厳密計算で確かめる。
不一致があれば assert で非0終了する。"""
import itertools

import numpy as np
import sympy as sp
from scipy import integrate, optimize, stats

rng = np.random.default_rng(3)
close = lambda a, b, tol=1e-8: np.testing.assert_allclose(a, b, rtol=tol, atol=tol)
A_ = lambda *v: np.array(v, float)
l1 = lambda v: np.abs(v).sum()
soft = lambda z, t: np.sign(z) * np.maximum(np.abs(z) - t, 0.0)


def obj(C, c, b, lam, lam2=0.0):
    return -c @ b + 0.5 * b @ C @ b + lam * l1(b) + 0.5 * lam2 * (b @ b)


def is_kkt(C, c, b, lam, tol=1e-9):
    g = c - C @ b
    nz = b != 0
    return bool(np.all(np.abs(g[nz] - lam * np.sign(b[nz])) <= tol) and np.all(np.abs(g[~nz]) <= lam + tol))


def solve(C, c, lam):
    """符号の組合せを総当たりする（C は正定値）。解がちょうど1つであることも確かめる。"""
    p, sols = len(c), []
    for sg in itertools.product([-1, 0, 1], repeat=p):
        sg = np.array(sg, float)
        A = sg != 0
        b = np.zeros(p)
        if A.any():
            b[A] = np.linalg.solve(C[np.ix_(A, A)], c[A] - lam * sg[A])
        if np.all(b[A] * sg[A] > 0) and is_kkt(C, c, b, lam):
            sols.append(b)
    assert len(sols) == 1
    return sols[0]


def qp(X, y, lam, lam2=0.0):
    """b=u-v に分けて滑らかな問題として解く（KKT 条件を使わない）。"""
    n, p = X.shape
    C, c = X.T @ X / n + lam2 * np.eye(p), X.T @ y / n
    f = lambda w: obj(C, c, w[:p] - w[p:], 0) + lam * w.sum()
    def gr(w):
        g = C @ (w[:p] - w[p:]) - c
        return np.r_[g, -g] + lam
    w = optimize.minimize(f, np.zeros(2 * p), jac=gr, bounds=[(0, None)] * (2 * p), method="L-BFGS-B",
                          options=dict(ftol=1e-15, gtol=1e-11, maxiter=5000)).x
    return w[:p] - w[p:]


def cd(C, c, lam, b=None, sweeps=5000, track=None):
    b = np.zeros(len(c)) if b is None else b.copy()
    for _ in range(sweeps):
        old = b.copy()
        for j in range(len(c)):
            z = c[j] - C[j] @ b + C[j, j] * b[j]
            before, bj = obj(C, c, b, lam), b[j]
            b[j] = soft(z, lam) / C[j, j]
            if track is not None:
                assert before - obj(C, c, b, lam) >= C[j, j] / 2 * (bj - b[j]) ** 2 - 1e-10
        if np.abs(b - old).max() < 1e-13:
            break
    return b


def gram2(r):
    return np.array([[1, r], [r, 1.0]])


# --- 図：菱形と円 ---
C, b0 = gram2(.4), A_(2, .6)
c = C @ b0
b = solve(C, c, 1.2)
close(b, [1.04, 0])
q = lambda v: (v - b0) @ C @ (v - b0)
close([np.sqrt(q(b) / 1.4), np.sqrt(q(b) / .6)], [1.1156, 1.7041], 1e-4)
t = np.linspace(0, 1.04, 20001)
edge = np.r_[np.c_[t, 1.04 - t], np.c_[t, t - 1.04], np.c_[-t, 1.04 - t], np.c_[-t, t - 1.04]]
vals = np.einsum("ij,jk,ik->i", edge - b0, C, edge - b0)
close(edge[vals.argmin()], b)
rid = lambda l: np.linalg.solve(C + l * np.eye(2), c)
r = rid(optimize.brentq(lambda l: np.linalg.norm(rid(l)) - 1.04, 0, 100))
close(r, [.930, .465], 1e-3)
close([np.sqrt(q(r) / 1.4), np.sqrt(q(r) / .6)], [.9555, 1.4595], 1e-4)

# --- 換算・存在・恒等式 ---
close(2 * 50 * 0.1, 10)
X, y = A_([1, 2]), A_(3)
F = lambda b: .5 * ((y - X @ b) ** 2).sum() + l1(b)
close(F(A_(0, 0)), 4.5)
close(F(A_(0, 1.25)), 1.375)
close(qp(X, y, 1.0), [0, 1.25], 1e-5)
close(X.T @ (y - X @ A_(0, 1.25)), [.5, 1])
close(X @ A_(3 - 2e6, 1e6), y)
a1, a2, a3, tt = sp.symbols("a1 a2 a3 t")
lhs = (a3 - (tt * a1 + (1 - tt) * a2)) ** 2
rhs = tt * (a3 - a1) ** 2 + (1 - tt) * (a3 - a2) ** 2 - tt * (1 - tt) * (a1 - a2) ** 2
assert sp.expand(lhs - rhs) == 0

# --- KKT・一意性・座標降下（乱数） ---
for n, p in [(8, 4), (4, 7)]:
    X, y = rng.standard_normal((n, p)), 2 * rng.standard_normal(n)
    C, c = X.T @ X / n, X.T @ y / n
    lmax = np.abs(c).max()
    assert is_kkt(C, c, np.zeros(p), lmax) and not is_kkt(C, c, np.zeros(p), lmax * .999)
    lam = .2 * lmax
    b = cd(C, c, lam, track=[])
    assert is_kkt(C, c, b, lam, 1e-7)
    close(X @ b, X @ qp(X, y, lam), 1e-4)
    close(X @ b, X @ cd(C, c, lam, rng.standard_normal(p)), 1e-6)
    for _ in range(20):
        o = b + rng.standard_normal(p)
        assert obj(C, c, o, lam) - obj(C, c, b, lam) >= ((X @ (o - b)) ** 2).sum() / (2 * n) - 1e-9
    # 拡大データ
    l2 = .3
    be = qp(X, y, lam, l2)
    Xa, ya = np.vstack([X, np.sqrt(n * l2) * np.eye(p)]), np.r_[y, np.zeros(p)]
    close(cd(Xa.T @ Xa / (n + p), Xa.T @ ya / (n + p), lam * n / (n + p)), be, 1e-4)
    for j, k in itertools.combinations(range(p), 2):
        assert abs(be[j] - be[k]) <= np.linalg.norm(X[:, j] - X[:, k]) * np.linalg.norm(y) / (n * l2) + 1e-6

C, c = gram2(.5), A_(3, 2.5)
close(solve(C, c, 1), [5 / 3, 2 / 3])
close(solve(C, c, 2), [1, 0])
close(c - C @ A_(1, 0), [2, 2])
close(soft(c, 1), [2, 1.5])
close(cd(C, c, 1, sweeps=1), [2, .5])
close(cd(C, c, 1, sweeps=2), [1.75, .625])
f = lambda t: (t**2 - 4) ** 2 / 8 + abs(t)
close([f(0), f(1.8)], [2, 1.8722])
f2 = lambda t: (t**2 - 1) ** 2 + .5 * abs(t)
m = optimize.minimize_scalar(f2, bounds=(0, 2), method="bounded").x
assert m > .5 and f2(m) < f2(0) and f2(m) == f2(-m)
C1 = np.ones((2, 2))
assert is_kkt(C1, A_(2, 2), A_(1, 0), 1) and is_kkt(C1, A_(2, 2), A_(0, 1), 1)
close(soft(A_(-3, .5), 1), [-2, 0])
close(obj(np.ones((3, 3)), A_(3, 3, 3), A_(2, 2, 2), 1), 6)
close(obj(np.ones((3, 3)), A_(3, 3, 3), A_(2, 0, 0), 1), -2)
grid = np.linspace(-3, 3, 6001)
close(grid[np.argmin(.5 * (grid - 1) ** 2 + .5 + 2 * np.abs(grid))], 0)
close(grid[np.argmin((grid - 1) ** 2)], 1)

# --- 同じ列と Elastic Net ---
x = rng.standard_normal(10)
x *= np.sqrt(10 / (x @ x))
y = 3 * x
Xd = np.c_[x, x]
for s_ in (0, .3, 1):
    assert is_kkt(Xd.T @ Xd / 10, Xd.T @ y / 10, A_(2 * s_, 2 - 2 * s_), 1)
assert not is_kkt(Xd.T @ Xd / 10, Xd.T @ y / 10, A_(3, -1), 1)
close(qp(Xd, y, 1, 1), [2 / 3, 2 / 3], 1e-4)
close(solve(gram2(.99), A_(2, 1.97), 1), [1, 0])
close(A_(2, 1.97) - gram2(.99) @ A_(1, 0), [1, .98])

# --- 誤差評価 ---
I2 = np.eye(2)
bs, w = A_(3, .0), A_(.5, -.5)
D = solve(I2, bs + w, 1) - bs
close([D @ D, l1(D)], [.25, .5])
bs, w = A_(1, 0), A_(0, 6)
bh = solve(I2, bs + w, 1)
D = bh - bs
close(D, [-1, 5])
close([D @ D, D @ D / 2, w @ D + l1(bs) - l1(bh)], [26, 13, 26])
bs, bh = A_(100, 0), A_(0, 99)
assert is_kkt(C1, C1 @ bs, bh, 1)
close([l1(bh - bs), (bh - bs) @ C1 @ (bh - bs)], [199, 1])
for _ in range(30):
    n, p = 30, 5
    X = rng.standard_normal((n, p))
    X /= np.sqrt((X**2).mean(0))
    bs = A_(2, -1, 0, 0, 0)
    e = .5 * rng.standard_normal(n)
    C, w = X.T @ X / n, X.T @ e / n
    lam = 2.05 * np.abs(w).max()
    bh = solve(C, C @ bs + w, lam)
    D = bh - bs
    L2, kap = D @ C @ D, np.linalg.eigvalsh(C)[0]
    assert L2 / 2 <= w @ D + lam * (l1(bs) - l1(bh)) + 1e-10
    assert L2 <= 3 * lam * l1(bs) and L2 <= 9 * 2 * lam**2 / kap and l1(D) <= 24 * lam / kap
    assert L2 / 2 + lam / 2 * l1(D) <= 2 * lam * l1(D[:2]) + 1e-10
    for a in (.2, .8):  # C1
        la = 1.01 * np.abs(w).max() / a
        D = solve(C, C @ bs + w, la) - bs
        assert l1(D[2:]) <= (1 + a) / (1 - a) * l1(D[:2]) + 1e-10
        assert D @ C @ D <= min(4 * (1 + a) ** 2 * 2 * la**2 / kap, 2 * (1 + a) * la * 3) + 1e-10
close(2.3026 * 2.3010, 5.298, 1e-3)
close(np.log(200), 5.298, 1e-3)
close(2 * np.sqrt(2 * np.log(200) / 100), .651, 1e-3)
tq = np.sqrt(2 * np.log(20))
close(tq, 2.448, 1e-3)
close(1 - 2 * stats.norm.sf(tq / 10), .19, 5e-3)
close(stats.norm.cdf([.24, .25]), [.5948, .5987], 1e-4)

# --- 変数選択 ---
close(solve(gram2(.5), gram2(.5) @ A_(2, 0), 1), [1, 0])
C3 = np.array([[1, 0, 2 / 3], [0, 1, 2 / 3], [2 / 3, 2 / 3, 1]])
assert np.linalg.eigvalsh(C3)[0] > 0
close(C3[2:, :2] @ np.linalg.solve(C3[:2, :2], A_(1, 1)), [4 / 3])
c3 = C3 @ A_(2, 2, 0)
close(solve(C3, c3, 1), [0, 0, 5 / 3])
close((c3 - C3 @ A_(0, 0, 5 / 3))[:2], [8 / 9] * 2)
for lam in np.linspace(.01, 1.99, 100):
    assert solve(C3, c3, lam)[2] > 0

# --- 偏り・自由度・被覆・事後 ---
def expect(fun, mu, pts):
    return integrate.quad(lambda z: fun(z) * stats.norm.pdf(z - mu), mu - 12, mu + 12, points=pts, limit=200)[0]


close([expect(lambda z: soft(z, 1), mu, [-1, 1]) - mu for mu in (1, 2, 5)], [-.61, -.92, -1.00], 5e-3)
close(expect(lambda z: (z - 1.3) * soft(z, 1), 1.3, [-1, 1]), stats.norm.sf(1 - 1.3) + stats.norm.cdf(-2.3), 1e-6)
e = A_(-1, 1)
close([np.mean(e * soft(e, .5)), np.mean(soft(e, .5) != 0)], [.5, 1])
close(stats.norm.sf([1.5, 1.96]), [.0668, .0250], 1e-4)


def cover(mu, t):
    G = lambda a: stats.norm.cdf(a - mu)
    seg = lambda a, b: G(b) - G(a) if b > a else 0.0
    return (seg(max(mu - 1.96, t), mu + 1.96) + seg(mu - 1.96, min(mu + 1.96, -t))) / (1 - G(t) + G(-t))


close([cover(0, 1.5), cover(0, 1), cover(1, 1.5), cover(0, 2)], [.626, .842, .901, 0], 1e-3)
dens = lambda t: np.exp(-(.5 - t) ** 2 / 2 - abs(t))
Zc = integrate.quad(dens, -15, 15, points=[0])[0]
close(integrate.quad(lambda t: t * dens(t), -15, 15, points=[0])[0] / Zc, .241, 1e-3)
close(max(grid, key=dens), 0)
m1 = integrate.quad(lambda t: stats.norm.pdf(t) * stats.norm.pdf(-t), -12, 12)[0]
close(stats.norm.pdf(0) / (stats.norm.pdf(0) + m1), .586, 1e-3)
close(4 * (2 * np.sqrt(2 * np.log(600) / 100)) ** 2, 2.05, 5e-3)

# --- 演習 ---
c = A_(30, -8, 12) / 20
close(np.abs(c).max(), 1.5)
close(solve(np.eye(3), c, .5), [1, 0, .1])
close(2 * 20 * .5, 20)
assert is_kkt(gram2(.6), A_(2, 1.3), A_(1.5, 0), .5) and not is_kkt(gram2(.6), A_(2, 1.3), A_(1.8, 0), .2)
close(A_(2, 1.3) - gram2(.6) @ A_(1.8, 0), [.2, .22])
C, c = np.array([[2, 1], [1, 1.]]), A_(4, 3)
close(cd(C, c, 1, sweeps=1), [1.5, .5])
close(cd(C, c, 1, sweeps=2), [1.25, .75])
close(solve(C, c, 1), [1, 1])
Xn = np.c_[x, -x]
for s_ in (0, .4, 1):
    assert is_kkt(Xn.T @ Xn / 10, Xn.T @ y / 10, A_(2 * s_, -2 + 2 * s_), 1)
close(qp(Xn, y, 1, 1), [2 / 3, -2 / 3], 1e-4)
close(10 / 12, 5 / 6)
psi = lambda t, z, l=1.: .5 * (z - t) ** 2 + (l**2 / 2 if t != 0 else 0)
for z, best in [(.5, 0), (1.5, 1.5), (-2, -2)]:
    close(min(grid, key=lambda t: psi(t, z)), best)
close(psi(0, 1), psi(1, 1))
close([psi(0, 0), psi(1, 0), psi(.5, 0)], [0, 1, 5 / 8])
xx, yy = A_(1, 2, 3, 4), A_(1, 3, 4, 8)
for sc, want in [(1, 1.4), (10, 2.12)]:
    xs = sc * xx
    res = optimize.minimize(lambda v: ((yy - v[0] - v[1] * xs) ** 2).sum() / 8 + v[1], [0, .1], method="SLSQP",
                            bounds=[(None, None), (0, None)], options=dict(ftol=1e-14)).x
    close(res[1] * sc, want, 1e-4)
    close(res[0], 4 - 2.5 * want, 1e-3)
close(11 / 5, 2.2)
for u, ok in [(.2, False), (.5, True)]:
    Cm = np.array([[1, u, .65], [u, 1, .65], [.65, .65, 1]])
    assert np.linalg.eigvalsh(Cm)[0] > 0
    eta = lambda s: (Cm[2:, :2] @ np.linalg.solve(Cm[:2, :2], s))[0]
    close(eta(A_(1, 1)), 1.3 / (1 + u))
    assert (abs(eta(A_(1, 1))) < 1) == ok
    close(eta(A_(1, -1)), 0)
C5 = np.array([[1, 1, 0], [1, 1, 0], [0, 0, 1.]])
close(A_(1, -1, 0) @ C5 @ A_(1, -1, 0), 0)
close(A_(0, 0, 1) @ C5 @ A_(0, 0, 1), 1)
assert is_kkt(C5, A_(0, 0, 4), A_(0, 0, 3), 1)
# C2
rho, bb, lam = .5, 1.0, .6
C = gram2(rho)
W = rng.multivariate_normal([0, 0], .25 * C, 4000)
cnt = 0
for w1, w2 in W:
    sol = solve(C, C @ A_(bb, 0) + A_(w1, w2), lam)
    ev = w1 > lam - bb and -(1 + rho) * lam <= w2 - rho * w1 <= (1 - rho) * lam
    assert ev == (sol[0] > 0 and sol[1] == 0)
    cnt += ev
sd = .5 * np.sqrt(1 - rho**2)
pr = stats.norm.sf((lam - bb) / .5) * (stats.norm.cdf((1 - rho) * lam / sd) - stats.norm.cdf(-(1 + rho) * lam / sd))
assert abs(cnt / 4000 - pr) < 4 * np.sqrt(pr * (1 - pr) / 4000)
# C3
c3 = A_(1, 1, 4 / 3)
s1, s2 = solve(C3, c3, .1), solve(C3, c3, .3)
close(s1, [.7, .7, .3])
close(s2, [.1, .1, .9])
close([l1(s1), l1(s2)], [1.7, 1.1])
close(np.linalg.eigvalsh(C3)[0], 1 - 2 * np.sqrt(2) / 3)
# --- 追加の小問と追加の記述 ---
# 演習 A1(4)(5)
close(2 * np.sqrt(5) * np.sqrt(2 * np.log(60) / 20), 2.86, 1e-3)
close(3 * 2 * stats.norm.sf(0.5 / np.sqrt(5 / 20)), 0.952, 1e-3)
# 演習 A2(3)
g = A_(2, 1.3) - gram2(.6) @ A_(1.5, 0)
assert list(np.flatnonzero(np.isclose(np.abs(g), .5))) == [0]
# 演習 B2(3)：どの z でも中点の凸不等式が破れる
for z in (-3, 0, .4, 1, 5):
    for lam in (.3, 1.3):
        psi = lambda t: .5 * (z - t) ** 2 + lam**2 / 2 * (t != 0)
        for h in (.1 * lam, lam, 1.4 * lam):
            close(psi(h / 2) - (psi(0) + psi(h)) / 2, lam**2 / 4 - h**2 / 8)
            assert psi(h / 2) > (psi(0) + psi(h)) / 2
# 演習 B4(4)
C = np.array([[1, .5, .65], [.5, 1, .65], [.65, .65, 1]])
assert np.linalg.eigvalsh(C)[0] > 0
close(C[2, :2] @ np.linalg.solve(C[:2, :2], np.ones(2)), 13 / 15)
close(solve(C, C @ A_(2, 2, 0), 1.0), [4 / 3, 4 / 3, 0])
# 定義の直後の例
close(solve(np.eye(1), A_(3), 1.0), [2])
# 選択後の区間（中心を T_1.5 に替えた場合）
close((stats.norm.sf(1.5) - stats.norm.sf(3.46)) / stats.norm.sf(1.5), .996, 1e-3)
close(stats.norm.cdf(3.46) - stats.norm.cdf(-.46), .677, 1e-3)

print("check_ch03: all passed")
