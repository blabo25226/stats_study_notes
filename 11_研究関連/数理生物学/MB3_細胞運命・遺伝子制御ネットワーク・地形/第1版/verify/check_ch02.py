"""第2章の本文と解答の数値・反例・恒等式の検算。不一致なら例外で非0終了する。

本文の式の写しを微分するだけにせず、総当たりのニュートン法、差分で作ったヤコビ行列の固有値、
常微分方程式の数値積分、数値積分（求積）で同じ値が出ることを確かめる。
"""
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq

from sim_ch02 import equilibria

rng = np.random.default_rng(0)
count = 0


def ok(cond, msg):
    global count
    count += 1
    assert cond, msg


def h(x, n=4):
    return x**n / (1 + x**n)


def F(z, a, b, n=4, c=0.0):
    u, v = z
    return np.array([a * h(u, n) + b / (1 + v**n) + c - u, a * h(v, n) + b / (1 + u**n) - v])


def jac(f, z, d=1e-6):
    z = np.array(z, float)
    return np.column_stack([(f(z + d * e) - f(z - d * e)) / (2 * d) for e in np.eye(len(z))])


def flow(f, z0, T, **kw):
    s = solve_ivp(lambda t, z: f(z), (0, T), z0, rtol=1e-10, atol=1e-12, **kw)
    assert s.success
    return s


def end(f, z0, T=80.0):
    return flow(f, z0, T).y[:, -1]


# ---- 対称な平衡点の固有値（差分ヤコビ行列） ----
for a, b, n in [(2, 2, 4), (1, 1, 4), (3, 3, 2), (0.5, 2, 3), (3, 1, 4), (0, 3, 2)]:
    G = lambda s: s - b - (a - b) * h(s, n)
    grid = np.linspace(1e-9, a + b + 1, 20001)
    idx = np.where(np.sign(G(grid[1:])) != np.sign(G(grid[:-1])))[0]
    if a <= b:
        ok(len(idx) == 1, "a<=b unique")
    for i in idx:
        s = brentq(G, grid[i], grid[i + 1], xtol=1e-14)
        dh = n * s**(n - 1) / (1 + s**n) ** 2
        pred = sorted([(a - b) * dh - 1, (a + b) * dh - 1])
        got = sorted(np.linalg.eigvals(jac(lambda z: F(z, a, b, n), [s, s])).real)
        ok(np.allclose(pred, got, atol=1e-6), ("lambda", a, b, n))
# 演習A1
J = jac(lambda z: F(z, 3, 3, 2), [3, 3])
ok(np.allclose(sorted(np.linalg.eigvals(J).real), [-1, -0.64], atol=1e-6), "A1")
ok(abs((2 * 2 * 4 * 8 / 17**2 - 1) - (-161 / 289)) < 1e-12, "-161/289")

# ---- 平衡点の総当たりと 4次式 ----
P2 = [1, -16, 98, -240, 161]
P1 = [1, -4, 8, 0, -4]
for m, P, ntot, nst in [(2, P2, 5, 3), (1, P1, 3, 2)]:
    e = equilibria(m, m, N=60)
    ok(len(e) == ntot and sum(s for *_, s in e) == nst, ("count", m, e))
    ds = sorted((u - v) / 2 for u, v, _ in e)
    w = [r.real for r in np.roots(P) if abs(r.imag) < 1e-10 and 0 < r.real < m * m]
    pred = sorted([0.0] + [s * np.sqrt(x) for x in w for s in (1, -1)])
    ok(np.allclose(ds, pred, atol=1e-7), ("roots", m, ds, pred))
    for u, v, _ in e:
        ok(abs(u + v - 2 * m) < 1e-8, "u+v=2m")
    for d in rng.uniform(-m, m, 200):
        w_ = d * d
        Q = 1 + (m + d) ** 4 + (m - d) ** 4 + (m * m - w_) ** 4
        phi = m * (h(m + d) - h(m - d)) - d
        ok(abs(phi + d * np.polyval(P, w_) / Q) < 1e-10, "phi=-dP/Q")
ok(np.polyval(P2, 1) == 4 and np.polyval(P2, 2) == -39 and np.polyval(P2, 4) == 1, "P values")
ok(np.polyval(P1, 0) == -4 and np.polyval(P1, 1) == 1, "P1 values")
# 固有値 -1 と phi'(d)
for u, v, _ in equilibria(2, 2, N=60):
    d = (u - v) / 2
    dh = lambda x: 4 * x**3 / (1 + x**4) ** 2
    got = sorted(np.linalg.eigvals(jac(lambda z: F(z, 2, 2), [u, v])).real)
    ok(np.allclose(got, sorted([-1, 2 * (dh(2 + d) + dh(2 - d)) - 1]), atol=1e-5), "eig reduce")
e2 = equilibria(2, 2, N=60)
A = max(e2, key=lambda p: p[0])
ok(abs(A[0] - 3.992) < 5e-4 and abs(A[1] - 0.008) < 5e-4, "diff state")
S = [p for p in e2 if not p[2] and p[0] > p[1]][0]
ok(abs(S[0] - 3.023) < 5e-4 and abs(S[1] - 0.977) < 5e-4, "saddle")
ev, V = np.linalg.eig(jac(lambda z: F(z, 2, 2), S[:2]))
i = int(np.argmin(ev.real))
ok(abs(ev[i] + 1) < 1e-5 and abs(max(ev.real) - 1.074) < 5e-4, "saddle eig")
ok(abs(V[1, i] / V[0, i] - 0.015467 / 1.021455) < 1e-4, "stable direction")
ok(abs(min(np.linalg.eigvals(jac(lambda z: F(z, 2, 2), A[:2])).real) + 1) < 1e-5, "A eig -1")
ok(abs(max(np.linalg.eigvals(jac(lambda z: F(z, 2, 2), A[:2])).real) + 0.992) < 5e-4, "A eig")
# 4個の安定な平衡点がある母数
ok(sum(s for *_, s in equilibria(3, 0.05, N=60)) == 4, "four stable")

# ---- m_-, m_+ とピッチフォーク（差分） ----
mm, mp = np.sqrt(np.sqrt(2) - 1), np.sqrt(np.sqrt(2) + 1)
ok(abs(mm - 0.644) < 5e-4 and abs(mp - 1.554) < 5e-4, "m±")
for m, sign3, signmu in [(mp, 1, -1), (mm, -1, 1)]:
    phi = lambda d, q: q * (h(q + d) - h(q - d)) - d
    s = 2e-2
    d1 = lambda q: (phi(1e-5, q) - phi(-1e-5, q)) / 2e-5
    d3 = (phi(2 * s, m) - 2 * phi(s, m) + 2 * phi(-s, m) - phi(-2 * s, m)) / (2 * s**3)
    y = m**4
    d3f = 2 * m * 24 * m * (5 * y * y - 10 * y + 1) / (1 + y) ** 4
    ok(abs(d1(m)) < 1e-8, "lambda- = 0")
    ok(np.sign(d3) == sign3 and abs(d3 - d3f) < 0.03 * abs(d3f), ("phi'''", d3, d3f))
    ok(np.sign(d1(m + 1e-4) - d1(m - 1e-4)) == signmu, "transversality")

# ---- 速度の方程式、補題、定理 ----
f = lambda z: F(z, 2.5, 1.3)
sol = flow(f, [0.2, 3.0], 4.0, dense_output=True)
for t in [0.3, 1.0, 2.5]:
    z = sol.sol(t)
    lhs = (f(sol.sol(t + 1e-4)) - f(sol.sol(t - 1e-4))) / 2e-4
    ok(np.allclose(lhs, jac(f, z) @ f(z), atol=1e-4), "velocity equation")
for _ in range(30):
    c = rng.uniform(-3, 3, 8)
    A_ = lambda t: np.array([[c[0] + c[1] * np.sin(t), abs(c[2] * np.sin(c[3] * t))],
                             [abs(c[4] * np.cos(c[5] * t)), c[6] + c[7] * np.cos(t)]])
    s = solve_ivp(lambda t, z: A_(t) @ z, (0, 3), [1.0, 0.0], rtol=1e-10, atol=1e-13)
    ok(s.y.min() > -1e-9, "cooperative linear system stays nonnegative")
for a, b in [(2, 2), (1, 1), (3, 0.05), (1, 3), (3, 1)]:
    eq = equilibria(a, b, N=60)
    for z0 in rng.uniform(0.01, a + b + 1, (20, 2)):
        z = end(lambda z: F(z, a, b), z0, 200)
        ok(min(np.hypot(*(z - p[:2])) for p in eq) < 1e-4, ("converges", a, b, z0, z))

# ---- 定理(不安定な前駆状態) ----
for a, b in [(0, 3), (1, 1), (1, 3), (0.5, 2)]:
    for _ in range(10):
        v0 = rng.uniform(0.01, 3)
        z = end(lambda z: F(z, a, b), [v0 + 0.01, v0], 300)
        ok(z[0] - z[1] > 0.1, "u>v goes to asymmetric")

# ---- 例題と演習B1 ----
g = lambda z: F(z, 2, 2)
ok(abs(g([3.5, 0.5])[0] - 0.369) < 5e-4 and abs(g([3.5, 0.5])[1] + 0.369) < 5e-4, "reidai 1")
ok(np.all(g([5, 0.2]) < 0) and np.all(g([1, 0.05]) > 0), "reidai 2,3")
for p in [(3.5, 0.5), (5, 0.2), (1, 0.05), (3.9, 0.1)]:
    ok(np.allclose(end(g, p), A[:2], atol=1e-6), ("basin", p))
ok(abs(g([3.9, 0.1])[0] - 0.0912) < 1e-4 and g([3.9, 0.1])[1] < 0, "B1")

# ---- 演習A3（n=1）, B3 ----
for m in [0.1, 1, 5, 30]:
    for z0 in rng.uniform(0.01, 2 * m, (5, 2)):
        ok(np.allclose(end(lambda z: F(z, m, m, 1), z0, 600), [m, m], atol=1e-6), "A3")
pc = lambda d, c: 2 * (h(2 + c / 2 + d) - h(2 + c / 2 - d)) + c / 2 - d
ok(abs(pc(-2, 0.35) - 0.183) < 5e-4 and abs(pc(-1.65, 0.35) + 0.024) < 5e-4, "B3 signs")


def roots_c(c):
    s = 2 + c / 2
    d = np.linspace(-s, s, 40001)
    y = pc(d, c)
    return d[np.where(np.sign(y[1:]) != np.sign(y[:-1]))[0]]


ok((roots_c(0.374) < 0).sum() == 2 and (roots_c(0.376) < 0).sum() == 0, "c_sn=0.375")
ok((roots_c(0.4) > 0).all() and (roots_c(4.0) > 0).all(), "only u>v")
for z0 in [(0.1, 4), (2, 2)]:
    z = end(lambda z: F(z, 2, 2, c=0.35), z0, 200)
    ok(abs(z[0] + z[1] - 4.35) < 1e-6, "B3 sum")

# ---- 3成分の周期解 ----
mu, nu = 0.5, 1.5
ml = lambda x: x * (1 - x - mu * np.roll(x, -1) - nu * np.roll(x, -2))
x0 = np.array([0.5, 0.3, 0.2])
cross = lambda t, z: z[0] - 0.5
cross.direction = -1
s = solve_ivp(lambda t, z: ml(z), (0, 200), x0, events=cross, rtol=1e-11, atol=1e-13)
te = s.t_events[0][s.t_events[0] > 1]
ok(len(te) > 2 and np.allclose(s.y_events[0][-1], s.y_events[0][-2], atol=1e-6), "periodic")
ok(np.allclose(s.y.sum(0), 1, atol=1e-7) and np.ptp(s.y.prod(0)) < 1e-7, "S=1, P const")
J = jac(ml, [1 / 3] * 3)
ok(np.all(J - np.diag(np.diag(J)) <= 0), "competitive")

# ---- 曲げた境目 ----
sysA = lambda z: np.array([z[0] - z[0] ** 3, -z[1]])
sysB = lambda z: np.array([(z[0] - z[1] ** 2 / 2) - (z[0] - z[1] ** 2 / 2) ** 3 - z[1] ** 2, -z[1]])
for p in [(-1, 0), (0, 0), (1, 0)]:
    ok(np.allclose(sysB(np.array(p, float)), 0), "same equilibria")
    ok(np.allclose(jac(sysA, p), jac(sysB, p), atol=1e-6), "same Jacobian")
ok(np.allclose(end(sysA, [0.5, 1.5], 40), [1, 0], atol=1e-6), "A")
ok(np.allclose(end(sysB, [0.5, 1.5], 40), [-1, 0], atol=1e-6), "B")
for z0 in rng.uniform(-2, 2, (60, 2)):
    z = end(sysB, z0, 60)
    s_ = z0[0] - z0[1] ** 2 / 2
    if abs(s_) > 1e-3:
        ok(abs(z[0] - np.sign(s_)) < 1e-6, "basin B")


# ---- 障壁 ----
def Urho(x, rho):
    return quad(lambda z: rho(z) * (z**3 - z), 0, x)[0]


q = lambda x: x * x * (x * x - 1) ** 2
for c in [1, 5, 10]:
    rho = lambda x: 1 + c * q(x)
    ok(abs(Urho(0, rho) - Urho(-1, rho) - (0.25 + c / 40)) < 1e-10, "barrier")
ok(abs(np.exp(2.5) - 12.18) < 0.01 and abs(2.7183 * 2.7183 * 1.6487 - 12.18) < 0.01, "A4")


def mfpt(c, eps):
    D = eps / 2
    xs = np.linspace(-1.6, 0.5, 400001)
    drift = -(1 + c * q(xs)) * (xs**3 - xs)
    dx = xs[1] - xs[0]
    U = -np.concatenate([[0], np.cumsum((drift[1:] + drift[:-1]) / 2) * dx])
    U -= U[np.searchsorted(xs, -1.0)]
    w = np.exp(-U / D)
    inner = np.concatenate([[0], np.cumsum((w[1:] + w[:-1]) / 2) * dx])
    out = np.exp(U / D) * inner
    i = np.searchsorted(xs, -1.0)
    return np.sum((out[i + 1:] + out[i:-1]) / 2) * dx / D


errs = []
for eps in [0.08, 0.04, 0.02]:
    r = mfpt(2, eps) / mfpt(0, eps) / np.exp(2 / (20 * eps))
    errs.append(abs(r - 1))
ok(errs[0] > errs[1] > errs[2] and errs[2] < 0.05, ("ratio -> exp(c/20eps)", errs))

# ---- 演習C2 ----
dU = lambda c: quad(lambda z: np.exp(c * q(z)) * (z**3 - z), -1, 0)[0]
vals = [dU(c) for c in [-2000, -100, -10, 0, 10, 100]]
ok(all(x < y for x, y in zip(vals, vals[1:])) and vals[0] < 0.01 and vals[-1] > 100, "C2")
ok(abs(max(q(np.linspace(-1, 0, 100001))) - 4 / 27) < 1e-8, "4/27")

# ---- サドルノードの通り抜け ----
muc = 2 / (3 * np.sqrt(3))
ok(abs(muc - 0.385) < 5e-4, "mu_c")


def delay(r):
    ev = lambda t, x: x[0] - 0.0
    ev.terminal = True
    s = solve_ivp(lambda t, x: x - x**3 + r * t, (0, 2 / r), [-1.0], events=ev,
                  rtol=1e-10, atol=1e-12, method="LSODA")
    return r * s.t_events[0][0] - muc


ratio = delay(8e-5) / delay(1e-5)
ok(abs(ratio - 4) < 0.4, ("r^(2/3)", ratio))

# ---- 演習C1 ----
lv = lambda z: np.array([z[0] * (1 - z[0] - 2 * z[1]), z[1] * (1 - z[1] - 2 * z[0])])
for z0 in rng.uniform(0.01, 2, (40, 2)):
    z = end(lv, z0, 300)
    ok(np.allclose(z, [1, 0] if z0[0] > z0[1] else [0, 1], atol=1e-5), "C1")
ok(np.allclose(sorted(np.linalg.eigvals(jac(lv, [1 / 3, 1 / 3])).real), [-1, 1 / 3], atol=1e-6), "C1 saddle")

# ---- 本文の小さな値 ----
dh1 = 4 / 2**2
ok(abs(2 * (2 * dh1 - 1) - 2) < 1e-12, "trace at (1,1)")
ok(abs(np.trace(jac(g, [1, 1])) - 2) < 1e-6, "trace fd")

# ---- 独立検証の指摘で足した主張 ----
def roots_m(m, c=0.0):
    s = m + c / 2
    d = np.linspace(-s, s, 200000)  # 偶数個にして d=0 を格子点にしない
    y = m * (h(s + d) - h(s - d)) + c / 2 - d
    return d[np.where(np.sign(y[1:]) != np.sign(y[:-1]))[0]]


# a=b=1.6：前駆状態と鞍点は c=0.02 ではあり、c=0.04 では消える。u<v の対は残る
r0, r1 = roots_m(1.6, 0.02), roots_m(1.6, 0.04)
ok(len(r0) == 5 and len(r1) == 3 and (r1 < 0).sum() == 2, "pre state saddle-node at m=1.6")
ok(len(roots_m(1.6, 0.028)) == 5 and len(roots_m(1.6, 0.034)) == 3, "c_sn about 0.03")
# a=b=2：c=20 まで前駆状態の続きが残る
for c in [0.5, 1, 2, 8, 20]:
    ok(len(roots_m(2, c)) == 3, ("a=b=2 branch", c))
# 境目の主要項 |c| = (4/3)(-lambda)^{3/2}/sqrt(3 c3)（m_+ の近くで比が 1 に近づく）
ratios = []
for dm in [0.005, 0.0005]:
    m = mp + dm
    y = m**4
    lam = 8 * y / (1 + y) ** 2 - 1
    c3 = m * 24 * m * (5 * y * y - 10 * y + 1) / (1 + y) ** 4 / 3
    lead = 4 / 3 * (-lam) ** 1.5 / np.sqrt(3 * c3)
    near = lambda c: (np.abs(roots_m(m, c)) < 0.8).sum()
    lo, hi = 0.0, 4 * lead
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if near(mid) == 3 else (lo, mid)
    ratios.append(lo / lead)
ok(abs(ratios[1] - 1) < abs(ratios[0] - 1) < 0.3 and abs(ratios[1] - 1) < 0.06, ("cusp", ratios))
# (H2) の a>b の例
G = lambda s: s - 1 - 0.5 * h(s)
dh4 = lambda x: 4 * x**3 / (1 + x**4) ** 2
ok(G(1.3) < 0 < G(1.4) and dh4(np.linspace(0, 10, 100001)).max() < np.sqrt(2), "a>b unique")
ok(abs(dh4(1.4) - 0.468) < 5e-4 and 2.5 * dh4(1.4) > 1, "a>b H3")
# 閾値 0.6m
for m in np.linspace(1, 2, 21):
    ok(max(roots_m(m)) > 0.6 * m, ("0.6m below outer root", m))
ok(1.2 > 1.023 and max(roots_m(1.51)) < 1.5 < max(roots_m(1.53)), "threshold 1.5 fails below 1.52")
# 反射壁つきの平均時間の指数（c<0）
def refl(c, eps):
    D = eps / 2
    xs = np.linspace(-2, 0.5, 100001)
    f_ = np.exp(c * xs**2 * (xs**2 - 1) ** 2) * (xs**3 - xs)
    dx = xs[1] - xs[0]
    U = np.concatenate([[0], np.cumsum((f_[1:] + f_[:-1]) / 2) * dx])
    U -= U[np.searchsorted(xs, -1.0)]
    w = np.exp(-U / D)
    inner = np.concatenate([[0], np.cumsum((w[1:] + w[:-1]) / 2) * dx])
    out = np.exp(U / D) * inner / D
    i = np.searchsorted(xs, -1.0)
    return np.sum((out[i + 1:] + out[i:-1]) / 2) * dx


dUm = quad(lambda z: np.exp(-3 * q(z)) * (z**3 - z), -1, 0)[0]
e_ = [abs(eps * np.log(refl(-3, eps)) - 2 * dUm) for eps in [0.04, 0.02, 0.01]]
ok(e_[0] > e_[1] > e_[2] and e_[2] < 0.05, ("reflecting wall exponent", e_))

print(f"all {count} checks passed")
