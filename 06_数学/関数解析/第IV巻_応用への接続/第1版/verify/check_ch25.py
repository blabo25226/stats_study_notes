"""第25章の検算。本文の式を写すだけでなく、差分行列・直接の積分・別の式と突き合わせる。"""
import sys

import numpy as np
from scipy import integrate, linalg
from scipy.special import i0

n_fail = 0
n_ok = 0


def chk(name, a, b, tol=1e-8):
    global n_fail, n_ok
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.all(np.abs(a - b) <= tol * np.maximum(1, np.abs(b)))
    n_ok += bool(ok)
    n_fail += not ok
    if not ok:
        print("FAIL", name, a, b)


def stat(Q):
    n = len(Q)
    A = np.vstack([Q.T, np.ones(n)])
    return np.linalg.lstsq(A, np.r_[np.zeros(n), 1], rcond=None)[0]


def solve(Q, f, pi):
    """-Q phi = f, pi(phi)=0"""
    n = len(Q)
    A = np.vstack([-Q, pi])
    return np.linalg.lstsq(A, np.r_[f, 0], rcond=None)[0]


def avar(Q, f):
    pi = stat(Q)
    f = f - pi @ f
    return 2 * np.sum(pi * f * solve(Q, f, pi))


def avar_time(Q, f):
    """別法: 2 int_0^T <e^{tQ}f,f>"""
    pi = stat(Q)
    f = f - pi @ f
    w, V = np.linalg.eig(Q)
    c = np.linalg.solve(V, f)
    coef = (pi * f) @ V * c
    m = np.abs(w) > 1e-9
    return float(np.real(2 * np.sum(coef[m] / (-w[m]))))


two = lambda a, b: np.array([[-a, a], [b, -b]], float)
# 例題と A1
r1, r2 = 1.7, 0.6
f = np.array([r1, -r2]) / (r1 + r2)
phi = solve(two(r1, r2), f, stat(two(r1, r2)))
chk("reidai diff", phi[0] - phi[1], 1 / (r1 + r2))
chk("A1", avar(two(2, 3), np.array([1.0, 0])), 0.096)
chk("A1 time", avar_time(two(2, 3), np.array([1.0, 0])), 0.096)


# 円周: 中心差分 (周期)
def circle(n, D, c, L=2 * np.pi):
    h = L / n
    I = np.eye(n)
    P = np.roll(I, 1, axis=1)
    return D * (P + P.T - 2 * I) / h**2 + c * (P - P.T) / (2 * h)


n = 600
x = 2 * np.pi * np.arange(n) / n
for D, c in [(1.0, 0.0), (0.7, 1.3), (2.0, -3.0)]:
    Q = circle(n, D, c)
    chk("circle cos", avar(Q, np.cos(x)), D / (D**2 + c**2), 2e-4)
    chk("circle cos2 (A3)", avar(Q, np.cos(2 * x)), D / (4 * D**2 + c**2), 5e-4)
    phi = solve(Q, np.cos(x), np.ones(n) / n)
    chk("eq25-circle", phi, (D * np.cos(x) - c * np.sin(x)) / (D**2 + c**2), 5e-4)
# B3: Abel 極限 (求積)
for r in [0.3, 0.05]:
    cc, x0 = 1.4, 0.8
    val = integrate.quad(lambda t: np.exp(-r * t) * np.cos(x0 + cc * t), 0, 800, limit=2000)[0]
    chk("B3", val, (r * np.cos(x0) - cc * np.sin(x0)) / (r * r + cc * cc), 1e-6)

# OU: 求積と差分
th, sg = 0.8, 1.3
v = sg**2 / (2 * th)
xs, ws = np.polynomial.hermite_e.hermegauss(60)
ws = ws / ws.sum()
X = xs * np.sqrt(v)
chk("A2 Ef2", np.sum(ws * (X**3 - 3 * v * X) ** 2), 6 * v**3)
chk("A2 two", sg**2 * np.sum(ws * ((3 * X**2 - 3 * v) / (3 * th)) ** 2), 4 * v**3 / th)
chk("reidai x2", sg**2 * np.sum(ws * (X / th) ** 2), sg**4 / (2 * th**3))
chk("reidai x", 2 * np.sum(ws * X * X) / th, sg**2 / th**2)
for t in [0.5, 3, 20]:
    var = 2 * integrate.quad(lambda u: (t - u) * v * np.exp(-th * u), 0, t)[0]
    chk("B2", var, 2 * v / th * (t - (1 - np.exp(-th * t)) / th))


# 周期拡散: 出生死滅の近似(詳細釣り合い)の行列で有効拡散係数
def periodic(n, Phi, D=1.0, ell=2 * np.pi):
    h = ell / n
    x = h * np.arange(n)
    up = D / h**2 * np.exp(-(Phi(x + h / 2) - Phi(x)))
    dn = D / h**2 * np.exp(-(Phi(x - h / 2) - Phi(x)))
    Q = np.zeros((n, n))
    for i in range(n):
        Q[i, (i + 1) % n] += up[i]
        Q[i, i - 1] += dn[i]
        Q[i, i] -= up[i] + dn[i]
    return x, h, Q


Phi = lambda x: np.cos(x) + 0.5 * np.sin(2 * x)
dPhi = lambda x: -np.sin(x) + np.cos(2 * x)
av = lambda g: integrate.quad(g, 0, 2 * np.pi)[0] / (2 * np.pi)
Deff = 1.0 / (av(lambda x: np.exp(Phi(x))) * av(lambda x: np.exp(-Phi(x))))
x, h, Q = periodic(600, Phi)
pi = stat(Q)
b = -dPhi(x)
b = b - pi @ b
chi = solve(Q, b, pi)
chk("GK", 1 - np.sum(pi * chi * b), Deff, 2e-4)
# 半群の時間積分による別法
w, V = linalg.eigh(-(np.sqrt(pi)[:, None] * Q / np.sqrt(pi)[None, :]))
c = V.T @ (np.sqrt(pi) * b)
m = w > 1e-8
chk("GK spectral", 1 - np.sum(c[m] ** 2 / w[m]), Deff, 2e-4)
I = [1.0, 0.25, 0.015625, 1 / 2304, 1 / 147456]
chk("I0 series", sum(I), i0(1), 1e-6)
chk("I0 value", i0(1), 1.266066, 1e-6)
chk("ratio", 1 / i0(1) ** 2, 0.6239, 1e-4)
chk("D<=", float(Deff <= 1), 1)
for beta in [20.0, 60.0]:
    chk("C5", 1 / i0(beta) ** 2 / (2 * np.pi * beta * np.exp(-2 * beta)), 1, 0.4 / beta)

# 2次元の分離ポテンシャル (B5, thm:25-var): 2次元の行列で直接
n = 24
P1 = lambda x: 0.8 * np.cos(2 * np.pi * x)
P2 = lambda x: 0.5 * np.sin(2 * np.pi * x)
x1, _, Q1 = periodic(n, P1, ell=1.0)
x2, _, Q2 = periodic(n, P2, ell=1.0)
Q = np.kron(Q1, np.eye(n)) + np.kron(np.eye(n), Q2)
pi = np.kron(stat(Q1), stat(Q2))


def drift(P, x):
    e = 1e-6
    return -(P(x + e) - P(x - e)) / (2 * e)


xi = np.array([0.7, -1.2])
bb = (xi[0] * drift(P1, x1)[:, None] + xi[1] * drift(P2, x2)[None, :]).ravel()
bb -= pi @ bb
chi = solve(Q, bb, pi)
av1 = lambda g: integrate.quad(g, 0, 1)[0]
kap = [1 / (av1(lambda x: np.exp(P(x))) * av1(lambda x: np.exp(-P(x)))) for P in (P1, P2)]
chk("B5", np.sum(xi**2) - pi @ (chi * bb), xi[0] ** 2 * kap[0] + xi[1] ** 2 * kap[1], 1e-2)

# 隙間のない跳躍の例: レゾルベントを求積と閉じた式で
edges = np.r_[0, np.logspace(-9, 0, 30)]
gl, gw = np.polynomial.legendre.leggauss(40)
xg = np.concatenate([(a + e) / 2 + (e - a) / 2 * gl for a, e in zip(edges[:-1], edges[1:])])
wg = np.concatenate([(e - a) / 2 * gw for a, e in zip(edges[:-1], edges[1:])])
chk("quad", wg.sum(), 1)
for g in [lambda x: x * x - 2 * x / 3, lambda x: x - 0.5]:
    for r in [1e-1, 1e-3]:
        gv = g(xg)
        M = -np.tile(2 * xg * wg, (len(xg), 1)) * xg[:, None]
        M[np.diag_indices_from(M)] += r + xg
        u = np.linalg.solve(M, gv)
        val = np.sum(wg * u * gv)
        J = np.sum(wg * gv / (r + xg))
        K = np.sum(wg * xg / (r + xg))
        chk("resolvent formula", val, np.sum(wg * gv * gv / (r + xg)) + r * J**2 / K, 1e-6)
g = xg**2 - 2 * xg / 3
chk("B1 var", 2 * np.sum(wg * g**2 / xg), 1 / 18)
chk("B1 2<u,g>", 2 * np.sum(wg * (xg - 2 / 3) * g), 1 / 18)
g = xg**0.25 - 1.6 * xg
chk("kv example mean", np.sum(wg * g), 0, 1e-6)

# 線形の速い系
k = 1.3
for eps in [1e-2, 5e-3]:
    A = np.array([[0, -k], [1 / eps, -1 / eps]])
    x0, y0 = 1.0, 3.0
    err = max(abs(linalg.expm(A * t)[0] @ [x0, y0] - (x0 - eps * k * (y0 - x0)) * np.exp(-k * (1 + eps * k) * t))
              for t in [0.3, 1, 2])
    chk("linear err O(eps^2)", float(err < 20 * eps**2), 1)
    S = linalg.solve_continuous_lyapunov(A, -np.diag([0, 2 / eps]))
    chk("lyapunov", [S[0, 0], S[0, 1], S[1, 1]], [eps * k, 0, 1])

# 遺伝子: Beta の分散、B4
l0, l1, kp = 0.7, 1.9, 50.0
p, nu = l0 / (l0 + l1), l0 + l1
a, bbb = kp * l0, kp * l1
chk("beta var", a * bbb / ((a + bbb) ** 2 * (a + bbb + 1)), p * (1 - p) / (kp * nu + 1))
chk("B4", avar(two(kp * l0, kp * l1), np.array([0.0, 1])), 2 * p * (1 - p) / (kp * nu))

# 線形応答: 2状態 (B6) と一般の有限鎖 (thm:25-response の恒等式)
r1, r2, d = 1.1, 2.3, 1e-6
chk("B6", (stat(two(r1 + d, r2))[1] - stat(two(r1, r2))[1]) / d, r2 / (r1 + r2) ** 2, 1e-5)
rng = np.random.default_rng(25)


def rand_gen(n):
    Q = rng.random((n, n))
    np.fill_diagonal(Q, 0)
    np.fill_diagonal(Q, -Q.sum(1))
    return Q


Q, R = rand_gen(6), rand_gen(6)
pi = stat(Q)
g = rng.random(6)
phi = solve(Q, g - pi @ g, pi)
for d in [0.05, 0.2]:
    pd = stat(Q + d * R)
    chk("resp identity", pd @ g - pi @ g, d * pd @ (R @ phi))

# C1: 対称化は分散を減らさない
for _ in range(200):
    Q = rand_gen(5)
    pi = stat(Q)
    Qs = np.diag(1 / pi) @ Q.T @ np.diag(pi)
    fv = rng.normal(size=5)
    chk("C1", float(avar(Q, fv) <= avar((Q + Qs) / 2, fv) + 1e-10), 1)
    chk("avar two ways", avar(Q, fv), avar_time(Q, fv), 1e-7)

# C2: Var Z_t
for eps in [0.5, 0.1]:
    t = 1.3
    val = 2 / eps**2 * integrate.quad(lambda u: (t - u) * np.exp(-u / eps**2), 0, t, points=[min(t, 10 * eps**2)])[0]
    chk("C2", val, 2 * t - 2 * eps**2 * (1 - np.exp(-t / eps**2)))

# C4
for r in [0.5, 2.0]:
    chk("C4", avar(two(r, r), np.array([1.0, -1])), 1 / r)

# 反例 cex:25-bdry: 反射壁。連鎖の近似では phi=x の -2<phi,L phi> は壁の項を含み 1 に近づく
n = 400
h = 1 / n
x = h * (np.arange(n) + 0.5)
Q = np.zeros((n, n))
for i in range(n - 1):
    Q[i, i + 1] = Q[i + 1, i] = 0.5 / h**2
np.fill_diagonal(Q, -Q.sum(1))
Lphi = Q @ x
chk("bdry interior Lphi=0", Lphi[1:-1], np.zeros(n - 2), 1e-6)
chk("bdry term", -2 * np.mean(x * Lphi), 1, 1e-2)

# thm:25-response の後の例（一様な引き直し）: 格子で定常分布を直接解いて主要項と比べる
n = 200
x = (np.arange(n) + 0.5) / n
b_, g_ = np.sin(3 * x) + x, x**2
lead = -np.mean(b_ * (g_ - g_.mean()))
for d in [1e-4, -1e-4]:
    Q = (1 + d * b_)[:, None] * (np.full((n, n), 1 / n) - np.eye(n))
    chk("redraw response", (stat(Q) @ g_ - g_.mean()) / d, lead, 1e-4)

# thm:25-initial の後の例: N(m, s^2) の密度が L^2(N(0,v)) に入る条件 s^2 < 2v
v, m, s = 1.0, 0.7, 1.2
l2 = integrate.quad(lambda y: np.exp(-(y - m)**2 / s**2 + y**2 / (2 * v)) * np.sqrt(2 * np.pi * v)
                    / (2 * np.pi * s**2), -60, 60)[0]
closed = np.sqrt(v) / s**2 * np.sqrt(1 / (2 * (1 / s**2 - 1 / (2 * v)))) * np.exp(-m**2 / s**2 + m**2 / s**4 / (1 / s**2 - 1 / (2 * v)))
chk("initial density L2", l2, closed, 1e-6)

# 演習 D3 の手引き: U=cos x、エルミート関数とフーリエ級数で -L phi = v を解き、大きい摩擦の値を見る
def kramers(gam, K=12, N=12):
    ks = np.arange(-K, K + 1)
    nk = len(ks)
    dx = np.diag(1j * ks)
    up = np.zeros((nk, nk))  # exp(ix) を掛ける行列
    for i in range(nk - 1):
        up[i + 1, i] = 1
    dU = -(up - up.T) / 2j  # U' = -sin x
    L = np.zeros((N * nk, N * nk), complex)
    for j in range(N):  # He_j(v)/sqrt(j!) の係数
        sl = slice(j * nk, (j + 1) * nk)
        L[sl, sl] += -gam * j * np.eye(nk)
        if j + 1 < N:
            nx = slice((j + 1) * nk, (j + 2) * nk)
            # v d_x - U' d_v
            L[nx, sl] += np.sqrt(j + 1) * dx
            L[sl, nx] += np.sqrt(j + 1) * (dx - dU)
    rhs = np.zeros(N * nk, complex)
    rhs[nk + K] = 1  # v = He_1
    phi = np.linalg.lstsq(-L, rhs, rcond=None)[0]
    y = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    w = np.exp(-np.cos(y))
    w /= w.mean()
    phi1 = np.exp(1j * np.outer(y, ks)) @ phi[nk:2 * nk]
    return float(np.mean(w * phi1).real)


chk("D3 large friction", 100 * kramers(100.0), 1 / i0(1)**2, 1e-3)

print(f"ok={n_ok} fail={n_fail}")
sys.exit(1 if n_fail else 0)
