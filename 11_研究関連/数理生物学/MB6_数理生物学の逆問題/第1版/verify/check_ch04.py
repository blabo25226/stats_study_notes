"""第4章の数値・恒等式・有限の反例の検算。不一致なら非0で終わる。
本文の式を別の方法（差分、数値積分、行列計算、格子探索）で確かめる。"""
import math
import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import norm

n_ok = 0


def ok(cond, msg):
    global n_ok
    assert cond, msg
    n_ok += 1


close = lambda a, b, tol=1e-6: np.allclose(a, b, rtol=tol, atol=tol)

# 4.1 経口投与の入れ替え
oral = lambda t, ka, ke, B: B * ka / (ka - ke) * (np.exp(-ke * t) - np.exp(-ka * t))
t = np.linspace(0.1, 12, 40)
ok(close(oral(t, 1, .2, 10), oral(t, .2, 1, 50)), "flip-flop")

# 反例 分散が母数による
y = np.array([1.0, 3.0])
nll = lambda th: np.sum((y - th) ** 2) / th ** 2 + 2 * len(y) * np.log(th)
th = minimize_scalar(nll, bounds=(.05, 20), method="bounded", options={"xatol": 1e-10}).x
ok(close(th, -1 + np.sqrt(6), 1e-6), "het MLE")
# 相関の反例
S = np.array([[1, .5], [.5, 1]])
Xc = np.array([[1.], [2.]])
for yy in ([1.0, 3.0], [-2.0, 0.7]):
    gls = np.linalg.solve(Xc.T @ np.linalg.solve(S, Xc), Xc.T @ np.linalg.solve(S, np.array(yy)))[0]
    ok(close(gls, yy[1] / 2), "GLS=y2/2")

# ガウス・ニュートンの例
mu = lambda th: 1 / (1 + th)
r3 = .8 - mu(3.)
X = -1 / (1 + 3.) ** 2
d = r3 / X
ok(close([mu(3.), r3, d, 3 + d], [.25, .55, -8.8, -5.8]), "GN step")
ok(abs(.8 - mu(-5.8)) > abs(r3), "full step worse")
ok(abs(.8 - mu(3 + d / 4)) < abs(r3) and close(3 + d / 4, .8), "quarter step better")

# 随伴法：非線形な2状態の系で、後ろ向き解法と中心差分を比べる
def f(t, x, p):
    a, b, c = p
    return [a * x[0] * (1 - x[0] / b), c * x[0] - x[1]]


fx = lambda x, p: np.array([[p[0] * (1 - 2 * x[0] / p[1]), 0], [p[2], -1]])
ft = lambda x, p: np.array([[x[0] * (1 - x[0] / p[1]), p[0] * x[0] ** 2 / p[1] ** 2, 0], [0, 0, x[0]]])
x0 = lambda p: np.array([.5 * p[2], 0.0])
Dx0 = np.array([[0, 0, .5], [0, 0, 0]])
tobs = [1.0, 2.0, 3.5]
data = np.array([[1.0, .5], [2.0, 1.5], [3.0, 3.0]])
tol = dict(rtol=1e-11, atol=1e-12)


def fwd(p):
    return solve_ivp(f, (0, tobs[-1]), x0(p), args=(p,), dense_output=True, **tol)


def J(p):
    sol = fwd(p).sol
    return sum(.5 * np.sum((data[i] - sol(ti)) ** 2) for i, ti in enumerate(tobs))


p0 = np.array([1.2, 4.0, 1.5])
sol = fwd(p0).sol
lam = np.zeros(2)
quad_ = np.zeros(3)
edges = [0.0] + tobs
for i in range(len(tobs), 0, -1):
    lam = lam + (sol(edges[i]) - data[i - 1])

    def back(s, z):
        x = sol(s)
        l = z[:2]
        return np.concatenate([-fx(x, p0).T @ l, -ft(x, p0).T @ l])

    z = solve_ivp(back, (edges[i], edges[i - 1]), np.concatenate([lam, np.zeros(3)]), **tol).y[:, -1]
    lam, quad_ = z[:2], quad_ + z[2:]
g_adj = Dx0.T @ lam + quad_
g_fd = np.array([(J(p0 + h) - J(p0 - h)) / 2e-5 for h in np.eye(3) * 1e-5])
ok(close(g_adj, g_fd, 1e-5), f"adjoint {g_adj} {g_fd}")

# 指数の減衰の例と演習
th, y1, y2, s = .7, .6, .2, 1.3
Jx = lambda q: ((y1 - np.exp(-q)) ** 2 + (y2 - np.exp(-2 * q)) ** 2) / (2 * s ** 2)
c1, c2 = -(y1 - np.exp(-th)) / s ** 2, -(y2 - np.exp(-2 * th)) / s ** 2
ok(close(-(c1 * np.exp(-th) + 2 * c2 * np.exp(-2 * th)), (Jx(th + 1e-6) - Jx(th - 1e-6)) / 2e-6), "ex adj")
# A2
th, y1, y2 = .9, 1.0, 3.0
Ja = lambda q: .5 * ((y1 - q) ** 2 + (y2 - 2 * q) ** 2)
ok(close((2 * th - y2) * 2 + (th - y1), (Ja(th + 1e-6) - Ja(th - 1e-6)) / 2e-6), "A2")
# B1
a, th, y0, y1 = 1.4, .6, 1.0, .5
Jb = lambda a, q: .5 * ((y0 - a) ** 2 + (y1 - a * np.exp(-q)) ** 2)
c1 = a * np.exp(-th) - y1
ok(close(a - y0 + c1 * np.exp(-th), (Jb(a + 1e-6, th) - Jb(a - 1e-6, th)) / 2e-6), "B1 a")
ok(close(-a * c1 * np.exp(-th), (Jb(a, th + 1e-6) - Jb(a, th - 1e-6)) / 2e-6), "B1 th")
# C1
th, yv = .8, .1
x2 = (1 - th / 2) ** 2
Jd = lambda q: .5 * ((1 - q / 2) ** 2 - yv) ** 2
ok(close(-(1 - th / 2) * (x2 - yv), (Jd(th + 1e-6) - Jd(th - 1e-6)) / 2e-6), "C1")

# 後ろ向きの再計算の不安定性
k, T, eps = 10.0, 2.0, 1e-10
xb = solve_ivp(lambda t, x: -k * x, (T, 0), [np.exp(-k * T) + eps], rtol=1e-12, atol=1e-16).y[0, -1]
ok(close(xb - 1, eps * np.exp(k * T), 1e-3), "backward instability")

# 定理4.x：RSS の分解と局所解
a, w0 = np.pi / 4, 1.2
C = 1 + 1 / np.sin(a)
ok(w0 >= a and w0 <= np.pi - a - 1 / (2 * C), "H2")
D = lambda v, n: np.cos(np.outer(np.atleast_1d(v), np.arange(1, n + 1))).sum(1)


def rss(w, n):
    i = np.arange(1, n + 1)
    return ((np.cos(w0 * i) - np.cos(np.outer(np.atleast_1d(w), i))) ** 2).sum(1)


n = 200
ws = np.linspace(.01, 3.13, 101)
ok(close(rss(ws, n), n + .5 * D(2 * w0, n) + .5 * D(2 * ws, n) - D(ws - w0, n) - D(ws + w0, n), 1e-8), "RSS id")
ks = [k for k in range(1, 100, 2) if (k + 2.5) * np.pi / (n + .5) <= 1 / (2 * C)]
ok(ks == [1, 3, 5, 7, 9], f"ks {ks}")
for k in ks:
    u = lambda j: (j + .5) * np.pi / (n + .5)
    g = w0 + np.linspace(u(k), u(k + 2), 2001)
    v = rss(g, n)
    i = v.argmin()
    ok(0 < i < len(g) - 1 and v[i] > 0 and v[i] < n + .5 - C and min(v[0], v[-1]) > n + .5 + C, f"interval {k}")


def nlocmin(v):
    return int(np.sum((v[1:-1] < v[:-2]) & (v[1:-1] < v[2:])))


grid = np.linspace(1e-4, np.pi - 1e-4, 40001)
counts = {m: nlocmin(rss(grid, m)) for m in (10, 60, 200)}
print("局所最小点の数（端を除く）", counts)
ok(counts == {10: 6, 60: 39, 200: 141}, "counts")
ok(nlocmin(rss(grid, 1)) == 1, "n=1")

# 多重狙い撃ち：振幅と位相を消したときの局所解の数（区間分け vs 1回）
n, L = 200, 20
i = np.arange(1, n + 1)
yo = np.cos(w0 * i)
g = np.linspace(a, np.pi - a, 6001)


def prof(w, idx):
    A = np.stack([np.cos(w * i[idx]), np.sin(w * i[idx])], 1)
    r = yo[idx] - A @ np.linalg.lstsq(A, yo[idx], rcond=None)[0]
    return r @ r


one = np.array([prof(w, slice(0, n)) for w in g])
seg = np.array([sum(prof(w, slice(j, j + L)) for j in range(0, n, L)) for w in g])
m1, ms = nlocmin(one), nlocmin(seg)
print("区間(a, pi-a)の局所最小点: 1回", m1, " 区間分け(L=20)", ms)
ok((m1, ms) == (49, 4), "shooting counts")

# 誤差モデルの例題
yv = np.array([40, 30, 12.5, 6.25])
w = 2.0 ** -np.arange(1, 5)
Aa = yv @ w / (w @ w)
Ssa = np.sum((yv - Aa * w) ** 2)
Am = np.exp(np.mean(np.log(yv / w)))
Ssm = np.sum((np.log(yv) - np.log(Am * w)) ** 2)
ok(abs(Aa - 88.7) < .05 and abs(Ssa - 82.6) < .1 and abs(Am - 98.98) < .01 and abs(Ssm - .0826) < .0003, f"{Aa} {Ssa} {Am} {Ssm}")
ll = lambda dens: -2 * np.sum(np.log(dens))
la = ll(norm.pdf(yv, Aa * w, np.sqrt(Ssa / 4)))
lm = ll(norm.pdf(np.log(yv), np.log(Am * w), np.sqrt(Ssm / 4)) / yv)
ok(abs((la - lm) - 4.73) < .05, f"diff {la - lm}")
ok(close(la - lm, 4 * np.log(Ssa / Ssm) - 2 * np.log(yv).sum()), "formula")
# 単位を変えても差は同じ
c = 1000.0
Ssa2 = np.sum((c * yv - c * Aa * w) ** 2)
ok(close(4 * np.log(Ssa2 / Ssm) - 2 * np.log(c * yv).sum(), la - lm), "units")
# 対数正規の平均
s2 = .25
mean = quad(lambda z: np.exp(np.sqrt(s2) * z) * norm.pdf(z), -12, 12)[0]
ok(close(mean, np.exp(s2 / 2)) and abs(mean - 1.13) < .005, "lognormal")

# 相関のある平均の分散
for n, rho in ((5, .6), (40, .9), (7, -.4)):
    Sig = rho ** np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    Rn = (1 + rho) / (1 - rho) - 2 * rho * (1 - rho ** n) / (n * (1 - rho) ** 2)
    ok(close(Sig.sum() / n, Rn), "Rn")
    one_ = np.ones(n)
    P = np.eye(n) - np.outer(one_, one_) / n
    ok(close(np.trace(P @ Sig) / (n - 1), (n - Rn) / (n - 1)), "E s2")
    Si = np.linalg.inv(Sig)
    den = one_ @ Si @ one_
    ok(close(1 / den, (1 + rho) / (2 + (n - 2) * (1 - rho))), "C2 var")
    wts = Si @ one_ / den
    expw = np.r_[1, np.full(n - 2, 1 - rho), 1] / (2 + (n - 2) * (1 - rho))
    ok(close(wts, expw), "C2 weights")
# 固定した期間の極限
dT, n = 10.0, 4000
rho = np.exp(-dT / n)
S = (1 + rho) / (1 - rho) - 2 * rho * (1 - rho ** n) / (n * (1 - rho) ** 2)
ok(abs(S / n - 2 * (dT - 1 + np.exp(-dT)) / dT ** 2) < 1e-4, "fixed T")
ok(abs(1 / (2 * (10 - 1 + np.exp(-10)) / 100) - 5.6) < .05, "B3")
ok(abs((1 + np.exp(-.1)) / (1 - np.exp(-.1)) - 20) < .05, "B3b")
# 例題 被覆率
r = np.exp(-.5)
cov = 2 * norm.cdf(1.96 * np.sqrt((1 - r) / (1 + r))) - 1
ok(abs(cov - .668) < .001, f"cov {cov}")

# 出生死滅過程の定常共分散を、打ち切った生成行列の行列指数で確かめる
from scipy.linalg import expm
k, dl, Nm = 2.0, .5, 40
Q = np.zeros((Nm + 1, Nm + 1))
for m in range(Nm + 1):
    if m < Nm:
        Q[m, m + 1] = k
    if m > 0:
        Q[m, m - 1] = dl * m
    Q[m, m] = -Q[m].sum()
mb = k / dl
pi = np.array([np.exp(-mb) * mb ** m / math.factorial(m) for m in range(Nm + 1)])
m_ = np.arange(Nm + 1)
for u in (.3, 1.0, 2.5):
    P = expm(Q * u)
    cv = pi @ (m_ * (P @ m_)) - mb ** 2
    ok(close(cv, mb * np.exp(-dl * u), 1e-8), "BD cov")

# 混ざった指数
al, be = 2.0, 2.0
M = lambda t: quad(lambda x: np.exp(-x * t) * x ** (al - 1) * be ** al * np.exp(-be * x), 0, np.inf)[0]
ok(close(M(2), .25) and close(M(8), 1 / 25), "gamma M")
ok(abs(-np.log(M(2)) / 2 - .69) < .005 and abs(-np.log(M(8)) / 8 - .40) < .005, "rates")
ok(abs(np.log(10) / 9 - .256) < .001, "B4")
# B5
Z = quad(lambda q: q * np.exp(-q), 0, np.inf)[0]
ok(close(Z, 1), "B5")
tp = lambda ph: np.exp(2 * ph - np.exp(ph))
m1_ = quad(lambda p: np.exp(p) * tp(p), -40, 6)[0] / quad(tp, -40, 6)[0]
wr = lambda ph: np.exp(ph - np.exp(ph))
m2_ = quad(lambda p: np.exp(p) * wr(p), -40, 6)[0] / quad(wr, -40, 6)[0]
ok(close(m1_, 2) and close(m2_, 1), "B5 means")
# A3, A4, B2
ok(abs(10 * np.exp(.25) - 12.84) < .005, "A3")
ok(close((4 * .5 + 8 * -.5) / 80, -.025), "A4")
ok(0.9 ** 44 <= .01 < 0.9 ** 43, "B2")

# 反例：届かない目標分布（提案の幅1では [3,4] へ移れない）
rng = np.random.default_rng(1)
x = .5
for _ in range(20000):
    yp = x + rng.uniform(-1, 1)
    if 0 <= yp <= 1 or 3 <= yp <= 4:
        x = yp
    ok_ = x <= 1
    assert ok_
ok(True, "stuck")
print(f"check_ch04: {n_ok} checks passed")


# 追加の例題の数値
w = np.array([1.0, .6065, .3679])  # 本文が付表から引く4桁の値
yy = np.array([10.2, 5.8, 3.9])
Ah = w @ yy / (w @ w)
rr = yy - Ah * w
assert abs(Ah - 10.08) < .005 and abs(rr @ rr - .1494) < .00005 and abs(rr @ rr / 3 - .0498) < .00005 and abs(rr @ rr / 2 - .0747) < .00005
r2 = yy - 10.08 * w  # 本文は丸めた A=10.08 で残差を出す
assert np.all(np.abs(r2 - np.array([.120, -.314, .192])) < .0005) and abs(r2 @ r2 - .1494) < .00005
assert abs(w @ yy - 15.153) < .0005 and abs(w @ w - 1.5032) < .00005
x = 10 * np.exp(-.5 * np.array([1., 2.]))
Xg = -np.array([1, 2]) * x
rg = np.array([6.0, 3.7]) - x
assert abs(Xg @ rg / (Xg @ Xg) - .0026) < .0001


# 経口投与の随伴（ex:04-oraladj）を中心差分と比べる
def J_oral(q, sig=.5):
    ka, ke, V = q
    s = solve_ivp(lambda t, z: [-ka * z[0], ka * z[0] - ke * z[1]], (0, 4), [10, 0], t_eval=[1, 2, 4], rtol=1e-12, atol=1e-13)
    return np.sum((np.array([3.0, 2.5, 1.0]) - s.y[1] / V) ** 2) / (2 * sig ** 2)


q0 = np.array([1.1, .3, 2.0])
ka, ke, V = q0
sol = solve_ivp(lambda t, z: [-ka * z[0], ka * z[0] - ke * z[1]], (0, 4), [10, 0], dense_output=True, rtol=1e-12, atol=1e-13).sol
lam = np.zeros(4)
edges = [0, 1, 2, 4]
yd = [3.0, 2.5, 1.0]


def back(t, z):
    x1, x2 = sol(t)
    l1, l2 = z[:2]
    return [ka * (l1 - l2), ke * l2, -x1 * (l2 - l1), x2 * l2]


for i in (3, 2, 1):
    lam[1] += (sol(edges[i])[1] / V - yd[i - 1]) / (.25 * V)
    lam = solve_ivp(back, (edges[i], edges[i - 1]), lam, rtol=1e-12, atol=1e-13).y[:, -1]
fd = [(J_oral(q0 + h) - J_oral(q0 - h)) / 2e-5 for h in np.eye(3)[:2] * 1e-5]
assert np.allclose(lam[2:], fd, rtol=1e-5), (lam[2:], fd)
# MH の1歩、R-hat、2群
assert abs(4 * np.exp(-1) - 1.47) < .005 and abs(np.exp(1) / 4 - .68) < .005 and abs(2 * np.exp(-1) - .74) < .005
assert abs(np.sqrt(.99 + np.var([0, .6], ddof=1)) - 1.08) < .005
e1, e4 = np.exp(-1), np.exp(-4)
assert abs((.5 * e1 + 2 * e4) / (e1 + e4) - .571) < .001
print("check_ch04: additional examples passed")

from scipy.stats import binom, poisson
tr = sum(binom.pmf(j, 2, .6065) * poisson.pmf(1 - j, 2.0) for j in range(2))
assert abs(tr - .107) < .001
assert abs(1 + .09 / .25 * .8 - 1.288) < 1e-12
# 対数の座標で尤度の対称変換の行列式は1
g = lambda v: np.array([v[1], v[0], v[2] + v[0] - v[1]])
Jg = np.array([g(e) for e in np.eye(3)]).T
assert abs(abs(np.linalg.det(Jg)) - 1) < 1e-12
assert np.allclose(oral(t, 1, .2, 10), oral(t, *np.exp(g(np.log([1, .2, 10])))))
print("check_ch04: additional 2 passed")

# 演習4.3：平均を中央値と読んだときの割合
assert abs(1 - 10 / (10 * np.exp(.25)) - .221) < .001 and abs(np.exp(.25) - 1 - .284) < .001
# 平均に当てはめる注意：2A -> 0、X0=2 の生成行列と、速度式の解を合わせた c
c = .7
Q = np.array([[0, 0, 0], [0, 0, 0], [c, 0, -c]])  # 状態 0,1,2。2 -> 0 が率 (c/2)*2*1 = c
for tt in (.01, 1 / c, 3 / c):
    pt = expm(Q * tt)[2]
    m_t = pt @ np.arange(3)
    assert np.isclose(m_t, 2 * np.exp(-c * tt))
    assert np.isclose(-c * (pt @ (np.arange(3) * (np.arange(3) - 1))), -2 * c * np.exp(-c * tt))
    ch = (np.exp(c * tt) - 1) / (2 * tt)
    assert np.isclose(2 / (1 + 2 * ch * tt), m_t)
assert abs((np.e - 1) / 2 - .86) < .005 and abs((np.exp(3) - 1) / 6 - 3.2) < .05
# 尤度を変えない変換：重みの比は事前密度の比の事後平均で、データによる
ratios = []
for yv_ in (0.5, 2.0):
    post = lambda q: np.exp(-(abs(q) - yv_) ** 2 / 2 - (q - 1) ** 2 / 2)
    lhs = quad(post, -np.inf, 0)[0] / quad(post, 0, np.inf)[0]
    base_ = lambda q: np.exp(-(q - yv_) ** 2 / 2 - (q - 1) ** 2 / 2)
    rhs = quad(lambda q: np.exp(-2 * q) * base_(q), 0, np.inf)[0] / quad(base_, 0, np.inf)[0]
    assert np.isclose(lhs, rhs)
    ratios.append(lhs)
assert abs(ratios[0] - ratios[1]) > .01
print("check_ch04: additional 3 passed")
