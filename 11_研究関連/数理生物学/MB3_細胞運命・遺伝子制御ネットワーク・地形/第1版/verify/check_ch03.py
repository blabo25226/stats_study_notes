"""MB3 第3章の本文と解答の数値・恒等式・反例の検算。不一致なら非0で終わる。

本文の式を写して微分するだけでなく、生成行列の定常ベクトル（差分化・有限状態射影）、
区間の数値積分、ODE の数値解など別の方法でも同じ値が出ることを確かめる。
"""
import numpy as np
from scipy import integrate, sparse, stats
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.sparse.linalg import spsolve
from scipy.special import betaln, gammaln

from sim_ch03 import cme, sym_density

OK = []


def check(name, cond):
    assert cond, name
    OK.append(name)


def close(a, b, tol=1e-8):
    return abs(a - b) <= tol * max(1.0, abs(b))


def pdmp_fd(lam0, lam1, N=4000):
    """y を N 個の区間に分け、流れを風上差分にした連鎖の定常分布（密度を使わない別の方法）。"""
    h = 1.0 / N
    y = (np.arange(N) + 0.5) * h
    rows, cols, vals = [], [], []

    def add(i, j, r):
        rows.extend([i, i]); cols.extend([j, i]); vals.extend([r, -r])

    for g in (0, 1):
        v = g - y
        lam = lam0(y) if g == 0 else lam1(y)
        for i in range(N):
            a = g * N + i
            if v[i] > 0 and i < N - 1:
                add(a, a + 1, v[i] / h)
            if v[i] < 0 and i > 0:
                add(a, a - 1, -v[i] / h)
            add(a, (1 - g) * N + i, float(lam[i]))
    Q = sparse.csr_matrix((vals, (rows, cols)), shape=(2 * N, 2 * N))
    A = Q.T.tolil()
    A[0, :] = 1.0
    b = np.zeros(2 * N)
    b[0] = 1.0
    pi = spsolve(A.tocsc(), b)
    return y, pi[:N], pi[N:]


# --- 定理 beta: ベータ定常分布（風上差分の連鎖と比較） ---
for al, be in ((2.0, 3.0), (1.5, 2.5)):
    y, p0, p1 = pdmp_fd(lambda y: al + 0 * y, lambda y: be + 0 * y)
    nu, p = al + be, al / (al + be)
    mean = np.sum(y * (p0 + p1))
    var = np.sum((y - mean) ** 2 * (p0 + p1))
    check("beta mean", abs(mean - p) < 2e-3)
    check("beta var", abs(var - p * (1 - p) / (nu + 1)) < 2e-3)
    check("P(G=1)", abs(p1.sum() - p) < 2e-3)
    check("E[Y|1]-E[Y|0]", abs(np.sum(y * p1) / p1.sum() - np.sum(y * p0) / p0.sum() - 1 / (nu + 1)) < 3e-3)

# 漸化式（演習 C1）と Beta のモーメント
al, be = 0.7, 1.9
a = 1.0
for n in range(6):
    check("moment", close(stats.beta(al, be).moment(n), a, 1e-9))
    a *= (al + n) / (al + be + n)

# 弱形式 int Lf dpi = 0（数値積分）
al, be = 0.6, 1.7
m = stats.beta(al, be).pdf
for f0, d0, f1, d1 in ((np.sin, np.cos, lambda y: y**3, lambda y: 3 * y**2),
                       (np.exp, np.exp, np.cos, lambda y: -np.sin(y))):
    g = lambda y: ((-y * d0(y) + al * (f1(y) - f0(y))) * (1 - y)
                   + ((1 - y) * d1(y) + be * (f0(y) - f1(y))) * y) * m(y)
    check("weak form", abs(integrate.quad(g, 0, 1, limit=200)[0]) < 1e-6)

# 例題：alpha=2, beta=3
check("example mean/var", close(stats.beta(2, 3).mean(), 0.4) and close(stats.beta(2, 3).var(), 0.04))
yy = np.linspace(0.001, 0.999, 999)
check("mode 1/3", abs(yy[np.argmax(stats.beta(2, 3).pdf(yy))] - 1 / 3) < 0.002)

# 端の確率（本文の数値）
check("P(<.1) .9", abs(stats.beta(0.9, 0.9).cdf(0.1) - 0.115) < 5e-4)
check("P(<.1) .1", abs(stats.beta(0.1, 0.1).cdf(0.1) - 0.406) < 5e-4)
# 表「形と重さ」の全12値
for a_, b_, lo, mid, hi in ((0.1, 0.1, 0.406, 0.187, 0.406), (0.9, 0.9, 0.115, 0.771, 0.115),
                            (0.5, 2.0, 0.459, 0.538, 0.004), (3.0, 2.0, 0.004, 0.944, 0.052)):
    d = stats.beta(a_, b_)
    for val, ref in ((d.cdf(0.1), lo), (d.cdf(0.9) - d.cdf(0.1), mid), (d.sf(0.9), hi)):
        check(f"weights {a_},{b_}", abs(val - ref) <= 5e-4)
# 例題の平衡点（c=1/2, s=4）
for ys, ref in ((0.5 - np.sqrt(2) / 4, 0.146), (0.5 + np.sqrt(2) / 4, 0.854)):
    r_ = (0.5 + 4 * ys**2) / (0.5 + 4 * ys**2 + 0.5 + 4 * (1 - ys) ** 2) - ys
    check("hill equilibria", abs(r_) < 1e-12 and abs(ys - ref) < 5e-4)

# 結合の上界 r(t) の閉じた形
for nu in (0.5, 1.0, 3.0):
    for t in (0.3, 2.0, 6.0):
        i = integrate.quad(lambda s: nu * np.exp(-nu * s - (t - s)), 0, t)[0]
        j = t * np.exp(-t) if nu == 1.0 else nu * (np.exp(-t) - np.exp(-nu * t)) / (nu - 1)
        check("r(t)", close(i, j))

# 自己共分散（演習 B2）：(G, E[..]) の線形な方程式を行列指数で解く
for al, be in ((0.4, 0.3), (2.0, 3.0)):
    nu, p = al + be, al / (al + be)
    V = p * (1 - p) / (nu + 1)
    for t in (0.2, 1.0, 3.0):
        A = np.array([[-1.0, 1.0], [0.0, -nu]])  # d(EY-p, EG-p)/dt
        c = expm(A * t) @ np.array([V, V])  # 初期値は Cov(Y0,Y0), Cov(G0,Y0)
        check("acf", close(c[0], V * (nu * np.exp(-t) - np.exp(-nu * t)) / (nu - 1)))

# 積分の分散 Var R_t
p, nu, t = 0.3, 7.0, 2.5
i = 2 * p * (1 - p) * integrate.dblquad(lambda s, r: np.exp(-nu * (r - s)), 0, t, 0, lambda r: r)[0]
check("Var R", close(i, 2 * p * (1 - p) * (t / nu - (1 - np.exp(-nu * t)) / nu**2)))
# E e_t^2 の上界 2/nu（全時刻）
for nu in (0.3, 2.0, 30.0):
    for t in (0.5, 3.0, 20.0):
        v = 2 * p * (1 - p) * integrate.dblquad(
            lambda s, r: np.exp(-(t - r) - (t - s) - nu * (r - s)), 0, t, 0, lambda r: r)[0]
        check("2/nu", v <= 2 / nu)

# 分子数のモデル（例 MB2・定理 tele）：有限状態射影と混合表示、ファノ因子
al, be, rho = 0.5, 1.5, 40.0
N = 160
rows, cols, vals = [], [], []


def add(i, j, r):
    rows.extend([i, i]); cols.extend([j, i]); vals.extend([r, -r])


for n in range(N + 1):
    for g in (0, 1):
        i = g * (N + 1) + n
        if n:
            add(i, i - 1, float(n))
        if g and n < N:
            add(i, i + 1, rho)
        add(i, (1 - g) * (N + 1) + n, al if g == 0 else be)
Q = sparse.csr_matrix((vals, (rows, cols)), shape=(2 * N + 2,) * 2).T.tolil()
Q[0, :] = 1
b = np.zeros(2 * N + 2)
b[0] = 1
pi = spsolve(Q.tocsc(), b)
tot = pi[: N + 1] + pi[N + 1:]
n = np.arange(N + 1)
mean = tot @ n
var = tot @ (n - mean) ** 2
check("A3 mean", close(mean, 10, 1e-7))
check("A3 fano", close(var / mean, 11, 1e-7))
for k in (0, 3, 17):
    w = integrate.quad(lambda f: stats.poisson.pmf(k, rho * f) * stats.beta(al, be).pdf(f), 0, 1, limit=200)[0]
    check("mixture", abs(w - tot[k]) < 1e-7)

# 反例（双安定なのに一峰）
f = lambda x: 0.1 + 2 * x**2 / (1 + x**2)
r = sorted(np.roots([-1, 2.1, -1, 0.1]).real)  # (0.1(1+x^2)+2x^2 - x(1+x^2))=0
check("roots", np.allclose(r, [0.1367, 0.5, 1.4633], atol=5e-4))
check("unimodal", all(f(k) < k + 1 for k in range(0, 2000)))

# 反例 gap：率が 0 の帯では切り替わらず 1-e^{-t}/2
check("gap", close(1 - 0.5 * np.exp(-np.log(1.25)), 0.6))


# 定理 feedback：対称な族。閉じた形と風上差分、弱形式
def lam(c, s, k):
    return (lambda y: k * (c + s * y**2)), (lambda y: k * (c + s * (1 - y) ** 2))


for c, s, k in ((2.0, 4.0, 2.0), (0.5, 4.0, 4.0), (2.0, 4.0, 0.7)):
    m = sym_density(c, s, k)
    check("norm", close(integrate.quad(m, 0, 1, limit=200)[0], 1, 1e-6))
    l0, l1 = lam(c, s, k)
    y, p0, p1 = pdmp_fd(l0, l1, 8000)
    fd = np.sum((y - 0.5) ** 2 * (p0 + p1))
    ex = integrate.quad(lambda t: (t - 0.5) ** 2 * m(t), 0, 1, limit=200)[0]
    check("feedback var vs upwind", abs(fd - ex) < 2e-3)
    p0f = lambda t: (1 - t) * m(t)
    p1f = lambda t: t * m(t)
    g = lambda t: ((-t * np.cos(t) + l0(t) * (t**3 - np.sin(t))) * p0f(t)
                   + ((1 - t) * 3 * t**2 + l1(t) * (np.sin(t) - t**3)) * p1f(t))
    check("feedback weak form", abs(integrate.quad(g, 0, 1, limit=300)[0]) < 1e-6)


# 命題 peaks：密度の内部の極大の数を格子で数える
def n_peaks(c, s, k):
    t = np.linspace(1e-4, 1 - 1e-4, 200001)
    lv = (k * c - 1) * np.log(t * (1 - t)) - k * s * t * (1 - t)
    d = np.sign(np.diff(lv))
    return int(np.sum((d[:-1] > 0) & (d[1:] < 0)))


rng = np.random.default_rng(0)
for _ in range(60):
    c, s, k = rng.uniform(0.1, 3), rng.uniform(0.5, 8), rng.uniform(0.1, 10)
    if k * c <= 1:
        exp_n = 0
    elif c - 1 / k < s / 4:
        exp_n = 2
    else:
        exp_n = 1
    if min(abs(k * c - 1), abs(c - 1 / k - s / 4)) > 0.02:
        check("peaks", n_peaks(c, s, k) == exp_n)

# 速い極限の平衡点の数（ODE を多数の初期値から解く）
for c, s, expected in ((0.5, 4.0, 2), (2.0, 4.0, 1)):
    l0, l1 = lam(c, s, 1.0)
    ends = set()
    for y0 in (0.0, 0.3, 0.45, 0.55, 0.7, 1.0):
        sol = solve_ivp(lambda t, y: l0(y) / (l0(y) + l1(y)) - y, (0, 200), [y0], rtol=1e-10, atol=1e-12)
        ends.add(round(float(sol.y[0, -1]), 4))
    check("fast equilibria", len(ends) == expected)


# 本文の図の説明：(b) の PDMP は内部の峰2つ、CME の低い側の峰が高い（対称性が崩れる）
def local_max(a):
    return [i for i in range(1, len(a) - 1) if a[i] > a[i - 1] and a[i] >= a[i + 1]]


Om = 60
for c, k in ((2.0, 0.7), (0.5, 8.0)):
    p = cme(c, 4.0, k, Om, 160)
    lm = local_max(p)
    print("CME local maxima", c, k, [round(i / Om, 3) for i in lm], [round(float(p[i] * Om), 3) for i in lm])
    check("CME low peak higher", len(lm) == 2 and p[lm[0]] > p[lm[1]])

# 指数 V' = V_D' と V'' = V_D'' が平均の式の零点で一致（対称な族、y は差分で微分）
c, s = 0.5, 4.0
l0, l1 = lam(c, s, 1.0)
Vp = lambda y: l1(y) / (1 - y) - l0(y) / y
VDp = lambda y: -((l0(y) / (l0(y) + l1(y)) - y) * (l0(y) + l1(y))) / (
    (l0(y) / (l0(y) + l1(y))) * (l1(y) / (l0(y) + l1(y))))
for ys in (0.5 - np.sqrt(1 - c) / 2, 0.5, 0.5 + np.sqrt(1 - c) / 2):
    h = 1e-5
    check("V' zero", abs(Vp(ys)) < 1e-9 and abs(VDp(ys)) < 1e-9)
    check("V'' equal", close((Vp(ys + h) - Vp(ys - h)) / (2 * h), (VDp(ys + h) - VDp(ys - h)) / (2 * h), 1e-4))
check("V differs", abs(integrate.quad(Vp, 0.15, 0.5)[0] - integrate.quad(VDp, 0.15, 0.5)[0]) > 0.01)

# 拡散係数 D：2状態の連鎖の積分の分散（定数の率、F1-F0=Delta）を基本行列で別に計算
l0v, l1v, D0 = 1.3, 2.9, 1.7
Qm = np.array([[-l0v, l0v], [l1v, -l1v]])
pim = np.array([l1v, l0v]) / (l0v + l1v)
fv = np.array([0.0, D0])
fc = fv - pim @ fv
h_ = np.linalg.solve(Qm - np.outer(np.ones(2), pim), -fc)
asym = 2 * pim @ (fc * h_)
check("D", close(asym / 2, l0v * l1v * D0**2 / (l0v + l1v) ** 3))

# 演習 A4, C2
check("A4", close(0.25 * 0.75 / 75, 0.05**2))
pv = 0.5
V = pv * np.log(pv / 0.1) + pv * np.log(pv / 0.9)
check("C2 V", abs(V - 0.5108) < 1e-4 and close((0.1 - pv) ** 2 / (2 * pv * pv), 0.32))
errs = []
for nu in (100, 1000, 10000):
    lm = (pv * nu - 1) * np.log(0.1) + (pv * nu - 1) * np.log(0.9) - betaln(pv * nu, pv * nu)
    errs.append(abs(-lm / nu - V))
check("C2 limit", errs[0] > errs[1] > errs[2] and errs[2] < 2e-3)

# 演習 B4：一度も切り替わらない確率
cc, y0 = 1.7, 0.8
check("B4", close(np.exp(-integrate.quad(lambda s: cc * (y0 * np.exp(-s))**2, 0, 60)[0]), np.exp(-cc * y0**2 / 2)))
# 演習 B5：内部の停留点の式（定数の率）
al, be = 3.0, 2.5
ys = (al - 1) / (al + be - 2)
check("B5", close(al * (1 - ys) - be * ys, 1 - 2 * ys))

# 追加の本文：次の切り替えまでの時間（間引きの模擬と閉じた形）、例題、N=0 の漸近、入れ替えた候補
cc, y0, t1 = 2.0, 0.9, 1.5
rng = np.random.default_rng(3)
bar, ns = 3.0, 200000
alive = np.ones(ns, bool)
tt = np.zeros(ns)
live = np.arange(ns)
while live.size:
    tt[live] += rng.exponential(1 / bar, live.size)
    live = live[tt[live] <= t1]
    sw = rng.random(live.size) < cc * y0 * np.exp(-tt[live]) / bar
    alive[live[sw]] = False
    live = live[~sw]
ex = np.exp(-cc * y0 * (1 - np.exp(-t1)))
check("hazard", abs(alive.mean() - ex) < 4 * np.sqrt(ex * (1 - ex) / ns))
check("path", abs((1 - 0.8 * np.exp(-1)) - 0.7057) < 1e-4 and abs(0.7057 * np.exp(-0.5) - 0.4280) < 1e-4)
al, nu = 0.4, 3.0
sol = solve_ivp(lambda t, v: [al - nu * v[0], v[0] - v[1]], (0, 2.0), [0, 0], rtol=1e-10, atol=1e-13)
check("mean t", close(sol.y[1, -1], al / nu * (1 - (nu * np.exp(-2) - np.exp(-nu * 2)) / (nu - 1)), 1e-7))
from scipy.special import hyp1f1, gamma
for a_, b_ in ((0.5, 1.5), (1.2, 0.6)):
    r_ = 600.0
    check("P(N=0)", abs(hyp1f1(a_, a_ + b_, -r_) / (gamma(a_ + b_) / gamma(b_) * r_**-a_) - 1) < 5e-3)
u = lambda f: integrate.quad(f, 0, 1)[0]
a_ = 1.0
# 入れ替えた候補 p1=(1-y)m, p0=ym（alpha=beta=1）に f=gy
val = u(lambda y: ((1 - y) - a_ * y) * (1 - y)) + u(lambda y: a_ * y * y)
check("swapped", close(val, 0.5))

# 漏れ+フィードバックの例：閉じた形と弱形式。モーメント推定の例題
a0, cc, b_ = 0.2, 3.0, 1.5
m = lambda y: (y - a0) ** (cc * a0 - 1) * (1 - y) ** (b_ - 1) * np.exp(cc * y)
Zl = integrate.quad(lambda y: (1 - y) ** (b_ - 1) * np.exp(cc * y), a0, 1, weight="alg", wvar=(cc * a0 - 1, 0))[0]
# p1 = h/F1, p0 = h/|F0|
hh = lambda y: (y - a0) ** (cc * a0) * (1 - y) ** b_ * np.exp(cc * y)
g = lambda y: (((a0 - y) * np.cos(y) + cc * y * (y**3 - np.sin(y))) * hh(y) / (y - a0)
               + ((1 - y) * 3 * y**2 + b_ * (np.sin(y) - y**3)) * hh(y) / (1 - y))
check("leak weak form", abs(integrate.quad(g, a0, 1, limit=300)[0]) < 1e-6)
pb, v = 0.4, 0.04
nu = pb * (1 - pb) / v - 1
check("moment ex", close(nu, 5) and close(pb * nu, 2) and close((1 - pb) * nu, 3))

# 漏れ+フィードバックの例：漏れ a0 の効き方は c が大きいほど小さく、小さい c では a0 の近くに集まる
def leak_cdf(a0_, c_, b_, t):
    """(y-a0)^{c a0-1}(1-y)^{b-1}e^{cy} の分布関数。"""
    if t <= a0_:
        return 0.0
    k = c_ * a0_
    full = integrate.quad(lambda y: np.exp(c_ * (y - 1)), a0_, 1,
                          weight="alg", wvar=(k - 1, b_ - 1), limit=200)[0]
    mid = 0.5 * (a0_ + 1)
    s = min(t, mid)
    part = integrate.quad(lambda y: (1 - y) ** (b_ - 1) * np.exp(c_ * (y - 1)), a0_, s,
                          weight="alg", wvar=(k - 1, 0), limit=200)[0]
    if t > mid:
        part += integrate.quad(lambda y: (y - a0_) ** (k - 1) * (1 - y) ** (b_ - 1) * np.exp(c_ * (y - 1)),
                               mid, t, limit=200)[0]
    return part / full


for bb in (0.5, 1.0, 3.0):
    diffs = []
    for c_ in (1.0, 5.0, 20.0):
        diffs.append(max(abs(leak_cdf(0.05, c_, bb, t) - leak_cdf(0.2, c_, bb, t))
                         for t in np.linspace(0.051, 0.999, 200)))
    check("leak effect decreases in c", diffs[0] > diffs[1] > diffs[2])
for a0_ in (0.05, 0.2):
    check("leak small c", leak_cdf(a0_, 1e-3, 1.0, a0_ + 0.01) > 0.98)
    check("leak large c", leak_cdf(a0_, 200.0, 1.0, 0.9) < 1e-3)

# c a0 が小さいだけでは a0 に集まらない（c=20）。c を止めて a0→0 とすると集まる
check("leak small c*a0 is not enough", leak_cdf(1e-3, 20.0, 1.0, 0.5) < 1e-3)
conc = [leak_cdf(a0_, 1.0, 1.0, a0_ + 0.01) for a0_ in (1e-1, 1e-2, 1e-3, 1e-5)]
check("leak a0 to 0 (c=1)", all(x < y for x, y in zip(conc, conc[1:])) and conc[-1] > 0.99)
check("leak a0 to 0 (c=20)", leak_cdf(1e-12, 20.0, 1.0, 0.01) > 0.99)
# 本文の数値（b=1, c=20 の P(Y<0.5)）
check("leak text a0=1e-3", 0.5e-4 < leak_cdf(1e-3, 20.0, 1.0, 0.5) < 2e-4)
check("leak text a0=1e-10", abs(leak_cdf(1e-10, 20.0, 1.0, 0.5) - 0.95) < 0.01)

# 系の例題：自明な上界 1/4 は系の上界より小さい
check("trivial bound", 8 * 801 / 100**2 > 0.25)

# 演習 D1：率に r(-F0), rF1 を足すと、定常密度は同じで、オフ→オンの回数は (1/Z) int r h だけ増える
hh_ = lambda y: y**2 * (1 - y) ** 3  # alpha=2, beta=3 の h
Z_ = integrate.quad(lambda y: hh_(y) * (1 / (1 - y) + 1 / y), 0, 1)[0]
rr_ = lambda y: 0.5 + y
p0_ = lambda y: hh_(y) / (Z_ * y)
inc = integrate.quad(lambda y: ((2 + rr_(y) * y) - 2) * p0_(y), 0, 1)[0]
check("D1 count", inc > 0 and close(inc, integrate.quad(lambda y: rr_(y) * hh_(y), 0, 1)[0] / Z_))

# 例題の上界、速い切り替えのポアソン極限
check("bound ex", close(2/100, 0.02) and abs(0.25/101 - 0.00248) < 1e-5 and close(8*801/100**2, 0.6408))
pp, rr = 0.3, 5.0
for n in (0, 2, 7):
    v = hyp1f1(pp * 1e4 + n, 1e4 + n, -rr)  # MB2 の超幾何の表示
    from scipy.special import poch
    val = rr**n / gamma(n + 1) * poch(pp * 1e4, n) / poch(1e4, n) * v
    check("fast poisson", abs(val - stats.poisson.pmf(n, pp * rr)) < 2e-3)

# 自己活性化だけの族：弱形式と、速い極限の平衡点が3つになる母数があること
c_, s_, b2, k_ = 0.02, 4.0, 0.6, 1.5
hh = lambda y: y ** (k_ * c_) * (1 - y) ** (k_ * b2) * np.exp(k_ * s_ * y**2 / 2)
g = lambda y: ((-y * np.cos(y) + k_ * (c_ + s_ * y**2) * (y**3 - np.sin(y))) * hh(y) / y
               + ((1 - y) * 3 * y**2 + k_ * b2 * (np.sin(y) - y**3)) * hh(y) / (1 - y))
check("selfact weak form", abs(integrate.quad(g, 0, 1, limit=300)[0]) < 1e-6)
rt = np.roots([-s_, s_, -(c_ + b2), c_])
check("selfact three", sum(1 for z in rt if abs(z.imag) < 1e-9 and 0 < z.real < 1) == 3)

print(f"{len(OK)} checks passed")
