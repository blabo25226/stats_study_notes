"""第13章の本文と解答の数値・反例・恒等式の検算。乱数は固定シードの例示だけに使う。不一致なら非0で終わる。

本文の式は、別の方法（線形計画、直接最小化、数値積分、有限差分、全列挙）でも確かめる。
"""
import itertools

import numpy as np
from scipy.integrate import dblquad, quad
from scipy.optimize import brentq, linprog, minimize, minimize_scalar
from scipy.special import gamma as Gam, ndtri

n_ok = 0


def ok(cond, msg):
    global n_ok
    if not cond:
        raise SystemExit("NG: " + msg)
    n_ok += 1


# ---- 1. 陰的オイラーと最小化 ----
tau = 2.0
J = lambda y: (y * y - 1) ** 2 / 4 + y * y / (2 * tau)
roots = [0.0, np.sqrt(1 - 1 / tau), -np.sqrt(1 - 1 / tau)]
for y in roots:
    ok(abs(y + tau * (y**3 - y)) < 1e-12, "停留条件の解")
ok(J(1e-3) < J(0) and J(roots[1]) < J(0), "0 は極大")
ys = np.linspace(-3, 3, 600001)
ok(abs(abs(ys[np.argmin(J(ys))]) - roots[1]) < 1e-4, "最小点")
x, lam, h = 1.0, 0.7, 1e-4
for k in range(int(1 / h)):
    x /= 1 + h * lam
ok(abs(x - np.exp(-lam)) < 1e-4, "陰的オイラーの極限")


# ---- 2. 1次元の W2：線形計画と分位点 ----
def w2_lp(xs, a, ys_, b):
    n, m = len(xs), len(ys_)
    C = ((xs[:, None] - ys_[None, :]) ** 2).ravel()
    A = np.zeros((n + m, n * m))
    for i in range(n):
        A[i, i * m:(i + 1) * m] = 1
    for j in range(m):
        A[n + j, j::m] = 1
    r = linprog(C, A_eq=A, b_eq=np.r_[a, b], bounds=(0, None), method="highs")
    return r.fun


def w2_quant(xs, a, ys_, b):
    i, j = np.argsort(xs), np.argsort(ys_)
    xs, a, ys_, b = xs[i], a[i], ys_[j], b[j]
    Fa, Fb = np.cumsum(a), np.cumsum(b)
    cuts = np.unique(np.r_[0.0, Fa, Fb])
    cuts = cuts[cuts <= 1 + 1e-12]
    s = 0.0
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        u = (lo + hi) / 2
        s += (hi - lo) * (xs[min(np.searchsorted(Fa, u), len(xs) - 1)]
                          - ys_[min(np.searchsorted(Fb, u), len(ys_) - 1)]) ** 2
    return s


rng = np.random.default_rng(13)
for _ in range(20):
    n, m = rng.integers(2, 7, 2)
    xs, ys_ = rng.normal(size=n), rng.normal(1, 2, size=m)
    a, b = rng.dirichlet(np.ones(n)), rng.dirichlet(np.ones(m))
    ok(abs(w2_lp(xs, a, ys_, b) - w2_quant(xs, a, ys_, b)) < 1e-7, "W2 の分位点公式")
ok(abs((abs(0 - 1) ** .5 + abs(1 - 2) ** .5) / 2 - 1) < 1e-12 and abs((abs(0 - 2) ** .5 + 0) / 2 - np.sqrt(2) / 2) < 1e-12,
   "凹の費用の反例")
# 指数分布（演習A1）とガウス
v = quad(lambda u: (np.log(1 - u) / 2) ** 2, 0, 1)[0]
ok(abs(v - 0.5) < 1e-7, "指数分布の W2^2")
v = quad(lambda u: (1.0 - 3.5 + (1.0 - 0.8) * ndtri(u)) ** 2, 1e-13, 1 - 1e-13, limit=200)[0]
ok(abs(v - (2.5**2 + 0.2**2)) < 1e-6, "ガウスの W2^2")


# ---- 3. JKO：公式、直接最小化、分位点の離散化、次数 ----
def jko(m, s, kappa, beta, tau):
    a = 1 + kappa * tau
    return m / a, (s + np.sqrt(s * s + 4 * a * tau / beta)) / (2 * a)


def Phi(z, mk, sk, kappa, beta, tau):
    m, s = z
    if s <= 0:
        return 1e18
    return ((m - mk) ** 2 + (s - sk) ** 2) / (2 * tau) + kappa / 2 * (m * m + s * s) - np.log(s) / beta


for args in [(2.0, 2.0, 1.0, 1.0, 0.5), (-1.0, 0.0, 0.0, 3.0, 0.2), (0.5, 0.3, 2.5, 0.7, 0.05)]:
    r = minimize(Phi, [0.1, 1.0], args=args, method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-14, "maxiter": 4000})
    ok(np.allclose(r.x, jko(*args), atol=1e-6), "JKO の漸化式")
m1, s1 = jko(2.0, 2.0, 1.0, 1.0, 0.5)
ok(abs(m1 - 4 / 3) < 1e-12 and abs(s1 - (2 + np.sqrt(7)) / 3) < 1e-12 and abs(s1 - 1.549) < 5e-4, "演習A2")
ok(abs(np.sqrt(1 + 3 * np.exp(-1)) - 1.450) < 5e-4 and abs(2 * np.exp(-.5) - 1.213) < 5e-4, "演習A2の厳密値")

# 本文の実験B：kappa=1, beta=1, m0=2, s0=0.5, t=1
errs = []
taus = [0.2, 0.1, 0.05, 0.025]
ex_m, ex_s = 2 * np.exp(-1), np.sqrt(0.25 * np.exp(-2) + (1 - np.exp(-2)))
for t_ in taus:
    m, s = 2.0, 0.5
    for k in range(int(round(1 / t_))):
        m, s = jko(m, s, 1.0, 1.0, t_)
    errs.append(np.hypot(m - ex_m, s - ex_s))
ratios = [errs[i] / errs[i + 1] for i in range(3)]
ok(all(1.8 < r_ < 2.2 for r_ in ratios), f"刻みの次数 {ratios}")


def jko_quantile_step(Q, kappa, beta, tau):
    """分位点（中点）n 個に離散化して J を直接最小化（ニュートン法）。"""
    n = len(Q)
    du = 1.0 / n
    y = Q.copy()

    def obj(y):
        d = np.diff(y)
        if np.any(d <= 0):
            return np.inf
        return du * np.sum((y - Q) ** 2) / (2 * tau) + du * np.sum(kappa * y * y / 2) - du / beta * np.sum(np.log(d / du))

    for it in range(100):
        d = np.diff(y)
        g = du * ((y - Q) / tau + kappa * y)
        g[1:] -= du / beta / d
        g[:-1] += du / beta / d
        Hs = np.diag(np.full(n, du * (1 / tau + kappa)))
        c = du / beta / d**2
        i = np.arange(n - 1)
        Hs[i, i] += c
        Hs[i + 1, i + 1] += c
        Hs[i, i + 1] -= c
        Hs[i + 1, i] -= c
        step = np.linalg.solve(Hs, g)
        a = 1.0
        while obj(y - a * step) > obj(y) - 1e-4 * a * g @ step and a > 1e-8:
            a /= 2
        y = y - a * step
        if np.abs(step).max() < 1e-10:
            break
    return y


n = 400
u = (np.arange(n) + .5) / n
Q = 2 + 0.5 * ndtri(u)
m, s = Q.mean(), Q.std()
mm, ss = 2.0, 0.5
for k in range(5):
    Q = jko_quantile_step(Q, 1.0, 1.0, 0.2)
    mm, ss = jko(mm, ss, 1.0, 1.0, 0.2)
ok(abs(Q.mean() - mm) < 1e-6 and abs(Q.std() - ss) < 0.02, f"分位点の直接最小化 {Q.mean()-mm} {Q.std()-ss}")

# 演習B2
for beta, t_, v0 in [(1.0, .1, 1.0), (2.0, .5, .3)]:
    s = np.sqrt(v0)
    for k in range(1, 200):
        s = jko(0, s, 0, beta, t_)[1]
        d = v0 + 2 * k * t_ / beta - s * s
        ok(-1e-12 <= d <= k * t_**2 / (beta**2 * v0) + 1e-12, "演習B2")


# ---- 4. 散逸の式（相互作用あり、有限差分と積分） ----
def gauss(x, m, v):
    return np.exp(-(x - m) ** 2 / (2 * v)) / np.sqrt(2 * np.pi * v)


def F_gauss(m, v, kappa, th, beta):
    a = quad(lambda x: kappa * x * x / 2 * gauss(x, m, v), m - 12, m + 12)[0]
    inter = dblquad(lambda y, x: 0.5 * th / 2 * (x - y) ** 2 * gauss(x, m, v) * gauss(y, m, v), m - 9, m + 9, m - 9, m + 9)[0]
    ent = quad(lambda x: gauss(x, m, v) * np.log(gauss(x, m, v)), m - 12, m + 12)[0]
    return a + inter + ent / beta


kappa, th, beta, m, v = 0.8, 1.3, 2.0, 0.7, 0.6
dm, dv, e = -kappa * m, -2 * (kappa + th) * v + 2 / beta, 1e-4
dF = (F_gauss(m + e * dm, v + e * dv, kappa, th, beta) - F_gauss(m - e * dm, v - e * dv, kappa, th, beta)) / (2 * e)
rhs = -quad(lambda x: gauss(x, m, v) * (kappa * x + th * (x - m) - (x - m) / (beta * v)) ** 2, m - 12, m + 12)[0]
ok(abs(dF - rhs) < 1e-5, f"散逸 {dF} {rhs}")

# 境界の反例（反例9.9）
ok(abs(-quad(lambda x: 1 / (0.5 + x), 0, 1)[0] + np.log(3)) < 1e-10, "境界の反例")

# 回転：速さと散逸
c, mvec = 1.7, np.array([0.4, -1.1])
R = np.array([[0, -1], [1, 0]])
drift = (-np.eye(2) + c * R) @ mvec
ok(abs(drift @ drift - (1 + c * c) * mvec @ mvec) < 1e-12, "回転の速さ")
ok(abs(-mvec @ drift - mvec @ mvec) < 1e-12, "回転でも散逸は同じ")

# 分位点の熱方程式（演習B1）有限差分
beta, v0, t = 1.5, 0.4, 0.3
s = lambda t: np.sqrt(v0 + 2 * t / beta)
for uu in [0.1, 0.35, 0.8]:
    h = 1e-4
    q = lambda t, u: s(t) * ndtri(u)
    qu = lambda u: (q(t, u + h) - q(t, u - h)) / (2 * h)
    lhs = (q(t + h, uu) - q(t - h, uu)) / (2 * h)
    rr = -(1 / beta) * (1 / qu(uu + h) - 1 / qu(uu - h)) / (2 * h)
    ok(abs(lhs - rr) < 1e-5, "熱方程式の分位点")


# ---- 5. デサイ・ツヴァンツィッヒ ----
def mom(beta, th, h, k):
    return quad(lambda x: x**k * np.exp(-beta * (x**4 / 4 + (th - 1) * x * x / 2) + beta * th * h * x), -9, 9, limit=200)[0]


def f(beta, h, th=1.0):
    return mom(beta, th, h, 1) / mom(beta, th, h, 0)


def var(beta, h, th=1.0):
    return mom(beta, th, h, 2) / mom(beta, th, h, 0) - f(beta, h, th) ** 2


bc = (Gam(.25) / (2 * Gam(.75))) ** 2
ok(abs(bc - 2.188) < 5e-4 and abs(1 / bc - 0.457) < 5e-4, "beta_c の値")
ok(abs(bc * var(bc, 0) - 1) < 1e-8, "beta_c の条件")
ok(abs(mom(bc, 1, 0, 4) - mom(bc, 1, 0, 2)) < 1e-8, "EX^4=EX^2")
ok(abs(bc - 4 * (Gam(1.25) / Gam(.75)) ** 2) < 1e-12, "2h(0)^2")
for thv in [0.2, 1.0, 3.0, 8.0]:
    rs = [mom(b, thv, 0, 4) / mom(b, thv, 0, 2) for b in [0.05, 0.2, 0.5, 1, 2, 5, 12, 30]]
    ok(all(a > b for a, b in zip(rs, rs[1:])), "r は減少")
    ok(rs[0] > 1 > rs[-1] or thv < 0.5, "r の端")
# h(t) の恒等式と Var <= 1
for t in [-5.0, -1, 0, 0.5, 2, 6]:
    I = lambda a: quad(lambda z: z**a * np.exp(-z * z / 2 + t * z), 0, 40, limit=200)[0]
    h1 = I(1.5) / I(.5)
    vz = I(2.5) / I(.5) - h1**2
    inv = I(-.5) / I(.5)
    ok(abs(h1 - t - inv / 2) < 1e-7, "h=t+E[1/Z]/2")
    ok(abs(vz - (1.5 - h1 * inv / 2)) < 1e-7 and vz <= 1 + 1e-9, "Var Z")
# 図の座標と m*
coords = {1: [0.068, .135, .201, .267, .331, .393, .453, .512, .568, .622, .674, .724],
          4: [.134, .263, .382, .488, .581, .663, .733, .795, .849, .897, .941, .980]}
for b, vals in coords.items():
    for i, val in enumerate(vals):
        ok(abs(f(b, 0.1 * (i + 1)) - val) < 6e-4, f"図の座標 {b} {i}")
ms = brentq(lambda h: f(4, h) - h, 0.1, 2)
ok(abs(ms - 0.788) < 5e-4, "m*")
# F = G(m) + KL/beta
beta, th = 4.0, 1.0
p = lambda x: 0.6 * gauss(x, 0.9, 0.09) + 0.4 * gauss(x, -0.2, 0.25)
I = lambda g: quad(g, -6, 6, limit=200)[0]
m = I(lambda x: x * p(x))
ex2 = I(lambda x: x * x * p(x))
F = I(lambda x: (x**4 / 4 - x**2 / 2) * p(x)) + th / 2 * (ex2 - m * m) + I(lambda x: p(x) * np.log(p(x))) / beta
Z = mom(beta, th, m, 0)
G = th * m * m / 2 - np.log(Z) / beta
log_pm = lambda x: -beta * (x**4 / 4 + (th - 1) * x * x / 2) + beta * th * m * x - np.log(Z)
KL = I(lambda x: p(x) * (np.log(p(x)) - log_pm(x)))
ok(abs(F - G - KL / beta) < 1e-8, "F=G+KL/beta")
# G の4次の展開
G_ = lambda h: th * h * h / 2 - np.log(mom(beta, th, h, 0)) / beta
v0 = var(beta, 0)
k4 = mom(beta, th, 0, 4) / mom(beta, th, 0, 0) - 3 * v0**2
h = 0.1
approx = G_(0) + th / 2 * (1 - beta * th * v0) * h * h - beta**3 * th**4 / 24 * k4 * h**4
ok(k4 < 0 and abs(G_(h) - approx) < 5e-5, f"4次の展開 {G_(h)-approx}")
# GHS（数値の確認のみ）
grid = np.linspace(0, 1.5, 16)
ok(all(var(4, a) >= var(4, b) - 1e-10 for a, b in zip(grid, grid[1:])), "v(h) は非増加")

# 混合の表し方：N=2 の直接積分と一致
beta, N = 4.0, 2
HN = lambda x, y: x**4 / 4 + y**4 / 4 - x * x / 2 - y * y / 2 + th / (4 * N) * 2 * (x - y) ** 2
Z2 = dblquad(lambda y, x: np.exp(-beta * HN(x, y)), -4, 4, -4, 4)[0]
direct = dblquad(lambda y, x: ((x + y) / 2) ** 2 * np.exp(-beta * HN(x, y)), -4, 4, -4, 4)[0] / Z2
w = lambda h: np.exp(-N * beta * (G_(h) - G_(ms)))
mix = quad(lambda h: w(h) * (f(beta, h) ** 2 + var(beta, h) / N), -4, 4, limit=100)[0] / quad(w, -4, 4, limit=100)[0]
ok(abs(direct - mix) < 1e-7, f"混合 {direct} {mix}")

# Curie-Weiss（演習C2）：全列挙と混合
beta, th, N = 1.6, 1.0, 10
num = den = 0.0
for xs in itertools.product([-1, 1], repeat=N):
    S = sum(xs)
    wt = np.exp(beta * th * S * S / (2 * N))
    num += wt * (S / N) ** 2
    den += wt
Gc = lambda h: th * h * h / 2 - np.log(np.cosh(beta * th * h)) / beta
w = lambda h: np.exp(-N * beta * Gc(h))
tn = lambda h: np.tanh(beta * th * h)
mix = quad(lambda h: w(h) * (tn(h) ** 2 + (1 - tn(h) ** 2) / N), -8, 8)[0] / quad(w, -8, 8)[0]
ok(abs(num / den - mix) < 1e-9, "Curie-Weiss の混合")

# 二重井戸の反例の微分
a = 0.5
ok(abs(((a - a**3) - (-a + a**3)) - 2 * (a - a**3)) < 1e-14 and a - a**3 > 0, "二重井戸")

# 本文の追加の例：1段の手計算、G の図の座標、障壁の高さ、中点の自由エネルギー
m1, s1 = jko(2.0, 0.5, 1.0, 1.0, 0.2)
ok(abs(m1 - 2 / 1.2) < 1e-12 and abs(s1 - 2 / 3) < 1e-12, "例の1段")
ok(abs(2 * np.exp(-0.2) - 1.637) < 5e-4 and abs(np.sqrt(0.25 * np.exp(-0.4) + 1 - np.exp(-0.4)) - 0.705) < 5e-4, "例の厳密値")
GG = lambda b, h: h * h / 2 - np.log(mom(b, 1.0, h, 0)) / b
vals = {1: [0, .0016, .0065, .0147, .0263, .0414, .0603, .0829, .1096, .1406],
        4: [0, -.0017, -.0067, -.0140, -.0226, -.0311, -.0384, -.0433, -.0448, -.0420, -.0344, -.0213, -.0024, .0227]}
for b, vv in vals.items():
    for i, val in enumerate(vv):
        ok(abs(GG(b, 0.1 * i) - GG(b, 0) - val) < 6e-5, f"G の図 {b} {i}")
dG = GG(4, 0) - GG(4, brentq(lambda h: f(4, h) - h, 0.1, 2))
ok(abs(dG - 0.0448) < 5e-5 and abs(4 * dG - 0.179) < 5e-4, "障壁")
U = lambda x: (x * x - 1) ** 2 / 4
for sd in [0.1, 0.3, 0.6]:
    E = lambda c: quad(lambda z: U(c + sd * z) * np.exp(-z * z / 2) / np.sqrt(2 * np.pi), -12, 12)[0]
    ok(abs((E(0) - (E(1) + E(-1)) / 2) - (1 - 6 * sd * sd) / 4) < 1e-9, "中点の差")
# 分位点の形の勾配流（例の正規分布）：F(m,s) の勾配
kappa, th, beta, m, s_ = 0.8, 1.3, 2.0, 0.7, 0.6
FF = lambda m, s: kappa / 2 * (m * m + s * s) + th / 2 * s * s - np.log(s) / beta
h = 1e-5
ok(abs(-(FF(m, s_ + h) - FF(m, s_ - h)) / (2 * h) - (-(kappa + th) * s_ + 1 / (beta * s_))) < 1e-8, "勾配")

# 本文の追加の例：熱方程式の散逸、回転の余分な運動エネルギー
for beta_, v_ in [(1.5, 0.4), (3.0, 2.0)]:
    Fh = lambda t: quad(lambda x: gauss(x, 0, v_ + 2 * t / beta_) * np.log(gauss(x, 0, v_ + 2 * t / beta_)), -15, 15)[0] / beta_
    ok(abs((Fh(1e-4) - Fh(-1e-4)) / 2e-4 + 1 / (beta_**2 * v_)) < 1e-6, "熱方程式の散逸")
s1_, s2_ = 2.0, 1.0
k_ = (s1_**2 - s2_**2) / (s1_**2 + s2_**2)
pd = lambda x, y: gauss(x, 0, s1_**2) * gauss(y, 0, s2_**2)
hh = 1e-5
for x_, y_ in [(0.3, -0.7), (1.2, 0.5)]:
    div = ((pd(x_ + hh, y_) * (k_ + 1) * y_ - pd(x_ - hh, y_) * (k_ + 1) * y_)
           + (pd(x_, y_ + hh) * (k_ - 1) * x_ - pd(x_, y_ - hh) * (k_ - 1) * x_)) / (2 * hh)
    ok(abs(div) < 1e-8, "回転の射影")
ex_ = dblquad(lambda y, x: pd(x, y) * (k_ * k_) * (x * x + y * y), -16, 16, -9, 9)[0]
ok(abs(ex_ - 1.8) < 1e-6, "余分な運動エネルギー")

# 本文の追加：theta=1 の臨界点で kappa_4 = v(1-3v) < 0
v0 = var(bc, 0)
k4 = mom(bc, 1, 0, 4) / mom(bc, 1, 0, 0) - 3 * v0**2
ok(abs(k4 - v0 * (1 - 3 * v0)) < 1e-8 and k4 < 0, "臨界点の kappa_4")

# 本文の実験Aの記述と、保存した出力の照合
import pathlib
import re

here = pathlib.Path(__file__).resolve().parent
out = (here / "sim_ch13_out.txt").read_text(encoding="utf-8")
rows = re.findall(r"beta=(\d+) N=(\d+) seed=\d: est=([\d.]+) se=([\d.]+) exact=([\d.]+) (OK|NG)", out)
ok(len(rows) == 18 and sum(r_[5] == "OK" for r_ in rows) == 15, "合格の数")
for b, N, est, se, ex, v in rows:
    if v == "NG":
        ok(b == "1" and N == "10" and abs(float(se) - 0.0034) < 1e-4
           and abs(float(est) - float(ex)) <= 3.6 * float(se) + 0.002, "不合格は SE の上限だけ")
for N in ["10", "100", "1000"]:
    g = [r_ for r_ in rows if r_[0] == "4" and r_[1] == N]
    gap = 1 - np.mean([float(r_[2]) for r_ in g]) / float(g[0][4])
    ok(0.005 <= gap <= 0.0115, f"beta=4 の差の割合 {gap}")
dt = (here / "sim_ch13_dt_out.txt").read_text(encoding="utf-8")
ok("diff=-0.00268 se=0.00017" in dt and "diff=-0.00014 se=0.00001" in dt, "刻みの比較")

rer = (here / "sim_ch13_rerun_out.txt").read_text(encoding="utf-8")
rr_ = re.findall(r"est=([\d.]+) se=([\d.]+) exact=([\d.]+) (OK|NG)", rer)
ok(len(rr_) == 3 and all(r_[3] == "OK" for r_ in rr_), "再実行の合否")
ok([f"{float(r_[0]):.4f}" for r_ in rr_] == ["0.1719", "0.1708", "0.1747"], "再実行の推定値")
ok(all(abs(float(r_[1]) - 0.0017) < 1e-4 and f"{float(r_[2]):.4f}" == "0.1742" for r_ in rr_), "再実行のSE")

print(f"OK: {n_ok} checks")
