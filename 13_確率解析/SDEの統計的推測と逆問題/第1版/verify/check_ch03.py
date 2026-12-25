"""第3章の数値・恒等式・有限の反例の検算。不一致なら非0で終了する。"""
import sys

import numpy as np
import sympy as sp
from scipy.stats import norm

FAIL = []


def check(name, cond):
    if not cond:
        FAIL.append(name)
    print(("ok " if cond else "NG ") + name)


def close(a, b, tol):
    return abs(a - b) <= tol


# 例題: Δ固定の極限
ts = lambda th, d: (1 - np.exp(-th * d)) / d
ss = lambda th, d, s2=1.0: s2 * (1 - np.exp(-2 * th * d)) / (2 * th * d)
check("bias 0.5", close(ts(1, .5), .787, 5e-4) and close(ss(1, .5), .632, 5e-4))
check("bias 0.1", close(ts(1, .1), .952, 5e-4) and close(ss(1, .1), .907, 1e-3))
# 演習 A1
check("A1", close(ts(2, .25), 1.574, 1e-3) and close(ss(2, .25), .632, 5e-4))
# A2
check("A2 coverage", close(norm.cdf(1.96 + 1 / np.sqrt(2)) - norm.cdf(-1.96 + 1 / np.sqrt(2)), .89, 3e-3))
# A3
s = 4.5 / 2
check("A3", close(s * np.sqrt(2 / 800), .1125, 1e-12) and close(s - 1.96 * .1125, 2.03, 5e-3)
      and close(s + 1.96 * .1125, 2.47, 5e-3))

# ケスラーの展開（記号計算）
x, D = sp.symbols("x D")
b = sp.Function("b")(x)
a = sp.Function("a")(x)
L = lambda f: b * sp.diff(f, x) + a / 2 * sp.diff(f, x, 2)
m1 = x + D * L(x) + D**2 / 2 * L(L(x))
m2 = x**2 + D * L(x**2) + D**2 / 2 * L(L(x**2))
var = sp.expand((m2 - m1**2).doit())
var2 = sum(var.coeff(D, k) * D**k for k in (0, 1, 2))
claim = D * a + D**2 * (b * sp.diff(a, x) / 2 + a * sp.diff(b, x) + a * sp.diff(a, x, 2) / 4)
check("Kessler variance", sp.simplify(sp.expand(var2 - claim)) == 0)
check("Kessler mean", sp.simplify(L(L(x)) - (b * sp.diff(b, x) + a * sp.diff(b, x, 2) / 2)) == 0)
# CIR（演習 B2）
k, mm, g = sp.symbols("k mm g", positive=True)
exact_var = x * g**2 / k * (sp.exp(-k * D) - sp.exp(-2 * k * D)) + mm * g**2 / (2 * k) * (1 - sp.exp(-k * D))**2
ser = sp.series(exact_var, D, 0, 3).removeO()
claim_cir = claim.subs({b: k * (mm - x), a: g**2 * x}).doit()
check("CIR var", sp.simplify(ser - claim_cir) == 0)

# 2次の式を使う推定量の極限
for d, th_, s_ in ((.5, 1.08, 1.37), (.1, 1.002, 1.007)):
    phi = np.exp(-d)
    thk = (1 - np.sqrt(2 * phi - 1)) / d
    sk = (1 - phi**2) / 2 / (d * (1 - thk * d))
    check(f"kessler limit {d}", close(thk, th_, 5e-3) and close(sk, s_, 5e-3))
    zg = np.linspace(-3, .999, 400000)
    m = 1 - zg + zg**2 / 2
    check(f"kessler unique {d}", close(zg[np.argmin((m - phi)**2)] / d, thk, 1e-4))

# 混合正規の例
check("studentize var", close((1 + 16) / 2 * (1 + 1 / 16) / 2, 4.52, 5e-3))
from scipy.optimize import brentq
q = brentq(lambda q: .5 * (2 * norm.cdf(q / 2) - 1) + .5 * (2 * norm.cdf(q / 8) - 1) - .95, 1, 40)
check("mixture quantile", close(q, 13.2, .05))
check("coverage", 2 * norm.cdf(q / 2) - 1 > .999999 and close(2 * norm.cdf(q / 8) - 1, .90, 1e-3))
# 例3.22 の情報量: sqrt(n)(beta_hat-beta) の分散の逆数と (1/(2T))∫(∂a/a)^2 dt が 1/{4(β+Γ)^2} で一致
_rng = np.random.default_rng(13)
for G_ in (0, 3):
    b_, n_ = 1.0, 400
    Z2 = _rng.chisquare(n_ // 2, 400000)          # 後半 n/2 個の Z^2 の和
    err = np.sqrt(n_) * (b_ + G_) * (2 * Z2 / n_ - 1)
    info = 1 / (4 * (b_ + G_)**2)
    check(f"info random {G_}", close(err.var() * info, 1, .01) and close(.5 * .5 / (b_ + G_)**2, info, 1e-15))
# 反例の段落: s_hat の極限 (1+β+Γ)/2
_n = 400000
for G_ in (0, 3):
    s_hat = (_rng.normal(0, np.sqrt(1 / _n), _n // 2)**2).sum() + (_rng.normal(0, np.sqrt((1 + G_) / _n), _n // 2)**2).sum()
    check(f"s_hat limit {G_}", close(s_hat, (1 + 1 + G_) / 2, .02))
# 例題（比例する雑音）の区間
check("gbm interval", close(.5 - 1.96 * .5 * np.sqrt(2 / 200), .40, 5e-3) and close(.5 + 1.96 * .5 * np.sqrt(2 / 200), .60, 5e-3))
# 厳密な推定量の分散 (e^{2θΔ}-1)/(nΔ^2) の最小点
xo = brentq(lambda x_: np.exp(2 * x_) * (1 - x_) - 1, .3, 1.5)
gr = np.linspace(.3, 1.5, 120001)
check("optimal spacing", close(xo, .80, 5e-3) and close(gr[np.argmin(np.expm1(2 * gr) / gr**2)], xo, 1e-4))
# 双安定の例: σ→0 で theta1 の標準偏差×√T は √θ1 に、相関は 1 に近づく（X≈N(c, σ^2/(4θ1))）
zn, wn = np.polynomial.hermite_e.hermegauss(20)
wn = wn / wn.sum()
corr = []
for sig in (.5, .2, .02):
    th1, th2 = 1.0, 1.0
    xq = np.sqrt(th1 / th2) + sig / np.sqrt(4 * th1) * zn
    F_ = np.c_[xq, -xq**3]
    cov_ = sig**2 * np.linalg.inv(F_.T @ (wn[:, None] * F_))
    sd1 = np.sqrt(cov_[0, 0])
    corr.append(cov_[0, 1] / np.sqrt(cov_[0, 0] * cov_[1, 1]))
    print("double well", sig, sd1, corr[-1])
check("double well sd", close(sd1, np.sqrt(th1), .01))
check("double well corr", corr[0] < corr[1] < corr[2] and corr[2] > .999)

# 有限標本の恒等式（和の取り方、残差の分解）
rng = np.random.default_rng(3)
d, th = .3, 1.3
phi = np.exp(-th * d)
n = 50
X = np.empty(n + 1)
X[0] = .7
eta = rng.normal(0, .4, n)
for i in range(n):
    X[i + 1] = phi * X[i] + eta[i]
A, B = X[:-1], X[1:]
dX = B - A
check("trapezoid identity", close(((A + B) / 2 * dX).sum(), (X[-1]**2 - X[0]**2) / 2, 1e-12))
check("right identity", close((B * dX).sum(), (X[-1]**2 - X[0]**2 + (dX**2).sum()) / 2, 1e-12))
ph = (A * B).sum() / (A * A).sum()
R = ((B - ph * A)**2).sum()
check("RSS decomposition", close(R, (eta**2).sum() - (A * eta).sum()**2 / (A * A).sum(), 1e-10))
# Var m_n の上界（厳密値と比べる）
for n_, d_ in ((100, .1), (1000, .01)):
    phi = np.exp(-d_)
    v = .5
    i = np.arange(n_)
    exact = 2 * v**2 * (phi**(2 * np.abs(i[:, None] - i[None, :]))).sum() / n_**2
    check(f"var m_n {n_}", exact <= 2 * v**2 / n_ * (1 + phi**2) / (1 - phi**2) <= 4 * v**2 / (n_ * d_))
# v_Δ の下界
dd = np.linspace(1e-6, .5, 1000)
check("vDelta lower", np.all((1 - np.exp(-2 * dd)) / 2 >= dd / 2))
# 偏りの主要項
check("rate lead", close((ts(1, 1e-3) - 1) / 1e-3, -.5, 1e-3) and close((ss(1, 1e-3) - 1) / 1e-3, -1, 1e-3))

# 滑らかさを外す反例: E X_Δ ~ (2/3)sqrt(2/π)Δ^{3/2}（対照変量つきのモンテカルロ）
rng = np.random.default_rng(5)
Dlt, m, N = .01, 400, 200000
h = Dlt / m
Xs = np.zeros(N)
integ = np.zeros(N)
for i in range(m):
    dw = rng.normal(0, np.sqrt(h), N)
    new = Xs + np.abs(Xs) * h + dw
    integ += (np.abs(Xs) + np.abs(new)) / 2 * h
    Xs = new
lead = 2 / 3 * np.sqrt(2 / np.pi) * Dlt**1.5
est, se = integ.mean(), integ.std() / np.sqrt(N)
print("counterexample", est, lead, se)
check("abs drift order", close(est / lead, 1, .03))

# 演習 B4: 対数正規の平均と分散
k_, g_, d_ = .4, .8, .2
z = np.linspace(-10, 10, 200001)
w = norm.pdf(z)
r = np.exp((k_ - g_**2 / 2) * d_ + g_ * np.sqrt(d_) * z) - 1
mean = np.trapz(r * w, z)
v_ = np.trapz((r - mean)**2 * w, z)
check("B4", close(mean, np.exp(k_ * d_) - 1, 1e-8) and close(v_, np.exp(2 * k_ * d_) * (np.exp(g_**2 * d_) - 1), 1e-8))

# 演習 D1: 周辺分布の共分散
phi, th, om = np.exp(-.7 * .3), .7, .5
c = (1 - phi) / th
cov = .2 * np.eye(4) + c**2 * om**2 * np.ones((4, 4))
ev = np.linalg.eigvalsh(cov)
check("D1 eigen", close(ev[-1], .2 + 4 * c**2 * om**2, 1e-12) and close(ev[0], .2, 1e-12))

# 一般の情報量: OU
check("I_b bias", close(.5 * (-(1.7)**2 / (2 * 1.7)) * (2 * 1.7), -1.7**2 / 2, 1e-12))

if FAIL:
    print("FAILED:", FAIL)
    sys.exit(1)
print("all checks passed")

# 追加の例題の検算
Xh = np.array([2., 1, 1, 0, 1])
ph = (Xh[:-1] * Xh[1:]).sum() / (Xh[:-1]**2).sum()
Rh = ((Xh[1:] - ph * Xh[:-1])**2).sum()
chk = 2 * np.log(2)
extra = [close(ph, .5, 1e-12), close(Rh, 1.5, 1e-12), close(Rh / 2, .75, 1e-12),
         close(2 * chk * (Rh / 4) / (1 - ph**2), chk, 1e-12), close(chk, 1.39, 5e-3),
         close((4 / 4000)**(1 / 3), .1, 1e-12), close(2 / (4000 * .1), .005, 1e-12), close(.1**2 / 4, .0025, 1e-12)]
dg = np.linspace(.02, .3, 28001)
extra.append(close(dg[np.argmin(2 / (4000 * dg) + dg**2 / 4)], .1, 1e-4))
# CIR の正規方程式
rng = np.random.default_rng(7)
Xc = rng.uniform(.5, 2, 30)
A_, B_ = Xc[:-1], Xc[1:]
dXc, d_ = B_ - A_, .2
W = 1 / np.sqrt(A_ * d_)
coef = np.linalg.lstsq(np.c_[d_ * W, -A_ * d_ * W], dXc * W, rcond=None)[0]
extra.append(close(d_ * (coef[0] * (1 / A_).sum() - coef[1] * len(A_)), (dXc / A_).sum(), 1e-8))
extra.append(close(d_ * (coef[0] * len(A_) - coef[1] * A_.sum()), Xc[-1] - Xc[0], 1e-8))
if not all(extra):
    print("FAILED extra", extra)
    sys.exit(1)
print("extra checks passed")

# 条件付きの3次・4次モーメント（記号計算）と CIR の間隔固定の極限
y = sp.symbols("y")
by, ay = sp.Function("b")(y), sp.Function("a")(y)
Ly = lambda f: by * sp.diff(f, y) + ay / 2 * sp.diff(f, y, 2)
M = {k: sp.expand((D * Ly((y - x)**k) + D**2 / 2 * Ly(Ly((y - x)**k))).doit().subs(y, x).doit()) for k in (1, 2, 3, 4)}
b0, a0 = by.subs(y, x), ay.subs(y, x)
ap = sp.diff(a0, x)
e3 = sp.expand(M[3] - 3 * b0 * D * M[2] + 3 * (b0 * D)**2 * M[1] - (b0 * D)**3)
e4 = sp.expand(M[4] - 4 * b0 * D * M[3] + 6 * (b0 * D)**2 * M[2])
m34 = [sp.simplify(e3.coeff(D, 2) - sp.Rational(3, 2) * a0 * ap) == 0, sp.simplify(e3.coeff(D, 1)) == 0,
       sp.simplify(e4.coeff(D, 2) - 3 * a0**2) == 0, sp.simplify(e4.coeff(D, 1)) == 0]
kv, mv, gv, dv = 1.3, 1.0, .8, .4
phi = np.exp(-kv * dv)
shape, rate = 2 * kv * mv / gv**2, 2 * kv / gv**2
rng = np.random.default_rng(11)
Xg = rng.gamma(shape, 1 / rate, 2_000_000)
V = Xg * gv**2 / kv * (phi - phi**2) + mv * gv**2 / (2 * kv) * (1 - phi)**2
lim = gv**2 / (kv * dv) * (phi - phi**2 + mv * kv * (1 - phi)**2 / (2 * kv * mv - gv**2))
m34.append(close((V / Xg).mean() / dv / lim, 1, 3e-3))
if not all(m34):
    print("FAILED moments", m34)
    sys.exit(1)
print("moment checks passed")

# tanh の例: F = 1/3
xg = np.linspace(-30, 30, 600001)
dens = 1 / (2 * np.cosh(xg)**2)
if not (close(np.trapz(dens, xg), 1, 1e-8) and close(np.trapz(np.tanh(xg)**2 * dens, xg), 1 / 3, 1e-8)):
    sys.exit("FAILED tanh")
print("tanh ok")

# prop:03-second: expansion of the second-order limit and the numbers in the text
def _check_second():
    import math
    import sympy as sp
    h = sp.symbols("h", positive=True)
    ser = sp.series(1 - sp.sqrt(2 * sp.exp(-h) - 1), h, 0, 4).removeO()
    assert sp.simplify(ser - (h + h**3 / 6)) == 0
    n, D = 1.8e6, 0.1
    var = 2 / (n * D)
    assert abs(var - 1.11e-5) < 1e-7
    assert abs((D / 2) ** 2 - 2.5e-3) < 1e-12
    assert abs((D**2 / 6) ** 2 - 2.8e-6) < 1e-7
    assert abs((D**2 / 6) / math.sqrt(var) - 0.5) < 1e-9
    assert abs(n * D**5 - 18) < 1e-9
    k = (1 - math.sqrt(2 * math.exp(-D) - 1)) / D
    assert abs(k - 1 - D**2 / 6) < D**3
    print("second-order rate checks passed")


_check_second()
