"""第2章の本文と解答の数値・恒等式・有限の反例を確かめる。不一致なら非0で終わる。

目的: 式から計算した値を、本文に書いた値と照合する。合格: すべての assert が通る。
許容誤差は各行に書く。乱数は使わない。
"""
import math
import platform
import sys

import numpy as np
import sympy as sp

sys.dont_write_bytecode = True
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import sim_ch02 as sim  # noqa: E402


def close(a, b, rel=1e-9, abs_=0.0):
    assert math.isclose(a, b, rel_tol=rel, abs_tol=abs_), (a, b)


print("python", platform.python_version(), "numpy", np.__version__, "sympy", sp.__version__)
h, w, z, t, x, y = sp.symbols("h w z t x y", real=True)

# ---- 最初の問い: エネルギーの倍率（行列を直接掛ける） ----
A = sp.Matrix([[1, h], [-h * w ** 2, 1]])
assert sp.simplify(A.T * sp.diag(w ** 2, 1) * A - (1 + h ** 2 * w ** 2) * sp.diag(w ** 2, 1)) == sp.zeros(2)
for hh, n, val in [(0.1, 200, 7.3), (0.01, 10000, 2.7)]:
    u = np.array([1.0, 0.0])
    for _ in range(n):
        u = np.array([u[0] + hh * u[1], u[1] - hh * u[0]])
    close(float(u @ u), val, abs_=0.05, rel=0)

# ---- 局所打ち切り誤差の係数 ----
g = sp.Function("g")
taylor = sum(g(t).diff(t, k) * h ** k / sp.factorial(k) for k in range(5))
tau = g(t) + h * g(t).diff(t) - taylor
assert sp.expand(tau).coeff(h, 2) == -g(t).diff(t, 2) / 2

# ---- 上界に近い例 ----
hh, L, n = 0.01, 1.0, 100
yn = 0.0
for k in range(n):
    yn += hh * (L * (yn - (k * hh) ** 2 / 2) + k * hh)
err = abs(yn - 0.5)
close(err, hh * ((1 + hh * L) ** n - 1) / (2 * L))
bound = hh / (2 * L) * (math.exp(L) - 1)
close(err, 0.00852, abs_=5e-6, rel=0)
close(bound, 0.00859, abs_=5e-6, rel=0)
assert 0.99 <= err / bound < 1

# ---- 上界が悲観的な例 ----
close((math.exp(10) - 1) / 10, 2200, rel=0.01)
bnd = 0.01 * 100 / (2 * 10) * (math.exp(50) - 1)
close(bnd, 2.6e20, rel=0.01)
worst = max(abs(0.9 ** k - math.exp(-0.1 * k)) for k in range(501))
close(worst, 0.019, abs_=5e-4, rel=0)

# ---- 反例 C^2 を外す: 有限和（k<30）で格子上のオイラー法を直接計算 ----
K = 40
for m in (4, 6, 8):
    N = 2 ** m
    ts = np.arange(N) / N
    yN = sum(2 ** (-k / 2) * np.mean(1 - np.cos(2 * np.pi * ((2 ** k * np.arange(N)) % N) / N)) for k in range(K))
    exact = sum(2 ** (-k / 2) for k in range(K))
    tail = sum(2 ** (-k / 2) for k in range(m, K))
    close(exact - yN, tail, rel=1e-9)
    close(sum(2 ** (-k / 2) for k in range(m, 200)), (1 / N) ** 0.5 / (1 - 2 ** -0.5), rel=1e-12)

# ---- sqrt の反例 ----
yv = 0.0
for _ in range(100):
    yv += 0.01 * math.sqrt(abs(yv))
assert yv == 0.0
assert sp.simplify(sp.diff(t ** 2 / 4, t) - sp.sqrt(sp.Symbol("t", positive=True) ** 2 / 4)).subs(t, sp.Symbol("t", positive=True)) == 0

# ---- 丸めを入れた上界の最小点 ----
for p, val in [(1, 1e-8), (4, 4.8e-4)]:
    hs = np.logspace(-10, -1, 900001)
    best = hs[np.argmin(hs ** p + 1e-16 / hs)]
    close(best, (1e-16 / p) ** (1 / (p + 1)), rel=1e-4)
    close(best, val, rel=0.02)

# ---- 2段の次数条件: 一般の f のテイラー展開 ----
b1, b2, c2, a21, ft, fy, f0 = sp.symbols("b1 b2 c2 a21 ft fy f0")
method = h * (b1 + b2) * f0 + h ** 2 * b2 * (c2 * ft + a21 * fy * f0)
exact = h * f0 + h ** 2 / 2 * (ft + fy * f0)
eqs = sp.Poly(sp.expand(method - exact), h, ft, fy, f0).coeffs()
for beta in (sp.Rational(1, 2), sp.Integer(1), sp.Rational(3, 4)):
    sub = {b1: 1 - beta, b2: beta, c2: 1 / (2 * beta), a21: 1 / (2 * beta)}
    assert all(sp.simplify(e.subs(sub)) == 0 for e in eqs)

# ---- 古典的4次: 8条件とスカラー自励系の展開 ----
half = sp.Rational(1, 2)
Am = sp.Matrix([[0, 0, 0, 0], [half, 0, 0, 0], [0, half, 0, 0], [0, 0, 1, 0]])
b = sp.Matrix([sp.Rational(1, 6), sp.Rational(1, 3), sp.Rational(1, 3), sp.Rational(1, 6)])
one = sp.ones(4, 1)
c = Am * one
dot = lambda u, v: sum(u[i] * v[i] for i in range(4))
had = lambda u, v: sp.Matrix([u[i] * v[i] for i in range(4)])
conds = [(dot(b, one), 1), (dot(b, c), half), (dot(b, had(c, c)), sp.Rational(1, 3)),
         (dot(b, Am * c), sp.Rational(1, 6)), (dot(b, had(had(c, c), c)), sp.Rational(1, 4)),
         (dot(b, had(c, Am * c)), sp.Rational(1, 8)), (dot(b, Am * had(c, c)), sp.Rational(1, 12)),
         (dot(b, Am * Am * c), sp.Rational(1, 24))]
assert len(conds) == 8 and all(u == v for u, v in conds)

Y = sp.Symbol("Y")
F = sp.Function("F")(Y)


def ser(shift):
    """F(Y+shift) を h の3次まで（外で h を掛けるので、1歩の式は4次まで正しい）。shift は h の1次以上。"""
    return sum(F.diff(Y, m) / sp.factorial(m) * shift ** m for m in range(4))


def trunc(e):
    return sp.series(e, h, 0, 5).removeO()


k1 = F
k2 = trunc(ser(h / 2 * k1))
k3 = trunc(ser(h / 2 * k2))
k4 = trunc(ser(h * k3))
step = h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
derivs, cur = [], F
for m in range(1, 5):
    derivs.append(cur)
    cur = sp.expand(cur.diff(Y) * F)
true = sum(derivs[m - 1] * h ** m / sp.factorial(m) for m in range(1, 5))
assert sp.expand(trunc(step - true).doit()) == 0

# ---- 安定性関数: b^T A^{k-1} 1 = 1/k! ----
for k in range(1, 5):
    assert dot(b, Am ** (k - 1) * one) == sp.Rational(1, math.factorial(k))
R = {p: sum(z ** k / math.factorial(k) for k in range(p + 1)) for p in (1, 2, 3, 4)}
for p in (1, 2, 3, 4):
    m2 = sp.expand(sp.Abs(1) * (R[p].subs(z, sp.I * y)) * (R[p].subs(z, -sp.I * y)))
    want = {1: 1 + y ** 2, 2: 1 + y ** 4 / 4, 3: 1 - y ** 4 * (3 - y ** 2) / 36,
            4: 1 - y ** 6 * (8 - y ** 2) / 576}[p]
    assert sp.simplify(m2 - want) == 0, p
assert sp.expand(sum(x ** k / sp.factorial(k) for k in range(5))
                 - ((x ** 2 + 2 * x) ** 2 + 8 * (x + sp.Rational(3, 2)) ** 2 + 6) / 24) == 0
# 実軸の端: 細かい格子の総当たりで |R|<=1 の左端を探し、3次式の根と照合
xs = np.linspace(-4, -1e-3, 400000)
for p, want in [(1, -2.0), (2, -2.0), (3, -2.5127), (4, -2.7853)]:
    vals = sum(xs ** k / math.factorial(k) for k in range(p + 1))
    inside = xs[np.abs(vals) <= 1]
    close(inside.min(), want, abs_=2e-4, rel=0)
    assert np.all(np.abs(vals[xs >= inside.min()]) <= 1)
root = min(r.real for r in np.roots([1, 4, 12, 24]) if abs(r.imag) < 1e-9)
close(root, -2.785, abs_=5e-4, rel=0)
for yy, p in [(2 * math.sqrt(2), 4), (math.sqrt(3), 3)]:
    for fac, inside in [(0.999, True), (1.001, False)]:
        v = abs(sum((1j * yy * fac) ** k / math.factorial(k) for k in range(p + 1)))
        assert (v <= 1) == inside
close(abs(sum((2j) ** k / math.factorial(k) for k in range(5))) ** 2, 5 / 9)
close(2 / 50, 0.04)
close(-root / 50, 0.0557, abs_=5e-5, rel=0)
close(-root / 4, 0.70, abs_=5e-3, rel=0)
close(-50 / 32, -1.56, abs_=5e-3, rel=0)
assert abs(1 - 50 / 32) < 1
u_rk = sim.solve(sim.rk4, lambda t, u: -50 * u, 1.0, 0.125, 1)[-1]
close(float(u_rk), 37, rel=0.01)
close(1 - 50 * 0.041, -1.05)

# ---- アダムス・バッシュフォース2段 ----
th = sp.Symbol("th")
f_n, f_n1 = sp.symbols("f_n f_n1")
integ = sp.expand(h * sp.integrate(f_n1 + th * (f_n1 - f_n), (th, 0, 1)))
assert integ == sp.expand(h * (sp.Rational(3, 2) * f_n1 - sp.Rational(1, 2) * f_n))
Yt = lambda s: sum(sp.Symbol(f"d{k}") * s ** k / sp.factorial(k) for k in range(6))
dY = lambda s: sum(sp.Symbol(f"d{k}") * s ** (k - 1) / sp.factorial(k - 1) for k in range(1, 6))
tau_ab = sp.expand(Yt(0) + h * (sp.Rational(3, 2) * dY(0) - dY(-h) / 2) - Yt(h))
assert all(tau_ab.coeff(h, k) == 0 for k in range(3)) and tau_ab.coeff(h, 3) == -sp.Rational(5, 12) * sp.Symbol("d3")

# ---- 零安定でない例 ----
assert sorted(np.roots([1, 4, -5]).real.round(9)) == [-5.0, 1.0]
rho = lambda s: s ** 2 + 4 * s - 5
assert rho(1) == 0 and sp.diff(rho(z), z).subs(z, 1) == 4 * 1 + 2 == 6
defect = sp.expand(Yt(2 * h) + 4 * Yt(h) - 5 * Yt(0) - h * (4 * dY(h) + 2 * dY(0)))
assert all(defect.coeff(h, k) == 0 for k in range(4)) and defect.coeff(h, 4) != 0  # 次数3
eta = 2.0 ** -53
seq = [0.0, eta]
for _ in range(29):
    seq.append(-4 * seq[-1] + 5 * seq[-2])
close(seq[30], eta / 6 * (1 - (-5) ** 30), rel=1e-9)
close(abs(seq[30]), 1.7e4, rel=0.02)

# ---- y'=y の適応刻みと、適応の指数 ----
p = sp.Symbol("p", positive=True)
err_s, tol_s, K, hs_ = sp.symbols("err tol K hs", positive=True)
hnew = hs_ * (tol_s / (K * hs_ ** (p + 1))) ** (1 / (p + 1))
assert sp.simplify(sp.powdenest(K * hnew ** (p + 1), force=True) - tol_s) == 0
tt, yy_, hh, tol = 0.0, 1.0, 1e-3, 1e-3
while tt < 10 - 1e-12:
    hh = min(hh, 10 - tt)
    k1v, k2v = yy_, yy_ + hh * yy_
    e = abs(hh * (k2v - k1v) / 2)
    if e <= tol:
        yy_ += hh * (k1v + k2v) / 2
        tt += hh
    hh *= 0.9 * math.sqrt(tol / e)
glob = abs(yy_ - math.exp(10))
close(glob, 6, rel=0.05)
assert 5500 < glob / tol < 6500

# ---- 惑星の軌道（適応） ----
ts, hs, us, rej = sim.adaptive_kepler()
r = np.hypot(us[:, 0], us[:, 1])
i = 20 + int(np.argmin(hs[20:-1]))
j = int(np.argmax(hs))
assert len(hs) == 735 and rej == 0
close(hs[i], 0.0023, rel=0.03)
close(hs[j], 0.020, rel=0.03)
close(r[i], 0.4, abs_=0.01, rel=0)
close(r[j], 1.6, abs_=0.01, rel=0)
close(float(np.linalg.norm(us[-1][:2] - us[0][:2])), 0.004, rel=0.05)

# ---- 折れ目の問題: 解と、折れ目が格子点に来るときの次数 ----
kink_exact = lambda s: 2 - 2 * math.exp(-s) if s < math.log(2) else math.exp(s) / 2
es = []
for m in (8, 16, 32):
    hk = math.log(2) / m
    v = 0.0
    for _ in range(m + m // 2):
        q1 = 1 + abs(v - 1)
        q2 = 1 + abs(v + hk / 2 * q1 - 1)
        q3 = 1 + abs(v + hk / 2 * q2 - 1)
        q4 = 1 + abs(v + hk * q3 - 1)
        v += hk / 6 * (q1 + 2 * q2 + 2 * q3 + q4)
    es.append(abs(v - kink_exact((m + m // 2) * hk)))
orders = [math.log2(es[k] / es[k + 1]) for k in (0, 1)]
print("kink on grid: order", orders)
assert all(abs(o - 4) < 0.2 for o in orders)

# ---- 演習 ----
y1 = 1 + 0.25 * (-2)
y2 = y1 + 0.25 * (-2 * y1)
assert (y1, y2) == (0.5, 0.25)
close(y2 - math.exp(-1), -0.118, abs_=5e-4, rel=0)
close(0.25 * 4 / (2 * 2) * (2.7183 - 1), 0.430, abs_=5e-4, rel=0)
kk2 = 1 + 2 / 3 * 0.2
close(1 + 0.2 * (0.25 + 0.75 * kk2), 1.22)
close(1.22 - math.exp(0.2), -0.0014, abs_=5e-5, rel=0)
close(1e-4 / 0.3, 1 / 3000)
close(math.sqrt(1e-4 / 0.2), 0.0224, abs_=5e-5, rel=0)
assert math.ceil(1 / math.sqrt(5e-4)) == 45
# B1, C1 の極限
lam, T, y0 = -1.5, 2.0, 1.3
N = 200000
hk = T / N
close((y0 * (1 + hk * lam) ** N - y0 * math.exp(lam * T)) / hk, -lam ** 2 * T / 2 * y0 * math.exp(lam * T), rel=1e-3)
N = 2000
hk = T / N
close((y0 * (1 + hk * lam + (hk * lam) ** 2 / 2) ** N - y0 * math.exp(lam * T)) / hk ** 2,
      -lam ** 3 * T / 6 * y0 * math.exp(lam * T), rel=1e-2)
# B2
for hl in (-0.01, -1.0, -10.0):
    rts = np.roots([1, -2 * hl, -1])
    assert min(rts.real) < -1
tau_lf = sp.expand(Yt(h) - Yt(-h) - 2 * h * dY(0))
assert tau_lf.coeff(h, 3) == sp.Symbol("d3") / 3 and tau_lf.coeff(h, 2) == 0
# B3: 方程式を直接解いて振幅を比べる
for hh, want in [(0.5, 0.9895), (2.0, 1.7e-13), (3.0, 5.7e17)]:
    u = sim.solve(sim.rk4, lambda t, u: np.array([u[1], -u[0]]), [1.0, 0.0], 100 * hh, 100)[-1]
    amp = float(np.hypot(*u))
    close(amp, (1 - hh ** 6 * (8 - hh ** 2) / 576) ** 50, rel=1e-8)
    close(amp, want, rel=0.02)
# 解答で使う付表の値
for a, v in [(-1, 0.3679), (1, 2.7183), (0.2, 1.2214)]:
    close(math.exp(a), v, abs_=5e-5, rel=0)
# 図2.3: 赤い点はオイラー法、2本の破線はその点を通る解
pts = [0.8]
for _ in range(3):
    pts.append(pts[-1] * (1 + 2.5 * 0.25))
for a, v in zip(pts, [0.8, 1.3, 2.1125, 3.433]):
    close(a, v, abs_=5e-4, rel=0)
close(0.8 * math.exp(0.625), 1.495, abs_=5e-4, rel=0)
close(0.8 * math.exp(0.25 * 7.5), 5.217, abs_=5e-4, rel=0)
# 図2.4: 曲線 0.6 exp(0.35(t-0.5))、h=4
fl = lambda v: 0.35 * v
close(sim.midpoint(lambda s, v: fl(v), 0, 0.6, 4), 2.03, abs_=5e-3, rel=0)
close(0.6 + 4 * (fl(0.6) + fl(0.6 + 4 * fl(0.6))) / 2, 2.03, abs_=5e-3, rel=0)
close(0.6 + 4 * fl(0.6), 1.44)
close(1.44 + 0.7 * fl(1.44), 1.79, abs_=5e-3, rel=0)
# 惑星の初期値のエネルギー、実験Bの刻み
close(2.0 ** 2 / 2 - 1 / 0.4, -0.5)
close(math.sqrt(1.6 / 0.4), 2.0)
for a, v in [(0.95 * 0.04, 0.038), (1.05 * 0.04, 0.042), (-0.95 * root / 50, 0.0529), (-1.05 * root / 50, 0.0585)]:
    close(a, v, abs_=5e-5, rel=0)
# C2
gfun = lambda s: s ** 3 + 3 * s ** 2 + 6 * s + 12
assert gfun(-2.5) == 0.125 and gfun(-2.55) < 0 and gfun(-3) == -6 and gfun(-2) == 4
close(gfun(-2.55), -0.37, abs_=0.01, rel=0)
# 2.10節(A): 結果を見た後で加えた中点法の実測次数。合否の基準には使わず、本文の表示値と照合する
fa = lambda s, v: -v + np.sin(s)
exa = (np.sin(5) - np.cos(5)) / 2 + 1.5 * np.exp(-5)
Ea = [abs(sim.solve(sim.midpoint, fa, 1.0, 5.0, N)[-1] - exa) for N in (640, 1280, 2560, 5120)]
shown = ["%.2f" % math.log2(a / b) for a, b in zip(Ea, Ea[1:])]
print("中点法 N=640..5120 の実測次数", ["%.4f" % math.log2(a / b) for a, b in zip(Ea, Ea[1:])])
assert shown == ["1.98", "1.99", "2.00"], shown
print("ALL ASSERTIONS PASSED")
