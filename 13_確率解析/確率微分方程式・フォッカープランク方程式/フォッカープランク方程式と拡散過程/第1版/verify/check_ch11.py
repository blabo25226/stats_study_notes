"""第11章の本文と解答の数値・恒等式の確認。不一致なら非0で終わる。

乱数は使わない。数値実験（有限体積法との比較）は fv_ch11.py。
本文の式を別の方法（記号計算の直接代入、行列指数関数、ODE の数値解、数値積分）で出し直す。
"""
import numpy as np
import sympy as sp
from scipy.integrate import quad, solve_ivp
from scipy.linalg import expm, solve_continuous_lyapunov
from scipy.special import erf, gamma
from scipy.stats import norm, ncx2

from fv_ch11 import fv, closure, stationary_m2

COUNT = 0


def ok(cond, name):
    global COUNT
    assert cond, name
    COUNT += 1


def near(a, b, tol, name):
    ok(abs(a - b) <= tol, f"{name}: {a} != {b}")


x, t, s, eps = sp.symbols("x t sigma epsilon", positive=True)

# 反例 11.3: E[1/|e+W_t|] = 2 Phi(1/sqrt t) - 1 を径方向の数値積分で出す
for tt in [0.25, 1.0, 4.0]:
    # |e+W_t|^2/t は自由度3、非心度 1/t の非心カイ二乗
    val = quad(lambda q: ncx2.pdf(q, 3, 1 / tt) / np.sqrt(tt * q), 0, np.inf, limit=200)[0]
    near(val, 2 * norm.cdf(1 / np.sqrt(tt)) - 1, 1e-7, "inverse bessel")
ok(2 * norm.cdf(1 / np.sqrt(4)) - 1 < 2 * norm.cdf(1) - 1, "減少")


# 命題 11.4: (c) が足りる/足りないの例
def L(f, b, a):
    return sp.expand(b * sp.diff(f, x) + a * sp.diff(f, x, 2) / 2)


ok(L(x**2, -x**2, 2 * x**3) == 0 and L(x, -x**2, 2 * x**3) == -x**2, "P2 only example")

# 例 11.6: CIR の平均と分散（行列指数関数と式 (11.4)）
ka, mu, nu, x0 = 1.3, 0.7, 0.9, 1.8
G = np.array([[0, 0, 0], [ka * mu, -ka, 0], [0, 2 * ka * mu + nu**2, -2 * ka]])
for tt in [0.3, 1.0, 3.0]:
    m = expm(tt * G) @ np.array([1, x0, x0**2])
    mean = mu + (x0 - mu) * np.exp(-ka * tt)
    var = x0 * nu**2 / ka * (np.exp(-ka * tt) - np.exp(-2 * ka * tt)) + mu * nu**2 / (2 * ka) * (1 - np.exp(-ka * tt))**2
    near(m[1], mean, 1e-10, "CIR mean")
    near(m[2] - m[1]**2, var, 1e-10, "CIR var")
    # 非心カイ二乗の遷移分布から
    c = 2 * ka / (nu**2 * (1 - np.exp(-ka * tt)))
    df, nc = 4 * ka * mu / nu**2, 2 * c * x0 * np.exp(-ka * tt)
    near(ncx2.var(df, nc) / (2 * c)**2, var, 1e-10, "CIR var ncx2")
# ヤコビ: h=x(1-x), mu=1/2
kap = sp.symbols("kappa", positive=True)
h = x * (1 - x)
Lh = L(h, kap * (sp.Rational(1, 2) - x), s**2 * h)
ok(sp.simplify(Lh - (kap * (sp.Rational(1, 2) - 2 * h) - s**2 * h)) == 0, "Jacobi h")

# 例題 11.1: ピアソン型
th, nn = sp.symbols("theta nu", positive=True)
ok(L(x**2, -th * x, nn**2 * (1 + x**2)) == sp.expand((nn**2 - 2 * th) * x**2 + nn**2), "pearson Lx2")
p = (1 + x**2)**(-1 - th / nn**2)
ok(sp.simplify(-th * x * p - sp.diff(nn**2 * (1 + x**2) * p, x) / 2) == 0, "pearson flux")
for k, finite in [(2, True), (4, False)]:  # theta=1, nu^2=1: k<3
    I = [quad(lambda y: y**k * (1 + y * y)**-2, 0, R, limit=500)[0] for R in (1e2, 1e3)]
    ok((abs(I[1] - I[0]) < 0.02) == finite, "pearson moment")

# 階層: L x^k
for k in range(1, 8):
    lhs = L(x**k, x - x**3, s**2)
    rhs = k * (x**k - x**(k + 2)) + (s**2 / 2 * k * (k - 1) * x**(k - 2) if k > 1 else 0)
    ok(sp.expand(lhs - rhs) == 0, "hierarchy")

# 定常モーメントの漸化式（数値積分）
for sg in [0.3, 0.7, 2.0]:
    f = lambda y: np.exp((y * y - y**4 / 2 - 0.5) / sg**2)
    Z = quad(f, 0, 12, points=[1], limit=300)[0]
    M = [quad(lambda y: y**k * f(y), 0, 12, points=[1], limit=300)[0] / Z for k in range(9)]
    near(M[4], M[2] + sg**2 / 2, 1e-7, "m4")
    near(M[6], M[4] + 1.5 * sg**2 * M[2], 1e-6, "m6")
    ok(M[2] <= 1 + sg**2 / 2 and M[2] <= (1 + np.sqrt(1 + 2 * sg**2)) / 2, "B2 bounds")

# 打ち切り m6=0
sg = 0.5
A = np.array([[2, -2], [6 * sg**2, 4]])
eq = np.linalg.solve(A, [-sg**2, 0])
near(eq[0], -sg**2 / (2 + 3 * sg**2), 1e-12, "trunc eq")
ok(all(np.linalg.eigvals(A).real > 0), "trunc unstable")
sol = solve_ivp(lambda t_, y: A @ y + [sg**2, 0], (0, 1), [1, 1], rtol=1e-11, atol=1e-13)
near(sol.y[0, -1], -39, 0.5, "trunc t=1")

# ガウス閉包: 正規モーメントから式を作り直す
m, v = sp.symbols("m v")
z = sp.symbols("z")


def nm(k):
    return sp.expand(sum(sp.binomial(k, j) * m**(k - j) * v**sp.Rational(j, 2) * (sp.factorial2(j - 1) if j else 1)
                         for j in range(0, k + 1, 2)))


dm = nm(1) - nm(3)
dv = sp.expand(2 * nm(2) - 2 * nm(4) + s**2 - 2 * m * dm)
ok(sp.expand(dm - (m - m**3 - 3 * m * v)) == 0, "closure m")
ok(sp.expand(dv - (2 * v * (1 - 3 * m**2 - 3 * v) + s**2)) == 0, "closure v")

# 平衡点と安定性を、多項式の根から総当たりで求める
for sg in [0.05, 0.2, 0.4, 0.55, 0.57, 0.58, 0.7, 2.0]:
    sols = sp.solve_poly_system([dm, dv.subs(s, sp.nsimplify(sg))], m, v)
    pts = []
    for a_, b_ in sols:
        a_, b_ = complex(sp.N(a_, 30)), complex(sp.N(b_, 30))
        if abs(a_.imag) < 1e-12 and abs(b_.imag) < 1e-12 and b_.real >= 0:
            pts.append((a_.real, b_.real))
    ok(len(pts) == (5 if sg**2 < 1 / 3 else 1), f"count {sg} {pts}")
    stable = 0
    for a_, b_ in pts:
        J = np.array([[1 - 3 * a_**2 - 3 * b_, -3 * a_], [-12 * a_ * b_, 2 - 6 * a_**2 - 12 * b_]])
        stable += all(np.linalg.eigvals(J).real < 0)
    ok(stable == (3 if sg**2 < 1 / 3 else 1), f"stable {sg} {stable}")

# 表 11.3
table = {0.2: (0.979, 0.352, 0.969, 0.010, 0.979), 0.4: (0.893, 0.400, 0.861, 0.046, 0.907),
         0.55: (0.840, 0.446, 0.652, 0.116, 0.768), 0.7: (0.832, 0.497), 2.0: (1.290, 1.000)}
for sg, row in table.items():
    near(stationary_m2(sg) if sg < 1.5 else
         quad(lambda y: y * y * np.exp((y * y - y**4 / 2) / 4), 0, 12)[0] / quad(lambda y: np.exp((y * y - y**4 / 2) / 4), 0, 12)[0],
         row[0], 5e-4, "true m2")
    near((1 + np.sqrt(1 + 6 * sg**2)) / 6, row[1], 5e-4, "v0")
    if len(row) > 2:
        r = np.sqrt(1 - 3 * sg**2)
        near((1 + r) / 2, row[2], 5e-4, "m^2")
        near((1 - r) / 6, row[3], 5e-4, "v")
        near((2 + r) / 3, row[4], 5e-4, "m2 branch")
for sg, lna_v in [(0.2, .010), (0.4, .040), (0.55, .076), (0.7, .123), (2.0, 1.0)]:
    near(sg**2 / 4, lna_v, 6e-4, "lna column")
near(np.sqrt(2) * gamma(.75) / gamma(.25), 0.478, 5e-4, "large sigma")
near(quad(lambda y: y * y * np.exp(-y**4 / 2), 0, 8)[0] / quad(lambda y: np.exp(-y**4 / 2), 0, 8)[0], 0.478, 5e-4, "large sigma quad")

# 例題 11.2 単峰
for sg, tv, cv in [(0.4, .067, .067), (1.0, .290, .274), (2.0, .732, .667)]:
    f = lambda y: np.exp(-(y * y + y**4 / 2) / sg**2)
    near(quad(lambda y: y * y * f(y), 0, 12)[0] / quad(f, 0, 12)[0], tv, 5e-4, "uni true")
    near((np.sqrt(1 + 6 * sg**2) - 1) / 6, cv, 5e-4, "uni closure")

# 例題（短い時間）: 有限体積法と閉包
for sg in [0.4, 0.7]:
    tt = 0.02
    fvm = fv(sg, 3200, [tt])[0][0]
    approx = 1 - 1.5 * sg**2 * tt**2
    near((1 - fvm) / (1 - approx), 1.0, 0.08, "short time fv")
    near((1 - closure(sg, [tt])[0][0]) / (1 - approx), 1.0, 0.08, "short time closure")
g = x - x**3
ok(sp.expand(L(g, g, s**2).subs(x, 1) + 3 * s**2) == 0, "Lg(1)")

# 反例 c32: |b'|<=1
u = sp.symbols("u", positive=True)
db = sp.diff(u**sp.Rational(3, 2) / (1 + sp.sqrt(u)), u)
ok(sp.simplify(db - (sp.Rational(3, 2) * sp.sqrt(u) + u) / (1 + sp.sqrt(u))**2) == 0, "b'")
ok(all(float(db.subs(u, q)) <= 1 for q in [1e-6, .1, 1, 10, 1e6]), "b' bound")

# 例題 11.3: 雑音が場所による線形の系
for e in [0.01, 0.2]:
    sol = solve_ivp(lambda t_, y: [-2 * y[0] + (1 + np.exp(-t_))**2, -(2 - e) * y[1] + e * (1 + np.exp(-t_))**2],
                    (0, 3), [0, 0], rtol=1e-11, atol=1e-13)
    near(sol.y[0, -1], (1 - np.exp(-6)) / 2 + 2 * (np.exp(-3) - np.exp(-6)) + 3 * np.exp(-6), 1e-8, "Sigma")
    # 2次モーメントの方程式（原点まわり）から分散を出し直す
    s2 = solve_ivp(lambda t_, y: [-y[0], -2 * y[1] + e * (1 + 2 * y[0] + y[1])], (0, 3), [1, 1], rtol=1e-11, atol=1e-13)
    near(s2.y[1, -1] - s2.y[0, -1]**2, sol.y[1, -1], 1e-8, "exact var")
    near(e / (2 - e) - e / 2, e**2 / (2 * (2 - e)), 1e-15, "stationary diff")

# 反例 11.12 の分散
ok(sp.simplify(sp.integrate(sp.exp(2 * (t - u)), (u, 0, t)) - (sp.exp(2 * t) - 1) / 2) == 0, "var Y")

# WKB の展開を2次元の一般の係数で記号計算
X, Y_ = sp.symbols("X Y")
V, K = sp.Function("V")(X, Y_, t), sp.Function("K")(X, Y_, t)
b = [sp.Function("b1")(X, Y_), sp.Function("b2")(X, Y_)]
a11, a12, a22 = [sp.Function(n)(X, Y_) for n in ("a11", "a12", "a22")]
a = [[a11, a12], [a12, a22]]
q = [X, Y_]
E = sp.exp(-V / eps)
P = K * E
res = sp.diff(P, t) + sum(sp.diff(b[i] * P, q[i]) for i in range(2)) - eps / 2 * sum(
    sp.diff(a[i][j] * P, q[i], q[j]) for i in range(2) for j in range(2))
res = sp.expand(sp.simplify(res / E) * 1)
HJ = sp.diff(V, t) + sum(b[i] * sp.diff(V, q[i]) for i in range(2)) + sum(
    a[i][j] * sp.diff(V, q[i]) * sp.diff(V, q[j]) for i in range(2) for j in range(2)) / 2
drift = [b[i] + sum(a[i][j] * sp.diff(V, q[j]) for j in range(2)) for i in range(2)]
TR = sp.diff(K, t) + sum(sp.diff(drift[i] * K, q[i]) for i in range(2)) - K / 2 * sum(
    a[i][j] * sp.diff(V, q[i], q[j]) for i in range(2) for j in range(2))
rest = sum(sp.diff(a[i][j] * K, q[i], q[j]) for i in range(2) for j in range(2))
ok(sp.simplify(sp.expand(res - (-K * HJ / eps + TR - eps / 2 * rest))) == 0, "WKB expansion")

# 命題 11.13(b)、例題 11.4
p = (1 + x**2)**(-1 - 1 / eps)
ok(sp.simplify(-x * p - eps * sp.diff((1 + x**2) * p, x) / 2) == 0, "wkb tail flux")
# (c): 非対称な安定行列
A = np.array([[-1.0, 2.0], [-0.3, -0.5]])
a_ = np.array([[1.0, 0.3], [0.3, 0.7]])
S = solve_continuous_lyapunov(A, -a_)
Pm = np.linalg.inv(S)
ok(np.allclose(Pm @ A + A.T @ Pm + Pm @ a_ @ Pm, 0), "HJ linear")
near(np.trace(A + a_ @ Pm), np.trace(a_ @ Pm) / 2, 1e-12, "transport linear")

# 表 11.4（有限体積法）の値と判定
rows = [(0.2, 1, .989, .010, .989, .010), (0.2, 50, .984, .011, .984, .010), (0.4, 1, .952, .048, .954, .041),
        (0.4, 50, .392, .740, .928, .047), (0.7, 5, .406, .667, .510, .309), (0.7, 50, .000, .832, .000, .497)]
verdict = {(0.2, 1): (True, True), (0.2, 50): (True, True)}
for sg, tt, fm, fvv, cm, cv in rows:
    r = fv(sg, 1600, [float(tt)])[0]
    c = closure(sg, [float(tt)])[0]
    ln = (1.0, sg**2 * (1 - np.exp(-4 * tt)) / 4)
    near(r[0], fm, 6e-4, "fv mean")
    near(r[1], fvv, 6e-4, "fv var")
    near(c[0], cm, 6e-4, "cl mean")
    near(c[1], cv, 6e-4, "cl var")
    j = tuple(abs(z_[0] - r[0]) <= .05 and abs(z_[1] - r[1]) <= .1 * r[1] for z_ in (c, ln))
    ok(j == verdict.get((sg, tt), (False, False)), f"verdict {sg} {tt} {j}")
near(0.5 / 0.04, 12.5, 1e-12, "exponent")
# 歪み（左の裾）
from fv_ch11 import decompose
xs, lam, Q, lp = decompose(0.4, 1600)
h_ = xs[1] - xs[0]
p0 = np.zeros(1600)
k = int(np.floor(4 / h_ - .5))
w = (1 - xs[k]) / h_
p0[k], p0[k + 1] = 1 - w, w
c0 = sum(p0[i] * np.exp((lp[k] - lp[i]) / 2) * Q[i] for i in (k, k + 1))
pt = np.exp((lp - lp[k]) / 2) * (Q @ (np.exp(np.minimum(lam, 0)) * c0))
mm = pt @ xs
ok(pt @ (xs - mm)**3 < 0, "left skew")

# 演習 B3
S = solve_continuous_lyapunov(np.array([[-1.0, 0], [1, -1]]), -np.diag([1.0, 0]))
ok(np.allclose(S, [[.5, .25], [.25, .25]]), "B3")
# 演習 B4
c_, x0_ = sp.symbols("c x0")
sv = (1 - sp.exp(-2 * t)) / 2
Vb = (x - x0_ * sp.exp(-t))**2 / (2 * sv)
Kb = (2 * sp.pi * eps * sv)**sp.Rational(-1, 2)
ok(sp.simplify(sp.diff(Vb, t) - x * sp.diff(Vb, x) + sp.diff(Vb, x)**2 / 2) == 0, "B4 HJ")
ok(sp.simplify(sp.diff(Kb, t) + sp.diff((-x + sp.diff(Vb, x)) * Kb, x) - Kb / 2 * sp.diff(Vb, x, 2)) == 0, "B4 transport")
# 演習 C1: 線形の場合に P'=-PA-A^TP-PaP と Sigma の方程式
A = np.array([[-1.0, 2.0], [-0.3, -0.5]])
S0 = np.eye(2)
sol = solve_ivp(lambda t_, y: (-(y.reshape(2, 2) @ A) - A.T @ y.reshape(2, 2) - y.reshape(2, 2) @ a_ @ y.reshape(2, 2)).ravel(),
                (0, 1), np.linalg.inv(S0).ravel(), rtol=1e-11, atol=1e-13)
sol2 = solve_ivp(lambda t_, y: (A @ y.reshape(2, 2) + y.reshape(2, 2) @ A.T + a_).ravel(), (0, 1), S0.ravel(), rtol=1e-11, atol=1e-13)
ok(np.allclose(np.linalg.inv(sol.y[:, -1].reshape(2, 2)), sol2.y[:, -1].reshape(2, 2), atol=1e-7), "C1")

# 独立検証の指摘への対応
# 命題 11.4 の逆向きの例: b=0, a=x^4
ok(L(x, 0, x**4) == 0 and L(x**2, 0, x**4) == x**4, "P1 only example")

# 表 11.4: 9通りの本文の値と FV・閉包・LNA の計算を照合
import pathlib
import re
from fv_ch11 import lna
tex = (pathlib.Path(__file__).resolve().parents[1] / "parts" / "ch11.tex").read_text(encoding="utf-8")
rows = re.findall(r"^(0\.[247]) & (\d+) & ([\d.]+) & ([\d.]+) & ([\d.]+)、([\d.]+) & (合|否) & ([\d.]+)、([\d.]+) & (合|否)", tex, re.M)
ok(len(rows) == 9, "table rows")
for r in rows:
    sg, tt = float(r[0]), float(r[1])
    ref = fv(sg, 1600, [tt])[0]
    for got, mtext, vtext, mark in [(closure(sg, [tt])[0], r[4], r[5], r[6]), (lna(sg, [tt])[0], r[7], r[8], r[9])]:
        near(float(mtext), got[0], 5.1e-4, f"table mean {sg} {tt}")
        near(float(vtext), got[1], 5.1e-4, f"table var {sg} {tt}")
        passed = abs(ref[0] - got[0]) <= 0.05 and abs(ref[1] - got[1]) <= 0.1 * ref[1]
        ok(passed == (mark == "合"), f"table judge {sg} {tt}")
    near(float(r[2]), ref[0], 5.1e-4, f"table FV mean {sg} {tt}")
    near(float(r[3]), ref[1], 5.1e-4, f"table FV var {sg} {tt}")

# dX=-X^3 dt+sqrt(eps) dW: 定常分散と上界
for ee in [1e-4, 1e-2, 1.0]:
    w_ = ee**0.25
    num = quad(lambda y: y**2 * np.exp(-y**4 / 2), -8, 8)[0] / quad(lambda y: np.exp(-y**4 / 2), -8, 8)[0]
    m2st = quad(lambda q: q**2 * np.exp(-q**4 / (2 * ee)), -8 * w_, 8 * w_)[0] / quad(lambda q: np.exp(-q**4 / (2 * ee)), -8 * w_, 8 * w_)[0]
    near(m2st / np.sqrt(ee), num, 1e-7, "quartic scaling")
    ok(m2st <= np.sqrt(ee / 2), "quartic bound")
near(num, np.sqrt(2) * gamma(0.75) / gamma(0.25), 1e-9, "quartic const")
near(num, 0.478, 5e-4, "quartic 0.478")

# 解答 B2(3): 二重井戸の定常 m2 は sigma->0 で 1
vals = [stationary_m2(sg) for sg in [0.2, 0.1, 0.05]]
ok(abs(vals[2] - 1) < abs(vals[1] - 1) < abs(vals[0] - 1) and abs(vals[2] - 1) < 5e-3, "m2 -> 1")

print(f"check_ch11: {COUNT} checks passed")
