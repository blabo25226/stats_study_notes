"""PR6 第1章の本文と解答の数値・反例・恒等式を確かめる。不一致なら AssertionError（非0で終了）。"""
import numpy as np
import sympy as sp
from scipy.integrate import quad
from scipy.stats import norm

x, y, t, q, v = sp.symbols("x y t q v", real=True)
th, sg, c, g, beta, kk, s, r, al = sp.symbols("theta sigma c gamma beta k s r alpha", positive=True)
inf = np.inf


def zero(expr):
    assert sp.simplify(expr) == 0, sp.simplify(expr)


def close(a, b, tol=1e-8):
    assert abs(a - b) <= tol, (a, b)


# 反例（係数の不連続で C^1 にならない）: X_t = min(t-1, 0) は dX = 1{X<0} dt の解
for tt in [0.0, 0.3, 1.0, 1.7, 3.0]:
    integral = min(tt, 1.0)  # 1{X_s<0} = 1{s<1}
    close(-1 + integral, min(tt - 1, 0))

# 熱核と OU の前進・後退方程式
heat = sp.exp(-(y - x) ** 2 / (2 * t)) / sp.sqrt(2 * sp.pi * t)
zero((sp.diff(heat, t) - sp.diff(heat, y, 2) / 2) / heat)
zero((sp.diff(heat, t) - sp.diff(heat, x, 2) / 2) / heat)
V = sg ** 2 * (1 - sp.exp(-2 * th * t)) / (2 * th)
ou = sp.exp(-(y - x * sp.exp(-th * t)) ** 2 / (2 * V)) / sp.sqrt(2 * sp.pi * V)
zero((sp.diff(ou, t) - th * sp.diff(y * ou, y) - sg ** 2 / 2 * sp.diff(ou, y, 2)) / ou)
zero((sp.diff(ou, t) + th * x * sp.diff(ou, x) - sg ** 2 / 2 * sp.diff(ou, x, 2)) / ou)
# 前進の作用素を始点に使うと合わない
assert sp.simplify((sp.diff(ou, t) - th * sp.diff(x * ou, x) - sg ** 2 / 2 * sp.diff(ou, x, 2)) / ou) != 0

# 定数ドリフト: 両方の方程式と、流れの例
bm = sp.exp(-(y - x - c * t) ** 2 / (2 * t)) / sp.sqrt(2 * sp.pi * t)
zero((sp.diff(bm, t) + c * sp.diff(bm, y) - sp.diff(bm, y, 2) / 2) / bm)
zero((sp.diff(bm, t) - c * sp.diff(bm, x) - sp.diff(bm, x, 2) / 2) / bm)
dens = bm.subs({c: 1, x: 0})
J = dens - sp.diff(dens, y) / 2
J42 = float(J.subs({t: 4, y: 2}))
P = lambda tt: norm.sf((2 - tt) / np.sqrt(tt))
close(P(4), 0.8413, 5e-5)
close(J42, (P(4 + 1e-5) - P(4 - 1e-5)) / 2e-5, 1e-8)
close(J42, 0.75 * 0.2420 / 2, 5e-5)
assert f"{J42:.4f}" == "0.0907"
close(np.exp(-0.5) / np.sqrt(2 * np.pi), 0.2420, 5e-5)
close(0.6065 / 2.5066, 0.2420, 5e-5)

# 円板から流れ出る確率（2次元ブラウン運動）
rr = sp.symbols("R", positive=True)
pd = sp.exp(-rr ** 2 / (2 * t)) / (2 * sp.pi * t)
flux = 2 * sp.pi * rr * (rr / (2 * t)) * pd
zero(sp.diff(1 - sp.exp(-rr ** 2 / (2 * t)), t) + flux)

# L^*p=0 の一般の解 (1+x^2)u = C - 2 c0 (x + x^3/3)
C0, c0 = sp.symbols("C c0", real=True)
u_gen = (C0 - 2 * c0 * (x + x ** 3 / 3)) / (1 + x ** 2)
p_gen = u_gen / (1 + x ** 2)
zero(-x * p_gen - sp.diff((1 + x ** 2) * p_gen, x) / 2 - c0)

# a(x) = 1+x^2, b = -x
a, b = 1 + x ** 2, -x
ps = 2 / (sp.pi * (1 + x ** 2) ** 2)
zero(b * ps - sp.diff(a * ps, x) / 2)
close(quad(sp.lambdify(x, ps, "numpy"), -inf, inf)[0], 1)
close(quad(sp.lambdify(x, x ** 2 * ps, "numpy"), -inf, inf)[0], 1)
cauchy = 1 / (sp.pi * (1 + x ** 2))
zero(b * cauchy - a * sp.diff(cauchy, x) / 2)
zero(-b * sp.diff(sp.atan(x), x) + a * sp.diff(sp.atan(x), x, 2) / 2)  # -b p' + a p''/2 = 0
assert sp.simplify(-sp.diff(b * cauchy, x) + sp.diff(a * cauchy, x, 2) / 2) != 0
for x0 in [0.0, 2.0]:  # m2' = 1 - m2
    m2 = 1 + (x0 ** 2 - 1) * sp.exp(-t)
    zero(sp.diff(m2, t) - (1 - m2))

# 3つの解釈
p = sp.Function("p")(x)
S = sp.Function("S")(x)
bt = sp.Function("b")(x)
for alpha, form in [(0, sp.diff(S ** 2 * p, x) / 2), (sp.Rational(1, 2), S * sp.diff(S * p, x) / 2),
                    (1, S ** 2 * sp.diff(p, x) / 2)]:
    J_gen = (bt + alpha * S * sp.diff(S, x)) * p - sp.diff(S ** 2 * p, x) / 2
    zero(J_gen - (bt * p - form))
zero((bt + al * S * S.diff(x)) * p - (S ** 2 * p).diff(x) / 2
     - (bt * p - (S ** 2 * p.diff(x) / 2 + (1 - al) * S * S.diff(x) * p)))
for alpha, Z, m2inf in [(0, np.pi / 2, 1), (0.5, 2.0, None), (1, np.pi, None)]:
    f = lambda z, a_=alpha: (1 + z * z) ** (-(2 - a_))
    close(quad(f, -inf, inf)[0], Z)
    w = sp.sqrt(1 + x ** 2)
    pal = (1 + x ** 2) ** (-(2 - sp.nsimplify(alpha)))
    zero((-x + sp.nsimplify(alpha) * w * sp.diff(w, x)) * pal - sp.diff(w ** 2 * pal, x) / 2)
# α=1/2, 1 は2次モーメントが発散（打ち切りを広げると増え続ける）
for a_ in [0.5, 1]:
    vals = [quad(lambda z: z * z * (1 + z * z) ** (-(2 - a_)), -L, L, limit=500)[0] for L in [10, 100, 1000]]
    assert vals[1] > vals[0] + 1 and vals[2] > vals[1] + 1

# 回転のある定常流
x1, x2, cc = sp.symbols("x1 x2 c", real=True)
g2 = sp.exp(-(x1 ** 2 + x2 ** 2) / 2) / (2 * sp.pi)
b1, b2 = -x1 - cc * x2, cc * x1 - x2
J1, J2 = b1 * g2 - sp.diff(g2, x1), b2 * g2 - sp.diff(g2, x2)
zero(J1 + cc * x2 * g2)
zero(J2 - cc * x1 * g2)
zero(sp.diff(J1, x1) + sp.diff(J2, x2))

# クラマース方程式（m=1）と調和振動子の例（演習）
U = sp.Function("U")(q)
rho = sp.exp(-beta * (v ** 2 / 2 + U))
Jq = v * rho
Jv = -(U.diff(q) + g * v) * rho - g / beta * rho.diff(v)
zero(Jv + U.diff(q) * rho)
zero(sp.diff(Jq, q) + sp.diff(Jv, v))
h = sp.exp(-beta * (v ** 2 + kk * q ** 2) / 2)
Lstar = -sp.diff(v * h, q) + sp.diff((kk * q + g * v) * h, v) + g / beta * sp.diff(h, v, 2)
zero(Lstar / h)

# 質量が失われる例: x' = x^3
x0 = 1.0
ts = 1 / (2 * x0 ** 2)
xt = lambda s_: x0 / np.sqrt(1 - 2 * x0 ** 2 * s_)


def bump(z):  # 台が [-3,3] の C^2 関数
    return (1 - z * z / 9) ** 3 if abs(z) < 3 else 0.0


def dbump(z):
    return -(2 * z / 3) * (1 - z * z / 9) ** 2 if abs(z) < 3 else 0.0


t3 = (1 - x0 ** 2 / 9) / (2 * x0 ** 2)  # x(t3) = 3
for tt in [0.1, 0.3, t3, 0.7, 2.0]:
    rhs = quad(lambda s_: xt(s_) ** 3 * dbump(xt(s_)), 0, min(tt, t3))[0]
    lhs = (bump(xt(tt)) if tt < ts else 0.0) - bump(x0)
    close(lhs, rhs, 1e-7)
# 増大の条件の積分は ∫ dx/(1+x) で発散
vals = [quad(lambda s_: xt(s_) ** 3 / (1 + xt(s_)), 0, ts - e, limit=500)[0] for e in [1e-2, 1e-4, 1e-6]]
for e, val in zip([1e-2, 1e-4, 1e-6], vals):
    close(val, np.log((1 + xt(ts - e)) / (1 + x0)), 1e-6)
assert vals[2] > vals[1] > vals[0]

# 演習 B2: b = -sign x の弱い定常方程式
for f in [lambda z: np.exp(-(z - 0.7) ** 2), lambda z: z * np.exp(-z * z)]:
    d = 1e-4
    d1 = lambda z: (f(z + d) - f(z - d)) / (2 * d)
    d2 = lambda z: (f(z + d) - 2 * f(z) + f(z - d)) / d ** 2
    val = quad(lambda z: (d1(z) + d2(z) / 2) * np.exp(2 * z), -30, 0)[0] \
        + quad(lambda z: (-d1(z) + d2(z) / 2) * np.exp(-2 * z), 0, 30)[0]
    close(val, 0, 1e-6)
close(quad(lambda z: np.exp(-2 * abs(z)), -30, 30, points=[0])[0], 1)

# 演習 B1: 線形の係数の3つの解釈
for alpha in [0, 0.5, 1]:
    drift = sp.simplify(r * x + sp.nsimplify(alpha) * (s * x) * s)
    zero(drift - (r + sp.nsimplify(alpha) * s ** 2) * x)

# クラマース・モヤル: ポアソン過程の積率 / h -> λ
lam = 1.7
for n in range(1, 6):
    for hh in [1e-4, 1e-5]:
        m = sum(k ** n * np.exp(-lam * hh) * (lam * hh) ** k / np.prod(np.arange(1, k + 1)) for k in range(1, 30))
        assert abs(m / hh - lam) < 50 * lam * lam * hh
# OU の短時間の積率（演習 B3）
for theta, sigma, xx in [(1.3, 0.7, 2.0)]:
    for hh in [1e-5]:
        m = xx * np.expm1(-theta * hh)
        var = sigma ** 2 * (-np.expm1(-2 * theta * hh)) / (2 * theta)
        M1, M2, M4 = m, var + m * m, m ** 4 + 6 * m * m * var + 3 * var ** 2
        close(M1 / hh, -theta * xx, 1e-3)
        close(M2 / hh, sigma ** 2, 1e-3)
        assert M4 / hh < 1e-3


# 数値実験の決定論の部分
def em_law(theta, sigma, x0_, hh, T=1.0):
    n = round(T / hh)
    rr = 1 - theta * hh
    var_sum = sigma ** 2 * hh * sum(rr ** (2 * k) for k in range(n))
    var_closed = sigma ** 2 * (1 - rr ** (2 * n)) / (theta * (2 - theta * hh))
    close(var_sum, var_closed, 1e-12)
    return rr ** n * x0_, var_sum


sq2 = np.sqrt(2)
m4, v4 = em_law(1, sq2, 2, 0.25)
close(m4, 0.6328, 5e-5)
close(v4, 1.0284, 5e-5)
mex, vex = 2 * np.exp(-1), 1 - np.exp(-2)
close(mex, 0.7358, 5e-5)
close(vex, 0.8647, 5e-5)
hs = np.array([1 / 4, 1 / 8, 1 / 16, 1 / 32, 1 / 64])
tv = []
for hh in hs:
    m, var = em_law(1, sq2, 2, hh)
    tv.append(0.5 * quad(lambda z: abs(norm.pdf(z, m, np.sqrt(var)) - norm.pdf(z, mex, np.sqrt(vex))), -12, 14,
                         limit=400)[0])
slope = np.polyfit(np.log(hs), np.log(tv), 1)[0]
print("TV:", " ".join(f"{u:.4f}" for u in tv), "slope", round(slope, 3))
assert abs(slope - 1) <= 0.15  # 実行前に決めた基準
assert [f"{u:.4f}" for u in tv] == ["0.0566", "0.0274", "0.0135", "0.0067", "0.0033"]  # 本文の値と同じか
# 階級の幅の誤差: 中点の密度×幅 と 階級の確率
for theta, sigma, xx, lo, hi in [(0, 1, 0, -3, 3), (1, sq2, 2, -2.5, 4)]:
    m, var = (xx, sigma ** 2) if theta == 0 else (mex, vex)
    sd = np.sqrt(var)
    edges = np.arange(lo, hi + 0.125, 0.25)
    mid = (edges[:-1] + edges[1:]) / 2
    err = np.abs(np.diff(norm.cdf(edges, m, sd)) - norm.pdf(mid, m, sd) * 0.25).max()
    bound = 0.25 ** 3 / 24 / (np.sqrt(2 * np.pi) * sd ** 3)
    print("bin error", f"{err:.2e}", "bound", f"{bound:.2e}")
    assert err <= bound

print("check_ch01: all assertions passed")
