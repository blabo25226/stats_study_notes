"""第1章（求積法と1階方程式）の本文と解答の主張を確かめる。

記号計算（sympy）と常微分方程式の数値積分（scipy）を使う。乱数は使わない。
不一致があれば assert で非0終了する。
"""
import numpy as np
import sympy as sp
from scipy.integrate import quad, solve_ivp

t, x, y, a, k, d, w0, w, c, y0, x0 = sp.symbols("t x y a k d w0 w c y0 x0", real=True)


def zero(e):
    e = sp.simplify(e)
    if e != 0:
        e = sp.simplify(e.rewrite(sp.exp))
    assert e == 0, e


def ivp(f, t0, t1, z0):
    s = solve_ivp(f, (t0, t1), np.atleast_1d(np.array(z0, dtype=float)), rtol=1e-11, atol=1e-13)
    assert s.success
    return s.y[:, -1]


# ---------- 変数分離 ----------
logi = x0 * sp.exp(t) / (1 - x0 + x0 * sp.exp(t))
zero(logi.diff(t) - logi * (1 - logi))
zero(logi.subs(t, 0) - x0)
for v in (0, 1):
    zero(logi.subs(x0, v) - v)
for v, side in ((sp.Integer(2), -1), (sp.Rational(-1, 2), 1)):
    ts = sp.log((v - 1) / v)
    assert sp.sign(ts.evalf()) == side
    zero(1 - v + v * sp.exp(ts))
    val = float(logi.subs({x0: v, t: ts - side * sp.Rational(1, 1000)}))
    assert abs(val) > 500
for v in (0.3, 0.7):
    for T in (-3.0, 3.0):
        assert np.isclose(ivp(lambda s, z: z * (1 - z), 0, T, v)[0], float(logi.subs({x0: v, t: T})), rtol=1e-8)
blow = x0 / (1 - x0 * t)
zero(blow.diff(t) - blow**2)
# オスグッド：int_eps^{1/2} dz/(z|log z|) = log|log eps| - log log 2
for eps in (1e-2, 1e-6):
    val = quad(lambda s: 1.0, np.log(np.log(2)), np.log(-np.log(eps)))[0]
    direct = quad(lambda z: 1 / (z * abs(np.log(z))), eps, 0.5, limit=200)[0]
    assert np.isclose(val, direct, rtol=1e-7)
# g = 3|x|^{2/3}：積分は delta^{1/3}、解は 0 と t^3
assert np.isclose(quad(lambda z: z ** (-2 / 3) / 3, 0, 0.5)[0], 0.5 ** (1 / 3), rtol=1e-7)
for v in (-1.3, 0.0, 0.8):
    assert np.isclose(3 * v**2, 3 * abs(v**3) ** (2 / 3))

# ---------- 1階線形 ----------
for al in (-2, 3):
    zero(t * sp.diff(al * t**2, t) - 2 * al * t**2)
m0 = sp.symbols("m0")
dd = sp.symbols("dd", positive=True)
m = k / dd + (m0 - k / dd) * sp.exp(-dd * t)
zero(m.diff(t) - (k - dd * m))
zero(m - (m0 * sp.exp(-dd * t) + k / dd * (1 - sp.exp(-dd * t))))  # 二項分布とポアソン分布の和の平均

# ---------- 完全形・積分因子 ----------
M, N = -x, y
zero(M.diff(y) - N.diff(x))
for yy in (x, -x):
    zero(M.subs(y, yy) + N.subs(y, yy) * sp.diff(yy, x))
Mv, Nv = -y / (x**2 + y**2), x / (x**2 + y**2)
zero(Mv.diff(y) - Nv.diff(x))
th = sp.symbols("th")
circ = lambda P, Q, r: sp.integrate(
    sp.simplify(P.subs({x: r * sp.cos(th), y: r * sp.sin(th)}) * (-r * sp.sin(th))
                + Q.subs({x: r * sp.cos(th), y: r * sp.sin(th)}) * (r * sp.cos(th))), (th, 0, 2 * sp.pi))
zero(circ(Mv, Nv, 1) - 2 * sp.pi)
zero(circ(Mv, Nv + 2, sp.Rational(3, 2)) - 2 * sp.pi)
zero(sp.atan(y / x).diff(x) - Mv)
zero(sp.atan(y / x).diff(y) - Nv)
M, N = 3 * x * y + y**2, x**2 + x * y
zero((M.diff(y) - N.diff(x)) / N - 1 / x)
Phi = x**3 * y + x**2 * y**2 / 2
zero(Phi.diff(x) - x * M)
zero(Phi.diff(y) - x * N)
Cc = sp.symbols("Cc", positive=True)
xp = sp.symbols("xp", positive=True)
sol = -xp + sp.sqrt(xp**2 + 2 * Cc / xp**2)
zero(sp.expand(Phi.subs({x: xp, y: sol}) - Cc))

# ---------- ベルヌーイ・リッカチ ----------
half = (t / 2 + c) ** 2
assert half.diff(t).subs({c: 0, t: -1}) < 0 <= sp.sqrt(half.subs({c: 0, t: -1}))
af, bf, cf, Y = [sp.Function(n)(t) for n in ("a", "b", "c", "y")]
u1 = sp.Function("u")(t)
yy = -u1.diff(t) / (af * u1)
upp = (af.diff(t) / af + bf) * u1.diff(t) - af * cf * u1
zero((yy.diff(t) - (af * yy**2 + bf * yy + cf)).subs(u1.diff(t, 2), upp))
up = -af * Y * u1
upp2 = up.diff(t).subs(u1.diff(t), up).subs(Y.diff(t), af * Y**2 + bf * Y + cf)
zero(upp2 - (af.diff(t) / af + bf) * up + af * cf * u1)
tan = (sp.sin(t) + y0 * sp.cos(t)) / (sp.cos(t) - y0 * sp.sin(t))
zero(tan.diff(t) - tan**2 - 1)
zero(tan.subs(t, 0) - y0)
ya = y0 / (1 - y0 * t**2 / 2)
ua = 1 - y0 * t**2 / 2
zero(ya.diff(t) - t * ya**2)
zero(-ua.diff(t) / (t * ua) - ya)
zero(ua.diff(t, 2) - ua.diff(t) / t)
K = sp.symbols("K")
ric = 1 / t + 3 * t**2 / (K - t**3)
zero(ric.diff(t) - ric**2 + 2 / t**2)
zero(ric.subs(K, 0) + 2 / t)
v = -t / 3 + c / t**2
zero(v.diff(t) + 2 * v / t + 1)

# ---------- 定数係数・未定係数・共鳴 ----------
u = sp.Function("u")(t)
lam, mu = sp.symbols("lam mu")
e = sp.exp(lam * t) * u
for _ in range(3):
    e = e.diff(t) - lam * e
zero(e - sp.exp(lam * t) * u.diff(t, 3))
f = sp.Function("f")(t)
D = lambda g: g.diff(t)
lhs = D(f).diff(t) - t * D(f)            # (D-t)D f
rhs = D(f.diff(t) - t * f)               # D(D-t) f
zero(lhs - (f.diff(t, 2) - t * f.diff(t)))
zero(rhs - (f.diff(t, 2) - t * f.diff(t) - f))
# 未定係数法：重根をもつ例と一般の次数で、解がただ1つ
for roots, mu_v, Q in (([2, 2, -1], 2, 3 * t**2 - t + 1), ([1, 1], -1, t), ([sp.I, -sp.I], sp.I, sp.Integer(1))):
    mult = roots.count(mu_v)
    deg = sp.degree(Q, t) if Q.has(t) else 0
    cs = sp.symbols(f"r0:{deg + 1}")
    g = t**mult * sum(ci * t**i for i, ci in enumerate(cs)) * sp.exp(mu_v * t)
    for r in roots:
        g = g.diff(t) - r * g
    res = sp.Poly(sp.expand(sp.simplify(g * sp.exp(-mu_v * t)) - Q), t)
    s = sp.solve(res.coeffs(), cs, dict=True)
    assert len(s) == 1 and len(s[0]) == deg + 1
yw = (sp.cos(w * t) - sp.cos(w0 * t)) / (w0**2 - w**2)
zero(yw.diff(t, 2) + w0**2 * yw - sp.cos(w * t))
yr = t * sp.sin(w0 * t) / (2 * w0)
zero(yr.diff(t, 2) + w0**2 * yr - sp.cos(w0 * t))
for T in (1.0, 7.0):
    assert np.isclose(float(yw.subs({w: 1.000001, w0: 1, t: T})), float(yr.subs({w0: 1, t: T})), rtol=1e-4)

# ---------- 雑音の囲み：伊藤の公式の係数 ----------
Yv, sg = sp.symbols("Yv sg", positive=True)
Uf = 1 / Yv
drift = Uf.diff(Yv) * Yv * (1 - Yv) + Uf.diff(Yv, 2) * (sg * Yv) ** 2 / 2
zero(drift - (1 - (1 - sg**2) / Yv))
zero(Uf.diff(Yv) * sg * Yv + sg / Yv)

# ---------- 演習 ----------
# A1
xa = sp.tan(t**2 / 2 + sp.pi / 4)
zero(xa.diff(t) - t * (1 + xa**2))
zero(xa.subs(t, 0) - 1)
# A2
xa = t**2 + (c - 1) / t**2
zero(xa.diff(t) + 2 * xa / t - 4 * t)
zero(xa.subs(t, 1) - c)
# A3
xr = sp.symbols("xr", real=True)
E = xr**4 - 24 * xr + 48
ya = (-xr**2 + sp.sqrt(E)) / 4
zero((2 * xr * ya + 3) + (xr**2 + 4 * ya) * ya.diff(xr))
zero(ya.subs(xr, 1) - 1)
assert min(float(E.subs(xr, v)) for v in np.linspace(-5, 5, 2001)) > 12
# A4
for v0 in (0.5, -0.9, 2.0, -3.0):
    T = 1.0 if abs(v0) <= 1 else 0.9 * 0.5 * np.log(v0**2 / (v0**2 - 1))
    exact = np.sign(v0) / np.sqrt(1 + (v0**-2 - 1) * np.exp(2 * T))
    assert np.isclose(ivp(lambda s, z: z**3 - z, 0, T, v0)[0], exact, rtol=1e-7)
# A5
ya = (3 * t - 1) * sp.exp(t) + sp.exp(-2 * t)
zero(ya.diff(t, 3) - 3 * ya.diff(t) + 2 * ya)
assert [ya.diff(t, i).subs(t, 0) for i in range(3)] == [0, 0, 9]
# B1
al = sp.Rational(1, 3)
s_ = sp.symbols("s_", positive=True)
br = ((1 - al) * s_) ** (1 / (1 - al))
zero(br.diff(s_) - br**al)
# B2
M, N = y, 2 * x - y * sp.exp(y)
zero((N.diff(x) - M.diff(y)) / M - 1 / y)
Phi = x * y**2 - (y**2 - 2 * y + 2) * sp.exp(y)
zero(Phi.diff(x) - y * M)
zero(Phi.diff(y) - y * N)
zero(Phi.subs({x: 0, y: 1}) + sp.E)
# B3
yb = t + y0 / (1 - y0 * t)
zero(yb.diff(t) - (yb**2 - 2 * t * yb + t**2 + 1))
ub = sp.exp(-t**2 / 2) * (1 - y0 * t)
zero(ub.diff(t, 2) + 2 * t * ub.diff(t) + (t**2 + 1) * ub)
zero(-ub.diff(t) / ub - yb)
assert ub.subs(t, 0) == 1 and ub.diff(t).subs(t, 0) == -y0
# B4
yb = t * sp.exp(t) * sp.sin(t) / 2
zero(yb.diff(t, 2) - 2 * yb.diff(t) + 2 * yb - sp.exp(t) * sp.cos(t))
assert yb.subs(t, 0) == 0 and yb.diff(t).subs(t, 0) == 0
# C1
xs = x0 * sp.exp(a * t)
ys = (y0 + x0**2 / (2 * a + 1)) * sp.exp(-t) - x0**2 / (2 * a + 1) * sp.exp(2 * a * t)
zero(ys.diff(t) + ys + xs**2)
zero(ys.subs(t, 0) - y0)
yr_ = (y0 - x0**2 * t) * sp.exp(-t)
zero(yr_.diff(t) + yr_ + x0**2 * sp.exp(-t))
X = sp.symbols("X", positive=True)
cc = sp.symbols("cc")
W = y + cc * X**2
wdot = W.diff(y) * (-y - X**2) + W.diff(X) * a * X
zero(wdot + W - (cc * (1 + 2 * a) - 1) * X**2)
h = X**2 * (c - 2 * sp.log(X))
zero(h - X / 2 * h.diff(X) - X**2)
# C2：(3) と (1) の下界
L = 3.0
assert min(np.cos(np.linspace(0, L, 1001) - L / 2)) > 0
for v0 in (-50.0, 0.0, 3.0):  # q=1 の解は pi/2 - arctan(v0) (< pi) で爆発する
    big = lambda s, z: z[0] - 1e6
    big.terminal = True
    s = solve_ivp(lambda s, z: z**2 + 1, (0, np.pi), [v0], rtol=1e-10, atol=1e-12, events=big)
    assert s.t_events[0].size == 1
    assert abs(s.t_events[0][0] - (np.pi / 2 - np.arctan(v0))) < 1e-5

# ---------- 同次形 ----------
x1 = sp.symbols("x1", real=True)
tp = sp.symbols("tp", positive=True)
xh = x1 * tp / (1 - x1 * sp.log(tp))
zero(xh.diff(tp) - xh / tp - (xh / tp) ** 2)
zero(xh.subs(tp, 1) - x1)

# ---------- 反例・本文の式 ----------
ye = sp.exp(t**2)
zero(ye.diff(t, 2) - t * ye.diff(t) - (2 + 2 * t**2) * ye)
for e0 in (0.0, 0.7):
    for T in (-1.0, 0.5, 2.0):
        z = max(T - e0, 0.0)
        assert np.isclose(3 * z**2, 3 * abs(z**3) ** (2 / 3))

# ---------- 診断テスト ----------
q1 = t**3 - t**2
zero(t * q1.diff(t) - 2 * q1 - t**3)
assert q1.subs(t, 1) == 0
# 診3：積分因子 x とベルヌーイ置換
M, N = 2 * y, x
zero((M.diff(y) - N.diff(x)) / N - 1 / x)
zero((x**2 * y).diff(x) - x * M)
zero((x**2 * y).diff(y) - x * N)
Yf = sp.Function("Y")(t)
zero((1 / Yf).diff(t).subs(Yf.diff(t), Yf**2 - Yf) - (1 / Yf - 1))
q4 = t**2 * sp.exp(-t) / 2
zero(q4.diff(t, 2) + 2 * q4.diff(t) + q4 - sp.exp(-t))

print("check_ch01: OK")
