"""第10章（初到達時刻問題）の数値・恒等式・反例の照合。失敗すると AssertionError で非0終了。

式を微分して確かめるだけでなく、差分法の境界値問題や固有値計算など、別の方法でも同じ値が出ることを確かめる。
"""
import numpy as np
import sympy as sp
from scipy.integrate import quad, solve_ivp, cumulative_trapezoid
from scipy.linalg import solve_banded, eigh_tridiagonal
from scipy.stats import norm

x, t, mu, sig, C = sp.symbols("x t mu sigma C", real=True)


def num(expr, subs):
    return float(expr.subs(subs).evalf(30))


# ---- 生存確率: 逆ガウスの式が後退方程式・境界・初期値をみたす -------------
def S_ig(tt, xx, m, s):
    return norm.cdf((xx - m * tt) / (s * np.sqrt(tt))) - np.exp(2 * m * xx / s**2) * norm.cdf((-xx - m * tt) / (s * np.sqrt(tt)))


Phi = lambda z: (1 + sp.erf(z / sp.sqrt(2))) / 2
u = Phi((x - mu * t) / (sig * sp.sqrt(t))) - sp.exp(2 * mu * x / sig**2) * Phi((-x - mu * t) / (sig * sp.sqrt(t)))
res = sp.diff(u, t) - (-mu * sp.diff(u, x) + sig**2 / 2 * sp.diff(u, x, 2))
for vals in [(0.7, 1.3, 0.8, 1.1), (2.0, 0.4, -0.6, 0.9)]:
    assert abs(num(res, {t: vals[0], x: vals[1], mu: vals[2], sig: vals[3]})) < 1e-10
# 別の方法: 密度の積分と一致
for m, s, x0, T0 in [(0.5, 1.0, 2.0, 4.0), (-1.0, 1.0, 1.0, 3.0)]:
    f = lambda tt: x0 / (s * np.sqrt(2 * np.pi * tt**3)) * np.exp(-(x0 - m * tt) ** 2 / (2 * s * s * tt))
    assert abs(1 - quad(f, 1e-12, T0)[0] - S_ig(T0, x0, m, s)) < 1e-8
    tot = quad(f, 1e-12, np.inf)[0]
    assert abs(tot - min(1.0, np.exp(2 * m * x0 / s**2))) < 1e-7
    mean = quad(lambda tt: tt * f(tt), 1e-12, np.inf)[0] / tot
    m2 = quad(lambda tt: tt**2 * f(tt), 1e-12, np.inf)[0] / tot
    assert abs(mean - x0 / abs(m)) < 1e-6 and abs(m2 - mean**2 - x0 * s**2 / abs(m) ** 3) < 1e-5
# 条件つき密度は向きを変えた逆ガウス
xx0, m, tt = 1.0, -1.0, 0.8
f = lambda m_, tt_: xx0 / np.sqrt(2 * np.pi * tt_**3) * np.exp(-(xx0 - m_ * tt_) ** 2 / (2 * tt_))
assert abs(f(m, tt) / np.exp(2 * m * xx0) - f(-m, tt)) < 1e-14

# 反例: v は熱方程式をみたし、境界0、角の近くで有界でない
v = x / sp.sqrt(2 * sp.pi * t**3) * sp.exp(-x**2 / (2 * t))
assert sp.simplify(sp.diff(v, t) - sp.diff(v, x, 2) / 2) == 0
assert v.subs(x, 0) == 0
assert num(v, {x: 0.01, t: 0.0001}) > 1000 and num(v, {x: 0.5, t: 1e-3}) < 1e-40

# ---- モーメント ------------------------------------------------------------
T1, T2 = 1 - x**2, sp.Rational(5, 3) - 2 * x**2 + x**4 / 3
assert sp.expand(sp.diff(T2, x, 2) / 2 + 2 * T1) == 0 and T2.subs(x, 1) == 0 and T2.subs(x, -1) == 0


def fd_solve(a, b, g, lo, hi, n, left="dirichlet", vl=0.0, vr=0.0, c=None):
    """b u' + a/2 u'' - c u = -g を中心差分で解く。left='neumann' は u'(lo)=0。"""
    X = np.linspace(lo, hi, n + 1)
    h = X[1] - X[0]
    A = a(X) / 2 / h**2
    B = b(X) / 2 / h
    cc = np.zeros(n + 1) if c is None else c * np.ones(n + 1)
    dtype = complex if np.iscomplexobj(cc) else float
    low, di, up, rhs = (np.zeros(n + 1, dtype) for _ in range(4))
    low[1:n] = (A - B)[1:n]
    up[1:n] = (A + B)[1:n]
    di[1:n] = (-2 * A)[1:n] - cc[1:n]
    rhs[1:n] = -g(X)[1:n]
    di[n], rhs[n] = 1, vr
    if left == "neumann":
        di[0], up[0], rhs[0] = -2 * A[0] - cc[0], 2 * A[0], -g(X)[0]
    else:
        di[0], rhs[0] = 1, vl
    ab = np.zeros((3, n + 1), dtype)
    ab[0, 1:] = up[:-1]
    ab[1] = di
    ab[2, :-1] = low[1:]
    return X, solve_banded((1, 1), ab, rhs)


one = lambda X: np.ones_like(X)
zero = lambda X: np.zeros_like(X)
# 反射[0,1]のモーメントを差分で（演習B1）
X, V1 = fd_solve(one, zero, one, 0, 1, 2000, left="neumann")
_, V2 = fd_solve(one, zero, lambda X_: 2 * (1 - X_**2), 0, 1, 2000, left="neumann")
assert abs(V1[0] - 1) < 1e-6 and abs(V2[0] - 5 / 3) < 1e-5 and abs(V2[0] - V1[0] ** 2 - 2 / 3) < 1e-5
# T_C の反例
TC = x + C * (sp.exp(2 * x) - 1)
assert sp.simplify(sp.diff(TC, x, 2) / 2 - sp.diff(TC, x) + 1) == 0 and TC.subs(x, 0) == 0
# 平均が無限大: 打ち切った平均が sqrt(t) で増える
fa = lambda tt_: 1 / np.sqrt(2 * np.pi * tt_**3) * np.exp(-1 / (2 * tt_))
I = [quad(lambda tt_: tt_ * fa(tt_), 1e-9, L, limit=500)[0] for L in (1e4, 4e4)]
assert abs((I[1] - I[0]) / (np.sqrt(2 / np.pi) * (200 - 100)) - 1) < 0.01

# ---- 二重積分（反射端） ------------------------------------------------------
# 一定ドリフト1、[0,1]（演習A2）
X, V = fd_solve(one, one, one, 0, 1, 4000, left="neumann")
assert abs(V[0] - (1 + np.exp(-2)) / 2) < 1e-6
assert round((1 + 0.135) / 2, 3) == 0.568 or abs((1 + 0.135) / 2 - 0.5675) < 1e-9
# 左端がない: OU の T(x) と log の増え方（演習B3）
Zou = lambda y: np.sqrt(2 * np.pi) * norm.cdf(y)
from scipy.special import erfcx
integrand = lambda y: np.sqrt(np.pi / 2) * erfcx(-y / np.sqrt(2))  # e^{y^2/2} Z(y)
assert abs(integrand(-0.7) - np.exp(0.245) * Zou(-0.7)) < 1e-12
Tou = lambda a_: quad(integrand, a_, 0, limit=500)[0]
r1, r2 = Tou(-1e3) , Tou(-1e5)
assert abs((r2 - r1) / np.log(100) - 1) < 1e-3

# ---- 出口と条件つき平均（演習B5, C1） ----------------------------------------
for m in (1.0, -1.0, 2.5):
    h_ = (1 - sp.exp(-2 * m * x)) / (1 - sp.exp(-2 * m))
    T_c = (sp.coth(m) - x * sp.coth(m * x)) / m
    lhs = m * sp.coth(m * x) * sp.diff(T_c, x) + sp.diff(T_c, x, 2) / 2 + 1
    w = h_ * T_c
    lhs2 = m * sp.diff(w, x) + sp.diff(w, x, 2) / 2 + h_
    for p in (0.2, 0.55, 0.9):
        assert abs(num(lhs, {x: p})) < 1e-10 and abs(num(lhs2, {x: p})) < 1e-10
    assert abs(float(T_c.subs(x, 1))) < 1e-12
# mu の符号によらない・mu->0
g = lambda m, p: (1 / np.tanh(m) - p / np.tanh(m * p)) / m
assert abs(g(1.3, 0.4) - g(-1.3, 0.4)) < 1e-14 and abs(g(1e-3, 0.4) - (1 - 0.16) / 3) < 1e-6
# 差分で h と w を解き、比を直接比べる
m = 1.0
_, H = fd_solve(one, lambda X_: m * np.ones_like(X_), zero, 0, 1, 2000, vl=0, vr=1)
X, W_ = fd_solve(one, lambda X_: m * np.ones_like(X_), lambda X_: np.interp(X_, np.linspace(0, 1, 2001), H), 0, 1, 2000)
assert abs(H[1000] - 1 / (1 + np.exp(-1))) < 1e-6
assert abs(W_[1000] / H[1000] - g(1.0, 0.5)) < 1e-6
_, Tm = fd_solve(one, lambda X_: m * np.ones_like(X_), one, 0, 1, 2000)
assert abs(Tm[1000] - (H[1000] - 0.5) / m) < 1e-6
# 演習B5: (0,2), dX=-dt+dW, x=1
_, HB = fd_solve(one, lambda X_: -np.ones_like(X_), zero, 0, 2, 4000, vl=0, vr=1)
_, TB = fd_solve(one, lambda X_: -np.ones_like(X_), one, 0, 2, 4000)
assert abs(HB[2000] - 1 / (np.exp(2) + 1)) < 1e-6 and abs(TB[2000] - (1 - 2 * HB[2000])) < 1e-6
assert abs(HB[2000] - 0.119) < 5e-4 and abs(TB[2000] - 0.762) < 5e-4

# ---- 演習 A1, A3, A4, B2 -----------------------------------------------------
X, V = fd_solve(lambda X_: 4 * np.ones_like(X_), zero, one, 0, 3, 3000)
assert abs(V[1000] - 0.5) < 1e-9
assert abs(S_ig(4, 2, 0.5, 1) - (0.5 - np.exp(2) * norm.cdf(-2))) < 1e-14
assert abs((0.5 - 7.389 * 0.02275) - 0.332) < 5e-4 and abs(S_ig(4, 2, 0.5, 1) - 0.332) < 5e-4

# ---- クラマース: 二重井戸 ----------------------------------------------------
U = lambda y: y**4 / 4 - y**2 / 2


def T_double(x0, r, D, n=200001, lo=None):
    """T = (1/D) int_x^r e^{U/D} Z。桁あふれを避けて U(x_a)=-1/4 を引く。"""
    lo = lo if lo is not None else (-2.0 if D >= 0.004 else -1.7)  # 桁あふれを避ける。左の打ち切りの寄与は無視できる
    y = np.linspace(lo, r, n)
    Z = cumulative_trapezoid(np.exp(-(U(y) + 0.25) / D), y, initial=0)
    F = np.exp((U(y) + 0.25) / D) * Z / D
    cum = cumulative_trapezoid(F, y, initial=0)
    return cum[-1] - np.interp(x0, y, cum)


TK = lambda D: np.sqrt(2) * np.pi * np.exp(1 / (4 * D))
ratios, tops = [], []
for D in (0.05, 0.03, 0.02):
    ratios.append(T_double(-1, 1, D) / TK(D))
    tops.append(T_double(-1, 0, D) / TK(D))
print("ratio", np.round(ratios, 4), "top", np.round(tops, 4))
assert np.allclose(ratios, [1.107, 1.054, 1.034], atol=6e-4)
assert np.allclose(tops, [0.549, 0.527, 0.517], atol=6e-4)
assert round((ratios[2] - 1) / 0.02, 1) == 1.7
# 別の方法: 二重の quad
D = 0.05
inner = lambda y: quad(lambda z: np.exp(-(U(z) + 0.25) / D), -2.5, y, limit=200, points=[-1] if y > -1 else None)[0]
q = quad(lambda y: np.exp((U(y) + 0.25) / D) * inner(y) / D, -1, 1, limit=200, points=[0])[0]
assert abs(q / TK(D) - ratios[0]) < 1e-4
# 出発点の一様性と、頂上から出ると半分
for x0 in (-1.3, -1.0, -0.6):
    assert abs(T_double(x0, 1, 0.01) / TK(0.01) - 1) < 0.03
assert abs(T_double(0.0, 1, 0.002) / TK(0.002) - 0.5) < 0.03
# 頂上の手前（演習B4）
D = 1 / 32
c = -0.5
Tc_asym = np.sqrt(2 * np.pi * D / 2) * np.exp((U(c) - U(-1)) / D) / (c**3 - c)
assert abs((U(c) - U(-1)) / D - 4.5) < 1e-12 and abs(Tc_asym - 75.2) < 0.1 and abs(TK(D) - 13244) < 2
assert abs(TK(D) / Tc_asym - 176) < 1
assert abs(T_double(-1, c, 0.005) / (np.sqrt(np.pi * 0.005) * np.exp((U(c) - U(-1)) / 0.005) / 0.375) - 1) < 0.05

# ---- (K3) の反例: 同じ高さの頂上が2つ ----------------------------------------
U3 = lambda y: y**6 / 6 - 1.25 * y**4 + 2 * y**2
ys = sp.symbols("y")
assert sp.factor(sp.diff(ys**6 / 6 - sp.Rational(5, 4) * ys**4 + 2 * ys**2, ys) - ys * (ys**2 - 1) * (ys**2 - 4)) == 0
assert abs(U3(1) - 11 / 12) < 1e-12 and U3(0) == 0 and abs(U3(2) + 4 / 3) < 1e-12
U2 = lambda y: 5 * y**4 - 15 * y**2 + 4
ratio3 = []
for D in (0.04, 0.02, 0.01):
    y = np.linspace(-2.5, 1.6, 600001)
    Z = cumulative_trapezoid(np.exp(-(U3(y) - U3(-2)) / D), y, initial=0)
    F = np.exp((U3(y) - U3(-2)) / D) * Z / D
    cum = cumulative_trapezoid(F, y, initial=0)
    T = cum[-1] - np.interp(-2, y, cum)
    K1 = 2 * np.pi / np.sqrt(U2(-2) * abs(U2(1))) * np.exp((U3(1) - U3(-2)) / D)
    ratio3.append(T / K1)
print("two-top ratio", np.round(ratio3, 4))
assert abs(ratio3[-1] - 2) < 0.03 and abs(ratio3[-1] - 2) < abs(ratio3[0] - 2)

# ---- 指数分布への近さ: 差分で E exp(i u tau/T) を解く --------------------------
def char_fn(x0, r, D, u_, T_z, n=40000, lo=-2.6):
    theta = -1j * u_ / T_z
    X, phi = fd_solve(lambda X_: 2 * D * np.ones_like(X_), lambda X_: -(X_**3 - X_), zero,
                      lo, r, n, left="neumann", vr=1.0, c=theta)
    return np.interp(x0, X, phi.real) + 1j * np.interp(x0, X, phi.imag)


errs = []
for D in (0.06, 0.04, 0.025):
    Tz = T_double(-0.5, 1, D)  # 本文の z
    e1 = abs(char_fn(-1, 1, D, 1.0, Tz) - 1 / (1 - 1j))
    e0 = abs(char_fn(0, 1, D, 1.0, Tz) - (0.5 + 0.5 / (1 - 1j)))
    errs.append((e1, e0))
    print("D", D, "char err", e1, e0)
assert abs(errs[-1][0] - 1e-3) < 1e-4 and abs(errs[-1][1] - 5e-4) < 5e-5
assert errs[2][0] < errs[0][0] and errs[2][1] < errs[0][1]
# 演習C2: x_D=-xi*sqrt(D) から出ると T/T_K -> Phi(xi)、P(tau>T_K) -> Phi(1)/e
gaps = [abs(T_double(-np.sqrt(D), 1, D) / (np.sqrt(2) * np.pi * np.exp(1 / (4 * D))) - norm.cdf(1)) for D in (0.01, 0.004, 0.002)]
assert gaps[0] > gaps[1] > gaps[2] and gaps[2] < 0.003
assert abs(0.8413 * 0.3679 - 0.310) < 5e-4 and abs(norm.cdf(1) / np.e - 0.310) < 5e-4

# ---- 固有値 -------------------------------------------------------------------
lam = np.pi**2 / 8
assert 1 <= lam <= 2 and abs(max(2 * z * (1 - z) for z in np.linspace(0, 1, 1001)) - 0.5) < 1e-12


def dirichlet_eig(D, lo=-2.6, n=4000):
    """吸収点0、左は反射（十分遠方）の -L の最小固有値。pi で対称化した差分。"""
    h = -lo / (n + 0.5)
    cen = lo + h * (np.arange(n) + 0.5)
    face = lo + h * np.arange(1, n + 1)
    w = np.exp(-(U(cen) + 0.25) / D)
    wf = D * np.exp(-(U(face) + 0.25) / D) / h**2
    wf[-1] *= 2  # 端の半セル
    di = wf.copy()
    di[1:] += wf[:-1]
    di /= w
    off = -wf[:-1] / (np.sqrt(w[:-1]) * np.sqrt(w[1:]))
    return eigh_tridiagonal(di, off, select="i", select_range=(0, 0))[0][0]


prods = []
for D in (0.05, 0.03, 0.02):
    l1 = dirichlet_eig(D)
    prods.append(l1 * TK(D) / 2)
    assert 1 / T_double(-2.6, 0, D) * 0.999 <= l1
print("lambda*TK/2", np.round(prods, 4))
assert abs(prods[-1] - 1) < 0.05 and abs(prods[-1] - 1) < abs(prods[0] - 1)

# 数値実験の参照値 T(-1→0, D=0.25) を別の打ち切りで、格子の偏りの主要項も照合
y = np.linspace(-4.5, 0, 400001)
Zc = cumulative_trapezoid(np.exp(-U(y) / 0.25), y, initial=0)
cum = cumulative_trapezoid(np.exp(U(y) / 0.25) * Zc / 0.25, y, initial=0)
assert abs(cum[-1] - np.interp(-1, y, cum) - 5.7434) < 2e-3
assert abs(0.5826 * np.sqrt(0.005) - 0.0412) < 1e-4
# ---- 本文に足した例の数値 ----------------------------------------------------
# 区間(-1,1)の生存確率の固有関数展開: 差分法(時間発展)でも同じ値、積分すると平均1
S_ser = lambda tt, xx: sum(4 * (-1) ** k / ((2 * k + 1) * np.pi) * np.cos((2 * k + 1) * np.pi * xx / 2) * np.exp(-(2 * k + 1) ** 2 * np.pi**2 * tt / 8) for k in range(200))
assert abs(S_ser(1.0, 0.0) - 0.3708) < 1e-4
from scipy.sparse import diags, identity
from scipy.sparse.linalg import splu
n = 400; h = 2 / n; dt = 1e-3
A = diags([np.ones(n - 2), -2 * np.ones(n - 1), np.ones(n - 2)], [-1, 0, 1]) / (2 * h * h)
M1 = splu((identity(n - 1) - dt / 2 * A).tocsc()); M2 = identity(n - 1) + dt / 2 * A
vec = np.ones(n - 1)
for _ in range(1000):
    vec = M1.solve(M2 @ vec)
assert abs(vec[n // 2 - 1] - S_ser(1.0, 0.0)) < 2e-3
tot = sum(4 * (-1) ** k / ((2 * k + 1) * np.pi) * 8 / ((2 * k + 1) ** 2 * np.pi**2) for k in range(2000))
assert abs(tot - 1) < 1e-8
# 反射壁へ押しつける一定ドリフト
m_, s2, r_ = 1.0, 2.0, 3.0
Tlin = lambda xx: s2 / (2 * m_**2) * (np.exp(2 * m_ * r_ / s2) - np.exp(2 * m_ * xx / s2)) - (r_ - xx) / m_
X, V = fd_solve(lambda X_: s2 * np.ones_like(X_), lambda X_: -m_ * np.ones_like(X_), one, 0, r_, 6000, left="neumann")
assert abs(V[0] - Tlin(0)) < 1e-3 and abs(Tlin(0) - 16.0855) < 1e-3
for rr in (3.0, 6.0):
    print("linear r", rr, np.exp(rr) - 1 - rr)
assert abs(np.exp(3) - 4 - 16.1) < 0.05 and abs(np.exp(6) - 7 - 396) < 0.5
# OU: 0 から 2 まで
Tou2 = quad(integrand, 0, 2)[0]
print("OU T(0->2)", Tou2)
assert abs(Tou2 - 10.4) < 0.05
# 二重井戸の eta
for D in (0.1, 0.05, 0.02):
    lo = -2.0
    y = np.linspace(lo, 1.0, 300001)
    w_ = np.exp(-(U(y) + 0.25) / D)
    Zc = cumulative_trapezoid(w_, y, initial=0)
    spr = np.exp((U(y) + 0.25) / D)
    cT = cumulative_trapezoid(spr * Zc / D, y, initial=0)
    T_at = lambda a_: cT[-1] - np.interp(a_, y, cT)
    x1, z_ = -1.2, -0.5
    iz = np.searchsorted(y, z_)
    zz = y[iz:]
    inner = Zc[iz:] - Zc[iz]
    e2 = np.trapz(spr[iz:] * inner / D, zz) / T_at(z_)
    e1 = (T_at(x1) - T_at(z_)) / T_at(z_)
    e3 = np.interp(x1, y, Zc) / np.interp(z_, y, Zc)
    print("eta", D, e1, e2, e3, "T(z)/TK", T_at(z_) / TK(D))
    # 本文の表（表示桁の半単位）
    want = {0.1: ((0.079, 5e-4), (0.12, 5e-3), (0.13, 5e-3), 1.14),
            0.05: ((0.025, 5e-4), (0.024, 5e-4), (0.064, 5e-4), 1.08),
            0.02: ((6e-4, 5e-5), (2e-4, 5e-5), (0.011, 5e-4), 1.03)}[D]
    for got, (val, tol) in zip((e1, e2, e3), want[:3]):
        assert abs(got - val) < tol, (D, got, val)
    assert abs(T_at(z_) / TK(D) - want[3]) < 5e-3
for D, v in zip((0.05, 0.03, 0.02), (730, 1.95e4, 1.23e6)):
    print("T(-1)", D, T_double(-1, 1, D))
    assert abs(T_double(-1, 1, D) / v - 1) < 0.0026, (D, T_double(-1, 1, D))
# 逆ガウス分布の形（x=sigma=mu=1）とハザード
from scipy.optimize import brentq
F1 = lambda tt: norm.cdf((tt - 1) / np.sqrt(tt)) + np.exp(2) * norm.cdf((-tt - 1) / np.sqrt(tt))
f1 = lambda tt: np.exp(-(1 - tt) ** 2 / (2 * tt)) / np.sqrt(2 * np.pi * tt**3)
haz = lambda tt: f1(tt) / (1 - F1(tt))
assert abs(brentq(lambda tt: F1(tt) - 0.5, 0.01, 5) - 0.68) < 5e-3
assert abs(np.sqrt(1 + 9 / 4) - 1.5 - 0.30) < 5e-3 and abs(1 - F1(1) - 0.33) < 5e-3 and abs(1 - F1(3) - 0.047) < 5e-4
assert abs(haz(0.3) - 1.29) < 5e-3 and abs(haz(10) - 0.63) < 5e-3 and abs(haz(30) - 0.55) < 5e-3
_tt = np.linspace(0.05, 3, 3000); _h = np.array([haz(t_) for t_ in _tt])
assert abs(_h.max() - 1.39) < 5e-3 and abs(_tt[_h.argmax()] - 0.46) < 5e-3
# 場所の時間積分（反射ブラウン運動）
X, V = fd_solve(one, zero, lambda X_: X_, 0, 1, 2000, left="neumann")
assert abs(V[0] - 1 / 3) < 1e-6
# 頂上の近くの出発点 x = -c sqrt(D) では 1 より小さい
for D in (0.01, 0.004):
    r_ = T_double(-np.sqrt(D), 1, D) / TK(D)
    print("near top", D, r_)
    assert 0.5 < r_ < 0.95
# 出口とラプラス変換、滞在密度と確率流、非有界な2次モーメント
x_, th_, mu_, sg_, y_ = sp.symbols("x th mu sg y", positive=True)
hth = sp.sinh(sp.sqrt(2 * th_) * x_) / sp.sinh(sp.sqrt(2 * th_))
assert abs(float((hth - x_ + th_ * (x_ - x_**3) / 3).subs({x_: sp.Rational(3, 10), th_: sp.Rational(1, 10**4)}))) < 1e-8
assert sp.simplify(hth.diff(x_, 2) / 2 - th_ * hth) == 0
# q_x の流れ: dX = -X dt + 0.8 dW を [0,1] で反射/吸収
from scipy.integrate import quad
_a = 0.64; _sp = lambda y: np.exp(y**2 / _a)
_S = lambda y: quad(_sp, 0, y)[0]
_q = lambda y, x0: 2 / (_a * _sp(y)) * (_S(1) - _S(max(x0, y)))
for y0 in (0.2, 0.7):
    e = 1e-5
    J = -y0 * _q(y0, 0.45) - _a * (_q(y0 + e, 0.45) - _q(y0 - e, 0.45)) / (4 * e)
    assert abs(J - (1.0 if y0 > 0.45 else 0.0)) < 1e-5
_T = quad(lambda y: _q(y, 0.45), 0, 1, points=[0.45])[0]
_T2 = quad(lambda y: _sp(y) * quad(lambda z: 2 / (_a * _sp(z)), 0, y)[0], 0.45, 1)[0]
assert abs(_T - _T2) < 1e-8
cc = 2 * mu_ / sg_**2
T2_ = x_**2 / mu_**2 + sg_**2 * x_ / mu_**3
assert sp.simplify(sg_**2 / 2 * T2_.diff(x_, 2) - mu_ * T2_.diff(x_) + 2 * x_ / mu_) == 0
assert sp.simplify(T2_ - sp.integrate(2 * (y_ + 1 / cc) / mu_**2, (y_, 0, x_))) == 0
# ブラウン橋の確率の指数
u_, v_, h_ = sp.symbols("u v h", positive=True)
assert sp.simplify(-((u_ + v_)**2 - (v_ - u_)**2) / (2 * sg_**2 * h_) + 2 * u_ * v_ / (sg_**2 * h_)) == 0
# 吸収点を動かした表（D=0.02）と正規分布の目安
from scipy.integrate import cumulative_trapezoid as _ct
def _Tc(c, D=0.02, n=800001):
    z = np.linspace(-3, c, n); Uz = z**4 / 4 - z**2 / 2 + 0.25
    Z = _ct(np.exp(-Uz / D), z, initial=0); m = z >= -1
    return np.trapz(np.exp(Uz[m] / D) * Z[m], z[m]) / D
for c_, v_, tol in [(-0.5, 6e-4, 5e-5), (-0.3, 0.022, 5e-4), (-0.14, 0.17, 5e-3), (0, 0.52, 5e-3),
                    (0.14, 0.86, 5e-3), (0.3, 1.01, 5e-3), (0.5, 1.03, 5e-3), (1, 1.03, 5e-3)]:
    assert abs(_Tc(c_) / TK(0.02) - v_) < tol, (c_, _Tc(c_) / TK(0.02))
assert abs(norm.cdf(1) - 0.84) < 5e-3 and abs(norm.cdf(-1) - 0.16) < 5e-3
# ---- 両端の部分密度（命題 prop:10-flux） --------------------------------------
def _flux_check(beta, s, L, x0, tt):
    k = np.arange(1, 200)
    nu = beta**2 / (2 * s * s) + s * s * np.pi**2 * k**2 / (2 * L * L)
    coef = 2 / L * np.sin(k * np.pi * x0 / L) * k * np.pi / L
    # f_+ , f_- を固有関数展開の端の傾きから作り、(tt, inf) で項別に積分する
    Ip = -s * s / 2 * np.exp(beta * (L - x0) / s**2) * np.sum(coef * (-1.0) ** k * np.exp(-nu * tt) / nu)
    Im = s * s / 2 * np.exp(-beta * x0 / s**2) * np.sum(coef * np.exp(-nu * tt) / nu)
    # 別の表現（鏡像の級数）の密度に、出口の確率を掛けて積分する
    g = lambda z: np.exp(-z * z / (2 * s * s * tt)) / np.sqrt(2 * np.pi * s * s * tt)
    pD = lambda y: np.exp(beta * (y - x0) / s**2 - beta**2 * tt / (2 * s * s)) * sum(
        g(y - x0 + 2 * n * L) - g(y + x0 + 2 * n * L) for n in range(-30, 31))
    hh = lambda y: y / L if beta == 0 else np.expm1(-2 * beta * y / s**2) / np.expm1(-2 * beta * L / s**2)
    assert abs(Ip - quad(lambda y: hh(y) * pD(y), 0, L)[0]) < 1e-9
    assert abs(Im - quad(lambda y: (1 - hh(y)) * pD(y), 0, L)[0]) < 1e-9


for args in [(0.7, 1.3, 1.0, 0.4, 0.3), (-1.0, 1.0, 2.0, 1.5, 0.1), (0.0, 1.0, 1.0, 0.5, 0.2)]:
    _flux_check(*args)

# ---- 幾何ブラウン運動が水準 c に下がる時刻 ----------------------------------
for al, s, x0, c_, tt in [(0.1, 0.8, 2.0, 1.0, 3.0), (0.6, 0.5, 1.5, 1.0, 2.0)]:
    eta, lx = al - s * s / 2, np.log(x0 / c_)
    lhs = norm.cdf((lx + eta * tt) / (s * np.sqrt(tt))) - (c_ / x0) ** (2 * eta / s**2) * norm.cdf((-lx + eta * tt) / (s * np.sqrt(tt)))
    assert abs(lhs - S_ig(tt, lx, -eta, s)) < 1e-12

# ---- 模擬実験の本文の数値（sim_ch10_out.txt） ----------------------------------
import re
from pathlib import Path
out = Path(__file__).with_name("sim_ch10_out.txt").read_text(encoding="utf-8")
rows = re.findall(r"^([AB]) h=\S+: grid (\S+) \(SE (\S+), bias (\S+)\) bridge (\S+) \(SE (\S+), bias (\S+),", out, re.M)
A_ = [r for r in rows if r[0] == "A"]
B_ = [r for r in rows if r[0] == "B"]
assert len(A_) == 5 and len(B_) == 4
for r, gb, bb in zip(A_, (0.186, 0.124, 0.089, 0.060, 0.042), (0.000, -0.003, 0.000, 0.000, -0.001)):
    assert abs(float(r[3]) - gb) <= 5.1e-4 and abs(float(r[6]) - bb) <= 5.1e-4
    assert 1.96 * float(r[5]) <= 0.005 and 1.96 * float(r[2]) <= 0.005
    assert abs(float(r[6])) / float(r[5]) < 1.25
for r, gv, bv in zip(B_, (6.91, 6.57, 6.38, 6.18), (5.40, 5.52, 5.66, 5.71)):
    assert abs(float(r[1]) - gv) <= 5e-3 and abs(float(r[4]) - bv) <= 5e-3
    assert all(0.069 < 1.96 * float(r[i]) < 0.09 for i in (2, 5))
assert abs(float(B_[0][6]) + 0.34) < 5e-3
assert "slope A=0.536 B=0.466" in out and "FAIL" not in out
print("check_ch10: OK")
