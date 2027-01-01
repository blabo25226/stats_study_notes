"""関数解析I 第2章「ノルム空間とバナッハ空間」の検算。

目的    : 本文と解答に現れる数値、有限個で確かめられる反例、恒等式を再計算し、assert で判定する。
使い方  : python verify/check_ch02.py    （不一致なら非0で終了する）
乱数    : numpy.random.default_rng(20261225)。不等式を無作為な点で調べる項目だけに使う。
許容誤差: 有理数と数式の計算は誤差0。浮動小数点の計算は各項目に書く。
注意    : ここで調べるのは有限次元に切った場合や有限個の点だけで、定理の証明の代わりにはならない。
          演習の項目名の括弧内に、実際に確かめた範囲を書く。
"""
import math
import platform
from fractions import Fraction as F

import numpy as np
import sympy as sp
from scipy.optimize import linprog

rng = np.random.default_rng(20261225)
done = []
x, y, t, lam = sp.symbols("x y t lambda", real=True)
R = sp.Rational


def ok(name):
    done.append(name)
    print(f"ok  {name}")


def pnorm(v, p):
    v = np.abs(np.asarray(v))
    return float(v.max()) if p == math.inf else float((v**p).sum() ** (1 / p))


def opnorm_inf(a):
    """(K^n, max ノルム) の上の作用素ノルム＝行ごとの絶対値の和の最大値"""
    return max(sum(abs(c) for c in a.row(i)) for i in range(a.rows))


# ---------------------------------------------------------------- 2.1 節
rho = lambda u, v: F(abs(u - v), 1 + abs(u - v))
assert rho(0, 1) == F(1, 2) and rho(0, 2) == F(2, 3)
ok("2.1 rho(0,1)=1/2, rho(0,2)=2/3")

for p in (1, 1.3, 2, 3.7, 10):
    a = rng.normal(size=(2000, 8)) + 1j * rng.normal(size=(2000, 8))
    b = rng.normal(size=(2000, 8)) + 1j * rng.normal(size=(2000, 8))
    n = lambda v: (np.abs(v) ** p).sum(axis=1) ** (1 / p)
    assert np.all(n(a + b) <= n(a) + n(b) + 1e-12)
assert (1 + 1) ** 2 == 4 > 2
# 図2.1：e1 と e2 の中点の 1/2-「ノルム」は 2 > 1
assert abs(pnorm([0.5, 0.5], 0.5) - 2) < 1e-12
ok("2.1 ミンコフスキーの不等式と p=1/2 の反例")

# 反例：f_n = sqrt((x-1/2)^2+1/n)
u = np.linspace(0, 1, 100001)
for n in (1, 4, 100, 10**4):
    gap = np.sqrt((u - 0.5) ** 2 + 1 / n) - abs(u - 0.5)
    assert gap.min() >= 0 and gap.max() <= 1 / math.sqrt(n) + 1e-12
nn = sp.symbols("n", positive=True)
fn = sp.sqrt((x - R(1, 2)) ** 2 + 1 / nn)
assert sp.simplify(sp.diff(fn, x).subs(x, R(1, 2) + 1 / sp.sqrt(nn)) - 1 / sp.sqrt(2)) == 0
# x_n=1/2+1/sqrt(n) は n>=4 で [0,1] に入り、m→∞ で f_m'(x_n)→1、差は 1-1/sqrt(2) > 1/4 に近づく
dfn = lambda n, s: (s - 0.5) / math.sqrt((s - 0.5) ** 2 + 1 / n)
assert 0.5 + 1 / math.sqrt(3) > 1 and 1 - 1 / math.sqrt(2) > 0.25
for n in (4, 100, 10**4):
    s0 = 0.5 + 1 / math.sqrt(n)
    assert s0 <= 1 and abs(dfn(10**12, s0) - dfn(n, s0) - (1 - 1 / math.sqrt(2))) < 1e-6
ok("2.1 反例 f_n の一様評価と導関数の値")

# ---------------------------------------------------------------- 2.2 節
for n in (1, 5, 50):
    v = np.ones(n)
    assert (pnorm(v, 1), pnorm(v, math.inf)) == (n, 1) and abs(pnorm(v, 2) - math.sqrt(n)) < 1e-12
for n in (1, 2, 7):
    assert sp.integrate(1 - n * x, (x, 0, R(1, n))) == R(1, 2 * n)
ok("2.2 u^(n) の3つのノルム、f_n の面積")

# 最良近似：x^2 と x-1/8 の差の範囲は [-1/8, 1/8]。3点の値の組合せ g(0)-2g(1/2)+g(1)=0 から下界 1/8
e = x**2 - (x - R(1, 8))
assert [e.subs(x, s) for s in (0, R(1, 2), 1)] == [R(1, 8), -R(1, 8), R(1, 8)]
assert sp.expand(e - ((x - R(1, 2)) ** 2 - R(1, 8))) == 0
assert R(0) - 2 * R(1, 4) + 1 == R(1, 2) and R(1, 2) / 4 == R(1, 8)
ok("2.2 最良近似 x-1/8、誤差 1/8")

# ---------------------------------------------------------------- 2.3 節
# 図2.2 の座標：x0=(2.2,1.3), y0=(3.0,0)
r = math.hypot(-0.8, 1.3)
assert abs(-0.8 / r + 0.524) < 5e-4 and abs(1.3 / r - 0.852) < 5e-4
ok("2.3 図の座標")

# ---------------------------------------------------------------- 2.4 節
for n in (1, 3, 9):  # u_n = x^n/n の導関数の最大値は1、x^n の導関数の最大値は n
    assert sp.diff(x**n / n, x).subs(x, 1) == 1 and sp.diff(x**n, x).subs(x, 1) == n
A = rng.normal(size=(4, 5))
i = int(np.abs(A).sum(axis=1).argmax())
s = np.sign(A[i])
assert abs(np.abs(A @ s).max() - np.abs(A).sum(axis=1).max()) < 1e-12
assert np.all(np.abs(A @ rng.uniform(-1, 1, size=(5, 5000))).max(axis=0) <= np.abs(A).sum(axis=1).max())
ok("2.4 行列の作用素ノルム（行の絶対値の和の最大値）")

# 積分作用素の下からの評価：|k|^2/(|k|+eps) >= |k|-eps
tt = np.linspace(0, 5, 2001)
for eps in (1e-3, 0.1, 1.0):
    assert np.all(tt**2 / (tt + eps) >= tt - eps - 1e-12)
ok("2.4 t^2/(t+eps) >= t-eps")

# シフト：LS=I, SL!=I を長さ6の数列（末尾の0を含む）で
Sh = lambda v: [0] + list(v)
Lf = lambda v: list(v)[1:]
v = [3, 1, 4, 1, 5]
assert Lf(Sh(v)) == v and Sh(Lf([1, 0, 0])) == [0, 0, 0] != [1, 0, 0]
ok("2.4 シフト LS=I, SL e1=0")

# ---------------------------------------------------------------- 2.5 節
row = sp.integrate(x - y, (y, 0, x)) + sp.integrate(y - x, (y, x, 1))
assert sp.expand(row - (x**2 + (1 - x) ** 2) / 2) == 0
assert row.subs(x, 0) == row.subs(x, 1) == R(1, 2) and sp.diff(row, x, 2) > 0  # 凸なので最大は端点
assert R(1, 4) ** 2 / (1 - R(1, 4)) == R(1, 12)
half = R(1, 2)
Aex = 1 / (sp.cosh(half) - sp.sinh(half) / 2)
assert abs(float(Aex) - 1.1533) < 5e-5
uex = Aex * sp.cosh(x - half)
assert sp.simplify((sp.integrate(y * sp.cosh(y - half), (y, 0, 1)) - sp.sinh(half)).rewrite(sp.exp)) == 0
cy = Aex * sp.cosh(y - half)
res = uex - 1 - (sp.integrate((x - y) * cy, (y, 0, x)) + sp.integrate((y - x) * cy, (y, x, 1))) / 2
for s0 in (0, 0.13, 0.5, 0.77, 1):
    assert abs(complex(res.subs(x, s0).evalf(30))) < 1e-20
approx = 1 + (x**2 + (1 - x) ** 2) / 4
g = sp.lambdify(x, uex - approx, "numpy")
err = float(np.abs(g(np.linspace(0, 1, 10001))).max())
assert abs(float(uex.subs(x, 0)) - 1.3005) < 5e-5 and approx.subs(x, 0) == R(5, 4)
assert 0.050 < err < 0.051 and err <= 1 / 12
ok(f"2.5 例題2.1：閉じた解、2項近似の最大誤差 {err:.4f} <= 1/12")

# 反例：(I - S/2)x = e1 の解は 2^{-(k-1)}、すべての項が0でない
sol = [F(1)]
for k in range(2, 30):
    sol.append(sol[-1] / 2)
assert all(sol[k - 1] == F(1, 2 ** (k - 1)) != 0 for k in range(1, 30))
T = sp.Matrix([[0, 2], [0, 0]])
assert opnorm_inf(T) == 2 and T**2 == sp.zeros(2) and (sp.eye(2) - T) * (sp.eye(2) + T) == sp.eye(2)
ok("2.5 ノイマン級数の反例")

# 摂動の評価 (2.6) を無作為な行列（2ノルム）で
worst = 0.0
for _ in range(3000):
    T0 = rng.normal(size=(4, 4))
    inv0 = np.linalg.inv(T0)
    m0 = np.linalg.norm(inv0, 2)
    E = rng.normal(size=(4, 4))
    E *= rng.uniform(0.01, 0.95) / (m0 * np.linalg.norm(E, 2))
    d = m0 * np.linalg.norm(E, 2)
    lhs = np.linalg.norm(np.linalg.inv(T0 + E) - inv0, 2)
    worst = max(worst, lhs / (d / (1 - d) * m0))
assert worst <= 1 + 1e-9
assert abs(np.linalg.norm(np.linalg.inv(np.diag([1, 0.01])), 2) - 100) < 1e-9
ok(f"2.5 逆作用素の摂動の評価（比の最大 {worst:.3f}）")

# ---------------------------------------------------------------- 2.6 節
# 図2.3：方向 (6,1.5) の直線 y=x/4+1.6 と原点の距離の足 (-0.376,1.506)
foot = np.array([-0.376, 1.506])
assert abs(foot[1] - foot[0] / 4 - 1.6) < 1e-3 and abs(foot @ np.array([4, 1])) < 5e-3
# l^infty/c_0：x_k=(-1)^k(1+1/k) で sup_{k>n}|x_k| は limsup=1 に近づく
for n in (10, 1000):
    assert 1 < max(abs((-1) ** k * (1 + 1 / k)) for k in range(n + 1, n + 50)) <= 1 + 1 / (n + 1)
ok("2.6 商空間の例と図の座標")

# ---------------------------------------------------------------- 2.7 節
# T_n x = n x_n, x_k = k^{-3/4}：T_n x = n^{1/4}、sum x_k^2 = sum k^{-3/2} < infinity
for n in (16, 81, 10**4):
    assert abs(n * n**-0.75 - n**0.25) < 1e-9
assert sum(k**-1.5 for k in range(1, 10**5)) < 1 + 2  # 和 <= 1 + 積分(1,∞) k^{-3/2} dk = 3
# 階段関数の積分は左端のリーマン和になる
for n in (10, 100, 1000):
    lt = np.arange(n) / n
    assert abs(np.exp(lt).sum() / n - (math.e - 1)) <= (math.e - 1) / n
ok("2.7 一様有界性を外した例、リーマン和")

# ---------------------------------------------------------------- 演習
# A1：f=x と f=1 で等号、無作為な5次多項式で p2 <= p3 <= 2 p2
grid = np.linspace(0, 1, 4001)


def p23(c):
    q = np.polynomial.Polynomial(c)
    d1 = np.abs(q.deriv()(grid)).max()
    return abs(q(0.0)) + d1, np.abs(q(grid)).max() + d1


assert np.allclose(p23([0, 1]), (1, 2)) and np.allclose(p23([1, 0]), (1, 1))
for c in rng.normal(size=(500, 6)):
    p2, p3 = p23(c)
    assert p2 <= p3 + 1e-12 and p3 <= 2 * p2 + 1e-12
ok("演習2.1（不等式と、等号になる例）")

for n in (1, 3, 10):
    v = rng.normal(size=(5000, n))
    a1, a2, ai = np.abs(v).sum(1), np.sqrt((v**2).sum(1)), np.abs(v).max(1)
    for lo, hi in ((ai, a2), (a2, a1), (a1, math.sqrt(n) * a2), (math.sqrt(n) * a2, n * ai)):
        assert np.all(lo <= hi + 1e-10)
ok("演習2.2（(1) の不等式を無作為な実ベクトルで）")

for n in (1, 5, 20):
    assert sum(F(1, 2**k) for k in range(1, n + 1)) == 1 - F(1, 2**n)
ok("演習2.3（φ(u^(n)) の値だけ）")

T = sp.Matrix([[R(1, 5), R(1, 10)], [R(1, 10), R(1, 5)]])
assert opnorm_inf(T) == R(3, 10)
inv = (sp.eye(2) - T).inv()
assert inv == sp.Matrix([[80, 10], [10, 80]]) / 63 and opnorm_inf(inv) == R(10, 7) == 1 / (1 - R(3, 10))
assert R(3, 10) ** 6 / R(7, 10) > R(1, 1000) >= R(3, 10) ** 7 / R(7, 10)
part = sum((T**k for k in range(1, 7)), sp.eye(2))
assert opnorm_inf(inv - part) == R(3, 10) ** 7 / R(7, 10)
ok("演習2.4（N=7、誤差は評価と等しい）")



def dist_lp(fv, constraints):
    """格子点の値 fv から、constraints @ g = 0 を満たす g までの最大値ノルムの距離（線形計画法）"""
    n = len(fv)
    eye, one = np.eye(n), np.ones((n, 1))
    sol = linprog(np.r_[np.zeros(n), 1.0], A_ub=np.r_[np.c_[-eye, -one], np.c_[eye, -one]], b_ub=np.r_[-fv, fv],
                  A_eq=np.c_[constraints, np.zeros(len(constraints))], b_eq=np.zeros(len(constraints)),
                  bounds=[(None, None)] * n + [(0, None)], method="highs")
    assert sol.status == 0
    return sol.fun


lpgrid = np.linspace(0, 1, 201)
ends = np.zeros((2, 201))
ends[0, 0] = ends[1, -1] = 1
for c in ([2, -3, 0.5], [0.3, 1, -2.5, 0.4], [-1, 4, -4]):
    fv = np.polynomial.Polynomial(c)(lpgrid)
    # 途中の値が端点の値より大きい関数でも、商ノルムは端点の値だけで決まる
    assert abs(dist_lp(fv, ends) - max(abs(fv[0]), abs(fv[-1]))) < 1e-8
ok("演習2.5（(2) の商ノルムを200等分の格子で。線形計画法、許容誤差 1e-8）")

# B1 検算：e1 - e_n/n は phi(x)=sum k x_k の核に属する
phi = lambda v: sum(k * c for k, c in enumerate(v, 1))
for n in (2, 9):
    assert phi([F(1)] + [F(0)] * (n - 2) + [-F(1, n)]) == 0
# B1(2)：x_n=e_n（φ(e_n)=n）で z_n = x - φ(x)/φ(x_n) x_n は核に属し、x との距離は |φ(x)|/n
v = [F(3), F(-1, 2), F(2), F(5)]
for n in (6, 60):
    zn = v + [F(0)] * (n - 5) + [-phi(v) / n]
    assert phi(zn) == 0 and abs(zn[-1]) == abs(phi(v)) / n
for n in (1, 5):  # B1(3)：x^n の導関数の最大値は n
    assert sp.diff(x**n, x).subs(x, 1) == n
ok("演習2.6（式(2.4)の φ で (2) の構成、(3) の x^n）")

for n in (1, 4, 11):
    assert sp.integrate(n * x, (x, 0, R(1, n))) + (1 - R(1, n)) == 1 - R(1, 2 * n)
# B2(2)：d(f,Y)=|∫f|。格子では、最初の点で値0、台形則の積分が0という2つの条件に置き換える
trap = np.full(201, 1 / 200)
trap[0] = trap[-1] = 1 / 400
cons = np.r_[ends[:1], trap[None, :]]
for c in ([0, 1], [0, 1, -3, 1.5], [0, -2, 0.5]):
    fv = np.polynomial.Polynomial(c)(lpgrid)
    exact = abs(np.polynomial.Polynomial(c).integ()(1.0))
    # 台形則の誤差 + 最初の点を使えないことによる誤差（重み 1/400）を許す
    assert abs(dist_lp(fv, cons) - exact) < 5e-3 * exact + 1e-4
ok("演習2.7（h_n の積分と、(2) の距離の公式を200等分の格子で。相対誤差 0.5% 程度）")

# B3：V^n の公式、ノルム、逆作用素
f = sp.Function("f")
for test in (sp.Integer(1), y**2, sp.sin(y)):
    it = test.subs(y, x) if test != 1 else sp.Integer(1)
    for n in range(1, 5):
        it = sp.integrate(sp.sympify(it).subs(x, t), (t, 0, x))
        closed = sp.integrate((x - y) ** (n - 1) / sp.factorial(n - 1) * test, (y, 0, x))
        assert sp.simplify(it - closed) == 0
        if test == 1:
            assert sp.expand(closed - x**n / sp.factorial(n)) == 0
L = sp.symbols("L", nonzero=True, real=True)
for test in (sp.Integer(1), y, sp.cos(y)):
    uu = sp.sympify(test).subs(y, x) + L * sp.integrate(sp.exp(L * (x - y)) * test, (y, 0, x))
    chk = uu - L * sp.integrate(uu.subs(x, t), (t, 0, x)) - sp.sympify(test).subs(y, x)
    for Lv, xv in ((0.7, 0.3), (-2.0, 0.9), (5.0, 1.0)):
        assert abs(complex(chk.subs({L: Lv, x: xv}).evalf(30))) < 1e-15
ok("演習2.8（V^n の公式は n<=4、逆作用素の式は3つの f と数点で）")

for p in (1.2, 2.0, 5.0):
    q = p / (p - 1)
    a, b = rng.uniform(0, 3, size=(2, 5000))
    assert np.all(a * b <= a**p / p + b**q / q + 1e-12)
    X, Y = rng.normal(size=(2, 3000, 6))
    lhs = np.abs(X * Y).sum(1)
    assert np.all(lhs <= (np.abs(X) ** p).sum(1) ** (1 / p) * (np.abs(Y) ** q).sum(1) ** (1 / q) + 1e-10)
    rr = p + 1.5
    assert np.all((np.abs(X) ** rr).sum(1) ** (1 / rr) <= (np.abs(X) ** p).sum(1) ** (1 / p) + 1e-12)
ok("演習2.9（(1)(2) の不等式を無作為な点で）")

for n in (2, 7, 50):  # B5(3)：T を n 次に切ると、逆作用素のノルムは n
    assert abs(np.linalg.norm(np.linalg.inv(np.diag(1 / np.arange(1, n + 1))), 2) - n) < 1e-9 * n
ok("演習2.10（(3) の逆作用素のノルムだけ）")

for n in (1, 5, 40):  # B6：f(x)=x の積分の式と評価
    val = np.exp(1j * n) / (1j * n) + (np.exp(1j * n) - 1) / n**2
    z, w = np.polynomial.legendre.leggauss(80)
    z, w = (z + 1) / 2, w / 2
    assert abs((w * z * np.exp(1j * n * z)).sum() - val) < 1e-12 and abs(val) <= 1 / n + 2 / n**2 + 1e-15
ok("演習2.11（検算欄の f(x)=x の式と評価だけ）")

# C1(4)：(0, sum_{k<=n} 2^{-k} e_k) のコーシー列の間隔（ノルムの2乗は等比級数の和）
for n, m in ((3, 8), (10, 30)):
    assert sum(F(1, 4**k) for k in range(n + 1, m + 1)) < F(1, 3 * 4**n)
ok("演習2.12（(4) のコーシー列の間隔だけ）")

# C2：J x = x - 2 phi(x) e1, phi(x)=sum k x_k を c00 の有限部分（長さ8）で
N = 8
J = sp.eye(N) - 2 * sp.Matrix(N, N, lambda i, j: (j + 1) if i == 0 else 0)
assert J * J == sp.eye(N)
for n in range(2, N + 1):
    col = J[:, n - 1]
    assert max(abs(c) for c in col) == 2 * n and col[0] == -2 * n and col[n - 1] == 1
ok("演習2.13（検算欄の J∘J=I と Je_n のノルムを長さ8で）")

# C3：f=(cos t, sin t) の積分のノルム
I1, I2 = sp.integrate(sp.cos(t), (t, 0, 1)), sp.integrate(sp.sin(t), (t, 0, 1))
val = math.sqrt(float(I1) ** 2 + float(I2) ** 2)
assert abs(val - 2 * math.sin(0.5)) < 1e-12 and abs(val - 0.959) < 5e-4 and val <= 1
ok("演習2.14（検算欄の積分のノルムだけ）")

print(f"\nすべて一致: {len(done)} 項目  (Python {platform.python_version()}, NumPy {np.__version__}, SymPy {sp.__version__})")
