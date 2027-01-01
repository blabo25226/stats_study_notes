"""関数解析I 第0章「破れの地図」の検算。

目的    : 本文と解答に現れる数値、恒等式、有限個で確かめられる反例を再計算し、assert で判定する。
使い方  : python verify/check_ch00.py    （不一致なら非0で終了する）
乱数    : 使わない（乱数を使う実験は sim_ch00.py）。
許容誤差: 有理数と数式の計算は誤差0。浮動小数点の計算は各項目に書く。
注意    : 無限次元の主張は、有限個の項や点に切って確かめている。証明の代わりにはならない。
          項目名の括弧内に、実際に確かめた範囲を書く。
"""
import cmath
import math
import pathlib
import platform
import re

import numpy as np
import sympy as sp

done = []
x, y, t = sp.symbols("x y t", real=True)
R = sp.Rational


def ok(name):
    done.append(name)
    print(f"ok  {name}")


def e(n, size):
    v = sp.zeros(size, 1)
    v[n - 1] = 1
    return v


def norm2(v):
    return sum(sp.Abs(c) ** 2 for c in v)


def J(n, c=0):
    """右シフトの切断。右上の成分を c にする"""
    a = np.diag(np.ones(n - 1), -1).astype(complex)
    a[0, n - 1] += c
    return a


# ---------------------------------------------------------------- F1・F6
size = 12
for n in range(1, size + 1):
    for m in range(1, size + 1):
        assert norm2(e(n, size) - e(m, size)) == (0 if n == m else 2)
ok("F1 |e_n-e_m|^2=2（12項まで）")
for n in (1, 7, 100):  # x=n e_n と y=(1/k)
    assert n * R(1, n) == 1
assert sp.summation(1 / sp.Symbol("k", positive=True) ** 2, (sp.Symbol("k", positive=True), 1, sp.oo)) == sp.pi**2 / 6
ok("F6 (1/k) は l^2 に属し、<n e_n, y>=1")

# ---------------------------------------------------------------- F2
for n in (1, 2, 4, 8, 50):
    assert sp.integrate(1 - n * x, (x, 0, R(1, n))) == R(1, 2 * n)
    assert sp.integrate((1 - n * x) ** 2, (x, 0, R(1, n))) == R(1, 3 * n)
ok("F2 f_n の1-ノルム 1/(2n) と 2-ノルムの2乗 1/(3n)（n=1,2,4,8,50）")

# ---------------------------------------------------------------- F3
v = list(sp.symbols("x1:9"))
Sh = lambda w: [sp.Integer(0)] + w
Lf = lambda w: w[1:]
assert Lf(Sh(v)) == v and Sh(Lf(v)) == [0] + v[1:] and Lf([1] + [0] * 5) == [0] * 5
ok("F3 LS=I、SLx=(0,x2,x3,...)、Le_1=0（最初の8項）")

# ---------------------------------------------------------------- F4
grid = np.linspace(0, 1, 400001)
for n in (1, 2, 4, 25):
    for lam in (0.0, 0.3, 0.5, 0.6, 1.0):
        pts = np.concatenate([grid, [lam], [lam + 1 / (2 * n)] * (lam <= 0.5), [lam - 1 / (2 * n)] * (lam > 0.5)])
        assert pts.min() >= 0 and pts.max() <= 1  # 最大をとる点が [0,1] に入る
        f = np.maximum(0, 1 - n * abs(pts - lam))
        assert abs(f.max() - 1) < 1e-12 and abs(abs((pts - lam) * f).max() - 1 / (4 * n)) < 1e-12
        f = np.maximum(0, 1 - n * abs(grid - lam))
        assert (((grid - lam) * f) ** 2).mean() <= (f**2).mean() / n**2
s, n_ = sp.symbols("s n", positive=True)
assert sp.expand(s * (1 - n_ * s) - (1 / (4 * n_) - n_ * (s - 1 / (2 * n_)) ** 2)) == 0
ok("F4 |(M_x-λ)f_{n,λ}|=1/(4n)（n と λ の20通り）と平方完成")

# 定義の直後の例：D(T)=span{e_1}、Te_1=0 では、T-λI の値域が1次元以下なので C^2 への全射でない
l_ = sp.Symbol("l")
img = sp.Matrix([0, 0]) - l_ * sp.Matrix([1, 0])  # (T-λI)e_1
assert img[1] == 0 and sp.solve(img[0], l_) == [0]  # e_2 は値域に入らず、固有値は 0 だけ
ok("F4 定義域が C^2 の全体でない例：固有値は 0 だけで、どの λ でも全射でない")

# ---------------------------------------------------------------- F5
for n in (1, 2, 9):
    assert sp.diff(x**n, x).subs(x, 1) == n
lam = sp.Symbol("lambda")
for g in (sp.Integer(1), x**2, sp.exp(3 * x)):
    for l0 in (sp.Integer(0), sp.Integer(2), -1 + 3 * sp.I):
        f = sp.exp(l0 * x) * sp.integrate(sp.expand(sp.exp(-l0 * y) * g.subs(x, y)), (y, 0, x))
        assert sp.simplify(sp.expand(sp.diff(f, x) - l0 * f - g)) == 0 and sp.simplify(f.subs(x, 0)) == 0
        fv = sp.lambdify(x, f, "numpy")
        gv = sp.lambdify(x, g, "numpy")
        u = np.linspace(0, 1, 1001)
        assert abs(fv(u) * np.ones_like(u)).max() <= math.exp(abs(complex(l0))) * abs(gv(u) * np.ones_like(u)).max() + 1e-12
# 両端で 0 とすると、g=e^{λy} では積分が 1 になり解がない
assert sp.integrate(sp.expand(sp.exp(-lam * y) * sp.exp(lam * y)), (y, 0, 1)) == 1
ok("F5 f'-λf=g, f(0)=0 の解の式と評価（g は3通り、λ は3通り）")

# ---------------------------------------------------------------- 右シフトのスペクトル
for l0 in (0.5, 0.9 * cmath.exp(1j), 1.0, cmath.exp(2j)):  # (S-λ)x=e_1 の解 x_k=-λ^{-k}
    w = [-(l0 ** -k) for k in range(1, 40)]
    assert abs(-l0 * w[0] - 1) < 1e-12 and all(abs(w[k - 1] - l0 * w[k]) < 1e-9 * abs(w[k]) for k in range(1, 39))
    assert all(abs(c) >= 1 - 1e-12 for c in w)
for l0 in (1.1, -1.5, 2 * cmath.exp(1j)):  # |λ|>1：|x|<=|y|/(|λ|-1)
    yy = np.array([1 / k * cmath.exp(1j * k * k) for k in range(1, 2001)])
    xx, prev = [], 0
    for c in yy:
        prev = (prev - c) / l0
        xx.append(prev)
    xx = np.array(xx)
    assert np.linalg.norm(xx) <= np.linalg.norm(yy) / (abs(l0) - 1)
    assert abs(np.concatenate([[0], xx[:-1]]) - l0 * xx - yy).max() < 1e-12
ok("右シフト：|λ|<=1 の解の成分の絶対値が1以上、|λ|>1 の評価（39項、2000項）")

# ---------------------------------------------------------------- 切断した行列
for n in (2, 3, 6):  # 特性多項式は厳密に計算する
    z, c = sp.symbols("z c")
    a = sp.zeros(n, n)
    for k in range(1, n):
        a[k, k - 1] = 1
    assert sp.expand((z * sp.eye(n) - a).det()) == z**n
    a[0, n - 1] += c
    assert sp.expand((z * sp.eye(n) - a).det()) == z**n - c
    vec = sp.Matrix([z ** (n - k) for k in range(1, n + 1)])
    assert all(sp.expand(r).subs(c, z**n).expand() == 0 for r in a * vec - z * vec)
ok("J_N の特性多項式 z^N と J_N(c) の特性多項式 z^N-c（N=2,3,6、厳密）")

table = {50: 0.631, 100: 0.794, 200: 0.891, 400: 0.944}
for n, val in table.items():
    r = 10 ** (-10 / n)
    assert abs(r - val) <= 5.01e-4
    ev = np.linalg.eigvals(J(n, 1e-10))
    assert abs(abs(ev) - r).max() < 1e-4  # 数値の固有値も同じ円周に載る（許容 1e-4）
    ang = np.sort(np.angle(ev))
    assert abs(np.diff(ang) - 2 * math.pi / n).max() < 1e-3
ok("表 J_N(1e-10) の固有値の半径（N=50,100,200,400、許容 1e-4）")
sim = {50: 0.484498, 100: 0.700457, 200: 0.839770, 400: 0.917814}  # 2026-12-24 の sim_ch00.py の出力の1つ（N=400 は、実行ごとに小数第4〜5位で変わる）
tex = (pathlib.Path(__file__).resolve().parents[1] / "parts" / "ch00.tex").read_text(encoding="utf-8")
rows = re.findall(r"^\$(\d+)\$ & \$([\d.]+)\$ & \$([\d.]+)\$ & \$0\$", tex, re.M)
assert [(int(a), b, c_) for a, b, c_ in rows] == [(n, f"{table[n]:.3f}", f"{sim[n]:.3f}") for n in table]
ok("本文の表の2列目と3列目（3列目は、記録した sim_ch00.py の出力の丸め。再計算との比較は sim_ch00.py が行う）")
for n in table:  # そのまま渡すと、ちょうど 0 が返る
    assert (np.linalg.eigvals(J(n).real) == 0).all()
ok("J_N をそのまま eigvals に渡すと、固有値はすべてちょうど 0（N=50,100,200,400）")
for n in (2, 5, 40):  # 摂動 c e_1 e_N^T の大きさは |c|
    assert abs(np.linalg.norm(J(n, 0.3j) - J(n), 2) - 0.3) < 1e-14
ok("摂動 c e_1 e_N^T の大きさは |c|（N=2,5,40）")

for n in (5, 20, 60):
    for l0 in (0.5, 0.8j, 0.95):
        w = np.linalg.solve(J(n) - l0 * np.eye(n), np.eye(n)[:, 0])
        exact = np.array([-(l0 ** -k) for k in range(1, n + 1)])
        assert abs(w / exact - 1).max() < 1e-9 and np.linalg.norm(w) >= abs(l0) ** -n * (1 - 1e-9)
ok("(J_N-λ)^{-1} e_1 = (-λ^{-k})_k（N=5,20,60、相対誤差 1e-9）")

# |Sx-P_N S P_N x|^2 = sum_{k>=N}|x_k|^2
xs = list(sp.symbols("a1:10", real=True))
for n in (2, 5, 8):
    s1 = [0] + xs
    s2 = ([0] + xs[: n - 1]) + [0] * (len(s1) - n)
    assert sp.expand(sum((a - b) ** 2 for a, b in zip(s1, s2)) - sum(c**2 for c in xs[n - 1 :])) == 0
ok("Sx-P_N S P_N x のノルム（9項の x、N=2,5,8）")

# ---------------------------------------------------------------- 演習
u = lambda n: e(n, 14) + e(n + 1, 14)  # sqrt(2) u_n
for n in range(1, 13):
    assert norm2(u(n)) / 2 == 1
    for m in range(n + 1, 14):
        assert norm2(u(n) - u(m)) / 2 == (1 if m == n + 1 else 2)
ok("演習0.1 u_n のノルムと距離（14項まで）")

for n in (1, 2, 10):
    assert sp.integrate(x**n, (x, 0, 1)) == R(1, n + 1) and sp.integrate(x ** (2 * n), (x, 0, 1)) == R(1, 2 * n + 1)
for n in (1, 10, 10**4, 10**8):
    assert n**0.75 / (n + 1) <= n**-0.25 and n**0.75 / math.sqrt(2 * n + 1) >= n**0.25 / math.sqrt(3) * (1 - 1e-12)
ok("演習0.2 x^n のノルムと h_n の評価")

T = lambda w: [c for z_ in w for c in (z_, sp.Integer(0))]
Rr = lambda w: w[::2]
assert Rr(T(v)) == v and T(Rr(v)) == [c if i % 2 == 0 else 0 for i, c in enumerate(v)]
ok("演習0.3 RT=I と TR（最初の8項）")

for n in (2, 5, 30):
    for l0 in (0.5, -0.9, 0.7j):
        LN = J(n).T
        w = np.array([l0**k for k in range(n)])
        assert abs(np.linalg.norm(LN @ w - l0 * w) - abs(l0) ** n) < 1e-14
assert np.allclose(J(2).T @ [1, 0.5], [0.5, 0])
ok("演習0.4 |L_N v-λv|=|λ|^N（N=2,5,30）")

for n in (1, 2, 5):
    g = sp.sin(n * sp.pi * x) / (n * sp.pi)
    assert sp.simplify(sp.diff(g, x) - sp.cos(n * sp.pi * x)) == 0 and g.subs(x, 0) == 0
    assert g.subs(x, R(1, 2 * n)) == 1 / (n * sp.pi)
ok("演習0.5 g_n とその導関数")

for n, val in ((20, 0.5), (40, 0.7071), (80, 0.8409)):
    assert f"{2 ** (-20 / n):.4f}" == f"{val:.4f}"  # 小数第5位を四捨五入
    assert abs(abs(np.linalg.eigvals(J(n, 2.0**-20))) - val).max() < 1e-4
assert abs(math.sqrt(0.70711) - 0.8409) <= 5e-5
assert sp.Matrix([[0, R(1, 4)], [1, 0]]).eigenvals() == {R(1, 2): 1, -R(1, 2): 1}
ok("演習0.6 固有値の絶対値")

print(f"\nすべて一致: {len(done)} 項目  (Python {platform.python_version()}, NumPy {np.__version__}, SymPy {sp.__version__})")
