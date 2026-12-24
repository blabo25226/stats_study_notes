"""関数解析I 第4章「バナッハ空間の三大原理」の検算。

目的    : 本文と解答に現れる数値、有限個で確かめられる反例、恒等式を再計算し、assert で判定する。
使い方  : python verify/check_ch04.py    （不一致なら非0で終了する）
乱数    : 使わない（したがって sim_ch04.py は作っていない）。
許容誤差: 有理数と数式の計算は誤差0。浮動小数点（倍精度）の計算は各項目に書く。
離散化  : ルベーグ定数は n=1,4,16,64,256,1024 の6段階で、式(4.9)、正接の和、数値積分の3通りで計算する。
注意    : ここで調べるのは有限個の n や有限次元に切った場合だけで、定理の証明の代わりにはならない。
失敗条件: (a) n の小さい範囲だけを見て L_n を有界と読む。(b) 2n+1 点の等間隔格子で |D_n| を平均すると
          つねに 1 になる（下で実際に確かめる）。
"""
import math
import platform

import numpy as np
import sympy as sp
from scipy.integrate import quad, trapezoid

done = []
x, y, t, e = sp.symbols("x y t varepsilon", real=True)
R = sp.Rational


def ok(name):
    done.append(name)
    print(f"ok  {name}")


# ---------------------------------------------------------------- 4.1 節
for n in (1, 10, 1000):
    assert math.isclose(n * (math.sqrt(1 / n) - 0), math.sqrt(n))  # T_n f, f = sqrt
    assert n * (1 - (-1)) == 2 * n  # f(0)=-1, f(1/n)=1
ok("4.1 T_n f = n(f(1/n)-f(0)) のノルム 2n と f=sqrt(x) での値 sqrt(n)")

k = np.arange(1, 2_000_001, dtype=float)
assert np.sum(k ** (-1.5)) < 2.6125 and np.all(np.isclose(k[:1000] * k[:1000] ** (-0.75), k[:1000] ** 0.25))
for N in (1, 5, 50):  # F_N が球を含まない: x in F_N, r>0, n>4N/r
    for r in (1.0, 0.1, 0.001):
        n = int(4 * N / r) + 1
        for xn in (-N / n, 0.0, N / n):
            assert abs(n * (xn + r / 2)) > N
ok("反例4.2 (k^{-3/4}) は l^2 の元で n x_n = n^{1/4}。F_N は球を含まない")

for N in (1, 4, 20):  # 例題4.1: ||f_N|| = s_N
    a = np.array([(-1) ** j / (j + 1) + 1j / (j + 2) for j in range(N)])
    s = np.sqrt(np.sum(abs(a) ** 2))
    assert np.isclose(np.sum(a * np.conj(a)).real, s**2) and np.isclose(np.linalg.norm(np.conj(a)), s)
ok("例題4.1 f_N のノルム（許容誤差 1e-8 相対）")

# ---------------------------------------------------------------- 4.2 節
for n in (1, 7, 100):
    v = np.ones(n)
    assert np.max(abs(v)) == 1 and np.sum(abs(v)) == n
for rho in (1.0, 0.3, 0.01):
    n = math.ceil(2 / rho)
    assert rho / 2 * n >= 1 - 1e-12
ok("反例4.5、4.11 (l^1,||.||_1)->(l^1,||.||_inf) の逆は有界でない")

f = sp.Function("f")
u = (1 - x) * sp.Integral(y * f(y), (y, 0, x)) + x * sp.Integral((1 - y) * f(y), (y, x, 1))
u1 = -sp.Integral(y * f(y), (y, 0, x)) + sp.Integral((1 - y) * f(y), (y, x, 1))
assert sp.simplify(sp.diff(u, x) - u1) == 0
assert sp.simplify(sp.diff(u1, x) + f(x)) == 0
A0 = (1 - x) * sp.integrate(y, (y, 0, x)) + x * sp.integrate(1 - y, (y, x, 1))
assert sp.simplify(A0 - x * (1 - x) / 2) == 0
A1 = sp.integrate(y, (y, 0, x)) + sp.integrate(1 - y, (y, x, 1))
assert sp.simplify(A1 - (x**2 + (1 - x) ** 2) / 2) == 0
w = x * (1 - x) / 2
assert w.subs(x, R(1, 2)) == R(1, 8) and abs(sp.diff(w, x).subs(x, 0)) == R(1, 2) and sp.diff(w, x, 2) == -1
assert R(1, 8) + R(1, 2) + 1 == R(13, 8)
s1 = sp.sin(sp.pi * x) / e
assert sp.simplify(-sp.diff(s1, x, 2) + (-sp.pi**2 + e) * s1 - sp.sin(sp.pi * x)) == 0
assert sp.diff(sp.sin(sp.pi * x), x).subs(x, 0) == sp.pi  # C^2 ノルムは 1+pi+pi^2
om, c0_ = sp.symbols("omega c", positive=True)
for rhs in (sp.Integer(1), y, y**2, sp.exp(y)):  # u''+omega^2 u=-f、u(0)=0 の解の式
    us = c0_ * sp.sin(om * x) - sp.integrate(sp.sin(om * (x - y)) * rhs, (y, 0, x)) / om
    res = sp.diff(us, x, 2) + om**2 * us + rhs.subs(y, x)
    assert abs(sp.N(us.subs({x: 0, om: 3, c0_: 2}))) < 1e-12
    assert all(abs(sp.N(res.subs({x: v, om: 3, c0_: 2}))) < 1e-12 for v in (R(1, 5), R(1, 2), R(9, 10)))
ok("例題4.2 解の公式、最小の定数 13/8、q=-pi^2+eps の解と一意可解性")

# ---------------------------------------------------------------- 4.3 節
for n in (1, 3, 10):
    assert sp.integrate(1 - n * x, (x, 0, R(1, n))) == R(1, 2 * n)
    assert sp.diff(x**n, x).subs(x, 1) == n
ok("例4.13(3)、反例4.16 の数値")

# ---------------------------------------------------------------- 4.4 節
C = 4 / math.pi**2


def D(n, s):
    s = np.asarray(s, dtype=float)
    return 1 + 2 * np.cos(np.outer(np.arange(1, n + 1), s)).sum(axis=0)


for n in (1, 3, 8, 25):
    s = np.linspace(0.01, math.pi, 500)
    assert np.allclose(D(n, s), np.sin((n + 0.5) * s) / np.sin(s / 2), atol=1e-10)
    assert D(n, [0.0])[0] == 2 * n + 1
ok("式(4.6) ディリクレ核の公式（許容誤差 1e-10）")


def L_exact(n):  # 式(4.9)
    tj = np.concatenate([2 * math.pi * np.arange(n + 1) / (2 * n + 1), [math.pi]])
    kk = np.arange(1, n + 1)[:, None]
    phi = tj + 2 * (np.sin(kk * tj) / kk).sum(axis=0)
    return float(np.sum((-1.0) ** np.arange(n + 1) * np.diff(phi)) / math.pi)


def L_tan(n):  # 別の式: 1/(2n+1) + (2/pi) sum tan(pi k/(2n+1))/k
    kk = np.arange(1, n + 1)
    return 1 / (2 * n + 1) + 2 / math.pi * float(np.sum(np.tan(math.pi * kk / (2 * n + 1)) / kk))


table = {1: (0.2809, 1.4360, 3.0000, 1.4360), 4: (0.6523, 1.8801, 3.5618, 1.3182),
         16: (1.1483, 2.4065, 4.1237, 1.2828), 64: (1.6918, 2.9590, 4.6855, 1.2735),
         256: (2.2490, 3.5185, 5.2474, 1.2711), 1024: (2.8096, 4.0798, 5.8092, 1.2706)}
for n, (lo, val, up, df) in table.items():
    L = L_exact(n)
    assert abs(L - L_tan(n)) < 1e-9
    zeros = [2 * math.pi * j / (2 * n + 1) for j in range(n + 1)] + [math.pi]
    if n <= 64:  # 零点で区切ったガウス求積
        g, wg = np.polynomial.legendre.leggauss(20)
        tot = 0.0
        for a, b in zip(zeros, zeros[1:]):
            m, h = (a + b) / 2, (b - a) / 2
            tot += h * np.sum(wg * abs(D(n, m + h * g)))
        assert abs(tot / math.pi - L) < 1e-9
    for shown, true in ((lo, C * math.log(n + 1)), (val, L), (up, C * math.log(n) + 3), (df, L - C * math.log(n))):
        assert abs(shown - true) < 5.1e-5, (n, shown, true)
for n in range(1, 3001):
    L = L_tan(n)
    assert C * math.log(n + 1) <= L <= C * math.log(n) + 2 + C + math.pi**2 / 24
assert 2 + C + math.pi**2 / 24 < 2.817 < 3
d = [L_tan(n) - C * math.log(n) for n in (10**3, 10**4, 10**5)]
assert d[0] > d[1] > d[2] and all(abs(v - 1.2704) < 3e-4 for v in d)
ok("表4.1 ルベーグ定数（3通りの計算、差 1e-9 以下）、式(4.7)（n<=3000）、差が約 1.2704")

n10 = math.exp(7 * math.pi**2 / 4)
assert 3.16e7 < n10 < 3.18e7 and abs(C * math.log(n10) + 3 - 10) < 1e-9
for n in (1, 8, 100):  # 粗い格子
    s = 2 * math.pi * np.arange(-n, n + 1) / (2 * n + 1)
    assert abs(np.mean(abs(D(n, s))) - 1) < 1e-9
ok("失敗条件 L_n>=10 には n>=3.17e7、2n+1 点の格子では平均が 1")

s = np.linspace(1e-3, math.pi / 2, 2000)
g = 1 / np.sin(s) - 1 / s
assert np.all(g >= 0) and np.all(g <= math.pi * s / 12 + 1e-12)
for n in (1, 5, 40):
    I = sum(quad(lambda v: abs(math.sin(v)) / v if v else 1.0, j * math.pi, min(j + 1, n + 0.5) * math.pi)[0] for j in range(n + 1))
    H = sum(1 / j for j in range(1, n + 1))
    assert 2 / math.pi * H <= I <= math.pi + 2 / math.pi * H
    assert 2 / math.pi * I <= L_exact(n) <= 2 / math.pi * I + math.pi**2 / 24
ok("命題4.20 の証明の途中の不等式（n=1,5,40）")

for n in (4, 16):  # f_eps で L_n に近づく。零点で区切って積分
    vals = []
    for ep in (1e-1, 1e-2, 1e-3):
        s = np.linspace(-math.pi, math.pi, 400_001)
        Dn = D(n, s) if n == 4 else np.where(abs(s) < 1e-9, 2 * n + 1, np.sin((n + .5) * s) / np.where(abs(s) < 1e-9, 1, np.sin(s / 2)))
        vals.append(trapezoid(Dn**2 / (abs(Dn) + ep), s) / (2 * math.pi))
        assert L_exact(n) - ep - 1e-6 <= vals[-1] <= L_exact(n) + 1e-6
    assert vals[0] < vals[1] < vals[2]
ok("補題4.19 S_n f_eps(0) は L_n-eps 以上（許容誤差 1e-6）")

# ---------------------------------------------------------------- 演習
assert sp.simplify((sp.integrate(1 + 2 * sp.cos(t), (t, 0, 2 * sp.pi / 3)) - sp.integrate(1 + 2 * sp.cos(t), (t, 2 * sp.pi / 3, sp.pi))) / sp.pi
                   - (R(1, 3) + 2 * sp.sqrt(3) / sp.pi)) == 0
assert abs(1 / 3 + 2 * math.sqrt(3) / math.pi - 1.436) < 5e-4 and abs(L_exact(1) - (1 / 3 + 2 * math.sqrt(3) / math.pi)) < 1e-12
ok("演習4.4 L_1 = 1/3 + 2 sqrt3/pi")

for n, shown in ((2, 0.4453), (8, 0.8905)):  # 図4.3右の下界の座標のうち、表4.1 にないもの
    assert abs(C * math.log(n + 1) - shown) < 5.1e-5
ok("図4.3右 下界の座標 n=2, 8")

g = np.linspace(0, 1, 10001)
for n in (1, 10, 100):
    dlt = np.sqrt(g) - (np.sqrt(g + 1 / n) - math.sqrt(1 / n))
    assert np.all(dlt >= -1e-12) and np.max(dlt) <= 1 / math.sqrt(n) + 1e-12
assert sp.integrate(1, (y, 0, x)) == x and x.subs(x, 1) + sp.diff(x, x) == 2  # f=1: ||Tf||_{C^1} = 2
for n in (1, 10, 100, 1000):  # u_n = sin(nx)/n: ||u_n'||/||u_n||_{C^1} は 1/(1+1/n) 以上 1 以下
    sup_u, sup_du = np.max(abs(np.sin(n * g))) / n, np.max(abs(np.cos(n * g)))
    assert sup_du == 1 and 1 / (1 + 1 / n) - 1e-12 <= sup_du / (sup_u + sup_du) <= 1
ok("演習4.2 sqrt(x+1/n)-sqrt(1/n) は sqrt(x) に一様収束（誤差 1/sqrt n 以下）、||T||=2 と ||T^{-1}||=1 の評価")

Q = lambda fn, n: sum(fn(j / n) for j in range(1, n + 1)) / n + n * (fn(n**-2) - fn(0))
for p in range(5):
    er = [abs(Q(lambda v: v**p, n) - 1 / (p + 1)) for n in (10, 100, 1000)]
    assert er[2] < 2e-3 and er[2] <= er[0] + 1e-12
q4 = [Q(lambda v: v**0.25, n) for n in (10, 100, 1000)]
assert all(abs(v - 0.8 - math.sqrt(n)) < 0.2 for v, n in zip(q4, (10, 100, 1000)))
for n in (2, 3, 5, 50):  # 点ごとに重みを集めて ||Q_n|| = 1 + 2n
    wt = {}
    for pt, c in [(R(j, n), R(1, n)) for j in range(1, n + 1)] + [(R(1, n**2), n), (R(0), -n)]:
        wt[pt] = wt.get(pt, 0) + c
    assert len(wt) == n + 2 and sum(abs(c) for c in wt.values()) == 1 + 2 * n
ok("演習4.5(4) 多項式では収束し、x^{1/4} では sqrt n で発散、||Q_n||=1+2n")

for kk in (1, 10, 1000):
    assert math.isclose((2 + 1 / kk) / (1 / kk), 2 * kk + 1)
    assert math.isclose(kk * (1 / math.sqrt(kk)) ** 2, 1)
ok("演習4.6(3)、4.7(3) の比")

for n in (3, 10):  # 演習4.8: 有界な行列の例 a_ij = 1/(i+j-1) と、対角行列
    Hn = [1 / (np.add.outer(np.arange(1, m + 1), np.arange(m))) for m in (n, 2 * n, 4 * n)]
    nr = [np.linalg.norm(h, 2) for h in Hn]
    assert nr[0] < nr[1] < nr[2]
    assert np.linalg.norm(np.diag(np.arange(1.0, n + 1)), 2) == n
ok("演習4.8 左上の部分行列のノルムは増加、対角行列 diag(i) では n")

for N in (1, 2, 7, 30):
    s = np.linspace(0.01, math.pi, 400)
    K = sum((D(n, s) if n else np.ones_like(s)) for n in range(N)) / N
    assert np.allclose(K, (np.sin(N * s / 2) / np.sin(s / 2)) ** 2 / N, atol=1e-9)
    assert sum(2 * n + 1 for n in range(N)) == N * N
ok("演習4.9 核 K_N の公式と K_N(0)=N")

T = np.array([[1.0, 1.0]])
a = np.linalg.norm(T.T @ [1.0])
x0 = T.T @ np.linalg.inv(T @ T.T) @ np.array([3.0])
assert np.isclose(a, math.sqrt(2)) and np.allclose(x0, [1.5, 1.5]) and np.isclose(np.linalg.norm(x0), 3 / a)
ok("演習4.10 最小ノルム解の例")

g = np.linspace(0, 1, 101)
for c0 in np.linspace(-2, 2, 21):
    for c1 in np.linspace(-2, 2, 21):
        assert abs(c1) <= 2 * np.max(abs(c0 + c1 * g)) + 1e-12
assert np.max(abs(1 - 2 * g)) == 1
ok("演習4.11 span{1,x} で C=2")

assert sp.summation(R(1, 9) ** sp.Symbol("n", integer=True), (sp.Symbol("n", integer=True), 1, sp.oo)) == R(1, 8)
for n in range(1, 12):
    xn = {4**j: R(1, 3**j) for j in range(1, 12)}
    assert 4**n * xn[4**n] == R(4, 3) ** n >= R(1, 6) * R(4, 3) ** n
    assert sum(R(1, 3**j) for j in range(n + 1, 40)) < R(1, 2) * R(1, 3**n)
assert R(2, 3) - R(1, 2) == R(1, 6)
for fac in (1, -1, R(2, 3)):  # 別の選び方 x_n = x_{n-1} + fac 3^{-n} e_{4^n} も (2) の条件を満たす
    for n in range(1, 12):
        assert abs(fac) * R(1, 3**n) <= R(1, 3**n) and 4**n * abs(fac) * R(1, 3**n) >= R(2, 3) * R(1, 3**n) * 4**n
ok("演習4.13 x の具体形、||x||^2=1/8、誤差 3^{-n}/2、選び方が1通りでないこと")

for mu in (R(1, 2), 1, R(3, 2), 2):
    for N in (1, 4, 9):
        tot = sum(sp.binomial(N, j) * abs(1 - mu) ** (N - j) * mu**j for j in range(N + 1))
        assert tot == (1 if mu <= 1 else (2 * mu - 1) ** N)
tau = 2.0
for mu in (0.5, 1.5, 3.0):  # 整合性の評価と、滑らかな関数では不安定でも収束に見えること
    for N in (50, 500):
        h = tau / N
        s = np.linspace(-math.pi, math.pi, 2001)
        fn = lambda v: np.sin(2 * v) + np.cos(v)  # ||f''|| <= 5
        eta = np.max(abs((1 - mu) * fn(s) + mu * fn(s + h / mu) - fn(s + h))) / h
        assert eta <= h * (1 + 1 / mu) * 5
    er = [abs((1 - mu + mu * np.exp(1j * h / mu)) ** N - np.exp(1j * tau)) for N in (100, 10000) for h in [tau / N]]
    assert er[1] < er[0] / 50
assert (2 * 1.5 - 1) ** 50 > 1e15
ok("演習4.14 ||R_N^N|| の値、整合性の評価、e^{ix} では mu>1 でも収束")

print(f"\nすべて一致: {len(done)} 項目  (Python {platform.python_version()}, NumPy {np.__version__}, SymPy {sp.__version__})")
