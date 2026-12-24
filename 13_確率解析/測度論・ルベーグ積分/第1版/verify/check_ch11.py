"""第11章「位相空間上の測度：確率論への橋」の本文と解答に出る数値・有限の反例・恒等式を assert で確かめる。

使い方: python verify/check_ch11.py   （不一致があれば AssertionError で非0終了）

乱数は使わない（この章に乱数の実験はない）。有限の空間は総当たりし、無限和は等比級数の式と分数で、
指数分布の積分は SymPy で調べる。C[0,1] の関数は、折れ線か格子点の上の値で代表させる。
反例 11.11（非可測集合の上の測度）、定理 11.9 の無限次元の場合、集合論に関する記述、
引用した定理の存在の部分は、計算では確かめられないので、ここでは確かめていない。
"""
import pathlib
import re
from fractions import Fraction as F
from itertools import chain, combinations, product

import numpy as np
import sympy as sp


def subsets(xs):
    xs = list(xs)
    return [frozenset(s) for s in chain.from_iterable(combinations(xs, k) for k in range(len(xs) + 1))]


# ---- 反例 11.4・11.7 (H1)：X={0,1}、開集合 {∅,{1},X} ----
X = frozenset({0, 1})
OPEN = [frozenset(), frozenset({1}), X]
CLOSED = [X - U for U in OPEN]
assert set(CLOSED) == {frozenset(), frozenset({0}), X}
sig = set(OPEN)                                    # 開集合が生成する σ加法族（有限なので反復で求まる）
while True:
    new = sig | {X - A for A in sig} | {A | B for A in sig for B in sig}
    if new == sig:
        break
    sig = new
assert sig == set(subsets(X))
delta = lambda a: (lambda A: 1 if a in A else 0)
gap = lambda mu, B: min(mu(U - D) for D in CLOSED for U in OPEN if D <= B <= U)
assert gap(delta(1), frozenset({1})) == 1 and gap(delta(1), frozenset({0})) == 1      # 正則でない
# 連続関数は定数だけ：f の値が 2 つなら、f(0) だけを含む区間の逆像 {0} が開集合でない
assert frozenset({0}) not in OPEN and frozenset({1}) in OPEN

# ---- 定理 11.2・11.6 の最小の例：3 点の距離空間ではすべての集合が開かつ閉で、f_k（k>=1/最小距離）が指示関数になる ----
pts, dist = range(3), {(0, 1): 1.0, (1, 2): 0.5, (0, 2): 1.2}
d = lambda i, j: 0.0 if i == j else dist[tuple(sorted((i, j)))]
assert all(d(i, k) <= d(i, j) + d(j, k) + 1e-15 for i, j, k in product(pts, repeat=3))
for Fc in subsets(pts):
    if Fc:
        fk = lambda x, k: max(0.0, 1 - k * min(d(x, a) for a in Fc))
        assert all(fk(x, 2) == (x in Fc) for x in pts)                                  # k=2=1/0.5 で一致
        assert all(fk(x, 1) >= fk(x, 2) for x in pts)

# ---- 例 11.3 の重み 2^{-n}：先頭 N 個を除いた質量は 2^{-N} ----
tail = lambda N: 1 - sum(F(1, 2 ** n) for n in range(1, N + 1))
assert all(tail(N) == F(1, 2 ** N) for N in range(30))

# ---- 補題 11.5：0<=f_k<=1、k-リプシッツ、単調、F の外で 0 になる番号（F=[0,1]⊂R の格子点） ----
xs = [F(i, 40) for i in range(-60, 101)]
dF = lambda x: max(-x, x - 1, F(0))
for k in range(1, 9):
    v = [max(F(0), 1 - k * dF(x)) for x in xs]
    w = [max(F(0), 1 - (k + 1) * dF(x)) for x in xs]
    assert all(0 <= a <= 1 and b <= a for a, b in zip(v, w))
    assert all(abs(v[i] - v[j]) <= k * abs(xs[i] - xs[j]) for i in range(0, 161, 4) for j in range(0, 161, 4))
    assert all((a == 1) == (0 <= x <= 1) for a, x in zip(v, xs))
    assert all(a == 0 for a, x in zip(v, xs) if dF(x) > 0 and k >= 1 / dF(x))

# ---- 例題 11.1：1-2/M^2、T のリプシッツ性、20 t^n に一様収束する部分列がない ----
assert 1 - 2 * F(1, 10 ** 2) == F(98, 100)
ts = np.linspace(0, 1, 2001)
for al, be, al2, be2 in product((-10.0, 0.3, 7.0), repeat=4):
    assert abs(al + be * ts - al2 - be2 * ts).max() <= abs(al - al2) + abs(be - be2) + 1e-12
    assert abs(al + be * ts).max() <= 20
tt = np.concatenate([ts, 1 - np.logspace(-9, -1, 4000)])
for n in (1, 10, 100, 1000):                       # sup|t^n - t^m| は m→∞ で 1 に近づく（コーシー列でない）
    assert (tt ** n - tt ** (10 ** 4 * n)).max() > 0.99

# ---- 図 11.2：各段階の区間と共通部分が、描いた端点と合う ----
rows = [(1.6, [2.2, 5.0, 8.0]), (0.8, [1.5, 2.9, 4.0, 5.9, 7.2, 8.7]),
        (1.6 / 3, [1.4333, 2.2778, 3.1222, 3.9667, 5.8333, 6.2667, 7.6333, 8.2, 8.7667])]
assert all(abs(r - 1.6 / k) < 1e-12 for k, (r, _) in enumerate(rows, 1))                  # 半径の比は 1:1/2:1/3
tex = (pathlib.Path(__file__).resolve().parents[1] / "parts" / "ch11.tex").read_text(encoding="utf-8")
drawn = [([float(t.split("/")[0]) for t in m[0].split(",")], float(m[1])) for m in re.findall(
    r"\\foreach \\c(?:/\\h)? in \{([^}]*)\}\{\\fill[^;]*; \\draw\[thin\] \(\\c-([\d.]+),", tex)]
assert len(drawn) == 3                                                                    # 上の数が TeX の座標と同じ
assert all(cs == cs2 and abs(r - r2) < 1e-4 for (r, cs), (cs2, r2) in zip(rows, drawn))
widths = [float(s) for s in re.findall(r"line width=([\d.]+)mm\] \\Fpath", tex)]          # 図 11.1 の帯の幅 1:1/2:1/3
assert len(widths) == 3 and all(abs(widths[0] / k - v) < 0.01 for k, v in enumerate(widths, 1))
g = np.arange(0, 10600) / 1000 + 0.0005            # 端点を避けた格子
cov = [np.any([abs(g - c) <= r for c in cs], axis=0) for r, cs in rows]
runs = lambda m: [(round(a, 1), round(b, 1)) for a, b in zip(g[np.flatnonzero(np.diff(np.r_[0, m.astype(int)]) == 1)],
                                                              g[np.flatnonzero(np.diff(np.r_[m.astype(int), 0]) == -1)])]
assert runs(cov[0]) == [(0.6, 9.6)] and runs(cov[1]) == [(0.7, 4.8), (5.1, 9.5)]
assert runs(cov[2]) == [(0.9, 4.5), (5.3, 6.8), (7.1, 9.3)]
assert runs(cov[0] & cov[1] & cov[2]) == [(0.9, 4.5), (5.3, 6.8), (7.1, 9.3)]

# ---- 弱収束の注意：δ_{1/n} の積分は f(1/n)→f(0)、{0} の測度は 0 のまま ----
f_ = lambda x: np.cos(3 * x) / (1 + x * x)
assert abs(f_(1e-6) - f_(0)) < 1e-9
# ---- 反例 11.14 の E 上の汎関数：f_k の x→∞ の極限は 1、点ごとには k→∞ で 0 ----
fk2 = lambda x, k: min(1.0, max(0.0, x - k))
assert all(fk2(10.0 ** 6, k) == 1 for k in range(100)) and all(fk2(x, 50) == 0 for x in np.linspace(-50, 50, 101))

# ---- 演習 11.1 ----
wt = lambda n: F(1, 2 ** n)
assert tail(7) == F(1, 128) < F(1, 100) < F(1, 64) == tail(6)
best = lambda m: max(sum(map(wt, s)) for s in combinations(range(1, 13), m))
assert all(best(m) == 1 - F(1, 2 ** m) for m in range(1, 8))
seven = sorted((sum(map(wt, s)) for s in combinations(range(1, 13), 7)), reverse=True)
assert seven[0] == 1 - F(1, 128) and 1 - seven[1] == F(3, 256) > F(1, 100)

# ---- 演習 11.2 ----
x, k = sp.symbols("x k", positive=True)
h = 1 / k
assert sp.simplify(sp.integrate(x * sp.exp(-x), (x, 0, h)) - (1 - sp.exp(-h) * (1 + h))) == 0
I0 = 1 - k * (1 - sp.exp(-1 / k))
assert sp.simplify(sp.integrate((1 - k * x) * sp.exp(-x), (x, 0, h)) - I0) == 0
assert sp.limit(I0, k, sp.oo) == 0
val = lambda kk, n: max(F(0), 1 - F(kk, n))
assert all(val(kk, 10 ** 9) > 1 - F(1, 10 ** 6) for kk in range(1, 100))                # 先に n→∞
assert all(val(kk, n) == 0 for n in range(1, 50) for kk in range(n, n + 50))            # 先に k→∞

# ---- 演習 11.4 (2) ----
P = {-1: F(1, 3), 0: F(1, 3), 1: F(1, 3)}
E = lambda fn: sum(p * fn(y) for y, p in P.items())
tri = lambda s: max(0, 1 - abs(s))
assert E(lambda y: y ** 3) == 0 == E(lambda y: y) * E(lambda y: y ** 2) and E(lambda y: y ** 2) == F(2, 3)
assert E(lambda y: tri(y) * tri(y ** 2)) == F(1, 3) and E(tri) * E(lambda y: tri(y ** 2)) == F(1, 9)

# ---- 演習 11.5：山形の関数の間の距離は r/2、球の半径 r/4、r/2+r/4<r ----
r = 1.0
grid = np.unique(np.concatenate([[0, 1]] + [np.linspace(2.0 ** -n, 2.0 ** (1 - n), 65) for n in range(1, 13)]))
H = [np.interp(grid, [2.0 ** -n, 1.5 * 2.0 ** -n, 2.0 ** (1 - n)], [0, r / 2, 0], left=0, right=0) for n in range(1, 13)]
assert all(abs(abs(H[i] - H[j]).max() - r / 2) < 1e-12 for i in range(12) for j in range(i))
assert all(abs(a).max() == r / 2 for a in H) and r / 2 + r / 4 < r

# ---- 演習 11.7：|w_δ(f)-w_δ(g)|<=2||f-g||、δ についての単調性、w_δ(t^n)=1-(1-δ)^n ----
m = 200
tg = np.linspace(0, 1, m + 1)
lag = abs(np.subtract.outer(np.arange(m + 1), np.arange(m + 1)))


def w(f, j):                                       # δ=j/m、格子点の上の最大値
    return abs(np.subtract.outer(f, f))[lag <= j].max()


fs = [np.sin(3 * tg), abs(tg - 0.3), np.sqrt(tg), tg ** 7, np.cos(20 * tg), np.where(tg < .5, tg, 1 - tg)]
for a, b in combinations(fs, 2):
    for j in (1, 10, 60, 200):
        assert abs(w(a, j) - w(b, j)) <= 2 * abs(a - b).max() + 1e-12
assert all(w(a, 1) <= w(a, 10) <= w(a, 100) for a in fs)
for n in (1, 5, 50, 500):
    for j in (2, 20, 100):
        assert abs(w(tg ** n, j) - (1 - (1 - j / m) ** n)) < 1e-12
assert 1 - (1 - 0.01) ** 100 > 0.5
# 解答 (2) の各点有界：f(0) と δ_1 以下の刻みの振動から |f(t)|<=|f(0)|+l（l δ_1>=1、w<=1）
for a in fs:
    j1 = max(j for j in range(1, m + 1) if w(a, j) <= 1)
    assert abs(a).max() <= abs(a[0]) + int(np.ceil(m / j1))
assert sum(F(1, 2 ** (q + 1)) for q in range(1, 60)) < F(1, 2)

print("ch11: all checks passed")
