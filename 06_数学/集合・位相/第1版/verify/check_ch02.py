"""第2章「距離空間」の検算。

有限の点・番号で、本文と解答の数値、反例、恒等式を assert で確かめる。
無限集合についての主張は証明の対象で、ここでは有限の範囲で合うことだけを見る。乱数は使わない。
使い方: python verify/check_ch02.py （不一致があれば非0で終わる）
"""
from fractions import Fraction as Fr
from itertools import accumulate, product
from math import atan, comb, cos, log, pi, sin, sqrt
from pathlib import Path

PARTS = Path(__file__).resolve().parent.parent / "parts"
ANS = (PARTS / "ch02_ans.tex").read_text(encoding="utf-8")


def tv(p, q):
    """有限集合の全変動距離を、全部分集合の上限として求める"""
    n = len(p)
    return max(abs(sum((p[i] - q[i]) for i in range(n) if m >> i & 1)) for m in range(1 << n))


def kol(p, q):
    return max(abs(a - b) for a, b in zip(accumulate(p), accumulate(q)))


def half_l1(p, q):
    return sum(abs(a - b) for a, b in zip(p, q)) / 2


# 命題（離散の全変動距離）と d_K <= d_TV：分母4の確率ベクトルを総当たり
vecs = [tuple(Fr(c, 4) for c in cs) for cs in product(range(5), repeat=4) if sum(cs) == 4]
for p, q in product(vecs, repeat=2):
    assert tv(p, q) == half_l1(p, q)
    assert kol(p, q) <= tv(p, q)
    assert all(abs(p[k] - q[k]) <= 2 * kol(p, q) for k in range(4))
# 全体の和の仮定を q の側だけ外す
assert tv((Fr(1),), (Fr(1, 2),)) == Fr(1, 2) and half_l1((Fr(1),), (Fr(1, 2),)) == Fr(1, 4)

# 演習 A1
mu = [Fr(1, 3)] * 3
nu = [Fr(comb(2, k), 4) for k in range(3)]
assert [a - b for a, b in zip(mu, nu)] == [Fr(1, 12), Fr(-1, 6), Fr(1, 12)]
assert tv(mu, nu) == Fr(1, 6) and kol(mu, nu) == Fr(1, 12)
assert abs(mu[0] + mu[2] - nu[0] - nu[2]) == Fr(1, 6) and abs(mu[1] - nu[1]) == Fr(1, 6)
assert r"d_{\mathrm{TV}}=\frac12\bigl(\frac1{12}+\frac16+\frac1{12}\bigr)=\frac16" in ANS

# 格子上の一様分布と [0,1] の一様分布：跳びの直前と直後で差をみる
for n in range(1, 60):
    atoms = [Fr(j, n) for j in range(1, n + 1)]
    cdf = lambda x: sum((Fr(1, n) for t in atoms if t <= x), Fr(0))  # F_{mu_n}
    diffs = []
    for k in range(n + 1):
        diffs.append(abs(cdf(Fr(k, n)) - Fr(k, n)))          # 点 k/n
        if k < n:
            diffs.append(abs(cdf(Fr(k, n)) - Fr(k + 1, n)))  # x -> (k+1)/n の左極限
    assert max(diffs) == Fr(1, n)

# d_1(g_n, 1) = 1/n：|g_n - 1| は区分線形なので、折れ点で分けた台形公式が厳密
for n in range(1, 60):
    gap = lambda t, n=n: abs(1 - 2 * max(Fr(0), 1 - n * t) - 1)
    knots = sorted({Fr(0), Fr(1, n), Fr(1)})
    assert sum((b - a) * (gap(a) + gap(b)) / 2 for a, b in zip(knots, knots[1:])) == Fr(1, n)

# 単位球の不等式
for a, b in product(range(-6, 7), repeat=2):
    ni, n2, n1 = max(abs(a), abs(b)), sqrt(a * a + b * b), abs(a) + abs(b)
    assert ni <= n2 + 1e-12 and n2 <= n1 + 1e-12 and n1 <= 2 * ni

# min{d,1} と d/(1+d) は距離（格子点で三角不等式）
pts = [Fr(k, 4) for k in range(-12, 13)]
for x, y, z in product(pts, repeat=3):
    for phi in (lambda t: min(t, 1), lambda t: t / (1 + t)):
        assert phi(abs(x - z)) <= phi(abs(x - y)) + phi(abs(y - z))

# 縮小写像：45度回転の0.9倍
c, s = cos(pi / 4), sin(pi / 4)
Tx, Ty = 0.9 * (c * 1 - s * 1), 0.9 * (s * 1 + c * 1)
assert abs(Tx) < 1e-12 and abs(Ty - 0.9 * sqrt(2)) < 1e-12 and max(abs(Tx), abs(Ty)) > 1

# arctan：間隔は詰まり、元の列の間隔は1
for n in (10, 100, 1000):
    assert abs(pi / 2 - atan(n)) < 1 / n and abs(atan(n) - atan(2 * n)) < 1 / n
# 図の座標（J の右半分を長さ 8.6 で描く）
for n, y in ((1, 4.300), (2, 6.062), (4, 7.259), (8, 7.919)):
    assert abs(atan(n) / (pi / 2) * 8.6 - y) < 2e-3, (n, atan(n) / (pi / 2) * 8.6)

# 演習 B1, B2
for n in range(1, 200):
    assert Fr(1, n) - Fr(1, 2 * n) == Fr(1, 2 * n)
    assert abs(abs(log(1 / n) - log(1 / (2 * n))) - log(2)) < 1e-12
for m in range(1, 80):
    gap = Fr(1, m) - Fr(1, m + 1)
    assert min(abs(Fr(1, m) - Fr(1, n)) for n in range(1, 300) if n != m) == gap

# 演習 B3
for n in range(1, 300):
    x = [1 / n] * n
    assert abs(sum(x) - 1) < 1e-9 and abs(sqrt(sum(t * t for t in x)) - 1 / sqrt(n)) < 1e-9

# 演習 B4 の反例：mu_n = delta_{-1/n}
F = lambda x: 1 if x >= 0 else 0
for n in range(1, 50):
    Fn = lambda x, n=n: 1 if x >= Fr(-1, n) else 0
    assert Fn(Fr(-1, n)) - F(Fr(-1, n)) == 1
for x in (Fr(-1, 7), Fr(0), Fr(3, 5)):
    assert all((1 if x >= Fr(-1, n) else 0) == F(x) for n in range(8, 100))

# 演習 C3(3)：偶数上と奇数上の一様分布
for n in range(1, 8):
    p = [Fr(1, n) if k % 2 == 0 else Fr(0) for k in range(2 * n)]
    q = [Fr(1, n) if k % 2 == 1 else Fr(0) for k in range(2 * n)]
    assert half_l1(p, q) == 1 and kol(p, q) == Fr(1, n)

print("check_ch02: すべて一致")
