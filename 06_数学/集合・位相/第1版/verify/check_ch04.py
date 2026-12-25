"""第4章「コンパクト性」の検算。

有限位相空間は総当たりで、無限の例は有限個の点・番号で assert する。
無限集合についての主張は証明の対象で、ここでは有限の範囲で合うことだけを見る。乱数は使わない。
使い方: python verify/check_ch04.py （不一致があれば非0で終わる）
"""
from fractions import Fraction as Fr
from itertools import product
from math import log, sqrt, isclose


def topologies(n):
    """点 0..n-1 の上の位相をすべて返す（集合はビットで表す）。"""
    full = (1 << n) - 1
    mid = range(1, full)
    out = []
    for bits in range(1 << len(mid)):
        fam = {0, full} | {m for i, m in enumerate(mid) if bits >> i & 1}
        if all((a | b) in fam and (a & b) in fam for a in fam for b in fam):
            out.append(frozenset(fam))
    return out


def hausdorff(O, n):
    return all(any(u >> x & 1 and v >> y & 1 and not u & v for u in O for v in O)
               for x in range(n) for y in range(n) if x != y)


def continuous(f, OX, OY, nX):
    return all(sum(1 << x for x in range(nX) if V >> f[x] & 1) in OX for V in OY)


T3 = topologies(3)
assert len(T3) == 29
full = 7

# 定理4.4：有限空間の部分集合はすべてコンパクト。ハウスドルフなら離散なので、すべて閉
for O in T3:
    if hausdorff(O, 3):
        assert all((full ^ K) in O for K in range(8))
# 反例：2点の密着位相で {1} は閉でない
assert (3 ^ 1) not in {0, 3}

# 系4.5：有限空間では、コンパクトからハウスドルフへの連続全単射は同相
for OX in T3:
    for OY in T3:
        if not hausdorff(OY, 3):
            continue
        for f in product(range(3), repeat=3):
            if len(set(f)) == 3 and continuous(f, OX, OY, 3):
                inv = [f.index(y) for y in range(3)]
                assert continuous(inv, OY, OX, 3)

# 演習4.5：Y がハウスドルフ（有限なので離散でコンパクト）なら、連続とグラフが閉は同値
for OX in T3:
    for OY in T3:
        if not hausdorff(OY, 3):
            continue
        basis = [(U, V) for U in OX for V in OY]
        for f in product(range(3), repeat=3):
            G = {(x, f[x]) for x in range(3)}
            closed = all(any(U >> x & 1 and V >> y & 1 and not any(U >> a & 1 and V >> b & 1 for a, b in G)
                             for U, V in basis)
                         for x in range(3) for y in range(3) if (x, y) not in G)
            assert closed == continuous(f, OX, OY, 3)

# 演習4.9(3)：a=0, b=1, c=2
O = {0b000, 0b100, 0b101, 0b110, 0b111}
assert frozenset(O) in T3
A, B = 0b001, 0b010
assert (7 ^ A) in O and (7 ^ B) in O and not A & B
assert all(U & V for U in O for V in O if U & A == A and V & B == B)
assert not hausdorff(O, 3)

# 反例4.6：像は (1,0) に近づくが逆像は 0 に近づかない
from math import cos, sin, pi
for n in (10, 100, 1000):
    t = 2 * pi - 1 / n
    assert abs(cos(t) - 1) + abs(sin(t)) < 2 / n and t > 6

# 例4.17：g と h は互いに逆で、像は単位円の上
for t in [Fr(k, 7) for k in range(-40, 41)]:
    u, v = 2 * t / (t * t + 1), (t * t - 1) / (t * t + 1)
    assert u * u + v * v == 1 and v < 1 and u / (1 - v) == t

# 管の補題の反例：x != 0, y = 1/|x| は N に入らない
for x in [Fr(1, k) for k in range(1, 50)] + [Fr(-3, 7), Fr(5)]:
    y = 1 / abs(x)
    assert not abs(x) * (1 + abs(y)) < 1
    assert abs(Fr(0)) * (1 + abs(y)) < 1

# 例題4.1：最小点は s/n（境界の場合を含む）。格子で確かめる
def nll(p, s, n):
    L = p ** s * (1 - p) ** (n - s)
    return float("inf") if L == 0 else -log(L)


for n in range(1, 8):
    for s in range(n + 1):
        grid = [Fr(k, 8 * n) for k in range(8 * n + 1)]
        best = min(grid, key=lambda p: nll(p, s, n))
        assert best == Fr(s, n)

# 4.3節の仮定を外す例
vals = [Fr(k, 1000) for k in range(1, 1001)]
assert min(vals) > 0 and Fr(1) > min(vals)          # f(0)=1, f(p)=p は 0 をとらない
assert max(Fr(k, 1000) if k < 1000 else 0 for k in range(1001)) < 1

# 反例4.9：標準基底は互いに sqrt2
for n in range(5):
    for m in range(5):
        if n != m:
            d = sqrt(sum(((i == n) - (i == m)) ** 2 for i in range(5)))
            assert isclose(d, sqrt(2))

# 反例4.13：A={n1,n3,...} では x_{n_k}(A) が 1,0,1,0,...
ns = [k * k + 3 for k in range(1, 20)]
Aset = set(ns[0::2])
assert [int(n in Aset) for n in ns] == [1 - (k % 2) for k in range(len(ns))]

# 反例4.14 の対角線の取り方（有限の範囲。「無限個」は個数の多い方で代える）
rows = [[(n * (m + 3) // 5) % 2 for m in range(6)] for n in range(4000)]
N = list(range(len(rows)))
b, stages = [], []
for m in range(6):
    ones = [n for n in N if rows[n][m]]
    bit = int(2 * len(ones) >= len(N))
    N = [n for n in N if rows[n][m] == bit]
    b.append(bit)
    stages.append(N)
    assert N
picks = []
for Nk in stages:
    picks.append(min(n for n in Nk if not picks or n > picks[-1]))
for k, n in enumerate(picks):
    assert all(rows[n][m] == b[m] for m in range(k + 1))

# 演習4.6：3つの反例の sup は 1（または 1 に近い）
for n in (3, 10, 100):
    bump = lambda x: max(Fr(0), 1 - n * abs(x - Fr(1, n)))
    assert bump(Fr(1, n)) == 1 and bump(Fr(0)) == 0
    assert bump(Fr(1, 2)) == 0 if n > 4 else True
    assert float(1 - Fr(1, 10 ** 6)) ** n > 0.99      # x^n の sup は 1 に近い

# 演習4.7：Phi の評価。長さ M の打ち切りで総当たり
M = 7
phi = {x: sum(Fr(2 * x[i], 3 ** (i + 1)) for i in range(M)) for x in product((0, 1), repeat=M)}
for x in phi:
    for y in phi:
        if x == y:
            continue
        m = next(i for i in range(M) if x[i] != y[i]) + 1
        assert Fr(1, 3 ** m) <= abs(phi[x] - phi[y]) <= Fr(1, 3 ** (m - 1))

# 演習4.10(3)：arctan の像は開区間
from math import atan
assert all(abs(atan(x)) < pi / 2 for x in (-1e6, -3.0, 0.0, 5.0, 1e6))

# 演習4.11(3)：a_n < r/4 なら x + (r/2)e_n は Q の外
r = Fr(1)
an = Fr(1, 5)
for x_n in (-an, Fr(0), an):
    assert abs(x_n + r / 2) > an

print("check_ch04: OK")
