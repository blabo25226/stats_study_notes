"""第3章「ルベーグ測度とルベーグ・スティルチェス測度」の本文と解答に出る数値・有限の場合の恒等式を assert で確かめる。

使い方: python verify/check_ch03.py   （不一致があれば AssertionError で非0終了）

有理数の計算は Fraction で厳密に行う。乱数は使わない（乱数を使う実験は sim_ch03.py）。
σ加法性、非可測集合の存在、一意性のように可算無限の演算が関わる主張は、有限の計算では確かめられない。証明の代わりにはならない。
"""
from fractions import Fraction as F
from itertools import combinations, product
from math import exp, gamma, isqrt, log, pi, prod, sqrt

INF = float("inf")


def cut(p, q):
    """半開区間 (p,q]。空なら None"""
    return (p, q) if p < q else None


def diff(i, j):
    """(a,b] から (c,d] を除いた残り（互いに素な区間の列）"""
    if i is None:
        return []
    if j is None:
        return [i]
    (a, b), (c, d) = i, j
    return [x for x in (cut(a, min(b, c)), cut(max(a, d), b)) if x]


def meet(i, j):
    return None if i is None or j is None else cut(max(i[0], j[0]), min(i[1], j[1]))


def box_diff(A, B):
    """半開直方体の差を、本文の帰納法のとおりに互いに素な直方体へ分ける"""
    if len(A) == 1:
        return [(x,) for x in diff(A[0], B[0])]
    out = [r + (A[-1],) for r in box_diff(A[:-1], B[:-1])]
    core = tuple(meet(x, y) for x, y in zip(A[:-1], B[:-1]))
    if None not in core:
        out += [core + (x,) for x in diff(A[-1], B[-1])]
    return out


def vol(A):
    return prod((q - p for p, q in A), start=F(1))


def inside(x, A):
    return all(p < t <= q for t, (p, q) in zip(x, A))


def check_volume():
    ivs = [(F(a), F(b)) for a, b in combinations(range(4), 2)]
    for d, step in ((1, 1), (2, 1), (3, 7)):
        boxes = list(product(ivs, repeat=d))[::step]
        cells = list(product(range(1, 4), repeat=d))  # 単位立方体は右上の頂点で代表できる
        for A in boxes:
            for B in boxes:
                parts = box_diff(A, B)
                for x in cells:
                    n = sum(inside(x, P) for P in parts)
                    assert n == (inside(x, A) and not inside(x, B))
                common = [meet(x, y) for x, y in zip(A, B)]
                rest = F(0) if None in common else vol(common)
                assert vol(A) == rest + sum(vol(P) for P in parts)
    # 内側と外側の近似: 体積の差は δ→0 で 0 に近づく
    A = ((F(0), F(1)), (F(-1), F(2)), (F(1), F(3)))
    prev = None
    for k in range(1, 12):
        e = F(1, 2**k)
        gap = vol([(p, q + e) for p, q in A]) - vol([(p + e, q) for p, q in A])
        assert gap > 0 and (prev is None or gap < prev)
        prev = gap
    assert prev < F(1, 50)
    # (0,1] の (1/(n+1),1/n] への分割
    assert sum(F(1, n) - F(1, n + 1) for n in range(1, 101)) == 1 - F(1, 101)


def check_small_large():
    # 有理数の被覆: Σ 2^{-n}/2 = 1/2 < 1
    assert sum(F(1, 2 ** (n + 1)) for n in range(1, 60)) < F(1, 2)
    # 左端が負のときに 0 に替えても、値は 2^{-n}/2 以下
    assert all(r - max(F(0), r - F(1, 2 ** (n + 1))) <= F(1, 2 ** (n + 1)) for n in range(1, 12) for r in (F(k, 97) for k in range(1, 98)))
    # 無限次元の球
    assert 1 / sqrt(2) > 2 * 0.25 and 0.5 + 0.25 < 1
    # 正則性の具体例: U の長さ 1+ε/2、D の長さ 1-ε/4 以上、差は 3ε/4 < ε
    eps = F(1, 7)
    assert (1 + 2 * eps / 4) - (1 - eps / 4) == 3 * eps / 4 < eps
    # 太いカントール集合
    l = F(1)
    for n in range(1, 40):
        assert l > F(1, 4**n)
        l = (l - F(1, 4**n)) / 2
        assert l == (F(1, 2**n) + F(1, 4**n)) / 2 and 2**n * l == (1 + F(1, 2**n)) / 2
        assert 1 - sum(F(2 ** (k - 1), 4**k) for k in range(1, n + 1)) == 2**n * l


def check_stieltjes():
    def mass(right, left):
        """F（右連続）と左極限から (a,b], (a,b), [a,b], {a} の値を返す"""
        return (lambda a, b: right(b) - right(a), lambda a, b: left(b) - right(a),
                lambda a, b: right(b) - left(a), lambda a: right(a) - left(a))

    # 例題: 1/4 δ0 + 1/2 δ1 + 1/4 λ(0,1)
    R = lambda x: F(0) if x < 0 else (F(1, 4) + F(x) / 4 if x < 1 else F(1))
    L = lambda x: F(0) if x <= 0 else (F(1, 4) + F(x) / 4 if x <= 1 else F(1))
    ho, op, cl, pt = mass(R, L)
    assert (pt(0), pt(1)) == (F(1, 4), F(1, 2)) and op(0, 1) == F(1, 4)
    assert pt(0) + op(0, 1) == F(1, 2) and pt(0) + pt(1) == F(3, 4)
    grid = [F(k, 5) for k in range(-6, 12)]
    lam = lambda a, b: max(F(0), min(b, F(1)) - max(a, F(0)))
    for a, b in combinations(grid, 2):
        assert ho(a, b) == F(1, 4) * (a < 0 <= b) + F(1, 2) * (a < 1 <= b) + lam(a, b) / 4
    # 演習 A1
    R = lambda x: F(x) if x < 1 else F(x) + 2
    L = lambda x: F(x) if x <= 1 else F(x) + 2
    ho, op, cl, pt = mass(R, L)
    assert (pt(1), op(0, 1), cl(1, 2), op(0, 2)) == (2, 1, 3, 4)
    for a, b in combinations(grid, 2):
        assert ho(a, b) == b - a + 2 * (a < 1 <= b)
    # 有限個の加法性は途中が打ち消し合う
    assert sum(ho(a, b) for a, b in zip(grid, grid[1:])) == ho(grid[0], grid[-1])
    # 反例: 右連続でない F
    H = lambda x: 0 if x <= 0 else 1
    assert H(1) - H(0) == 1 and all(H(F(1, n)) - H(F(1, n + 1)) == 0 for n in range(1, 200))
    # 外側の近似も壊れる: (-1,0] の値は 0、それを内部に含む (p,q] の値は 1
    assert H(0) - H(-1) == 0 and all(H(F(1, k)) - H(p) == 1 for k in range(1, 200) for p in (F(-1), -1 - F(1, k)))
    # 固定された時刻までの観察
    for th, c in ((0.5, 2.0), (1.3, 0.7)):
        assert abs(1 - (1 - exp(-th * c)) - exp(-th * c)) < 1e-15
    assert round(exp(-1), 3) == 0.368
    # μ から F を作る式の3つの場合（μ = λ + 2δ_1 + δ_{-1/2} で確かめる）
    m = lambda a, b: b - a + 2 * (a < 1 <= b) + (a < F(-1, 2) <= b)
    G = lambda x: m(F(0), x) if x >= 0 else -m(x, F(0))
    assert all(G(b) - G(a) == m(a, b) for a, b in combinations(grid, 2))


def cantor_F(x, seen=()):
    """有理数でのカントール関数（関数方程式を、軌道が周期的になるまでたどって厳密に解く）"""
    x, path = F(x), []
    pos = {}
    while x not in pos:
        pos[x] = len(path)
        if F(1, 3) <= x <= F(2, 3):
            val = F(1, 2)
            break
        if x in (0, 1):
            val = x
            break
        path.append(F(0) if x < F(1, 3) else F(1, 2))
        x = 3 * x if x < F(1, 3) else 3 * x - 2
    else:  # 周期 path[k:] : v = α + 2^{-p} v
        k = pos[x]
        cyc = path[k:]
        alpha = sum(c / 2**i for i, c in enumerate(cyc))
        val = alpha / (1 - F(1, 2 ** len(cyc)))
        path = path[:k]
    for c in reversed(path):
        val = c + val / 2
    return val


def check_cantor():
    level = [(F(0), F(1))]
    for n in range(0, 9):
        digits = sorted((sum(F(a, 3 ** (k + 1)) for k, a in enumerate(t)),) for t in product((0, 2), repeat=n))
        assert [l for l, _ in level] == [d[0] for d in digits]
        assert len(level) == 2**n and all(r - l == F(1, 3**n) for l, r in level)
        assert all(level[i][1] < level[i + 1][0] for i in range(len(level) - 1))
        assert sum(r - l for l, r in level) == F(2, 3) ** n
        if n <= 7:
            assert all(cantor_F(r) - cantor_F(l) == F(1, 2**n) for l, r in level)
        level = sorted([(l / 3, r / 3) for l, r in level] + [((2 + l) / 3, (2 + r) / 3) for l, r in level])
    # 分かれた桁 k での間隔 3^{-k}
    for n in range(1, 8):
        for k in range(1, n + 1):
            assert F(2, 3**k) - sum(F(2, 3**j) for j in range(k + 1, n + 1)) - F(1, 3**n) == F(1, 3**k)
    # 関数方程式、単調性、値
    pts = [F(j, 60) for j in range(61)] + [F(j, 81) for j in range(82)]
    for x in pts:
        if x <= F(1, 3):
            assert cantor_F(x) == cantor_F(3 * x) / 2
        if x >= F(2, 3):
            assert cantor_F(x) == F(1, 2) + cantor_F(3 * x - 2) / 2
        if F(1, 3) <= x <= F(2, 3):
            assert cantor_F(x) == F(1, 2)
    vals = [cantor_F(x) for x in sorted(pts)]
    assert vals == sorted(vals)
    assert cantor_F(F(1, 4)) == F(1, 3) and cantor_F(F(2, 9)) == F(1, 4) and cantor_F(F(1, 3)) == F(1, 2)
    assert abs(float(sum(F(2, 9**j) for j in range(1, 30))) - 0.25) < 1e-15
    # 平均、分散、4次中心モーメント（自己相似の式と、有限桁の厳密な計算の極限）
    m, V, m4 = F(1, 2), F(1, 8), F(7, 320)
    assert m == (1 + m) / 3 and V == (4 * F(1, 4) + V) / 9 and m4 == (1 + 6 * V + m4) / 81
    assert V > F(1, 12)
    for n in (4, 8, 12):
        xs = [0]
        for _ in range(n):  # 整数で計算し、3^n で割る
            xs = [3 * x + a for x in xs for a in (0, 2)]
        N, s = len(xs), F(1, 3**n)
        mean = F(sum(xs), N) * s
        var = F(sum(x * x for x in xs), N) * s * s - mean**2
        assert mean == (1 - s) / 2 and var == F(1, 8) * (1 - F(1, 9**n))
    # 一様分布との差 1/6（sim_ch03.py の失敗条件）
    assert max(abs(cantor_F(x) - x) for x in pts) == F(1, 6) == cantor_F(F(1, 3)) - F(1, 3)
    # 反例で使う、やがて周期的にならない列（k が平方数のとき 2、そのほかは 0）: ずらした列が長く一致し続けない
    b = [2 * (isqrt(k) ** 2 == k) for k in range(1, 3001)]
    assert all(b[i:i + 1000] != b[j:j + 1000] for i, j in combinations(range(40), 2))


def check_exercises():
    # A2: 薄い直方体の体積
    assert all(F(1, k) * 6**2 <= F(36, k) for k in range(1, 5))
    # B1: 単位球の体積の評価
    omega = lambda d: pi ** (d / 2) / gamma(d / 2 + 1)
    assert abs(omega(1) - 2) < 1e-12
    assert all((2 * sqrt(d)) ** -d <= omega(d) <= 2**d for d in range(1, 12))
    # B3: 7 を含まない並びの個数
    for n in range(1, 6):
        assert sum("7" not in f"{j:0{n}d}" for j in range(10**n)) == 9**n
    for n, k in ((1, 2), (2, 2), (2, 3)):
        assert sum("7" not in f"{j:0{n + k}d}"[n:] for j in range(10 ** (n + k))) == 10**n * 9**k
    # B4: Q(u)<=x <=> u<=F(x)
    th, c = 0.5, 2.0
    Fc = lambda x: 0.0 if x < 0 else (1 - exp(-th * x) if x < c else 1.0)
    Q = lambda u: min(-log(1 - u) / th, c)
    for i in range(1, 200):
        for j in range(-5, 60):
            u, x = i / 200.3, j / 13.7
            assert (Q(u) <= x) == (u <= Fc(x))
    vals = {0: F(1, 4), 1: F(1, 4), 2: F(1, 2)}  # 離散分布で厳密に
    Fd = lambda x: sum(p for v, p in vals.items() if v <= x)
    for i in range(1, 40):
        u = F(i, 40)
        q = min(v for v in vals if Fd(v) >= u)
        assert all((q <= x) == (u <= Fd(x)) for x in (F(k, 3) for k in range(-3, 10)))
    # C1: 桁ごとの和で C-C=[-1,1]（有限桁）
    n = 5
    for t in product(range(3), repeat=n):
        a = [0 if d == 0 else 2 for d in t]
        b = [2 * d - x for d, x in zip(t, a)]
        assert set(b) <= {0, 2} and [x + y for x, y in zip(a, b)] == [2 * d for d in t]
        val = lambda ds: sum(F(d, 3 ** (k + 1)) for k, d in enumerate(ds))
        assert val(a) - (1 - val(b)) == 2 * val(t) - 1
    # C1(2) の不等式: 2*(3/4)ℓ = 3ℓ/2 > ℓ+|t| （|t|<ℓ/2）
    assert all(2 * F(3, 4) > 1 + F(k, 100) for k in range(50))
    # C2: G(x)=x+F(x) は、取り除いた区間を平行移動し、長さの合計は 1-(2/3)^n
    level, total = [(F(0), F(1))], F(0)
    for _ in range(7):
        nxt = []
        for l, r in level:
            w = (r - l) / 3
            assert cantor_F(l + w) == cantor_F(r - w)
            total += (r - w + cantor_F(r - w)) - (l + w + cantor_F(l + w))
            nxt += [(l, l + w), (r - w, r)]
        level = nxt
    assert total == 1 - F(2, 3) ** 7
    # C3: 1次変換による面積（靴ひもの公式）と、楕円の面積
    for a, b, c_, d in product(range(-2, 3), repeat=4):
        P = [(0, 0), (a, c_), (a + b, c_ + d), (b, d)]
        area = abs(sum(P[i][0] * P[(i + 1) % 4][1] - P[(i + 1) % 4][0] * P[i][1] for i in range(4))) / 2
        assert area == abs(a * d - b * c_)
    s11, s12, s22, r = 2.0, 0.6, 1.0, 1.5  # Σ と r。x1 で切った長さを足して面積を求める
    det, top, N = s11 * s22 - s12**2, r * sqrt(s11), 200000
    area = sum(2 * sqrt(max(0.0, det * (r * r - x * x / s11) / s11)) for x in
               (-top + (k + 0.5) * 2 * top / N for k in range(N))) * 2 * top / N
    assert abs(area - pi * r**2 * sqrt(det)) < 1e-5


if __name__ == "__main__":
    for fn in (check_volume, check_small_large, check_stieltjes, check_cantor, check_exercises):
        fn()
        print(f"ok: {fn.__name__}")
    print("第3章の検算: すべて一致")
