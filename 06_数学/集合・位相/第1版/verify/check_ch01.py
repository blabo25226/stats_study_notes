"""第1章「集合・写像・濃度」の検算。

有限の場合の恒等式、反例、本文と解答の数値を assert で確かめる。
無限集合についての主張は証明の対象であり、ここでは有限の範囲で合うことだけを見る。
使い方: python verify/check_ch01.py （不一致があれば非0で終わる）
"""
from fractions import Fraction as Fr
from itertools import combinations, product


def subsets(s):
    s = list(s)
    return [frozenset(c) for r in range(len(s) + 1) for c in combinations(s, r)]


def image(f, a):
    return frozenset(f[x] for x in a)


def preimage(f, b):
    return frozenset(x for x in f if f[x] in b)


def check_preimage_and_image():
    """命題（逆像・像）と演習B1を、4点→3点の全写像で確かめる。"""
    xs, ys = range(4), range(3)
    X, Y = frozenset(xs), frozenset(ys)
    px, py = subsets(xs), subsets(ys)
    for vals in product(ys, repeat=len(xs)):
        f = dict(zip(xs, vals))
        for b in py:
            assert preimage(f, Y - b) == X - preimage(f, b)
            assert image(f, preimage(f, b)) == b & image(f, X)
            for c in py:
                assert preimage(f, b | c) == preimage(f, b) | preimage(f, c)
                assert preimage(f, b & c) == preimage(f, b) & preimage(f, c)
        for a in px:
            assert a <= preimage(f, image(f, a))
            for c in px:
                assert image(f, a | c) == image(f, a) | image(f, c)
                assert image(f, a & c) <= image(f, a) & image(f, c)
        surj = image(f, X) == Y
        assert surj == all(image(f, preimage(f, b)) == b for b in py)
    # 単射性の同値は 3点→4点（単射も非単射もある）で確かめる
    xs, ys = range(3), range(4)
    X, Y = frozenset(xs), frozenset(ys)
    px = subsets(xs)
    for vals in product(ys, repeat=len(xs)):
        f = dict(zip(xs, vals))
        inj = len(set(vals)) == len(xs)
        assert inj == all(image(f, a & c) == image(f, a) & image(f, c) for a in px for c in px)
        assert inj == all(preimage(f, image(f, a)) == a for a in px)
    # f(A^c)=f(A)^c がすべての A で成り立つのは全単射のときだけ（反例の表）
    for ny in (2, 3, 4):
        Y = frozenset(range(ny))
        for vals in product(range(ny), repeat=3):
            f = dict(zip(range(3), vals))
            bij = len(set(vals)) == 3 == ny
            assert bij == all(image(f, X - a) == Y - image(f, a) for a in px)


def check_counterexamples_map():
    # 値が2つある対応
    rel = {"x": {1, 2}}
    def pre(b):
        return {x for x in rel if rel[x] & b}
    assert pre({1}) & pre({2}) == {"x"} and pre(set()) == set()
    assert pre({1, 2} - {1}) == {"x"} and set(rel) - pre({1}) == set()
    # 定値写像
    f = {1: 0, 2: 0}
    assert image(f, {1} & {2}) == frozenset() and image(f, {1}) & image(f, {2}) == {0}
    assert image(f, {2}) == {0} and {0, 1} - image(f, {1}) == {1}
    # さいころ
    die = {w: 1 - w % 2 for w in range(1, 7)}
    assert preimage(die, {1}) == {2, 4, 6}


def check_equivalence():
    r = range(-30, 31)
    # |x-y|<=1 は推移的でない
    def near(x):
        return {w for w in r if abs(w - x) <= 1}
    assert near(0) == {-1, 0, 1} and near(1) == {0, 1, 2}
    assert near(0) & near(1) and near(0) != near(1)
    # 3を法とする類: x^2 mod 3 は定まり、偶奇は定まらない
    assert all((x * x - y * y) % 3 == 0 for x in r for y in r if (x - y) % 3 == 0)
    assert (0 - 3) % 3 == 0 and 0 % 2 != 3 % 2
    # 演習A2（4を法とする）
    assert len({x % 4 for x in r}) == 4
    assert all((x - y) % 2 == 0 for x in r for y in r if (x - y) % 4 == 0)
    assert (0 - 4) % 4 == 0 and (0 % 3, 4 % 3) == (0, 1)
    # 分割の命題: 4点集合の全関係のうち同値関係であるものは15個（ベル数）で、類は分割になる
    pts = range(4)
    pairs = [(a, b) for a in pts for b in pts if a < b]
    count = 0
    for bits in product((0, 1), repeat=len(pairs)):
        R = {(a, a) for a in pts}
        for (a, b), v in zip(pairs, bits):
            if v:
                R |= {(a, b), (b, a)}
        cls = {x: frozenset(w for w in pts if (w, x) in R) for x in pts}
        trans = all((a, d) in R for (a, b) in R for (c, d) in R if b == c)
        part = all(cls[x] == cls[y] for x in pts for y in pts if cls[x] & cls[y])
        assert trans == part
        count += trans
    assert count == 15


def phi(m, n):
    return (m + n - 2) * (m + n - 1) // 2 + n


def check_pairing():
    S = 80
    vals = [phi(m, s - m) for s in range(2, S + 1) for m in range(1, s)]
    assert sorted(vals) == list(range(1, S * (S - 1) // 2 + 1))
    # 図の番号
    assert [[phi(m, n) for m in range(1, 5)] for n in range(1, 5)] == [
        [1, 2, 4, 7], [3, 5, 8, 12], [6, 9, 13, 18], [10, 14, 19, 25]]
    # 可算和の番号づけ psi の単射性（重なりのある族）
    fam = {i: [i * k for k in range(1, 40)] for i in range(1, 12)}
    psi = {}
    for x in {x for a in fam.values() for x in a}:
        i = min(i for i in fam if x in fam[i])
        psi[x] = phi(i, fam[i].index(x) + 1)
    assert len(set(psi.values())) == len(psi)


def diagonal(F, X):
    return frozenset(x for x in X if x not in F[x])


def check_cantor():
    for n in range(4):
        X = range(n)
        P = subsets(X)
        assert len(P) == 2 ** n > n
        for vals in product(P, repeat=n):
            assert diagonal(dict(zip(X, vals)), X) not in vals
    assert diagonal({1: {1, 2}, 2: {1}}, (1, 2)) == {2}
    # 図の表
    rows = {1: (1, 0, 1, 0, 1), 2: (1, 1, 0, 0, 1), 3: (0, 1, 0, 1, 0), 4: (1, 0, 0, 1, 0)}
    assert [1 - rows[k][k - 1] for k in range(1, 5)] == [0, 0, 1, 0]
    # 演習A4
    assert diagonal({1: {1, 2}, 2: set(), 3: {1, 3}}, (1, 2, 3)) == {2}
    N = range(1, 200)
    assert diagonal({n: {k for k in N if k % n == 0} for n in N}, N) == frozenset()
    assert diagonal({n: set(range(1, n)) for n in N}, N) == frozenset(N)
    # 有限部分集合の番号づけ
    codes = {sum(2 ** (k - 1) for k in a) for a in subsets(range(1, 11))}
    assert codes == set(range(2 ** 10))


def cb_bijection(X, Y, f, g):
    """本文の証明のとおりに h を作る（X, Y は有限の範囲で切り出したものでもよい）。"""
    C, layer = set(), set(X) - {g[y] for y in Y}
    while layer - C:
        C |= layer
        layer = {g[f[x]] for x in layer if x in f and f[x] in g}
    inv = {g[y]: y for y in Y}
    return {x: (f[x] if x in C else inv[x]) for x in X}


def check_cantor_bernstein():
    # 有限集合では単射2つから全単射
    from itertools import permutations
    for pf in permutations(range(4)):
        for pg in permutations(range(4)):
            h = cb_bijection(range(4), range(4), dict(enumerate(pf)), dict(enumerate(pg)))
            assert sorted(h.values()) == [0, 1, 2, 3]
    # 無限の鎖: X=Y=N, f(n)=2n, g(n)=2n-1 と g(n)=2n+1。K 以下の値がちょうど1回ずつ出る
    K = 400
    for fx, gx in ((lambda n: 2 * n, lambda n: 2 * n - 1),
                   (lambda n: 2 * n, lambda n: 2 * n + 1),
                   (lambda n: n + 1, lambda n: n + 1)):
        big = range(1, 6 * K)
        f = {n: fx(n) for n in big}
        g = {n: gx(n) for n in range(1, 12 * K)}
        inv = {v: k for k, v in g.items()}
        finv_all = {v: k for k, v in f.items()}
        def in_C(x):  # 鎖を逆にたどり、X の元で止まるか
            seen = set()
            while x not in seen:
                seen.add(x)
                if x not in inv:
                    return True
                y = inv[x]
                if y not in finv_all:
                    return False
                x = finv_all[y]
            return False
        h = [f[x] if in_C(x) else inv[x] for x in range(1, 3 * K)]
        assert len(set(h)) == len(h) and set(range(1, K + 1)) <= set(h)
    # [0,1] と (0,1): C_n = {1/2 ± 1/(2·3^n)}
    f = lambda x: (x + 1) / 3
    C = {Fr(0), Fr(1)}
    for n in range(12):
        assert C == {Fr(1, 2) + s * Fr(1, 2 * 3 ** n) for s in (1, -1)}
        if n == 1:
            assert C == {Fr(1, 3), Fr(2, 3)}
        if n == 2:
            assert C == {Fr(4, 9), Fr(5, 9)}
        C = {f(x) for x in C}
        assert all(0 < x < 1 for x in C)
    # 反例: |X|=2, |Y|=1
    assert len({1, 2}) != len({1})


def check_ternary():
    """j(a)-j(b) >= 1/3^m（長さ L で切り、残りは上下から評価する）。"""
    L = 8
    seqs = list(product((0, 1), repeat=L))
    j = {a: sum(Fr(2 * a[k], 3 ** (k + 1)) for k in range(L)) for a in seqs}
    tail = Fr(1, 3 ** L)
    for a in seqs:
        for b in seqs:
            if a > b:
                m = next(k for k in range(L) if a[k] != b[k]) + 1
                assert j[a] - (j[b] + tail) >= Fr(1, 3 ** m)


def check_zorn_example():
    S = frozenset(range(4))
    P = [a for a in subsets(S) if a != S]
    maximal = {a for a in P if not any(a < b for b in P)}
    assert maximal == {S - {x} for x in S} and len(maximal) == 4


def check_a1():
    """f(x)=x^2。刻み 1/10 の格子の上で集合の等式を調べる。"""
    grid = [Fr(k, 10) for k in range(-60, 61)]
    I = lambda a, b: {x for x in grid if a <= x <= b}
    sq = lambda s: {x * x for x in s}
    A, A2 = I(-2, 1), I(-1, 3)
    pos = {x * x for x in grid}
    assert A & A2 == I(-1, 1)
    assert sq(A & A2) == {v for v in pos if v <= 1}
    assert sq(A) == {v for v in pos if v <= 4} and sq(A2) == {v for v in pos if v <= 9}
    assert sq(A) & sq(A2) == {v for v in pos if v <= 4}
    preB = {x for x in grid if 1 <= x * x <= 4}
    preBc = {x for x in grid if not 1 <= x * x <= 4}
    assert preB == I(-2, -1) | I(1, 2)
    assert preBc == {x for x in grid if x < -2 or -1 < x < 1 or x > 2}
    assert preB | preBc == set(grid) and not preB & preBc
    assert {x for x in grid if x * x in sq(I(0, 1))} == I(-1, 1)
    assert {x for x in grid if -1 <= x * x <= 4} == I(-2, 2)
    assert sq(I(-2, 2)) == {v for v in pos if v <= 4}  # f(f^{-1}([-1,4]))=[0,4]


def check_b2():
    zeta = lambda z: 2 * z if z > 0 else 1 - 2 * z
    assert sorted(zeta(z) for z in range(-50, 51)) == list(range(1, 102))
    def zk(t):
        v = zeta(t[0])
        for z in t[1:]:
            v = phi(v, zeta(z))
        return v
    seen = set()
    total = 0
    for n in (1, 2, 3):
        for c in product(range(-3, 4), repeat=n + 1):
            if c[-1] != 0:
                seen.add(phi(n, zk(c)))
                total += 1
    assert len(seen) == total
    # t^2-2 は [-2,-1] と [1,2] で1回ずつ符号を変える（sqrt2 は小さい順で2番目の実根）
    p = lambda t: t * t - 2
    assert p(-2) > 0 > p(-1) and p(1) < 0 < p(2)


def check_b3():
    L = 5
    out = set()
    for a in product((0, 1), repeat=L):
        for b in product((0, 1), repeat=L):
            c = tuple(v for ab in zip(a, b) for v in ab)
            assert c[0::2] == a and c[1::2] == b  # c_{2n-1}=a_n, c_{2n}=b_n
            out.add(c)
    assert len(out) == 2 ** (2 * L)


def check_c1():
    """有理数の並びの初めの N 項で G を作り、跳びと差の公式を厳密に確かめる。"""
    q, seen, s = [], set(), 2
    while len(q) < 60:
        for m in range(1, s):
            n = s - m
            for v in (Fr(m - 1, n), -Fr(m - 1, n)):
                if v not in seen:
                    seen.add(v)
                    q.append(v)
        s += 1
    N = 60
    q = q[:N]
    G = lambda x: sum(Fr(1, 2 ** (n + 1)) for n in range(N) if q[n] <= x)
    eps = min(abs(a - b) for a in q for b in q if a != b) / 2
    for m in range(N):
        assert G(q[m]) - G(q[m] - eps) == Fr(1, 2 ** (m + 1))
    pts = sorted(q) + [Fr(17, 13), Fr(-5, 17)]
    for x in pts:
        for y in pts:
            if x < y:
                d = sum(Fr(1, 2 ** (n + 1)) for n in range(N) if x < q[n] <= y)
                assert G(y) - G(x) == d >= 0
    # 無理数 sqrt2 での連続性: 近くでは番号の大きい項しか変わらない
    r2 = Fr(141421356237309504880168872420969807857, 10 ** 38)
    for M in (5, 20, 40):
        delta = min(abs(r2 - q[n]) for n in range(M))
        assert delta > 0
        for y in (r2 - delta * Fr(99, 100), r2 + delta * Fr(99, 100)):
            assert abs(G(y) - G(r2)) <= Fr(1, 2 ** M)
    assert sum(Fr(1, 2 ** n) for n in range(1, 61)) == 1 - Fr(1, 2 ** 60)


def check_c2():
    def codes(a):
        return [2 ** n + sum(a[k - 1] * 2 ** (n - k) for k in range(1, n + 1)) for n in range(1, len(a) + 1)]
    L = 8
    S = {a: codes(a) for a in product((0, 1), repeat=L)}
    for a, c in S.items():
        assert all(2 ** n <= v <= 2 ** (n + 1) - 1 for n, v in enumerate(c, 1))
    for a, b in combinations(S, 2):
        m = next(k for k in range(L) if a[k] != b[k]) + 1
        assert set(S[a]) & set(S[b]) == set(S[a][: m - 1])
    assert codes((1, 0, 1)) == [3, 6, 13] and codes((1, 0, 0)) == [3, 6, 12]
    # (4): 共通部分が r 個以下なら、初めの r+1 個の組は族の中で重ならない
    r = 1
    fam = [frozenset(s) for s in combinations(range(7), 3)]
    chosen = []
    for s in fam:
        if all(len(s & t) <= r for t in chosen):
            chosen.append(s)
    heads = [tuple(sorted(s)[: r + 1]) for s in chosen]
    assert len(chosen) == 7 and len(set(heads)) == len(heads)


CHECKS = [
    check_preimage_and_image, check_counterexamples_map, check_equivalence, check_pairing,
    check_cantor, check_cantor_bernstein, check_ternary, check_zorn_example,
    check_a1, check_b2, check_b3, check_c1, check_c2,
]

if __name__ == "__main__":
    for c in CHECKS:
        c()
        print("ok", c.__name__)
    print(f"{len(CHECKS)} checks passed")
