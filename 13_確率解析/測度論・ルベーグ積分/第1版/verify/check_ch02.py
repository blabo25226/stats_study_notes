"""第2章「測度の構成と拡張」の本文と解答に出る数値・有限の反例・恒等式を assert で確かめる。

使い方: python verify/check_ch02.py   （不一致があれば AssertionError で非0終了）

有限集合の部分集合をビット列（整数）で、集合族を frozenset で、集合関数を辞書で表す。乱数は使わない。
有限の場合しか扱えないので、可算無限の演算が関わる主張（σ加法性、連続性、一意性）の証明の代わりにはならない。
"""
from fractions import Fraction as F
from itertools import combinations, product
from math import exp, floor

INF = float("inf")


def s(*elems):
    return sum(1 << (e - 1) for e in elems)


def size(a):
    return bin(a).count("1")


def sigma(fam, full):
    cur = set(fam) | {0, full}
    while True:
        new = {full ^ a for a in cur} | {a | b for a in cur for b in cur}
        if new <= cur:
            return frozenset(cur)
        cur |= new


def disjoint_unions(fam):
    """fam の元の有限個の互いに素な和 -> 値の候補を集めるための分割の一覧"""
    items = [a for a in fam if a]
    out = {0: [()]}
    for r in range(1, len(items) + 1):
        for c in combinations(items, r):
            u, ok = 0, True
            for a in c:
                if u & a:
                    ok = False
                    break
                u |= a
            if ok:
                out.setdefault(u, []).append(c)
    return out


def is_semiring(fam):
    parts = disjoint_unions(fam)
    return (0 in fam and all(a & b in fam for a in fam for b in fam)
            and all(a & ~b in parts for a in fam for b in fam))


def is_premeasure(mu0):
    """有限集合では、空でない互いに素な元は有限個なので、有限個の和だけを調べればよい。"""
    parts = disjoint_unions(mu0)
    return mu0[0] == 0 and all(mu0[a] == sum(mu0[b] for b in c) for a in mu0 for c in parts[a])


def cover_outer(rho, full):
    """式(被覆)の外測度。有限集合では有限個の被覆だけを調べればよい。"""
    items = [a for a in rho if a]
    best = {e: INF for e in range(full + 1)}
    best[0] = 0
    for r in range(1, len(items) + 1):
        for c in combinations(items, r):
            u, tot = 0, 0
            for a in c:
                u |= a
                tot += rho[a]
            for e in range(full + 1):
                if e & ~u == 0 and tot < best[e]:
                    best[e] = tot
    return best


def is_outer(m, full):
    """有限集合では、(外3)は2個の場合から帰納法で出る。"""
    rng = range(full + 1)
    return (m[0] == 0 and all(m[a] <= m[b] for a in rng for b in rng if a & ~b == 0)
            and all(m[a | b] <= m[a] + m[b] for a in rng for b in rng))


def measurable(m, full):
    rng = range(full + 1)
    return frozenset(a for a in rng if all(m[e] == m[e & a] + m[e & ~a] for e in rng))


def check_measure_on(m, fam, full):
    assert sigma(fam, full) == frozenset(fam)
    assert m[0] == 0
    assert all(m[a | b] == m[a] + m[b] for a in fam for b in fam if a & b == 0)


def intervals(n):
    """{1,...,n} の区間 (i,j] = {i+1,...,j}（端点 0<=i<=j<=n）"""
    return {s(*range(i + 1, j + 1)) for i in range(n + 1) for j in range(i, n + 1)}


def check_semiring():
    # 式(区間の差): c<=d のとき (a,b]\(c,d] = (a,min(b,c)] ⊔ (max(a,d),b]
    grid = [F(k, 2) for k in range(-1, 12)]
    iv = lambda p, q: {x for x in grid if p < x <= q}
    for a, b, c, d in product(range(6), repeat=4):
        if a <= b and c <= d:
            u, v = iv(a, min(b, c)), iv(max(a, d), b)
            assert iv(a, b) - iv(c, d) == u | v and not u & v
            assert iv(a, b) & iv(c, d) == iv(max(a, c), min(b, d))
    assert is_semiring(intervals(5))
    # 長方形（演習 A2(a)）: 3×3 の格子。差の公式と、4個以下に分かれること
    I = [(i, j) for i in range(4) for j in range(i, 4)]
    cells = lambda x, y: {(p, q) for p in range(x[0], x[1]) for q in range(y[0], y[1])}
    def minus(x, y):   # 区間の差を2つの区間で
        return [(x[0], max(x[0], min(x[1], y[0]))), (min(x[1], max(x[0], y[1])), x[1])]
    for x, y, u, v in product(I, repeat=4):
        inter = (max(x[0], u[0]), min(x[1], u[1]))
        inter = inter if inter[0] <= inter[1] else (0, 0)
        pieces = [cells(p, y) for p in minus(x, u)] + [cells(inter, q) for q in minus(y, v)]
        got = set().union(*pieces)
        assert got == cells(x, y) - cells(u, v) and sum(map(len, pieces)) == len(got)
    # 演習 A2(b)(c)
    initial = {0} | {s(*range(1, n + 1)) for n in range(1, 6)}
    assert not is_semiring(initial) and all(a & b in initial for a in initial for b in initial)
    assert is_semiring({0} | {s(n) for n in range(1, 6)})


def check_ring():
    # R への延長: 値が分け方によらず、∩・差・∪で閉じ、有限加法的で単調・劣加法的
    n = 5
    w = [F(1), F(2), F(0), F(1, 3), F(5)]
    val = lambda a: sum(w[i] for i in range(n) if a >> i & 1)
    S = intervals(n)
    parts = disjoint_unions(S)
    mu1 = {}
    for u, cs in parts.items():
        vals = {sum(val(a) for a in c) for c in cs}
        assert len(vals) == 1
        mu1[u] = vals.pop()
    R = set(parts)
    assert all({a & b, a & ~b, a | b} <= R for a in R for b in R)
    assert all(mu1[a | b] <= mu1[a] + mu1[b] for a in R for b in R)
    # 最小の有限加法族 {E : E∈R または E^c∈R}: X∈R でない半環の例で
    S2, full = {0, s(1), s(2)}, s(1, 2, 3, 4)
    R2 = set(disjoint_unions(S2))
    alg = {e for e in range(full + 1) if e in R2 or full ^ e in R2}
    assert full not in R2 and frozenset(alg) == sigma(S2, full)


def check_caratheodory():
    # 被覆で作った外測度が加法的でない例
    m = cover_outer({0: 0, 3: 1}, 3)
    assert [m[1], m[2], m[3]] == [1, 1, 1]
    # 反例: 個数 0,1,2,3 に 0,1,1,2
    f = [0, 1, 1, 2]
    m = {a: f[size(a)] for a in range(8)}
    assert is_outer(m, 7) and all(m[a] + m[7 ^ a] == m[7] for a in range(8))
    assert measurable(m, 7) == {0, 7} and m[s(1)] + m[s(2)] == 2 != m[s(1, 2)]
    # カラテオドリの定理: 値が {0,1,2,3} の3点集合上の外測度すべて
    count = 0
    for v in product(range(4), repeat=7):
        m = dict(zip(range(8), (0,) + v))
        if not is_outer(m, 7):
            continue
        count += 1
        fam = measurable(m, 7)
        check_measure_on(m, fam, 7)
        assert all(b in fam for a in range(8) if m[a] == 0 for b in range(8) if b & ~a == 0)
        # 演習 A3
        for z in (a for a in range(8) if m[a] == 0):
            assert all(m[e | z] == m[e] == m[e & ~z] for e in range(8))
    assert count > 100
    print(f"   3点集合上の外測度 {count} 個で定理を確認")


def check_extension():
    # 例題
    mu0 = {0: 0, s(1): 1, s(2, 3): 2}
    assert is_semiring(mu0) and is_premeasure(mu0)
    m = cover_outer(mu0, 7)
    assert (m[s(1)], m[s(2)], m[s(3)], m[s(2, 3)]) == (1, 2, 2, 2)
    assert (m[s(1, 2)], m[s(1, 3)], m[7]) == (3, 3, 3)
    assert measurable(m, 7) == sigma(mu0, 7) == {0, s(1), s(2, 3), 7}
    for k in range(9):
        t = F(k, 4)
        w = [1, t, 2 - t]
        assert min(w) >= 0 and w[0] == mu0[s(1)] and w[1] + w[2] == mu0[s(2, 3)]
    # 反例 (半3)を外す
    bad = {0: 0, s(1): 2, 7: 1}
    assert is_premeasure(bad) and not is_semiring(bad) and all(a & b in bad for a in bad for b in bad)
    assert bad[s(1)] > bad[7]
    # 拡張定理: 4点集合の区間の半環と、2通りの分割の半環で、重みをいろいろに変える
    full = 15
    cases = [intervals(4), {0, s(1), s(2), s(3, 4), s(1, 2), full}, {0, s(1, 2), s(3), s(4)}]
    for S in cases:
        assert is_semiring(S)
        for w in product((0, 1, 2), repeat=4):
            mu0 = {a: sum(w[i] for i in range(4) if a >> i & 1) for a in S}
            assert is_premeasure(mu0)
            m = cover_outer(mu0, full)
            fam = measurable(m, full)
            assert is_outer(m, full) and all(m[a] == mu0[a] for a in S)
            sg = sigma(S, full)
            assert sg <= fam
            check_measure_on(m, fam, full)
            # 演習 C2: 可測集合の全体は完備化に一致し、値も一致する
            nulls = {e for e in range(full + 1) if any(e & ~z == 0 and m[z] == 0 for z in sg)}
            comp = {}
            for a in sg:
                for e in nulls:
                    assert comp.setdefault(a | e, m[a]) == m[a]
            assert set(comp) == set(fam) and all(m[a] == comp[a] for a in comp)
            # 演習 C2(1): 同じ値の可測な外包
            assert all(any(e & ~b == 0 and m[b] == m[e] for b in sg) for e in range(full + 1))
            # 演習 C3: 有限加法族（ここでは σ(S)）の前測度なら X だけで判定できる
            m2 = cover_outer({a: m[a] for a in sg}, full) if len(sg) <= 8 else m
            f2 = measurable(m2, full)
            for a in range(full + 1):
                assert (a in f2) == (m2[a] + m2[full ^ a] == m2[full])
                inner = max(m2[f] for f in sg if f & ~a == 0)
                assert inner == m2[full] - m2[full ^ a]


def check_completion():
    # 完備化の例と演習 A4
    def completion(w, gens, full):
        n = full.bit_length()
        val = lambda a: sum(w[i] for i in range(n) if a >> i & 1)
        sg = sigma(gens, full)
        nulls = {e for e in range(full + 1) if any(e & ~z == 0 and val(z) == 0 for z in sg)}
        return sg, {a | e for a in sg for e in nulls}
    sg, c = completion([1, 0, 0], {s(1)}, 7)
    assert len(sg) == 4 and len(c) == 8
    sg, c = completion([1, 1, 1], {s(1)}, 7)
    assert c == set(sg)
    sg, c = completion([F(1, 2), F(1, 2), 0, 0], {s(1), s(2)}, 15)
    assert len(sg) == 8 and len(c) == 16
    # {3,4} の値 1/2 は、F の外での配分によらない。ここでは 1/4 ずつにして計算する
    sg, c = completion([F(1, 2), 0, F(1, 4), F(1, 4)], {s(1), s(2)}, 15)
    assert len(c) == 8
    # 補集合の分解 (A∪N)^c = (A∪Z)^c ⊔ (Z\(A∪N))、N⊂Z
    for a, z in product(range(16), repeat=2):
        for e in (e for e in range(16) if e & ~z == 0):
            x, y = 15 & ~(a | z), z & ~(a | e)
            assert 15 & ~(a | e) == x | y and x & y == 0


def check_intervals():
    # 2.2節: R=(0,2]⊔(3,4] の長さは、2通りの分け方のどちらでも 3
    length = lambda c: sum(b - a for a, b in c)
    grid = [F(k, 4) for k in range(-4, 25)]
    pts = lambda c: [x for x in grid for a, b in c if a < x <= b]   # 重なりがあれば重複して並ぶ
    p1, p2 = [(0, 2), (3, 4)], [(0, 1), (1, 2), (3, 4)]
    assert length(p1) == length(p2) == 3 and sorted(pts(p1)) == sorted(pts(p2)) == sorted(set(pts(p1)))
    # 2.3節: 有限個の区間で (0,1] を覆うと長さの和は 1 以上。端点が k/4（-1<=k<=5）の区間3個以下の組すべて
    q = [F(k, 4) for k in range(-1, 6)]
    ivs = [(a, b) for a in q for b in q if a < b]
    cells = [F(2 * k + 1, 8) for k in range(4)]   # (k/4,(k+1)/4] の代表点
    covers = 0
    for r in (1, 2, 3):
        for c in combinations(ivs, r):
            if all(any(a < x <= b for a, b in c) for x in cells):
                covers += 1
                assert length(c) >= 1
    assert covers > 0
    # 例（整数を数える前測度）: 区間に入る整数を1つずつ数える
    count = lambda a, b: sum(1 for k in range(-60, 61) if a < k <= b)
    for n in range(1, 50):
        assert count(-n, n) == 2 * n
    for k, m in product(range(-5, 6), range(1, 50)):
        assert count(k, k + 1 - F(1, m + 1)) == 0 and count(k - F(1, 2), k) == 1
    # 数え方が floor(b)-floor(a) に一致し、つなぎ合わせで足し算になること
    for a, b, c in product([F(k, 3) for k in range(-7, 8)], repeat=3):
        if a <= b <= c:
            assert count(a, b) == floor(b) - floor(a) and count(a, c) == count(a, b) + count(b, c)


def check_usage_box():
    # 拡張定理の使い方: 有限加法族で値が有限でも、有限個の加法性がないと、空集合へ減る列の条件だけでは前測度にならない
    mu0 = {0: 0, s(1): 1, s(2): 1, s(1, 2): 1}
    assert sigma(mu0, 3) == frozenset(mu0) and not is_premeasure(mu0)
    # 有限集合では、空集合へ減る列は途中から空集合なので、mu0(空集合)=0 だけで値は 0 に収束する
    # 一意性の定理で π-系だけを外す: {{1,2},{2,3},X} の上で一致するが等しくない2つの測度
    val = lambda w, a: sum(w[i] for i in range(4) if a >> i & 1)
    mu, nu = [F(1, 4)] * 4, [F(1, 2), 0, F(1, 2), 0]
    C = {s(1, 2), s(2, 3), 15}
    assert all(val(mu, a) == val(nu, a) for a in C) and s(2) not in C
    assert sigma(C, 15) == frozenset(range(16)) and val(mu, s(2)) != val(nu, s(2))


def check_exercises():
    # A1(3): 問題の F から、0 での値と左極限を計算する
    Fd = lambda a: 0.0 if a < 0 else 1 - exp(-a) / 2
    left = {Fd(-1 / n) for n in range(1, 1000)}
    assert left == {0.0} and Fd(0) - left.pop() == 0.5
    # 反例: ρ（補有限なら1）の有限加法性。{1,...,6} までの部分と「残り全体」の有無で表す
    elems = [(a, t) for a in range(64) for t in (0, 1)]
    for (a, t), (b, u) in product(elems, repeat=2):
        if a & b == 0 and not (t and u):
            assert max(t, u) == t + u
    # B2(1): R_N の分解の等式、C1(1): ρ の値が n によらないこと
    for n in (1, 2, 3):
        words = list(product((0, 1), repeat=n))
        for code in range(1 << len(words)):
            E = {words[i] for i in range(len(words)) if code >> i & 1}
            E2 = {w for w in product((0, 1), repeat=n + 1) if w[:n] in E}
            assert F(len(E), 2 ** n) == F(len(E2), 2 ** (n + 1))
    # C1(4): n番目より後がすべて0の列は 2^n 個
    assert all(len([w for w in product((0, 1), repeat=8) if not any(w[n:])]) == 2 ** n for n in range(9))
    # C2(2): A = (B\Z)∪(A∩Z)（A⊂B、B\A⊂Z）、C3(1): 値の計算
    for a, b, z in product(range(16), repeat=3):
        if a & ~b == 0 and (b & ~a) & ~z == 0:
            assert a == (b & ~z) | (a & z)
    w = [F(1, 2), F(1, 3), F(1, 5), F(2)]
    val = lambda a: sum(w[i] for i in range(4) if a >> i & 1)
    for b, c in product(range(16), repeat=2):
        if b | c == 15:
            assert val(b & c) == val(b) + val(c) - val(15)


if __name__ == "__main__":
    for fn in (check_semiring, check_ring, check_caratheodory, check_extension, check_completion,
               check_intervals, check_usage_box, check_exercises):
        fn()
        print(f"ok: {fn.__name__}")
    print("第2章の検算: すべて一致")
