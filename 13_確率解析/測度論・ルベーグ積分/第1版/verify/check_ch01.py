"""第1章「集合族とπ-λ定理」の本文と解答に出る数値・有限の反例・恒等式を assert で確かめる。

使い方: python verify/check_ch01.py   （不一致があれば AssertionError で非0終了）

有限集合の部分集合をビット列（整数）で、集合族を frozenset で表す。
有限の場合しか扱えないので、可算無限の演算が関わる主張の証明の代わりにはならない。
"""
from fractions import Fraction as F
from itertools import combinations
import random


def s(*elems):
    """{1,2,...} の部分集合をビット列にする。"""
    return sum(1 << (e - 1) for e in elems)


def closure(fam, full, kind):
    """fam を含む最小の族。有限集合では可算回の演算は有限回に帰着する。"""
    cur = set(fam)
    if kind in ("sigma", "lambda"):
        cur |= {full, 0}
    while True:
        new = set()
        lst = list(cur)
        if kind in ("sigma", "lambda"):
            new |= {full ^ a for a in lst}
        for a, b in combinations(lst, 2):
            if kind == "sigma" or (kind == "lambda" and a & b == 0):
                new.add(a | b)
            if kind == "pi":
                new.add(a & b)
        if new <= cur:
            return frozenset(cur)
        cur |= new


def is_pi(fam):
    return len(fam) > 0 and all(a & b in fam for a in fam for b in fam)


def is_lambda(fam, full):
    return (full in fam and all(full ^ a in fam for a in fam)
            and all(a | b in fam for a in fam for b in fam if a & b == 0))


def is_sigma(fam, full):
    return (full in fam and all(full ^ a in fam for a in fam)
            and all(a | b in fam for a in fam for b in fam))


def meas(w, a):
    return sum((w[i] for i in range(len(w)) if a >> i & 1), F(0))


def powerset(n):
    return range(1 << n)


X4 = s(1, 2, 3, 4)
C = {s(1, 2), s(2, 3)}
MU = [F(1, 4)] * 4
NU = [F(1, 2), F(0), F(1, 2), F(0)]


def check_text():
    # 例: 分割の生成する族は 2^k 個（k=3、X={1,...,6}）
    parts = {s(1, 2), s(3), s(4, 5, 6)}
    assert len(closure(parts, s(*range(1, 7)), "sigma")) == 2 ** 3
    # 例: 4点集合の生成
    assert closure(C, X4, "sigma") == frozenset(powerset(4))
    # 反例: σ加法族の和集合
    x3 = s(1, 2, 3)
    f1, f2 = {0, s(1), s(2, 3), x3}, {0, s(2), s(1, 3), x3}
    assert is_sigma(f1, x3) and is_sigma(f2, x3) and not is_sigma(f1 | f2, x3)
    # 反例: 一意性。一致する集合は6個で、λ-系だがπ-系でない
    assert sum(MU) == sum(NU) == 1
    d = {a for a in powerset(4) if meas(MU, a) == meas(NU, a)}
    assert d == {0, s(1, 2), s(2, 3), s(3, 4), s(1, 4), X4}
    assert is_lambda(d, X4) and not is_pi(d) and C <= d
    assert meas(MU, s(2)) == F(1, 4) and meas(NU, s(2)) == 0
    # 図: 行と列の和
    for w in (MU, NU):
        assert all(meas(w, a) == F(1, 2) for a in (s(1, 2), s(4, 3), s(1, 4), s(2, 3)))
    # 例: {2} を加えると π-系で、λ-系の生成が全体になる
    p = {s(2), s(1, 2), s(2, 3)}
    assert all(a & b == (a if a == b else s(2)) for a in p for b in p)
    assert is_pi(p) and closure(p, X4, "lambda") == frozenset(powerset(4))
    assert closure(d | {s(2)}, X4, "lambda") == frozenset(powerset(4))
    # 例題: 重み (1/2-t, t, 1/2-t, t)
    for t in (F(0), F(1, 8), F(1, 4), F(1, 2)):
        w = [F(1, 2) - t, t, F(1, 2) - t, t]
        assert min(w) >= 0 and sum(w) == 1
        assert meas(w, s(1, 2)) == meas(w, s(2, 3)) == F(1, 2)
    assert [F(1, 2) - F(1, 8), F(1, 8)] == [F(3, 8), F(1, 8)]
    # 全体の値が違う反例
    assert meas([F(1), F(0)], s(1)) == meas([F(1), F(1)], s(1))
    assert meas([F(1), F(0)], s(2)) != meas([F(1), F(1)], s(2))
    # 単調族定理の反例: 重み (0,2) と (1,1)
    m, n = [F(0), F(2)], [F(1), F(1)]
    p2 = {s(1), s(1, 2)}
    assert is_pi(p2) and all(meas(m, a) <= meas(n, a) for a in p2)
    assert {a for a in powerset(2) if meas(m, a) <= meas(n, a)} == {0, s(1), s(1, 2)}


def check_table():
    # 表の下に挙げた × の例のうち、有限集合のもの。
    # 有限加法族の3つの × と、π-系の X・補集合・単調な極限の × は無限集合の例なので、ここでは調べない
    q = {0, s(1), s(2)}
    assert is_pi(q) and (s(1) | s(2)) not in q                       # π: 互いに素な和、和
    d = {0, s(1, 2), s(2, 3), s(3, 4), s(1, 4), X4}
    assert is_lambda(d, X4)
    assert (s(1, 2) | s(2, 3)) not in d and (s(1, 2) & s(2, 3)) not in d  # λ: 重なりのある和、共通部分
    # 単調族（有限集合ではどの族も単調族）: X、∅ の補集合、和は q、共通部分は {{1,2},{2,3}}
    x2 = s(1, 2)
    assert x2 not in q and (x2 ^ 0) not in q and (s(1) | s(2)) not in q
    assert (s(1, 2) & s(2, 3)) == s(2) and s(2) not in C


def check_theorem():
    # 3点集合の全256族で: 言い換え、補題、π-λ定理
    full = 7
    for code in range(1 << 8):
        fam = frozenset(a for a in range(8) if code >> a & 1)
        if full in fam:
            alt = (all(b & ~a in fam for a in fam for b in fam if a & b == a))
            assert is_lambda(fam, full) == alt   # 有限集合では増大列の条件は自動的に成り立つ
        if is_pi(fam) and is_lambda(fam, full):
            assert is_sigma(fam, full)
        if is_pi(fam):
            assert closure(fam, full, "lambda") == closure(fam, full, "sigma")
    # 5点集合の乱数で作った π-系
    rng = random.Random(1)
    full = 31
    for _ in range(300):
        gen = {rng.randrange(32) for _ in range(rng.randint(1, 4))}
        p = closure(gen, full, "pi")
        assert is_pi(p)
        assert closure(p, full, "lambda") == closure(p, full, "sigma")


def check_exercises():
    # A1
    x5 = s(1, 2, 3, 4, 5)
    sg = closure(C, x5, "sigma")
    assert len(sg) == 16 and s(4) not in sg and s(4, 5) in sg
    # A2(c)
    ev = {a for a in powerset(4) if bin(a).count("1") % 2 == 0}
    assert is_lambda(ev, X4) and not is_pi(ev)
    # A2(a), A4: 区間の共通部分
    pts = range(5)
    for a in pts:
        for b in range(a + 1, 5):
            for c in pts:
                for d in range(c + 1, 5):
                    grid = [F(k, 2) for k in range(-1, 11)]
                    lo, hi = max(a, c), min(b, d)
                    assert [x for x in grid if a < x <= b and c < x <= d] == [x for x in grid if lo < x <= hi]
                    assert [x for x in grid if a < x < b and c < x < d] == [x for x in grid if lo < x < hi]
    # B1(2): 有限集合の写像すべて（3点→3点）と生成系すべて
    for code in range(27):
        f = [code % 3, code // 3 % 3, code // 9]
        pre = lambda g: sum(1 << i for i in range(3) if g >> f[i] & 1)
        for a in range(8):
            for b in range(8):
                left = closure({pre(a), pre(b)}, 7, "sigma")
                assert left == {pre(g) for g in closure({a, b}, 7, "sigma")}
    # B2(1): 十分大きい {1,...,8} に切って n=1,...,4 で確かめる
    full = 255
    for n in range(1, 5):
        fn = closure({1 << i for i in range(n)}, full, "sigma")
        head, tail = (1 << n) - 1, full ^ ((1 << n) - 1)
        assert fn == {a for a in range(256) if a & ~head == 0 or tail & ~a == 0}
        assert len(fn) == 2 ** (n + 1)
    # B3(2): 対称な離散分布
    for w in ({0: F(1)}, {-1: F(1, 2), 1: F(1, 2)}, {-2: F(1, 8), -1: F(1, 4), 0: F(1, 4), 1: F(1, 4), 2: F(1, 8)}):
        assert sum(w.values()) == 1
        assert sum(v for k, v in w.items() if k <= 0) == (1 + w.get(0, F(0))) / 2
    # B4: 包含と、補集合の対称差（全体6点、N=2、B は3個の互いに素な集合）
    rng = random.Random(2)
    for _ in range(500):
        lab = [rng.randrange(4) for _ in range(6)]
        bs = [sum(1 << i for i in range(6) if lab[i] == k) for k in range(3)]
        a1, a2 = rng.randrange(64), rng.randrange(64)
        a, b = a1 | a2, bs[0] | bs[1] | bs[2]
        assert (a ^ b) & ~((a1 ^ bs[0]) | (a2 ^ bs[1]) | bs[2]) == 0
        assert (63 ^ a) ^ (63 ^ b) == a ^ b
    assert sum(F(1, 2 ** (n + 1)) for n in range(1, 40)) < F(1, 2)
    # B5(3): 周辺は同じで同時分布が違う
    mu = {(i, j): F(1, 4) for i in (0, 1) for j in (0, 1)}
    nu = {(0, 1): F(1, 2), (1, 0): F(1, 2)}
    for a in (-1, 0, F(1, 2), 1, 2):
        for k in (0, 1):
            assert sum(v for p, v in mu.items() if p[k] <= a) == sum(v for p, v in nu.items() if p[k] <= a)
    assert mu[(0, 0)] != nu.get((0, 0), 0)
    # C1: 正方形が円板に入る（h=δ/2 のとき h^2+h^2 = δ^2/2 < δ^2）
    assert 2 * F(1, 2) ** 2 == F(1, 2)
    # C2: 有限の σ加法族の元の個数は 2^(最小の元の個数)
    for _ in range(100):
        fam = closure({rng.randrange(32) for _ in range(3)}, 31, "sigma")
        atoms = set()
        for x in range(5):
            a = 31
            for g in fam:
                if g >> x & 1:
                    a &= g
            atoms.add(a)
        assert all(p == q or p & q == 0 for p in atoms for q in atoms) and len(fam) == 2 ** len(atoms)
    # C3(3)
    b = s(1, 3)
    for a in (s(1, 2), s(2, 3)):
        assert meas(MU, a & b) == meas(MU, a) * meas(MU, b) == F(1, 4)
    assert meas(MU, s(2) & b) == 0 and meas(MU, s(2)) * meas(MU, b) == F(1, 8)
    # C3(1): 4点（2点×2点、重み 1/3,2/3 と 1/4,3/4）で π-系から σ加法族へ広がる
    w = [F(1, 3) * F(1, 4), F(1, 3) * F(3, 4), F(2, 3) * F(1, 4), F(2, 3) * F(3, 4)]
    s1, s2 = closure({s(1, 2)}, X4, "sigma"), closure({s(1, 3)}, X4, "sigma")
    assert all(meas(w, a & c) == meas(w, a) * meas(w, c) for a in s1 for c in s2)


if __name__ == "__main__":
    for fn in (check_text, check_table, check_theorem, check_exercises):
        fn()
        print(f"ok: {fn.__name__}")
    print("第1章の検算: すべて一致")
