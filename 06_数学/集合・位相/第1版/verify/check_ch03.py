"""第3章「位相空間」の検算。

有限集合の上の位相は総当たりで、無限の空間の例は有限個の点・番号で assert する。
無限集合についての主張は証明の対象で、ここでは有限の範囲で合うことだけを見る。乱数は使わない。
使い方: python verify/check_ch03.py （不一致があれば非0で終わる）
"""
from fractions import Fraction as Fr
from itertools import combinations, product
from math import sqrt
from pathlib import Path
import re

ANS = (Path(__file__).resolve().parent.parent / "parts" / "ch03_ans.tex").read_text(encoding="utf-8")


# ---------- 有限位相（集合はビットで表す） ----------
def is_topology(fam, full):
    return 0 in fam and full in fam and all((a | b) in fam and (a & b) in fam for a in fam for b in fam)


def topologies(n):
    full = (1 << n) - 1
    mid = range(1, full)
    out = []
    for bits in range(1 << len(mid)):
        fam = {0, full} | {m for i, m in enumerate(mid) if bits >> i & 1}
        if is_topology(fam, full):
            out.append(frozenset(fam))
    return out


def closure(top, a, n):
    return sum(1 << x for x in range(n) if all(u & a for u in top if u >> x & 1))


def interior(top, a):
    r = 0
    for u in top:
        if u & ~a == 0:
            r |= u
    return r


def hausdorff(top, n):
    return all(any(u >> x & 1 and v >> y & 1 and u & v == 0 for u in top for v in top)
               for x, y in combinations(range(n), 2))


def generated(base):
    """base の元の和集合の全体（0個の和を含む）"""
    fam = {0}
    for b in base:
        fam |= {f | b for f in fam}
    return frozenset(fam)


def preimage(f, v):
    return sum(1 << x for x in range(len(f)) if v >> f[x] & 1)


def continuous(f, tx, ty):
    return all(preimage(f, v) in tx for v in ty)


def limits_const(top, p, n):
    """すべての項が p の点列の極限"""
    return {x for x in range(n) if all(u >> p & 1 for u in top if u >> x & 1)}


TOPS = {n: topologies(n) for n in (1, 2, 3)}


def check_counts():
    assert [len(TOPS[n]) for n in (1, 2, 3)] == [1, 4, 29]  # 既知の個数
    assert not is_topology({0, 1, 2, 7}, 7)  # 定義3.1の後：和集合 {1,2} が抜けている


def check_closure():
    for n in (1, 2, 3):
        full = (1 << n) - 1
        for t in TOPS[n]:
            closed = {full ^ u for u in t}
            for a in range(full + 1):
                c = closure(t, a, n)
                assert c in closed and a & ~c == 0
                assert all(c & ~f == 0 for f in closed if a & ~f == 0)
                assert full ^ c == interior(t, full ^ a)
                assert (a in t) == (interior(t, a) == a)


def check_base():
    """開基になる条件：(H1)(H2) と、和集合の全体が位相になることは同値（3点の全集合族）"""
    n, full = 3, 7
    only_h1 = only_h2 = 0
    for bits in range(1 << 8):
        base = [m for m in range(8) if bits >> m & 1]
        h1 = all(any(b >> x & 1 for b in base) for x in range(n))
        h2 = all(any(b3 >> x & 1 and b3 & ~(b1 & b2) == 0 for b3 in base)
                 for b1 in base for b2 in base for x in range(n) if (b1 & b2) >> x & 1)
        assert (h1 and h2) == is_topology(generated(base), full)
        only_h1 += h1 and not h2
        only_h2 += h2 and not h1
    assert only_h1 > 0 and only_h2 > 0
    # 本文の2つの反例（点 1,2,3 をビット 0,1,2 で表す）
    assert generated([0b01]) == {0, 0b01}                      # {{1}}：(H1) だけが破れる
    fam = generated([0b011, 0b110])                            # {{1,2},{2,3}}：(H2) だけが破れる
    assert fam == {0, 0b011, 0b110, 0b111} and 0b010 not in fam


def check_continuity():
    """連続性の判定：点ごとの定義、開集合の逆像、準開基の逆像、閉集合の逆像"""
    n = 3
    for tx in TOPS[3]:
        for ty in TOPS[2]:
            closed_x, closed_y = {7 ^ u for u in tx}, {3 ^ v for v in ty}
            sub = [v for v in ty if v not in (0, 3)]           # 有限個の共通部分は 0b11 と合わせて開基になる
            for f in product(range(2), repeat=n):
                pointwise = all(any(u >> x & 1 and u & ~preimage(f, v) == 0 for u in tx)
                                for x in range(n) for v in ty if v >> f[x] & 1)
                c = continuous(f, tx, ty)
                assert pointwise == c == all(preimage(f, v) in tx for v in sub)
                assert c == all(preimage(f, v) in closed_x for v in closed_y)


def check_hausdorff_finite():
    """有限空間（第1可算）では、点列の極限が一意 <=> ハウスドルフ <=> 離散"""
    for n in (1, 2, 3):
        for t in TOPS[n]:
            uniq = all(len(limits_const(t, p, n)) == 1 for p in range(n))
            assert uniq == hausdorff(t, n) == (len(t) == 1 << n)
    ind = frozenset({0, 3})
    assert limits_const(ind, 0, 2) == {0, 1}                   # 密着位相


def initial(maps, tops, n):
    full = (1 << n) - 1
    base = {full}
    for f, t in zip(maps, tops):
        base |= {b & preimage(f, v) for b in base for v in t} | {preimage(f, v) for v in t}
    changed = True
    while changed:                                             # 有限個の共通部分で閉じる
        new = {a & b for a in base for b in base} - base
        base |= new
        changed = bool(new)
    return generated(sorted(base))


def check_initial():
    """始位相：最も粗いこと、普遍性、定数列の収束、(S) とハウスドルフ性（演習B1）"""
    n = 3
    maps2 = list(product(range(2), repeat=n))
    for t1, t2 in product(TOPS[2], repeat=2):
        for f1, f2 in product(maps2, repeat=2):
            t = initial((f1, f2), (t1, t2), n)
            assert is_topology(t, 7)
            good = [s for s in TOPS[3] if continuous(f1, s, t1) and continuous(f2, s, t2)]
            assert t in good and all(t <= s for s in good)
            for tz in TOPS[2]:
                for g in product(range(n), repeat=2):
                    comp = [tuple(f[g[z]] for z in range(2)) for f in (f1, f2)]
                    assert continuous(g, tz, t) == (continuous(comp[0], tz, t1) and continuous(comp[1], tz, t2))
            for p in range(n):
                lim = limits_const(t, p, n)
                assert lim == {x for x in range(n) if f1[x] in limits_const(t1, f1[p], 2)
                               and f2[x] in limits_const(t2, f2[p], 2)}
            if hausdorff(t1, 2) and hausdorff(t2, 2):
                sep = all((f1[x], f2[x]) != (f1[y], f2[y]) for x, y in combinations(range(n), 2))
                assert sep == hausdorff(t, n)


def check_quotient():
    """商位相：位相になること、最も細かいこと、普遍性。3点を2点・1点へつぶす"""
    for tx in TOPS[3]:
        for pi, m in (((0, 0, 1), 2), ((0, 1, 0), 2), ((0, 1, 1), 2), ((0, 0, 0), 1)):
            q = frozenset(u for u in range(1 << m) if preimage(pi, u) in tx)
            assert is_topology(q, (1 << m) - 1)
            assert all(s <= q for s in TOPS[m] if continuous(pi, tx, s))
            for ty in TOPS[2]:
                for h in product(range(2), repeat=m):
                    assert continuous(h, q, ty) == continuous(tuple(h[p] for p in pi), tx, ty)


def check_diagonal():
    """演習B3(1)：ハウスドルフ <=> 対角線が閉集合。(3) の例の有限版"""
    for n in (2, 3):
        for t in TOPS[n]:
            box = [frozenset(product([x for x in range(n) if u >> x & 1], [y for y in range(n) if v >> y & 1]))
                   for u in t for v in t]
            comp = {(x, y) for x in range(n) for y in range(n) if x != y}
            open_comp = all(any(p in b and b <= comp for b in box) for p in comp)
            assert open_comp == hausdorff(t, n)


def check_a1():
    t = {0, 0b001, 0b011, 0b101, 0b111}
    assert is_topology(t, 7)
    assert {7 ^ u for u in t} == {0b111, 0b110, 0b100, 0b010, 0}
    assert (closure(t, 0b001, 3), closure(t, 0b010, 3), closure(t, 0b110, 3)) == (0b111, 0b010, 0b110)
    assert not hausdorff(t, 3)
    assert limits_const(t, 0, 3) == {0, 1, 2} and limits_const(t, 1, 3) == {1}


def check_a2():
    g = [Fr(k, 2) for k in range(-3, 4)]
    iv = [(a, b) for a in g for b in g if a < b]
    for (a1, b1), (a2, b2) in product(iv, repeat=2):
        a, b = max(a1, a2), min(b1, b2)
        for x in [Fr(k, 4) for k in range(-7, 8)]:
            assert (a1 <= x < b1 and a2 <= x < b2) == (a <= x < b)
    assert all(not (0 <= Fr(-1, n) < 1) for n in range(1, 100))
    assert all(Fr(1, n) < Fr(1, 10) for n in range(11, 100))


def check_box_and_coordinates():
    # 対角写像 g(t)=(t,t,...) の逆像：|t|<1/n がすべての n で成り立つのは t=0 だけ（有限個の t で確認）
    for t in (Fr(1, 7), Fr(-1, 50), Fr(3, 1000)):
        assert not all(abs(t) < Fr(1, n) for n in range(1, 1001))
    # x^(n)=(1/n,1/n,...) の第 n 成分は (-1/n,1/n) に入らない
    assert all(not (abs(Fr(1, n)) < Fr(1, n)) for n in range(1, 50))
    # 演習A3：k を固定すると n>k で e_n, n e_n の第 k 成分は 0、e_1+...+e_n は n>=k で 1
    e = lambda n, k: int(n == k)
    for k in range(1, 20):
        assert all(e(n, k) == 0 and n * e(n, k) == 0 for n in range(k + 1, 60))
        assert all(sum(e(j, k) for j in range(1, n + 1)) == 1 for n in range(k, 60))
    # 図3.1(a)：破線の関数の値が3つの窓に入る
    from math import sin, radians
    for t, g in ((0.2, 1.65), (0.5, 1.45), (0.8, 0.6)):
        assert abs(g - (1.1 + 0.45 * sin(radians(300 * t)))) < 0.28


def check_b2():
    vals = [Fr(k, 4) for k in range(0, 9)]
    m = lambda s: min(Fr(1), s)
    assert all(m(s + t) <= m(s) + m(t) for s in vals for t in vals)
    # 近傍 V が ρ の球に入る見積り：最悪の場合の和 < r
    for r in (Fr(1), Fr(1, 3), Fr(1, 10)):
        N = next(k for k in range(1, 60) if Fr(1, 2 ** k) < r / 2)
        assert sum(Fr(1, 2 ** n) for n in range(1, N + 1)) * r / 2 + Fr(1, 2 ** N) < r


# ---------- 演習C1：Q[√2] の正確な計算 ----------
def sgn(a, b):
    """a+b√2 の符号（a, b は有理数）"""
    if a >= 0 and b >= 0:
        return int(a > 0 or b > 0)
    if a <= 0 and b <= 0:
        return -1
    big = a * a - 2 * b * b
    return (1 if big > 0 else -1) if a > 0 else (1 if big < 0 else -1)


def absdiff_cmp(p, q, eps):
    """|p-q| と eps の比較（p, q は (a,b)=a+b√2、eps は有理数）。-1, 0, 1"""
    a, b = p[0] - q[0], p[1] - q[1]
    if sgn(a, b) < 0:
        a, b = -a, -b
    return sgn(a - eps, b)


def P(z):
    return [(z[0], z[1]), (z[0], -z[1])]


def in_N(w, z, eps):
    return w == z or (w[1] == 0 and any(absdiff_cmp((w[0], Fr(0)), p, eps) < 0 for p in P(z)))


def clos(w, z, e):
    """演習C1(3) の右辺：ある符号の組で |p_s(w)-p_t(z)| <= e"""
    return any(absdiff_cmp(p, q, e) <= 0 for p in P(w) for q in P(z))


def common_point(w, d, z, e):
    """N_d(w) と N_e(z) の共通の点を、近傍の定義だけを使って探す。なければ None（(3) の式は使わない）"""
    for v in (w, z):
        if in_N(v, w, d) and in_N(v, z, e):
            return v
    for p in P(w):
        for q in P(z):
            lo = max((p[0] - d, p[1]), (q[0] - e, q[1]), key=lambda t: float(t[0]) + float(t[1]) * sqrt(2))
            hi = min((p[0] + d, p[1]), (q[0] + e, q[1]), key=lambda t: float(t[0]) + float(t[1]) * sqrt(2))
            if sgn(hi[0] - lo[0], hi[1] - lo[1]) > 0:          # 2つの開区間が交わる：中の有理点をとる
                mid = float(lo[0] + hi[0]) / 2 + float(lo[1] + hi[1]) * sqrt(2) / 2
                r = (Fr(mid).limit_denominator(10 ** 9), Fr(0))
                assert in_N(r, w, d) and in_N(r, z, e)         # 実際に両方に属することを正確な計算で見る
                return r
    return None


def check_c1_closure():
    """演習C1(3)：閉包の式を、近傍 N_δ(w) が N_ε(z) と交わるかどうかと比べる"""
    pts = [(Fr(a, 2), Fr(b, 2)) for a in range(-2, 3) for b in range(0, 3)]
    n_in = n_out = n_edge = 0
    for z in pts:
        for eps in (Fr(1, 2), Fr(1, 5)):
            # 距離がちょうど ε になる点（境界）も入れる
            edge = [(z[0] + s * eps, z[1]) for s in (1, -1)]
            for w in pts + edge:
                hit = [common_point(w, Fr(1, 10 ** k), z, eps) is not None for k in range(1, 7)]
                assert all(hit) == clos(w, z, eps)
                n_in += all(hit)
                n_out += not all(hit)
                n_edge += w in edge and not in_N(w, z, eps)
    assert n_in > 0 and n_out > 0 and n_edge > 0


def check_c1():
    pts = [(Fr(a, 2), Fr(b, 2)) for a in range(-3, 4) for b in range(0, 4)]
    axis = [(Fr(k, 12), Fr(0)) for k in range(-90, 91)]
    for z, y in combinations(pts, 2):
        assert all((p[0] - q[0], p[1] - q[1]) != (0, 0) for p in P(z) for q in P(y))
        # 4つの差の最小値の半分以下の有理数 eps では、近傍が交わらない
        eps = Fr(1)
        while any(absdiff_cmp(p, q, 2 * eps) < 0 for p in P(z) for q in P(y)):
            eps /= 2
        assert not in_N(z, y, eps) and not in_N(y, z, eps)
        assert not any(in_N(w, z, eps) and in_N(w, y, eps) for w in axis)
    # (3) の式（check_c1_closure で確かめる）を使い、(4) の作り方による w が2つの閉包に入ることを見る
    for z, y in combinations(pts, 2):
        for eps, eps2 in ((Fr(1, 5), Fr(1, 7)), (Fr(1, 50), Fr(1, 3))):
            eta = min(eps, eps2)
            al, be = P(z)[0], P(y)[0]
            if sgn(al[0] - be[0], al[1] - be[1]) < 0:
                al, be = be, al
            u0 = float(al[0] + be[0]) / 2 + float(al[1] + be[1]) * sqrt(2) / 2
            v0 = (float(al[0] - be[0]) + float(al[1] - be[1]) * sqrt(2)) / (2 * sqrt(2))
            u = Fr(u0).limit_denominator(1000)
            v = max(Fr(0), Fr(v0).limit_denominator(1000))
            assert abs(float(u) - u0) < float(eta) / 3 and abs(float(v) - v0) < float(eta) / 3
            w = (u, v)
            assert clos(w, z, eps) and clos(w, y, eps2)
    assert (1 + sqrt(2)) / 3 < 1
    # 検算の行：z=(0,1), z'=(0,0) の差はすべて √2
    assert {abs(p[1] - q[1]) for p in P((Fr(0), Fr(1))) for q in P((Fr(0), Fr(0)))} == {1}
    # 図3.2：z=(2,1.2)、z'=(6.6,0.8) から当たる点と w を計算し、原稿の座標と比べる
    r2 = sqrt(2)
    zm, zp, ym, yp = 2 - 1.2 * r2, 2 + 1.2 * r2, 6.6 - 0.8 * r2, 6.6 + 0.8 * r2
    wa, wb = (yp + zp) / 2, (yp - zp) / (2 * r2)
    for line in (f"({zm:.3f},0)--(2,1.2)--({zp:.3f},0)", f"({ym:.3f},0)--(6.6,0.8)--({yp:.3f},0)",
                 f"({zp:.3f},0)--({wa:.3f},{wb:.3f})--({yp:.3f},0)"):
        assert line in ANS, line


def check_c2():
    # (3) の不等式の両辺の和：左は有界、右は発散。a_n=1/n（m=1）なら、a_n^2 n = 1/n < ε^2 となる n がある
    for eps2 in (Fr(1, 10), Fr(1, 1000)):
        assert any(n * Fr(1, n) ** 2 < eps2 for n in range(1, 2000))
    # (4) の a：n_kj=2^j なら ||a||^2 = Σ2^-j <= 1、f_a(√n e_n)=n^{-1/2} n^{1/2}=1
    assert sum(Fr(1, 2 ** j) for j in range(1, 60)) < 1
    assert all(abs((2 ** j) ** -0.5 * (2 ** j) ** 0.5 - 1) < 1e-12 for j in range(1, 40))


def check_c3():
    # t_n = n + 3/4 δ^(n)_n は (n-δ^(n)_n, n+δ^(n)_n) に入り、δ_n=δ^(n)_n/2 の区間にも、ほかの整数の区間にも入らない
    for n in range(1, 30):
        for d in (Fr(1, 2), Fr(1, n + 2), Fr(1, 2 ** n)):
            t = n + Fr(3, 4) * d
            assert abs(t - n) < d and abs(t - n) >= d / 2 and abs(t - n) <= Fr(3, 8)
            assert all(abs(t - m) >= Fr(1, 2) for m in range(-5, 40) if m != n)
    for x in (Fr(1, 3), Fr(7, 2), Fr(-9, 10)):
        dist = min(abs(x - m) for m in range(-5, 6))
        r = dist / 2
        assert 0 < r <= Fr(1, 4)
        assert all(abs(x + s - m) > r for m in range(-5, 6) for s in (-r * Fr(99, 100), 0, r * Fr(99, 100)))


def tent_integral(F, c):
    """max_{s∈F} max(0, 1-c|t-s|) の [0,1] 上の積分（折れ線なので、折れ点を全部入れて台形で正確に）"""
    F = sorted(F)
    f = lambda t: max(max(Fr(0), 1 - c * abs(t - s)) for s in F)
    brk = {Fr(0), Fr(1)} | set(F) | {s + sg / c for s in F for sg in (-1, 1)} | {(a + b) / 2 for a, b in zip(F, F[1:])}
    brk = sorted(t for t in brk if 0 <= t <= 1)
    return f, sum((b - a) * (f(a) + f(b)) / 2 for a, b in zip(brk, brk[1:]))


def check_c4():
    sets = [[Fr(0)], [Fr(1, 2)], [Fr(0), Fr(1)], [Fr(k, 10) for k in range(11)],
            [Fr(1, 3), Fr(1, 3) + Fr(1, 100), Fr(3, 4)], [Fr(k, 97) for k in range(98)]]
    for F in sets:
        for eta in (Fr(1, 2), Fr(1, 10)):
            f, J = tent_integral(F, len(F) / eta)
            assert all(f(s) == 1 for s in F) and 0 < J <= eta


def check_rubrics():
    """C の配点を解答の原稿から読み取り、合計が10点になることを見る"""
    lines = re.findall(r"採点基準（10点）\}\\quad (.*)", ANS)
    assert len(lines) == 4
    for t in lines:
        t = re.sub(r"（[^（）]*）", "", t)                       # 「（片方なら1点）」などの部分点は足さない
        each = [int(n) * int(m) for n, m in re.findall(r"(\d+)つの場合で(\d+)点ずつ", t)]
        t = re.sub(r"\d+つの場合で\d+点ずつ", "", t)
        assert sum(each) + sum(map(int, re.findall(r"(\d+)点", t))) == 10, t


CHECKS = [
    check_counts, check_closure, check_base, check_continuity, check_hausdorff_finite,
    check_initial, check_quotient, check_diagonal, check_a1, check_a2, check_box_and_coordinates,
    check_b2, check_c1, check_c1_closure, check_c2, check_c3, check_c4, check_rubrics,
]

if __name__ == "__main__":
    for c in CHECKS:
        c()
        print("ok", c.__name__)
    print(f"{len(CHECKS)} checks passed")
