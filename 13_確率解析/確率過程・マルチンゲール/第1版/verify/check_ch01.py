"""PR3 第1章「確率過程の基礎概念」の本文と解答に出る数値・有限の反例・恒等式を assert で確かめる。

使い方: python verify/check_ch01.py   （不一致があれば AssertionError で非0終了）

乱数は使わない。有限の確率空間は分数で厳密に、積分は SymPy で調べる。
有限個の点・有限個の時刻しか調べていないので、一般の主張（連続時間の可測性、すべての道についての
主張、非可算の空間での反例）の証明の代わりにはならない。
"""
from fractions import Fraction as F
from itertools import combinations, product
from math import floor

import sympy as sp

INF = float("inf")
H = F(1, 2)


# ---------- 有限の Omega の上の sigma 加法族（原子で表す） ----------
def atoms(omega, key):
    """key(w) の値が同じ点をまとめた、Omega の分割"""
    d = {}
    for w in omega:
        d.setdefault(key(w), set()).add(w)
    return [frozenset(v) for v in d.values()]


def measurable(ev, ats):
    """事象 ev が、原子 ats の和集合で表せるか"""
    return all(a <= ev or not (a & ev) for a in ats)


def subsets(s):
    s = list(s)
    for r in range(len(s) + 1):
        for c in combinations(s, r):
            yield frozenset(c)


def coin(N, lo):
    """lo と 1 を値にもつ N 回投げ。原子のリスト fil[n] が F_n"""
    om = list(product((lo, 1), repeat=N))
    return om, [atoms(om, lambda w, n=n: w[:n]) for n in range(N + 1)]


def is_stopping(tau, om, fil):
    return all(measurable(frozenset(w for w in om if tau[w] <= n), fil[n]) for n in range(len(fil)))


def F_tau(tau, om, fil):
    """定義どおりに、すべての部分集合を調べて F_tau を求める"""
    ev = [frozenset(w for w in om if tau[w] <= n) for n in range(len(fil))]
    return {A for A in subsets(om) if all(measurable(A & ev[n], fil[n]) for n in range(len(fil)))}


def rv_measurable(X, om, fam):
    """X の各値の逆像が集合族 fam に入るか（有限なのでこれで足りる）"""
    return all(frozenset(w for w in om if X[w] == v) in fam for v in set(X.values()))


def check_example():
    """例題1.1"""
    om, fil = coin(3, 0)
    tau = {w: next((k + 1 for k in range(3) if w[k] == 1), 3) for w in om}
    assert is_stopping(tau, om, fil)
    G = F_tau(tau, om, fil)
    assert len(G) == 16
    ats = [{w for w in om if w[0] == 1}, {w for w in om if w[:2] == (0, 1)}, {(0, 0, 0)}, {(0, 0, 1)}]
    assert all(frozenset(a) in G for a in ats)
    assert set().union(*ats) == set(om) and sum(map(len, ats)) == 8
    S = {w: sum(w[: tau[w]]) for w in om}
    assert [{S[w] for w in a} for a in ats] == [{1}, {1}, {0}, {1}]
    assert rv_measurable(S, om, G)
    assert not rv_measurable({w: w[2] for w in om}, om, G)
    rho = {w: tau[w] - 1 for w in om}
    assert not is_stopping(rho, om, fil)
    assert not measurable(frozenset(w for w in om if rho[w] == 0), fil[0])


def check_A1():
    om, fil = coin(3, -1)
    S = {w: [sum(w[:k]) for k in range(4)] for w in om}
    a = {w: next((n for n in range(4) if S[w][n] == 1), 3) for w in om}
    i = {w: max(n for n in range(4) if S[w][n] == 0) for w in om}
    u = {w: min(n for n in range(4) if S[w][n] == max(S[w])) for w in om}
    e = {w: 1 if w[0] == 1 else 3 for w in om}
    assert is_stopping(a, om, fil) and is_stopping(e, om, fil)
    assert not is_stopping(i, om, fil) and not is_stopping(u, om, fil)
    Pi = frozenset(w for w in om if i[w] <= 0)
    Pu = frozenset(w for w in om if u[w] <= 0)
    assert F(len(Pi), 8) == F(1, 2) and Pi == frozenset(w for w in om if w[0] == w[1])
    assert F(len(Pu), 8) == F(3, 8) and Pu == {(-1, -1, -1), (-1, -1, 1), (-1, 1, -1)}
    assert len(F_tau(e, om, fil)) == 32


def all_stopping_times(om, fil):
    """値が 0,1,2,3 の停止時刻をすべて作る: 各時刻で、まだ止まっていない原子を止めるか選ぶ"""
    out = []

    def rec(n, alive, tau):
        if n == len(fil) - 1:
            t = dict(tau)
            t.update({w: n for w in alive})
            out.append(t)
            return
        cand = [a for a in fil[n] if a <= alive]
        for r in range(len(cand) + 1):
            for ch in combinations(cand, r):
                t, al = dict(tau), set(alive)
                for a in ch:
                    t.update({w: n for w in a})
                    al -= a
                rec(n + 1, frozenset(al), t)

    rec(0, frozenset(om), {})
    return out


def check_ops():
    """命題1.19・1.21、演習1.8(1)(2)(3)、演習1.9(1) を、3回投げのすべての停止時刻の組で調べる"""
    om, fil = coin(3, -1)
    sts = all_stopping_times(om, fil)
    # 個数の漸化式 c_0=1, c_{k+1}=1+c_k^2（すぐ止めるか、2つの枝で独立に選ぶか）
    assert len(sts) == 26 and 1 + (1 + (1 + 1) ** 2) ** 2 == 26
    assert all(is_stopping(t, om, fil) for t in sts)
    fam = [F_tau(t, om, fil) for t in sts]
    N = 0
    for i, s in enumerate(sts):
        for j, t in enumerate(sts):
            mn = {w: min(s[w], t[w]) for w in om}
            mx = {w: max(s[w], t[w]) for w in om}
            assert is_stopping(mn, om, fil) and is_stopping(mx, om, fil)
            both = fam[i] & fam[j]
            assert fam[sts.index(mn)] == both
            le = frozenset(w for w in om if s[w] <= t[w])
            assert le in both and frozenset(w for w in om if s[w] == t[w]) in both
            assert all((A & le) in fam[j] for A in fam[i])
            if len(le) == 8:
                assert fam[i] <= fam[j]
            su = {w: s[w] + t[w] for w in om}   # 3 より後は F_3 のまま
            assert is_stopping(su, om, fil + [fil[-1]] * 3)
            N += 1
    # X_tau（ここでは S_tau）は F_tau-可測
    for t, G in zip(sts, fam):
        assert rv_measurable({w: sum(w[: t[w]]) for w in om}, om, G)
    return N


def check_lastzero():
    """反例1.17 と演習1.14(4)。固定した n では、2歩の増分の絶対値が 2 になる確率は 1/2"""
    for n in range(0, 7):
        om = list(product((-1, 1), repeat=n + 2))
        assert F(sum(abs(sum(w[: n + 2]) - sum(w[:n])) == 2 for w in om), len(om)) == H
    for m in range(1, 6):
        om = list(product((-1, 1), repeat=2 * m))
        n0 = sum(all(sum(w[:k]) != 0 for k in range(1, 2 * m + 1)) for w in om)
        p0 = F(n0, len(om))
        assert F(1, 4 ** m) <= p0 <= H
        for w in om:
            S = [sum(w[:k]) for k in range(2 * m + 1)]
            g = max(k for k in range(2 * m + 1) if S[k] == 0)
            if g <= 2 * m - 2:
                assert abs(S[g + 2] - S[g]) == 2
    om = list(product((-1, 1), repeat=4))
    cnt = {0: 0, 2: 0, 4: 0}
    for w in om:
        cnt[max(k for k in range(5) if sum(w[:k]) == 0)] += 1
    assert [F(cnt[k], 16) for k in (0, 2, 4)] == [F(3, 8), F(1, 4), F(3, 8)]
    assert F(sum(abs(w[0] + w[1]) == 2 for w in om), 16) == H


def dy(tau, n):
    return INF if tau == INF else F(floor(tau * 2 ** n) + 1, 2 ** n)


def check_dyadic():
    """定理1.22、図1.2、演習1.4"""
    t03 = F(3, 10)
    assert [dy(t03, n) for n in (1, 2, 3, 4)] == [H, H, F(3, 8), F(5, 16)]
    assert float(F(5, 16)) == 0.3125 and float(F(3, 8)) == 0.375
    assert [dy(H, n) for n in (1, 2, 3)] == [1, F(3, 4), F(5, 8)]
    assert [dy(F(55, 100), n) for n in (1, 2, 3)] == [1, F(3, 4), F(5, 8)]
    vals = [F(k, 48) for k in range(0, 145)] + [F(k, 7) for k in range(22)]
    N = 0
    for tau in vals:
        for n in range(1, 6):
            tn = dy(tau, n)
            assert tau < tn <= tau + F(1, 2 ** n) and dy(tau, n + 1) <= tn
            up = F(-floor(-tau * 2 ** n), 2 ** n)      # 切り上げ
            for t in vals[::5]:
                K = floor(t * 2 ** n)
                assert (tn <= t) == (tau < F(K, 2 ** n))
                assert (up <= t) == (tau <= F(K, 2 ** n))
                N += 1
    for n in range(1, 11):
        m = 2 ** n
        assert sum(F(k, m) for k in range(1, m + 1)) / m == H + F(1, 2 ** (n + 1))
    # 演習1.4(3) の分布: 2^{-10} 幅の小区間の中では tau_n (n<=6) は一定。左端と中点で値を見て、長さを足す
    fine = 2 ** 10
    for n in range(1, 7):
        length = {}
        for j in range(fine):
            v = dy(F(j, fine), n)
            assert v == dy(F(2 * j + 1, 2 * fine), n)
            length[v] = length.get(v, 0) + F(1, fine)
        assert length == {F(k, 2 ** n): F(1, 2 ** n) for k in range(1, 2 ** n + 1)}
    return N


def check_onejump():
    """反例1.23、演習1.3、定理1.32 の後の例。T(w)=w を格子点で調べ、「{T>t} の上で一定」という必要条件の成否を見る"""
    grid = [F(k, 8) for k in range(1, 65)]
    ts = [F(k, 8) for k in range(0, 41)]

    def necessary(rho, g=grid, times=ts):
        return all(len({rho(w) <= t for w in g if w > t}) <= 1 for t in times)

    # 反例1.23。T は (0,2) に値をとる。(1) floor(T) は t=0 で破れる
    g2 = [F(k, 64) for k in range(1, 128)]
    t2 = [F(k, 64) for k in range(0, 128)]
    assert necessary(lambda w: w, g2, t2)
    assert not necessary(floor, g2, t2) and len({floor(w) <= 0 for w in g2}) == 2
    # (2) 0<t<1 で {rho<t} も破れる。rho_n = rho + 2^{-n} で、t=2^{-n} で破れる
    assert all(len({floor(w) < t for w in g2 if w > t}) == 2 for t in t2 if 0 < t < F(63, 64))
    for n in range(1, 6):
        e = F(1, 2 ** n)
        assert all(dy(F(floor(w)), n) == floor(w) + e for w in g2)
        assert all((dy(F(floor(w)), n) <= e) == (w < 1) for w in g2)
        assert len({dy(F(floor(w)), n) <= e for w in g2 if w > e}) == 2
    # 停止時刻 T の右からの近似は、必要条件をみたす
    assert all(necessary(lambda w, n=n: dy(w, n), g2, t2) for n in range(1, 6))
    # 定理1.32 の後の例: E=(0,1]x{T<=1} の、時刻 1/2 での切り口は {T>=1/2} の上で一定でない
    in_E = lambda u, w: 0 < u <= 1 and w <= 1
    assert in_E(H, F(1)) and not in_E(H, F(2)) and H <= 1

    assert necessary(lambda w: w) and necessary(lambda w: w + 1) and necessary(lambda w: min(w, 2))
    assert not necessary(lambda w: w / 2) and not necessary(lambda w: max(w - 1, 0))
    assert len({w / 2 <= 1 for w in grid if w > 1}) == 2          # (イ) は t=1 で破れる
    assert len({max(w - 1, 0) <= 0 for w in grid}) == 2            # (エ) は t=0 で破れる
    x = sp.symbols("x", positive=True)
    assert sp.integrate(sp.Rational(1, 2), (x, 0, 1)) == sp.Rational(1, 2)   # P(T<1)、T は (0,2) で一様


def check_two_points():
    """例1.13、命題1.18 の後、命題1.19 の後、命題1.21 の後、演習1.10(2)。X_t = w t、w=±1"""
    om = (-1, 1)
    triv, full = [frozenset(om)], [frozenset({-1}), frozenset({1})]

    def fil(t):
        return triv if t == 0 else full

    times = [F(k, 24) for k in range(0, 49)]
    tau = {1: 0, -1: INF}                                    # inf{t: X_t>0}
    ev = lambda f: frozenset(w for w in om if f(w))
    assert not measurable(ev(lambda w: tau[w] <= 0), fil(0))
    assert all(measurable(ev(lambda w: tau[w] < t), fil(t)) for t in times)
    for n in range(1, 9):                                    # inf{t: X_t>=1/n}
        tn = {1: F(1, n), -1: INF}
        assert all(measurable(ev(lambda w: tn[w] <= t), fil(t)) for t in times)
    # F_0 は 2 元、F_t (t>0) は 4 元
    assert len([A for A in subsets(om) if measurable(A, fil(0))]) == 2
    assert len([A for A in subsets(om) if measurable(A, fil(1))]) == 4


def check_hitting():
    """演習1.5、演習1.11(3)、§1.7 の X_t=-t。細かい分点での到達時刻（分点の幅だけ誤差がある）"""
    h = F(1, 64)
    grid = [h * k for k in range(0, 64 * 4 + 1)]

    def hit(x, inB):
        return next((t for t in grid if inB(x(t))), INF)

    x1, x2 = (lambda t: t), (lambda t: min(t, 1))
    x3 = lambda t: min(t, 1) + max(t - 2, 0)
    assert [hit(x, lambda v: v >= 1) for x in (x1, x2, x3)] == [1, 1, 1]
    op = [hit(x, lambda v: v > 1) for x in (x1, x2, x3)]
    assert op == [1 + h, INF, 2 + h]                          # 下限は 1, inf, 2
    assert all(x1(t) == x2(t) == x3(t) for t in grid if t <= 1)
    # 右連続な道での反例。B={1}
    y = lambda t: t if t < 1 else (-1 if t < 2 else 1)
    z = lambda t: 0 if t < 1 else 1
    assert hit(y, lambda v: v == 1) == 2 and hit(z, lambda v: v == 1) == 1
    for n in (1, 2, 4, 8, 16):
        tn = hit(y, lambda v: abs(v - 1) < F(1, n))
        assert tn == 1 - F(1, n) + h
        assert hit(z, lambda v: abs(v - 1) < F(1, n)) == 1
    assert hit(lambda t: -t, lambda v: v == 0) == 0
    # 演習1.11(3) の道 y では、t=1 で式(1.3)の右辺の条件が成り立つ（q=1-1/(2n) をとる）のに、tau_B=2
    assert all(0 <= 1 - F(1, 2 * n) < 1 and abs(y(1 - F(1, 2 * n)) - 1) < F(1, n) for n in range(1, 200))


def check_paths():
    """演習1.12(3)(4) の道"""
    g = [F(k, 32) for k in range(0, 129)]
    for t in (F(0), H, F(3, 2)):
        a, b = (lambda s: min(1 + s - t, 1)), (lambda s: 1 + s - t)
        assert all(a(s) == b(s) for s in g if s <= t)
        assert all(a(s) <= 1 for s in g) and all((b(s) > 1) == (s > t) for s in g)
    a, b = (lambda s: s), (lambda s: min(s, 1 - s))
    assert all(a(s) == b(s) for s in g if s <= H)
    unit = [s for s in g if s <= 1]
    assert max(s for s in unit if a(s) == 0) == 0 and max(s for s in unit if b(s) == 0) == 1


def check_predictable():
    """演習1.13(3)(4)。h は具体的な関数で両辺を別々に積分する"""
    s, w, t, lam = sp.symbols("s w t lam", positive=True)
    pdf = lam * sp.exp(-lam * w)
    for h in (sp.Integer(1), s, s ** 2, sp.exp(-s), sp.cos(s)):
        left = sp.integrate(h.subs(s, w) * pdf, (w, 0, t))
        inner = sp.integrate(lam * h, (s, 0, w))
        full = sp.integrate(lam * h, (s, 0, t))
        right = sp.integrate(inner * pdf, (w, 0, t)) + full * sp.exp(-lam * t)
        # 記号の簡約に頼らず、有理数を代入して高い精度で比べる
        for lv, tv in ((H, F(3, 2)), (F(2), F(1, 3)), (F(3), F(2))):
            v = (left - right).subs({lam: sp.Rational(lv.numerator, lv.denominator),
                                     t: sp.Rational(tv.numerator, tv.denominator)})
            assert abs(sp.N(v, 30)) < sp.Float("1e-25")
    assert sp.simplify(sp.integrate(pdf, (w, 0, t)) - (1 - sp.exp(-lam * t))) == 0


if __name__ == "__main__":
    check_example()
    check_A1()
    n1 = check_ops()
    check_lastzero()
    n2 = check_dyadic()
    check_onejump()
    check_two_points()
    check_hitting()
    check_paths()
    check_predictable()
    print(f"第1章の検算: すべて一致（停止時刻の組 {n1} 個、離散近似の同値 {n2} 組）")
