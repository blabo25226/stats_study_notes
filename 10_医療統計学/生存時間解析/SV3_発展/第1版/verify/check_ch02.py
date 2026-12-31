"""SV3 第2章の本文・解答の数値と恒等式を確かめる。不一致なら非0で終わる。乱数は使わない。"""
import itertools
import math
from fractions import Fraction as Fr

from scipy.integrate import quad
from scipy.optimize import brentq

exp, log, sqrt = math.exp, math.log, math.sqrt


def close(a, b, tol=5e-4):
    assert abs(float(a) - float(b)) <= tol, (float(a), float(b))


def F1c(t, a, b):
    return a / (a + b) * (1 - exp(-(a + b) * t))


def gamma1(t, a, b):
    return a * exp(-(a + b) * t) / (1 - F1c(t, a, b))


def ghat_minus(data, t):
    """打ち切りのカプラン・マイヤー推定量の左極限（同時刻はイベントが先）。data の要素は (時刻, 型, ...)。"""
    g = Fr(1)
    for u in sorted({d[0] for d in data if d[0] < t}):
        ev = sum(1 for d in data if d[0] == u and d[1] != 0)
        ce = sum(1 for d in data if d[0] == u and d[1] == 0)
        risk = sum(1 for d in data if d[0] >= u) - ev
        if ce:
            g *= 1 - Fr(ce, risk)
    return g


def weight(data, i, t):
    T, e = data[i][0], data[i][1]
    if T >= t:
        return Fr(1)
    if e not in (0, 1):
        return ghat_minus(data, t) / ghat_minus(data, T)
    return Fr(0)


def aj_F(data, t, cause=1):
    S, F = Fr(1), Fr(0)
    for u in sorted({d[0] for d in data if d[1] != 0 and d[0] <= t}):
        n = sum(1 for d in data if d[0] >= u)
        dk = sum(1 for d in data if d[0] == u and d[1] == cause)
        da = sum(1 for d in data if d[0] == u and d[1] != 0)
        F += S * Fr(dk, n)
        S *= 1 - Fr(da, n)
    return F


def scores(data, risk_weight):
    """二値共変量、beta=0 のスコアと情報量。data は (T, 型, z)。"""
    U = I = Fr(0)
    ps = []
    for u in sorted({d[0] for d in data if d[1] == 1}):
        w = [risk_weight(data, i, u) for i in range(len(data))]
        p = sum(wi for wi, d in zip(w, data) if d[2] == 1) / sum(w)
        for d in data:
            if d[0] == u and d[1] == 1:
                U += d[2] - p
                I += p * (1 - p)
        ps.append(p)
    return U, I, ps


def cs_weight(data, i, t):
    return Fr(1) if data[i][0] >= t else Fr(0)


def main():
    # 冒頭と例題
    close(F1c(5, .1, .1), .316)
    close(F1c(5, .1, .3), .216)
    close(F1c(5, .12, .40), .214)
    close(.12 / .52 * (1 - exp(-2.6)), .214)
    close(exp(-.3), .7408, 5e-5)
    close(exp(-.6), .5488, 5e-5)
    close(.1 + .7408 * .1, .174)
    close(.2 + .5488 * .2, .310)
    close((.2 + exp(-.6) * .2) / (.1 + exp(-.3) * .1), 1.78, 5e-3)

    # 指数モデルの最尤推定（格子で最大点を確かめる）
    for d1, d2, W in [(10, 10, 100), (12, 40, 100)]:
        ll = lambda a, b: d1 * log(a) + d2 * log(b) - (a + b) * W
        best = ll(d1 / W, d2 / W)
        for h1, h2 in itertools.product([-.01, 0, .01], repeat=2):
            assert ll(d1 / W + h1, d2 / W + h2) <= best + 1e-12

    # 離散の例と反例
    q2 = Fr(1, 2) / Fr(3, 4)
    assert q2 == Fr(2, 3) and Fr(3, 4) * (1 - q2 * Fr(1, 2)) == Fr(1, 2)
    assert abs(exp(-7 / 12) - .5) > .05
    close(1 - .8, .2)
    close((1 - .4) ** 2, .36)
    close(1 - 2 * .5 ** 2, .5)

    # 例題 reidai:02-score
    d = [(1, 2, 1), (2, 1, 0), (3, 2, 1), (4, 1, 1), (5, 1, 0), (6, 2, 0)]

    def fg_nocens(data, i, t):
        return Fr(1) if (data[i][0] >= t or data[i][1] != 1) else Fr(0)

    U, I, ps = scores(d, cs_weight)
    assert U == Fr(4, 15) and ps == [Fr(2, 5), Fr(1, 3), Fr(0)]
    close(I, .462)
    close(U / I, .58, 5e-3)
    U, I, ps = scores(d, fg_nocens)
    assert U == Fr(-3, 5) and ps == [Fr(1, 2), Fr(3, 5), Fr(1, 2)]
    close(I, .74)
    close(U / I, -.81, 5e-3)

    # 例題 reidai:02-ipcw と定理 2.13 の恒等式
    d = [(1, 2, 1), (2, 0, 0), (3, 1, 0), (4, 2, 0), (5, 1, 1), (6, 0, 1)]
    assert ghat_minus(d, 2) == 1 and ghat_minus(d, 3) == Fr(4, 5)
    U, _, ps = scores(d, weight)
    assert ps == [Fr(7, 12), Fr(14, 19)]
    close(U, -.320)
    U, _, ps = scores(d, cs_weight)
    assert U == Fr(-1, 2) and ps == [Fr(1, 2), Fr(1)]
    assert sum(weight(d, i, 3) for i in range(6)) == Fr(24, 5)

    # アーレン・ヨハンセン型の再現：型と時刻の小さいデータを総当たり
    cnt = 0
    for times in itertools.product([1, 2, 3], repeat=4):
        for types in itertools.product([0, 1, 2], repeat=4):
            data = list(zip(times, types))
            prod = Fr(1)
            for t in sorted(set(times)):
                lhs = sum(weight(data, i, t) for i in range(4)
                          if data[i][0] >= t or data[i][1] not in (0, 1))
                Fm = aj_F(data, t - 1)
                assert lhs == 4 * ghat_minus(data, t) * (1 - Fm)
                d1 = sum(1 for u, e in data if u == t and e == 1)
                prod *= 1 - Fr(d1) / lhs
                assert 1 - prod == aj_F(data, t)
                # 演習 C3(1)
                tot = sum(Fr(1) / ghat_minus(data, min(T, t)) for T, e in data
                          if not (e == 0 and T < t))
                assert tot == 4
                cnt += 1
    assert cnt > 3000

    # 左極限を使わない重みは合わない
    d = [(1, 2), (1, 0), (2, 1)]
    assert aj_F(d, 2) == Fr(2, 3) and ghat_minus(d, 2) == Fr(1, 2)

    # 反例 cex:02-e の表と単調性
    for t, g0, g1, r in [(0, .1, .1, 1), (1, .0900, .0731, .811), (5, .0538, .0173, .321), (10, .0238, .0024, .102)]:
        a, b = gamma1(t, .1, .1), gamma1(t, .1, .3)
        close(a, g0)
        close(b, g1)
        close(b / a, r)
        close(a, .1 * .2 / (.1 + .1 * exp(.2 * t)), 1e-12)
    rs = [gamma1(t / 10, .1, .3) / gamma1(t / 10, .1, .1) for t in range(0, 301)]
    assert all(x > y for x, y in zip(rs, rs[1:]))
    close(F1c(5, .12, .4), .214)

    # rho の値と母集団スコアの根
    for t, v in [(0, 1.2), (1, .874), (5, .211)]:
        close(gamma1(t, .12, .4) / gamma1(t, .1, .1), v)

    def root(G):
        def u(p):
            e = exp(p)

            def h(t):
                Y0, Y1 = 1 - F1c(t, .1, .1), 1 - F1c(t, .12, .4)
                return G(t) * .25 * Y0 * Y1 * gamma1(t, .1, .1) / (.5 * Y0 + .5 * Y1 * e) * (
                    gamma1(t, .12, .4) / gamma1(t, .1, .1) - e)
            return quad(h, 0, 8, epsabs=1e-13)[0]
        return brentq(u, -3, 3)

    close(exp(root(lambda t: 1.0)), .540)
    close(exp(root(lambda t: 1 - t / 10)), .643)
    close(root(lambda t: 1.0), -.617)
    close(root(lambda t: 1 - t / 10), -.442)

    # 反例 cex:02-depc：打ち切りが共変量による
    S = lambda t: exp(-.2 * t)
    f2 = lambda t: .1 * S(t)
    Gz = [lambda t: 1.0, lambda t: 1 - t / 10]
    Gp = lambda t: 1 - t / 20

    def depc(pooled):
        def R(z, t):
            Gw = Gp if pooled else Gz[z]
            return Gz[z](t) * S(t) + Gw(t) * quad(lambda s: f2(s) * Gz[z](s) / Gw(s), 0, t)[0]

        def u(p):
            e = exp(p)

            def h(t):
                r0, r1 = R(0, t), R(1, t)
                d0, d1 = .1 * S(t) * Gz[0](t), .1 * S(t) * Gz[1](t)
                return d1 - r1 * e / (r0 + r1 * e) * (d0 + d1)
            return quad(h, 0, 8, limit=200)[0]
        return brentq(u, -1, 1)

    close(depc(True), -.095)
    close(exp(depc(True)), .91, 5e-3)
    close(depc(False), 0, 1e-8)

    # 両立の条件と反例
    close(1 - .25, .75)
    close(1 - sqrt(.5), .293)
    close(.75 + 1 - sqrt(.5), 1.043)
    close(.25 + sqrt(.5), .957)
    for c2, v, ok in [(1, .76, False), (.5, .935, False), (.25, 1.040, True)]:
        x = .4 ** 2 + .6 ** c2
        close(x, v, 1e-3)
        assert (x >= 1) == ok

    # 演習 A1
    close(F1c(2, .2, .3), .253)
    close(F1c(2, .2, .6), .200)
    close(gamma1(2, .2, .3), .0985)
    close(gamma1(2, .2, .6), .0504)

    # 演習 A2
    pmf = [(Fr(2, 10), Fr(1, 10)), (Fr(1, 10), Fr(2, 10)), (Fr(1, 10), Fr(3, 10))]
    S_, F_, prod, qs, dg = Fr(1), Fr(0), Fr(1), [], []
    for p1, p2 in pmf:
        q = S_ / (1 - F_)
        qs.append(q)
        dg.append(q * p1 / S_)
        prod *= 1 - dg[-1]
        S_ -= p1 + p2
        F_ += p1
    assert qs == [1, Fr(7, 8), Fr(4, 7)] and dg == [Fr(1, 5), Fr(1, 8), Fr(1, 7)] and prod == Fr(3, 5) == 1 - F_

    # 演習 A3
    d = [(1, 2), (2, 0), (3, 1), (4, 2), (5, 1)]
    for t, size in [(3, Fr(15, 4)), (5, Fr(11, 4))]:
        assert sum(weight(d, i, t) for i in range(5) if d[i][0] >= t or d[i][1] == 2) == size
    assert aj_F(d, 3) == Fr(4, 15) and aj_F(d, 5) == Fr(8, 15)

    # 演習 B2
    d = [(1, 2, 0), (2, 2, 0), (3, 1, 1), (4, 1, 0), (5, 2, 1), (6, 1, 1)]
    U, I, ps = scores(d, cs_weight)
    assert U == Fr(-5, 12) and ps == [Fr(3, 4), Fr(2, 3), Fr(1)]
    close(I, .410)
    close(U / I, -1.02, 5e-3)
    U, I, ps = scores(d, fg_nocens)
    assert U == Fr(3, 5) and ps == [Fr(1, 2), Fr(2, 5), Fr(1, 2)]
    close(U / I, .81, 5e-3)

    # 演習 B3：単調性を区分定数ハザードで点検
    def F1pc(h1, h2, dt=1.0):
        S_, F_ = 1.0, 0.0
        for a, b in zip(h1, h2):
            F_ += S_ * a / (a + b) * (1 - exp(-(a + b) * dt)) if a + b > 0 else 0
            S_ *= exp(-(a + b) * dt)
        return F_

    # 累積ハザードだけが大小（ハザードは交差する）
    h1, h1p = [.1, .5, .1], [.4, .2, .1]
    h2, h2p = [.3, .1, .2], [.1, .25, .2]
    assert F1pc(h1p, h2p) >= F1pc(h1, h2)

    # 演習 B4
    d = [(1, 1, 0), (2, 0, 0), (3, 2, 0), (5, 1, 0), (2, 1, 1), (3, 0, 1), (4, 1, 1), (6, 0, 1)]
    assert [ghat_minus(d, t) for t in (2, 3, 4)] == [1, Fr(5, 6), Fr(5, 8)]
    est, total, naive = [], 0, []
    for z in (0, 1):
        num = den = Fr(0)
        known = []
        for T, e, zz in d:
            if zz != z or (e == 0 and T < 4):
                continue
            w = 1 / ghat_minus(d, min(T, 4))
            y = int(e == 1 and T <= 4)
            num += w * y
            den += w
            known.append(y)
        est.append(num / den)
        total += den
        naive.append(Fr(sum(known), len(known)))
    assert est == [Fr(5, 19), Fr(13, 21)] and total == 8 and naive == [Fr(1, 3), Fr(2, 3)]

    # 演習 B5：擬似値
    d = [(1, 1), (2, 2), (3, 1), (4, 2), (5, 1)]
    P = [5 * aj_F(d, 3) - 4 * aj_F(d[:i] + d[i + 1:], 3) for i in range(5)]
    assert P == [1, 0, 1, 0, 0]
    d = [(1, 1), (2, 0), (3, 2), (4, 1)]
    loo = [aj_F(d[:i] + d[i + 1:], 4) for i in range(4)]
    assert aj_F(d, 4) == Fr(5, 8) and loo == [Fr(1, 2), Fr(2, 3), 1, Fr(1, 3)]
    assert [4 * aj_F(d, 4) - 3 * x for x in loo] == [1, Fr(1, 2), Fr(-1, 2), Fr(3, 2)]

    # 演習 C1
    D1, D2, W = 22, 50, 100
    r0 = D2 / D1
    close(r0, 25 / 11, 1e-12)
    l10, l11 = 20 * D1 / ((D1 + D2) * W), 52 * D1 / ((D1 + D2) * W)
    close(l10, .061)
    close(l11, .159)

    def ll(a, b, r):
        return sum(dz * log(x) + d2 * log(r) - (1 + r) * x * W for x, dz, d2 in [(a, 20, 10), (b, 52, 40)])

    best = ll(l10, l11, r0)
    for h in itertools.product([-1e-3, 0, 1e-3], repeat=3):
        assert ll(l10 + h[0], l11 + h[1], r0 + 20 * h[2]) <= best + 1e-12

    # 演習 C2：いくつかの係数の組で、条件を破る z がある
    for p, q in [(.5, .5), (.9, .2), (.05, .95)]:
        for s1, s2 in [(1, -1), (1, -.2), (1, -5), (-1, 2), (0, 1), (1, 0), (.3, .7)]:
            assert any((1 - p) ** exp(min(s1 * z, 50)) + (1 - q) ** exp(min(s2 * z, 50)) < 1
                       for z in [k / 10 for k in range(-600, 601)]), (p, q, s1, s2)

    print("check_ch02: all OK")


if __name__ == "__main__":
    main()
