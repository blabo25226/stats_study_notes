"""SV1 第8章「コックスモデルの実用I：部分尤度・タイ・基準ハザード・層別」の検算。

本文・例題・演習の数値、有限の反例、恒等式を assert で確かめる。不一致なら非0で終わる。
証明の代わりではない。乱数は使わない（タイの処理を比べる実験は sim_ch08.py。ここでは、その結果のファイルと本文の値を照合する）。

使い方: python check_ch08.py
"""
import json
import pathlib
from fractions import Fraction as Fr
from itertools import combinations, permutations, product
from math import comb, exp, factorial, log, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.stats import chi2

NCHECK = 0
HERE = pathlib.Path(__file__).resolve().parent
TEX = (HERE.parent / "parts" / "ch08.tex").read_text(encoding="utf-8")


def ok(cond, msg):
    global NCHECK
    NCHECK += 1
    assert cond, msg


def near(a, b, tol, msg):
    ok(abs(a - b) <= tol, f"{msg}: {a} vs {b}")


def P(s):
    return [(int(x.strip("+")), 0 if "+" in x else 1) for x in s.split()]


# ------------------------------------------------------------ 定義どおりの計算
def rows(g1, g0, L1=None, L0=None):
    """イベント時点ごとの (t, n1, n0, d1, d0)。L は登録の時点（省略は 0）"""
    obs = [(t, e, 1, l) for (t, e), l in zip(g1, L1 or [-1] * len(g1))] + [(t, e, 0, l) for (t, e), l in zip(g0, L0 or [-1] * len(g0))]
    out = []
    for t in sorted({t for t, e, *_ in obs if e}):
        n = [sum(x >= t > l and g == h for x, _, g, l in obs) for h in (1, 0)]
        d = [sum(x == t and e and g == h for x, e, g, _ in obs) for h in (1, 0)]
        out.append((t, *n, *d))
    return out


def ell(b, rs):
    """ブレスローの対数部分尤度（2群）"""
    return sum(d1 * b - (d1 + d0) * log(n1 * exp(b) + n0) for _, n1, n0, d1, d0 in rs)


def score(th, rs):
    return sum(d1 - (d1 + d0) * Fr(n1) * th / (n1 * th + n0) for _, n1, n0, d1, d0 in rs)


def info(th, rs):
    return sum((d1 + d0) * Fr(n1) * th * n0 / (n1 * th + n0) ** 2 for _, n1, n0, d1, d0 in rs)


def finite(g1, g0):
    """本文の二つの条件（第1、第2）"""
    rs = rows(g1, g0)
    return any(d1 and n0 for _, n1, n0, d1, d0 in rs), any(d0 and n1 for _, n1, n0, d1, d0 in rs)


def d1(f, x, h=1e-4):
    return (f(x + h) - f(x - h)) / (2 * h)


def d2(f, x, h=1e-3):
    return (f(x + h) - 2 * f(x) + f(x - h)) / h ** 2


G1, G0 = P("4 9 11+ 15"), P("2 5 6+ 12")


# ------------------------------------------------------------ 8.2節
def sec_rank():
    r = [Fr(1), Fr(2), Fr(4), Fr(3)]
    W = sum(r)

    def pr(o):
        p, w = Fr(1), sum(r[i] for i in o)
        for i in o:
            p *= r[i] / w
            w -= r[i]
        return p
    ok(sum(pr(o) for o in permutations(range(4))) == 1, "順位の確率の和は1")
    # (2)：k=2、i1=0、i2=1、C1={2}、C2={3}。並べ替えの確率を直接足す
    s = sum(pr(o) for o in permutations(range(4)) if o.index(0) < o.index(1) and o.index(2) > o.index(0) and o.index(3) > o.index(1))
    ok(s == r[0] / W * r[1] / (r[1] + r[3]), "定理8.2(2)（C1, C2 とも空でない）")
    # C0 がある場合：個体2 を C0 に入れる
    s = sum(pr(o) for o in permutations(range(4)) if o.index(0) < o.index(1) and o.index(3) > o.index(1))
    ok(s == r[0] / (r[0] + r[1] + r[3]) * r[1] / (r[1] + r[3]), "定理8.2(2)（C0 がある場合）")
    # 反例8.3
    th, c = 2.0, .7
    near(quad(lambda t: th * 2 * t * exp(-(1 + th) * t * t), 0, c)[0], th / (1 + th) * (1 - exp(-(1 + th) * c * c)), 1e-10, "反例8.3（Λ0=t^2）")


# ------------------------------------------------------------ 8.3節
def sec_cond():
    # 3人、r=(1,2,3)、λ0(t)=2t、C=(0.9,1.5,0.6)。g_j の密度の積分と、観測される確率の総和
    r, C = [1., 2., 3.], [.9, 1.5, .6]
    L = lambda t: t * t

    def cum(lo, hi, dead):  # ∫λ0 W
        return sum(r[l] * max(0., L(min(hi, C[l])) - L(lo)) for l in range(3) if l not in dead and C[l] > lo)

    def g(t, i, lo, dead):
        return 2 * t * r[i] * exp(-cum(lo, t, dead)) if C[i] >= t and i not in dead else 0.

    p0 = exp(-cum(0, 9, ()))
    p1 = [quad(lambda t: g(t, i, 0, ()), 0, C[i], points=[.6, .9] if C[i] > .9 else None)[0] for i in range(3)]
    near(p0 + sum(p1), 1, 1e-8, "式(8.3) は最初のイベントの密度")
    # 直接：T_i 独立から、最初が i で時点 < .5 の確率
    for i in range(3):
        direct = quad(lambda t: 2 * t * r[i] * exp(-6 * t * t), 0, .5)[0]
        near(direct, quad(lambda t: g(t, i, 0, ()), 0, .5)[0], 1e-10, "g_1")
        near(direct / (1 - exp(-1.5)), r[i] / 6, 1e-10, "だれがの条件付き確率")
    # 式(8.4)：人0が t=.3、人1が t=1.0、人2は .6 で打ち切り。通常の尤度 ∏{λ0 r}^δ S と一致
    full = (2 * .3 * 1 * exp(-1 * .09)) * (2 * 1.0 * 2 * exp(-2 * 1.0)) * exp(-3 * .36)
    W1, W2 = 6., 2.
    lam = lambda t: 2 * t
    ii = cum(0, .3, ()) + cum(.3, 1.0, (0,)) + cum(1.0, 9, (0, 1))
    near(full, (1 / W1 * 2 / W2) * (lam(.3) * W1 * lam(1.0) * W2) * exp(-ii), 1e-12, "式(8.4) は通常の尤度に一致")
    # 命題8.5：離散の計算で E[U]=0、E[U^2]=E[I]。打ち切りの時点は「何件めのイベントの後か」で与え、確率1/2ずつで変える
    r, Z = [Fr(1), Fr(2), Fr(2), Fr(4)], [0, 1, 1, 2]  # 真の値は e^β=2、Z=(0,1,1,2)
    EU = EU2 = EI = Fr(0)

    def walk(alive, j, p, u, i2):
        nonlocal EU, EU2, EI
        if not alive:
            EU, EU2, EI = EU + p * u, EU2 + p * u * u, EI + p * i2
            return
        W = sum(r[i] for i in alive)
        m = sum(r[i] * Z[i] for i in alive) / W
        v = sum(r[i] * Z[i] ** 2 for i in alive) / W - m * m
        for i in alive:
            rest = [k for k in alive if k != i]
            if j == 0 and 0 in rest:  # 最初のイベントの後に、確率1/2 で人0が打ち切られる
                for q, rr in ((Fr(1, 2), rest), (Fr(1, 2), [k for k in rest if k != 0])):
                    walk(rr, 1, p * r[i] / W * q, u + Z[i] - m, i2 + v)
            else:
                walk(rest, 1, p * r[i] / W, u + Z[i] - m, i2 + v)
    walk([0, 1, 2, 3], 0, Fr(1), Fr(0), Fr(0))
    ok(EU == 0 and EU2 == EI and EI > 0, "命題8.5（全数え上げ）")


# ------------------------------------------------------------ 8.4節
def sec_profile():
    Z, T, D = np.array([0, 1, 1, 0, 2.]), np.array([1, 1, 2, 3, 3.]), np.array([1, 1, 0, 1, 0])
    for b in (-.7, 0., .9):
        r = np.exp(b * Z)
        tj = np.unique(T[D == 1])

        def nl(a):
            h = np.exp(a)
            cum = np.array([h[tj <= t].sum() for t in T])
            jump = np.array([h[tj == t].sum() for t in T])
            return -sum(np.log(jump[i] * r[i]) for i in range(5) if D[i]) + (r * cum).sum()
        m = minimize(nl, np.zeros(len(tj)), method="BFGS", options={"gtol": 1e-9})
        d = np.array([((T == t) & (D == 1)).sum() for t in tj])
        W = np.array([r[T >= t].sum() for t in tj])
        ok(np.allclose(np.exp(m.x), d / W, atol=1e-5), "定理8.7 の最大点")
        lb = sum(b * Z[(T == t) & (D == 1)].sum() - dd * log(w) for t, dd, w in zip(tj, d, W))
        near(-m.fun, lb + sum(dd * log(dd) - dd for dd in d), 1e-8, "定理8.7 の最大値")
    # β=0 はネルソン・アーレン（分母はリスク集合の人数）。反例8.8
    vals = []
    for th in (.5, 1, 2, 5):
        m = minimize_scalar(lambda a: -(1 - a ** th) * a, bounds=(1e-9, 1 - 1e-9), method="bounded", options={"xatol": 1e-12})
        v = th / (1 + th) * (1 / (1 + th)) ** (1 / th)
        near(-m.fun, v, 1e-9, "反例8.8")
        near(m.x ** th, 1 / (1 + th), 1e-5, "反例8.8 の最大点")
        vals.append(v / (th / (1 + th)))
    ok(max(vals) - min(vals) > .1, "反例8.8：部分尤度に比例しない")


# ------------------------------------------------------------ 8.5節
def sec_finite():
    # 補題8.9（2次元、数値微分）
    a, k = np.array([[0, 1.], [2, 0], [1, 1], [-1, 3]]), np.array([1, .5, 2, .3])
    K = lambda b: np.log((k * np.exp(a @ b)).sum())
    b = np.array([.3, -.4])
    p = k * np.exp(a @ b)
    p /= p.sum()
    mu = p @ a
    cov = (a.T * p) @ a - np.outer(mu, mu)
    e = np.eye(2) * 1e-4
    ok(np.allclose([(K(b + x) - K(b - x)) / 2e-4 for x in e], mu, atol=1e-7), "補題8.9 の1階微分")
    H = [[(K(b + x + y) - K(b + x - y) - K(b - x + y) + K(b - x - y)) / 4e-8 for y in e] for x in e]
    ok(np.allclose(H, cov, atol=1e-5), "補題8.9 の2階微分")
    # 定理8.10 と式(8.11)：小さい2群データの全部で、条件と β→±∞ でのスコアの符号を比べる
    for n1, n0 in ((2, 2), (3, 2)):
        for lab in combinations(range(n1 + n0), n1):
            for ev in product((0, 1), repeat=n1 + n0):
                if not any(ev):
                    continue
                g1 = [(i, ev[i]) for i in range(n1 + n0) if i in lab]
                g0 = [(i, ev[i]) for i in range(n1 + n0) if i not in lab]
                rs = rows(g1, g0)
                first, second = finite(g1, g0)
                # β→-∞ での傾きは「群0の人が観察中の群1のイベント」の数、β→+∞ での傾きは「群1の人が観察中の群0のイベント」の数に負号
                ok((score(Fr(1, 10 ** 12), rs) > Fr(1, 2)) == first, f"第1の条件 {rs}")
                ok((score(Fr(10) ** 12, rs) < -Fr(1, 2)) == second, f"第2の条件 {rs}")
                # 第1だけなら狭義に増加、第2だけなら狭義に減少、どちらも起こらなければ定数
                s = [score(Fr(x), rs) for x in ("1/1000", "1/3", "1", "5", "1000")]
                if first != second:
                    ok(all(x > 0 for x in s) if first else all(x < 0 for x in s), f"狭義の単調性 {rs}")
                elif not first:
                    ok(all(x == 0 for x in s), f"定数 {rs}")
    # 群1にイベントがなくても、最初のイベントより前に全員が打ち切られていれば定数
    rs = rows(P("1+ 1+"), P("2 3"))
    ok(finite(P("1+ 1+"), P("2 3")) == (False, False) and ell(-5, rs) == ell(0, rs) == ell(5, rs), "群1がリスク集合にいない")

    # 2次元：a'Z がどのリスク集合でも一定なら平ら。一定でない破れ方なら狭義に増加
    def ell2(b, Z):
        e = np.array(Z, float) @ np.array(b, float)
        return sum(e[i] - log(np.exp(e[i:]).sum()) for i in range(len(Z)))
    Z = [[0, 0], [1, 2], [0, 0], [1, 2]]
    ok(max(abs(ell2([.3 + 2 * s, .1 - s], Z) - ell2([.3, .1], Z)) for s in (-10, 1, 10)) < 1e-9, "重複した共変量では平ら")
    Z = [[2, 0], [1, 1], [1, 0]]
    v = [ell2([s, .4], Z) for s in (-3, 0, 1, 2, 5, 9)]
    ok(all(y > x for x, y in zip(v, v[1:])), "一定でない破れ方では狭義に増加")
    ok(finite(G1, G0) == (True, True), "主例は有限")
    # 反例8.11
    rs = rows(P("1 3"), P("4 6 8+"))
    ok([r[1:3] for r in rs] == [(2, 3), (1, 3), (0, 3), (0, 2)], "反例8.11の人数")
    ok(finite(P("1 3"), P("4 6 8+")) == (True, False), "反例8.11は第2が起こらない")
    f = lambda t: t / (2 * t + 3) * t / (t + 3) / 6
    ok(all(f(2 ** (i + 1)) > f(2 ** i) for i in range(-10, 20)), "反例8.11は増加")
    near(f(2.), exp(ell(log(2), rs)), 1e-12, "反例8.11の部分尤度")


# ------------------------------------------------------------ 8.6節
def sec_example():
    rs = rows(G1, G0)
    ok([(r[0], r[1], r[2], r[3]) for r in rs] == [(2, 4, 4, 0), (4, 4, 3, 1), (5, 3, 3, 0), (9, 3, 1, 1), (12, 1, 1, 0), (15, 1, 0, 1)],
       "例題8.1の人数")
    th = Fr(1, 2)
    ok(score(th, rs) == 0, "例題8.1 θ^=1/2")
    I = float(info(th, rs))
    se = 1 / sqrt(I)
    near(I, 1.1467, 5e-5, "I")
    near(se, .9339, 5e-5, "SE")
    lo, hi = -log(2) - 1.96 * se, -log(2) + 1.96 * se
    near(lo, -2.524, 5e-4, "信頼区間")
    near(hi, 1.137, 5e-4, "信頼区間")
    near(exp(lo), .08, 5e-4, "信頼区間")
    near(exp(hi), 3.12, 5e-3, "信頼区間")
    near(log(2) ** 2 * I, .551, 5e-4, "ワルド")
    u, v = float(score(Fr(1), rs)), float(info(Fr(1), rs))
    near(u, -.821, 5e-4, "U(0)")
    near(v, 1.182, 5e-4, "I(0)")
    near(u * u / v, .571, 5e-4, "スコア")
    lr = Fr(1, 8) / (6 * 5 * Fr(9, 2) * Fr(5, 2) * Fr(3, 2) * Fr(1, 2)) * (8 * 7 * 6 * 4 * 2 * 1)
    ok(lr == Fr(2688) / (8 * Fr(253125, 1000)), "L の比")
    near(2 * log(lr), .566, 5e-4, "尤度比")
    near(2 * (ell(-log(2), rs) - ell(0, rs)), 2 * log(lr), 1e-12, "尤度比（定義から）")
    W = [n1 * th + n0 for _, n1, n0, *_ in rs]
    ok([float(w) for w in W] == [6, 5, 4.5, 2.5, 1.5, .5], "W_j")
    H = np.cumsum([float(1 / w) for w in W])
    near(H[4], 1.656, 5e-4, "Λ0(12)")
    near(exp(-H[4]), .19, 5e-3, "群0の予測")
    near(exp(-H[4] / 2), .44, 5e-3, "群1の予測")
    for x in H:
        ok(f"{x:.4f}".rstrip("0") in TEX, f"図8.4 の座標 {x:.4f}")
    for x in H:
        for k in (1, 2):
            ok(f"{exp(-x / k):.4f}" in TEX, f"図8.4 の生存確率 {exp(-x / k):.4f}")
    # 図8.2 の縦の値
    near(ell(-log(2), rs), -7.613, 5e-4, "図8.2")
    near(-log(24), -3.178, 5e-4, "図8.2 の上限")


# ------------------------------------------------------------ 8.7節
def hyper_mv(n1, n0, d):
    n = n1 + n0
    return Fr(n1 * d, n), Fr(n1 * n0 * d * (n - d), n * n * (n - 1))


def methods(n1, n0, a, c):
    """一つの時点の対数尤度（β の関数）4種"""
    d = a + c

    def br(b):
        return a * b - d * log(n1 * exp(b) + n0)

    def ef(b):
        t = exp(b)
        return a * b - sum(log(n1 * t + n0 - k / d * (a * t + c)) for k in range(d))

    def di(b):
        return a * b - log(sum(comb(n1, x) * comb(n0, d - x) * exp(b * x) for x in range(max(0, d - n0), min(n1, d) + 1)))

    def av(b):
        t = exp(b)
        s = 0.
        for o in set(permutations([1] * a + [0] * c)):
            w, p = n1 * t + n0, 1.
            for g in o:
                r = t if g else 1.
                p *= r / w
                w -= r
            s += p
        return log(s)
    return br, ef, di, av


def tie_stats(n1, n0, a, c):
    n, d = n1 + n0, a + c
    m, v = hyper_mv(n1, n0, d)
    x = a - m
    q = [(n1 - Fr(k * a, d)) / (n - k) for k in range(d)]
    cc = sum(Fr(n, n - k) for k in range(d)) / d
    return x, v, d * Fr(n1 * n0, n * n), cc, sum(y * (1 - y) for y in q)


def sec_ties():
    for n1, n0 in ((3, 2), (4, 4), (2, 5)):
        for a in range(n1 + 1):
            for c in range(n0 + 1):
                if not 1 <= a + c < n1 + n0:
                    continue
                x, v, ib, cc, ie = tie_stats(n1, n0, a, c)
                br, ef, di, av = methods(n1, n0, a, c)
                for f, u, i in ((br, x, ib), (ef, cc * x, ie), (di, x, v)):
                    near(d1(f, 0), u, 1e-6, "命題8.13 スコア")
                    near(-d2(f, 0), i, 1e-5, "命題8.13 情報量")
                ok(ib == v * Fr(n1 + n0 - 1, n1 + n0 - a - c), "ブレスローの情報量と v の比")
                for f in (br, ef, di):
                    ok(all(d2(f, b) < 1e-6 for b in (-3, -1, .5, 2)), "凹性")
                if a + c == 1:
                    ok(max(abs(f(b) - br(b)) for f in (ef, di, av) for b in (-1., .7)) < 1e-12, "d=1 なら一致")
                if a == 0 or c == 0:
                    near(av(.7) - ef(.7), 0, 1e-9, "共変量が等しければ、順序の和はエフロンの式の定数倍")
    # 式(8.13)と、集合の順序全体の和（各人を区別して足す）
    r, D = [2., 2., 1., 2., 1.], (0, 2, 3)
    tot = 0.
    for o in permutations(D):
        w, p = sum(r), 1.
        for i in o:
            p *= r[i] / w
            w -= r[i]
        tot += p
    th = 2.
    near(tot, exp(methods(3, 2, 2, 1)[3](log(th))) * factorial(2) * factorial(1), 1e-12, "順序の和")
    # 順序の和 = 1次元の積分（残りの人の倍率の和が正の場合と、0 の場合）
    for r, D in (([2., 1.5, 1., .7, 2.2], (0, 1, 2)), ([1., 3., .4, 2.], (1, 2)), ([1., 3., .4], (0, 1, 2))):
        tot = 0.
        for o in permutations(D):
            w, p = sum(r), 1.
            for i in o:
                p *= r[i] / w
                w -= r[i]
            tot += p
        rest = sum(r) - sum(r[i] for i in D)
        want = quad(lambda y: np.prod([1 - y ** (r[i] / rest) for i in D]), 0, 1)[0] if rest > 1e-9 else 1.
        near(tot, want, 1e-8, "順序の和の積分")
    x, v, ib, cc, ie = tie_stats(3, 2, 2, 0)
    ok((x, v, ib, cc * x, ie) == (Fr(4, 5), Fr(9, 25), Fr(12, 25), Fr(9, 10), Fr(49, 100)), "8.7.2 の例")
    near(x * x / ib, 1.33, 5e-3, "ブレスロー")
    near(x * x / v, 1.78, 5e-3, "ログランク")
    near((cc * x) ** 2 / ie, 1.65, 5e-3, "エフロン")
    # H0 の倍率：1-h^2/12
    F = lambda h: (log(1 - h) / h) ** 2 * (1 - h)
    near((F(.02) - 1) / .02 ** 2, -1 / 12, 3e-3, "エフロンの倍率の展開")
    n, h = 200000, .3
    cn = sum(n / (n - k) for k in range(int(n * h))) / int(n * h)
    near(cn, -log(1 - h) / h, 1e-5, "c の極限")
    # 命題8.14
    for th0 in (1.2, 2, 6):
        for lam in ([.05, .1, .02], [1.], [.3, 2., .7]):
            for pi in (.2, .5):
                S1, S0, tm = 1., 1., []
                for c in lam:
                    h0, h1 = 1 - exp(-c), 1 - exp(-th0 * c)
                    tm.append((pi * S1, (1 - pi) * S0, h1, h0))
                    S1, S0 = S1 * (1 - h1), S0 * (1 - h0)
                    ok(h0 < h1 < th0 * h0, "h1 < θ0 h0")
                u = lambda b: sum(a1 * h1 - (a1 * h1 + a0 * h0) * a1 * exp(b) / (a1 * exp(b) + a0) for a1, a0, h1, h0 in tm)
                w = lambda b: sum(a1 * a0 * (h1 - exp(b) * h0) / (a1 * exp(b) + a0) for a1, a0, h1, h0 in tm)
                near(u(.4), w(.4), 1e-12, "式(8.17) の二つの形")
                root = brentq(u, -5, 5)
                ok(0 < root < log(th0), "命題8.14")
                if len(lam) == 1:
                    near(exp(root), tm[0][2] / tm[0][3], 1e-9, "m=1 はリスク比")


def sec_sim():
    J = json.loads((HERE / "sim_ch08_result.json").read_text(encoding="utf-8"))
    LAM = log(2)
    fig = lambda w, k: LAM + J["beta"][f"{w}|{k}"]["diff"]
    for w, k, s in (("1/12", "breslow", "0.665"), ("1/12", "efron", "0.693"), ("1", "breslow", "0.406"), ("1", "efron", "0.637"),
                    ("1", "order", "0.693"), ("1", "discrete", "1.098")):
        ok(f"{fig(w, k):.3f}" == s and f"${s}$" in TEX, f"実験の値 {w} {k} {fig(w, k)}")
    for q in J["beta"].values():
        ok(abs(q["diff"] - (q["limit"] - LAM)) <= 3 * q["mcse_diff"] + .005, "基準(i)")
    for q in J["null"].values():
        ok(abs(q["reject"] - q["predicted"]) <= 3 * sqrt(q["predicted"] * (1 - q["predicted"]) / 20000) + .002, "基準(ii)")
    ok(f"{100 * J['null']['1|breslow']['reject']:.1f}" == "0.5" and "$0.5\\%$" in TEX, "棄却割合 0.5%")
    lr = [J["null"][f"{w}|logrank"]["reject"] for w in ("1/52", "1/12", "1/4", "1/2", "1")]
    ok(f"{100 * min(lr):.1f}" == "4.5" and f"{100 * max(lr):.1f}" == "4.7" and "$4.5$〜$4.7\\%$" in TEX, "ログランク")
    for w, s in (("1/4", "5.06"), ("1", "5.04")):
        p = J["null_extra"][w]
        ok(f"{100 * p:.2f}" == s and f"${s}\\%$" in TEX and abs(p - .05) < 3 * sqrt(.05 * .95 / 2e5), "追加の確認は偶然の範囲")
    over = {k for k, q in J["null"].items() if abs(q["reject"] - q["predicted"]) > 3 * sqrt(q["predicted"] * (1 - q["predicted"]) / 20000)}
    ok(over == {"1/52|logrank", "1/12|logrank", "1/12|efron"}, "3 MCSE を超えた条件は本文の三つ")
    ok(all(abs(q["diff"] - (q["limit"] - LAM)) <= 3 * q["mcse_diff"] for q in J["beta"].values()), "推定値は幅を足さなくても 3 MCSE 以内")
    ok(set(J["null_extra2"]) == {f"{w}|{k}" for w in ("1/52", "1/12") for k in ("logrank", "efron")}, "2度めの条件")
    for q in J["null_extra2"].values():
        ok(f"{100 * q['reject']:.2f}" == "4.91" and "$4.91\\%$" in TEX, "2度めの棄却割合")
        ok(abs(q["reject"] - q["predicted"]) <= 3 * sqrt(q["predicted"] * (1 - q["predicted"]) / 2e5), "2度めは 3 MCSE 以内")
    near(300 * sqrt(.05 * .95 / 2e5), .15, 5e-3, "20万回の 3 MCSE（ポイント）")
    near(1 - 2 ** (-1 / 12), .06, 5e-3, "1か月の死亡割合 群0")
    near(1 - 2 ** (-1 / 6), .11, 5e-3, "群1")
    near(J["beta"]["1|discrete"]["limit"], log(3), 1e-9, "離散の正確法の極限 log3")
    near(J["beta"]["1|breslow"]["limit"], log(1.5), 1e-9, "ブレスローの極限 log1.5")


# ------------------------------------------------------------ 8.9節
def sec_strata():
    def f(b, k=5, th=3):
        def g(t):
            s0, s1 = (exp(-t), exp(-k * t)), (exp(-th * t), exp(-k * th * t))
            A1, A0 = sum(s1), sum(s0)
            e1, e0 = th * (s1[0] + k * s1[1]), s0[0] + k * s0[1]
            return e1 - (e1 + e0) * A1 * exp(b) / (A1 * exp(b) + A0)
        return quad(g, 0, 60, limit=400)[0]
    near(exp(brentq(f, 0, 3)), 2.25, 5e-3, "層を無視した極限")


# ------------------------------------------------------------ 演習
def ex_A():
    g1, g0 = P("2 3 4+ 8+"), P("5 7 10 13")
    rs = rows(g1, g0)
    ok([(r[1], r[2]) for r in rs] == [(4, 4), (3, 4), (1, 4), (1, 3), (0, 2), (0, 1)], "A1 人数")
    ok(score(Fr(2), rs) == 0, "A1 θ^=2")
    se = 1 / sqrt(info(Fr(2), rs))
    near(1 / se ** 2, .924, 5e-4, "A1 I")
    near(se, 1.04, 5e-4, "A1 SE")
    near(log(2) - 1.96 * se, -1.345, 5e-4, "A1 信頼区間")
    near(log(2) + 1.96 * se, 2.732, 5e-4, "A1 信頼区間")
    near(exp(-1.345), .26, 5e-3, "A1 信頼区間")
    near(exp(2.732), 15.4, .05, "A1 信頼区間")
    H = sum(Fr(1, n1 * 2 + n0) for t, n1, n0, *_ in rs if t <= 5)
    ok(H == Fr(35, 100), "A1 Λ0(5)")
    near(exp(-.35), .705, 5e-4, "A1")
    near(exp(-.7), .497, 5e-4, "A1")
    x, v, ib, cc, ie = tie_stats(4, 4, 2, 0)
    ok((x, v, ib, cc, ie) == (1, Fr(3, 7), Fr(1, 2), Fr(15, 14), Fr(1, 4) + Fr(12, 49)), "A2")
    near(x / ib, 2, 1e-12, "A2")
    near((cc * x) ** 2 / ie, 2.32, 5e-3, "A2")
    near(1 / v, 2.33, 5e-3, "A2")
    near(float(cc ** 2), 1.1480, 5e-5, "A2")
    ok(finite(P("5+ 8+"), P("2 4 9")) == (False, True), "A3(a)")
    ok(finite(P("3 6 9+"), P("4 7+")) == (True, True), "A3(b)")
    ok(finite(P("1 3"), P("4 6 8+")) == (True, False), "A3(c)")
    z = [5, 3, 2, 1]
    ok(all(z[j] == max(z[j:]) for j in range(4)), "A3(d)")


def ex_B():
    b, c = 12, 27
    m = minimize_scalar(lambda x: -(b * x - (b + c) * log(1 + exp(x))))
    near(m.x, log(b / c), 1e-6, "B1")
    se = sqrt(1 / b + 1 / c)
    near(d2(lambda x: -(b * x - (b + c) * log(1 + exp(x))), log(b / c)), 1 / se ** 2, 1e-4, "B1 I")
    near(log(b / c), -.811, 5e-4, "B1")
    near(se, .347, 5e-4, "B1")
    near(1.96 * se, .680, 5e-4, "B1")
    near(exp(log(b / c) - 1.96 * se), .23, 5e-3, "B1")
    near(exp(log(b / c) + 1.96 * se), .88, 5e-3, "B1")
    near((b - c) ** 2 / (b + c), 5.77, 5e-3, "B1")
    near((.811 / .347) ** 2, 5.46, 5e-3, "B1 ワルド")
    # B2
    for h0 in (.01, .3, .9):
        for th in (1.1, 2, 5):
            h1 = 1 - (1 - h0) ** th
            ok(h1 / h0 < th < h1 / (1 - h1) / (h0 / (1 - h0)), "B2 (2)")
    ok(score(Fr(3, 2), [(1, 100, 100, 60, 40)]) == 0, "B2 (3)")
    near(log(.4) / log(.6), 1.79, 5e-3, "B2 (4)")
    near(1 - 2 * .3010, .3980, 1e-9, "B2 付表")
    near(.3980 / .2219, 1.79, 5e-3, "B2 付表の値からの商")
    near(1 - .3010 - .4771, .2219, 1e-9, "B2 付表")
    near(1.79 * log(.6) / log(10), -.397, 5e-4, "B2 検算")
    # B3
    S = lambda age: exp(-.2 * exp(.05 * (age - 60)))
    near(S(60), .819, 5e-4, "B3")
    near(S(74), .668, 5e-4, "B3")
    near(S(46), .905, 5e-4, "B3")
    near(.2 * exp(.7), .4028, 5e-5, "B3")
    near(.2 * exp(-.7), .0993, 5e-5, "B3")
    near(exp(.7), 2.014, 5e-4, "B3")
    near(.2 * exp(-3), .0100, 5e-5, "B3")
    near((S(46) + S(74)) / 2, .787, 5e-4, "B3")
    g = lambda x, a=.5: exp(-a * exp(x))
    near(d2(g, .2), .5 * exp(.2) * (.5 * exp(.2) - 1) * g(.2), 1e-5, "B3 g''")
    # B4
    z, L, T, D = (0, 1, 0, 1), (0, 4, 0, 5), (3, 6, 8, 9), (1, 1, 1, 0)

    def sc(th, trunc):
        s = 0
        for j in range(4):
            if D[j]:
                R = [i for i in range(4) if T[i] >= T[j] and (L[i] < T[j] or not trunc)]
                w = sum(th if z[i] else 1 for i in R)
                s += z[j] - sum(th for i in R if z[i]) / w
        return s
    near(brentq(lambda t: sc(t, True), .01, 10), 1 / sqrt(2), 1e-9, "B4 (2)")
    near(brentq(lambda t: sc(t, False), .01, 10), (sqrt(17) - 1) / 8, 1e-9, "B4 (3)")
    near((sqrt(17) - 1) / 8, .39, 5e-3, "B4 (3)")
    # B5
    for W, ra, rb in ((5., 1., 2.), (9., 4., .5), (7., 1.5, 1.5)):
        p = ra * rb / W * (1 / (W - ra) + 1 / (W - rb))
        e, br = 2 * ra * rb / (W * (W - (ra + rb) / 2)), 2 * ra * rb / W ** 2
        ok(p >= e - 1e-15 and e > br and (abs(p - e) < 1e-15) == (ra == rb), "B5 (2)")
    br, ef, di, av = methods(3, 2, 1, 1)
    near(d1(av, 0), -.225, 1e-6, "B5 (3) P")
    near(d1(ef, 0), -.225, 1e-6, "B5 (3) エフロン")
    near(d1(br, 0), -.2, 1e-6, "B5 (3) ブレスロー")


def ex_C():
    # C1
    sig = lambda th: .5 * quad(lambda u: th * u ** (th - 1) / (th * u ** (th - 1) + 1), 0, 1)[0]
    for th in (.3, .7, 2, 8):
        lam = 1.7
        a1, a0 = lambda t: .5 * exp(-lam * th * t), lambda t: .5 * exp(-lam * t)
        near(quad(lambda t: th * a1(t) * a0(t) / (th * a1(t) + a0(t)) * lam, 0, 40, limit=300)[0], sig(th), 1e-6, "C1 (3)")
        ok(sig(th) < .25, "C1 (4)")
        alt = .25 - quad(lambda u: (th * u ** (th - 1) - 1) ** 2 / (1 + th * u ** (th - 1)), 0, 1, limit=300)[0] / 8
        near(alt, sig(th), 1e-5, "C1 (4) の恒等式")
    near(sig(1), .25, 1e-12, "C1 θ=1")
    near(sig(2), .5 - log(3) / 4, 1e-10, "C1 (5)")
    near(sig(2), .225, 5e-4, "C1 (5)")
    near(4 * sig(2), 2 - log(3), 1e-10, "C1 (5) 4Σ=2-log3")
    ok(sig(2) > 0, "C1 (3) Σ は正")
    near(4 * sig(2), .901, 5e-4, "C1 (5)")
    near(1 / (4 * sig(2)) - 1, .11, 5e-3, "C1 分散の増え方")
    ok(sig(200) < .02, "C1 θ→∞")
    A = np.linalg.inv([[.5, .5], [.5, 1]])
    near(A[0, 0], 4, 1e-12, "C1 (2)")
    # C2：2次元の共変量、同時刻のある表で、逆行列の β の部分を数値で比べる
    Z = np.array([[0, 1.], [1, 0], [1, 1], [0, 0], [2, 1]])
    R, D = [[0, 1, 2, 3, 4], [1, 2, 4]], [[0, 3], [2]]

    def nl(p):
        return -sum(sum(p[j] + Z[i] @ p[2:] for i in D[j]) - np.exp(p[j]) * np.exp(Z[R[j]] @ p[2:]).sum() for j in range(2))
    b = np.array([.4, -.3])
    W = [np.exp(Z[R[j]] @ b).sum() for j in range(2)]
    p = np.concatenate([[log(len(D[j]) / W[j]) for j in range(2)], b])
    e = np.eye(4) * 1e-3
    H = np.array([[(nl(p + x + y) - nl(p + x - y) - nl(p - x + y) + nl(p - x - y)) / 4e-6 for y in e] for x in e])
    I = np.zeros((2, 2))
    for j in range(2):
        q = np.exp(Z[R[j]] @ b) / W[j]
        m = q @ Z[R[j]]
        I += len(D[j]) * ((Z[R[j]].T * q) @ Z[R[j]] - np.outer(m, m))
    ok(np.allclose(np.linalg.inv(H)[2:, 2:], np.linalg.inv(I), rtol=1e-4), "C2 (3)（消去の恒等式。どの β でも、α が最大点なら成り立つ）")
    ok(hyper_mv(2, 2, 3)[1] == Fr(1, 4) and 3 * Fr(4, 16) == Fr(3, 4) and hyper_mv(2, 2, 1)[1] == Fr(1, 4), "C2 検算")
    # C3
    rs = rows(P("12+ 12+ 12+ 12+"), P("1 2 3 5"))
    ok([(r[1], r[2]) for r in rs] == [(4, 4), (4, 3), (4, 2), (4, 1)], "C3 人数")
    near(ell(-40, rs), -log(24), 1e-9, "C3 (1)")
    u, v = float(score(Fr(1), rs)), float(info(Fr(1), rs))
    near(u, -2.538, 5e-4, "C3 U")
    near(v, .877, 5e-4, "C3 I")
    near(u * u, 6.442, 5e-4, "C3")
    near(u * u / v, 7.34, 5e-3, "C3")
    near(2 * (-log(24) - ell(0, rs)), 8.50, 5e-3, "C3 LR")
    near(2 * log(70), 8.50, 5e-3, "C3 LR")
    ok([b * b * float(info(Fr(np.exp(b)), rs)) < 1e-3 for b in (-15, -20)] == [True, True], "C3 (2)")
    ok(comb(8, 4) == 70, "C3 (4)")
    F = lambda t: (1 + t) * (1 + 4 * t / 3) * (1 + 2 * t) * (1 + 4 * t)
    up = brentq(lambda t: 2 * log(F(t)) - chi2.ppf(.95, 1), 0, 1)
    near(up, .31, 5e-3, "C3 (5)")
    ok(abs(2 * (-log(24) - ell(log(up), rs)) - chi2.ppf(.95, 1)) < 1e-9, "C3 (5) 定義から")
    for t, s in ((.31, 6.72), (.32, 7.04), (.315, 6.88)):
        near(F(t), s, 5e-3, "C3 (5)")
    near(exp(1.92), 6.82, 5e-3, "C3 (5)")
    near(chi2.ppf(.99, 1), 6.63, 5e-3, "付表")


for f in (sec_rank, sec_cond, sec_profile, sec_finite, sec_example, sec_ties, sec_sim, sec_strata, ex_A, ex_B, ex_C):
    f()
    print("ok", f.__name__)
print(f"検算 {NCHECK} 件、すべて一致")
