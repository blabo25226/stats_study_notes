"""SV3 第12章の検算。不一致なら非0で終了する。

本文の式をそのまま写すのでなく、同時分布の列挙、同時密度の数値積分、
構成したモデルからの乱数などの別の道で確かめる。
"""
import itertools
import math
from fractions import Fraction as Fr

import numpy as np
from scipy.integrate import dblquad, quad
from scipy.optimize import brentq

INF = 10**9
rng = np.random.default_rng(12)


def close(a, b, tol=1e-9):
    assert abs(float(a) - float(b)) <= tol, (float(a), float(b))


def observed(joint):
    """joint: {(t,c): p} から (x,delta) の分布。"""
    out = {}
    for (t, c), p in joint.items():
        k = (min(t, c), int(t <= c))
        out[k] = out.get(k, 0) + p
    return out


# ---- (1) 上下界：乱数で作った離散の同時分布と、本文の構成 ----
def check_bounds():
    vals = [1, 2, 3, INF]
    for _ in range(300):
        keys = list(itertools.product(vals, vals))
        w = rng.integers(0, 5, len(keys))
        if w.sum() == 0:
            continue
        joint = {k: Fr(int(x), int(w.sum())) for k, x in zip(keys, w) if x}
        obs = observed(joint)
        for t in (1, 2, 3):
            st = sum(p for (a, _), p in joint.items() if a > t)
            pi = sum(p for (x, d), p in obs.items() if x > t)
            df0 = obs.get((t, 0), 0)
            f1 = sum(p for (x, d), p in obs.items() if x <= t and d == 1)
            f0before = sum(p for (x, d), p in obs.items() if x < t and d == 0)
            assert pi + df0 <= st <= 1 - f1
            assert (1 - f1) - (pi + df0) == f0before
            # 下の端と上の端の構成（T' は整数の間の値でもよい）
            lo, up = {}, {}
            for (x, d), p in obs.items():
                if d == 1:
                    kl = ku = (x, INF)
                else:
                    kl = (t if x < t else INF, x)
                    ku = (INF, x)
                lo[kl] = lo.get(kl, 0) + p
                up[ku] = up.get(ku, 0) + p
            assert observed(lo) == obs and observed(up) == obs
            assert sum(p for (a, _), p in lo.items() if a > t) == pi + df0
            assert sum(p for (a, _), p in up.items() if a > t) == 1 - f1


# ---- (2) 離散時間の独立な組（演習 C2） ----
def check_discrete_indep():
    vals = [1, 2, 3, INF]
    for _ in range(300):
        keys = list(itertools.product(vals, vals))
        w = rng.integers(0, 4, len(keys))
        if w.sum() == 0:
            continue
        obs = observed({k: Fr(int(x), int(w.sum())) for k, x in zip(keys, w) if x})
        pt, pc, st, sc = {}, {}, Fr(1), Fr(1)
        for t in (1, 2, 3):
            y = sum(p for (x, d), p in obs.items() if x >= t)
            d, e = obs.get((t, 1), 0), obs.get((t, 0), 0)
            h = d / y if y else Fr(0)
            g = e / (y - d) if y - d else Fr(0)
            pt[t], pc[t] = st * h, sc * g
            st, sc = st * (1 - h), sc * (1 - g)
        pt[INF], pc[INF] = st, sc
        ind = {(a, b): pt[a] * pc[b] for a in vals for b in vals if pt[a] * pc[b]}
        assert observed(ind) == {k: v for k, v in obs.items() if v}


# ---- (3) コピュラ ----
def copula_density(u, v, th):
    lu, lv = math.log(u), math.log(v)
    m = max(-th * lu, -th * lv)
    lg = m + math.log(math.exp(-th * lu - m) + math.exp(-th * lv - m) - math.exp(-m))
    return (1 + th) * math.exp((-th - 1) * (lu + lv) + (-1 / th - 2) * lg)


def check_copula():
    th, a, b, t = 2.0, 0.2, 0.1, 5.0

    # T=-log(U)/a, C=-log(V)/b。コピュラの密度の2重積分で pi と F1' を作り、式で S_T に戻す
    def pi(x):
        return dblquad(lambda v, u: copula_density(u, v, th), 1e-9, math.exp(-a * x),
                       1e-9, math.exp(-b * x), epsabs=1e-9, epsrel=1e-9)[0]

    def f1dens(s):
        u = math.exp(-a * s)
        return a * u * quad(lambda v: copula_density(u, v, th), 0, math.exp(-b * s), epsabs=1e-12, limit=200)[0]

    nodes, weights = np.polynomial.legendre.leggauss(16)
    H = sum(w * t / 2 * f1dens(u) * pi(u) ** (-th - 1) for u, w in zip((nodes + 1) * t / 2, weights))
    close((1 + th * H) ** (-1 / th), math.exp(-a * t), 2e-4)
    # 反例：同じ観測に theta=0 と 2 を当てる
    lam = a + b
    f1 = lambda u: a * math.exp(-lam * u)
    for theta, val in ((2.0, 0.2699), (1e-6, math.exp(-1))):
        H = quad(lambda u: math.exp(lam * u * (theta + 1)) * f1(u), 0, t)[0]
        close((1 + theta * H) ** (-1 / theta), val, 5e-5)
    # theta を大きくすると pi へ（対数で計算）
    prev = None
    for theta in (10, 50, 250):
        logint = theta * lam * t + math.log((a / lam) * (1 - math.exp(-theta * lam * t)) / theta)
        s = math.exp(-np.logaddexp(0, math.log(theta) + logint) / theta)
        assert s >= math.exp(-lam * t)
        assert prev is None or s < prev
        prev = s
    close(prev, math.exp(-lam * t), 0.01)
    # 演習 C1（ガンベル）：同時生存関数を差分で微分して F1' に戻る
    beta, a, b = 2.5, 0.3, 0.2
    lam = a + b
    rt, rc = a ** (1 / beta) * lam ** (1 - 1 / beta), b ** (1 / beta) * lam ** (1 - 1 / beta)
    S = lambda s, c: math.exp(-((rt * s) ** beta + (rc * c) ** beta) ** (1 / beta))
    for u in (0.5, 2.0, 4.0):
        close(S(u, u), math.exp(-lam * u), 1e-12)
        h = 1e-5
        close(-(S(u + h, u) - S(u - h, u)) / (2 * h), a * math.exp(-lam * u), 1e-8)
    # 4人の例題
    X, D = [1, 2, 3, 4], [1, 0, 1, 0]
    risk = lambda x: sum(v >= x for v in X) / 4
    H = sum(risk(x) ** -2 for x, d in zip(X, D) if d and x <= 3) / 4
    close(1 / (1 + H), 4 / 9)
    # 演習 A2：a=b の指数で pi=1/2 となる時点
    a = 0.4
    t1 = math.log(2) / (2 * a)
    H = quad(lambda u: math.exp(2 * a * u * 2) * a * math.exp(-2 * a * u), 0, t1)[0]
    close(1 / (1 + H), 2 / 3)


# ---- (4) Delta の式 ----
def check_delta():
    # 時間とともに増える率 0.1*t のイベント、打ち切りは指数と t=2 の原子
    LamT = lambda u: 0.05 * u * u
    t = 4.0
    n = 400000
    r = np.random.default_rng(5)
    # 独立なモデルから観測を作る
    T = np.sqrt(r.exponential(size=n) / 0.05)
    C = np.where(r.random(n) < 0.3, 2.0, r.exponential(size=n) / 0.15)
    X, dlt = np.minimum(T, C), T <= C
    for D in (0.0, 0.5, 1.0, 3.0):
        E = r.exponential(size=n)
        Tstar = X.copy()
        m = ~dlt
        if D == 0:
            Tstar[m] = np.inf
        else:
            Tstar[m] = np.sqrt(X[m] ** 2 + E[m] / D / 0.05)  # 逆関数法
        # 式（Λ# は真の値、F0 は経験分布）
        sel = m & (X <= t)
        formula = np.mean(X > t) + np.sum(np.exp(-D * (LamT(t) - LamT(X[sel])))) / n
        close(np.mean(Tstar > t), formula, 0.004)
        if D == 1.0:
            close(formula, math.exp(-LamT(t)), 0.004)
    # 閉じた形と単調性、端
    a, b, t = 0.2, 0.1, 5.0
    lam = a + b

    def sd(D):
        return math.exp(-lam * t) + quad(lambda u: math.exp(-D * a * (t - u)) * b * math.exp(-lam * u), 0, t)[0]

    grid = [sd(D) for D in (0, 0.5, 1, 1.5, 2, 4, 16, 200)]
    assert all(x > y for x, y in zip(grid, grid[1:]))
    close(grid[0], 1 - a / lam * (1 - math.exp(-lam * t)))
    close(grid[2], math.exp(-a * t))
    close(grid[3], math.exp(-1.5) * 1.5)
    close(grid[4], 2 * math.exp(-1.5) - math.exp(-2))
    close(sd(20000), math.exp(-lam * t), 1e-4)
    # 直前にイベントがない場合の極限（イベントは (0,1] だけ、打ち切りは (0,3] に一様）
    Lam = lambda u: 0.5 * min(u, 1)
    f0 = lambda u: 0.1
    lim = quad(lambda u: math.exp(-1e6 * (Lam(3) - Lam(u))) * f0(u), 0, 3, points=[1])[0]
    close(lim, 0.1 * 2, 1e-4)


# ---- (5) ひっくり返る点 ----
def sd_exp(D, a, b, t=5.0):
    lam = a + b
    return math.exp(-lam * t) + quad(lambda u: math.exp(-D * a * (t - u)) * b * math.exp(-lam * u), 0, t)[0]


def check_tip():
    s0 = sd_exp(1, 0.13, 0.05)
    close(s0, 0.522, 5e-4)
    close(sd_exp(1, 0.1, 0.15), 0.607, 5e-4)
    star = brentq(lambda D: sd_exp(D, 0.1, 0.15) - s0, 0, 100)
    close(star, 2.14, 5e-3)
    g = [brentq(lambda D: sd_exp(D, 0.1, 0.15) - sd_exp(d0, 0.13, 0.05), 0, 100) for d0 in (0.5, 1, 1.5, 2)]
    assert all(x < y for x, y in zip(g, g[1:]))
    # 演習 B4
    D = brentq(lambda D: 0.3 + 0.2 * 0.5**D - 0.36, 0, 50)
    close(D, 1.74, 5e-3)


# ---- (6) IPCW：3時点の全列挙（共変量が時間とともに変わる） ----
def enumerate_world(cens):
    """U（測れないことがある）, L1, L2, L3, T, C の全列挙。cens(t,U,Lbar) は打ち切り確率。"""
    F = Fr
    world = []
    for U in (0, 1):
        for L1, L2, L3 in itertools.product((0, 1), repeat=3):
            pl = F(1, 2) * F(1, 2)  # U, L1
            stay = F(3, 4)
            pl *= stay if L2 == L1 else 1 - stay
            pl *= stay if L3 == L2 else 1 - stay
            L = (L1, L2, L3)
            haz = [F(1, 10) + F(2, 10) * L[i] + F(1, 10) * U for i in range(3)]
            pT, s = {}, F(1)
            for i in range(3):
                pT[i + 1] = s * haz[i]
                s *= 1 - haz[i]
            pT[INF] = s
            for T, pt in pT.items():
                # 打ち切り（各時点の最後）
                s = F(1)
                for t in (1, 2, 3):
                    c = cens(t, U, L[:t])
                    world.append((U, L, T, t, pl * pt * s * c))
                    s *= 1 - c
                world.append((U, L, T, INF, pl * pt * s))
    return world


def check_ipcw():
    cens = lambda t, U, Lb: Fr(1, 10) + Fr(4, 10) * Lb[-1] + Fr(1, 10) * (t - 1) * Lb[0]
    w = enumerate_world(cens)
    assert sum(r[-1] for r in w) == 1
    for t in (1, 2, 3):
        truth = sum(p for *_, T, C, p in w if T > t)
        num = Fr(0)
        ev = Fr(0)
        for U, L, T, C, p in w:
            W = Fr(1)
            for s in range(1, t + 1):
                if s == t:
                    Wprev = W
                W /= 1 - cens(s, U, L[:s])
            if min(T, C) > t:
                num += p * W
            if T == t and C >= t:
                ev += p * Wprev
        assert num == truth
        assert ev == sum(p for *_, T, C, p in w if T == t)
    # (H2) を破る：打ち切りが測れない U に依存し、L だけで重みを作る
    cens2 = lambda t, U, Lb: Fr(1, 10) + Fr(5, 10) * U
    w = enumerate_world(cens2)
    t = 2
    truth = sum(p for *_, T, C, p in w if T > t)
    num = Fr(0)
    for U, L, T, C, p in w:
        if min(T, C) > t:
            W = Fr(1)
            for s in (1, 2):
                risk = [(q, CC) for _, LL, TT, CC, q in w if LL[:s] == L[:s] and TT > s and CC >= s]
                chat = sum(q for q, CC in risk if CC == s) / sum(q for q, _ in risk)
                W /= 1 - chat
            num += p * W
    assert num != truth


# ---- 反例 12.2, 12.15, 12.17 と演習 A1, B1, B3：潜在の型の全列挙 ----
def two_types(h_sick, h_well, c_by_type, p_sick=Fr(1, 2)):
    """(U, T, C, p)。C は時刻1のイベントの後だけ。"""
    out = []
    for U, pu, h in ((1, p_sick, h_sick), (0, 1 - p_sick, h_well)):
        pT = {1: h[0], 2: (1 - h[0]) * h[1], INF: (1 - h[0]) * (1 - h[1])}
        for T, pt in pT.items():
            c = c_by_type[U]
            out.append((U, T, 1, pu * pt * c))
            out.append((U, T, INF, pu * pt * (1 - c)))
    return out


def km2(w):
    y1 = sum(p for _, T, C, p in w)
    d1 = sum(p for _, T, C, p in w if T == 1)
    y2 = sum(p for _, T, C, p in w if T >= 2 and C >= 2)
    d2 = sum(p for _, T, C, p in w if T == 2 and C >= 2)
    return (1 - d1 / y1) * (1 - d2 / y2), d1, y2, d2


def check_counterexamples():
    F = lambda x: Fr(x).limit_denominator(1000)
    sick, well = (F(0.2), F(0.4)), (F(0.1), F(0.1))
    w = two_types(sick, well, {1: F(0.6), 0: Fr(0)})
    truth = sum(p for _, T, C, p in w if T > 2)
    assert truth == F(0.645)
    km, d1, y2, d2 = km2(w)
    assert d1 == F(0.15) and y2 == F(0.61) and d2 == F(0.109)
    close(km, 0.698, 5e-4)
    pi2 = sum(p for _, T, C, p in w if min(T, C) > 2)
    f12 = sum(p for _, T, C, p in w if min(T, C) <= 2 and T <= C)
    assert pi2 == F(0.501) and 1 - f12 == F(0.741)
    # 反例 12.15：L は U の不完全な指標
    joint = {(1, 1): Fr(4, 10), (0, 1): Fr(1, 10), (1, 0): Fr(1, 10), (0, 0): Fr(4, 10)}  # (U,L)
    total = Fr(0)
    for l, expect in ((1, 0.594), (0, 0.770)):
        # L=l の下の分布：P(U|L=l)=2*joint、型を与えた確率は p/P(U)=2p
        atoms = [(U, T, C, (2 * joint[(U, l)]) * (2 * p)) for U, T, C, p in w]
        assert sum(p for *_, p in atoms) == 1
        pT1 = sum(p for _, T, C, p in atoms if T > 1)
        c1 = sum(p for _, T, C, p in atoms if T > 1 and C == 1) / pT1
        val = sum(p for _, T, C, p in atoms if min(T, C) > 2) / (1 - c1)
        close(val, expect, 5e-4)
        total += val / 2
    close(total, 0.682, 5e-4)
    # 反例 12.17
    wb = two_types(sick, well, {1: Fr(24, 85), 0: Fr(24, 85)})
    # B群は「T>1 の後の打ち切り」の割合で比べる
    cut = lambda ww: sum(p for _, T, C, p in ww if C == 1 and T > 1)
    assert cut(w) == cut(wb) == F(0.24)
    assert km2(wb)[0] == truth
    # 演習 B1
    w = two_types((F(0.3), F(0.5)), (F(0.1), F(0.2)), {1: F(0.5), 0: Fr(0)})
    assert sum(p for _, T, C, p in w if T > 2) == F(0.535)
    km, d1, y2, d2 = km2(w)
    assert d1 == F(0.2) and y2 == F(0.625) and d2 == F(0.1775)
    close(km, 0.573, 5e-4)
    assert sum(p for _, T, C, p in w if min(T, C) > 2) == F(0.4475)
    assert sum(p for _, T, C, p in w if min(T, C) <= 2 and T <= C) == F(0.3775)
    # 演習 B3：人数の表を1人ずつ展開
    people = []  # (L, X, delta)
    for L, e1, c1, e2 in ((0, 10, 0, 9), (1, 20, 40, 16)):
        rest = 100 - e1 - c1 - e2
        people += [(L, 1, 1)] * e1 + [(L, 1, 0)] * c1 + [(L, 2, 1)] * e2 + [(L, 3, 0)] * rest
    assert len(people) == 200
    km = Fr(1)
    for t in (1, 2):
        y = sum(x >= t for _, x, _ in people)
        d = sum(x == t and dd for _, x, dd in people)
        km *= 1 - Fr(d, y)
    close(km, 0.687, 5e-4)
    cw = {0: Fr(0), 1: Fr(40, 80)}
    ipcw = sum(Fr(1) / (1 - cw[L]) for L, x, d in people if x == 3) / 200
    assert ipcw == Fr(129, 200)


if __name__ == "__main__":
    for f in (check_bounds, check_discrete_indep, check_copula, check_delta, check_tip,
              check_ipcw, check_counterexamples):
        f()
        print("OK", f.__name__)
