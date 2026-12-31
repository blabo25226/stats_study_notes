"""第15章の数値・反例・恒等式の検算。不一致なら assert で非0終了する。

本文の式を写すだけでなく、別の方法（全列挙、吸収マルコフ連鎖の連立一次方程式、多変量正規の
数値積分）でも同じ値になることを確かめる。乱数の実験は sim_ch15.py。
"""
import itertools
import math
import re
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr
from scipy.stats import multivariate_normal, norm

ALPHA = 0.025
Z = float(norm.isf(ALPHA))
T = 0.5
_X, _W = np.polynomial.legendre.leggauss(400)


def phi(v):
    return np.exp(-0.5 * v * v) / math.sqrt(2 * math.pi)


def quad(f, lo, hi):
    u = (lo + hi) / 2 + (hi - lo) / 2 * _X
    return float(np.sum((hi - lo) / 2 * _W * f(u)))


def bvn(h, k, r):
    """P(Z1<=h, Z2<=k)、相関 r（|r|<1）。"""
    return quad(lambda u: phi(u) * ndtr((k - r * u) / math.sqrt(1 - r * r)), -12.0, min(h, 12.0))


_B = {}


def bounds(kind):
    """2回、t=1/2、片側 0.025 の境界。naive は両方とも z。"""
    if kind not in _B:
        if kind == "naive":
            _B[kind] = (Z, Z)
        else:
            def level(c):
                c1, c2 = (c, c) if kind == "pocock" else (c / math.sqrt(T), c)
                return 1 - bvn(c1, c2, math.sqrt(T)) - ALPHA
            c = brentq(level, 1.6, 3.5, xtol=1e-12)
            _B[kind] = (c, c) if kind == "pocock" else (c / math.sqrt(T), c)
    return _B[kind]


# 表15.1（列は rho=0, 0.5, 0.8, 1）
TABLE = {"pocock": {0: ".0006 .0053 .0131 .0250", 1: ".0037 .0163 .0292 .0352",
                    2: ".0116 .0258 .0302 .0279", 3: ".0203 .0273 .0266 .0254",
                    4: ".0242 .0260 .0252 .0250"},
         "obf": {0: ".0006 .0049 .0118 .0250", 1: ".0042 .0162 .0274 .0364",
                 2: ".0128 .0260 .0324 .0340", 3: ".0212 .0285 .0298 .0274",
                 4: ".0245 .0274 .0263 .0253"}}


def alpha2(vth, rho, c, d=(Z, Z)):
    """主要のドリフト vth、副次が帰無のときの副次の棄却確率（本文の式 eq:15-alpha2）。"""
    (c1, c2), (d1, d2) = c, d
    m = vth * math.sqrt(T)
    first = bvn(m - c1, -d1, rho)

    def integrand(e):
        pa = ndtr((c1 - m - math.sqrt(T) * e) / math.sqrt(1 - T))
        pb = ndtr((rho * e - d2) / math.sqrt(1 - rho * rho))
        return phi(e) * pa * pb

    lo = max(c2 - vth, -12.0)
    return first + quad(integrand, lo, max(lo, 0) + 12)


def alpha2_rho1(vth, c):
    """rho=1（2項目が同じ統計量）のとき。"""
    c1, c2 = c
    a1, a2 = c1 - vth * math.sqrt(T), c2 - vth
    r = math.sqrt(T)
    first = 1 - ndtr(max(Z, a1))
    second = quad(lambda u: phi(u) * ndtr((r * u - max(Z, a2)) / math.sqrt(1 - T)), -12.0, min(a1, 12.0))
    return float(first + second)


# ---------- グラフの更新 ----------
def update(w, g, j, I):
    """残りの添字集合 I から j を外す（本文の更新の式）。"""
    J = [l for l in I if l != j]
    nw = {l: w[l] + w[j] * g[l_j] for l, l_j in ((l, (j, l)) for l in J)}
    ng = {}
    for l in J:
        for m in J:
            if l == m:
                ng[(l, m)] = 0.0
                continue
            den = 1 - g[(l, j)] * g[(j, l)]
            ng[(l, m)] = 0.0 if den < 1e-12 else (g[(l, m)] + g[(l, j)] * g[(j, m)]) / den
    return nw, ng


def chain_weights(w0, G, I):
    """I へ最初に入る点の分布を、吸収連鎖の道の和（十分長い反復）で求める。"""
    M = len(w0)
    out = [i for i in range(M) if i not in I]
    mass = np.array(w0, float)
    hit = np.zeros(M)
    for _ in range(4000):
        hit[list(I)] += mass[list(I)]
        mass[list(I)] = 0
        if not out or mass.sum() < 1e-15:
            break
        mass = mass @ G
    return {i: float(hit[i]) for i in I}


def random_graph(rng, m):
    w = rng.dirichlet(np.ones(m + 1))[:m]
    G = np.zeros((m, m))
    for j in range(m):
        others = [l for l in range(m) if l != j]
        G[j, others] = rng.dirichlet(np.ones(m))[: m - 1]
    return w, G


def weights_by_order(w0, G, R):
    m = len(w0)
    I = list(range(m))
    w = {i: float(w0[i]) for i in I}
    g = {(a, b): float(G[a][b]) for a in I for b in I}
    for j in R:
        w, g = update(w, g, j, I)
        I = [i for i in I if i != j]
    return w, g, I


def check_order_independence():
    rng = np.random.default_rng(1)
    cases = [random_graph(rng, 4) for _ in range(20)]
    # g_{12}g_{21}=1 の場合と、固定順序
    cases.append((np.array([1 / 3] * 3), np.array([[0, 1, 0], [1, 0, 0], [0.5, 0.5, 0]])))
    cases.append((np.array([0.5, 0.5, 0, 0]),
                  np.array([[0, .5, .5, 0], [.5, 0, 0, .5], [0, 1, 0, 0], [1, 0, 0, 0]])))
    for w0, G in cases:
        m = len(w0)
        full = {}
        for k in range(m):
            for R in itertools.combinations(range(m), k):
                I = [i for i in range(m) if i not in R]
                ref = chain_weights(w0, G, I)
                for order in itertools.permutations(R):
                    w, _, _ = weights_by_order(w0, G, order)
                    for i in I:
                        assert abs(w[i] - ref[i]) < 1e-9, (order, i, w[i], ref[i])
                full[frozenset(I)] = ref
        for I, wI in full.items():
            assert sum(wI.values()) <= 1 + 1e-9
            for J, wJ in full.items():
                if J < I:
                    assert all(wJ[j] >= wI[j] - 1e-9 for j in J)


def sequential(p, w_of, alpha, pick=min):
    I = set(range(len(p)))
    while I:
        w = w_of(frozenset(I))
        cand = [j for j in I if w[j] > 1e-12 and p[j] <= alpha * w[j] + 1e-15]
        if not cand:
            break
        I.remove(pick(cand))
    return set(range(len(p))) - I


def closed(p, w_of, alpha):
    m = len(p)
    sets = [frozenset(c) for k in range(1, m + 1) for c in itertools.combinations(range(m), k)]
    rej = {I: any(w_of(I)[j] > 1e-12 and p[j] <= alpha * w_of(I)[j] + 1e-15 for j in I)
           for I in sets}
    return {i for i in range(m) if all(rej[I] for I in sets if i in I)}


def check_shortcut():
    rng = np.random.default_rng(2)
    for _ in range(300):
        w0, G = random_graph(rng, 4)
        w_of = lambda I: chain_weights(w0, G, sorted(I))  # noqa: E731
        p = rng.random(4) ** 3 * 0.2
        ref = closed(p, w_of, ALPHA)
        assert sequential(p, w_of, ALPHA, min) == ref == sequential(p, w_of, ALPHA, max)
    # 重み0の仮説は p=0 でも流れてくるまで棄却しない（固定順序）
    fo = lambda I: {j: float(j == min(I)) for j in I}  # noqa: E731
    assert sequential([0.5, 0.0], fo, ALPHA) == set() == closed([0.5, 0.0], fo, ALPHA)
    # 単調性を外した例（2仮説）
    table = {frozenset({0, 1}): {0: .5, 1: .5}, frozenset({0}): {0: .25}, frozenset({1}): {1: 1.0}}
    p = [0.010, 0.9]
    assert sequential(p, table.__getitem__, ALPHA) == {0}
    assert closed(p, table.__getitem__, ALPHA) == set()


def check_trace_example():
    """本文の4仮説の数値例。"""
    w0 = [0.5, 0.5, 0, 0]
    G = np.array([[0, .5, .5, 0], [.5, 0, 0, .5], [0, 1, 0, 0], [1, 0, 0, 0]])
    w, g, I = weights_by_order(w0, G, [0])
    assert np.allclose([w[1], w[2], w[3]], [0.75, 0.25, 0])
    assert np.allclose([g[(1, 2)], g[(1, 3)], g[(2, 1)], g[(2, 3)], g[(3, 1)], g[(3, 2)]],
                       [1 / 3, 2 / 3, 1, 0, .5, .5])
    w, g, I = weights_by_order(w0, G, [0, 2])
    assert np.allclose([w[1], w[3]], [1, 0]) and np.allclose([g[(1, 3)], g[(3, 1)]], [1, 1])
    w, g, I = weights_by_order(w0, G, [0, 2, 1])
    assert np.allclose(w[3], 1)
    p = [0.006, 0.022, 0.004, 0.020]
    w_of = lambda I: chain_weights(w0, G, sorted(I))  # noqa: E731
    assert closed(p, w_of, ALPHA) == {0, 1, 2, 3}
    holm = lambda I: {j: 1 / len(I) for j in I}  # noqa: E731
    assert closed(p, holm, ALPHA) == {0, 2}
    # ホルムと固定順序がグラフの特別な場合
    m = 4
    H = (np.ones((m, m)) - np.eye(m)) / (m - 1)
    F = np.eye(m, k=1)
    for k in range(1, m + 1):
        for I in itertools.combinations(range(m), k):
            a = chain_weights([1 / m] * m, H, I)
            b = chain_weights([1, 0, 0, 0], F, I)
            assert all(abs(a[i] - 1 / k) < 1e-9 for i in I)
            assert all(abs(b[i] - (i == min(I))) < 1e-12 for i in I)


def check_weak_control():
    """全体の検定 (Z1+Z2+Z3)/sqrt3>=z のあと、各 Z_i>=z。theta=(0,0,d)。"""
    def fwer(d):
        u = np.linspace(-9, 9, 1801)
        du = u[1] - u[0]
        a, b = np.meshgrid(u, u, indexing="ij")
        # 格子の端の誤差を避けるため、z をまたぐ区間に分けて Gauss 積分する
        total = 0.0
        for lo1, hi1, lo2, hi2 in ((Z, 10, -10, 10), (-10, Z, Z, 10)):
            x1 = (lo1 + hi1) / 2 + (hi1 - lo1) / 2 * _X
            x2 = (lo2 + hi2) / 2 + (hi2 - lo2) / 2 * _X
            w1 = (hi1 - lo1) / 2 * _W
            w2 = (hi2 - lo2) / 2 * _W
            P, Q = np.meshgrid(x1, x2, indexing="ij")
            f = phi(P) * phi(Q) * ndtr(d - (math.sqrt(3) * Z - P - Q))
            total += float(w1 @ f @ w2)
        return total
    limit = 1 - (1 - ALPHA) ** 2
    vals = {d: fwer(d) for d in (0, 2, 4, 6, 8)}
    print("weak control only:", {k: round(v, 4) for k, v in vals.items()}, "limit", round(limit, 6))
    assert vals[0] <= ALPHA and vals[4] > ALPHA and abs(vals[8] - limit) < 1e-3
    assert (f"{vals[2]:.3f}", f"{vals[4]:.3f}") == ("0.036", "0.048")
    assert abs(limit - 0.049375) < 1e-12


def check_simes():
    # 入れ替えの反例: p1 一様、p2=T(p1)
    a = ALPHA

    def tmap(u):
        out = np.where(u <= a / 2, 1 - u, u)
        out = np.where((u > a / 2) & (u <= a), 1.5 * a - u, out)
        out = np.where((u > a) & (u <= 1 - a / 2), 1 + a / 2 - u, out)
        return np.where(u > 1 - a / 2, 1 - u, out)

    u = (np.arange(4_000_000) + 0.5) / 4_000_000
    v = tmap(u)
    hist = np.histogram(v, bins=200, range=(0, 1))[0] / len(u)
    assert np.allclose(hist, 1 / 200, atol=2e-6)
    assert np.allclose(tmap(v), u, atol=1e-12)
    rate = np.mean((np.minimum(u, v) <= a / 2) | (np.maximum(u, v) <= a))
    assert abs(rate - 1.5 * a) < 2e-6, rate
    print("Simes involution:", round(float(rate), 6))

    # 片側の2変量正規
    def simes_bvn(r):
        z1, z2 = Z, float(norm.isf(a / 2))
        upper = lambda h, k: bvn(-h, -k, r)  # noqa: E731
        return 2 * (a / 2) - upper(z2, z2) + (upper(z1, z1) - 2 * upper(z1, z2) + upper(z2, z2))
    vals = {r: simes_bvn(r) for r in (-0.5, 0.0, 0.5)}
    print("Simes bvn:", {k: round(v, 6) for k, v in vals.items()})
    assert abs(vals[0.0] - a) < 1e-10 and vals[0.5] < a < vals[-0.5]
    lib = multivariate_normal(mean=[0, 0], cov=[[1, -0.5], [-0.5, 1]])
    z2 = float(norm.isf(a / 2))
    cdf = lambda h, k: float(lib.cdf([-h, -k]))  # noqa: E731
    other = a - cdf(z2, z2) + cdf(Z, Z) - 2 * cdf(Z, z2) + cdf(z2, z2)
    assert abs(other - vals[-0.5]) < 2e-5


def check_group_sequential():
    cP, cO = bounds("pocock"), bounds("obf")
    print("bounds pocock", [round(v, 4) for v in cP], "obf", [round(v, 4) for v in cO])
    assert abs(cP[0] - 2.1783) < 1e-4 and abs(cO[0] - 2.7965) < 1e-4 and abs(cO[1] - 1.9774) < 1e-4
    # 多変量正規の別の計算で alpha2 を照合
    for c, vth, rho in ((cP, 1.0, 0.8), (cO, 2.0, 0.5)):
        r = math.sqrt(T)
        # 順に (Z11, Z12, Z21, Z22)
        cov = np.array([[1, r, rho, rho * r], [r, 1, rho * r, rho],
                        [rho, rho * r, 1, r], [rho * r, rho, r, 1]])
        mean = np.array([vth * r, vth, 0, 0])

        def upper(idx, lows, highs):
            return float(multivariate_normal.cdf(
                np.array(highs, float), mean=mean[idx], cov=cov[np.ix_(idx, idx)],
                lower_limit=np.array(lows, float), maxpts=1_000_000, abseps=1e-6, releps=1e-6))

        big = 40.0
        first = upper([0, 2], [c[0], Z], [big, big])
        second = upper([0, 1, 3], [-big, c[1], Z], [c[0], big, big])
        assert abs(first + second - alpha2(vth, rho, c)) < 5e-5
    print("alpha2 table (rows: vth, cols: rho=0,0.5,0.8,0.9,1)")
    for name, c in (("pocock", cP), ("obf", cO)):
        for vth in (0, 1, 2, 3, 4):
            row = [alpha2(vth, r, c) for r in (0, 0.5, 0.8, 0.9)] + [alpha2_rho1(vth, c)]
            print(name, vth, [f"{v:.4f}" for v in row])
            got = " ".join(f"{v:.4f}"[1:] for v in (row[0], row[1], row[2], row[4]))
            assert got == TABLE[name][vth], (name, vth, got)
    # 過誤が最大になる点で中間で主要が越える確率
    grid = np.linspace(-0.5, 6, 1301)
    for name, c in (("pocock", cP), ("obf", cO)):
        at = []
        for rho in (0.5, 0.8, 0.9, 1):
            fun = (lambda v: alpha2_rho1(v, c)) if rho == 1 else (lambda v: alpha2(v, rho, c))
            best = grid[int(np.argmax([fun(v) for v in grid]))]
            at.append(float(1 - ndtr(c[0] - best * math.sqrt(T))))
        print("crossing at max", name, [round(v, 3) for v in at])
        assert at[0] > at[1] > at[2] > at[3] and abs(at[3] - ALPHA) < 2e-3
        assert f"{at[0]:.2f}" == {"pocock": "0.40", "obf": "0.25"}[name]
        assert all(alpha2(3.0, r, c) > ALPHA for r in (0.5, 0.8)) and alpha2_rho1(3.0, c) > ALPHA
        assert 1 - bvn(c[0] - 3 * math.sqrt(T), c[1] - 3, math.sqrt(T)) > 0.8
    for name, c in (("pocock", cP), ("obf", cO)):
        grid = np.linspace(-1, 7, 401)
        for rho in (-0.8, -0.5, 0.0):
            assert max(alpha2(v, rho, c) for v in grid) <= ALPHA + 1e-9
        for rho in (0.3, 0.5, 0.8, 0.9):
            vals = [alpha2(v, rho, c) for v in grid]
            i = int(np.argmax(vals))
            print("max", name, rho, round(vals[i], 4), "at", round(float(grid[i]), 2))
            assert vals[i] > ALPHA
        # 独自の境界
        for dk in ("pocock", "obf"):
            for rho in (-0.5, 0.5, 0.9, 0.999):
                assert max(alpha2(v, rho, c, bounds(dk)) for v in grid) <= ALPHA + 1e-7
    # rho=0 の恒等式 alpha2 = alpha * P(主要を棄却)
    for vth in (0.0, 1.5, 3.0):
        power = 1 - bvn(cP[0] - vth * math.sqrt(T), cP[1] - vth, math.sqrt(T))
        assert abs(alpha2(vth, 0.0, cP) - ALPHA * power) < 1e-10
    # rho=1 の最大
    top = 1 - bvn(Z, Z, math.sqrt(T))
    for c in (cP, cO):
        v0 = (c[0] - Z) / math.sqrt(T)
        assert c[1] - v0 <= Z
        assert abs(alpha2_rho1(v0, c) - top) < 1e-10
        assert all(alpha2_rho1(v, c) <= top + 1e-10 for v in np.linspace(-2, 8, 1001))
        print("rho=1 peak at", round(v0, 4), "value", round(top, 4))
    # 検出力（本文の説明に使う）
    for c in (cP, cO):
        print("power at vth=3.24:", round(1 - bvn(c[0] - 3.24 * math.sqrt(T), c[1] - 3.24, math.sqrt(T)), 3))
    # 図の座標
    xs = [0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3, 3.5, 4, 5]
    tex = (Path(__file__).resolve().parent.parent / "parts" / "ch15.tex").read_text(encoding="utf-8")
    curves = [lambda x: alpha2_rho1(x, cP), lambda x: alpha2(x, 0.8, cP),
              lambda x: alpha2(x, 0.5, cP), lambda x: alpha2(x, 0.8, cP, cP)]
    plots = [ln for ln in tex.splitlines() if ln.startswith(r"\addplot[") and "black,dashed" not in ln]
    assert len(plots) == len(curves)
    for line, fun in zip(plots, curves):
        pts = re.findall(r"\(([\d.]+),([\d.]+)\)", line)
        assert len(pts) >= 13
        for x, y in pts:
            assert f"{fun(float(x)):.4f}" == f"{float(y):.4f}", (x, y, fun(float(x)))
    print("fig rho=1", " ".join(f"({x},{alpha2_rho1(x, cP):.4f})" for x in xs))
    print("fig rho=1 peak", round((cP[0] - Z) / math.sqrt(T), 3))
    for rho in (0.8, 0.5, 0.0):
        print("fig", rho, " ".join(f"({x},{alpha2(x, rho, cP):.4f})" for x in xs))
    print("fig own 0.8", " ".join(f"({x},{alpha2(x, 0.8, cP, cP):.4f})" for x in xs))


def secondary_power(vth1, vth2, rho, d, follow=False):
    """主要ポコック型のもとで副次が棄却される確率。follow は中間で主要が越えた後も副次を最終まで追う。"""
    c1, c2 = bounds("pocock")
    r = math.sqrt(T)
    cov = np.array([[1, r, rho, rho * r], [r, 1, rho * r, rho],
                    [rho, rho * r, 1, r], [rho * r, rho, r, 1]])
    mean = np.array([vth1 * r, vth1, vth2 * r, vth2])
    big = 40.0

    def box(idx, lo, hi):
        return float(multivariate_normal.cdf(
            np.array(hi, float), mean=mean[idx], cov=cov[np.ix_(idx, idx)],
            lower_limit=np.array(lo, float), maxpts=1_000_000, abseps=1e-6, releps=1e-6))
    total = box([0, 2], [c1, d[0]], [big, big])
    if follow:  # 中間で越えたが副次は未達、最終で副次が達する
        total += box([0, 2, 3], [c1, -big, d[1]], [big, d[0], big])
    total += box([0, 1, 3], [-big, c2, d[1]], [c1, big, big])
    return total


def check_secondary_power():
    vals = {"naive": secondary_power(3.0, 2.5, 0.5, (Z, Z)),
            "own_pocock": secondary_power(3.0, 2.5, 0.5, bounds("pocock")),
            "own_pocock_follow": secondary_power(3.0, 2.5, 0.5, bounds("pocock"), True),
            "own_obf_follow": secondary_power(3.0, 2.5, 0.5, bounds("obf"), True)}
    print("secondary power", {k: round(v, 3) for k, v in vals.items()})
    assert [f"{v:.3f}" for v in vals.values()] == ["0.524", "0.449", "0.582", "0.622"]
    # 乱数による別の確認（粗い一致）
    rng = np.random.default_rng(3)
    n = 1_000_000
    a = rng.standard_normal((2, n))
    b = 0.5 * a + math.sqrt(0.75) * rng.standard_normal((2, n))
    z11, z12 = a[0] + 3.0 * math.sqrt(T), (a[0] + a[1]) / math.sqrt(2) + 3.0
    z21, z22 = b[0] + 2.5 * math.sqrt(T), (b[0] + b[1]) / math.sqrt(2) + 2.5
    (c1, c2), (d1, d2) = bounds("pocock"), bounds("obf")
    s1 = z11 >= c1
    s2 = ~s1 & (z12 >= c2)
    mc = np.mean((s1 & ((z21 >= d1) | (z22 >= d2))) | (s2 & (z22 >= d2)))
    assert abs(mc - vals["own_obf_follow"]) < 0.002
    for vth in (3.0,):
        cP = bounds("pocock")
        print("primary power at 3:", round(1 - bvn(cP[0] - vth * math.sqrt(T), cP[1] - vth, math.sqrt(T)), 3))


def fixed_and_synth(tc, s, cp, sh, f, z=1.96):
    fixed = (tc - z * s) > -(1 - f) * (cp - z * sh)
    stat = (tc + (1 - f) * cp) / math.hypot(s, (1 - f) * sh)
    return fixed, stat


def fixed_reject(theta, s, sh, f, lam, need_positive):
    """固定マージン法の境界での棄却確率。need_positive は Delta>0 を課すか。"""
    tc0 = -(1 - f) * lam * theta
    lo = max((Z * sh - theta) / sh, -12.0) if need_positive else -12.0
    return quad(lambda y: phi(y) * ndtr((tc0 - Z * s + (1 - f) * (theta + sh * y - Z * sh)) / s), lo, 12.0)


def check_boundary_order():
    """演習15.11: 水準 alpha の境界は水準 alpha/2 の境界以下。"""
    spend = {"pocock": lambda g, t: g * math.log(1 + (math.e - 1) * t),
             "obf": lambda g, t: 2 - 2 * ndtr(norm.isf(g / 2) / math.sqrt(t))}
    for a in spend.values():
        for t in (0.1, 0.3, 0.5, 0.7, 0.9):
            def bd(g):
                c1 = float(norm.isf(a(g, t)))
                rest = lambda c: float(norm.cdf(c1)) - bvn(c1, c, math.sqrt(t))  # noqa: E731
                return c1, brentq(lambda c: rest(c) - (g - a(g, t)), -2, 9, xtol=1e-12)
            big, small = bd(ALPHA), bd(ALPHA / 2)
            assert big[0] <= small[0] and big[1] <= small[1], (t, big, small)
    assert f"{norm.isf(0.0125):.3f}" == "2.241" and f"{norm.isf(0.001):.3f}" == "3.090"


def check_noninferiority():
    theta, s, sh, f = 10.0, 2.0, 2.0, 0.5
    se = math.hypot(s, (1 - f) * sh)
    print("decay table: lambda, synth, fixed")
    for lam in (1.0, 0.75, 0.5, 0.25, 0.0):
        bias = (1 - f) * (1 - lam) * theta
        syn = 1 - ndtr(Z - bias / se)
        fix = 1 - ndtr((Z * (s + (1 - f) * sh) - bias) / se)
        # 別の方法: 過去と今の推定値の2次元の数値積分
        tc0 = -(1 - f) * lam * theta

        def rej_prob(kind):
            def inner(y):  # y: 標準化した過去の推定値
                cp = theta + sh * y
                if kind == "syn":
                    thr = Z * se - (1 - f) * cp
                else:
                    thr = Z * s - (1 - f) * (cp - Z * sh)
                return phi(y) * ndtr((tc0 - thr) / s)
            return quad(inner, -12, 12)
        assert abs(rej_prob("syn") - syn) < 1e-10 and abs(rej_prob("fix") - fix) < 1e-10
        print(lam, round(float(syn), 4), round(float(fix), 4))
        want = {1.0: ("0.025", "0.004"), 0.75: ("0.081", "0.019"), 0.5: ("0.200", "0.065"),
                0.25: ("0.389", "0.170"), 0.0: ("0.609", "0.347")}[lam]
        assert (f"{syn:.3f}", f"{fix:.3f}") == want
        # Delta>0 を課した固定マージン法: 表の桁は同じで、値は式以下
        cond = fixed_reject(theta, s, sh, f, lam, True)
        assert cond <= fix + 1e-12 and f"{cond:.3f}" == want[1]
    # theta_CP が小さいと Delta>0 の条件で差が出る（式は上界）
    for lam, a, b in ((1.0, "0.00427", "0.00354"), (0.0, "0.02507", "0.01856")):
        got = (fixed_reject(3.0, s, sh, f, lam, False), fixed_reject(3.0, s, sh, f, lam, True))
        assert (f"{got[0]:.5f}", f"{got[1]:.5f}") == (a, b), got
    lam_star = 1 - Z * (s + (1 - f) * sh - se) / ((1 - f) * theta)
    assert abs((1 - ndtr((Z * (s + (1 - f) * sh) - (1 - f) * (1 - lam_star) * theta) / se)) - ALPHA) < 1e-12
    print("lambda* fixed", round(lam_star, 4))
    # 不遵守
    def itt(mu_c, mu_t, qt, qc):
        return (1 - qt) * mu_t - (1 - qc) * mu_c
    vals = [itt(10, 4, .2, .2), itt(10, 4, .2, 0), itt(10, 4, 0, .2), itt(10, 4, 0, 0)]
    assert np.allclose(vals, [-4.8, -6.8, -4.0, -6.0])
    # 全列挙: 遵守と潜在結果が独立
    for qt, qc in ((.2, .2), (.3, .1)):
        tot = sum((pt * pc) * ((dt * 4) - (dc * 10))
                  for dt, pt in ((1, 1 - qt), (0, qt)) for dc, pc in ((1, 1 - qc), (0, qc)))
        assert abs(tot - itt(10, 4, qt, qc)) < 1e-12


def check_exercises():
    p = [0.004, 0.030, 0.012]
    m = 3
    bonf = {i for i in range(m) if p[i] <= ALPHA / m}
    holm = closed(p, lambda I: {j: 1 / len(I) for j in I}, ALPHA)
    fixed = closed(p, lambda I: {j: float(j == min(I)) for j in I}, ALPHA)
    hoch, order = set(), sorted(range(m), key=lambda i: p[i])
    for k in range(m - 1, -1, -1):
        if p[order[k]] <= ALPHA / (m - k):
            hoch = set(order[: k + 1])
            break
    assert bonf == {0} and holm == {0, 2} and fixed == {0} and hoch == {0, 2}
    # A2
    G = np.array([[0, .5, .5], [1, 0, 0], [0, 1, 0]])
    w, g, _ = weights_by_order([.6, .4, 0], G, [0])
    assert np.allclose([w[1], w[2], g[(1, 2)], g[(2, 1)]], [.7, .3, 1, 1])
    # A3
    for tc, want in ((-1.0, (False, False)), (-0.5, (False, True))):
        fx, st = fixed_and_synth(tc, 1.5, 8.0, 1.5, 0.5)
        assert (fx, st >= 1.96) == want
        print("A3", tc, fx, round(st, 3))
    # A4
    assert abs(1 - 0.975 ** 2 - 0.049375) < 1e-12 and abs(1 - 0.9875 ** 2 - 0.02484375) < 1e-12
    assert abs((1 - math.sqrt(0.975)) - 0.012579) < 1e-6
    # B2
    w0 = [1 / 3] * 3
    G = np.array([[0, 1, 0], [1, 0, 0], [.5, .5, 0]])
    want = {(0, 1, 2): [1 / 3] * 3, (1, 2): [2 / 3, 1 / 3], (0, 2): [2 / 3, 1 / 3], (0, 1): [.5, .5],
            (0,): [1], (1,): [1], (2,): [1 / 3]}
    for I, v in want.items():
        got = chain_weights(w0, G, I)
        assert np.allclose([got[i] for i in I], v), (I, got)
    # B3
    z, zb = 1.96, 0.8416
    n = 200 * (z + zb) ** 2 / 9
    s2 = (4 / (z + zb)) ** 2 - 0.75 ** 2
    print("B3 n", round(n, 2), "s2", round(s2, 4), "n_syn", round(200 / s2, 2))
    assert math.ceil(n) == 175 and math.ceil(200 / s2) == 136
    # C2 の数値は check_noninferiority で確かめた
    print("independent Holm both null", ALPHA - ALPHA ** 2 / 4)


if __name__ == "__main__":
    check_order_independence()
    check_shortcut()
    check_trace_example()
    check_weak_control()
    check_simes()
    check_group_sequential()
    check_secondary_power()
    check_noninferiority()
    check_exercises()
    check_boundary_order()
    print("check_ch15: ALL PASS")
