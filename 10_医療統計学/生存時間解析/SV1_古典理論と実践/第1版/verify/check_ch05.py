"""SV1 第5章「群間比較：ログランクと重み付きログランク族」の検算。

本文・例題・演習の数値、有限の反例、恒等式を assert で確かめる。不一致なら非0で終わる。
証明の代わりではない。乱数は使わない（検出力の実験は sim_ch05.py。ここでは、その結果のファイルと本文の表を照合する）。

使い方: python check_ch05.py
"""
import json
import pathlib
import re
from fractions import Fraction as Fr
from itertools import combinations, permutations, product
from math import comb, exp, log, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import binom, chi2, multivariate_normal, ncx2, norm

NCHECK = 0
HERE = pathlib.Path(__file__).resolve().parent
TEX = (HERE.parent / "parts" / "ch05.tex").read_text(encoding="utf-8")


def ok(cond, msg):
    global NCHECK
    NCHECK += 1
    assert cond, msg


def near(a, b, tol, msg):
    ok(abs(a - b) <= tol, f"{msg}: {a} vs {b}")


def P(s):
    return [(int(x.strip("+")), 0 if "+" in x else 1) for x in s.split()]


# ------------------------------------------------------------ 定義どおりの計算（分数）
def table(g1, g0):
    """イベント時点ごとの (t, n1, n0, d1, d0, x, v, S^(t-))"""
    obs = [(t, e, 1) for t, e in g1] + [(t, e, 0) for t, e in g0]
    rows, S = [], Fr(1)
    for t in sorted({t for t, e, _ in obs if e}):
        n1, n0 = (sum(x >= t and g == h for x, _, g in obs) for h in (1, 0))
        d1, d0 = (sum(x == t and e == 1 and g == h for x, e, g in obs) for h in (1, 0))
        n, d = n1 + n0, d1 + d0
        v = Fr(0) if n == 1 else Fr(n1 * n0 * d * (n - d), n * n * (n - 1))
        rows.append((t, n1, n0, d1, d0, d1 - Fr(n1 * d, n), v, S))
        S *= 1 - Fr(d, n)
    return rows


def UV(rows, w=lambda r: 1):
    return sum(w(r) * r[5] for r in rows), sum(w(r) ** 2 * r[6] for r in rows)


GEHAN = lambda r: r[1] + r[2]
G1, G0 = P("6 13+ 16 21+ 24 27+"), P("3 5 8+ 10 12 18")


def hyper(n1, n0, d, psi=1):
    """群1のイベント数の条件付き分布（オッズ比 psi）"""
    w = {a: Fr(comb(n1, a) * comb(n0, d - a)) * psi ** a for a in range(max(0, d - n0), min(n1, d) + 1)}
    s = sum(w.values())
    return {a: x / s for a, x in w.items()}


def mv(p):
    m = sum(a * q for a, q in p.items())
    return m, sum(a * a * q for a, q in p.items()) - m * m


# ------------------------------------------------------------ 5.1節
def sec_table():
    # 補題と定理：有限の確率空間で、記録・打ち切りを含めて直接数える（個体ごとに打ち切りの分布が違う場合）
    lam = [Fr(1, 3), Fr(1, 2), Fr(1)]  # 時点1,2,3 でのハザード
    pT = {1: Fr(1, 3), 2: Fr(2, 3) * Fr(1, 2), 3: Fr(1, 3)}
    pC = [{1: Fr(1, 4), 2: Fr(1, 4), 4: Fr(1, 2)}, {2: Fr(1, 2), 3: Fr(1, 2)}, {4: Fr(1)}, {1: Fr(1, 2), 4: Fr(1, 2)}]
    Z = [1, 1, 0, 0]
    # 最後の二つの重みは、総イベント数 d_j を含む形（5.4節の注意）。最後は S^(t_j)
    W = (lambda r: 1, GEHAN, lambda r: 1 - r[7], lambda r: r[7] * (1 - Fr(r[3] + r[4], r[1] + r[2] + 1)),
         lambda r: r[7] * (1 - Fr(r[3] + r[4], r[1] + r[2])))
    EU, EU2, EV = ([Fr(0)] * len(W) for _ in range(3))
    joint = {}
    for T in product(pT, repeat=4):
        for C in product(*pC):
            p = Fr(1)
            for i in range(4):
                p *= pT[T[i]] * pC[i][C[i]]
            obs = [(min(t, c), int(t <= c)) for t, c in zip(T, C)]
            rows = table([o for o, z in zip(obs, Z) if z], [o for o, z in zip(obs, Z) if not z])
            for k, w in enumerate(W):
                u, v = UV(rows, w)
                EU[k] += p * u
                EU2[k] += p * u * u
                EV[k] += p * v
                ok(v != 0 or u == 0, "V_w=0 なら U_w=0")
            # 時点2の直前までの記録を与えたときの、イベントを起こした人の集合
            h = tuple(o if o[0] < 2 else None for o in obs)
            D = frozenset(i for i in range(4) if obs[i] == (2, 1))
            joint.setdefault(h, {}).setdefault(D, Fr(0))
            joint[h][D] += p
    for k in range(len(W)):
        ok(EU[k] == 0 and EU2[k] == EV[k], "定理5.6：E[U]=0, E[U^2]=E[V]（全数え上げ、打ち切りの分布が違う場合）")
    for h, ds in joint.items():
        R = [i for i in range(4) if h[i] is None]
        tot = sum(ds.values())
        for d in range(1, len(R) + 1):
            ps = {A: ds.get(frozenset(A), Fr(0)) / tot for A in combinations(R, d)}
            for q in ps.values():
                ok(q == lam[1] ** d * (1 - lam[1]) ** (len(R) - d), "補題5.1")
    # 定理(2)(3)：公式と全数え上げ
    b = [Fr(0), Fr(1), Fr(3), Fr(7), Fr(-2)]
    bb = sum(b) / 5
    for d in range(1, 6):
        xs = [sum(b[i] - bb for i in A) for A in combinations(range(5), d)]
        ok(sum(xs) == 0 and sum(x * x for x in xs) / len(xs)
           == Fr(d * (5 - d), 4) * sum((x - bb) ** 2 for x in b) / 5, "式(5.2)")
    for n1, n0 in product(range(1, 6), repeat=2):
        for d in range(1, n1 + n0 + 1):
            n = n1 + n0
            ok(mv(hyper(n1, n0, d)) == (Fr(n1 * d, n), Fr(n1 * n0 * d * (n - d), n * n * (n - 1))), "超幾何の平均・分散")
    p = hyper(3, 2, 2)
    ok(p == {0: Fr(1, 10), 1: Fr(6, 10), 2: Fr(3, 10)} and mv(p) == (Fr(6, 5), Fr(36, 100)), "例5.3")
    q = hyper(3, 2, 2, 2)
    ok(q == {0: Fr(1, 25), 1: Fr(12, 25), 2: Fr(12, 25)} and mv(q)[0] == Fr(144, 100), "反例5.4")


# ------------------------------------------------------------ 5.2節・5.3節
def sec_logrank():
    rows = table(G1, G0)
    ok([(r[0], r[1], r[2], r[3]) for r in rows] == [(3, 6, 6, 0), (5, 6, 5, 0), (6, 6, 4, 1), (10, 5, 3, 0), (12, 5, 2, 0),
                                                 (16, 4, 1, 1), (18, 3, 1, 0), (24, 2, 0, 1)], "例題5.1の人数")
    for col, val in ((5, [-.5, -.545, .4, -.625, -.714, .2, -.75, 0]), (6, [.25, .248, .24, .234, .204, .16, .188, 0]),
                     (7, [1, .917, .833, .75, .656, .563, .45, .338])):
        for r, x in zip(rows, val):
            near(float(r[col]), x, 5.01e-4, "例題5.1の表")
    U, V = map(float, UV(rows))
    near(U, -2.535, 5e-4, "U")
    near(V, 1.524, 5e-4, "V")
    near(U * U / V, 4.22, 5e-3, "χ2")
    near(chi2.ppf(.95, 1), 3.84, 5e-3, "付表")
    near(chi2.ppf(.95, 2), 5.99, 5e-3, "付表")
    # コックスのスコアと情報量（数値微分）、最大点
    for w in (lambda r: 1, GEHAN, lambda r: r[7]):
        ell = lambda b: sum(b * float(w(r)) * r[3] - log(r[1] * exp(b * float(w(r))) + r[2]) for r in rows)
        u, v = map(float, UV(rows, w))
        h = 1e-4
        near((ell(h) - ell(-h)) / (2 * h), u, 1e-4, "ℓ'(0)=U_w")
        near(-(ell(h) - 2 * ell(0) + ell(-h)) / h ** 2, v, 1e-3 * max(1, v), "-ℓ''(0)=V_w")
    score = lambda b: sum(r[3] - r[1] * exp(b) / (r[1] * exp(b) + r[2]) for r in rows)
    bh = brentq(score, -10, 0)
    near(bh, -1.60, 5e-3, "β^")
    near(exp(bh), .20, 5e-3, "HR")
    near(U / V, -1.66, 5e-3, "U/V")
    # 反例：同時刻
    near(2 * .6 * .4, .48, 1e-12, "ブレスロー近似の情報量")
    ok(Fr(36, 48) == Fr(3, 4), "比")
    # (K4) を外す例
    ok(Fr(1, 2) * Fr(1, 2) == Fr(1, 4), "E[U_w]=1/4")
    # (K1) を外す例：観察中の人のハザード（第3章の反例の設定）
    for t in np.linspace(.1, 15, 50):
        a = (.1 * exp(-.1 * t) + .4 * exp(-.7 * t)) / (exp(-.1 * t) + exp(-.7 * t))
        b = (.1 * exp(-.1 * t) + .4 * exp(-.4 * t)) / (exp(-.1 * t) + exp(-.4 * t))
        near(a, .1 + .3 / (1 + exp(.6 * t)), 1e-12, "群1の観測ハザード")
        near(b, .1 + .3 / (1 + exp(.3 * t)), 1e-12, "群0のハザード")
        ok(a < b, "群1のほうが低い")


def sec_asym():
    # 定理5.7：E[V]/n（(5.3) の条件付き分散の平均。二項分布で正確に計算）が σ^2 に近づく。群の割合も打ち切りも違う場合
    lam, S = (.3, .5), (1., .7)
    pi, G = (.6, .4), ((1., .5), (1., .9))  # G[g][k]=P(C>=u_k)
    sig2 = 0.
    for k in range(2):
        a1, a0 = (pi[g] * S[k] * G[g][k] for g in (0, 1))
        sig2 += lam[k] * (1 - lam[k]) * a1 * a0 / (a1 + a0)
    err = []
    for n in (100, 1000):
        ev = 0.
        for k in range(2):
            n1, n0 = (np.arange(round(n * q) + 1) for q in pi)
            p1, p0 = (binom.pmf(m, m[-1], S[k] * G[g][k]) for g, m in ((0, n1), (1, n0)))
            tot = np.maximum(n1[:, None] + n0[None], 1)
            ev += lam[k] * (1 - lam[k]) * (p1[:, None] * p0[None] * (n1[:, None] * n0[None]) / tot).sum()
        err.append(abs(ev / n - sig2))
    ok(err[1] < 2e-4 and err[1] < err[0] / 8, f"定理5.7 の σ^2 {err}")
    # 本文の図5.1 の折れ線と打ち切りの印を、データから作り直して照合する
    for g, col in ((G1, "bkblue"), (G0, "bkred")):
        want, S = [(0, 1.)], Fr(1)
        for r in table(g, []):
            want.append((r[0], float(S)))
            S *= 1 - Fr(r[3], r[1])
            want.append((r[0], float(S)))
        if g[-1][1] == 0:
            want.append((g[-1][0], float(S)))
        line = next(x for x in TEX.splitlines() if x.startswith(rf"\draw[{col},very thick") and "--" in x)
        got = [(float(a), float(b)) for a, b in re.findall(r"\(([\d.]+),([\d.]+)\)", line)]
        ok(len(got) == len(want) and all(a[0] == b[0] and abs(a[1] - b[1]) < 6e-5 for a, b in zip(got, want)), f"図5.1 {col}")
    marks = next(x for x in TEX.splitlines() if r"\foreach \x/\y in {13/" in x)
    ok(re.findall(r"(\d+)/([\d.]+)", marks) == [("13", "0.8333"), ("21", "0.625"), ("27", "0.3125")], "図5.1 打ち切りの印")


# ------------------------------------------------------------ 5.4節
def drift(l1, l0, w):
    """2時点、打ち切りなし、同数。w(併合生存の左極限)"""
    s1 = s0 = Fr(1)
    out = Fr(0)
    for a, b in zip(l1, l0):
        a1, a0 = s1 / 2, s0 / 2
        out += w((s1 + s0) / 2) * a1 * a0 / (a1 + a0) * (a - b)
        s1, s0 = s1 * (1 - a), s0 * (1 - b)
    return out, s1, s0


def sec_weight():
    l1, l0 = (Fr(1, 4), Fr(2, 3)), (Fr(1, 2), Fr(1, 4))
    ok(drift(l1, l0, lambda s: 1) == (0, Fr(1, 4), Fr(3, 8)), "交差の反例")
    ok(drift(l1, l0, lambda s: s)[0] == Fr(-3, 128) and drift(l1, l0, lambda s: 1 - s)[0] == Fr(3, 128), "G10,G01 の行き先")
    ok(drift(l1[:1], l0[:1], lambda s: 1) == (Fr(-1, 16), Fr(3, 4), Fr(1, 2)), "u_1 の寄与")
    ok(Fr(3, 8) * Fr(1, 4) / (Fr(3, 8) + Fr(1, 4)) == Fr(3, 20), "3/20")
    # 反例5.13：U/√n の極限の分散（デルタ法）と V/n の極限
    a, b = l1, l0
    h = lambda x, y: Fr(1, 2) * (1 - x) * (1 - y) / ((1 - x) + (1 - y))
    f = lambda x1, y1, x2, y2: Fr(1, 4) * (x1 - y1) + h(x1, y1) * (x2 - y2)
    ok(f(a[0], b[0], a[1], b[1]) == 0, "U/n の極限")
    var = [a[0] * (1 - a[0]) * 2, b[0] * (1 - b[0]) * 2, a[1] * (1 - a[1]) * 2 / (1 - a[0]), b[1] * (1 - b[1]) * 2 / (1 - b[0])]
    e, pt, s2 = 1e-6, [float(q) for q in (a[0], b[0], a[1], b[1])], 0.
    for i, q in enumerate(var):
        up, dn = pt.copy(), pt.copy()
        up[i] += e
        dn[i] -= e
        s2 += float(q) * ((f(*up) - f(*dn)) / (2 * e)) ** 2
    near(s2, 161 / 1600, 1e-8, "U/√n の極限の分散")
    v = Fr(0)
    for (r1, r0), x, y in (((Fr(1, 2), Fr(1, 2)), a[0], b[0]), ((Fr(3, 8), Fr(1, 4)), a[1], b[1])):
        d, m = r1 * x + r0 * y, r1 + r0
        v += r1 * r0 / m ** 2 * d * (m - d) / m
    ok(v == Fr(123, 1280) and Fr(161, 1600) / v == Fr(644, 615), "V/n の極限")
    near(644 / 615, 1.05, 5e-3, "1.05倍")
    near(200 * norm.sf(norm.ppf(.975) / sqrt(644 / 615)), 5.55, .005, "極限の棄却確率 約5.55%")
    ok(r"\frac{161}{1600}\big/\frac{123}{1280}=1.05" in TEX, "反例5.13 の本文")
    # 図5.2 の曲線
    near(exp(-.6931), .5, 1e-4, "S(1)=1/2")


# ------------------------------------------------------------ 5.5節：実験の結果と本文の表
def sec_sim():
    res = json.loads((HERE / "sim_ch05_result.json").read_text(encoding="utf-8"))
    sc = res["scenarios"]
    lines = {"null_a": r"帰無a & ", "null_b": r"帰無b（", "PH": "比例 & ", "late": "遅発 & ", "early": "早期 & ", "cross": "交差 & "}
    for k, head in lines.items():
        line = next(x for x in TEX.splitlines() if x.startswith(head) and x.endswith(r"\\"))
        nums = [float(x) for x in re.findall(r"\$([\d.]+)\$", line)]
        ok(len(nums) == 6, f"表5.2 {k}")
        near(nums[0], sc[k]["events"], .5001, f"表5.2 {k} イベント数")
        for a, b in zip(nums[1:], sc[k]["reject"]):
            near(a, 100 * b, .0501, f"表5.2 {k}")
    near(res["r_cross"], 1.57, 5e-3, "交差の後半のハザード比")
    near(100 * res["schoenfeld"], 75.3, .05, "シェーンフェルドの式")
    mu = abs(log(.7)) * sqrt(sc["PH"]["events"] / 4)
    near(norm.cdf(mu - norm.ppf(.975)) + norm.cdf(-mu - norm.ppf(.975)), res["schoenfeld"], 1e-9, "式の再計算")
    near(sc["cross"]["meanZ"][1], -1.38, 5e-3, "交差の平均Z")
    near(sc["cross"]["meanZ"][2], 1.81, 5e-3, "交差の平均Z")
    near(100 * sc["null_b"]["extended"], 92, .5, "延長した標本の割合")
    for k in ("PH", "late", "early", "cross"):
        ok(max(sc[k]["reject"]) - sc[k]["reject"][3] < .10, "MaxCombo は最高のものと10ポイント以内")
    near(100 * max(abs(q - .05) for k in ("null_a", "null_b") for q in sc[k]["reject"]), .415, 1e-6, "5%からのずれの最大（本文は四捨五入して0.42）")
    near(300 * sqrt(.05 * .95 / 20000), .46, 5e-3, "3 MCSE")
    ex = res["extra"]
    ok(ex["biased"]["5000"]["reject"] > .99 and ex["biased"]["5000"]["meanZ"] < ex["biased"]["150"]["meanZ"] < 0, "反例5.8")
    ok(all(abs(q["reject"] - ex["crossing_limit"]) < .0016 for q in ex["crossing"].values()), "反例5.13 の棄却割合")
    ok(ex["peeking"]["2000"]["reject"] > .95 and ex["peeking"]["2000"]["meanZ"] > ex["peeking"]["200"]["meanZ"], "(K4) を外す")
    ok(max(sqrt(q * (1 - q) / 20000) for s in sc.values() for q in s["reject"]) <= .0035 + 5e-5, "MCSE")


# ------------------------------------------------------------ 演習
def ex_A():
    rows = table(P("4 7 7+ 10 12+"), P("2 4 4 7 9+"))
    ok([r[:5] for r in rows] == [(2, 5, 5, 0, 1), (4, 5, 4, 1, 2), (7, 4, 2, 1, 1), (10, 2, 0, 1, 0)], "A1 人数")
    ok([r[5] for r in rows] == [Fr(-1, 2), Fr(-2, 3), Fr(-1, 3), 0], "A1 x")
    ok([r[6] for r in rows] == [Fr(1, 4), Fr(5, 9), Fr(16, 45), 0], "A1 v")
    U, V = UV(rows)
    ok(U == Fr(-3, 2) and V == Fr(209, 180), "A1 U,V")
    near(float(U * U / V), 1.94, 5e-3, "A1 χ2")
    r0 = table(P("2 4 4 7 9+"), P("4 7 7+ 10 12+"))
    ok(UV(r0) == (-U, V), "A1 (3)")
    # A2
    p = hyper(4, 6, 3)
    ok(p == {0: Fr(20, 120), 1: Fr(60, 120), 2: Fr(36, 120), 3: Fr(4, 120)} and mv(p) == (Fr(6, 5), Fr(56, 100)), "A2")
    vs = [Fr(4 * m, (4 + m) ** 2) for m in (6, 5, 4)]
    ok(vs == [Fr(24, 100), Fr(20, 81), Fr(1, 4)], "A2 (3)")
    near(float(sum(vs)), .737, 5e-4, "A2 (3) 和")
    # A3
    near(4.2 ** 2 / 5, 3.53, 5e-3, "A3")
    near(2.4 ** 2 / 4.4, 1.31, 5e-3, "A3")
    near(6.6 ** 2 / 9.4, 4.63, 5e-3, "A3 層別")
    near(4.2 ** 2 / 5 + 2.4 ** 2 / 4.4, 4.84, 5e-3, "A3 自由度2")
    near(1.8 ** 2 / 9.4, .34, 5e-3, "A3 (4)")
    pw = lambda df, nc: ncx2.sf(chi2.ppf(.95, df), df, nc)
    comb1 = lambda m, v: pw(1, sum(m) ** 2 / sum(v))
    comb2 = lambda m, v: pw(2, sum(a * a / b for a, b in zip(m, v)))
    for beta in (.3, .6, 1., 1.5):  # 対数ハザード比が共通なら、U の平均は βV
        ok(comb1((5 * beta, 4.4 * beta), (5, 4.4)) > comb2((5 * beta, 4.4 * beta), (5, 4.4)), "A3 (3) 差が同じくらい")
    ok(comb1((7, .5), (5, 20)) < .33 and comb2((7, .5), (5, 20)) > .8, "A3 (3) 差が一方だけ")


def ex_B():
    # B1：任意のデータで（同時刻を含めて）U_w=Σh。小さなデータを全部調べる
    def h(i, l):
        (a, da), (b, db) = i, l
        if da and (a < b or (a == b and not db)):
            return 1
        if db and (b < a or (a == b and not da)):
            return -1
        return 0
    cells = [(t, e) for t in (1, 2, 3) for e in (0, 1)]
    for a in product(cells, repeat=2):
        for b in product(cells, repeat=2):
            if any(e for _, e in a + b):
                ok(UV(table(a, b), GEHAN)[0] == sum(h(i, l) for i in a for l in b), "B1 (2)")
    for o in set(permutations((1, 1, 1, 0, 0))):  # B1 (3)
        x1, x0 = ([k for k in range(5) if o[k] == g] for g in (1, 0))
        ok(UV(table([(k, 1) for k in x1], [(k, 1) for k in x0]), GEHAN)[0] == 6 - 2 * sum(i > l for i in x1 for l in x0), "B1 (3)")
    a, b = P("6 13+ 16 21+"), P("3 8+ 12")
    ok([[h(i, l) for l in b] for i in a] == [[-1, 1, 1], [-1, 0, -1], [-1, 0, -1], [-1, 0, -1]], "B1 (4) 組")
    ok([r[:5] for r in table(a, b)] == [(3, 4, 3, 0, 1), (6, 4, 2, 1, 0), (12, 3, 1, 0, 1), (16, 2, 0, 1, 0)], "B1 (4) 人数")
    ok(UV(table(a, b), GEHAN)[0] == -5, "B1 (4)")
    # B2
    for n1, n0, d in ((10, 10, 5), (3, 2, 2), (4, 6, 3)):
        n = n1 + n0
        lk = lambda t, a: log(comb(n1, a) * comb(n0, d - a)) + t * a - log(
            sum(comb(n1, k) * comb(n0, d - k) * exp(t * k) for k in range(max(0, d - n0), min(n1, d) + 1)))
        e = 1e-4
        near((lk(e, 1) - lk(-e, 1)) / (2 * e), 1 - n1 * d / n, 1e-6, "B2 スコア")
        near(-(lk(e, 1) - 2 * lk(0, 1) + lk(-e, 1)) / e ** 2, n1 * n0 * d * (n - d) / (n * n * (n - 1)), 1e-5, "B2 情報量")
    ok(Fr(20 - 5, 19) == Fr(15, 19), "B2 (3)")
    near(15 / 19, .789, 5e-4, "B2 (3)")
    ok(Fr(5 * 100 * 15, 400 * 19) == Fr(75, 76) and Fr(5 * 100, 400) == Fr(5, 4), "B2 (3) 分散")
    # 条件付き分布が λ0 によらない
    for l0 in (.1, .6):
        o1 = 2 * l0 / (1 - l0)
        l1 = o1 / (1 + o1)
        w = [comb(3, k) * l1 ** k * (1 - l1) ** (3 - k) * comb(2, 2 - k) * l0 ** (2 - k) * (1 - l0) ** k for k in range(3)]
        for k in range(3):
            near(w[k] / sum(w), float(hyper(3, 2, 2, 2)[k]), 1e-12, "B2 (1)")
    # B3
    U, V = np.array([6., -1, -5]), np.array([[8., -5, -3], [-5, 9, -4], [-3, -4, 7]])
    ok(U.sum() == 0 and np.allclose(V.sum(1), 0), "B3 (1)")
    for k in range(3):
        i = [j for j in range(3) if j != k]
        near(U[i] @ np.linalg.solve(V[np.ix_(i, i)], U[i]), 272 / 47, 1e-9, "B3 (2)")
    near(272 / 47, 5.79, 5e-3, "B3")
    b = np.array([0., 1, 2])
    near((b @ U) ** 2 / (b @ V @ b), 121 / 21, 1e-9, "B3 (3)")
    near(121 / 21, 5.76, 5e-3, "B3")
    b2 = 3 - 2 * b
    near((b2 @ U) ** 2 / (b2 @ V @ b2), 121 / 21, 1e-9, "B3 (4)")
    # B4
    f = lambda w: quad(w, 0, .5)[0] ** 2 / quad(lambda s: w(s) ** 2, 0, 1)[0]
    near(f(lambda s: 1), .25, 1e-9, "B4 ログランク")
    near(f(lambda s: 1 - s), 27 / 64, 1e-9, "B4 G01")
    near(27 / 32, .84, 5e-3, "B4 比")
    near(.5 ** 2 / .5, .5, 1e-12, "B4 (1),(4)")


def ex_C():
    # C1
    want = {(1, 1, 0, 0): (Fr(7, 6), Fr(17, 36)), (1, 0, 1, 0): (Fr(2, 3), Fr(13, 18)), (1, 0, 0, 1): (Fr(-1, 3), Fr(13, 18)),
            (0, 1, 1, 0): (Fr(1, 3), Fr(13, 18)), (0, 1, 0, 1): (Fr(-2, 3), Fr(13, 18)), (0, 0, 1, 1): (Fr(-7, 6), Fr(17, 36))}
    got, xs = {}, []
    for o in set(permutations((1, 1, 0, 0))):
        rows = table([(k, 1) for k in range(4) if o[k]], [(k, 1) for k in range(4) if not o[k]])
        got[o] = UV(rows)
        xs.append((rows[0][5], rows[1][5]))
    ok(got == want, f"C1 (1) {got}")
    ok(sum(u for u, _ in got.values()) == 0, "C1 E[U]=0")
    ok(sum(u * u for u, _ in got.values()) / 6 == sum(v for _, v in got.values()) / 6 == Fr(23, 36), "C1 E[U^2]=E[V]")
    ok(sum(a * b for a, b in xs) == 0 and sum(b for _, b in xs) == 0, "C1 共分散0")
    ok({b for a, b in xs if a > 0} == {Fr(2, 3), Fr(-1, 3)} and {b for a, b in xs if a < 0} == {Fr(1, 3), Fr(-2, 3)}, "C1 独立でない")
    lam, rho = 1.3, .7
    q = quad(lambda t: exp(-rho * t) * exp(-lam * t) * lam * exp(-lam * t), 0, np.inf)[0]
    near(q, lam / (2 * lam + rho), 1e-9, "C1 (3)")
    near(2 * q / 4, lam / (2 * (2 * lam + rho)), 1e-9, "C1 (3) 分散")
    near(quad(lambda t: lam * exp(-lam * t) * exp(-2 * lam * t), 0, np.inf)[0], 1 / 3, 1e-9, "C1 (4) P(T1>2T0)")
    # C2
    l1, l0 = (Fr(4, 10), Fr(1, 10)), (Fr(1, 10), Fr(3, 10))
    m, s1, s0 = drift(l1, l0, lambda s: 1)
    ok((s1, s0) == (Fr(54, 100), Fr(63, 100)) and m == Fr(39, 1000), "C2 (1),(2)")
    ok(drift(l1, l0, lambda s: 1 - s)[0] == Fr(-9, 1000), "C2 (2)")
    ok(Fr(3, 10) * Fr(45, 100) / Fr(75, 100) == Fr(18, 100), "C2 0.18")
    r = (1 / 6) / (1 / 3)
    near(r, .5, 1e-12, "C2 r")
    z = 1.96
    N = multivariate_normal([0, 0], [[1, r], [r, 1]])
    size = 1 - (N.cdf([z, z]) - 2 * N.cdf([z, -z]) + N.cdf([-z, -z]))
    near(size, .091, 1e-3, "C2 (4) 計算機による値")


for f in (sec_table, sec_logrank, sec_asym, sec_weight, sec_sim, ex_A, ex_B, ex_C):
    f()
    print("ok", f.__name__)
print(f"検算 {NCHECK} 件、すべて一致")
