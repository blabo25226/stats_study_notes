"""SV1 第2章「生存分布の一般論と積積分」の検算。

本文・例題・演習の数値、有限の反例、恒等式を assert で確かめる。不一致なら非0で終わる。
証明の代わりではない。乱数は使わない。

使い方: python check_ch02.py
"""
from fractions import Fraction as Fr
from math import erfc, exp, gamma, inf, log, pi, sqrt

import numpy as np
from scipy.integrate import quad

NCHECK = 0


def ok(cond, msg):
    global NCHECK
    NCHECK += 1
    assert cond, msg


def near(a, b, tol, msg):
    ok(abs(a - b) <= tol, f"{msg}: {a} vs {b}")


def r4(x):
    """付表と同じ小数第4位までの値"""
    return round(x, 4)


# ---------------------------------------------------------------- 有限離散分布
def hazards(pmf):
    """時点の昇順に並べた (t, p) から S(t-) で割ったハザードを返す（厳密計算）"""
    surv, out = Fr(1), []
    for t, p in pmf:
        out.append((t, p / surv))
        surv -= p
    return out


def volterra_discrete(jumps):
    """ジャンプだけの Λ に対する Z(t)=1-∫Z(s-)dΛ を順に解く"""
    z, acc = [], Fr(1)
    for _, a in jumps:
        acc = acc - acc * a
        z.append(acc)
    return z


def check_definitions():
    p = Fr(1, 5)
    pmf = [(k, p * (1 - p) ** (k - 1)) for k in range(1, 12)]
    hz = hazards(pmf)
    ok(all(a == p for _, a in hz), "幾何分布のハザードは p")
    ok([z for z in volterra_discrete(hz)] == [(1 - p) ** k for k in range(1, 12)], "幾何分布の S")
    for k in range(1, 12):
        ok(1 - sum(p * (1 - p) ** (i - 1) for i in range(1, k + 1)) == (1 - p) ** k, "方程式の右辺")
        ok(-k * log(1 - p) > k * p, "-log S > Λ")


def check_lemmas():
    rng_sets = [[0.1, 0.5, 0.9], [0.2] * 7, [1.0, 0.3], [0.01] * 50, [0.0, 0.7]]
    for a in rng_sets:
        prod = np.prod([1 - x for x in a])
        ok(1 - sum(a) <= prod + 1e-15 and prod <= exp(-sum(a)) + 1e-15, "積と和の比較")
    # (a) ジャンプ1回のとき Λ(1-)a=0 < a^2/2。混合 Λ(t)=t+0.5*1{t>=1} でも不等号を確かめる
    t = 2.0
    for k in range(4):
        lhs = quad(lambda s: s ** k, 0, 1)[0] + (1.0 ** k) * 0.5 + quad(lambda s: (s + 0.5) ** k, 1, t)[0]
        rhs = (t + 0.5) ** (k + 1) / (k + 1)
        ok(lhs <= rhs + 1e-12, "補題(a)")
        if k >= 1:
            ok(lhs < rhs - 1e-6, "ジャンプがあれば真の不等号")
    # (b) 密度のない連続な A（カントール関数）で、左端の和が e^{-A(0)}-e^{-A(1)} に近づく
    for depth in (6, 10, 14):
        A = cantor_grid(depth)
        dA = np.diff(A)
        ok(abs(np.sum(np.exp(-A[:-1]) * dA) - (1 - exp(-1))) <= dA.max(), "補題(b) の誤差は最大の増分以下")
    ok(dA.max() < 1e-4, "補題(b) の誤差が 0 に近づく")


def cantor_grid(depth):
    """[0,1] を 3^depth 等分した点でのカントール関数の値"""
    v = np.array([0.0, 1.0])
    for _ in range(depth):
        v = np.concatenate([v / 2, np.full(len(v) - 2, 0.5), 0.5 + v / 2])
    return v


def check_volterra():
    # 反例: ΔΛ=3/2
    ok(volterra_discrete([(1, Fr(3, 2))]) == [Fr(-1, 2)], "ΔΛ=3/2 で -1/2")
    # Z(s-) を Z(s) と書いた場合
    for a, wrong, right in [(Fr(1, 2), Fr(2, 3), Fr(1, 2)), (Fr(1), Fr(1, 2), Fr(0))]:
        ok(1 / (1 + a) == wrong and 1 - a == right, "左極限を落とした解")
        ok(wrong == 1 - a * wrong, "Z=1-aZ の解")
    # 混合分布 Λ=0.1t+0.4*1{t>=5} で方程式を数値積分
    S = lambda t: exp(-0.1 * t) * (0.6 if t >= 5 else 1.0)
    for t in (3.0, 5.0, 8.0, 10.0):
        integ = quad(lambda s: S(s) * 0.1, 0, min(t, 5))[0]
        if t >= 5:
            integ += exp(-0.5) * 0.4 + quad(lambda s: 0.6 * exp(-0.1 * s) * 0.1, 5, t)[0]
        near(S(t), 1 - integ, 1e-10, "混合分布のヴォルテラ方程式")
    # 無限個のジャンプ: ジャンプ 2^{-j}/2 を時点 1-2^{-j} に置き、有限個で打ち切った誤差が残りの和以下
    a = [0.5 * 2.0 ** (-j) for j in range(1, 60)]
    full = np.prod([1 - x for x in a])
    for n in (2, 5, 10):
        diff = np.prod([1 - x for x in a[:n]]) - full
        ok(0 <= diff <= sum(a[n:]), "P_n - P の上界")
    # 同じジャンプに連続部分 0.3t を加え、方程式そのものを確かめる（61個目以降のジャンプの和は 1e-18 未満）
    c, times = 0.3, [1 - 2.0 ** (-j) for j in range(1, 60)]
    P = lambda t: exp(-c * t) * np.prod([1 - x for x, s in zip(a, times) if s <= t])
    for t in (0.6, 0.97, 1.0, 1.5):
        inner = [s for s in times if s <= t]
        knots = [0.0] + inner + [t]
        integ, level = 0.0, 1.0  # level: 直前までのジャンプの因子の積
        for i, (u, v) in enumerate(zip(knots, knots[1:])):
            integ += level * quad(lambda s: c * exp(-c * s), u, v)[0]
            if i < len(inner):
                integ += level * exp(-c * v) * a[i]
                level *= 1 - a[i]
        near(P(t), 1 - integ, 1e-12, "無限個のジャンプと連続部分があるときの方程式")
    # 反例 (L1): dΛ=ds/s。0 の近く (0,ε] を除くと解は ε/t で、ε→0 で 0 になるが、Z=0 は方程式を満たさない
    t = 2.0
    for eps in (1e-1, 1e-2, 1e-3):
        near(1 - quad(lambda s: eps / s ** 2, eps, t, epsabs=1e-12)[0], eps / t, 1e-8, "ds/s を (ε,t] に限った解 ε/t")
    # 右端で発散する例: dΛ=ds/(1-s) を (0,1-δ] に限った解は 1-t で、δ→0 で 0 につながる
    for delta in (1e-1, 1e-3, 1e-6):
        lam = lambda s: 1 / (1 - s)
        near(1 - quad(lambda s: (1 - s) * lam(s), 0, 1 - delta)[0], delta, 1e-12, "右端で 0 に連続につながる")


def finite_product(Lam, t, n):
    # 分割点がジャンプ点に載らないよう等分する
    grid = np.linspace(0, t, n + 1)
    v = np.array([Lam(x) for x in grid])
    return float(np.prod(1 - np.diff(v)))


def check_limit():
    ok(r4(0.9 ** 10) == 0.3487 and r4(0.99 ** 100) == 0.3660 and r4(exp(-1)) == 0.3679, "有限積の例")
    Lam = lambda t: 0.1 * t + (0.4 if t >= 5 else 0.0)
    target = exp(-1.0) * 0.6
    errs = [abs(finite_product(Lam, 10.0, n) - target) for n in (101, 1001, 10001)]
    ok(errs[0] > errs[1] > errs[2] and errs[2] < 1e-4, f"有限積が積積分に近づく {errs}")
    # 誤差の上界 e^{Λ(t)} Σ|x_i-y_i|（連続部分だけの場合）
    n = 50
    x, y = 1 - 1 / n, exp(-1 / n)
    ok(abs(x ** n - y ** n) <= exp(1) * n * abs(x - y), "取り替えの上界")


def check_example():
    ok(r4(exp(-0.4)) == 0.6703 and r4(exp(-0.5)) == 0.6065, "付表の値")
    ok(r4(0.3679 * 0.6) == 0.2207, "S(10)")
    ok(r4(0.3679 * 0.6703) == 0.2466, "e^{-Λ(10)}")
    near(exp(-1) * 0.6, 0.2207, 5e-5, "S(10) の真値")
    near(exp(-1.4), 0.2466, 5e-5, "e^{-1.4} の真値")
    ok(round(0.6703 / 0.6, 3) == 1.117, "比")
    ok(r4(0.6065 * 0.4) == 0.2426, "ΔF(5)")
    dens = quad(lambda s: 0.1 * exp(-0.1 * s), 0, 5)[0]
    near(dens + exp(-0.5) * 0.4, 1 - 0.6 * exp(-0.5), 1e-12, "F(5) の内訳")
    ok(r4(0.6 * exp(-0.5)) == 0.3639, "S(5)（図）")


def check_zero():
    hz = hazards([(1, Fr(1, 3)), (2, Fr(1, 3)), (3, Fr(1, 3))])
    ok([a for _, a in hz] == [Fr(1, 3), Fr(1, 2), Fr(1)], "一様3点のハザード")
    ok(sum(a for _, a in hz) == Fr(11, 6), "Λ(3)=11/6")
    ok(volterra_discrete(hz)[-1] == 0 and exp(-11 / 6) > 0, "S(3)=0 だが e^{-Λ}>0")
    hz = hazards([(k, Fr(1, 2 ** k)) for k in range(1, 40)])
    ok(all(a == Fr(1, 2) for _, a in hz), "集積する例のジャンプは 1/2")
    s_end = 1 - sum(Fr(1, 2 ** k) for k in range(1, 40))
    ok(sum(a for _, a in hz) == Fr(39, 2) and s_end == Fr(1, 2 ** 39), "Λ は発散し S は 0 に近づく")
    lam_inf = quad(lambda t: 0.7 * exp(-t) / (0.3 + 0.7 * exp(-t)), 0, inf)[0]
    near(lam_inf, log(10 / 3), 1e-8, "治癒モデルの Λ(∞) を ∫f/S で計算")


def check_exp1():
    # 反例 (H2): 幾何分布 p=1/2
    p = Fr(1, 2)
    pmf = [(k, p * (1 - p) ** (k - 1)) for k in range(1, 60)]
    L, dist = Fr(0), []
    for (_, a), (_, q) in zip(hazards(pmf), pmf):
        L += a
        dist.append((L, q))
    ok(all((2 * x).denominator == 1 for x, _ in dist), "Λ(T) は 1/2 の倍数")
    near(float(sum(q for x, q in dist if x > Fr(1, 2))), 0.5, 1e-15, "P(Λ(T)>1/2)=1/2")
    ok(r4(exp(-0.5)) == 0.6065, "e^{-1/2}（付表）")
    # 反例 (H1)
    ok(all(-log(0.5 * (1 + exp(-t))) < log(2) for t in np.linspace(0, 30, 301)), "Λ<log 2")
    # 平らな区間のある連続分布: (0,1)∪(2,3) 上の一様分布
    S = lambda t: 1 - t / 2 if t <= 1 else (0.5 if t <= 2 else 0.5 - (t - 2) / 2)
    for x in (0.1, 0.5, log(2), 1.0, 2.5):
        lo, hi = 0.0, 3.0
        for _ in range(200):  # t_x = sup{t: Λ(t)<=x} = sup{t: S(t)>=e^{-x}}
            mid = (lo + hi) / 2
            if S(mid) >= exp(-x) - 1e-15:
                lo = mid
            else:
                hi = mid
        near(S(lo), exp(-x), 1e-9, "平らな区間があっても S(t_x)=e^{-x}")


def check_mrl():
    S = lambda t: (2 / (2 + t)) ** 2
    for t in (0.0, 1.0, 4.0):
        G = quad(S, t, inf)[0]
        near(G, 4 / (2 + t), 1e-8, "G(t)")
        near(G / S(t), 2 + t, 1e-7, "m(t)=2+t")
        inv = 2 / (2 + t) * exp(-quad(lambda u: 1 / (2 + u), 0, t)[0])
        near(inv, S(t), 1e-10, "反転公式")
        # λ=(m'+1)/m: 左辺は S の、右辺は m=G/S の数値微分から作る（t=0 も S の式は使える）
        h = 1e-4
        lam = -(log(S(t + h)) - log(S(t - h))) / (2 * h)
        mm = lambda u: quad(S, u, inf, epsabs=1e-12, epsrel=1e-12)[0] / S(u)
        near(((mm(t + h) - mm(t - h)) / (2 * h) + 1) / mm(t), lam, 1e-5, "λ=(m'+1)/m")
    # ジャンプのある分布: P(T=1)=P(T=3)=1/2
    S = lambda t: 1.0 if t < 1 else (0.5 if t < 3 else 0.0)
    G = lambda t: (1 - t) + 1.0 if t < 1 else 0.5 * (3 - t)
    m = lambda t: G(t) / S(t)
    for t in (0.5, 1.0, 2.0, 2.9):
        I = quad(lambda u: 1 / m(u), 0, min(t, 1))[0]
        if t > 1:
            I += quad(lambda u: 1 / m(u), 1, t)[0]
        near(m(0) / m(t) * exp(-I), S(t), 1e-9, "ジャンプがあっても反転公式")


def check_discrete():
    clog = lambda l, hr: 1 - (1 - l) ** hr
    lgt = lambda l, r: r * l / (1 - l) / (1 + r * l / (1 - l))
    ok([round(clog(l, 2), d) for l, d in ((0.01, 4), (0.1, 3), (0.5, 3))] == [0.0199, 0.190, 0.750], "cloglog の行")
    ok([round(lgt(l, 2), d) for l, d in ((0.01, 4), (0.1, 3), (0.5, 3))] == [0.0198, 0.182, 0.667], "logit の行")
    ok(round((0.19 / 0.81) / (0.1 / 0.9), 2) == 2.11, "オッズ比 2.11")
    near((0.75 / 0.25) / (0.5 / 0.5), 3, 1e-12, "オッズ比 3")
    for l in (1e-2, 1e-3):
        d = log(l / (1 - l)) - log(-log(1 - l))
        ok(abs(d - l / 2) < l ** 2, "リンクの差は約 λ/2")
        ok(abs(log(l / (1 - l)) - log(l) - l) < l ** 2, "logit の展開")
        ok(abs(log(-log(1 - l)) - log(l) - l / 2) < l ** 2, "cloglog の展開")
    # まとめた比例ハザード: λ0(t)=t, 区間 (0,1],(1,2.5], β=0.7
    beta = 0.7
    for a, b in ((0, 1), (1, 2.5)):
        I = (b * b - a * a) / 2
        lam = 1 - exp(-exp(beta) * I)
        near(log(-log(1 - lam)), log(I) + beta, 1e-10, "cloglog = α_j + β")
    # (H1) を外す: λ0=1、u_j=j、ハザード比は (0,1] で 2、その後 1。S から離散時間ハザードを作って差をとる
    S0 = lambda t: exp(-t)
    S1 = lambda t: exp(-2 * t) if t <= 1 else exp(-2 - (t - 1))
    cll = lambda S, j: log(-log(S(j) / S(j - 1)))
    near(cll(S1, 1) - cll(S0, 1), log(2), 1e-12, "j=1 で log 2")
    for j in (2, 3, 4):
        near(cll(S1, j) - cll(S0, j), 0, 1e-12, "j>=2 で 0")


def check_ex_A():
    hz = hazards([(1, Fr(1, 5)), (2, Fr(2, 5)), (4, Fr(2, 5))])
    ok([a for _, a in hz] == [Fr(1, 5), Fr(1, 2), Fr(1)], "A1 ハザード")
    ok(volterra_discrete(hz) == [Fr(4, 5), Fr(2, 5), 0], "A1 S")
    ok(r4(exp(-0.7)) == 0.4966 and r4(0.3679 * 0.4966) == 0.1827 and r4(exp(-1.7)) == 0.1827, "A1 付表")
    th = 3.0
    for t in (0.5, 1.7, 2.9):
        G = quad(lambda u: 1 - u / th, t, th)[0]
        near(G / (1 - t / th), (th - t) / 2, 1e-10, "A2 m")
        near(th / (th - t) * exp(-2 * log(th / (th - t))), 1 - t / th, 1e-12, "A2 反転")
    ok(Fr(1, 4) * 2 / (1 + Fr(1, 4) * 2) == Fr(1, 3), "A3 logit")
    ok(1 - Fr(4, 5) ** 2 == Fr(9, 25), "A3 cloglog 0.36")
    ok(round((2 / 3) ** 3, 3) == 0.296 and round(0.64 ** 3, 3) == 0.262, "A3 生存確率")
    ok(round((2 / 3) ** 3 - 0.64 ** 3, 2) == 0.03, "A3 差")


def check_ex_B():
    # B1: 有限離散分布で両辺を厳密に比べる（T=∞ に 1/10）
    pmf = [(1, Fr(1, 5)), (2, Fr(2, 5)), (4, Fr(3, 10))]
    pinf = 1 - sum(p for _, p in pmf)
    hz = hazards(pmf)
    g = {1: Fr(3), 2: Fr(1, 7), 4: Fr(5)}
    lhs = sum(p * sum(g[s] * a for s, a in hz if s <= t) for t, p in pmf) + pinf * sum(g[s] * a for s, a in hz)
    ok(lhs == sum(g[t] * p for t, p in pmf), "B1(1)")
    ok(sum(p * sum(a for s, a in hz if s <= t) for t, p in pmf) + pinf * sum(a for _, a in hz) == 1 - pinf, "B1(2)")
    L = log(10 / 3)
    near(quad(lambda t: -log(0.3 + 0.7 * exp(-t)) * 0.7 * exp(-t), 0, inf)[0] + 0.3 * L, 0.7, 1e-8, "B1(3)")
    for q in (0.2, 0.5):  # 幾何分布: E[Λ(T)]=1（十分先まで足す）
        k = np.arange(1, 1001)
        near(float(np.sum(q * k * q * (1 - q) ** (k - 1))), 1, 1e-10, "B1(3) 幾何分布の E[Λ(T)]=1")
    # B2: 共通のジャンプをもつ独立な2変数
    p1 = {1: Fr(1, 2), 2: Fr(1, 4), 3: Fr(1, 4)}
    p2 = {1: Fr(1, 3), 3: Fr(2, 3)}
    pm = {}
    for a, x in p1.items():
        for b, y in p2.items():
            pm[min(a, b)] = pm.get(min(a, b), 0) + x * y
    h1, h2 = dict(hazards(sorted(p1.items()))), dict(hazards(sorted(p2.items())))
    for t, a in hazards(sorted(pm.items())):
        x, y = h1.get(t, Fr(0)), h2.get(t, Fr(0))
        ok(a == x + y - x * y, "B2 のハザード")
    ok(Fr(1, 2) + Fr(1, 2) - Fr(1, 4) == Fr(3, 4), "B2(3)")
    # B3
    for c0, c1 in ((2.0, 0.5), (2.0, 1.0), (2.0, -0.5), (3.0, -0.25)):
        tau = inf if c1 > 0 else c0 / abs(c1)
        S = lambda t: (1 + c1 * t / c0) ** (-(1 + 1 / c1))
        for t in (0.0, 1.0, 2.5):
            near(quad(S, t, tau)[0] / S(t), c0 + c1 * t, 1e-6, "B3 m")
    for c0 in (0.7, 2.0):  # c1=0 は指数分布、c1=-1 は定数 c0
        for t in (0.0, 0.3, 0.6):
            near(quad(lambda u: exp(-u / c0), t, inf)[0] / exp(-t / c0), c0, 1e-7, "B3 c1=0")
            near(quad(lambda u: 1.0 if u < c0 else 0.0, t, c0)[0], c0 - t, 1e-10, "B3 c1=-1 の m")
            near(c0 / (c0 - t) * exp(-quad(lambda u: 1 / (c0 - u), 0, t)[0]), 1, 1e-10, "B3 c1=-1 の反転公式")
    ok((1 - 2.0 * 0.1) ** (-(1 - 1 / 2.0)) > 1, "B3(2) c1=-2 で S>1")
    # B4: λ0(s)=1+s, t=2, e^{βx}=1.5
    r, t = 1.5, 2.0
    target = exp(-r * (t + t * t / 2))
    errs = []
    for n in (100, 1000, 10000):
        u = np.arange(1, n + 1) * t / n
        errs.append(abs(np.prod(1 / (1 + t / n * (1 + u) * r)) - target))
    ok(errs[0] > errs[1] > errs[2] and errs[2] < 1e-4, "B4 の極限")
    for y in np.linspace(0, 5, 51):
        ok(y - y * y / 2 <= log(1 + y) + 1e-15 and log(1 + y) <= y, "log(1+y) の評価")


def check_ex_C():
    # C1: ガンマ分布（形状 k, 率 r）
    k, r = 1.7, 0.8
    dens = lambda th: r ** k * th ** (k - 1) * exp(-r * th) / gamma(k)
    M = lambda j, t: quad(lambda th: th ** j * exp(-th * t) * dens(th), 0, inf)[0]
    prev = inf
    for t in (0.5, 1.0, 3.0):
        near(M(0, t), (r / (r + t)) ** k, 1e-7, "C1 S")
        lam = M(1, t) / M(0, t)
        near(lam, k / (r + t), 1e-6, "C1 λ")
        near(-(M(2, t) / M(0, t) - lam ** 2), -k / (r + t) ** 2, 1e-6, "C1 λ' = -分散")
        ok(lam < prev, "C1 減少")
        prev = lam
    for j in range(3):  # 優関数の上界
        for t0 in (0.3, 2.0):
            ths = np.linspace(1e-6, 60, 20001)
            ok((ths ** (j + 1) * np.exp(-ths * t0)).max() <= ((j + 1) / (exp(1) * t0)) ** (j + 1) + 1e-12, "C1 優関数")
    # C1: E[Θ]=∞ の例（密度 θ^{-3/2}/2、θ>1）。f は 0 の近くで発散するが、積分すると F に戻る
    f = lambda t: 0.5 * sqrt(pi / t) * erfc(sqrt(t))
    S = lambda t: exp(-t) - sqrt(pi * t) * erfc(sqrt(t))
    ok(f(1e-8) > 1e3, "f は t↓0 で発散")
    for t in (0.2, 1.0, 2.5):
        near(quad(lambda th: 0.5 * th ** -1.5 * exp(-th * t), 1, inf)[0], S(t), 1e-7, "C1 E[Θ]=∞ の S")
        near(quad(lambda th: 0.5 * th ** -0.5 * exp(-th * t), 1, inf)[0], f(t), 1e-7, "C1 E[Θ]=∞ の f")
        near(quad(lambda v: 2 * v * f(v * v), 0, sqrt(t))[0], 1 - S(t), 1e-9, "C1 ∫f=F")
    # C2: 離散分布で厳密に
    for pmf in ([(1, Fr(1, 5)), (2, Fr(2, 5)), (4, Fr(2, 5))], [(1, Fr(1))], [(1, Fr(1, 2)), (5, Fr(1, 2))]):
        hz = hazards(pmf)
        Lam, L = {}, Fr(0)
        for t, a in hz:
            sq = L * L + (2 * L + a) * a
            L += a
            ok(L * L == sq, "C2(1) の増分")
            Lam[t] = L
        D = sum(a * p for (_, a), (_, p) in zip(hz, pmf))
        m1 = sum(Lam[t] * p for t, p in pmf)
        m2 = sum(Lam[t] ** 2 * p for t, p in pmf)
        ok(m1 == 1 and m2 == 2 - D, "C2(2)")
        ok((m2 - m1 ** 2 == 0) == (len(pmf) == 1), "C2(3) 分散0は定数のときだけ")
    # C2: 混合分布 Λ=0.1t+0.4*1{t>=5}
    f1 = lambda s: 0.1 * exp(-0.1 * s)
    e1 = quad(lambda s: 0.1 * s * f1(s), 0, 5)[0] + 0.9 * 0.4 * exp(-0.5) + quad(lambda s: (0.1 * s + 0.4) * 0.6 * f1(s), 5, inf)[0]
    e2 = quad(lambda s: (0.1 * s) ** 2 * f1(s), 0, 5)[0] + 0.81 * 0.4 * exp(-0.5) + quad(lambda s: (0.1 * s + 0.4) ** 2 * 0.6 * f1(s), 5, inf)[0]
    D = 0.4 * 0.4 * exp(-0.5)
    near(e1, 1, 1e-8, "混合分布でも E[Λ(T)]=1")
    near(e2 - e1 ** 2, 1 - D, 1e-8, "混合分布でも Var=1-D")
    for p in (Fr(1, 3), Fr(1, 2), Fr(4, 5)):  # C2(4): 幾何分布の確率を十分先まで足す
        pmf = [(k, p * (1 - p) ** (k - 1)) for k in range(1, 121)]
        L, m1, m2 = Fr(0), Fr(0), Fr(0)
        for (_, a), (_, q) in zip(hazards(pmf), pmf):
            L += a
            m1 += L * q
            m2 += L * L * q
        near(float(m1), 1, 1e-10, "C2(4) 平均")
        near(float(m2 - m1 ** 2), float(1 - p), 1e-10, "C2(4) 分散 1-p")


if __name__ == "__main__":
    for fn in (check_definitions, check_lemmas, check_volterra, check_limit, check_example, check_zero,
               check_exp1, check_mrl, check_discrete, check_ex_A, check_ex_B, check_ex_C):
        before = NCHECK
        fn()
        print(f"{fn.__name__}: {NCHECK - before} 件 一致")
    print(f"合計 {NCHECK} 件 一致")
