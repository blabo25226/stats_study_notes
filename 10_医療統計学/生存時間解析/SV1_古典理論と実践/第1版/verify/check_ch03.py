"""SV1 第3章「打ち切りと切断の分類と尤度の構成」の検算。

本文・例題・演習の数値、有限の反例、恒等式を assert で確かめる。不一致なら非0で終わる。
証明の代わりではない。乱数は使わない（乱数を使う実験は sim_ch03.py）。

使い方: python check_ch03.py
"""
from fractions import Fraction as Fr
from itertools import permutations, product
from math import comb, exp, factorial, inf, log, pi, sqrt

import numpy as np
from scipy.integrate import dblquad, quad
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import chi2, gamma

NCHECK = 0


def ok(cond, msg):
    global NCHECK
    NCHECK += 1
    assert cond, msg


def near(a, b, tol, msg):
    ok(abs(a - b) <= tol, f"{msg}: {a} vs {b}")


# ------------------------------------------------------------ 有限離散分布での厳密計算
def crude(joint):
    """joint[(t,c)]=確率 から、各時点 s の (y(s), P(T~=s,δ=1), P(T~=s,δ=0)) を返す"""
    times = sorted({min(t, c) for t, c in joint})
    out = []
    for s in times:
        y = sum(p for (t, c), p in joint.items() if min(t, c) >= s)
        e = sum(p for (t, c), p in joint.items() if min(t, c) == s and t <= c)
        w = sum(p for (t, c), p in joint.items() if min(t, c) == s and t > c)
        out.append((s, y, e, w))
    return out


def true_hazard(joint, s):
    den = sum(p for (t, _), p in joint.items() if t >= s)
    return sum(p for (t, _), p in joint.items() if t == s) / den


def check_random():
    # 命題（ランダム打ち切り）：T, C がどちらも離散で、同時刻がある場合
    pt = {1: Fr(1, 5), 2: Fr(2, 5), 4: Fr(2, 5)}
    pc = {1: Fr(1, 3), 2: Fr(1, 6), 3: Fr(1, 4), 5: Fr(1, 4)}
    joint = {(t, c): a * b for (t, a), (c, b) in product(pt.items(), pc.items())}
    for s, y, e, _ in crude(joint):
        ok(e / y == true_hazard(joint, s), "独立なら観測ハザード = ハザード（同時刻あり）")
    # 定理（尤度）：密度 {f G(-)}^δ S^{1-δ} と一致し、合計1
    tot = Fr(0)
    for s, _, e, w in crude(joint):
        G = sum(p for c, p in pc.items() if c >= s)
        S = sum(p for t, p in pt.items() if t > s)
        ok(e == pt.get(s, 0) * G and w == pc.get(s, 0) * S, "δ=1: fG(-), δ=0: S dP_C")
        tot += e + w
    ok(tot == 1, "確率の合計")
    # 系（離散時間）：時点ごとのベルヌーイ試行の積
    lam = {1: Fr(1, 5), 2: Fr(1, 2), 4: Fr(1)}
    for j, d in product((1, 2, 4), (0, 1)):
        ks = [k for k in (1, 2, 4) if k <= j]
        prod = Fr(1)
        for k in ks:
            z = d if k == j else 0
            prod *= lam[k] if z else 1 - lam[k]
        ok(prod == (pt[j] if d else sum(p for t, p in pt.items() if t > j)), "離散時間の寄与")


def check_conditional():
    # 命題（条件付き独立）：離散で厳密に
    pz = {0: Fr(1, 3), 1: Fr(2, 3)}
    ptz = {0: {1: Fr(1, 10), 2: Fr(3, 10), 3: Fr(6, 10)}, 1: {1: Fr(1, 2), 2: Fr(1, 4), 3: Fr(1, 4)}}
    pcz = {0: {1: Fr(1, 10), 2: Fr(1, 10), 9: Fr(8, 10)}, 1: {1: Fr(1, 2), 2: Fr(1, 4), 9: Fr(1, 4)}}
    joint, trip = {}, {}
    for z in pz:
        for (t, a), (c, b) in product(ptz[z].items(), pcz[z].items()):
            joint[(t, c)] = joint.get((t, c), 0) + pz[z] * a * b
            trip[(z, t, c)] = pz[z] * a * b
    differ = False
    for s, y, e, _ in crude(joint):
        mix = mix0 = Fr(0)
        for z in pz:
            hz = ptz[z].get(s, 0) / sum(p for t, p in ptz[z].items() if t >= s)
            mix += sum(p for (zz, t, c), p in trip.items() if zz == z and min(t, c) >= s) / y * hz
            surv = sum(p for (_, t, _), p in trip.items() if t >= s)
            mix0 += sum(p for (zz, t, _), p in trip.items() if zz == z and t >= s) / surv * hz
        ok(e / y == mix, "観測ハザードは観察中の人の重みでの平均")
        ok(true_hazard(joint, s) == mix0, "真のハザードは生存者の重みでの平均")
        differ |= mix != mix0
    ok(differ, "二つは一般に違う")
    # Z と C が独立なら一致
    joint = {}
    for z in pz:
        for (t, a), (c, b) in product(ptz[z].items(), pcz[0].items()):
            joint[(t, c)] = joint.get((t, c), 0) + pz[z] * a * b
    for s, y, e, _ in crude(joint):
        ok(e / y == true_hazard(joint, s), "Z と C が独立なら独立打ち切り")

    # 反例（状態の悪い人が脱落する）
    lam = lambda t: (0.1 * exp(-0.1 * t) + 0.4 * exp(-0.7 * t)) / (exp(-0.1 * t) + exp(-0.7 * t))
    S = lambda t: 0.5 * (exp(-0.1 * t) + exp(-0.4 * t))
    Ss = lambda t: exp(-0.4 * t) * sqrt((1 + exp(0.6 * t)) / 2)
    for t in (0.5, 5, 12):
        near(lam(t), 0.1 + 0.3 / (1 + exp(0.6 * t)), 1e-12, "λ# の変形")
        near(exp(-quad(lam, 0, t)[0]), Ss(t), 1e-9, "S# の閉じた形")
        # 独立な (T',C') が同じ F1 を与える
        y = lambda s: 0.5 * (exp(-0.1 * s) + exp(-0.7 * s))
        rho = lambda s: 0.5 * 0.3 * exp(-0.7 * s) / y(s)
        near(Ss(t) * exp(-quad(rho, 0, t)[0]), y(t), 1e-9, "S#・G# = y")
    near(S(5), 0.3709, 5e-5, "S(5)")
    near(Ss(5), 0.4393, 1.5e-4, "S#(5)")
    near(0.1353 * sqrt((1 + 20.0855) / 2), 0.4393, 5e-5, "付表の値での S#(5)")
    near(Ss(5) / S(5), 1.18, 0.005, "約18%")
    near(exp(-2) / (exp(-0.5) + exp(-2)), 0.18, 0.005, "生存者での割合")
    near(exp(-3.5) / (exp(-0.5) + exp(-3.5)), 0.05, 0.005, "観察中の人での割合")


def check_frailty():
    # 表：S#(log 2)
    f = lambda a, t: (2 * exp(a * t) - 1) ** (-1 / (2 * a))
    for a, v in ((0.5, 0.5469), (1, 0.5774), (2, 0.6148), (4, 0.6510)):
        near(f(a, log(2)), v, 5e-5, f"S#(t0) α={a}")
        for t in (0.3, 1.5):
            near(exp(-quad(lambda s: exp(a * s) / (2 * exp(a * s) - 1), 0, t)[0]), f(a, t), 1e-9, "B2 S#")
            H = lambda u, c: (exp(a * u) + exp(a * c) - 1) ** (-1 / a)
            h = 1e-5
            near(-(H(t + h, t) - H(t - h, t)) / (2 * h), exp(a * t) * (2 * exp(a * t) - 1) ** (-1 / a - 1), 1e-7, "B2 偏微分")
            near(H(t, 0), exp(-t), 1e-12, "B2 周辺分布")
            ok(H(t, t) > exp(-2 * t), "B2 独立でない")
            # フレイルティ Θ〜Ga(1/α,1) から同時生存関数が出る
            near(quad(lambda th: gamma.pdf(th, 1 / a) * exp(-th * (exp(a * t) + exp(a * 0.4) - 2)), 0, inf)[0], H(t, 0.4), 1e-6, "フレイルティ表現")
    near(f(1e-6, log(2)), 0.5, 1e-5, "α→0")
    near(f(400, log(2)), 1 / sqrt(2), 1e-3, "α→∞")
    near(1 / sqrt(2.6458), 0.615, 5e-4, "7^{-1/4}")
    # ケンドールの順位相関係数 4E[H(T,C)]-1 = α/(α+2)（同時密度を使って求積）
    for a, v in ((1, 0.33), (2, 0.50), (4, 0.67)):
        g = lambda c, t: 4 * (1 + a) * exp(a * (t + c)) * (exp(a * t) + exp(a * c) - 1) ** (-2 / a - 2)
        tau = dblquad(g, 0, 12, 0, 12, epsabs=1e-7)[0] - 1
        near(tau, a / (a + 2), 1e-4, "順位相関")
        near(a / (a + 2), v, 5e-3, "表3.1 の順位相関")
    near(0.5 / 2.5, 0.20, 1e-12, "表3.1 の順位相関（α=0.5）")


def check_cex_likelihood():
    # (H2) だけを外す：C=λT。C〜Ex(率1) は λ を含まず、λ<1 なら必ず δ=0
    for lam in (0.2, 0.5, 0.9):
        for c in (0.3, 1.7):
            near(quad(lambda t: lam * exp(-lam * t), c / lam, inf)[0], exp(-c), 1e-8, "λT〜Ex(率1)")
            ok(lam * c < c, "λ<1 なら C<T")
            near(quad(lambda t: lam * exp(-lam * t), 2 * c, inf)[0], exp(-2 * lam * c), 1e-8, "T/2〜Ex(率2λ)：λ を含む")
    ok(all(exp(-a * 3.0) > exp(-b * 3.0) for a, b in ((0.1, 0.2), (0.9, 1.0), (1, 5))), "打ち切りだけの式(3.5)は減少し続ける")
    # (H4) を外す：β=1
    lam = 0.7
    near(quad(lambda t: lam * exp(-2 * lam * t), 0, inf)[0], 0.5, 1e-9, "δ ごとの全確率 1/2")
    near(0.5 / (1 / (2 * lam)), lam, 1e-12, "E[δ]/E[T~]=λ")
    # 症状が出てから検査：真の値でのスコアの期待値
    sc = quad(lambda t: exp(-t) * (-t / 2 + (t / 2) / (exp(t / 2) - 1) if t > 0 else 0), 0, 60)[0]
    near(sc, pi ** 2 / 3 - 3, 1e-8, "スコアの期待値")
    near(sc, 0.290, 5e-4, "0.290")
    # (H1) だけを外す形：U〜Ex(率1)、T=U/λ、V=(U/2,U)。λ=1 なら必ず K=2 で、データは (T/2,T]
    ok(all(u / 2 < u / 1.0 <= u for u in (0.1, 1.0, 4.0)), "λ=1 で T は (V1,V2] に入る")
    # 正しい区間打ち切り（検査時点が定数）ならスコアの期待値は 0
    v = [0, 0.7, 1.9]
    tot = 0
    for a, b in zip(v, v[1:]):
        p = exp(-a) - exp(-b)
        tot += -a * exp(-a) + b * exp(-b)  # p × ∂log p/∂λ（λ=1）
        ok(p > 0, "区間の確率")
    tot += -v[-1] * exp(-v[-1])
    near(tot, 0, 1e-12, "独立な検査ならスコアの期待値0")


def check_type2():
    f, S = (lambda t: 2 * t * exp(-t * t)), (lambda t: exp(-t * t))  # ワイブル
    for n in (2, 4, 5):
        c = factorial(n) / factorial(n - 2)
        near(dblquad(lambda y, x: c * f(x) * f(y) * S(y) ** (n - 2), 0, 8, lambda x: x, 8)[0], 1, 1e-6, "Type II の密度の合計")
        # T_(2) の分布関数と比べる
        a = 0.8
        val = dblquad(lambda y, x: c * f(x) * f(y) * S(y) ** (n - 2), 0, a, lambda x: x, a)[0]
        near(val, 1 - S(a) ** n - n * (1 - S(a)) * S(a) ** (n - 1), 1e-8, "P(T_(2)≤a)")
    # 独立打ち切り：F1 と y を順序統計量から別に計算して、dF1 = y dΛ を確かめる
    for n, r in ((3, 2), (5, 3), (2, 1)):
        F = lambda t: 1 - S(t)
        Fk = lambda k, t: sum(comb(n, j) * F(t) ** j * S(t) ** (n - j) for j in range(k, n + 1))
        F1 = lambda t: sum(Fk(k, t) for k in range(1, r + 1)) / n
        y = lambda t: sum(comb(n, j) * F(t) ** j * S(t) ** (n - j) * (n - j) / n for j in range(r))
        for t in (0.4, 0.9, 1.5):
            h = 1e-5
            near((F1(t + h) - F1(t - h)) / (2 * h), y(t) * 2 * t, 1e-7, "Type II：λ# = λ")
        dep = sum(comb(n - 1, j) for j in range(r)) - sum(comb(n - 1, j) for j in range(r - 1))
        ok(dep == comb(n - 1, r - 1) > 0, "Type II：T と C は独立でない")
    # T_(1), T_(2) の間隔と W の恒等式
    for t in ([Fr(1), Fr(4)], [Fr(2), Fr(3), Fr(7)], [Fr(1), Fr(1, 2) + 1, Fr(5), Fr(9)]):
        for n in range(len(t), len(t) + 3):
            r = len(t)
            d = [(n - k) * (t[k] - (t[k - 1] if k else 0)) for k in range(r)]
            ok(sum(d) == sum(t) + (n - r) * t[-1], "W=ΣW_k")
            J = np.array([[1 / (n - j) if j <= i else 0 for j in range(r)] for i in range(r)])
            near(np.linalg.det(J), factorial(n - r) / factorial(n), 1e-12, "ヤコビアン")
    # 例3.17 と反例3.18 の値
    n, r, t1, t2 = 3, 2, 1, 4
    W, W1, W2 = t1 + t2 + (n - r) * t2, n * t1, (n - 1) * (t2 - t1)
    ok((W, W1, W2, W1 + W2) == (9, 3, 6, 9) and Fr(r, W) == Fr(2, 9), "例3.17")
    lam = 0.7
    near(quad(lambda t: 2 * lam * (t + t) * lam * exp(-lam * t), 0, inf)[0], 4, 1e-8, "反例3.18：T1=T2 なら E[2λW]=4")
    near(chi2.mean(2), 2, 1e-12, "自由度2のカイ二乗分布の平均")
    # Type II 打ち切りは独立打ち切り：分布の違う離散分布（同時刻と T=∞ を含む）で全数計算
    ps = [{1: Fr(1, 5), 2: Fr(1, 2), 3: Fr(3, 10)}, {1: Fr(1, 3), 2: Fr(1, 6), 3: Fr(1, 4), inf: Fr(1, 4)},
          {1: Fr(1, 2), 3: Fr(1, 2)}]
    for r in (1, 2, 3):
        for i in range(3):
            joint = {}
            for ts in product(*(p.items() for p in ps)):
                v = [t for t, _ in ts]
                key = (v[i], sorted(v)[r - 1])
                joint[key] = joint.get(key, 0) + ts[0][1] * ts[1][1] * ts[2][1]
            for s, y, e, _ in crude(joint):
                if s < inf:
                    ok(e / y == true_hazard(joint, s), "Type II：同時刻があっても観測ハザード = ハザード")
    # 同じ離散分布（一点分布でない）なら T_i と T_(r) は独立でない。差は P(J=r-1)
    p = ps[0]
    for n in (2, 3):
        for r in range(1, n + 1):
            jt = {}
            for ts in product(p.items(), repeat=n):
                v, w = [t for t, _ in ts], Fr(1)
                for _, q in ts:
                    w *= q
                key = (v[0] <= 1, sorted(v)[r - 1] > 1)
                jt[key] = jt.get(key, 0) + w
            Fa = p[1]
            gap = jt.get((False, True), 0) / (1 - Fa) - jt.get((True, True), 0) / Fa
            ok(gap == comb(n - 1, r - 1) * Fa ** (r - 1) * (1 - Fa) ** (n - r) > 0, "Type II：独立でない（離散、r=n も）")
    # W の積率母関数（n=3, r=2, λ=1.3）を密度から直接計算し、ガンマ分布と比べる
    lam, u = 1.3, 0.4
    m = dblquad(lambda y, x: 6 * lam ** 2 * exp(-(lam + u) * (x + 2 * y)), 0, 25, lambda x: x, 30)[0]
    near(m, (lam / (lam + u)) ** 2, 1e-7, "W のラプラス変換")
    near(chi2.cdf(2 * lam * 2.0, 4), gamma.cdf(2.0, 2, scale=1 / lam), 1e-12, "2λW〜χ²_{2r}")


def check_five():
    loglik = lambda l, e: 2 * log(l) - e * l + 2 * log(1 - exp(-2 * l))
    h = lambda l, half: 1 / l + 2 / (exp(2 * l) - 1) - half
    root = brentq(lambda l: h(l, 7), 0.01, 5)
    near(root, 0.253, 5e-4, "5人の最尤推定値")
    near(4 + 2 / 0.6487, 7.083, 5e-4, "h(0.25)")
    near(1 / 0.26 + 2 / 0.6820, 6.779, 5e-4, "h(0.26)")
    near(0.25 + 0.01 * 0.083 / 0.304, 0.253, 5e-4, "補間")
    direct = lambda l: log(l * exp(-3 * l)) - 5 * l + log(1 - exp(-2 * l)) + log(exp(-2 * l) - exp(-4 * l)) + log(l * exp(-6 * l) / exp(-2 * l))
    for l in (0.1, 0.253, 0.8):
        near(direct(l), loglik(l, 14), 1e-12, "寄与の積")
        ok(loglik(l, 14) <= loglik(root, 14) + 1e-12, "最大")
    ok(0.22 <= brentq(lambda l: h(l, 8), 0.01, 5) < 0.23, "左切断を無視すると0.22台")


def check_truncation():
    near((0.4 * 0.1353 + 0.1 * 0.6065) / (0.1353 + 0.6065), 0.155, 5e-4, "反例の λ(5)")
    near((0.4 * exp(-2) + 0.1 * exp(-0.5)) / (exp(-2) + exp(-0.5)), 0.155, 5e-4, "反例の λ(5)（直接）")
    near((0.4 * 0.0183 + 0.1 * 0.3679) / (0.0183 + 0.3679), 0.114, 5e-4, "反例の λ(10)")
    near((0.4 * exp(-4) + 0.1 * exp(-1)) / (exp(-4) + exp(-1)) / 0.1, 1.14, 5e-3, "10年で約14%")
    # E[T]=∞（S(t)=1/(1+t)）：P(T*≤M)≤M/E[T∧A]→0
    prev = 1.0
    for A in (1e2, 1e4, 1e6):
        M, mA = 10.0, log(1 + A)
        q = quad(lambda t: min(t, A) / (1 + t) ** 2, 0, M)[0] / mA
        ok(q <= M / mA and q < prev, "確率は無限の先へ逃げる")
        prev = q
    lam = 0.2
    near(lam / (1 + lam * 5), lam / 2, 1e-12, "半分")
    # 定理(1)(2)：L〜Ex(1)、C=L+V で V は L に依存（率 1+L）。T はワイブル。合計1、L* の分布
    f, S = (lambda t: 2 * t * exp(-t * t)), (lambda t: exp(-t * t))
    for l in (0.3, 1.1):
        e = quad(lambda t: f(t) * exp(-(1 + l) * (t - l)), l, 12)[0]
        c = quad(lambda t: S(t) * (1 + l) * exp(-(1 + l) * (t - l)), l, 12)[0]
        near((e + c) / S(l), 1, 1e-8, "左切断＋右打ち切りの条件付き密度の合計")
    # 離散の母集団で (1) と (3) を厳密に
    pt = {1: Fr(1, 4), 2: Fr(1, 4), 3: Fr(1, 3), 5: Fr(1, 6)}
    pl = {0: Fr(1, 2), 1: Fr(1, 4), 2: Fr(1, 4)}
    pin = sum(a * b for (t, a), (l, b) in product(pt.items(), pl.items()) if t > l)
    for l, b in pl.items():
        Sl = sum(a for t, a in pt.items() if t > l)
        Ll = sum(a * b for t, a in pt.items() if t > l) / pin
        ok(Ll == Sl * b / pin, "L* の分布")
        for t, a in pt.items():
            if t > l:
                haz = (a / Sl) / (sum(x for s, x in pt.items() if s >= t) / Sl)
                ok(haz == a / sum(x for s, x in pt.items() if s >= t), "左切断の後もハザードは同じ")
    pr = {2: Fr(1, 2), 4: Fr(1, 2)}
    for r in pr:
        Fr_ = sum(a for t, a in pt.items() if t <= r)
        ok(sum(a / Fr_ for t, a in pt.items() if t <= r) == 1, "右切断の条件付き分布")
        for t in (1, 2):
            rev = lambda q: pt[t] / q / (sum(a for s, a in pt.items() if s <= t) / q)
            ok(rev(Fr_) == rev(Fr(1)), "右切断で f/F は変わらない")
    # 長さバイアス
    for lam in (0.5, 2.0):
        for A in (1.0, 4.0):
            mA = quad(lambda t: exp(-lam * t), 0, A)[0]
            near(quad(lambda t: min(t, A) * lam * exp(-lam * t), 0, inf, limit=200)[0], mA, 1e-6, "E[T∧A]")
        near(quad(lambda t: t * lam ** 2 * t * exp(-lam * t), 0, inf)[0], 2 / lam, 1e-7, "指数分布の長さバイアス")


def check_ex_A():
    near(2 + 5 + 9 + 14 + 6 * 14, 114, 0, "A2 W")
    near(4 / 114, 0.0351, 5e-5, "A2 λ")
    near(chi2.ppf(0.025, 8), 2.180, 5e-4, "付表 2.180")
    near(chi2.ppf(0.975, 8), 17.535, 5e-4, "付表 17.535")
    near(228 / 17.535, 13.0, 0.05, "A2 下限")
    near(228 / 2.180, 104.6, 0.05, "A2 上限")
    near(114 / 4, 28.5, 0, "A2 平均寿命")
    # A1(e)：右切断を無視すると λ を大きく推定する
    lam = 0.3
    m = quad(lambda t: t * lam * exp(-lam * t), 0, 6)[0] / (1 - exp(-6 * lam))
    ok(1 / m > lam, "A1(e)")
    lam, rho = 0.1, 0.1
    a = quad(lambda s: s * lam * exp(-(lam + rho) * s), 0, inf)[0]
    b = quad(lambda s: lam * exp(-(lam + rho) * s), 0, inf)[0]
    near(a / b, 5, 1e-7, "A3")
    th = 3.0
    near(quad(lambda t: 2 * t * t / th ** 2, 0, th)[0], 2 * th / 3, 1e-10, "A4 平均")
    near(quad(lambda l: l * 2 / th * (1 - l / th), 0, th)[0], th / 3, 1e-10, "A4 L*")
    near(th / 2 + (th ** 2 / 12) / (th / 2), 2 * th / 3, 1e-12, "A4 検算")


def check_ex_B():
    lam, b = 0.6, 1.7
    for t in (0.0, 0.8):
        p1 = quad(lambda s: lam * exp(-lam * s) * exp(-b * lam * s), t, inf)[0]
        p0 = quad(lambda s: b * lam * exp(-b * lam * s) * exp(-lam * s), t, inf)[0]
        near(p1, exp(-(1 + b) * lam * t) / (1 + b), 1e-9, "B1 δ=1")
        near(p0, b * exp(-(1 + b) * lam * t) / (1 + b), 1e-9, "B1 δ=0")
    near((1 / (1 + b)) / (1 / ((1 + b) * lam)), lam, 1e-12, "B1 の一致性")
    ok(all(-x * 4.0 > -y * 4.0 for x, y in ((0.01, 0.1), (0.1, 1), (1, 9))), "B1(3) D=0 なら減少し続ける")
    # B3
    r = 5
    g = lambda w: lam ** r * w ** (r - 1) * exp(-lam * w) / factorial(r - 1)
    m1 = quad(lambda w: g(w) / w, 0, inf)[0]
    m2 = quad(lambda w: g(w) / w ** 2, 0, inf)[0]
    near(r * m1, r / (r - 1) * lam, 1e-8, "B3 E[r/W]")
    near((r - 1) ** 2 * (m2 - m1 ** 2), lam ** 2 / (r - 2), 1e-8, "B3 分散")
    s10, s5 = sum(1 / k for k in range(6, 11)), sum(1 / k for k in range(1, 6))
    near(s10, 0.646, 5e-4, "B3 n=10")
    near(s5, 2.283, 5e-4, "B3 n=5")
    near(s10 / s5, 0.28, 0.005, "B3 28%")
    # B4
    d, dl = (6, 4, 3), 2
    M = sum(k * x for k, x in enumerate(d)) + 3 * (20 - sum(d))
    ok(M == 31 and sum(d) == 13, "B4 M")
    ll = lambda l: sum(x * log(exp(-k * l * dl) - exp(-(k + 1) * l * dl)) for k, x in enumerate(d)) - 7 * 3 * dl * l
    est = log(1 + 13 / 31) / dl
    ok(ll(est) > ll(est * 1.01) and ll(est) > ll(est * 0.99), "B4 最大")
    near(est, 0.175, 5e-4, "B4 λ")
    near(2.3026 * (0.6435 - 0.4914), 0.3502, 5e-5, "B4 付表")
    naive = 13 / (2 * 6 + 4 * 4 + 6 * 3 + 6 * 7)
    near(naive, 13 / 88, 1e-12, "B4 総観察時間")
    near(naive, 0.148, 5e-4, "B4(3)")
    l, m = 0.37, 3
    p = 1 - exp(-l * dl)
    Ed = 1 - exp(-m * l * dl)
    EM = sum((k - 1) * (1 - p) ** (k - 1) * p for k in range(1, m + 1)) + m * (1 - p) ** m
    near(Ed / (Ed + EM), p, 1e-12, "B4 E[d]=pE[d+M]")
    ok(p / dl < l, "B4 極限は小さい")
    # B5
    lam, gam = 0.8, 0.5
    norm = 1 / quad(lambda x: gam * exp(-gam * x) * exp(-lam * x), 0, inf)[0]
    ET = dblquad(lambda t, x: t * norm * gam * exp(-gam * x) * lam * exp(-lam * t), 0, 40, lambda x: x, 60)[0]
    near(ET, 1 / (lam + gam) + 1 / lam, 1e-5, "B5 E[T*]")
    near(2 / (1 / (lam + gam) + 1 / lam), lam * (1 + gam / (2 * lam + gam)), 1e-12, "B5 極限")
    near(2 / (1 / 2 + 1), 4 / 3, 1e-12, "B5 γ=λ")


def check_ex_C():
    # C1：n=4, m=(1,1)。並べ替えと取り除き方をすべて数え、X_2 がもとの何番めかの確率を求める
    cnt, tot = {}, 0
    for perm in permutations(range(4)):  # perm[k] は k 番めに短い寿命をもつ部品
        for rem in perm[1:]:
            left = [x for x in perm[1:] if x != rem]
            k = perm.index(left[0]) + 1
            cnt[k] = cnt.get(k, 0) + 1
            tot += 1
    pr = {k: Fr(v, tot) for k, v in cnt.items()}
    ok(pr == {2: Fr(2, 3), 3: Fr(1, 3)}, "C1 X_2 の順位")
    ET = lambda j: sum(Fr(1, 4 - i) for i in range(j))
    ok(sum(p * ET(k) for k, p in pr.items()) == Fr(1, 4) + Fr(1, 2), "C1 E[X_2]=1/γ1+1/γ2")
    # 密度の合計1と、X_2 の分布関数（ワイブル）を、順位の混合と比べる
    f, S = (lambda t: 2 * t * exp(-t * t)), (lambda t: exp(-t * t))
    den = lambda y, x: 4 * f(x) * S(x) * 2 * f(y) * S(y)
    near(dblquad(den, 0, 7, lambda x: x, 7)[0], 1, 1e-7, "C1 密度の合計")
    a = 0.7
    Fk = lambda k: sum(comb(4, j) * (1 - S(a)) ** j * S(a) ** (4 - j) for j in range(k, 5))
    near(dblquad(den, 0, a, lambda x: x, a)[0], 2 / 3 * Fk(2) + 1 / 3 * Fk(3), 1e-8, "C1 X_2 の分布")
    for ms in ((1, 1), (0, 2, 1), (2, 0, 0, 3)):
        r = len(ms)
        gm = [sum(m + 1 for m in ms[k:]) for k in range(r)]
        x = [Fr(k * k + 1, 3) for k in range(1, r + 1)]
        ok(sum(gm[k] * (x[k] - (x[k - 1] if k else 0)) for k in range(r)) == sum((m + 1) * y for m, y in zip(ms, x)), "C1 W")
    for n, r in ((6, 3), (5, 5)):
        ms = [0] * (r - 1) + [n - r]
        gp = 1
        for k in range(r):
            gp *= sum(m + 1 for m in ms[k:])
        ok(gp == factorial(n) // factorial(n - r), "C1(4)")
    # C2：従属な離散の同時分布（同時刻あり）で (1) と (3) を厳密に
    for seed in range(12):
        w = {(t, c): Fr((7 * t + 5 * c + 3 * t * c * (seed + 1) + seed * seed) % 11 + (1 if t != c else 3)) for t in range(1, 5) for c in range(1, 6)}
        s = sum(w.values())
        joint = {k: v / s for k, v in w.items()}
        Ss, F0, F1 = Fr(1), Fr(0), Fr(0)
        for t, y, e, c0 in crude(joint):
            Ss *= 1 - e / y
            F0 += c0
            F1 += e
            St = sum(p for (a, _), p in joint.items() if a > t)
            lo = sum(p for (a, c), p in joint.items() if min(a, c) > t)
            ok(lo <= St <= lo + F0, "C2(1)")
            ok(lo <= Ss <= lo + F0 and lo + F0 == 1 - F1, "C2(3)")
            ok(abs(Ss - St) <= F0, "C2(3) 差")
    lo = (exp(-0.5) + exp(-3.5)) / 2
    F0 = 0.5 * quad(lambda s: 0.3 * exp(-0.7 * s), 0, 5)[0]
    near(lo, 0.3184, 5e-5, "C2 下の限界")
    near(F0, 0.2078, 5e-5, "C2 F0")
    near(lo + F0, 0.526, 5e-4, "C2 上の限界")
    near(0.0498 * 0.6065, 0.0302, 5e-5, "C2 付表")
    near(0.5 * (0.6065 + 0.1353), 0.371, 5e-4, "C2 S(5)")
    # C3：ワイブル（形状2）と一様分布
    ETw = quad(S, 0, 9)[0]
    near(quad(lambda x: x * S(x), 0, 9)[0] / ETw, quad(lambda t: t * t * f(t), 0, 9)[0] / (2 * ETw), 1e-9, "C3(2)")
    Psi = lambda a: quad(S, a, 9)[0] / ETw
    ok(abs(Psi(0.8) - Psi(0.4) ** 2) > 0.01, "C3(3) 指数分布でなければ独立でない")
    lhs = dblquad(lambda x, l: f(l + x) / ETw, 0.3, 9, 0.5, 9)[0]
    near(lhs, Psi(0.8), 1e-7, "C3 同時生存関数")


def check_ex_D():
    S = lambda t: exp(-0.3 * t ** 1.4)
    v = [1.2, 2.0, 3.5, 5.0, inf]
    sv = [S(x) if x < inf else 0.0 for x in v]
    near(sum((a - b) / sv[0] for a, b in zip(sv, sv[1:])), 1, 1e-12, "D1(1) の合計")
    q = 0.8
    den = sv[0] + (1 - q) * (1 - sv[0])
    num = [sv[0] - sv[1] + (1 - q) * (1 - sv[0])] + [a - b for a, b in zip(sv[1:], sv[2:])]
    near(sum(num) / den, 1, 1e-12, "D1(2)(a) の合計")
    # (2)(c)：検査値（T≤2 かどうか）で V2 を 2 か 4 に決めると、差の形の寄与のスコアの期待値は 0 でない
    e = lambda x: exp(-x)
    val = e(1) + (2 * e(2) - e(1)) + (e(2) - e(4)) / (e(1) - e(4)) * (4 * e(4) - e(1)) - 4 * e(4)
    near(val, 0.099, 5e-4, "D1(2)(c) の値")
    con = [lambda l: 1 - exp(-l), lambda l: exp(-l) - exp(-2 * l), lambda l: exp(-l) - exp(-4 * l), lambda l: exp(-4 * l)]
    pr = [1 - e(1), e(1) - e(2), e(2) - e(4), e(4)]
    h = 1e-6
    near(sum(p * (log(c(1 + h)) - log(c(1 - h))) / (2 * h) for p, c in zip(pr, con)), val, 1e-7, "D1(2)(c) を数値微分で")
    # 検査値を使わず V2=2 と決めておけば 0 になる
    pr0, con0 = [1 - e(1), e(1) - e(2), e(2)], con[:2] + [lambda l: exp(-2 * l)]
    near(sum(p * (log(c(1 + h)) - log(c(1 - h))) / (2 * h) for p, c in zip(pr0, con0)), 0, 1e-8, "間隔が決まっていれば 0")
    # 達成の目安 (iii)：真が指数分布（平均5）、L〜U(0,3)、検査は登録後1年ごとに6回。当てはめの極限を求積で求める
    x, w = np.polynomial.legendre.leggauss(40)
    ls = 1.5 * (x + 1)
    w = w * np.exp(-ls / 5) / (w * np.exp(-ls / 5)).sum()
    V = ls[:, None] + np.arange(7)
    sv = np.exp(-V / 5) / np.exp(-ls / 5)[:, None]
    P, pm = sv[:, :-1] - sv[:, 1:], sv[:, -1]

    def kl(k, s, kind):
        Hz = (V / s) ** k
        if kind == "検査時点":  # 見つかった時点を再発時刻とみなし、切断は正しく扱う
            ll = (P * (log(k / s) + (k - 1) * np.log(V[:, 1:] / s) - Hz[:, 1:])).sum(1) - pm * Hz[:, -1] + Hz[:, 0]
        else:  # 区間打ち切りは正しく扱い、kind が「無視」なら切断を無視する
            ll = (P * np.log(np.exp(-Hz[:, :-1]) - np.exp(-Hz[:, 1:]))).sum(1) - pm * Hz[:, -1]
            ll = ll + (Hz[:, 0] if kind == "正しい" else 0)
        return -(w * ll).sum()

    def best(k, kind):
        r = minimize_scalar(lambda u: kl(k, exp(u), kind), bounds=(0.5, 4), method="bounded", options={"xatol": 1e-9})
        return r.fun, exp(r.x)

    for kind in ("正しい", "無視", "検査時点"):
        s1 = best(1.0, kind)[1]
        k = minimize_scalar(lambda q: best(q, kind)[0], bounds=(0.5, 3), method="bounded", options={"xatol": 1e-6}).x
        s = best(k, kind)[1]
        ratio = lambda t: 5 * k / s * (t / s) ** (k - 1)
        if kind == "正しい":
            near(s1, 5, 1e-4, "D1 指数分布：正しい尤度")
            near(k, 1, 1e-3, "D1 ワイブル分布：正しい尤度の形状")
        else:
            ok(s1 > 5, "D1 指数分布：ハザードを小さくする")
            ok(ratio(1) < 1 < ratio(8), "D1 ワイブル分布：偏りの向きが時点によって変わる")


if __name__ == "__main__":
    for fn in (check_random, check_conditional, check_frailty, check_cex_likelihood, check_type2, check_five,
               check_truncation, check_ex_A, check_ex_B, check_ex_C, check_ex_D):
        before = NCHECK
        fn()
        print(f"{fn.__name__}: {NCHECK - before} 件 一致")
    print(f"合計 {NCHECK} 件 一致")
