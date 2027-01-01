"""第14章の本文・解答の数値と恒等式。

本文の式とは別の方法（全列挙、2変量正規の矩形確率、事後分布の直接の数値積分、
r の格子上の最小化）でも同じ値になることを確かめる。不一致なら非0で終わる。
"""
import itertools
import math
import sys
from fractions import Fraction as F

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import chi2, multivariate_normal, norm

Phi, Q, phi = norm.cdf, norm.sf, norm.pdf
Z = float(norm.isf(0.025))
fails = []


def chk(name, cond):
    if not cond:
        fails.append(name)
        print("NG", name)


def near(a, b, tol):
    return abs(float(a) - float(b)) <= tol


def piecewise(f, pts, lo=-9.0, hi=9.0):
    ed = [lo, *pts, hi]
    return sum(quad(f, a, b, limit=200)[0] for a, b in zip(ed[:-1], ed[1:]))


def naive_level(alpha, r, pts=()):
    z = norm.isf(alpha)
    return piecewise(lambda v: Q((z * math.sqrt(1 + r(v)) - v) / math.sqrt(r(v))) * phi(v), pts)


def rule_a(v):
    if v <= 0:
        return 100.0
    if v < Z:
        return min(max(Z**2 / v**2 - 1, 0.01), 100.0)
    return 0.01


rule_a.points = [0.0, Z / math.sqrt(101), Z / math.sqrt(1.01), Z]


def rule_c(v):
    return 4.0 if Z / math.sqrt(2) <= v < Z else 1.0


rule_c.points = [Z / math.sqrt(2), Z]


def bayes_seq(K, z=Z, npt=400):
    """t=k/K で Z_k>=z を1回でも満たす確率（帰無）。ガウス・ルジャンドル求積。"""
    x, w = np.polynomial.legendre.leggauss(npt)
    t = np.arange(1, K + 1) / K
    total = 0.0
    for k, tk in enumerate(t):
        hi, lo = z * math.sqrt(tk), -8 * math.sqrt(tk)
        v = lo + (hi - lo) * (x + 1) / 2
        if k == 0:
            total += Q(z)
            f = phi(v / math.sqrt(tk)) / math.sqrt(tk)
        else:
            sd = math.sqrt(tk - t[k - 1])
            total += np.sum(ww * f * Q((hi - u) / sd))
            f = (phi((v[:, None] - u[None, :]) / sd) / sd) @ (ww * f)
        u, ww = v, w * (hi - lo) / 2
    return float(total)


def bayes_oc(K, z, th, npt=400):
    """t=k/K で Z_k>=z で中止する規則の、中止確率と平均の情報時間（ドリフト th）。"""
    x, w = np.polynomial.legendre.leggauss(npt)
    t = np.arange(1, K + 1) / K
    total, info = 0.0, 0.0
    for k, tk in enumerate(t):
        hi, lo = z * math.sqrt(tk), th * tk - 9 * math.sqrt(tk)
        v = lo + (hi - lo) * (x + 1) / 2
        if k == 0:
            p = Q((hi - th * tk) / math.sqrt(tk))
            f = phi((v - th * tk) / math.sqrt(tk)) / math.sqrt(tk)
        else:
            dt = tk - t[k - 1]
            sd = math.sqrt(dt)
            p = np.sum(ww * f * Q((hi - u - th * dt) / sd))
            f = (phi((v[:, None] - u[None, :] - th * dt) / sd) / sd) @ (ww * f)
        total += p
        info += tk * p
        u, ww = v, w * (hi - lo) / 2
    return float(total), float(info + 1 - total)


def coin_levels():
    """2回投げた後に 1 回か 4 回追加する例を全列挙する。"""
    fixed = {1: 3, 4: 5}
    lv = {m: F(sum(sum(s) >= c for s in itertools.product((0, 1), repeat=2 + m)), 2 ** (2 + m))
          for m, c in fixed.items()}
    adapt, crp = F(0), F(0)
    A = {}
    for x in itertools.product((0, 1), repeat=2):
        cond = {m: F(sum(sum(x) + sum(y) >= c for y in itertools.product((0, 1), repeat=m)), 2**m)
                for m, c in fixed.items()}
        adapt += F(1, 4) * max(cond.values())
        A[sum(x)] = cond[1]
        if sum(x) == 2:
            crp += F(1, 4) * F(sum(sum(y) >= 3 for y in itertools.product((0, 1), repeat=4)), 16)
    return lv, adapt, crp, A


def post_prob_numeric(y, comps, s2=0.01):
    """混合事前分布の事後確率 P(theta>0|y) を直接の数値積分で求める。"""
    def dens(th):
        return sum(w * norm.pdf(th, m, math.sqrt(v)) for m, v, w in comps) * norm.pdf(y, th, math.sqrt(s2))
    pos = piecewise(dens, [0.0, max(y, 0.01), 1.0], lo=0.0, hi=9.0)
    neg = piecewise(dens, [-1.0, min(y, -0.01)], lo=-9.0, hi=0.0)
    return pos / (pos + neg)


def post_prob(y, comps, s2=0.01):
    L, pr = [], []
    for m, v, w in comps:
        pv = 1 / (1 / v + 1 / s2)
        pm = pv * (m / v + y / s2)
        L.append(w * norm.pdf(y, m, math.sqrt(v + s2)))
        pr.append(Phi(pm / math.sqrt(pv)))
    wt = [a / sum(L) for a in L]
    return sum(a * b for a, b in zip(wt, pr)), wt[0]


def mix(y0):
    return [(y0, 0.02, 0.5), (0.0, 1.0, 0.5)]


def mix_level(y0, theta=0.0):
    yc = brentq(lambda y: post_prob(y, mix(y0))[0] - 0.975, -1, 2)
    return float(Q((yc - theta) / 0.1)), yc


def pp_level(y0, a):
    return float(Q(Z * math.sqrt(1 + a) - a * 10 * y0))


def check_fix():
    """図14.1の r=4 の線、外部情報の過誤が名目を超える y0、3段階の結合の恒等式。"""
    for v1, v2 in ((-1.6, 2.99), (3.1, 0.64)):
        chk("fig r=4 line", near(v1 + 2 * v2, Z * math.sqrt(5), 0.01))
    y_star = 0.1 * Z * (math.sqrt(1.5) - 1) / 0.5
    chk("y0 threshold", near(y_star, 0.088, 0.0005) and near(pp_level(y_star, 0.5), 0.025, 1e-12))
    chk("y0=0.05 below", pp_level(0.05, 0.5) < 0.025)
    w1, w2, w3 = 0.5, 0.6, math.sqrt(1 - 0.25 - 0.36)
    for v in (-1.0, 0.3, 2.0):
        lhs = quad(lambda t: Q((Z - w1 * v - w3 * norm.isf(t)) / w2), 0, 1, limit=200)[0]
        chk("3-stage", near(lhs, Q((Z - w1 * v) / math.sqrt(w2**2 + w3**2)), 1e-6))


def main():
    check_fix()
    # 章頭のコインの例
    lv, adapt, crp, A = coin_levels()
    chk("coin fixed", lv == {1: F(1, 8), 4: F(7, 64)})
    chk("coin adaptive", adapt == F(5, 32))
    chk("coin crp", crp == F(5, 64) and A == {2: F(1, 2), 1: F(0), 0: F(0)})

    # 逆正規結合・フィッシャー
    chk("P2=P1", near(Q(Z / math.sqrt(2)), 0.0829, 5e-5))
    c = math.exp(-chi2.isf(0.025, 4) / 2)
    chk("chi4", near(chi2.isf(0.025, 4), 11.143, 5e-4))
    chk("fisher c", near(c, 0.00380, 5e-6))
    chk("fisher level", near(c * (1 - math.log(c)), 0.025, 1e-12))
    # 一様でない離散の p 値でも E g(P1) <= int g
    pv = np.array([sum(math.comb(5, j) for j in range(k, 6)) / 32 for k in range(6)])
    pm = np.array([math.comb(5, k) / 32 for k in range(6)])
    g = np.minimum(1, c / pv)
    chk("fisher discrete", np.dot(pm, g) <= c * (1 - math.log(c)))

    # 早期中止つき2段階（例題14.1）
    c1 = norm.isf(0.0125)
    chk("c1", near(c1, 2.2414, 5e-5))

    def lvl(c2, a0):
        f = lambda v: Q((c2 - math.sqrt(0.5) * v) / math.sqrt(0.5)) * phi(v)
        return 0.0125 + quad(f, norm.isf(a0) if a0 < 1 else -9, c1)[0]

    c2 = brentq(lambda x: lvl(x, 1) - 0.025, 1.5, 3)
    c2f = brentq(lambda x: lvl(x, 0.5) - 0.025, 1.5, 3)
    chk("c2", near(c2, 2.125, 5e-4))
    chk("c2 futility", near(c2f, 2.121, 5e-4))
    mvn = multivariate_normal(mean=[0, 0], cov=[[1, math.sqrt(0.5)], [math.sqrt(0.5), 1]])
    chk("c2 bivariate", near(1 - mvn.cdf([c1, c2]), 0.025, 2e-5))
    chk("reidai comb", near((1.881 + 1.751) / math.sqrt(2), 2.568, 1e-3))

    # 条件つき過誤
    chk("crp reidai", near(Q((1.96 - math.sqrt(0.5)) / math.sqrt(0.5)), 0.0383, 1e-4))
    chk("crp table", near(Q(1.77), 0.0384, 5e-5))

    # 素朴な症例数再設定
    for alpha, total in ((0.025, 0.0616), (0.05, 0.1146)):
        z = norm.isf(alpha)
        closed = alpha + math.exp(-z * z / 2) / 4
        chk(f"sup {alpha}", near(closed, total, 5e-5))
        rr = np.exp(np.linspace(math.log(1e-9), math.log(1e9), 3000))

        def pointwise(v):
            return float(np.max(Q((z * np.sqrt(1 + rr) - v) / np.sqrt(rr)))) * phi(v)

        num = piecewise(pointwise, [0.0, z])
        chk(f"sup grid {alpha}", near(num, closed, 3e-5) and num < closed)

    # r の範囲を制限した場合（本文の数値）
    def best(lo, hi):
        def r(v):
            cands = [lo, hi]
            if 0 < v < Z:
                cands.append(min(max(Z**2 / v**2 - 1, lo), hi))
            return min(cands, key=lambda s: (Z * math.sqrt(1 + s) - v) / math.sqrt(s))
        pts = sorted({0.0, Z / math.sqrt(1 + min(hi, 1e6)), Z / math.sqrt(1 + lo), Z})
        return naive_level(0.025, r, pts=pts)

    chk("r in [1,4]", near(best(1, 4), 0.0325, 5e-5))
    chk("r>=1", near(best(1, 1e10), 0.0433, 5e-5))
    chk("rule C safe", naive_level(0.025, rule_c, pts=rule_c.points) <= 0.025)
    for r0 in (0.5, 1.0, 3.0):
        w1 = 1 / math.sqrt(1 + r0)
        g = lambda v, r: (Z * math.sqrt(1 + r) - v) / math.sqrt(r)
        ok = all(g(v, r) >= g(v, r0) - 1e-12 for v in np.linspace(-3, 4, 141)
                 for r in r0 * np.exp(np.linspace(-4, 4, 81))
                 if (v >= Z * w1 and r >= r0) or (v <= Z * w1 and r <= r0))
        chk(f"safe region {r0}", ok)

    # ベイズ流の逐次判定
    chk("bayes K1", near(bayes_seq(1), 0.025, 1e-10))
    two = multivariate_normal(mean=[0, 0], cov=[[1, math.sqrt(0.5)], [math.sqrt(0.5), 1]])
    chk("bayes K2", near(bayes_seq(2), 1 - two.cdf([Z, Z]), 2e-5) and near(bayes_seq(2), 0.0416, 5e-5))
    chk("bayes K5", near(bayes_seq(5), 0.0709, 5e-5))
    chk("bayes K10", near(bayes_seq(10), 0.0968, 5e-5))
    cp = brentq(lambda z: bayes_seq(5, z) - 0.025, 2, 3)
    chk("pocock one-sided", near(cp, 2.413, 5e-4))

    # 動作特性の表（vartheta=2.8、等間隔5回）
    for z, a0_, p1, n1_ in ((1.96, 0.0709, 0.848, 0.578), (2.413, 0.0250, 0.708, 0.707)):
        for th, want in ((0.0, a0_), (2.8, p1)):
            rej, info = bayes_oc(5, z, th)
            chk(f"oc {z} {th}", near(rej, want, 6e-4))
            if th:
                chk(f"oc info {z}", near(info, n1_, 6e-4))
    chk("oc fixed", near(Q(1.96 - 2.8), 0.800, 5e-4))
    # 固定重みと統合重みの検出力（delta=theta*sqrt(n1/2)=1.4）
    for r_, fw, pw in ((4.0, 0.844, 0.879), (0.25, 0.317, 0.347)):
        chk(f"weights {r_}", near(Q(1.96 - 1.4 * (1 + math.sqrt(r_)) / math.sqrt(2)), fw, 5e-4)
            and near(Q(1.96 - 1.4 * math.sqrt(1 + r_)), pw, 5e-4))
    # 条件つき検出力 0.9 にする第2段階の人数（例題14.2）
    need = math.ceil(2 * ((1.77 + 1.2816) / 0.4) ** 2)
    chk("n2", need == 117 and Q(1.77 - 0.4 * math.sqrt(117 / 2)) >= 0.9 > Q(1.77 - 0.4 * math.sqrt(116 / 2)))

    # 冪事前分布（数値積分で事後平均と分散を確かめる）
    y, y0, s2, s02, a = 0.2, 0.4, 1 / 50, 1 / 100, 0.25
    d = lambda t: norm.pdf(y, t, math.sqrt(s2)) * norm.pdf(y0, t, math.sqrt(s02)) ** a
    m0 = quad(d, -3, 3)[0]
    m1 = quad(lambda t: t * d(t), -3, 3)[0] / m0
    v1 = quad(lambda t: (t - m1) ** 2 * d(t), -3, 3)[0] / m0
    chk("power prior A4", near(m1, 20 / 75, 1e-8) and near(v1, 1 / 75, 1e-8))
    # 階層モデル: theta, theta0 ~ N(mu, tau2)、mu を平坦にして theta|y0 の分散
    tau2 = 0.03
    cov = np.array([[tau2, 0], [0, tau2]])
    prec = np.linalg.inv(cov + np.diag([0, s02]))  # (theta, y0) | mu
    one = np.ones(2)
    P = prec - np.outer(prec @ one, one @ prec) / (one @ prec @ one)  # mu を平坦で積分
    chk("hierarchical", near(1 / P[0, 0], s02 + 2 * tau2, 1e-12))

    # 固定した y0 のもとの第1種の過誤と検出力
    for yy, k, lev in ((0.0, 2.400, 0.0082), (0.2, 1.400, 0.0807), (0.3, 0.900, 0.1839)):
        kk = Z * math.sqrt(1.5) - 5 * yy
        chk(f"pp k {yy}", near(kk, k, 6e-4) and near(Q(kk), lev, 5e-5))
    chk("pp power .3", near(Q(Z * math.sqrt(1.5) - 1.5 - 3), 0.982, 5e-4))
    chk("fixed power .3", near(Q(Z - 3), 0.851, 5e-4))
    chk("pp power y0=0", near(Q(Z * math.sqrt(1.5) - 3), 0.726, 5e-4))
    # 外部データが確率変数で theta0=theta の場合
    for aa in (0.25, 0.5, 1.0):
        chk("random y0 level", Q(Z * math.sqrt(1 + aa) / math.sqrt(1 + aa * aa)) <= 0.025 + 1e-12)
    chk("pooled power", near(Q(Z - 0.3 * math.sqrt(200)), 0.989, 5e-4))
    # 両側: 非対称な棄却域は theta>0 で対称な棄却域より強い
    asym = lambda d_: Q(norm.isf(0.04) - d_) + Phi(-norm.isf(0.01) - d_)
    sym = lambda d_: Q(norm.isf(0.025) - d_) + Phi(-norm.isf(0.025) - d_)
    chk("two-sided level", near(asym(0), 0.05, 1e-12))
    chk("two-sided power", near(asym(2), 0.598, 5e-4) and near(sym(2), 0.516, 5e-4))

    # 頑健な混合事前分布
    for yy in (0.0, 0.3, 1.0):
        lev, yc = mix_level(yy)
        chk(f"mix numeric {yy}", near(post_prob_numeric(yc, mix(yy)), 0.975, 1e-6))
    chk("mix y0=0", near(mix_level(0.0)[0], 0.0109, 5e-5))
    chk("mix y0=.3", near(mix_level(0.3)[0], 0.0834, 5e-5))
    chk("mix y0=1.5", near(mix_level(1.5)[0], 0.0244, 5e-5))
    grid = np.linspace(0, 1.5, 301)
    levs = [mix_level(v)[0] for v in grid]
    i = int(np.argmax(levs))
    chk("mix max", near(levs[i], 0.0836, 1e-4) and near(grid[i], 0.31, 0.011))
    chk("mix power .3", near(mix_level(0.3, 0.3)[0], 0.947, 5e-4))
    print("mix max", levs[i], grid[i])

    # 演習
    chk("A1", near((1.2816 + 2.0537) / math.sqrt(2), 2.358, 1e-3) and 0.10 * 0.02 < c)
    chk("A2", near((1.96 - 0.8 * 1.5) / 0.6, 1.2667, 1e-4) and near(Q(1.27), 0.1020, 5e-5))
    chk("A3", near(Phi(2.0), 0.97725, 5e-6))
    z05 = norm.isf(0.05)
    r = (1.645 / 1.2) ** 2 - 1
    chk("B1 r", near(r, 0.879, 5e-4))
    chk("B1 cond", near(Q(math.sqrt(1.645**2 - 1.44)), 0.130, 5e-4))
    chk("B1 sup", near(0.05 + math.exp(-z05**2 / 2) / 4, 0.1146, 5e-5))
    # B2: 予測確率を事後分布の数値積分と比べる
    t, b = 0.5, 1.0
    num = quad(lambda th: Q((Z - b - th * (1 - t)) / math.sqrt(1 - t)) * norm.pdf(th, b / t, math.sqrt(1 / t)),
               -15, 20)[0]
    closed = Q((Z * math.sqrt(t) - b / math.sqrt(t)) / math.sqrt(1 - t))
    chk("B2", near(num, closed, 1e-8))
    chk("B2 values", near((1.96 * math.sqrt(0.5) - math.sqrt(2)) / math.sqrt(0.5), -0.04, 1e-3)
        and near((1.96 - 2) / math.sqrt(0.5), -0.0566, 1e-3))
    chk("B3", near(1.96 * math.sqrt(2) - 2, 0.772, 5e-4) and near(Q(0.77), 0.2206, 5e-5)
        and near(Phi(1.23), 0.8907, 5e-5) and near(Q(-0.04), 0.5160, 5e-5))
    w = post_prob(0.0, mix(0.3))[1]
    ratio = math.sqrt(1.01 / 0.03) * math.exp(-1.5)
    chk("B4", near(ratio / (1 + ratio), w, 2e-3) and near(w, 0.564, 5e-4) and near(ratio, 1.295, 5e-3))

    if "--fig" in sys.argv:
        print("pp", " ".join(f"({v:.2f},{pp_level(v, 0.5):.4f})" for v in np.arange(0, 0.41, 0.05)))
        print("mix", " ".join(f"({v:.2f},{mix_level(v)[0]:.4f})"
                              for v in [*np.arange(0, 0.71, 0.05), 0.8, 0.9, 1.0]))
    print("NG count", len(fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
