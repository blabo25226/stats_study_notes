"""第13章の本文・解答の数値と恒等式。

再帰積分は、各段で継続領域 [lo, hi] をそのまま積分区間にしたガウス・ルジャンドル求積で行う。
越える確率は、前段の劣密度と正規分布の裾確率の積分で求める（格子を切り取らない）。
2回のぞく場合は2変量正規の矩形確率、両側の連続監視は反射の級数でも確かめる。
掲載値は、載せた桁の半単位以内であることを判定する。
"""
import itertools
import math
import sys

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import multivariate_normal, norm

Phi = norm.cdf
phi = norm.pdf
fails = []


def chk(name, cond):
    if not cond:
        fails.append(name)
        print("NG", name)


def close(a, b, tol):
    return abs(float(a) - float(b)) <= tol


def shown(name, value, printed, digits):
    """掲載値 printed が value を小数第 digits 位に丸めたものかを見る。"""
    chk(f"{name} {float(value):.8f} != {printed}", close(value, printed, 0.5 * 10 ** (-digits)))


def exit_probs(bounds, times, theta=0.0, nq=200):
    """各回で初めて継続領域 (lo, hi) の外に出る確率。bounds は B の尺度。"""
    x, w = np.polynomial.legendre.leggauss(nq)
    out = []
    xs = ws = dens = None
    prev = 0.0
    for (lo, hi), t in zip(bounds, times):
        dt = t - prev
        sd = math.sqrt(dt)
        if xs is None:
            m = theta * dt
            out.append(float(Phi((lo - m) / sd) + Phi((m - hi) / sd)))
        else:
            m = xs + theta * dt
            out.append(float(np.sum(ws * dens * (Phi((lo - m) / sd) + Phi((m - hi) / sd)))))
        lo_i = max(lo, -12.0)
        hi_i = min(hi, 12.0)
        new_x = 0.5 * (hi_i - lo_i) * x + 0.5 * (hi_i + lo_i)
        new_w = 0.5 * (hi_i - lo_i) * w
        if xs is None:
            new_d = phi((new_x - theta * dt) / sd) / sd
        else:
            new_d = (phi((new_x[:, None] - xs[None, :] - theta * dt) / sd) / sd) @ (ws * dens)
        xs, ws, dens, prev = new_x, new_w, new_d, t
    return out


def times_eq(K):
    return [(k + 1) / K for k in range(K)]


def two_sided(K, c):
    """毎回 |Z_k|>=c（B の壁は c*sqrt(t_k)）の累積。"""
    t = times_eq(K)
    return np.cumsum(exit_probs([(-c * math.sqrt(s), c * math.sqrt(s)) for s in t], t))


def flat(K, C):
    """毎回 |B(t_k)|>=C の累積。"""
    t = times_eq(K)
    return np.cumsum(exit_probs([(-C, C) for _ in t], t))


def naive(K, c):
    return float(two_sided(K, c)[-1])


def one_sided(cs, ts, lo1=-12.0, theta=0.0):
    """片側 Z_k<c_k が継続領域。lo1 は第1解析の継続領域の下端（Z の尺度）。"""
    bounds = [(-12.0 if k else lo1 * math.sqrt(t), c * math.sqrt(t)) for k, (c, t) in enumerate(zip(cs, ts))]
    return exit_probs(bounds, ts, theta=theta)


def solve_bounds(ts, spends):
    cs = [float(norm.isf(spends[0]))]
    for k in range(1, len(ts)):
        cs.append(brentq(lambda c: one_sided(cs + [c], ts[:k + 1])[-1] - spends[k], 0.0, 6.0, xtol=1e-12))
    return cs


def both_continuous(c):
    return 4 * sum((-1) ** j * (1 - Phi((2 * j + 1) * c)) for j in range(20))


def bias(t1, c, theta):
    return (1 / t1 - 1) * math.sqrt(t1) * phi((c - theta * t1) / math.sqrt(t1))


def bias_quad(t1, c, theta):
    sd = math.sqrt(t1)

    def dens(x):
        return phi((x - theta * t1) / sd) / sd

    stop, _ = quad(lambda x: (x / t1 - theta) * dens(x), c, c + 12 * sd, epsabs=1e-10)
    cont, _ = quad(lambda x: (x - theta * t1) * dens(x), c - 12 * sd, c, epsabs=1e-10)
    return stop + cont


def run_checks():
    # コイン4回（本文）と6回（演習13-A4）
    def coin(n, first):
        two = one = 0
        for bits in itertools.product([0, 1], repeat=n):
            if sum(bits[:first]) == first or sum(bits) >= n - 1:
                two += 1
            if sum(bits) >= n - 1:
                one += 1
        return two, one

    chk("coin4", coin(4, 2) == (6, 5))
    chk("coin6", coin(6, 3) == (11, 7))
    chk("corr", close(math.sqrt(4 / 9), 2 / 3, 1e-15))

    # 2回のぞく
    z = float(norm.ppf(0.975))
    rho = math.sqrt(0.5)
    cov = [[1.0, rho], [rho, 1.0]]

    def F(a, b):
        return float(multivariate_normal.cdf([a, b], mean=[0.0, 0.0], cov=cov, abseps=1e-10, releps=1e-10))

    c = 1.96
    p2 = 1.0 - (F(c, c) - F(c, -c) - F(-c, c) + F(-c, -c))
    chk("2look two ways", close(two_sided(2, c)[-1], p2, 1e-6))
    shown("2look", p2, 0.0831, 4)
    shown("2look second", two_sided(2, c)[-1] - two_sided(2, c)[0], 0.0331, 4)
    shown("2look 2.176", two_sided(2, 2.176)[-1], 0.0503, 4)
    shown("2look 2.178", two_sided(2, 2.178)[-1], 0.0500, 4)
    shown("2look root", brentq(lambda a: two_sided(2, a)[-1] - 0.05, 2.0, 2.4), 2.178, 3)

    # 表13.1
    table = {
        "const196": (two_sided(5, 1.96), [0.0500, 0.0831, 0.1072, 0.1262, 0.1417]),
        "pocock": (two_sided(5, 2.413), [0.0158, 0.0275, 0.0366, 0.0439, 0.0500]),
        "obf": (flat(5, 2.040), [0.0000, 0.0013, 0.0089, 0.0256, 0.0500]),
    }
    for name, (got, want) in table.items():
        print(name, np.round(got, 6))
        for k, (g, v) in enumerate(zip(got, want)):
            shown(f"{name} look{k+1}", g, v, 4)
    for k, v in enumerate([4.562, 3.226, 2.634, 2.281, 2.040]):
        shown(f"obf z{k+1}", 2.040 * math.sqrt(5 / (k + 1)), v, 3)
    shown("pocock root", brentq(lambda a: two_sided(5, a)[-1] - 0.05, 2.2, 2.6), 2.413, 3)
    shown("obf root", brentq(lambda a: flat(5, a)[-1] - 0.05, 1.9, 2.2), 2.040, 3)
    chk("quadrature stable", close(two_sided(5, 2.413)[-1],
                                   sum(exit_probs([(-2.413 * math.sqrt(t), 2.413 * math.sqrt(t))
                                                   for t in times_eq(5)], times_eq(5), nq=400)), 1e-10))

    # 連続と離散は同じ側数・同じ水準で比べる
    shown("disc wall 1.96 two-sided", flat(5, 1.96)[-1], 0.0610, 4)
    shown("cont wall 1.96 two-sided", both_continuous(1.96), 0.1000, 4)
    shown("cont two-sided 5% wall", brentq(lambda a: both_continuous(a) - 0.05, 1.8, 2.8), 2.241, 3)

    # 消費関数の値と図13.2の座標
    obf_spend = lambda t, a: 2 - 2 * Phi(norm.isf(a / 2) / math.sqrt(t))
    poc_spend = lambda t: 0.05 * math.log(1 + (math.e - 1) * t)
    shown("obf spend .2", obf_spend(0.2, 0.05), 1.17e-5, 7)
    shown("obf spend .4", obf_spend(0.4, 0.05), 0.00194, 5)
    shown("poc spend .2", poc_spend(0.2), 0.0148, 4)
    shown("poc spend .4", poc_spend(0.4), 0.0262, 4)
    fig_obf = [0, 0, 0, 0, 1, 9, 35, 92, 194, 348, 557, 822, 1140, 1506, 1915, 2363, 2843, 3351, 3883, 4434, 5000]
    fig_poc = [0, 412, 793, 1147, 1477, 1787, 2079, 2354, 2616, 2864, 3101, 3326, 3543, 3750, 3949, 4140,
               4324, 4502, 4674, 4839, 5000]
    for i in range(21):
        t = i * 0.05
        shown(f"fig obf {i}", obf_spend(t, 0.05) if i else 0.0, fig_obf[i] / 1e5, 5)
        shown(f"fig poc {i}", poc_spend(t), fig_poc[i] / 1e5, 5)
    # OBF型を各側 0.025 で使うと、第1回の境界は離散OBFより高い
    shown("z_0.0125", norm.isf(0.0125), 2.2414, 4)
    chk("obf-spend first bound", norm.isf(2 - 2 * Phi(norm.isf(0.0125) / math.sqrt(0.2))) > 4.562)

    # 片側 alpha*(t)=alpha t の境界と、時刻を統計量で選ぶ反例
    a = 0.025
    c_late = solve_bounds([0.5, 1.0], [a / 2, a / 2])
    c_early = solve_bounds([0.5, 0.75, 1.0], [a / 2, a / 4, a / 4])
    shown("c1", c_late[0], 2.2414, 4)
    shown("c2 late", c_late[1], 2.1251, 4)
    shown("c2 late 3", c_late[1], 2.125, 3)
    shown("c2 early", c_early[1], 2.2885, 4)
    shown("c3 early", c_early[2], 2.2296, 4)
    early = one_sided(c_early, [0.5, 0.75, 1.0], lo1=1.5)
    late = exit_probs([(-12.0, 1.5 * math.sqrt(0.5)), (-12.0, c_late[1])], [0.5, 1.0])
    p_adapt = a / 2 + sum(early[1:]) + late[1]
    print("adapt", p_adapt)
    shown("adapt", p_adapt, 0.0259, 4)

    # 無益性を足す例（定理13.13の直後）
    ts = [0.5, 1.0]
    # one_sided の第1回の越えには下側（無益）が含まれるので、上側の a/2 に第2回を足す
    p_fut = a / 2 + one_sided(c_late, ts, lo1=1.0)[1]
    c2_low = brentq(lambda x: a / 2 + one_sided([c_late[0], x], ts, lo1=1.0)[1] - a, 1.0, 3.0, xtol=1e-12)
    p_ignored = sum(one_sided([c_late[0], c2_low], ts))
    print("fut", p_fut, "c2low", c2_low, "ignored", p_ignored)
    shown("fut alpha", p_fut, 0.0224, 4)
    shown("fut c2", c2_low, 2.033, 3)
    shown("fut ignored", p_ignored, 0.0287, 4)

    # 中間推定値を入れた条件つき検出力
    za = float(norm.ppf(0.8))
    b80 = (1.96 + za * math.sqrt(0.5)) / 2
    p80 = 1 - Phi(b80 / math.sqrt(0.5))
    b20 = (1.96 - za * math.sqrt(0.5)) / 2
    p20 = 1 - Phi(b20 / math.sqrt(0.5))
    shown("b80", b80, 1.278, 3)
    shown("plugin80", p80, 0.0354, 4)
    shown("plugin20", p20, 0.167, 3)

    # 偏り
    shown("bias0", bias(0.5, 1.8, 0.0), 0.0110, 4)
    shown("bias2", bias(0.5, 1.8, 2.0), 0.1487, 4)
    chk("bias two ways", close(bias(0.5, 1.8, 0.0), bias_quad(0.5, 1.8, 0.0), 1e-6))
    chk("bias two ways 2", close(bias(0.5, 1.8, 2.0), bias_quad(0.5, 1.8, 2.0), 1e-6))
    sd = math.sqrt(0.5)
    s = 1.8 / sd
    shown("cond bias", (sd * phi(s) / (1 - Phi(s))) / 0.5, 4.051, 3)

    # 重みの反例と演習13-B1
    chk("weight", close(0.5 * (0.4 + 0.2), 0.3, 1e-15) and close((4 + 1 + 1 + 1) / 25, 0.28, 1e-15))
    chk("b1", close(0.5 * (0.2 + 0.2), 0.2, 1e-15) and close((1 + 1 + 1 + 4) / 25, 0.28, 1e-15))

    # 段階順序の p 値と中央値不偏推定（例題13.2）
    def p_stage2(th, t1=0.5, cc=2.0, b=1.7):
        cov2 = [[t1, t1], [t1, 1.0]]
        return 1 - float(multivariate_normal.cdf([cc, b], mean=[th * t1, th], cov=cov2,
                                                 abseps=1e-10, releps=1e-10))

    med = brentq(lambda th: p_stage2(th) - 0.5, -2.0, 6.0, xtol=1e-10)
    print("median2", med)
    shown("median2", med, 1.697, 3)

    # 正準形の共分散：正規2群の式
    chk("I ratio", close(math.sqrt(5 / 10), math.sqrt(0.5), 1e-15))
    # 演習13-A2、B3
    chk("a2", close(0.025 * 0.6 ** 3, 0.0054, 1e-12) and close(0.025 - 0.0054, 0.0196, 1e-12))
    chk("b3", close(0.025 * 0.25, 0.00625, 1e-15) and close(0.025 - 0.00625, 0.01875, 1e-15))

    if fails:
        print("FAIL", len(fails))
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(run_checks())
