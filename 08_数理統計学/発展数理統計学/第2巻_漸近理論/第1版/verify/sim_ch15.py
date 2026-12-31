"""第15章の数値実験（計算機を使う）：ベルヌーイ試行の事後分布と正規近似の全変動。

以下は結果を見る前に決めて固定した。
シード 20261238（n ごとに SeedSequence で分ける）。反復 R = 2000。theta0 = 0.3。
設計書 §3.0 は反復ごとに子生成器を割り当てるが、この実験は標本の大きさ n ごとに1本ずつ分けている。
事前分布 Be(2,8), Be(8,2), Be(1,1)。n = 25, 100, 400, 1600, 6400。
T_n = TV(Be(a+S, b+n-S), N(S/n, theta0(1-theta0)/n))、D_n = TV(事後 Be(2,8), 事後 Be(8,2))。
全変動は格子（中心±14標準偏差、8001点）の台形公式と、[0,1]の外の正規分布の質量で計算する。
合否：(C1) 4つの量の平均が n について単調減少。
(C2) n = 400, 1600 で、4つの量の平均の比 (n の値)/(4n の値) が [1.6, 2.4]。
(C3) すべての平均で SE/平均 <= 0.02。
合否を外れたら、そのまま記録し、シードや基準は変えない。
実行環境：Windows、Python 3.12.5、NumPy 1.26.4、SciPy 1.13.1、Matplotlib 3.8.4。
"""
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import stats

SEED = 20261238
R = 2000
T0 = 0.3
NS = [25, 100, 400, 1600, 6400]
PRIORS = [(2, 8), (8, 2), (1, 1)]


def one_n(args):
    n, ss = args
    rng = np.random.default_rng(ss)
    S = rng.binomial(n, T0, R)
    uniq, inv = np.unique(S, return_inverse=True)
    sd = np.sqrt(T0 * (1 - T0) / n)
    vals = np.empty((4, len(uniq)))
    for k, s in enumerate(uniq):
        x = s / n
        lo = max(0.0, min(x, 0.3) - 14 * sd)
        hi = min(1.0, max(x, 0.3) + 14 * sd)
        g = np.linspace(lo, hi, 8001)[1:-1]
        dg = g[1] - g[0]
        nor = stats.norm.pdf(g, x, sd)
        outside = stats.norm.cdf(0, x, sd) + stats.norm.sf(1, x, sd)
        dens = [stats.beta.pdf(g, a + s, b + n - s) for a, b in PRIORS]
        for j in range(3):
            vals[j, k] = 0.5 * (np.sum(np.abs(dens[j] - nor)) * dg + outside)
        vals[3, k] = 0.5 * np.sum(np.abs(dens[0] - dens[1])) * dg
    full = vals[:, inv]
    return n, full.mean(axis=1), full.std(axis=1, ddof=1) / np.sqrt(R)


def main():
    seeds = np.random.SeedSequence(SEED).spawn(len(NS))
    with ProcessPoolExecutor(max_workers=5) as ex:
        res = list(ex.map(one_n, zip(NS, seeds)))
    names = ["Be(2,8)", "Be(8,2)", "Be(1,1)", "D_n"]
    mean = {n: m for n, m, _ in res}
    se = {n: s for n, _, s in res}
    for n in NS:
        print(n, " ".join(f"{names[j]}={mean[n][j]:.5f}({se[n][j]:.5f})" for j in range(4)))
    c1 = all(mean[NS[i + 1]][j] < mean[NS[i]][j] for i in range(len(NS) - 1) for j in range(4))
    ratios = {n: mean[n] / mean[4 * n] for n in (400, 1600)}
    for n, r in ratios.items():
        print("ratio", n, np.round(r, 3))
    c2 = all(((r >= 1.6) & (r <= 2.4)).all() for r in ratios.values())
    rel = max((se[n] / mean[n]).max() for n in NS)
    c3 = rel <= 0.02
    print("C1", c1, "C2", c2, "C3", c3, "max rel SE", rel)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"mathtext.fontset": "cm", "font.size": 11, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    styles = [("o-", "Be(2,8)"), ("s-", "Be(8,2)"), ("^-", "Be(1,1)"), ("d:", "$D_n$")]
    for j, (st, lab) in enumerate(styles):
        ax.loglog(NS, [mean[n][j] for n in NS], st, label=lab, markersize=4)
    ax.loglog(NS, [mean[400][2] * np.sqrt(400 / n) for n in NS], "k--", lw=0.8, label="$n^{-1/2}$")
    ax.set_xlabel("$n$")
    ax.set_ylabel("mean total variation")
    ax.legend(fontsize=9)
    fig.tight_layout()
    out = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch15_tv.pdf"
    fig.savefig(out, metadata={"CreationDate": None})
    return 0 if (c1 and c2 and c3) else 1


if __name__ == "__main__":
    sys.exit(main())
