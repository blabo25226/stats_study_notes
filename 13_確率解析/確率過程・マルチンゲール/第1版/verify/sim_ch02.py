"""PR3 第2章：破産問題の数値実験と図 fig:02-sim。

目的：定理 thm:ruin の P(S_tau=b) と E[tau] を乱数で検査する（証明の代わりではない）。
  対称（p=1/2）と非対称（p=18/38）で、a+b=20 とし、a=2,4,...,18 と変える。

設定（結果を見る前に固定した）
  シード 20261229。条件ごとに独立な系列（SeedSequence.spawn）を使い、並列に計算する。
  条件は 2 x 9 = 18 個、反復数は条件ごとに 4万回。時刻は離散なので、離散化の誤差はない。
  tau を途中で打ち切らない（すべての道が境界に届くまで進める）。

合否の基準（結果を見る前に固定した）
  比較は 18 x 2 = 36 個。どれも |推定値-理論値| <= 4 SE。SE は、確率では sqrt(x(1-x)/N)（x は推定値）、
  回数では標本標準偏差/sqrt N。確率の SE は 0.0025 以下（sqrt(1/4/40000) が上限）。
  失敗条件の確認：a=b=10、p=18/38 の推定値と、対称な場合の値 1/2・100 回との差が、どちらも 4 SE を超えること。

出力：標準出力の表と、図 ../figs/ch02_ruin.pdf。
使い方: python sim_ch02.py
"""
import pathlib
import platform
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SEED, N, C = 20261229, 40_000, 20
PS, AS = (0.5, 18 / 38), tuple(range(2, 19, 2))
FIG = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch02_ruin.pdf"


def theory(a, b, p):
    if p == 0.5:
        return a / (a + b), a * b
    r = (1 - p) / p
    x = (1 - r**a) / (1 - r ** (a + b))
    return x, ((a + b) * x - a) / (2 * p - 1)


def run(arg):
    a, p, ss = arg
    b = C - a
    rng = np.random.default_rng(ss)
    s = np.zeros(N, dtype=np.int64)
    idx = np.arange(N)
    tau = np.zeros(N, dtype=np.int64)
    hit = np.zeros(N, dtype=bool)
    n = 0
    while idx.size:
        n += 1
        s = s + np.where(rng.random(idx.size) < p, 1, -1)
        out = (s == b) | (s == -a)
        if out.any():
            tau[idx[out]] = n
            hit[idx[out]] = s[out] == b
            s, idx = s[~out], idx[~out]
    x = hit.mean()
    return x, np.sqrt(x * (1 - x) / N), tau.mean(), tau.std(ddof=1) / np.sqrt(N), int(tau.max())


def main():
    print(f"Python {platform.python_version()}, NumPy {np.__version__}")
    print(f"seed={SEED}, N={N} per condition, conditions={len(PS) * len(AS)}")
    cond = [(a, p) for p in PS for a in AS]
    seeds = np.random.SeedSequence(SEED).spawn(len(cond))
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(run, [(a, p, s) for (a, p), s in zip(cond, seeds)]))
    ok, worst = True, 0.0
    for (a, p), (x, sx, t, st, tm) in zip(cond, res):
        x0, t0 = theory(a, C - a, p)
        d1, d2 = abs(x - x0) / sx, abs(t - t0) / st
        ok &= bool(d1 <= 4 and d2 <= 4 and sx <= 0.0025 + 1e-12)
        worst = max(worst, d1, d2)
        print(f"p={p:.4f} a={a:2d} P={x:.4f} ({x0:.4f}) SE={sx:.4f} {d1:.2f} | E[tau]={t:7.2f} ({t0:7.2f}) SE={st:.3f} {d2:.2f} | max tau={tm}")
    print(f"max |diff|/SE = {worst:.2f}, max SE: P {max(r[1] for r in res):.4f}, tau {max(r[3] for r in res):.3f}")
    x, sx, t, st, _ = res[cond.index((10, 18 / 38))]
    ok &= bool(abs(x - 0.5) > 4 * sx and abs(t - 100) > 4 * st)
    draw(cond, res)
    if not ok:
        sys.exit("FAILED")
    print("sim_ch02: ok")


def draw(cond, res):
    import matplotlib
    matplotlib.use("pdf")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Yu Gothic", "mathtext.fontset": "cm", "font.size": 9, "pdf.fonttype": 42})
    col = {PS[0]: "#1F4E79", PS[1]: "#B35C00"}
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7), constrained_layout=True)
    g = np.arange(0, C + 1)
    for p, ls, mk in zip(PS, ("-", "--"), ("o", "s")):
        th = np.array([theory(a, C - a, p) for a in g])
        k = [i for i, c in enumerate(cond) if c[1] == p]
        for j in (0, 1):
            ax[j].plot(g, th[:, j], ls, color=col[p], lw=1.2)
            ax[j].plot(AS, [res[i][2 * j] for i in k], mk, color=col[p], ms=4)
    ax[0].text(5.2, 0.44, "$p=1/2$", color=col[PS[0]], ha="right")
    ax[0].text(13.0, 0.33, "$p=18/38$", color=col[PS[1]])
    ax[1].text(10, 103, "$p=1/2$", color=col[PS[0]], ha="center")
    ax[1].text(9.2, 62, "$p=18/38$", color=col[PS[1]], ha="center")
    ax[0].set(xlabel="はじめの持ち金 $a$", title="$20$ 円に届く確率", xticks=range(0, 21, 5), ylim=(-0.03, 1.05))
    ax[1].set(xlabel="はじめの持ち金 $a$", title="終わるまでの平均の回数", xticks=range(0, 21, 5), ylim=(-3, 115))
    for v in ax:
        v.title.set_fontsize(9)
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG, metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
