"""PR1 第6章：可積分でない関数 f(x,y)=(x^2-y^2)/(x^2+y^2)^2 を (0,1)^2 の上で数値積分し、不安定さを見る。

目的：反復積分が π/4 と -π/4 で食い違う f について、
  (A) 中点則の値が、格子の縦横比によって違う値に落ち着くこと（乱数なし）、
  (B) 一様乱数による標本平均が、標本数 N を増やしても 1 点に集まらないこと
を調べ、理論値と比べる。

理論値と導出
  (A) x 方向を m 等分、y 方向を n 等分した中点則 M(m,n)。原点のまわりの角 (0,a)×(0,b) を除いた積分は
      π/4 - arctan(a/b)（本文の式）。M(n,m) = -M(m,n)（対称性）、よって M(m,m)=0。
      n/m を大きくすると、先に y で積分した値 π/4 に、n/m を小さくすると -π/4 に近づくはずである。
  (B) (X,Y) が (0,1)^2 上の一様分布に従うとき、極座標で計算すると、t>=1 で P(|f(X,Y)|>t)=1/(2t) である。
      f(X,Y) の分布は 0 について対称である。特性関数は 1-(π/4)|u|+O(u^2) となり、
      標本平均の分布は N→∞ で尺度 π/4 のコーシー分布（四分位点 ±π/4、中央値 0）に近づく。
      これは PR2 の特性関数の定理を使う議論で、第6章では証明しない。

設定（結果を見る前に固定した）
  シード 20261206。N=2500 個の標本平均を R=40000 回、N=100 個の標本平均を R=40000 回。
  乱数は条件ごとに 40 個の独立な系列（SeedSequence.spawn）に分け、並列に作る。共通乱数は使わない。

合否の基準（結果を見る前に固定した）
  (A) |M(400,400)| < 1e-9、|M(m,n)+M(n,m)| < 1e-9、|M(400,40000)-π/4| < 0.01。
  (B) N=2500 の標本平均の下四分位点・中央値・上四分位点を -π/4、0、π/4 と比べる（3 つ）。
      |推定値-理論値| <= z SE、z は両側確率 0.005/3 の値（約3.14）。
      SE = sqrt(p(1-p)/R)/(コーシー分布の密度)。四分位点の SE は π/4 の 2% 以下であること。中央値の SE も π/4 の 2% 以下。
  (C) 四分位範囲の比（N=100 の値 / N=2500 の値）は、f では 0.9 以上 1.1 以下。

失敗条件の確認
  有界な（したがって可積分な）g=(x^2-y^2)/(x^2+y^2) では、中心極限定理により四分位範囲が N^{-1/2} で縮むので、
  同じ比は 5 に近い。4.5 以上 5.5 以下であること。g で比が 1 に近ければ、(C) は何も見分けていない。

出力：標準出力の表と、図 ../figs/ch06_unstable.pdf。本文に書いた値と丸めが一致することも assert で確かめる
（転記の確認で、上の合否の基準とは別）。
使い方: python sim_ch06.py
"""
import pathlib
import platform
import sys
from concurrent.futures import ThreadPoolExecutor
from math import pi, sqrt

import numpy as np
import scipy
from scipy import stats

SEED, R, STREAMS, NS = 20261206, 40_000, 40, (100, 2500)
Z = stats.norm.isf(0.005 / 3 / 2)
FIG = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch06_unstable.pdf"


def f(x, y):
    x2, y2 = x * x, y * y
    return (x2 - y2) / (x2 + y2) ** 2


def g(x, y):
    x2, y2 = x * x, y * y
    return (x2 - y2) / (x2 + y2)


def midpoint(m, n):
    """x を m 等分、y を n 等分した中点則"""
    x = (np.arange(m) + 0.5) / m
    y = (np.arange(n) + 0.5) / n
    return sum(f(xi, y).sum() for xi in x) / (m * n)


def means(ss, n, reps, h):
    rng = np.random.default_rng(ss)
    return h(rng.random((reps, n)), rng.random((reps, n))).mean(axis=1)


def draw(root, n, h, ex):
    parts = ex.map(lambda s: means(s, n, R // STREAMS, h), root.spawn(STREAMS))
    return np.concatenate(list(parts))


def iqr(v):
    a, b = np.quantile(v, [0.25, 0.75])
    return b - a


def figure(m100, m2500):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"mathtext.fontset": "cm", "font.family": "serif", "font.size": 9, "pdf.fonttype": 42})
    blue, orange, gray = "#1F4E79", "#B35C00", "#555555"
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.45))
    r = np.logspace(-2.3, 2.3, 300)
    a.plot(r, pi / 4 - np.arctan(r), color=blue, lw=1.6)
    for v, s in ((pi / 4, r"$\pi/4$"), (0, None), (-pi / 4, None)):
        a.axhline(v, color=gray, lw=0.5, ls=":")
    a.set_xscale("log")
    a.set_yticks([-pi / 4, 0, pi / 4], [r"$-\pi/4$", "0", r"$\pi/4$"])
    a.set_ylim(-1, 1)
    a.set_xlabel(r"$a/b$")
    t = np.linspace(-5, 5, 400)
    bins = np.linspace(-5, 5, 61)
    w = bins[1] - bins[0]
    b.stairs(np.histogram(m2500, bins)[0] / (R * w), bins, color=orange, lw=1.2, label="$N=2500$")
    b.stairs(np.histogram(m100, bins)[0] / (R * w), bins, color=gray, lw=0.9, ls="--", label="$N=100$")
    b.plot(t, stats.cauchy.pdf(t, scale=pi / 4), color=blue, lw=1.4, label="Cauchy")
    b.set_xlim(-5, 5)
    b.set_ylim(0, 0.45)
    b.set_xlabel("sample mean")
    b.legend(frameon=False, loc="upper right", fontsize=8, handlelength=1.6)
    for ax in (a, b):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout(pad=0.3, w_pad=2)
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG, metadata={"CreationDate": None})


def main():
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}, z={Z:.3f}")
    bad = []
    # (A) 中点則
    grids = [(400, 40000), (400, 800), (400, 400), (800, 400), (40000, 400), (100, 200), (1600, 3200)]
    with ThreadPoolExecutor() as ex:
        table = dict(zip(grids, ex.map(lambda q: midpoint(*q), grids)))
    for q, v in table.items():
        print(f"  中点則 m={q[0]:>6} n={q[1]:>6}: {v:+.5f}")
    if abs(table[400, 400]) >= 1e-9 or abs(table[400, 40000] - pi / 4) >= 0.01:
        bad.append("A")
    if max(abs(table[400, 800] + table[800, 400]), abs(table[400, 40000] + table[40000, 400])) >= 1e-9:
        bad.append("A対称")

    # (B)(C) 標本平均
    roots = np.random.SeedSequence(SEED).spawn(4)
    with ThreadPoolExecutor(max_workers=8) as ex:
        f100, f2500 = draw(roots[0], NS[0], f, ex), draw(roots[1], NS[1], f, ex)
        g100, g2500 = draw(roots[2], NS[0], g, ex), draw(roots[3], NS[1], g, ex)
    shown = []
    for p in (0.25, 0.5, 0.75):
        th = stats.cauchy.ppf(p, scale=pi / 4)
        se = sqrt(p * (1 - p) / R) / stats.cauchy.pdf(th, scale=pi / 4)
        est = np.quantile(f2500, p)
        ok = abs(est - th) <= Z * se and se <= 0.02 * pi / 4
        print(f"  N=2500 の {p:.2f} 分位点 {est:+.4f}（理論 {th:+.4f}、SE {se:.4f}、ずれ {(est - th) / se:+.2f} SE）{'合格' if ok else '不合格'}")
        shown.append((f"{est:+.3f}", f"{se:.3f}"))
        if not ok:
            bad.append(f"B{p}")
    rf, rg = iqr(f100) / iqr(f2500), iqr(g100) / iqr(g2500)
    print(f"  四分位範囲 f: N=100 {iqr(f100):.4f}、N=2500 {iqr(f2500):.4f}、比 {rf:.3f}")
    print(f"  四分位範囲 g: N=100 {iqr(g100):.4f}、N=2500 {iqr(g2500):.4f}、比 {rg:.3f}")
    if not 0.9 <= rf <= 1.1:
        bad.append("C")
    if not 4.5 <= rg <= 5.5:
        bad.append("失敗条件を検出できない")
    figure(f100, f2500)
    if bad:
        sys.exit(f"基準を満たさない: {bad}")
    # 本文に書いた値の転記の確認
    text_grid = {(400, 400): 0.000, (100, 200): 0.712, (400, 800): 0.712, (1600, 3200): 0.712, (400, 40000): 0.785}
    for q, v in text_grid.items():
        assert abs(table[q] - v) <= 0.0005, (q, table[q])
    assert (shown[0], shown[2]) == (("-0.807", "0.011"), ("+0.773", "0.011")), shown
    got = f"{iqr(f100):.2f} {iqr(f2500):.2f} {iqr(g100):.3f} {iqr(g2500):.3f}"
    assert got == "1.57 1.58 0.089 0.018", got
    print("  本文の値と一致")
    print("判定: 合格")


if __name__ == "__main__":
    main()
