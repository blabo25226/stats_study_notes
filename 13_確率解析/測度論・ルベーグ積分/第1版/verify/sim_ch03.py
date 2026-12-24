"""PR1 第3章：カントール分布の標本を作り、理論値と比べる（乱数を使う実験）。

目的：3進展開の各桁を 0 か 2 から等確率・独立に選んだ数 X=Σ 2ε_k/3^k の標本について、
  平均 1/2、分散 1/8、分布関数＝カントール関数（本文の例「カントール分布」）と比べる。

設定（結果を見る前に固定した）
  シード 20261224、標本数 N=1,000,000、桁数 K=40（桁を打ち切る誤差は 3^{-40} 以下で、統計誤差に比べて無視できる）。
  乱数は 20 個の独立な系列に分けて作る（SeedSequence.spawn）。

合否の基準（結果を見る前に固定した。3つを比べるので、両側確率 0.005/3 を使う）
  (i)   平均：|推定値 - 1/2| <= z SE、SE = sqrt((1/8)/N)、z = 両側確率 0.005/3 の値（約3.14）。
  (ii)  分散：|推定値 - 1/8| <= z SE、SE = sqrt((μ4-1/64)/N)、μ4 = 7/320（4次中心モーメント。(X-1/2) の自己相似の関係から出る）。
  (iii) 分布関数：コルモゴロフ・スミルノフの距離 D_N の p 値が 0.005/3 以上（カントール関数は連続なので、この検定が使える）。
  あわせて (i)、(ii) の SE が理論値の 2% 以下であること。

失敗条件の確認（合格の基準が誤りを見つけられるかを調べる）
  桁を {0,1,2} から等確率に選ぶと、X は (0,1) 上の一様分布に従う（分布関数が3進の区間で x に等しいことから分かる）。
  カントール関数との差の上限は 1/6（x=1/3 で |1/2-1/3|）で、(ii)、(iii) は不合格になるはずである。ならなければ非0で終わる。

本文との照合：本文に書いた値（平均 0.50038、分散 0.12501、D_N 0.0010、p 値 0.26、図の標本 100 個の D 0.12）と、
  丸めた値が一致することを assert で確かめる。これは転記の確認で、上の合否の基準とは別である。

出力：標準出力の表と、図 ../figs/ch03_cantor.pdf（標本数 100 の経験分布関数とカントール関数）。
使い方: python sim_ch03.py
"""
import pathlib
import platform
import sys
from concurrent.futures import ThreadPoolExecutor
from math import sqrt

import numpy as np
import scipy
from scipy import stats

SEED, N, K, STREAMS = 20261224, 1_000_000, 40, 20
LEVEL = 0.005 / 3
Z = stats.norm.isf(LEVEL / 2)
FIG = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch03_cantor.pdf"


def cantor(x, depth=45):
    """カントール関数 F。F(x)=F(3x)/2 (x<=1/3)、1/2 (1/3..2/3)、1/2+F(3x-2)/2 (x>=2/3) を depth 回使う"""
    x = np.array(x, dtype=float)
    val, w = np.zeros_like(x), 1.0
    active = np.ones(x.shape, dtype=bool)
    for _ in range(depth):
        w /= 2
        mid = active & (x > 1 / 3) & (x < 2 / 3)
        right = active & (x >= 2 / 3)
        val[mid | right] += w
        active &= ~mid
        x = np.where(right, 3 * x - 2, 3 * x)
    return val


def sample(ss, size, base3):
    """桁を上位から並べて 3^{-K} の位まで足す。base3=True なら桁は {0,1,2}"""
    rng = np.random.default_rng(ss)
    x = np.zeros(size)
    for _ in range(K):  # 最後の桁から順に x <- (桁+x)/3
        d = rng.integers(0, 3, size) if base3 else 2 * rng.integers(0, 2, size)
        x = (d + x) / 3
    return x


def draw_all(root, base3):
    with ThreadPoolExecutor() as ex:
        parts = list(ex.map(lambda s: sample(s, N // STREAMS, base3), root.spawn(STREAMS)))
    return np.concatenate(parts)


def ks_distance(x):
    """標本 x の経験分布関数とカントール関数の差の最大値"""
    n = x.size
    f = cantor(np.sort(x))
    i = np.arange(1, n + 1)
    return max((i / n - f).max(), (f - (i - 1) / n).max())


def judge(x, name):
    n = x.size
    se_m, se_v = sqrt(1 / 8 / n), sqrt((7 / 320 - 1 / 64) / n)
    m, v = x.mean(), x.var(ddof=1)
    dist = ks_distance(x)
    p = stats.kstwobign.sf(sqrt(n) * dist)
    ok = (abs(m - 0.5) <= Z * se_m, abs(v - 0.125) <= Z * se_v, p >= LEVEL)
    print(f"{name}: N={n}")
    print(f"  平均 {m:.6f}（理論 0.5、SE {se_m:.6f}、ずれ {(m - 0.5) / se_m:+.2f} SE）{'合格' if ok[0] else '不合格'}")
    print(f"  分散 {v:.6f}（理論 0.125、SE {se_v:.6f}、ずれ {(v - 0.125) / se_v:+.2f} SE）{'合格' if ok[1] else '不合格'}")
    print(f"  D_N {dist:.6f}（sqrt(N) D_N = {sqrt(n) * dist:.3f}、p = {p:.3g}）{'合格' if ok[2] else '不合格'}")
    assert se_m <= 0.02 * 0.5 and se_v <= 0.02 * 0.125
    shown = (f"{m:.5f}", f"{se_m:.5f}", f"{v:.5f}", f"{se_v:.5f}", f"{dist:.4f}", f"{p:.2f}",
             f"{abs(m - 0.5) / se_m:.1f}", f"{abs(v - 0.125) / se_v:.1f}")
    return ok, shown


def draw_figure(x):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"mathtext.fontset": "cm", "font.family": "serif", "font.size": 9, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(4.0, 2.5))
    g = np.unique(np.concatenate([np.linspace(0, 1, 3**7 + 1)]))
    ax.step(np.concatenate([[0], np.sort(x), [1]]), np.concatenate([[0], np.arange(1, x.size + 1) / x.size, [1]]),
            where="post", color="#B35C00", lw=1.0, label=r"$\widehat{F}_{100}(x)$")
    ax.plot(g, cantor(g), color="#1F4E79", lw=1.5, label=r"$F(x)$")
    ax.set_xlabel(r"$x$")
    ax.set_xticks([0, 1 / 9, 2 / 9, 1 / 3, 2 / 3, 7 / 9, 8 / 9, 1],
                  ["0", "1/9", "2/9", "1/3", "2/3", "7/9", "8/9", "1"])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "1/4", "1/2", "3/4", "1"])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, loc="lower right")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(pad=0.3)
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG, metadata={"CreationDate": None})


def main():
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}, z={Z:.3f}")
    main_ss, wrong_ss, fig_ss = np.random.SeedSequence(SEED).spawn(3)
    ok, shown = judge(draw_all(main_ss, False), "カントール分布（桁は 0 か 2）")
    bad, _ = judge(draw_all(wrong_ss, True), "失敗条件（桁は 0,1,2）")
    fig_x = sample(fig_ss, 100, False)
    fig_d = ks_distance(fig_x)
    print(f"図の標本 {fig_x.size} 個: D = {fig_d:.4f}")
    draw_figure(fig_x)
    if not all(ok):
        sys.exit("基準を満たさない")
    if bad[1] or bad[2]:
        sys.exit("失敗条件を検出できない")
    assert shown == ("0.50038", "0.00035", "0.12501", "0.00008", "0.0010", "0.26", "1.1", "0.1"), shown
    assert 0.115 <= fig_d < 0.125, fig_d
    print("判定: 合格（本文の値とも一致）")


if __name__ == "__main__":
    main()
