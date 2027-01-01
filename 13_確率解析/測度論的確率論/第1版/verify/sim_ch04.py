"""PR2 第4章：確率変数の収束の数値実験と図 fig:04-sim。

目的：本文の次の主張を乱数で検査する（証明の代わりではない）。
  (A) 例題 reidai:04-1(2)。p=1/2、n=100 のとき T=n(1/4-v)、v=phat(1-phat) の分布関数。
      比べる値は二項分布からの正確な値 P(T<=t)=P((K-50)^2<=100t)（K~Bin(100,1/2)）。極限は chi2_1/4。
  (B) スコロホッドの表現定理。X_n=(K_n-n/2)/(sqrt(n)/2)、X~N(0,1) について平均の差 E|X_n-X|。
      (独立) X_n と X を独立にとる。(同じu) X_n=F_n^{-1}(U)、X=Phi^{-1}(U) と同じ U からとる。
      比べる値は、二項分布の確率と、正規分布の部分期待値の式から計算する（関数 exact_gap）。

設定（結果を見る前に固定した）
  シード 20261225。独立な 40 系列（SeedSequence.spawn）に分け、並列に計算する。
  (A) 400 万回。t=0.045, 0.125, 0.245, 0.405, 0.645, 0.965（二項分布の跳びの点を避けた）。
  (B) 各 n=10, 100, 1000 で 200 万回。独立と同じ u で別の乱数を使う。

合否の基準（結果を見る前に固定した）
  比較は 12 個。|推定値-正確な値| <= z SE、z は両側確率 0.005/12 の値（約3.53）。
  かつ SE <= 0.01*正確な値。
  失敗条件の確認：n=1000 で、独立の場合の平均の差が、同じ u の場合の 10 倍以上であること。

経過
  最初の版（シード 20261224）は (B) で P(|X_n-X|>0.2) を比べ、不合格になった。同じ u で n=100 のときの正確な値が
  4.9e-8 で、200 万回では1度も起きず、標準誤差を推定できなかったためである（ほかの11個は基準内だった）。
  比べる量の選び方の誤りなので、量を E|X_n-X| に替え、新しいシードを先に決めて、1回だけ実行し直した。

出力：標準出力の表と、図 ../figs/ch04_convergence.pdf。
使い方: python sim_ch04.py
"""
import pathlib
import platform
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy
from scipy import stats
from scipy.special import ndtr, ndtri

SEED, STREAMS, K = 20261225, 40, 12
NA, NB = 4_000_000, 2_000_000
TS = np.array([0.045, 0.125, 0.245, 0.405, 0.645, 0.965])
NS = (10, 100, 1000)
Z = stats.norm.isf(0.005 / K / 2)
FIG = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch04_convergence.pdf"


def exact_a(t, n=100):
    k = np.arange(n + 1)
    return float(stats.binom.pmf(k, n, 0.5)[(k - n / 2) ** 2 <= n * t].sum())


def phi(y):
    return np.exp(-np.minimum(y * y, 1400) / 2) / np.sqrt(2 * np.pi)


def exact_gap(n):
    """E|X_n-X|：(独立, 同じu)"""
    k = np.arange(n + 1)
    p = stats.binom.pmf(k, n, 0.5)
    x = (k - n / 2) / (np.sqrt(n) / 2)
    indep = float((p * (2 * phi(x) + x * (2 * ndtr(x) - 1))).sum())
    # 同じ u：u が (lo,hi] にあるとき X_n=x、X は (a,b]=(Phi^{-1}(lo),Phi^{-1}(hi)] にある
    hi = stats.binom.cdf(k, n, 0.5)
    lo = np.concatenate([[0.0], hi[:-1]])
    a = np.clip(ndtri(lo), -40, 40)
    b = np.clip(ndtri(hi), -40, 40)
    c = np.clip(x, a, b)

    def up(s, t):  # int_s^t (y-x) phi(y) dy
        return phi(s) - phi(t) - x * (ndtr(t) - ndtr(s))
    return indep, float((up(c, b) - up(a, c)).sum())


def block(ss):
    rng = np.random.default_rng(ss)
    k = rng.binomial(100, 0.5, NA // STREAMS)
    a = [np.count_nonzero((k - 50.0) ** 2 <= 100 * t) for t in TS]
    b, m = [], NB // STREAMS
    for n in NS:
        s = np.sqrt(n) / 2
        ind = (rng.binomial(n, 0.5, m) - n / 2) / s - rng.standard_normal(m)
        u = rng.random(m)
        cdf = stats.binom.cdf(np.arange(n + 1), n, 0.5)
        cou = (np.searchsorted(cdf, u, side="left") - n / 2) / s - ndtri(u)
        for v in (np.abs(ind), np.abs(cou)):
            b.append([v.sum(), (v * v).sum()])
    return np.array(a), np.array(b)


def main():
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}")
    print(f"seed={SEED}, streams={STREAMS}, NA={NA}, NB={NB}, z={Z:.3f}")
    with ThreadPoolExecutor() as ex:
        out = list(ex.map(block, np.random.SeedSequence(SEED).spawn(STREAMS)))
    a, b2 = sum(o[0] for o in out) / NA, sum(o[1] for o in out) / NB
    b = b2[:, 0]
    sb = np.sqrt((b2[:, 1] - b ** 2) / (NB - 1))
    rows = [(f"P(T<={t})", a[i], exact_a(t), np.sqrt(a[i] * (1 - a[i]) / NA)) for i, t in enumerate(TS)]
    for i, n in enumerate(NS):
        ei, ec = exact_gap(n)
        rows += [(f"gap indep n={n}", b[2 * i], ei, sb[2 * i]), (f"gap same-u n={n}", b[2 * i + 1], ec, sb[2 * i + 1])]
    assert len(rows) == K
    ok, worst = True, 0.0
    for nm, e, t, se in rows:
        d = abs(e - t) / se
        good = d <= Z and se <= 0.01 * t
        ok &= bool(good)
        worst = max(worst, d)
        print(f"{nm:20s} est={e:.5f} exact={t:.5f} SE={se:.5f} |diff|/SE={d:.2f} {'ok' if good else 'NG'}")
    print(f"max |diff|/SE = {worst:.2f}")
    print("limit chi2_1/4:", [round(float(stats.chi2.cdf(4 * t, 1)), 4) for t in TS])
    ok &= bool(b[4] > 10 * b[5])
    draw(a, b)
    if not ok:
        sys.exit("FAILED")
    print("sim_ch04: ok")


def draw(a, b):
    import matplotlib
    matplotlib.use("pdf")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Yu Gothic", "mathtext.fontset": "cm", "font.size": 9, "pdf.fonttype": 42})
    blue, orange, gray = "#1F4E79", "#B35C00", "#777777"
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), constrained_layout=True)
    j = np.arange(0, 12)
    jump = j ** 2 / 100
    h = [exact_a(t + 1e-9) for t in jump]
    ax[0].step(jump, h, where="post", color=gray, lw=1.0)
    g = np.linspace(0, 1.2, 400)
    ax[0].plot(g, stats.chi2.cdf(4 * g, 1), color=orange, lw=1.5)
    ax[0].plot(TS, a, "o", color=blue, ms=4.5)
    ax[0].text(0.28, 0.60, r"極限 $\frac{1}{4}\chi^2_1$", color=orange)
    ax[0].text(0.50, 0.42, "階段：二項分布からの正確な値\n丸：実験値", color=blue, fontsize=8)
    ax[0].set(xlabel="$t$", title=r"$n(\frac{1}{4}-\hat v_n)$ の分布関数（$p=\frac{1}{2}$、$n=100$）", xlim=(-0.02, 1.2), ylim=(0, 1.03))
    grid = np.unique(np.round(np.geomspace(10, 1000, 60) / 2).astype(int) * 2)
    ex_ = np.array([exact_gap(n) for n in grid])
    ax[1].loglog(grid, ex_[:, 0], color=orange, lw=1.2)
    ax[1].loglog(grid, ex_[:, 1], color=blue, lw=1.2)
    ax[1].plot(NS, b[0::2], "s", color=orange, ms=4.5)
    ax[1].plot(NS, b[1::2], "o", color=blue, ms=4.5)
    ax[1].text(30, 0.72, "独立にとる", color=orange)
    ax[1].text(45, 0.085, "同じ $u$ の分位点でとる", color=blue)
    ax[1].set(xlabel="$n$", title=r"$E[|X_n-X|]$（両対数）", ylim=(0.01, 2), xticks=[10, 100, 1000], yticks=[0.01, 0.1, 1])
    ax[1].set_xticklabels(["10", "100", "1000"])
    ax[1].set_yticklabels(["0.01", "0.1", "1"])
    ax[1].minorticks_off()
    for x in ax:
        x.title.set_fontsize(9)
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG, metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
