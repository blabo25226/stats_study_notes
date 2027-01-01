"""PR2 第5章：大数の法則の数値実験と図 fig:05-sim。

目的：本文の次の主張を乱数で検査する（証明の代わりではない）。
  (A) 反例 cex:cauchymean。独立なコーシー分布の標本平均 Xbar_n は、どの n でも同じコーシー分布に従う。
      P(|Xbar_n|>1)=1/2、P(|Xbar_n|>5)=1-(2/pi)arctan5 と比べる（n=10, 100, 1000）。
      分散がないので、標本平均の平均や分散ではなく、確率で比べる。
  (B) 命題 prop:mc(b)、例題 reidai:05-2。X'=2cos(U^2) の標本平均の平均二乗誤差が sigma^2/n に等しい
      （n=10, 100, 1000, 10000）。theta と sigma^2 は数値積分で求める。
  (C) 図だけ：h(x)=x^{-3/4}（平均4、分散は無限大）の誤差の絶対値の中央値。正確な値がないので合否の判定に使わない。
  (D) 図だけ：正規分布とコーシー分布の標本平均の軌跡（6本ずつ、n<=10^5）。

設定（結果を見る前に固定した）
  シード 20261226。独立な 40 系列（SeedSequence.spawn）に分け、並列に計算する。
  反復数：(A) 20万回。(B)(C) n<=1000 は 20万回、n=10000 は 2万回。

合否の基準（結果を見る前に固定した）
  比較は 10 個。|推定値-正確な値| <= z SE、z は両側確率 0.005/10 の値（約3.48）。かつ SE <= 0.02*正確な値。
  失敗条件の確認：コーシー分布の n=1000 の確率 P(|Xbar_n|>5) が、n=10 の値の半分より大きいこと
  （標本平均が 0 に集中していないこと）。

出力：標準出力の表と、図 ../figs/ch05_lln.pdf。
使い方: python sim_ch05.py
"""
import pathlib
import platform
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy
from scipy import integrate, stats

SEED, STREAMS, K = 20261226, 40, 10
NA = NB = 200_000
NB_BIG = 20_000
NSA, NSB = (10, 100, 1000), (10, 100, 1000, 10000)
Z = stats.norm.isf(0.005 / K / 2)
FIG = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch05_lln.pdf"


def exact():
    """(theta, sigma^2)：X'=2cos(U^2)"""
    th = integrate.quad(lambda u: 2 * np.cos(u * u), 0, 1, epsabs=1e-13)[0]
    m2 = integrate.quad(lambda u: 4 * np.cos(u * u) ** 2, 0, 1, epsabs=1e-13)[0]
    return th, m2 - th * th


TH, S2 = exact()


def means(rng, draw_, n, m, chunk=2_000_000):
    """長さ n の標本平均を m 個"""
    out, step = [], max(1, chunk // n)
    for s in range(0, m, step):
        out.append(draw_(rng, (min(step, m - s), n)).mean(axis=1))
    return np.concatenate(out)


def h1(rng, size):
    u = rng.random(size)
    return 2 * np.cos(u * u)


def h2(rng, size):
    return (1.0 - rng.random(size)) ** -0.75     # 1-U は (0,1]


def block(ss):
    rng = np.random.default_rng(ss)
    a = []
    for n in NSA:
        x = np.abs(means(rng, lambda r, s: r.standard_cauchy(s), n, NA // STREAMS))
        a.append([np.count_nonzero(x > 1), np.count_nonzero(x > 5)])
    b, c = [], []
    for n in NSB:
        m = (NB if n <= 1000 else NB_BIG) // STREAMS
        d = (means(rng, h1, n, m) - TH) ** 2
        b.append([d.sum(), (d * d).sum()])
        c.append(np.abs(means(rng, h2, n, m) - 4.0))
    return np.array(a), np.array(b), c


def main():
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}")
    print(f"seed={SEED}, streams={STREAMS}, NA={NA}, NB={NB}, NB_BIG={NB_BIG}, z={Z:.3f}")
    print(f"theta={TH:.10f}, sigma^2={S2:.10f}")
    root = np.random.SeedSequence(SEED)
    kids = root.spawn(STREAMS + 1)
    with ThreadPoolExecutor() as ex:
        out = list(ex.map(block, kids[:STREAMS]))
    a = sum(o[0] for o in out) / NA
    b2 = sum(o[1] for o in out)
    med = [float(np.median(np.concatenate([o[2][i] for o in out]))) for i in range(len(NSB))]
    rows = []
    for i, n in enumerate(NSA):
        for j, t in enumerate((1, 5)):
            p = a[i, j]
            rows.append((f"Cauchy P(|mean|>{t}) n={n}", p, 1 - 2 / np.pi * np.arctan(t), np.sqrt(p * (1 - p) / NA)))
    rmse = []
    for i, n in enumerate(NSB):
        m = NB if n <= 1000 else NB_BIG
        e, e2 = b2[i] / m
        rows.append((f"MSE 2cos(U^2) n={n}", e, S2 / n, np.sqrt((e2 - e * e) / (m - 1))))
        rmse.append(np.sqrt(e))
    assert len(rows) == K
    ok, worst = True, 0.0
    for nm, e, t, se in rows:
        d = abs(e - t) / se
        good = d <= Z and se <= 0.02 * t
        ok &= bool(good)
        worst = max(worst, d)
        print(f"{nm:28s} est={e:.6g} exact={t:.6g} SE={se:.2g} |diff|/SE={d:.2f} {'ok' if good else 'NG'}")
    print(f"max |diff|/SE = {worst:.2f}")
    print("median |error| of x^(-3/4):", [round(v, 4) for v in med])
    ok &= bool(a[2, 1] > 0.5 * a[0, 1])
    draw(np.random.default_rng(kids[-1]), rmse, med)
    if not ok:
        sys.exit("FAILED")
    print("sim_ch05: ok")


def draw(rng, rmse, med):
    import matplotlib
    matplotlib.use("pdf")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Yu Gothic", "mathtext.fontset": "cm", "font.size": 9, "pdf.fonttype": 42})
    blue, orange, gray = "#1F4E79", "#B35C00", "#777777"
    N = 100_000
    n = np.arange(1, N + 1)
    pick = np.unique(np.round(np.geomspace(1, N, 900)).astype(int)) - 1
    tr = [np.cumsum(f((6, N)), axis=1)[:, pick] / n[pick] for f in (rng.standard_normal, rng.standard_cauchy)]
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.7), constrained_layout=True)
    shade = ["#1F4E79", "#5B8DB8", "#2E6B30", "#8DB58E", "#B35C00", "#D9A066"]
    for k in range(6):
        ax[0].plot(n[pick], tr[0][k], lw=0.8, color=shade[k])
        ax[1].plot(n[pick], tr[1][k], lw=0.8, color=shade[k])
    for s in (1, -1):
        ax[0].plot(n[pick], 2 * s / np.sqrt(n[pick]), color=gray, lw=1.0, ls="--")
    ax[0].text(25, 0.75, r"$\pm 2/\sqrt{n}$", color=gray)
    ax[0].set(xscale="log", xlabel="$n$", ylabel=r"$\overline{X}_n$", title="正規分布の標本平均", ylim=(-1.6, 1.6))
    ax[1].set(xscale="log", xlabel="$n$", ylabel=r"$\overline{X}_n$", title="コーシー分布の標本平均")
    ax[1].set_yscale("symlog", linthresh=3)
    big = max(4.0, float(np.abs(tr[1]).max()) * 1.2)
    ax[1].set_ylim(-big, big)
    ax[1].minorticks_off()
    for x in ax[:2]:
        x.axhline(0, color="k", lw=0.5)
        x.set_xticks([1, 100, 10000])
    g = np.geomspace(8, 12500, 50)
    ax[2].loglog(g, np.sqrt(S2 / g), color=blue, lw=1.2)
    ax[2].plot(NSB, rmse, "o", color=blue, ms=4.5)
    ax[2].loglog(g, med[1] * (g / 100) ** -0.25, color=orange, lw=1.0, ls="--")
    ax[2].plot(NSB, med, "s", color=orange, ms=4.5)
    ax[2].text(38, 1.75, r"$x^{-3/4}$（絶対値の中央値）", color=orange, fontsize=7)
    ax[2].text(9, 0.0026, "$2\\cos(U^2)$\n（平均二乗誤差の\n平方根）", color=blue, fontsize=7.5)
    ax[2].set(xlabel="$n$", ylabel="誤差の大きさ", title="モンテカルロ法の誤差", ylim=(1e-3, 4), xticks=[10, 100, 1000, 10000])
    ax[2].minorticks_off()
    for x in ax:
        x.title.set_fontsize(9)
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG, metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
