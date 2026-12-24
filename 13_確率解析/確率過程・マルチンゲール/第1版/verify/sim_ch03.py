"""PR3 第3章：ポリヤの壺の数値実験と図 fig:03-polya。

目的：命題 prop:polya（赤の割合の極限の分布はベータ分布 Be(r,w)）を、有限の回数 n での分布で検査する
  （証明の代わりではない）。(r,w)=(1,1) では一様分布になる。

設定（結果を見る前に固定した）
  シード 20261230。条件 (r,w)=(1,1)、(2,3) ごとに 5 本の独立な系列（SeedSequence.spawn）を使い、並列に計算する。
  n=999 回くり返す。1本の系列で 2万個の壺、条件ごとに合計 N=10万個。
  図の左の道には、別の系列で作った (1,1) の壺 8 個を使う。

比べる量
  (i)  R_n を幅 0.1 の 10 個の区間 [0,0.1), [0.1,0.2), ..., [0.9,1] に分けた割合。比べる値は、極限の Be(r,w) ではなく、
       有限の n での正確な確率（ベータ二項分布の和）である。n を有限で止めた誤差と、乱数による誤差を分けるためである。
  (ii) E[R_n]=r/(r+w) と E[R_n(1-R_n)]=rw(m+1)/{(r+w)(r+w+1)m}、m=r+w+n。

合否の基準（結果を見る前に固定した）
  比較は 2 x (10+2) = 24 個。どれも |推定値-正確な値| <= 4 SE。
  SE は、割合では sqrt(q(1-q)/N)（q は正確な確率）、平均では標本標準偏差/sqrt N。
  分解能：割合の SE は 0.0016 以下、平均の SE は 0.001 以下。
  失敗条件の確認：(2,3) の 10 個の割合を一様分布の 0.1 と比べると、4 SE を超えるものが 5 個以上あること。
別に、正確な確率と極限の Be(r,w) の区間確率の差の最大を計算して表示する（乱数は使わない。合否には入れない）。

出力：標準出力の表と、図 ../figs/ch03_polya.pdf。
使い方: python sim_ch03.py
"""
import pathlib
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from math import exp, lgamma

import numpy as np

SEED, NSTEP, PER, NSEQ = 20261230, 999, 20_000, 5
COND = ((1, 1), (2, 3))
N = PER * NSEQ
FIG = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch03_polya.pdf"


def run(arg):
    r, w, ss = arg
    rng = np.random.default_rng(ss)
    a = np.full(PER, r, dtype=np.int64)
    m = r + w
    for _ in range(NSTEP):
        a += rng.random(PER) * m < a
        m += 1
    return a


def pmf(r, w, n):
    """P(K_n=k)=C(n,k) B(r+k,w+n-k)/B(r,w)"""
    lb = lambda x, y: lgamma(x) + lgamma(y) - lgamma(x + y)
    return np.array([exp(lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1) + lb(r + k, w + n - k) - lb(r, w))
                     for k in range(n + 1)])


def bins(a, m):
    """区間の番号（0..9）。整数で計算し、丸めの誤差を避ける"""
    return np.minimum(10 * a // m, 9)


def beta_cdf(r, w, x):
    """整数の r,w での Be(r,w) の分布関数（二項分布の裾の和）"""
    from math import comb
    s = r + w - 1
    return sum(comb(s, j) * x**j * (1 - x) ** (s - j) for j in range(r, s + 1))


def main():
    print(f"Python {platform.python_version()}, NumPy {np.__version__}")
    print(f"seed={SEED}, n={NSTEP}, N={N} per condition")
    seeds = np.random.SeedSequence(SEED).spawn(len(COND) * NSEQ + 1)
    jobs = [(r, w, seeds[i * NSEQ + j]) for i, (r, w) in enumerate(COND) for j in range(NSEQ)]
    with ProcessPoolExecutor() as ex:
        out = list(ex.map(run, jobs))
    ok, worst, freq = True, 0.0, {}
    for i, (r, w) in enumerate(COND):
        a = np.concatenate(out[i * NSEQ:(i + 1) * NSEQ])
        m = r + w + NSTEP
        p = pmf(r, w, NSTEP)
        assert abs(p.sum() - 1) < 1e-9
        q = np.bincount(bins(r + np.arange(NSTEP + 1), m), weights=p, minlength=10)
        f = np.bincount(bins(a, m), minlength=10) / N
        se = np.sqrt(q * (1 - q) / N)
        z = np.abs(f - q) / se
        lim = np.array([beta_cdf(r, w, (j + 1) / 10) - beta_cdf(r, w, j / 10) for j in range(10)])
        R = a / m
        g = R * (1 - R)
        e1, e2 = r / (r + w), r * w * (m + 1) / ((r + w) * (r + w + 1) * m)
        s1, s2 = R.std(ddof=1) / np.sqrt(N), g.std(ddof=1) / np.sqrt(N)
        z1, z2 = abs(R.mean() - e1) / s1, abs(g.mean() - e2) / s2
        ok &= bool((z <= 4).all() and z1 <= 4 and z2 <= 4 and se.max() <= 0.0016 and max(s1, s2) <= 0.001)
        worst = max(worst, z.max(), z1, z2)
        freq[(r, w)] = f
        print(f"(r,w)=({r},{w})  max SE(bin)={se.max():.5f}  max|exact-limit|={np.abs(q - lim).max():.5f}")
        for j in range(10):
            print(f"  [{j / 10:.1f},{(j + 1) / 10:.1f}) freq={f[j]:.4f} exact={q[j]:.4f} limit={lim[j]:.4f} {z[j]:.2f}")
        print(f"  E[R]={R.mean():.5f} ({e1:.5f}) SE={s1:.5f} {z1:.2f} | E[R(1-R)]={g.mean():.5f} ({e2:.5f}) SE={s2:.5f} {z2:.2f}")
    bad = int((np.abs(freq[(2, 3)] - 0.1) > 4 * np.sqrt(0.09 / N)).sum())
    print(f"max |diff|/SE = {worst:.2f} (24 comparisons); bins of (2,3) far from uniform: {bad}")
    ok &= bad >= 5
    draw(freq, np.random.default_rng(seeds[-1]))
    if not ok:
        sys.exit("FAILED")
    print("sim_ch03: ok")


def draw(freq, rng):
    import matplotlib
    matplotlib.use("pdf")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Yu Gothic", "mathtext.fontset": "cm", "font.size": 9, "pdf.fonttype": 42})
    a, path = np.ones(8), [np.full(8, 0.5)]
    for n in range(NSTEP):
        a += rng.random(8) * (2 + n) < a
        path.append(a / (3 + n))
    path = np.array(path)
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.4), constrained_layout=True, width_ratios=[1.35, 1, 1])
    for j in range(8):
        ax[0].plot(np.arange(1, NSTEP + 2), path[:, j], color="#1F4E79", lw=0.8, alpha=0.8)
    ax[0].set(xscale="log", xlabel="$n+1$", ylim=(0, 1), title="$(r,w)=(1,1)$：8個の壺の赤の割合")
    x = np.linspace(0, 1, 201)
    for v, (r, w), d in ((ax[1], (1, 1), np.ones_like(x)), (ax[2], (2, 3), 12 * x * (1 - x) ** 2)):
        v.bar((np.arange(10) + 0.5) / 10, freq[(r, w)] * 10, width=0.1, color="#C9D8E8", edgecolor="#1F4E79", lw=0.5)
        v.plot(x, d, color="#B35C00", lw=1.5)
        v.set(xlabel="赤の割合", ylim=(0, 2.0), xlim=(0, 1), title=f"$(r,w)=({r},{w})$、$n={NSTEP}$")
    for v in ax:
        v.title.set_fontsize(9)
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG, metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
