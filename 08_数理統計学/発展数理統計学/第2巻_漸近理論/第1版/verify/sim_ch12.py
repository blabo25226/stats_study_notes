"""第12章の数値実験と図。

基準の経緯: いまの合否の基準は、最初の実行の結果を見た後に査読の指摘で改めたもので、
事前に決めたとは言えない。その基準を固定し、新しいシード 20270101 で1回だけ動かし直した。
結果が基準に合わなくても、基準もシードも変えない。

(a) X_i ~ N(θ,1) の生データから、ホッジスの推定量 T = Xbar·1{|Xbar| >= n^{-1/4}} の
    n E(T-θ)^2 を推定する。n=100, 1000、θ=0, n^{-1/4}/2, 0.8。
    合格: |推定値 - 式の値| <= 3*SE。SE は (n(T-θ)^2 の標本標準偏差)/sqrt(R)。
(b) ラプラス分布（密度 exp(-|x|)/2）の位置。θ_h = h/sqrt(n)、h=2、n=400。
    Δ = n^{-1/2} Σ sgn(X_i)、K = sqrt(n) Xbar - Δ。
    厳密値: E Δ = sqrt(n)(1-exp(-θ_h))、E K = sqrt(n)(θ_h - 1 + exp(-θ_h))。
    合格: 2つの平均と Var K が厳密値から 3*SE 以内。Var K の厳密値は 2-exp(-2a)-2a*exp(-a)（a=θ_h）。
    極限値 1 との差は判定に使わず、別に表示する。
シード 20270101（初回は 20261235）、反復 R=40000。SeedSequence.spawn で条件ごとに独立な流れ。
図（乱数を使わない）: n=1e2,1e3,1e4 の R_n(θ) を式で描く。
    図の基準: 各曲線は θ=0 の値が 0.1 未満、最大値が n とともに増える。
外れてもシードや基準は変えない。

追記（査読の後の変更）: Var K の合否は、初回の実行では「1 から 3*SE+0.01 以内」だった。
有限の n の厳密値と 3*SE で比べる形に改めた。

追記（実行して結果を見た後の説明。基準は変えていない）: (a) の n=1000、θ=0 は基準を満たさず、
このスクリプトは終了コード1になる（シード 20270101 の実行でも同じ）。式の値は約6e-7、0でない値が出る確率は約2e-8なので、
R=40000 では模擬値も SE も0になり「3*SE以内」が判定に使えない。本文の数値実験の節に同じことを書いた。

結果（シード 20270101、1回）: (a) n=100: 0.0226(0.0026), 2.5969(0.0029), 0.9926(0.0070)。
n=1000: 0.0000(0.0000) NG, 7.9093(0.0005), 1.0091(0.0071)。(b) E K=0.0933, E Delta=1.9006, Var K=0.9947（3つとも基準内）。
"""
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor
from math import exp, sqrt

import numpy as np
from scipy.stats import norm

SEED, R, H = 20270101, 40000, 2.0
CHUNK = 2000
FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"


def risk(n, th):
    mu, c = np.sqrt(n) * th, n ** 0.25
    a, b = -c - mu, c - mu
    return 1 + (mu ** 2 - 1) * (norm.cdf(b) - norm.cdf(a)) + b * norm.pdf(b) - a * norm.pdf(a)


def hodges(args):
    ss, n, th = args
    rng = np.random.default_rng(ss)
    out = []
    for i in range(0, R, CHUNK):
        x = rng.standard_normal((CHUNK, n)).mean(axis=1) + th
        t = np.where(np.abs(x) >= n ** -0.25, x, 0.0)
        out.append(n * (t - th) ** 2)
    v = np.concatenate(out)
    return v.mean(), v.std(ddof=1) / sqrt(R)


def laplace(args):
    ss, n = args
    rng = np.random.default_rng(ss)
    ks, ds = [], []
    for i in range(0, R, CHUNK):
        x = rng.laplace(0.0, 1.0, size=(CHUNK, n)) + H / sqrt(n)
        d = np.sign(x).sum(axis=1) / sqrt(n)
        ks.append(sqrt(n) * x.mean(axis=1) - d)
        ds.append(d)
    return np.concatenate(ks), np.concatenate(ds)


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"mathtext.fontset": "cm", "font.size": 11, "pdf.fonttype": 42})
    th = np.linspace(-0.8, 0.8, 1601)
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    peaks, zeros = [], []
    for n, st, col in ((100, "-", "#1F4E79"), (1000, "--", "#2E6B30"), (10000, "-.", "#A12A2A")):
        y = risk(n, th)
        peaks.append(y.max())
        zeros.append(risk(n, 0.0))
        ax.plot(th, y, st, color=col, label=rf"$n={n}$")
    ax.axhline(1.0, color="gray", ls=":", lw=1.2)
    ax.set_xlabel(r"$\theta$")
    ax.set_ylabel(r"$R_n(\theta)$")
    ax.legend(frameon=False)
    fig.tight_layout()
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / "ch12_hodges.pdf", metadata={"CreationDate": None})
    ok = max(zeros) < 0.1 and peaks[0] < peaks[1] < peaks[2]
    print("figure", "OK" if ok else "NG", "peaks", np.round(peaks, 2), "R(0)", ["%.2e" % z for z in zeros])
    return ok


def main():
    ok = figure()
    conds = [(n, th) for n in (100, 1000) for th in (0.0, n ** -0.25 / 2, 0.8)]
    seeds = np.random.SeedSequence(SEED).spawn(len(conds) + 1)
    with ProcessPoolExecutor(max_workers=2) as ex:
        res = list(ex.map(hodges, [(s, n, th) for s, (n, th) in zip(seeds, conds)]))
        k, d = ex.submit(laplace, (seeds[-1], 400)).result()
    for (n, th), (m, se) in zip(conds, res):
        f = float(risk(n, th))
        good = abs(m - f) <= 3 * se
        ok &= good
        print(f"(a) n={n} th={th:.4f} sim={m:.4f} se={se:.4f} formula={f:.4f} {'OK' if good else 'NG'}")
    n = 400
    th = H / sqrt(n)
    ek, ed = sqrt(n) * (th - 1 + exp(-th)), sqrt(n) * (1 - exp(-th))
    for name, v, truth in (("E K", k, ek), ("E Delta", d, ed)):
        se = v.std(ddof=1) / sqrt(R)
        good = abs(v.mean() - truth) <= 3 * se
        ok &= good
        print(f"(b) {name}: sim={v.mean():.4f} se={se:.4f} exact={truth:.4f} {'OK' if good else 'NG'}")
    var = k.var(ddof=1)
    se = ((k - k.mean()) ** 2).std(ddof=1) / sqrt(R)
    ev = 2 - exp(-2 * th) - 2 * th * exp(-th)
    good = abs(var - ev) <= 3 * se
    ok &= good
    print(f"(b) Var K: sim={var:.4f} se={se:.4f} exact={ev:.5f} exact-limit={ev - 1:+.5f} {'OK' if good else 'NG'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
