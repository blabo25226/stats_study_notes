"""第13章の数値実験 A（粒子系の平均の分布）。図と表も作る（実験Bの図も含む。実験Bは乱数なし）。

以下の目的・シード・反復数・刻み・合格の基準は、最初の実行の前に書いた。実行後に変えない。
（後から加えたのは報告の仕方だけ：表の95%信頼区間の半幅の列と、図の縦軸の名前。）
目的：デサイ・ツヴァンツィッヒ模型の N 粒子系で、M_N(T) の2次の積率が、不変分布 pi_N の値
      E M_N^2 = ∫e^{-N beta G}(f^2+v/N) dh / ∫e^{-N beta G} dh  と合うか。
設定：theta=1、beta=4（臨界より低温）と beta=1（高温）、N=10,100,1000、全粒子 0 から出発、
      オイラー・丸山法 刻み h=0.01、T=40、反復 R=4000,1000,400。
シード：SeedSequence(20261313).spawn(3) の独立な3個。
誤差：統計誤差（SE=反復間の標準偏差/sqrt(R)）と、刻み・有限の T の偏りを分ける。
合格：各 (beta, N, シード) で |推定-理論| <= 3.6 SE + delta、beta=4 は delta=0.01 かつ SE <= 0.02*理論値、
      beta=1 は delta=0.002 かつ SE <= 0.002。全18個。
"""
import concurrent.futures as cf
import pathlib
import sys

import numpy as np
from scipy.integrate import quad

BETAS = (4.0, 1.0)
NS = {10: 4000, 100: 1000, 1000: 400}
TH, DT, T = 1.0, 0.01, 40.0
SEEDS = np.random.SeedSequence(20261313).spawn(3)


def mom(beta, h, k):
    return quad(lambda x: x**k * np.exp(-beta * (x**4 / 4 + (TH - 1) * x * x / 2) + beta * TH * h * x), -9, 9, limit=200)[0]


def exact(beta, N):
    hs = np.linspace(-2.5, 2.5, 2001)
    Z = np.array([mom(beta, h, 0) for h in hs])
    m1 = np.array([mom(beta, h, 1) for h in hs]) / Z
    m2 = np.array([mom(beta, h, 2) for h in hs]) / Z
    G = TH * hs**2 / 2 - np.log(Z) / beta
    w = np.exp(-N * beta * (G - G.min()))
    return float(np.sum(w * (m1**2 + (m2 - m1**2) / N)) / np.sum(w))


def run(args):
    beta, N, seed = args
    rng = np.random.default_rng(seed)
    R = NS[N]
    x = np.zeros((R, N), dtype=np.float32)
    dt = np.float32(DT)
    sd = np.float32(np.sqrt(2 * DT / beta))
    th = np.float32(TH)
    one = np.float32(1.0)
    for _ in range(int(round(T / DT))):
        m = x.mean(axis=1, keepdims=True)
        drift = x * (one - x * x) - th * (x - m)
        drift *= dt
        x += drift
        x += sd * rng.standard_normal(x.shape, dtype=np.float32)
    return x.mean(axis=1, dtype=np.float64)


def main():
    root = pathlib.Path(__file__).resolve().parent.parent
    jobs, keys = [], []
    for bi, beta in enumerate(BETAS):
        for N in NS:
            for si, ss in enumerate(SEEDS):
                child = np.random.SeedSequence(entropy=ss.entropy, spawn_key=ss.spawn_key + (bi, N))
                jobs.append((beta, N, child))
                keys.append((beta, N, si))
    order = sorted(range(len(jobs)), key=lambda i: -jobs[i][1])
    with cf.ProcessPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(run, [jobs[i] for i in order]))
    res = {keys[i]: r for i, r in zip(order, results)}
    fails = 0
    table = {}
    for beta in BETAS:
        for N in NS:
            th = exact(beta, N)
            ests = []
            for si in range(3):
                m2 = res[(beta, N, si)] ** 2
                est, se = m2.mean(), m2.std(ddof=1) / np.sqrt(len(m2))
                delta, sebound = (0.01, 0.02 * th) if beta == 4 else (0.002, 0.002)
                good = abs(est - th) <= 3.6 * se + delta and se <= sebound
                fails += not good
                ests.append((est, se))
                print(f"beta={beta:g} N={N} seed={si}: est={est:.5f} se={se:.5f} exact={th:.5f} {'OK' if good else 'NG'}")
            half = 1.96 * np.sqrt(sum(s * s for _, s in ests)) / len(ests)  # 3シードの平均の95%信頼区間
            table[(beta, N)] = (th, np.mean([e for e, _ in ests]), np.mean([s for _, s in ests]), half)
            print(f"  pooled: est={table[(beta, N)][1]:.5f} half95={half:.5f} covers={abs(table[(beta, N)][1] - th) <= half}")
    lines = [r"\begin{tabular}{rrrrrr}", r"\toprule",
             r"$\beta$ & $N$ & 理論値 & 推定値 & 標準誤差（1シード） & 95\%半幅 \\", r"\midrule"]
    for beta in BETAS:
        for N in NS:
            th, est, se, half = table[(beta, N)]
            lines.append(f"{beta:g} & {N} & {th:.4f} & {est:.4f} & {se:.4f} & {half:.4f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (root / "figs" / "ch13_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    figure(root, res)
    print(f"failures: {fails} / {len(jobs)}")
    sys.exit(1 if fails else 0)


def figure(root, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    matplotlib.rcParams.update({"pdf.fonttype": 42, "font.family": "Yu Gothic"})
    from scipy.optimize import brentq

    mstar = brentq(lambda h: mom(4, h, 1) / mom(4, h, 0) - h, 0.1, 2)
    fig, axs = plt.subplots(1, 4, figsize=(11, 2.7))
    for ax, N in zip(axs[:3], NS):
        ax.hist(res[(4.0, N, 0)], bins=np.linspace(-1.3, 1.3, 53), density=True, color="#1F4E79")
        for s in (-mstar, mstar):
            ax.axvline(s, color="k", ls=":", lw=1)
        ax.set_title(f"$N={N}$", fontsize=10)
        ax.set_xlabel("$M_N(T)$")
        ax.set_ylabel("密度")
    # 実験B：JKO の W2 誤差（乱数なし）
    taus = np.array([0.2, 0.1, 0.05, 0.025])
    ex_m, ex_s = 2 * np.exp(-1), np.sqrt(0.25 * np.exp(-2) + (1 - np.exp(-2)))
    errs = []
    for tau in taus:
        m, s = 2.0, 0.5
        for _ in range(int(round(1 / tau))):
            a = 1 + tau
            m, s = m / a, (s + np.sqrt(s * s + 4 * a * tau)) / (2 * a)
        errs.append(np.hypot(m - ex_m, s - ex_s))
    ax = axs[3]
    ax.loglog(taus, errs, "o-", color="#B35C00", label="JKO")
    ax.loglog(taus, errs[-1] * taus / taus[-1], "k--", lw=1, label="傾き 1")
    ax.set_xlabel(r"$\tau$")
    ax.set_title(r"$t=1$", fontsize=10)
    ax.set_ylabel(r"$W_2$ の誤差")
    ax.legend(fontsize=8, frameon=False)
    ax.set_xticks(taus, [str(t) for t in taus])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(root / "figs" / "ch13_sim.pdf")


if __name__ == "__main__":
    main()
