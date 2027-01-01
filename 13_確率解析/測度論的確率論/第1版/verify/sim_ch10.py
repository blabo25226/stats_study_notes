"""第10章の数値実験：対称 alpha 安定分布の標本平均の広がり（CMS 法）。

実行前に固定した設定:
  シード 20261227、alpha = 0.8, 1, 1.5, 2、n = 1, 10, 100, 1000、反復 M = 20000。
  理論: phi(u) = exp(-|u|^alpha) で、標本平均は n^(1/alpha-1) X と同じ分布。
  合否の基準:
    (1) 各 (alpha, n) で、|mean| <= n^(1/alpha-1) * m_alpha となる割合が 0.5 ± 4*SE
        （m_alpha は |X| の理論の中央値、SE = 0.5/sqrt(M)）。
    (2) 各 alpha と u = 0.5, 1, 2 で、n=1 の標本の cos(uX) の平均が
        exp(-u^alpha) ± 4*SE（SE は標本標準偏差 / sqrt(M)）。
m_alpha は、P(|X|<=x) = (2/pi) int_0^inf exp(-u^alpha) sin(ux)/u du を数値積分して解く。
不合格なら非0で終了する。図は ../figs/ch10_stable.pdf。
"""
import concurrent.futures as cf
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

SEED, M = 20261227, 20000
ALPHAS = [0.8, 1.0, 1.5, 2.0]
NS = [1, 10, 100, 1000]
US = [0.5, 1.0, 2.0]


def cms(rng, alpha, size):
    u = rng.uniform(-np.pi / 2, np.pi / 2, size)
    w = rng.exponential(1.0, size)
    if alpha == 1.0:
        return np.tan(u)
    return (np.sin(alpha * u) / np.cos(u) ** (1 / alpha)
            * (np.cos((1 - alpha) * u) / w) ** ((1 - alpha) / alpha))


def cdf_abs(x, alpha):
    top = 40 ** (1 / alpha)  # exp(-40) 以下は無視できる
    val, _ = quad(lambda u: np.exp(-u ** alpha) * (np.sin(u * x) / u if u > 0 else x),
                  0, top, limit=500)
    return 2 / np.pi * val


def run(args):
    k, alpha = args
    rng = np.random.default_rng([SEED, k])
    out = {}
    for n in NS:
        means = np.empty(M)
        done = 0
        while done < M:
            b = min(M - done, max(1, 1_000_000 // n))
            x = cms(rng, alpha, (b, n))
            means[done:done + b] = x.mean(axis=1)
            done += b
        if n == 1:
            ecf = [(np.cos(u * means).mean(), np.cos(u * means).std(ddof=1) / np.sqrt(M))
                   for u in US]
        med = brentq(lambda t: cdf_abs(t, alpha) - 0.5, 0.05, 20)
        scale = n ** (1 / alpha - 1)
        out[n] = (np.mean(np.abs(means) <= scale * med), np.median(np.abs(means)), scale * med)
    return alpha, out, ecf


def main():
    with cf.ProcessPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(run, enumerate(ALPHAS)))
    ok = True
    se = 0.5 / np.sqrt(M)
    for alpha, out, ecf in results:
        for n, (frac, med_emp, med_th) in out.items():
            z = (frac - 0.5) / se
            ok &= abs(z) <= 4
            print(f"alpha={alpha} n={n}: frac={frac:.4f} z={z:+.2f} median={med_emp:.4g} theory={med_th:.4g}")
        for u, (m, s) in zip(US, ecf):
            z = (m - np.exp(-u ** alpha)) / s
            ok &= abs(z) <= 4
            print(f"  ecf u={u}: {m:.4f} theory={np.exp(-u**alpha):.4f} z={z:+.2f}")

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for (alpha, out, _), mk in zip(results, "os^D"):
        line, = ax.plot(NS, [out[n][2] for n in NS], lw=1)
        ax.plot(NS, [out[n][1] for n in NS], mk, color=line.get_color(),
                label=rf"$\alpha={alpha:g}$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$n$")
    ax.set_ylabel(r"median of $|\overline{X}_n|$")
    ax.legend(fontsize=9)
    fig.tight_layout()
    out_dir = pathlib.Path(__file__).resolve().parent.parent / "figs"
    fig.savefig(out_dir / "ch10_stable.pdf")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
