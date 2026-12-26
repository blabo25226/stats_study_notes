"""第2章の数値実験：dX = -sinh X/(2 cosh^3 X) dt + dW/cosh X, X0=0（厳密解 X = asinh W）。

実行の前に固定した設定と合否の基準（結果を見て変えない）。
  seed = 20261226、道の本数 M = 4*10^6、刻み n = 2,4,8,16,32（h=1/n）。
  W は最も細かい刻み（n=32）の増分を作り、粗い刻みはそれを足して使う（道を共有）。
  量: e_h = E[(X^h_1)^2 - (asinh W_1)^2]（共有した道の差の平均）。
  合格: (1) |e_h| が n について減る  (2) n=4..32 の log|e_h| と log h の傾きが [0.85, 1.15]
        (3) 各 e_h の標準誤差 < |e_h - e_{2h}|/4   (4) 厳密解の標本平均が求積値から 4 SE 以内
出力: figs/ch02_cdf.pdf と figs/ch02_sim_table.tex
"""
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SEED = 20261226
M = 4_000_000
CHUNK = 200_000
NS = [2, 4, 8, 16, 32]
FINE = 32
GRID = np.linspace(-2.5, 2.5, 201)
FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"


def drift(x):
    c = np.cosh(x)
    return -np.sinh(x) / (2 * c**3)


def run_chunk(ss):
    rng = np.random.default_rng(ss)
    dw = rng.standard_normal((FINE, CHUNK)) * np.sqrt(1 / FINE)
    exact = np.arcsinh(dw.sum(axis=0))
    out = {}
    for n in NS:
        step = FINE // n
        x = np.zeros(CHUNK)
        h = 1 / n
        for k in range(n):
            inc = dw[k * step:(k + 1) * step].sum(axis=0)
            x = x + drift(x) * h + inc / np.cosh(x)
        d = x**2 - exact**2
        hist = np.searchsorted(np.sort(x), GRID, side="right")
        out[n] = (d.sum(), (d**2).sum(), hist)
    e2 = exact**2
    return out, e2.sum(), (e2**2).sum()


def exact_value():
    z = np.linspace(-12, 12, 240001)
    f = np.arcsinh(z) ** 2 * np.exp(-z**2 / 2) / np.sqrt(2 * np.pi)
    return float(np.sum(f) * (z[1] - z[0]))


def main():
    from math import erf

    seeds = np.random.SeedSequence(SEED).spawn(M // CHUNK)
    with ProcessPoolExecutor(max_workers=6) as ex:
        res = list(ex.map(run_chunk, seeds))
    N = M
    e, se, cdf = {}, {}, {}
    for n in NS:
        s = sum(r[0][n][0] for r in res)
        s2 = sum(r[0][n][1] for r in res)
        e[n] = s / N
        se[n] = np.sqrt((s2 / N - e[n] ** 2) / N)
        cdf[n] = sum(r[0][n][2] for r in res) / N
    m_ex = sum(r[1] for r in res) / N
    se_ex = np.sqrt((sum(r[2] for r in res) / N - m_ex**2) / N)
    target = exact_value()
    hs = np.log([1 / n for n in NS[1:]])
    slope = np.polyfit(hs, np.log([abs(e[n]) for n in NS[1:]]), 1)[0]
    c1 = all(abs(e[NS[i + 1]]) < abs(e[NS[i]]) for i in range(len(NS) - 1))
    c2 = 0.85 <= slope <= 1.15
    c3 = all(se[NS[i]] < abs(e[NS[i]] - e[NS[i + 1]]) / 4 for i in range(len(NS) - 1))
    c4 = abs(m_ex - target) < 4 * se_ex
    for n in NS:
        print(f"n={n:3d} e={e[n]: .6f} se={se[n]:.6f}")
    print(f"slope={slope:.3f} exact={target:.6f} mc={m_ex:.6f} se={se_ex:.6f}")
    print("criteria", c1, c2, c3, c4)

    FIGS.mkdir(exist_ok=True)
    rows = " \\\\\n".join(f"{n} & ${e[n]:.5f}$ & ${se[n]:.5f}$" for n in NS)
    (FIGS / "ch02_sim_table.tex").write_text(
        "\\begin{center}\\begin{minipage}{\\linewidth}\\centering\\small\n"
        "\\captionof{table}{離散化の誤差 $e_h=E[(X^h_1)^2-X_1^2]$（$h=1/n$、道の本数$4\\times10^6$）}\\label{tab:02-sim}\n"
        "\\begin{tabular}{rrr}\n\\toprule\n$n$ & $e_h$の推定値 & 標準誤差 \\\\\n\\midrule\n"
        + rows + " \\\\\n\\bottomrule\n\\end{tabular}\n\n\\smallskip\n"
        f"$n=4,\\dots,32$の傾きは${slope:.2f}$。厳密解の$E[X_1^2]$は求積で${target:.4f}$、標本平均${m_ex:.4f}$（標準誤差${se_ex:.4f}$）。\n"
        "\\end{minipage}\\end{center}\n", encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    F = np.array([0.5 * (1 + erf(np.sinh(x) / np.sqrt(2))) for x in GRID])
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    for n, st in zip([2, 8, 32], ["-", "--", ":"]):
        ax.plot(GRID, cdf[n] - F, st, label=f"n = {n}")
    ax.axhline(0, color="gray", lw=0.6)
    ax.set_xlabel("x")
    ax.set_ylabel(r"$F_n(x)-\Phi(\sinh x)$")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGS / "ch02_cdf.pdf")
    if not (c1 and c2 and c3 and c4):
        sys.exit(1)


if __name__ == "__main__":
    main()
