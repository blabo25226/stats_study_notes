"""PR6 第1章の数値実験：オイラー・丸山法の終点のヒストグラムを、熱核と OU 過程のガウス密度に比べる。

使い方: python sim_ch01.py   （verify フォルダでも別の場所からでも動く。図は ../figs/ch01_hist.pdf）

実行前に固定した条件（結果を見た後で変えない）
-------------------------------------------
乱数      : numpy.random.default_rng。SeedSequence(20261225).spawn(3) の3系列を実験ごとに1つ使う。
反復数    : 実験ごとに M = 200000 本。終端時刻 T = 1。
実験      : (H)  熱核      dX = dW,                  X0 = 0, 刻み h = 1/64
            (O4) OU 過程   dX = -X dt + sqrt(2) dW,  X0 = 2, 刻み h = 1/4
            (O64)OU 過程   同上,                                 h = 1/64
階級      : 幅 0.25。(H) は [-3,3]、(O4)(O64) は [-2.5,4] を区切り、両側の外をそれぞれ1階級にする。
比較対象  : オイラー・丸山法の値の法則（正規分布。平均と分散は閉じた式）から計算した階級の確率 pi_k。
統計量    : z_k = (N_k - M pi_k) / sqrt(M pi_k (1 - pi_k))。
合否      : 3実験の全階級の数を B として、すべての |z_k| <= z* なら合格。
            z* は標準正規分布の上側 0.01/(2B) 点（ボンフェローニの方法。全体の水準 0.01）。
対照      : (O4) の度数を「厳密な解の法則」の階級の確率と比べると max|z_k| > z* になること
            （離散化の誤差が、この標本の大きさで見えること）。ならなければ不合格。
参考      : (O64) と厳密な解の法則の比較は、値を表示するだけで合否に使わない。
"""
import pathlib
import platform
import sys

import numpy as np
import scipy
from scipy.stats import norm

SEED = 20261225
M = 200_000
T = 1.0
WIDTH = 0.25
LEVEL = 0.01


def em_law(theta, sigma, x0, h):
    """dX = -theta X dt + sigma dW のオイラー・丸山法の終点の平均と分散。theta = 0 も可。"""
    n = round(T / h)
    r = 1.0 - theta * h
    mean = r ** n * x0
    var = sigma ** 2 * h * sum(r ** (2 * k) for k in range(n))
    return mean, var


def exact_law(theta, sigma, x0):
    if theta == 0:
        return x0, sigma ** 2 * T
    return x0 * np.exp(-theta * T), sigma ** 2 * (1 - np.exp(-2 * theta * T)) / (2 * theta)


def simulate(rng, theta, sigma, x0, h):
    x = np.full(M, float(x0))
    s = sigma * np.sqrt(h)
    for _ in range(round(T / h)):
        x += -theta * x * h + s * rng.standard_normal(M)
    return x


def bin_probs(edges, law):
    m, v = law
    cdf = norm.cdf((edges - m) / np.sqrt(v))
    return np.diff(np.concatenate(([0.0], cdf, [1.0])))


def zscores(counts, p):
    return (counts - M * p) / np.sqrt(M * p * (1 - p))


EXPERIMENTS = {
    "H": dict(theta=0.0, sigma=1.0, x0=0.0, h=1 / 64, lo=-3.0, hi=3.0),
    "O4": dict(theta=1.0, sigma=np.sqrt(2.0), x0=2.0, h=1 / 4, lo=-2.5, hi=4.0),
    "O64": dict(theta=1.0, sigma=np.sqrt(2.0), x0=2.0, h=1 / 64, lo=-2.5, hi=4.0),
}


def main():
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}")
    seeds = np.random.SeedSequence(SEED).spawn(len(EXPERIMENTS))
    res = {}
    for (name, c), seed in zip(EXPERIMENTS.items(), seeds):
        edges = np.arange(c["lo"], c["hi"] + WIDTH / 2, WIDTH)
        x = simulate(np.random.default_rng(seed), c["theta"], c["sigma"], c["x0"], c["h"])
        counts = np.bincount(np.searchsorted(edges, x, side="right"), minlength=len(edges) + 1)
        res[name] = dict(c, edges=edges, x=x, counts=counts)

    B = sum(len(r["counts"]) for r in res.values())
    zstar = norm.isf(LEVEL / (2 * B))
    print(f"B = {B}, z* = {zstar:.3f}")
    ok = True
    for name, r in res.items():
        law_em = em_law(r["theta"], r["sigma"], r["x0"], r["h"])
        law_ex = exact_law(r["theta"], r["sigma"], r["x0"])
        z_em = zscores(r["counts"], bin_probs(r["edges"], law_em))
        z_ex = zscores(r["counts"], bin_probs(r["edges"], law_ex))
        m, v = r["x"].mean(), r["x"].var(ddof=1)
        # 95%信頼区間は 推定値 ± 1.96×標準誤差（正規近似。分散の標準誤差は値が正規分布に従うことを使う）
        hm, hv = 1.96 * np.sqrt(v / M), 1.96 * v * np.sqrt(2 / (M - 1))
        print(f"{name}: mean {m:.4f} 95%CI [{m - hm:.4f}, {m + hm:.4f}] (EM {law_em[0]:.4f}, exact {law_ex[0]:.4f}) "
              f"var {v:.4f} 95%CI [{v - hv:.4f}, {v + hv:.4f}] (EM {law_em[1]:.4f}, exact {law_ex[1]:.4f})")
        print(f"    bins {len(z_em)}, max|z| vs EM law {np.abs(z_em).max():.2f}, vs exact law {np.abs(z_ex).max():.2f}")
        ok &= np.abs(z_em).max() <= zstar
        if name == "O4":
            ok &= np.abs(z_ex).max() > zstar
    plot(res)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


def plot(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({"pdf.fonttype": 42, "font.family": "Yu Gothic", "font.size": 9})
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6))
    for ax, name, title in zip(axes, ["H", "O4"], ["熱核（h = 1/64）", "OU過程（h = 1/4）"]):
        r = res[name]
        e = r["edges"]
        height = r["counts"][1:-1] / (M * WIDTH)
        ax.bar(e[:-1], height, width=WIDTH, align="edge", color="0.82", edgecolor="0.55", linewidth=0.4,
               label="度数（相対度数÷幅）")
        y = np.linspace(r["lo"], r["hi"], 400)
        m, v = exact_law(r["theta"], r["sigma"], r["x0"])
        ax.plot(y, norm.pdf(y, m, np.sqrt(v)), "k-", lw=1.1, label="解の密度")
        if name == "O4":
            m, v = em_law(r["theta"], r["sigma"], r["x0"], r["h"])
            ax.plot(y, norm.pdf(y, m, np.sqrt(v)), "--", color="#A12A2A", lw=1.1, label="オイラー・丸山法の密度")
        ax.set_title(title)
        ax.set_xlabel("y")
        ax.set_ylim(0, 0.68 if name == "O4" else 0.52)
        ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    out = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch01_hist.pdf"
    fig.savefig(out, metadata={"CreationDate": None})
    print("wrote figs/ch01_hist.pdf")


if __name__ == "__main__":
    sys.exit(main())
