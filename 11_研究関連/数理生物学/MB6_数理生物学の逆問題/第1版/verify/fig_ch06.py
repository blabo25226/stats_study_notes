"""第6章の図：移入死滅過程の、目標の事後分布の比較（乱数を使わない厳密な計算）。"""
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rcParams
from scipy.stats import poisson

from sim_ch06 import KMAX, Q, S, T, Y, exact_all

rcParams["font.family"] = "MS Gothic"
rcParams["pdf.fonttype"] = 42
rcParams["axes.unicode_minus"] = False


def main():
    ks, L, L0, L20 = exact_all()
    last = poisson.pmf(Y[-1], Q * ks * (1 - S ** T))
    dk = KMAX / ks.size
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    for w, lab, c, ls in ((L, "全データ（正しい事後分布）", "black", "-"),
                          (L0, "和が一致（ABC、幅0）", "#1f5fa8", "--"),
                          (L20, "和の差が20以下（ABC）", "#b35c00", "-."),
                          (last, "最後の観測だけ", "#777777", ":")):
        ax.plot(ks, w / w.sum() / dk, color=c, ls=ls, label=lab)
    ax.set_xlim(2, 24)
    ax.set_xlabel("移入の率 k")
    ax.set_ylabel("事後密度")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    out = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch06_post.pdf"
    fig.savefig(out)
    print("wrote", out.name)


if __name__ == "__main__":
    main()
