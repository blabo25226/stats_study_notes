"""第7章の拍動流の図（流速の分布）を作る。使い方: python figs/ch07_figures.py"""
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import jv

HERE = pathlib.Path(__file__).resolve().parent
plt.rcParams.update({"font.size": 9, "mathtext.fontset": "cm"})


def profile(alpha, s, phase):
    """u / (K R^2 / (4 mu)) を返す。s=r/R、phase=omega t。"""
    z = alpha * np.exp(0.75j * np.pi)
    F = 4 / (1j * alpha**2) * (1 - jv(0, z * np.abs(s)) / jv(0, z))
    return (F * np.exp(1j * phase)).real


s = np.linspace(-1, 1, 401)
styles = [("-", "#1f4e9c"), ("--", "#c0392b"), (":", "#2e7d32"), ("-.", "#7b4fa0")]
fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.5))
for ax, alpha in zip(axes, (1, 4, 12)):
    for (ls, col), deg in zip(styles, (0, 45, 90, 135)):
        ax.plot(s, profile(alpha, s, np.deg2rad(deg)), ls, color=col, lw=1.3,
                label=rf"$\omega t={deg}^\circ$")
    ax.axhline(0, color="0.6", lw=0.6)
    ax.set_title(rf"$\alpha={alpha}$")
    ax.set_xlabel(r"$r/R$")
    ax.set_xticks([-1, 0, 1])
axes[0].set_ylabel(r"$u\,/\,(KR^2/4\mu)$")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.52, 1.02))
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(HERE / "ch07-pulsatile.pdf", metadata={"CreationDate": None})
print("saved ch07-pulsatile.pdf")
