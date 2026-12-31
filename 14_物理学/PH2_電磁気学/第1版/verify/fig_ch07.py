"""第7章の図：表皮の解 B_x/B_0 = exp(-z/δ) cos(z/δ - ωt)。z/δ の刻み 0.02。"""
import math
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

Z = np.arange(0, 300 + 1) * 0.02  # z/δ = 0 から 6
PHASES = [0, math.pi / 4, math.pi / 2, 3 * math.pi / 4, math.pi]
LABELS = ["0", r"\pi/4", r"\pi/2", r"3\pi/4", r"\pi"]


def profile(z, wt):
    return np.exp(-z) * np.cos(z - wt)


if __name__ == "__main__":
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    for wt, lab, ls in zip(PHASES, LABELS, ["-", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1))]):
        ax.plot(Z, profile(Z, wt), ls=ls, lw=1.4, label=rf"$\omega t={lab}$")
    ax.plot(Z, np.exp(-Z), "k--", lw=0.8)
    ax.plot(Z, -np.exp(-Z), "k--", lw=0.8)
    ax.axhline(0, color="gray", lw=0.5)
    ax.set_xlabel(r"$z/\delta$")
    ax.set_ylabel(r"$B_x/B_0$")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    out = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch07_skin.pdf"
    fig.savefig(out, metadata={"CreationDate": None})
    print("wrote", out.name)
