"""PH2 第2章の図：有限の棒と無限の線の比、2つの帯電球のエネルギー。"""
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

fig, ax = plt.subplots(1, 2, figsize=(8.4, 2.9))
x = np.linspace(0, 3, 301)
ax[0].plot(x, 1 / np.sqrt(1 + x**2), "k")
ax[0].axhline(1, color="0.6", ls="--", lw=0.8)
ax[0].set_xlabel("s / L")
ax[0].set_ylabel("E(rod) / E(infinite line)")
ax[0].set_ylim(0, 1.1)
a = np.linspace(0.05, 0.5, 200)  # a/d, d >= 2a
self_e = 2 * 3 / (5 * a)  # in units k q^2 / d
ax[1].plot(a, self_e, "k", label="self (both balls)")
ax[1].plot(a, np.ones_like(a), "k--", label="cross term")
ax[1].set_yscale("log")
ax[1].set_xlabel("a / d")
ax[1].set_ylabel("energy / (k q$^2$/d)")
ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch02_rod_energy.pdf")
