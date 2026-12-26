"""PH2 第3章の図：一様な電場の中の接地していない導体球の電気力線。

流れ関数 Psi = sin^2(theta) (r^2/2 + R^3/r) の等高線（R=1, E0=1）。軸対称なので子午面を描く。
"""
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

x = np.linspace(-3, 3, 601)
z = np.linspace(-2.6, 2.6, 521)
X, Z = np.meshgrid(x, z)
r = np.hypot(X, Z)
with np.errstate(divide="ignore", invalid="ignore"):
    psi = (X / r) ** 2 * (r**2 / 2 + 1 / r)
psi = np.where(r <= 1, np.nan, psi)
# 遠方で線が等間隔になるように、軸からの距離 x0 に当たる値を選ぶ
x0 = np.arange(0.25, 3.0, 0.3)
levels = x0**2 / 2
fig, ax = plt.subplots(figsize=(4.2, 3.6))
for sgn in (1, -1):
    ax.contour(sgn * X[:, 300:], Z[:, 300:], psi[:, 300:], levels=levels, colors="k", linewidths=0.8)
for px in (-2.4, -1.8, -1.2, 1.2, 1.8, 2.4):
    ax.annotate("", xy=(px * 1.0, -2.0), xytext=(px * 1.0, -2.35), arrowprops=dict(arrowstyle="->", lw=0.8))
ax.add_patch(plt.Circle((0, 0), 1.0, color="0.8"))
ax.text(0, 0.45, "+ + +", ha="center")
ax.text(0, -0.55, "- - -", ha="center")
ax.text(0, 0.0, "conductor", ha="center", fontsize=8)
ax.annotate("", xy=(3.35, 0.9), xytext=(3.35, -0.9), arrowprops=dict(arrowstyle="->", lw=1.6))
ax.text(3.45, 0, "$E_0$", va="center")
ax.set_xlim(-3, 3.8)
ax.set_ylim(-2.6, 2.6)
ax.set_aspect("equal")
ax.set_xlabel("x / R")
ax.set_ylabel("z / R")
fig.tight_layout()
fig.savefig(pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch03_uniform.pdf")
