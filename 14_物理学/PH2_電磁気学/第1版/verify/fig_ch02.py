"""PH2 第2章の図：有限の棒と無限の線の比と2つの帯電球のエネルギー、電気力線と等電位線、球殻の遮蔽。"""
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
plt.rcParams.update({"font.family": "Yu Gothic", "pdf.fonttype": 42, "axes.unicode_minus": False,
                     "font.size": 9})

# 1. 棒の比と2球のエネルギー
fig, ax = plt.subplots(1, 2, figsize=(8.4, 2.9))
x = np.linspace(0, 3, 301)
ax[0].plot(x, 1 / np.sqrt(1 + x**2), "k")
ax[0].axhline(1, color="0.6", ls="--", lw=0.8)
ax[0].set_xlabel("$s/L$")
ax[0].set_ylabel("棒の電場 ÷ 無限の線の式")
ax[0].set_ylim(0, 1.1)
a = np.linspace(0.05, 0.5, 200)  # a/d, d >= 2a
self_e = 2 * 3 / (5 * a)  # k_e q^2 / d を単位とする
ax[1].plot(a, self_e, "k", label="自己エネルギー（2球の和）")
ax[1].plot(a, np.ones_like(a), "k--", label="交差項")
ax[1].set_yscale("log")
ax[1].set_xlabel("$a/d$")
ax[1].set_ylabel("エネルギー ÷ $(k_e q^2/d)$")
ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIGS / "ch02_rod_energy.pdf")
plt.close(fig)

# 2. 点電荷と正負の2電荷。子午面の電気力線は流れ関数の等高線
g = np.linspace(-2, 2, 801)
X, Z = np.meshgrid(g, g)
fig, ax = plt.subplots(1, 2, figsize=(6.6, 3.3))
for k in range(12):
    t = 2 * np.pi * (k + 0.5) / 12
    u = np.array([np.cos(t), np.sin(t)])
    ax[0].plot(*np.outer(u, [0.1, 2.8]), "k", lw=0.8)
    ax[0].annotate("", xy=1.2 * u, xytext=1.0 * u, arrowprops=dict(arrowstyle="->", lw=0.8))
r = np.hypot(X, Z)
ax[0].contour(X, Z, 1 / np.maximum(r, 1e-9), levels=[0.6, 0.9, 1.5, 3], colors="0.45",
              linestyles="--", linewidths=0.7)
ax[0].plot(0, 0, "o", color="white", mec="k", ms=11)
ax[0].text(0, 0, "+", ha="center", va="center")

h = 0.5  # 電荷は (0, +h) と (0, -h)


def pair(px, pz):
    r1 = np.maximum(np.hypot(px, pz - h), 1e-9)
    r2 = np.maximum(np.hypot(px, pz + h), 1e-9)
    psi = (pz - h) / r1 - (pz + h) / r2
    phi = 1 / r1 - 1 / r2
    Ex = px / r1**3 - px / r2**3
    Ez = (pz - h) / r1**3 - (pz + h) / r2**3
    return psi, phi, Ex, Ez


psi, phi, _, _ = pair(X, Z)
mid = 400  # g[400] = 0
levels = [-1.75, -1.5, -1.25, -1.0, -0.75, -0.5, -0.25]
for half in (slice(0, mid + 1), slice(mid, None)):
    cs = ax[1].contour(X[:, half], Z[:, half], psi[:, half], levels=levels, colors="k",
                       linewidths=0.8, linestyles="-")
    for segs in cs.allsegs:
        for seg in segs:
            if len(seg) < 20:
                continue
            i = int(np.argmin(np.abs(seg[:, 1])))
            if abs(seg[i, 1]) > 0.05:
                i = len(seg) // 2
            p = seg[i]
            if np.abs(p).max() > 1.95:
                continue
            _, _, ex, ez = pair(*p)
            e = np.array([ex, ez]) / np.hypot(ex, ez)
            ax[1].annotate("", xy=p + 0.08 * e, xytext=p - 0.08 * e,
                           arrowprops=dict(arrowstyle="->", lw=0.8))
for z0, z1 in ((0.95, 1.2), (-1.2, -0.95)):  # 軸の上の線
    ax[1].annotate("", xy=(0, z1), xytext=(0, z0), arrowprops=dict(arrowstyle="->", lw=0.8))
ax[1].plot([0, 0], [-2, 2], "k", lw=0.8)
ax[1].annotate("", xy=(0, -0.12), xytext=(0, 0.12), arrowprops=dict(arrowstyle="->", lw=0.8))
ax[1].contour(X, Z, phi, levels=[-2, -1, -0.5, -0.2, 0, 0.2, 0.5, 1, 2], colors="0.45",
              linestyles="--", linewidths=0.7)
for z0, s in ((h, "+"), (-h, "−")):
    ax[1].plot(0, z0, "o", color="white", mec="k", ms=11, zorder=5)
    ax[1].text(0, z0, s, ha="center", va="center", zorder=6)
for b in ax:
    b.set_xlim(-2, 2)
    b.set_ylim(-2, 2)
    b.set_aspect("equal")
    b.set_xticks([])
    b.set_yticks([])
fig.tight_layout()
fig.savefig(FIGS / "ch02_fieldlines.pdf")
plt.close(fig)

# 3. 一様な外場（右向き）の中の導体の球殻。外は Psi = sin^2(theta) (r^2/2 + 1/r) の等高線
x = np.linspace(-2.6, 2.6, 1041)
y = np.linspace(-2.0, 2.0, 801)
X, Y = np.meshgrid(x, y)
r = np.maximum(np.hypot(X, Y), 1e-9)
psi = np.where(r <= 1, np.nan, (Y / r) ** 2 * (r**2 / 2 + 1 / r))
fig, ax = plt.subplots(figsize=(3.6, 2.8))
levels = np.arange(0.2, 2.0, 0.3) ** 2 / 2
for half in (slice(400, None), slice(0, 401)):
    ax.contour(X[half, :], Y[half, :], psi[half, :], levels=levels, colors="k", linewidths=0.8,
               linestyles="-")
for sx in (-2.3, 2.0):
    for sy in (-1.1, -0.5, 0.5, 1.1):
        ax.annotate("", xy=(sx + 0.3, sy * 1.0), xytext=(sx, sy * 1.0),
                    arrowprops=dict(arrowstyle="->", lw=0.6, color="0.4"))
ax.add_patch(plt.Circle((0, 0), 1.0, color="0.75"))
ax.add_patch(plt.Circle((0, 0), 0.68, color="white"))
ax.text(0, 0, "空洞\n$\\mathbf{E}=0$", ha="center", va="center")
for t in (-45, -22, 0, 22, 45):
    c, s = np.cos(np.radians(t)), np.sin(np.radians(t))
    ax.text(0.84 * c, 0.84 * s, "+", ha="center", va="center")
    ax.text(-0.84 * c, 0.84 * s, "−", ha="center", va="center")
ax.set_xlim(-2.4, 2.4)
ax.set_ylim(-1.8, 1.8)
ax.set_aspect("equal")
ax.axis("off")
fig.tight_layout()
fig.savefig(FIGS / "ch02_shield.pdf")
