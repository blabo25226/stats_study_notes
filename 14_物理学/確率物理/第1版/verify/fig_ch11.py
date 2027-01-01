"""PH7 第11章の図を ../figs/ に PDF で出力する。"""
import pathlib
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import beta

plt.rcParams.update({"font.family": "Yu Gothic", "font.size": 9, "pdf.fonttype": 42,
                     "mathtext.fontset": "cm", "axes.unicode_minus": False})
OUT = pathlib.Path(__file__).resolve().parent.parent / "figs"
rng = np.random.default_rng(1126)


def abp(T, h):
    n = int(T / h)
    phi = np.cumsum(np.sqrt(2 * h) * rng.standard_normal(n))
    return np.r_[[[0, 0]], np.cumsum(h * np.c_[np.cos(phi), np.sin(phi)], axis=0)]


def bm(T, h, D):
    n = int(T / h)
    return np.r_[[[0, 0]], np.cumsum(np.sqrt(2 * D * h) * rng.standard_normal((n, 2)), axis=0)]


fig, axs = plt.subplots(1, 2, figsize=(6.2, 2.9))
for ax, T, h in ((axs[0], 20, 0.02), (axs[1], 400, 0.05)):
    a, b = abp(T, h), bm(T, h, 0.5)
    ax.plot(a[:, 0], a[:, 1], lw=1.0, color="C3", label="自分で動く粒")
    ax.plot(b[:, 0], b[:, 1], lw=0.6, color="C0", alpha=0.8, label="ブラウン運動")
    ax.plot(0, 0, "ko", ms=3)
    ax.set_title(f"時間 {T}")
    ax.set_aspect("equal", "datalim")
    ax.set_xlabel(r"$x\,/\,(v_0/D_r)$")
    ax.set_ylabel(r"$y\,/\,(v_0/D_r)$")
axs[0].legend(frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "fig11_traj.pdf")
plt.close(fig)

lam, v0 = 0.5, 1.0
fig, axs = plt.subplots(1, 3, figsize=(6.2, 2.2))
for ax, th in zip(axs, (0.1, 0.25, 1.0)):
    q, L = lam / th, v0 / th
    u = np.linspace(-0.995, 0.995, 800)
    P = (1 - u * u) ** (q - 1) / (2 ** (2 * q - 1) * beta(q, q) * L)
    var = v0**2 / (2 * lam * th)
    x = np.linspace(-1.3 * L, 1.3 * L, 600)
    ax.plot(u * L, P, color="C3")
    ax.plot(x, np.exp(-x**2 / (2 * var)) / np.sqrt(2 * np.pi * var), "--", color="C0")
    for s in (-L, L):
        ax.axvline(s, color="0.7", lw=0.7)
    ax.set_title(rf"$\theta={th}$ ($q={q:g}$)")
    ax.set_ylim(0, None)
    ax.set_xlabel("$x$")
axs[0].set_ylabel("密度")
fig.tight_layout()
fig.savefig(OUT / "fig11_trap.pdf")
plt.close(fig)
