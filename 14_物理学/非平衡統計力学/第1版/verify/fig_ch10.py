"""非平衡統計力学 第10章 図10.2（BGKの1次分布の形）を作る.

左は単純せん断流（c_z = 0 断面）、右は温度勾配。右は c_y = c_z = 0 の断面と、
c_y, c_z で積分した分布を重ねる。縦軸は分布のずれを (ピーク値 × tau v_th d_x log T) で
割った値で、ピーク値は断面では 3 次元の M_max、積分後では 1 次元マクスウェル分布の
最大値 n/(sqrt(2 pi) v_th)。曲線の最大値を 1 にそろえる規格化ではない。乱数は使わない。
数値実験 sim_ch10.py とは独立に動く。出力は figs/ch10_f1_modes.pdf。
"""

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.family"] = "Yu Gothic"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["mathtext.fontset"] = "cm"
plt.rcParams["font.size"] = 13

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"


def main() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 4.3))

    g = np.linspace(-3.0, 3.0, 161)
    cx, cy = np.meshgrid(g, g)
    shear = -cx * cy * np.exp(-0.5 * (cx**2 + cy**2))
    levels = np.linspace(-0.36, 0.36, 13)
    cf = ax1.contourf(cx, cy, shear, levels=levels, cmap="RdBu_r", extend="both")
    ax1.contour(cx, cy, shear, levels=[0.0], colors="#333333", linewidths=0.8)
    cb = fig.colorbar(cf, ax=ax1, shrink=0.9, ticks=[-0.3, -0.15, 0.0, 0.15, 0.3])
    cb.set_label(r"$f^{(1)}/(M_{\max}\,\tau\,\partial_x u_y)$")
    ax1.set_xlabel(r"$\xi_x=c_x/v_{\mathrm{th}}$")
    ax1.set_ylabel(r"$\xi_y=c_y/v_{\mathrm{th}}$")
    ax1.set_title(r"せん断流（$c_z=0$ 断面）")
    ax1.set_aspect("equal")

    xi = np.linspace(-3.8, 3.8, 401)
    weight = np.exp(-0.5 * xi**2)
    section = -(0.5 * xi**2 - 2.5) * xi * weight
    marginal = -(0.5 * xi**2 - 1.5) * xi * weight  # E[xi_y^2 + xi_z^2] = 2
    ax2.axhline(0.0, color="#555555", lw=0.8)
    ax2.plot(xi, section, color="#1F4E79", lw=2.0, label=r"断面（反転 $\sqrt{5}$）")
    ax2.plot(xi, marginal, color="#A12A2A", lw=2.0, ls="--", label=r"積分後（反転 $\sqrt{3}$）")
    for r, col, ls in ((np.sqrt(5.0), "#1F4E79", ":"), (np.sqrt(3.0), "#A12A2A", ":")):
        ax2.axvline(r, color=col, lw=0.9, ls=ls)
        ax2.axvline(-r, color=col, lw=0.9, ls=ls)
    ax2.set_xlim(-3.8, 3.8)
    ax2.set_ylim(-1.9, 2.9)
    ax2.set_xlabel(r"$\xi_x=c_x/v_{\mathrm{th}}$")
    ax2.set_ylabel(r"ずれ／（ピーク値$\times\,\tau v_{\mathrm{th}}\,\partial_x\log T$）")
    ax2.set_title(r"温度勾配（$\partial_x T>0$）")
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper center", fontsize=12)

    fig.tight_layout()
    FIGS.mkdir(exist_ok=True)
    out = FIGS / "ch10_f1_modes.pdf"
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out.name)


if __name__ == "__main__":
    main()
