"""PH6 第8章の図を作るスクリプト。

出力（../figs/）:
    ch08_two_rho.pdf   : 同じ f_1 をもち共分散 c だけが異なる2つの 2粒子位置密度 rho(x1,x2,0)
    ch08_hmf_sim.pdf   : HMF 模型の数値実験（M_x(T) の標準偏差の N スケーリングとエネルギー誤差）
"""
import json
import math
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False
rcParams["mathtext.fontset"] = "cm"

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
FIGS.mkdir(exist_ok=True)
SIM_JSON = pathlib.Path(__file__).resolve().parent / "sim_ch08_result.json"

BKBLUE = "#1F4E79"
BKORANGE = "#B35C00"
BKRED = "#A12A2A"
BKGREEN = "#2E6B30"
BKGRAY = "#555555"


def make_two_rho():
    """c=0 と c=0.7 の2つの 2変数正規密度と、共通の周辺密度 n(x1)。"""
    grid = np.linspace(-3.0, 3.0, 180)
    X1, X2 = np.meshgrid(grid, grid)
    marg = np.exp(-0.5 * grid ** 2) / math.sqrt(2.0 * math.pi)

    fig = plt.figure(figsize=(5.6, 2.7))
    gs = fig.add_gridspec(2, 4, width_ratios=[1.0, 0.28, 1.0, 0.28],
                          height_ratios=[0.28, 1.0], wspace=0.14, hspace=0.14)

    for idx, (c_val, title, color) in enumerate([
        (0.0, r"$c = 0$（独立）", BKBLUE),
        (0.7, r"$c = 0.7\,\sigma_x^2$（正の相関）", BKORANGE),
    ]):
        col = idx * 2
        det = 1.0 - c_val ** 2
        Q = (X1 ** 2 - 2 * c_val * X1 * X2 + X2 ** 2) / det
        Z = np.exp(-0.5 * Q) / (2.0 * math.pi * math.sqrt(det))

        ax = fig.add_subplot(gs[1, col])
        levels = np.linspace(0.02, 0.16, 6) if c_val == 0 else np.linspace(0.02, 0.24, 6)
        ax.contourf(X1, X2, Z, levels=levels, cmap="Blues" if idx == 0 else "Oranges", alpha=0.75)
        ax.contour(X1, X2, Z, levels=levels, colors=color, linewidths=0.9)
        ax.plot([-2.8, 2.8], [-2.8, 2.8], ls=":", color=BKGRAY, lw=0.7)
        ax.set_xlim(-3, 3)
        ax.set_ylim(-3, 3)
        ax.set_xlabel(r"$x_1 / \sigma_x$", fontsize=12.5)
        if idx == 0:
            ax.set_ylabel(r"$x_2 / \sigma_x$", fontsize=12.5)
        else:
            ax.set_yticklabels([])
        ax.tick_params(labelsize=11.5)
        ax.set_aspect("equal")

        ax_top = fig.add_subplot(gs[0, col], sharex=ax)
        ax_top.plot(grid, marg, color=color, lw=1.4)
        ax_top.fill_between(grid, 0, marg, color=color, alpha=0.18)
        ax_top.set_ylim(0, 0.48)
        ax_top.set_yticks([])
        ax_top.tick_params(axis="x", labelbottom=False)
        ax_top.spines["top"].set_visible(False)
        ax_top.spines["right"].set_visible(False)
        ax_top.spines["left"].set_visible(False)
        ax_top.set_title(title, fontsize=12.5, pad=4)

        ax_right = fig.add_subplot(gs[1, col + 1], sharey=ax)
        ax_right.plot(marg, grid, color=color, lw=1.4)
        ax_right.fill_betweenx(grid, 0, marg, color=color, alpha=0.18)
        ax_right.set_xlim(0, 0.48)
        ax_right.set_xticks([])
        ax_right.tick_params(axis="y", labelleft=False)
        ax_right.spines["top"].set_visible(False)
        ax_right.spines["right"].set_visible(False)
        ax_right.spines["bottom"].set_visible(False)

    out = FIGS / "ch08_two_rho.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"wrote {out}")


def make_hmf_sim():
    data = json.loads(SIM_JSON.read_text(encoding="utf-8"))
    seeds = data["params"]["seeds"]
    N_list = np.array(data["params"]["N_list"], dtype=float)
    R = data["params"]["R_trials"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.8, 2.15))

    colors = [BKBLUE, BKORANGE, BKGREEN]
    markers = ["o", "s", "^"]
    offsets = [0.94, 1.0, 1.06]
    for s_idx, seed in enumerate(seeds):
        rows = data["seeds"][str(seed)]["rows"]
        svals = np.array([r["sd_Mx"] for r in rows])
        # s の標準誤差の近似 ≈ s / sqrt(2*(R-1))
        yerr = svals / math.sqrt(2.0 * (R - 1))
        slope = data["seeds"][str(seed)]["slope"]
        ax1.errorbar(
            N_list * offsets[s_idx], svals, yerr=yerr,
            fmt=markers[s_idx], color=colors[s_idx], markersize=5, capsize=2.5,
            lw=1.0, label=f"シード {seed}（傾き {slope:.3f}）",
        )

    N_line = np.logspace(math.log10(80), math.log10(8000), 100)
    ax1.plot(N_line, 1.0 / np.sqrt(2.0 * N_line), color=BKRED, ls="--", lw=1.3,
             label=r"初期値 $(2N)^{-1/2}$")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_ylim(1.5e-4, 1.3e-1)  # 凡例が点と重ならないように下を空ける
    ax1.set_xlabel(r"粒子数 $N$", fontsize=11)
    ax1.set_ylabel(r"$s_M(N)$", fontsize=11)
    ax1.set_title(r"$M_x(T_{\mathrm{end}})$ の標本標準偏差", fontsize=11)
    ax1.legend(fontsize=8.2, frameon=False, loc="lower left", handlelength=1.4)
    ax1.grid(True, which="both", ls=":", alpha=0.4)
    ax1.tick_params(labelsize=10)

    dc = data["dt_check"]
    ax2.plot(dc["t_coarse"], np.array(dc["h_coarse"]) * 1e6, color=BKBLUE, lw=1.4,
             label=r"$\Delta t = 0.05$")
    ax2.plot(dc["t_fine"], np.array(dc["h_fine"]) * 1e6, color=BKORANGE, ls="--", lw=1.4,
             label=r"$\Delta t = 0.025$")
    ax2.set_xlabel(r"時刻 $t$（無次元）", fontsize=11)
    ax2.set_ylabel(r"平均誤差（$\times 10^{-6}$）", fontsize=11)
    ax2.set_title(rf"エネルギー保存（$N=400$, 比 = {dc['ratio']:.2f}）", fontsize=11)
    ax2.legend(fontsize=10, frameon=False, loc="upper left")
    ax2.set_ylim(-0.05, 1.85)  # 凡例が曲線と重ならないように上を空ける
    ax2.grid(True, ls=":", alpha=0.4)
    ax2.tick_params(labelsize=10)

    fig.tight_layout(w_pad=2.2)
    out = FIGS / "ch08_hmf_sim.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    make_two_rho()
    make_hmf_sim()
