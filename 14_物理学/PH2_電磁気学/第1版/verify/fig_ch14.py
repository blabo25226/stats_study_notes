"""第14章の図：figs/ch14_moving_charge.pdf

等速（+x方向、速さ v=βc）で動く点電荷の電場
    E(R, θ) = (q/(4πε0)) * (1-β^2) / (1-β^2 sin^2 θ)^(3/2) * Rhat / R^2
を、β=0, 0.6, 0.9 について極座標で比較する（左）と、
β=0.85 のときの現在の位置から出る x-y 面内の電気力線 16 本を描く（右）。
描く点の数は N_TH=361、電気力線は N_RAYS=16 本。単位は q/(4πε0)=1、R0=1。
"""
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = ["Yu Gothic", "MS Gothic", "sans-serif"]
plt.rcParams["pdf.fonttype"] = 42
FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"

N_TH = 361
BETAS = (0.0, 0.6, 0.9)
BETA_RAY = 0.85
N_RAYS = 16


def e_factor(theta, beta):
    """(1-β^2)/(1-β^2 sin^2 θ)^(3/2)。定数半径 R での |E| と静止時の |E| の比。"""
    return (1.0 - beta ** 2) / (1.0 - (beta * np.sin(theta)) ** 2) ** 1.5


def ray_angles_lab(beta, n_rays=N_RAYS):
    """静止系 S' で等間隔の角度 θ' から、実験室系 S での電気力線の角度 θ を計算。
    tan θ = y / (x - vt) = y' / (x'/γ) = γ tan θ'。
    """
    th_p = np.linspace(0.0, 2.0 * np.pi, n_rays, endpoint=False) + np.pi / n_rays
    gamma = 1.0 / np.sqrt(1.0 - beta ** 2)
    return np.arctan2(np.sin(th_p), np.cos(th_p) / gamma)


def main():
    FIGS.mkdir(exist_ok=True)
    th = np.linspace(0.0, 2.0 * np.pi, N_TH)

    fig = plt.figure(figsize=(6.8, 3.0))

    # 左：角度分布 |E(R,θ)| / E_Coulomb(R)（対数ではなく線形、β=0, 0.6, 0.9）
    ax1 = fig.add_subplot(121, projection="polar")
    colors = ["#555555", "#1F4E79", "#A12A2A"]
    styles = ["--", "-", "-"]
    for b, c, st in zip(BETAS, colors, styles):
        ax1.plot(th, e_factor(th, b), color=c, linestyle=st, lw=1.4,
                 label=rf"$\beta={b:.1f}$")
    ax1.set_rmax(2.6)
    ax1.set_rticks([1.0, 2.0])
    ax1.set_rlabel_position(45)
    ax1.set_title(r"$|\mathbf{E}|/E_0$（同じ距離 $R$）", fontsize=9.5, pad=18)
    ax1.legend(loc="upper left", bbox_to_anchor=(-0.48, 1.12), fontsize=7.5, frameon=False)
    ax1.annotate("", xy=(0, 2.48), xytext=(0, 1.55),
                 arrowprops=dict(arrowstyle="-|>", color="#2E6B30", lw=1.5))
    ax1.text(0.16, 2.08, r"$\mathbf{v}$", color="#2E6B30", fontsize=8.5,
             bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.85))

    # 右：等速電荷（β=0.85）の現在の位置から出る電気力線
    ax2 = fig.add_subplot(122)
    angles = ray_angles_lab(BETA_RAY, N_RAYS)
    r_max = 1.6
    for a in angles:
        xs = [0.0, r_max * np.cos(a)]
        ys = [0.0, r_max * np.sin(a)]
        ax2.plot(xs, ys, color="#1F4E79", lw=1.0)
        # 矢印（正電荷から外向き）
        rm = 0.95
        ax2.annotate("", xy=(rm * np.cos(a), rm * np.sin(a)),
                     xytext=((rm - 0.18) * np.cos(a), (rm - 0.18) * np.sin(a)),
                     arrowprops=dict(arrowstyle="-|>", color="#1F4E79", lw=1.0))
    ax2.plot([0.0], [0.0], "o", color="#A12A2A", ms=6, zorder=5)
    ax2.annotate("", xy=(0.72, 0.0), xytext=(0.08, 0.0),
                 arrowprops=dict(arrowstyle="-|>", color="#2E6B30", lw=1.8), zorder=6)
    ax2.text(0.78, 0.0, r"$\mathbf{v}$", color="#2E6B30", fontsize=9, va="center", ha="left",
             bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.9), zorder=7)
    ax2.set_xlim(-1.5, 1.5)
    ax2.set_ylim(-1.35, 1.35)
    ax2.set_aspect("equal")
    ax2.set_xlabel(r"$x-vt$（説明用の単位）", fontsize=8.5)
    ax2.set_ylabel(r"$y$（説明用の単位）", fontsize=8.5)
    ax2.set_title(rf"電気力線（$\beta={BETA_RAY:.2f}$、{N_RAYS}本）", fontsize=9.5, pad=8)
    ax2.grid(True, linestyle=":", alpha=0.4)

    fig.subplots_adjust(left=0.14, right=0.96, bottom=0.14, top=0.76, wspace=0.38)
    out = FIGS / "ch14_moving_charge.pdf"
    fig.savefig(out)
    plt.close()
    print("wrote", out)
    print("N_TH", N_TH, "N_RAYS", N_RAYS)


if __name__ == "__main__":
    main()
