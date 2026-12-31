"""第12章の図：figs/ch12_fresnel.pdf（反射率と入射角）、ch12_plasma.pdf（プラズマの分散と速さ）。"""
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = ["Yu Gothic", "MS Gothic", "sans-serif"]
plt.rcParams["pdf.fonttype"] = 42
FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
N_WATER = 1.333


def reflectance(theta, n1, n2):
    """非磁性の2つの物質の境界の反射率 (R_s, R_p)。theta はラジアンの配列。全反射では1。"""
    c1 = np.cos(theta)
    c2 = np.sqrt((1 - (n1 / n2 * np.sin(theta)) ** 2).astype(complex))
    rs = (n1 * c1 - n2 * c2) / (n1 * c1 + n2 * c2)
    rp = (n2 * c1 - n1 * c2) / (n2 * c1 + n1 * c2)
    return np.abs(rs) ** 2, np.abs(rp) ** 2


def plasma(ck):
    """omega/omega_p、位相速度/c、群速度/c（横軸は ck/omega_p）。"""
    w = np.sqrt(1 + ck ** 2)
    return w, w / ck, ck / w


def main():
    FIGS.mkdir(exist_ok=True)
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7))
    th = np.linspace(0, np.pi / 2, 901)[:-1]
    deg = np.degrees(th)
    for ax, (n1, n2, title) in zip(axs, [(1.0, N_WATER, "空気から水へ"), (N_WATER, 1.0, "水から空気へ")]):
        Rs, Rp = reflectance(th, n1, n2)
        ax.plot(deg, Rs, label=r"$R_s$（入射面に垂直）")
        ax.plot(deg, Rp, "--", label=r"$R_p$（入射面内）")
        tb = np.degrees(np.arctan(n2 / n1))
        ax.axvline(tb, color="gray", lw=0.8, ls=":")
        ax.text(tb - 2, 0.55, r"$\theta_{\mathrm{B}}$", ha="right")
        if n1 > n2:
            tc = np.degrees(np.arcsin(n2 / n1))
            ax.axvline(tc, color="gray", lw=0.8, ls="-.")
            ax.text(tc + 2, 0.55, r"$\theta_{\mathrm{c}}$")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("入射角 (度)")
        ax.set_ylim(-0.02, 1.05)
        ax.set_xlim(0, 90)
    axs[0].set_ylabel("反射率")
    axs[0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGS / "ch12_fresnel.pdf", metadata={"CreationDate": None})
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6))
    ck = np.linspace(0, 3, 301)
    axs[0].plot(ck, np.sqrt(1 + ck ** 2), label=r"$\omega^2=\omega_{\mathrm{p}}^2+c^2k^2$")
    axs[0].plot(ck, ck, "--", label=r"真空 $\omega=ck$")
    axs[0].axhspan(0, 1, color="orange", alpha=0.15)
    axs[0].text(1.8, 0.45, "伝わらない", fontsize=9)
    axs[0].set_xlabel(r"$ck/\omega_{\mathrm{p}}$")
    axs[0].set_ylabel(r"$\omega/\omega_{\mathrm{p}}$")
    axs[0].legend(fontsize=8, loc="upper left")
    k = ck[1:][ck[1:] >= 0.34]
    _, vp, vg = plasma(k)
    axs[1].plot(k, vp, label=r"位相速度 $v_{\mathrm{p}}/c$")
    axs[1].plot(k, vg, label=r"群速度 $v_{\mathrm{g}}/c$")
    axs[1].axhline(1, color="gray", lw=0.8, ls=":")
    axs[1].set_ylim(0, 3.2)
    axs[1].set_xlim(0, 3)
    axs[1].set_xlabel(r"$ck/\omega_{\mathrm{p}}$")
    axs[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "ch12_plasma.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
