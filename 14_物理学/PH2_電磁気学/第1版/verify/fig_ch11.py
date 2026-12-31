"""第11章の図を作る：figs/ch11_bar.pdf（磁化した円柱の B と H）、ch11_loop.pdf（履歴の模型）、ch11_eps.pdf（模型の誘電率）。"""
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import ellipk, ellipe

plt.rcParams["font.family"] = ["Yu Gothic", "MS Gothic", "sans-serif"]
plt.rcParams["pdf.fonttype"] = 42
FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
R, HL = 1.0, 2.0          # 円柱の半径と半分の長さ（M=1）
MU0 = 4e-7 * np.pi        # 説明用（実測値との差は 1e-9 の桁）
GL_N = 200


def cylinder_B(z, rho, n=GL_N):
    """一様に磁化した円柱（M=1、軸は z）の B/mu0。側面の電流 K=1 の輪を積分する。rho は負でもよい。"""
    z, rho = np.broadcast_arrays(np.asarray(z, float), np.asarray(rho, float))
    s = np.where(rho < 0, -1.0, 1.0)
    r = np.maximum(np.abs(rho), 1e-9)
    t, w = np.polynomial.legendre.leggauss(n)
    zp, w = HL * t, HL * w
    dz = z[..., None] - zp
    rr = r[..., None]
    q = (R + rr) ** 2 + dz ** 2
    d = (R - rr) ** 2 + dz ** 2
    m = 4 * R * rr / q
    K, E = ellipk(m), ellipe(m)
    Bz = (K + (R ** 2 - rr ** 2 - dz ** 2) / d * E) / (2 * np.pi * np.sqrt(q))
    Br = dz * (-K + (R ** 2 + rr ** 2 + dz ** 2) / d * E) / (2 * np.pi * rr * np.sqrt(q))
    return (Bz * w).sum(-1), s * (Br * w).sum(-1)


def inside(z, rho):
    return (np.abs(z) < HL) & (np.abs(rho) < R)


def loop_B(H, Hc, Ms, h, up):
    """履歴の模型の B。up=True は H が増える側の枝。"""
    return MU0 * (H + Ms * np.tanh((H - (Hc if up else -Hc)) / h))


def eps_debye(f_hz, es=78.0, einf=5.0, tau=8.0e-12):
    return einf + (es - einf) / (1 - 2j * np.pi * f_hz * tau)


def eps_lorentz(x, s=0.5, g=0.1):
    return 1 + s / (1 - x ** 2 - 1j * g * x)


def fig_bar():
    z = np.linspace(-4.2, 4.2, 241)
    rho = np.linspace(-2.6, 2.6, 160)
    Z, P = np.meshgrid(z, rho)
    Bz, Br = cylinder_B(Z, P)
    Hz = Bz - inside(Z, P)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.5))
    for ax, U, title in [(axs[0], Bz, r"$\mathbf{B}/\mu_0$"), (axs[1], Hz, r"$\mathbf{H}$")]:
        ax.add_patch(plt.Rectangle((-HL, -R), 2 * HL, 2 * R, color="0.85", zorder=0))
        ax.streamplot(z, rho, U, Br, density=0.9, linewidth=0.7, arrowsize=0.8, color="C0")
        ax.set_title(title, fontsize=10)
        ax.set_aspect("equal")
        ax.set_xlim(-4.2, 4.2)
        ax.set_ylim(-2.6, 2.6)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(-HL + 0.15, -R + 0.15, "S", fontsize=9)
        ax.text(HL - 0.4, -R + 0.15, "N", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGS / "ch11_bar.pdf")
    plt.close(fig)


def fig_loop(Ms=1.0e6, Hc=100.0, h=100.0):
    H = np.linspace(-600, 600, 401)
    fig, ax = plt.subplots(figsize=(4.4, 2.7))
    up, dn = loop_B(H, Hc, Ms, h, True), loop_B(H, Hc, Ms, h, False)
    ax.plot(H, up, "C0")
    ax.plot(H, dn, "C3")
    for i, j, c, y in [(225, 235, "C0", up), (175, 165, "C3", dn)]:
        ax.annotate("", xy=(H[j], y[j]), xytext=(H[i], y[i]), arrowprops=dict(arrowstyle="->", color=c, lw=1.6))
    ax.axhline(0, color="0.6", lw=0.6)
    ax.axvline(0, color="0.6", lw=0.6)
    ax.set_xlabel(r"$H$ (A/m)", fontsize=9)
    ax.set_ylabel(r"$B$ (T)", fontsize=9)
    ax.text(110, -0.2, r"$H_{\rm c}$", fontsize=9)
    ax.text(10, 0.95, r"$B_{\rm r}$", fontsize=9)
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "ch11_loop.pdf")
    plt.close(fig)


def fig_eps():
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.5))
    f = np.logspace(8, 12, 300)
    e = eps_debye(f)
    axs[0].semilogx(f / 1e9, e.real, "C0", label="実部")
    axs[0].semilogx(f / 1e9, e.imag, "C3--", label="虚部")
    axs[0].set_xlabel("周波数 (GHz)", fontsize=9)
    axs[0].set_title("デバイ緩和（水）", fontsize=9)
    x = np.linspace(0, 2.5, 500)
    el = eps_lorentz(x)
    axs[1].plot(x, el.real, "C0", label="実部")
    axs[1].plot(x, el.imag, "C3--", label="虚部")
    axs[1].axhline(0, color="0.6", lw=0.6)
    axs[1].set_xlabel(r"$\omega/\omega_1$", fontsize=9)
    axs[1].set_title("ローレンツ模型", fontsize=9)
    for ax in axs:
        ax.tick_params(labelsize=8)
        ax.legend(fontsize=8, frameon=False)
        ax.set_ylabel(r"$\varepsilon/\varepsilon_0$", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGS / "ch11_eps.pdf")
    plt.close(fig)


if __name__ == "__main__":
    fig_bar()
    fig_loop()
    fig_eps()
    print("figs written")
