"""第11章の図を作る：figs/ch11_bar.pdf（磁化した円柱の B と H）、ch11_shell.pdf（球の殻の遮蔽）、ch11_loop.pdf（履歴の模型）、ch11_eps.pdf（模型の誘電率）。"""
import functools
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


@functools.lru_cache(maxsize=None)
def gauss(n):
    return np.polynomial.legendre.leggauss(n)


def cylinder_B(z, rho, n=GL_N):
    """一様に磁化した円柱（M=1、軸は z）の B/mu0。側面の電流 K=1 の輪を積分する。rho は負でもよい。"""
    z, rho = np.broadcast_arrays(np.asarray(z, float), np.asarray(rho, float))
    s = np.where(rho < 0, -1.0, 1.0)
    r = np.maximum(np.abs(rho), 1e-9)
    t, w = gauss(n)
    # z' = z + eps*sinh(u)：側面の近くで鋭くなる山（幅 |R-r|）を解像する
    eps = np.maximum(np.abs(R - r), 1e-6)[..., None]
    u0 = np.arcsinh((-HL - z[..., None]) / eps)
    u1 = np.arcsinh((HL - z[..., None]) / eps)
    u = (u0 + u1) / 2 + (u1 - u0) / 2 * t
    w = (u1 - u0) / 2 * w * eps * np.cosh(u)
    dz = -eps * np.sinh(u)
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


def trace(z0, r0, sub, sign=1.0, ds=0.04, nmax=900, closed=False):
    """(z0,r0) から場の向き（sign=-1 は逆向き）へ線を追う。sub は H なら True（磁石の中で M を引く）。"""
    def f(p):
        Bz, Br = cylinder_B(p[0], p[1], 120)
        v = np.array([float(Bz) - (1.0 if sub and inside(p[0], p[1]) else 0.0), float(Br)])
        return sign * v / np.linalg.norm(v)

    p = np.array([z0, r0], float)
    pts = [p.copy()]
    for k in range(nmax):
        k1 = f(p)
        k2 = f(p + ds / 2 * k1)
        k3 = f(p + ds / 2 * k2)
        k4 = f(p + ds * k3)
        q = p + ds / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if sub and k > 5 and abs(q[1]) < R and (abs(abs(q[0]) - HL) < ds or (abs(q[0]) - HL) * (abs(p[0]) - HL) < 0):
            # 端の面の直前で終わる（面をまたいで刻むと、跳ぶ場が打ち消し合って線が面を滑る）
            pts.append(p)
            pts.append(np.array([np.copysign(HL, q[0]), p[1] + (q[1] - p[1])]))
            break
        if closed and k > 20 and p[0] < z0 <= q[0] and abs(q[1] - r0) < 0.05:
            pts.append(np.array([z0, r0]))      # 輪が閉じた
            break
        p = q
        pts.append(p.copy())
        if abs(p[0]) > 4.6 or abs(p[1]) > 3.0:
            break
    return np.array(pts)


def arrow(ax, line, where):
    k = max(1, min(len(line) - 2, int(where * len(line))))
    ax.annotate("", xy=line[k + 1], xytext=line[k], arrowprops=dict(arrowstyle="-|>", color="C0", lw=0.7, mutation_scale=8), annotation_clip=True)


def draw(ax, line, where=(0.5,)):
    ax.plot(line[:, 0], line[:, 1], color="C0", lw=0.7)
    for x in where:
        k = max(1, min(len(line) - 2, int(x * len(line))))
        if abs(line[k, 0]) < 4.1 and abs(line[k, 1]) < 2.5:
            arrow(ax, line, x)


def fig_bar():
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.5))
    for ax, title in [(axs[0], r"$\mathbf{B}/\mu_0$"), (axs[1], r"$\mathbf{H}$")]:
        ax.add_patch(plt.Rectangle((-HL, -R), 2 * HL, 2 * R, color="0.85", zorder=0))
        ax.set_title(title, fontsize=10)
        ax.set_aspect("equal")
        ax.set_xlim(-4.2, 4.2)
        ax.set_ylim(-2.6, 2.6)
        ax.set_xticks([])
        ax.set_yticks([])
        for x, lab in [(-HL + 0.3, "S"), (HL - 0.3, "N")]:
            ax.text(x, 0.3, lab, fontsize=9, ha="center", va="center", zorder=5,
                    bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))
    # B：磁石の中央の断面から出して、輪を追う（外へ出る線は両向きに追う）
    axs[0].plot([-4.2, 4.2], [0, 0], color="C0", lw=0.7)
    arrow(axs[0], np.column_stack([np.linspace(-4.2, 4.2, 50), np.zeros(50)]), 0.55)
    for r0 in (0.25, 0.5, 0.72, 0.9):
        for s in (1, -1):
            line = trace(0.0, s * r0, False, closed=True)
            draw(axs[0], line, (0.06, 0.5))
            if np.hypot(*(line[-1] - line[0])) > 0.1:
                draw(axs[0], trace(0.0, s * r0, False, sign=-1.0)[::-1], (0.5,))
    # H：N極の面（右端）から外と中へ出し、S極の面へは逆向きに追う
    axs[1].plot([2.0, 4.2], [0, 0], color="C0", lw=0.7)
    axs[1].plot([-4.2, -2.0], [0, 0], color="C0", lw=0.7)
    axs[1].plot([-2.0, 2.0], [0, 0], color="C0", lw=0.7)
    for x0, x1 in [(2.6, 3.4), (-3.4, -2.6), (0.6, -0.6)]:
        axs[1].annotate("", xy=(x1, 0), xytext=(x0, 0), arrowprops=dict(arrowstyle="-|>", color="C0", lw=0.7, mutation_scale=8))
    for r0 in (0.3, 0.6, 0.85):
        for s in (1, -1):
            for side in (1e-3, -1e-3):                       # 外側と内側
                draw(axs[1], trace(HL + side, s * r0, True), (0.35,))
            draw(axs[1], trace(-HL - 1e-3, s * r0, True, sign=-1.0)[::-1], (0.65,))
    fig.tight_layout()
    fig.savefig(FIGS / "ch11_bar.pdf")
    plt.close(fig)


def fig_shell(mu=20.0, a=0.7):
    """球の殻（b=1、H0=1）の B の線。psi = f(r) cos(theta) の束の関数 Phi = -pi mu r^2 f'(r) sin^2(theta) の等高線。"""
    Mat = np.array([[a, -a, -a ** -2, 0], [1, -mu, 2 * mu * a ** -3, 0],
                    [0, 1.0, 1.0, -1.0], [0, mu, -2 * mu, 2.0]])
    A, B, C, F = np.linalg.solve(Mat, [0, 0, -1.0, -1.0])
    z = np.linspace(-2.4, 2.4, 961)
    rho = np.linspace(-1.9, 1.9, 761)
    Z, P = np.meshgrid(z, rho)
    r = np.maximum(np.hypot(Z, P), 1e-6)
    flux = np.where(r < a, -A * P ** 2,
                    np.where(r < 1, -mu * (B - 2 * C / r ** 3) * P ** 2, -(-1 - 2 * F / r ** 3) * P ** 2))
    levels = np.arange(0.25, 1.9, 0.25) ** 2
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.add_patch(plt.Circle((0, 0), 1.0, color="0.85", zorder=0))
    ax.add_patch(plt.Circle((0, 0), a, color="white", zorder=0))
    for rr in (a, 1.0):
        ax.add_patch(plt.Circle((0, 0), rr, fill=False, color="0.3", lw=0.7))
    ax.contour(Z, P, flux, levels=levels, colors="C0", linewidths=0.8)
    ax.plot([-2.4, 2.4], [0, 0], color="C0", lw=0.8)
    for y in [0.0] + [s * v for v in (0.5, 1.0, 1.5) for s in (1, -1)]:
        ax.annotate("", xy=(-1.95, y), xytext=(-2.15, y), arrowprops=dict(arrowstyle="-|>", color="C0", lw=0.8))
    box = dict(boxstyle="square,pad=0.15", fc="white", ec="none")
    ax.annotate("内側の場は弱い", xy=(0.15, -0.12), xytext=(1.0, -2.2), fontsize=9, annotation_clip=False,
                arrowprops=dict(arrowstyle="->", lw=0.7))
    ax.annotate("", xy=(a * np.cos(2.2), a * np.sin(2.2)), xytext=(0, 0), arrowprops=dict(arrowstyle="->", lw=0.7))
    ax.annotate("", xy=(np.cos(0.95), np.sin(0.95)), xytext=(0, 0), arrowprops=dict(arrowstyle="->", lw=0.7))
    ax.text(-0.33, 0.28, r"$a$", fontsize=10, bbox=box)
    ax.text(0.3, 0.55, r"$b$", fontsize=10, bbox=box)
    ax.text(-2.3, 1.72, r"$H_0$", fontsize=10, bbox=box)
    ax.set_aspect("equal")
    ax.set_xlim(-2.4, 2.4)
    ax.set_ylim(-1.9, 1.9)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIGS / "ch11_shell.pdf")
    plt.close(fig)


def fig_loop(Ms=1.0e6, Hc=100.0, h=100.0):
    H = np.linspace(-600, 600, 401)
    fig, ax = plt.subplots(figsize=(4.4, 2.7))
    up, dn = loop_B(H, Hc, Ms, h, True), loop_B(H, Hc, Ms, h, False)
    ax.plot(H, up, "C0")
    ax.plot(H, dn, "C3")
    for i, j, c, y in [(225, 235, "C0", up), (175, 165, "C3", dn)]:
        ax.annotate("", xy=(H[j], y[j]), xytext=(H[i], y[i]), arrowprops=dict(arrowstyle="->", color=c, lw=1.6))
    Br = float(loop_B(0.0, Hc, Ms, h, False))
    ax.plot([0, 0, Hc, -Hc], [Br, -Br, 0, 0], "ko", ms=3)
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
    fig_shell()
    fig_loop()
    fig_eps()
    print("figs written")
