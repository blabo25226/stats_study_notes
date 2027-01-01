"""第13章の図：figs/ch13_pattern.pdf（角度分布）、ch13_nearfar.pdf（近い所と遠い所の場）。

角度分布は放射場の |E| が sinθ に比例することから描く。
近い所・遠い所は、理想の電気双極子 p=p0 cos(ω t) の赤道上の |E| を、
1/r^3・1/r^2・1/r の3項をすべて入れて計算する。単位は c=1、λ=1、p0=1、4πε0=1。
描く点の数は N_TH=361、N_R=400。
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
N_R = 400
LAM = 1.0
OMEGA = 2.0 * np.pi
P0 = 1.0


def e_eq_amp(r):
    """赤道 θ=π/2、時刻を動かしたときの |E| の振幅（複素表示の絶対値）。"""
    k = 2.0 * np.pi / LAM
    # E_θ = (p0 sinθ /(4πε0)) e^{ikr} (1/r^3 - ik/r^2 - k^2/r) で 4πε0=1、sinθ=1
    return np.abs(P0 * np.exp(1j * k * r) * (1.0 / r ** 3 - 1j * k / r ** 2 - k ** 2 / r))


def main():
    FIGS.mkdir(exist_ok=True)
    th = np.linspace(0.0, np.pi, N_TH)
    fig = plt.figure(figsize=(3.4, 3.2))
    ax = fig.add_subplot(111, projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.plot(th, np.sin(th) ** 2, color="#1F4E79")
    ax.plot(-th, np.sin(th) ** 2, color="#1F4E79")
    ax.set_title(r"角度分布 $\propto\sin^2\theta$", fontsize=10, pad=18)
    ax.set_rticks([])
    ax.set_xticklabels([])
    # 中央の双極子と z 軸
    ax.annotate("", xy=(0.0, 0.28), xytext=(np.pi, 0.28),
                arrowprops=dict(arrowstyle="-|>", color="#A12A2A", lw=2))
    ax.text(0.0, 1.08, "z", ha="center", va="bottom")
    ax.text(np.pi / 5, 0.28, "p", color="#A12A2A")
    fig.tight_layout()
    fig.savefig(FIGS / "ch13_pattern.pdf")
    plt.close()

    r = np.logspace(-1.3, 1.3, N_R) * LAM
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    ax.loglog(r / LAM, e_eq_amp(r), color="#1F4E79", label=r"$|E|$（3項）")
    ax.loglog(r / LAM, P0 / r ** 3, "--", color="#A12A2A", label=r"$1/r^3$")
    ax.loglog(r / LAM, P0 * (2.0 * np.pi / LAM) ** 2 / r, ":", color="#2E6B30", label=r"$k^2/r$")
    ax.axvline(1.0 / (2.0 * np.pi), color="gray", lw=0.8)
    ax.set_xlabel(r"$r/\lambda$")
    ax.set_ylabel(r"$|E|$（説明用の単位）")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "ch13_nearfar.pdf")
    plt.close()
    print("wrote", FIGS / "ch13_pattern.pdf", FIGS / "ch13_nearfar.pdf")
    print("N_TH", N_TH, "N_R", N_R)


if __name__ == "__main__":
    main()
