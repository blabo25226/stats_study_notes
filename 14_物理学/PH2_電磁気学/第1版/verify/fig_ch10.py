"""第10章の図 ch10_cancel.pdf：時間で大きさの変わる双極子の、z軸上の E_z の内訳。

単位は tau = c = 1、p0 = 1。縦軸は 4 pi eps0 r^3 E_z / p0。
p は 0<=t<=1 で 7次の多項式 p = 35 s^4 - 84 s^5 + 70 s^6 - 20 s^7、t>1 で 1。
全体 y = 2 (p(t-r) + r p'(t-r))、瞬時の部分 -grad phi_C = 2 p(t)、残り -dA_C/dt = y - 2 p(t)。t = 1.5。
"""
import pathlib
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = ["Yu Gothic", "MS Gothic", "sans-serif"]
plt.rcParams["pdf.fonttype"] = 42


def p(t):
    s = np.clip(t, 0, 1)
    return 35 * s**4 - 84 * s**5 + 70 * s**6 - 20 * s**7


def dp(t):
    s = np.clip(t, 0, 1)
    return 140 * s**3 * (1 - s) ** 3


T = 1.5
r = np.linspace(0.02, 3.0, 600)
total = 2 * (p(T - r) + r * dp(T - r))
inst = 2 * p(T) * np.ones_like(r)
rest = total - inst

if __name__ == "__main__":
    fig, ax = plt.subplots(figsize=(6.2, 2.7))
    ax.plot(r, inst, "--", color="C1", label=r"$-\nabla\phi_{\rm C}$（瞬時）")
    ax.plot(r, rest, ":", color="C2", lw=2, label=r"$-\partial_t A_{\rm C}$")
    ax.plot(r, total, color="C0", lw=2, label=r"合計 $E_z$")
    ax.axvline(T, color="gray", ls="--", lw=1)
    ax.axhline(0, color="k", lw=0.5)
    ax.text(T + 0.03, 4.4, r"$r=ct$", fontsize=9)
    ax.set_xlabel(r"$r/(c\tau)$")
    ax.set_ylabel(r"$4\pi\varepsilon_0 r^3E_z/p_0$")
    ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18), frameon=False)
    fig.tight_layout()
    fig.savefig(pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch10_cancel.pdf")
    print("max total", total.max(), "beyond front max", np.abs(total[r > T]).max())
