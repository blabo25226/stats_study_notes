"""第6章の図 figs/ch06_fields.pdf：太い導線の B_φ(s) と、2つの円形コイルの軸上の場。"""
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"


def wire(x):
    """B_φ(s) を μ0 I/(2πa) で割った値（x = s/a）。"""
    return np.where(x <= 1, x, 1 / np.maximum(x, 1e-12))


def pair(z, d):
    """半径1のコイル2つ（z = ±d/2、同じ向き）の軸上の場。単位は μ0 N I / a。"""
    f = lambda w: 0.5 * (1 + w * w) ** -1.5
    return f(z - d / 2) + f(z + d / 2)


with matplotlib.rc_context({"font.family": "Yu Gothic", "pdf.fonttype": 42,
                            "axes.unicode_minus": False, "font.size": 9}):
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.5))
    x = np.linspace(0, 4, 401)
    a.plot(x, wire(x), color="#1F4E79")
    a.axvline(1, color="#999999", lw=0.8, ls=":")
    a.set_xlabel("s / a")
    a.set_ylabel(r"$B$ / ($\mu_0 I/2\pi a$)")
    z = np.linspace(-1.2, 1.2, 241)
    for d, col, ls in ((0.5, "#A12A2A", "--"), (1.0, "#1F4E79", "-"), (1.5, "#2E6B30", "-.")):
        b.plot(z, pair(z, d), ls, color=col, label=f"d = {d} a")
    b.set_xlabel("z / a")
    b.set_ylabel(r"$B$ / ($\mu_0 NI/a$)")
    b.legend(frameon=False, fontsize=7.5, loc="lower center")
    fig.tight_layout()
    fig.savefig(FIGS / "ch06_fields.pdf")
print("saved")
