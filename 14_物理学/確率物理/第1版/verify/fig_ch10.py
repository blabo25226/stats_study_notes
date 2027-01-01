"""PH7 第10章の図を ../figs/ に PDF で出力する。"""
import pathlib
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

plt.rcParams.update({"font.family": "Yu Gothic", "font.size": 9, "pdf.fonttype": 42,
                     "mathtext.fontset": "cm", "axes.unicode_minus": False})
OUT = pathlib.Path(__file__).resolve().parent.parent / "figs"
L2 = np.log(2)


def h(p):
    return -p * np.log(p) - (1 - p) * np.log(1 - p)


fig, ax0 = plt.subplots(figsize=(3.8, 2.5))
v = np.linspace(0.5, 0.995, 400)
for eps, ls in ((0.0, "-"), (0.1, "--"), (0.25, ":")):
    W = (1 - eps) * np.log(2 * v) + (eps * np.log(2 * (1 - v)) if eps > 0 else 0)
    ax0.plot(v, W, ls, color="C0", label=rf"$\varepsilon={eps}$")
    vm = 1 - eps if eps > 0 else 0.995
    top = L2 - h(eps) if eps > 0 else np.log(2 * vm)
    ax0.plot([vm], [top], "o", color="C3", ms=3.5)
ax0.axhline(L2, color="0.6", lw=0.8)
ax0.text(0.52, L2 + 0.03, r"$\log 2$", fontsize=8)
ax0.set_ylim(-0.5, 0.85)
ax0.set_xlabel("仕切りを動かした後の区画の割合 $v$")
ax0.set_ylabel(r"$E\,W_{\rm out}/(k_BT)$")
ax0.legend(frameon=False, fontsize=8, loc="lower left")
fig.tight_layout()
fig.savefig(OUT / "fig10_work.pdf")
plt.close(fig)

fig, ax1 = plt.subplots(figsize=(3.8, 2.5))

Dm = np.log(99)
tfs = np.geomspace(3, 1000, 40)
heat, bound = [], []
for tf in tfs:
    f = lambda t, y: [1 / (1 + np.exp(Dm * t / tf)) - y[0], Dm / tf * y[0]]
    s = solve_ivp(f, (0, tf), [0.5, 0.0], rtol=1e-10, atol=1e-12)
    q, w = s.y[0, -1], s.y[1, -1]
    heat.append(w - q * Dm)
    bound.append(L2 - h(q))
ax1.semilogx(tfs, heat, color="C0", label="熱浴へ出る熱")
ax1.semilogx(tfs, bound, "--", color="C1", label=r"下限 $\log2-h(r_f)$")
ax1.set_xlabel(r"消去にかける時間 $\nu t_f$")
ax1.set_ylabel(r"$E\,q/(k_BT)$")
ax1.set_ylim(0, 1.2)
ax1.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "fig10_heat.pdf")
plt.close(fig)
