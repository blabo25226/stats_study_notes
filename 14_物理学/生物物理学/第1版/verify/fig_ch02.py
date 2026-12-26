"""図 ch02_profiles.pdf を作る（定常の濃度の式と、時間依存の吸収の速さの式を描く）。

使い方: python fig_ch02.py
"""
import pathlib
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({"font.size": 9, "mathtext.fontset": "cm"})
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4))
r = np.linspace(1, 6, 300)
for Da, ls in ((0.1, ":"), (1, "-."), (10, "--"), (np.inf, "-")):
    f = 1 if np.isinf(Da) else Da / (1 + Da)
    ax[0].plot(r, 1 - f / r, ls, color="k", label=r"$\mathrm{Da}=\infty$" if np.isinf(Da) else rf"$\mathrm{{Da}}={Da:g}$")
ax[0].set_xlabel(r"$r/r_0$"); ax[0].set_ylabel(r"$c(r)/c_\infty$"); ax[0].set_ylim(0, 1.02); ax[0].legend(frameon=False, fontsize=8)
t = np.logspace(-2, 3, 300)
ax[1].semilogx(t, 1 + 1 / np.sqrt(np.pi * t), color="k")
ax[1].axhline(1, color="gray", ls="--", lw=0.8)
ax[1].set_xlabel(r"$Dt/r_0^2$"); ax[1].set_ylabel(r"$J(t)/J_\infty$")
fig.tight_layout()
out = pathlib.Path(__file__).resolve().parents[1] / "figs" / "ch02_profiles.pdf"
fig.savefig(out, metadata={"CreationDate": None})
