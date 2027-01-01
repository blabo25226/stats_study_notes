"""第11章の図。ch11_kernel.pdf: 有限の熱浴の記憶核と連続の極限。ch11_corr.pdf: 速度の相関（厳密とマルコフ近似）。
sim_ch11.py を先に実行して sim_ch11_result.json を作っておく。"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

from sim_ch11 import exact_corr

HERE = pathlib.Path(__file__).resolve().parent
FIGS = HERE.parent / "figs"
for name in ("Yu Gothic", "MS Gothic", "Meiryo"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.unicode_minus": False})

# 記憶核：gamma = tau_c = 1, 振動子 N = 80, omega_j = (j - 1/2) * 0.25
dw = 0.25
w = (np.arange(1, 81) - 0.5) * dw
g = 2 / np.pi * dw / (1 + w**2)
t = np.linspace(0, 55, 2201)
gam_n = (g[None, :] * np.cos(np.outer(t, w))).sum(axis=1)
fig, ax = plt.subplots(figsize=(6.4, 2.3))
ax.plot(t, gam_n, color="#1F4E79", lw=1.0, label="振動子80個の和")
ax.plot(t, np.exp(-t), color="#B35C00", lw=1.2, ls="--", label=r"連続の極限 $e^{-t/\tau_c}$")
ax.axhline(0, color="0.6", lw=0.5)
for s in (1, 2):
    ax.axvline(s * 2 * np.pi / dw, color="0.6", lw=0.6, ls=":")
ax.set_ylim(-1.15, 1.15)
ax.set_xlabel(r"時間 $t/\tau_c$")
ax.set_ylabel(r"$\Gamma(t)\,\tau_c/\gamma$")
ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, frameon=False)
fig.tight_layout()
fig.savefig(FIGS / "ch11_kernel.pdf")

# 速度の相関
res = json.loads((HERE / "sim_ch11_result.json").read_text(encoding="utf-8"))
runs = [r for r in res["runs"] if r["theta"] == 1.0 and r["dt"] == 0.05]
sim = np.mean([[c[0] for c in r["C"]] for r in runs], axis=0)
s = np.linspace(0, 20, 801)
l, om = -0.25, np.sqrt(1 - 0.0625)
markov = np.exp(l * s) * (np.cos(om * s) + l / om * np.sin(om * s))
fig, axes = plt.subplots(2, 1, figsize=(6.4, 3.7), sharex=True)
for ax, tau in zip(axes, (0.1, 2.0)):
    c, _ = exact_corr(s, tau=tau)
    ax.plot(s, c, color="#1F4E79", lw=1.3, label="記憶あり（厳密）")
    ax.plot(s, markov, color="#B35C00", lw=1.2, ls="--", label="マルコフ近似")
    if tau == 2.0:
        ax.plot(res["lags"], sim, "o", color="black", ms=3.2, label="数値実験")
    ax.axhline(0, color="0.6", lw=0.5)
    ax.set_ylim(-1.1, 1.1)
    ax.set_title(rf"$\omega_0\tau_c={tau:g}$", fontsize=9)
    ax.set_ylabel(r"$C(t)/C(0)$")
axes[1].set_xlabel(r"時間 $\omega_0 t$")
h, lab = axes[1].get_legend_handles_labels()
fig.legend(h, lab, loc="upper center", ncol=3, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(FIGS / "ch11_corr.pdf")
print("saved")
