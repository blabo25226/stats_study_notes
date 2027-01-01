"""第12章の図（ch12_dwell.pdf、ch12_ep.pdf）。sim_ch12.py を先に実行する。"""
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

from sim_ch12 import TS, g_theory

HERE = pathlib.Path(__file__).resolve().parent
FIGS = HERE.parent / "figs"
res = json.loads((HERE / "sim_ch12_result.json").read_text(encoding="utf-8"))

for name in ("Yu Gothic", "MS Gothic", "Meiryo"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams.update({"font.size": 10, "mathtext.fontset": "cm", "pdf.fonttype": 42, "axes.unicode_minus": False})

t = np.linspace(0, 0.12, 400)
fig, ax = plt.subplots(figsize=(6.0, 3.0))
for eps, col in ((1.0, "#1F4E79"), (0.1, "#B35C00"), (0.01, "#2E6B30")):
    ax.semilogy(1000 * t, g_theory(eps, t), color=col, label=rf"$\varepsilon={eps:g}$")
ax.semilogy(1000 * t, np.exp(-t * 200 / 6), "k--", lw=1, label=r"$e^{-k_{\mathrm{eff}}t}$")
run = res["runs"][0]["dwell"]["1.0"]
ax.semilogy(1000 * TS, run["G"], "o", color="#1F4E79", ms=5, label=r"模擬実験 $\varepsilon=1$")
ax.set_xlabel(r"$t$ (ms)")
ax.set_ylabel(r"$P(\tau>t)$")
ax.set_xlim(0, 120)
ax.set_ylim(0.01, 1.05)
ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
fig.savefig(FIGS / "ch12_dwell.pdf", bbox_inches="tight")
plt.close(fig)

x = np.linspace(1, 6, 200)
true = (x - 1) * np.log(x)
fig, ax = plt.subplots(figsize=(5.0, 2.7))
ax.plot(x, true, color="#1F4E79", label="本当の値（4状態）")
ax.plot(x, 0.75 * true, "--", color="#B35C00", label="3組の見かけの値")
ax.plot(x, 0 * x, ":", color="#A12A2A", lw=2, label="2組の見かけの値")
ax.set_xlabel(r"$p/q$")
ax.set_ylabel(r"生成率$/k_B$ ($\mathrm{s^{-1}}$)")
ax.set_xlim(1, 6)
ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
fig.savefig(FIGS / "ch12_ep.pdf", bbox_inches="tight")
plt.close(fig)
print("ok")
