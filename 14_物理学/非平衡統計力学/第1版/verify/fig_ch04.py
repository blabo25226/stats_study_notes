"""図 ch04_oneway.pdf: 逆向きの反応の率 eta を小さくしたときのエントロピー生成率（k=10, delta=1）。"""
import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

for name in ("Yu Gothic", "MS Gothic", "Meiryo"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9})

k, d = 10.0, 1.0
eta = np.logspace(-8, 0, 200)
ep = (k * d - eta**2) / (d + eta) * np.log(k * d / eta**2)
fig, ax = plt.subplots(figsize=(4.6, 2.6))
ax.semilogx(eta, ep, color="#A12A2A", label="2本の反応を区別する")
ax.axhline(0, color="#1F4E79", ls="--", label="分子の数だけを見る")
ax.set_xlabel(r"逆向きの反応の率 $\eta$ (1/s)")
ax.set_ylabel(r"生成率 $\dot\Sigma/k_B$ (1/s)")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
out = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch04_oneway.pdf"
fig.savefig(out)
print(out.name, round(float(ep[0]), 1))
