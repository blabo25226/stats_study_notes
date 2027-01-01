"""図 ch03_traj.pdf: 占有の割合が同じ2つの輪の、正味の跳びの数（シード固定の道1本ずつ）。"""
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

T = 20.0
fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.5))
occ = {}
for (a, b, label, color, ls) in [(2.5, 0.5, "回る系 (a=2.5, b=0.5)", "#A12A2A", "-"),
                                 (1.5, 1.5, "行き来する系 (a=b=1.5)", "#1F4E79", "--")]:
    rng = np.random.default_rng(3)
    t = np.cumsum(rng.exponential(1 / (a + b), 200))
    step = np.where(rng.random(200) < a / (a + b), 1, -1)
    keep = t <= T
    tt = np.concatenate([[0], t[keep], [T]])
    n = np.concatenate([[0], np.cumsum(step[keep])])
    ax[1].step(tt, np.append(n, n[-1]), where="post", color=color, ls=ls, label=label)
    state = n % 3
    dur = np.diff(tt)
    occ[label] = [dur[state == k].sum() / T for k in range(3)]
ax[1].set_xlabel("時刻 (s)")
ax[1].set_ylabel("右回り − 左回りの跳びの数")
ax[1].legend(frameon=False, fontsize=8)
x = np.arange(3)
for i, (label, color) in enumerate(zip(occ, ["#A12A2A", "#1F4E79"])):
    ax[0].bar(x + (i - 0.5) * 0.35, occ[label], 0.33, color=color, hatch="" if i == 0 else "//", edgecolor="white")
ax[0].axhline(1 / 3, color="gray", lw=0.8)
ax[0].set_xticks(x, ["状態1", "状態2", "状態3"])
ax[0].set_ylabel("いた時間の割合")
fig.tight_layout()
out = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch03_traj.pdf"
fig.savefig(out)
print(out.name, {k: [round(float(v), 3) for v in o] for k, o in occ.items()})
