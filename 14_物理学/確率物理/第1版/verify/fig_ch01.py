"""第1章の図：過減衰の模型で計算した粒の軌道（説明用の計算。実験の記録ではない）。

2次元、D = 0.44 um^2/s（水中の半径0.5 um の球の目安）、60 s。
刻み0.01 s の歩みを作り、同じ軌道を 2 s ごと・0.1 s ごとに記録した様子を並べる。
シードは 20261225。出力は ../figs/fig01_track.pdf。
"""
import pathlib

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = "Yu Gothic"
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt
import numpy as np

D, T, dt, seed = 0.44, 60.0, 0.01, 20261225
n = int(round(T / dt))
rng = np.random.default_rng(seed)
x = np.vstack([np.zeros(2), np.cumsum(rng.normal(0.0, np.sqrt(2 * D * dt), (n, 2)), axis=0)])

fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.1), sharex=True, sharey=True)
for ax, step, label in [(axes[0], 200, "2 sごとに記録"), (axes[1], 10, "0.1 sごとに記録")]:
    p = x[::step]
    ax.plot(p[:, 0], p[:, 1], "-", lw=0.8, color="#1F4E79")
    ax.plot(*x[0], "o", color="#B35C00", ms=5)
    ax.plot(*x[-1], "s", color="#A12A2A", ms=5)
    length = np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1))
    ax.set_title(rf"{label}：道のり {length:.0f} $\mu$m", fontsize=9)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$x\ [\mu\mathrm{m}]$")
    print(step, "path length", round(float(length), 1))
axes[0].set_ylabel(r"$y\ [\mu\mathrm{m}]$")
fig.tight_layout()
out = pathlib.Path(__file__).resolve().parent.parent / "figs" / "fig01_track.pdf"
fig.savefig(out, metadata={"CreationDate": None})
print("end point", x[-1].round(2), "distance", round(float(np.linalg.norm(x[-1])), 2))
