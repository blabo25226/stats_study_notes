"""第3章の図1：2母数の尤度の細長い谷と、谷の上の曲線。"""
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch03_valley.pdf"
A0, k0, sig = 10.0, 0.5, 0.05
t = np.arange(1, 9) / 10
f = lambda A, k, s: A * (1 - np.exp(-k * s))
y = f(A0, k0, t)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.0, 3.4))
A = np.linspace(4, 30, 500)
k = np.linspace(0.12, 1.4, 500)
AA, KK = np.meshgrid(A, k)
d = sum((yi - f(AA, KK, ti)) ** 2 for ti, yi in zip(t, y)) / sig**2
a1.contour(AA, KK, d, levels=[1, 6, 25, 100, 400], colors="#1f4e79", linewidths=1)
a1.plot(A, A0 * k0 / A, "--", color="0.4", lw=1)
a1.plot(A0, k0, "ko", ms=4)
# 谷の上の3点
pts = []
for Ai, col, ls in [(7.0, "#c0504d", "--"), (10.0, "#1f4e79", "-"), (20.0, "#d98c1f", "-.")]:
    kk = np.linspace(0.05, 3, 20000)
    res = ((y[None, :] - f(Ai, kk[:, None], t[None, :])) ** 2).sum(1)
    ki = kk[np.argmin(res)]
    pts.append((Ai, ki, col, ls))
    a1.plot(Ai, ki, "s", color=col, ms=5)
a1.set_xlabel("$A$")
a1.set_ylabel("$k$")
s = np.linspace(0, 6, 300)
a2.axvspan(0.1, 0.8, color="0.85")
for Ai, ki, col, ls in pts:
    a2.plot(s, f(Ai, ki, s), color=col, ls=ls, label=f"$A={Ai:g},\\ k={ki:.2f}$")
a2.set_xlabel("$t$")
a2.set_ylabel("$m(t)$")
a2.legend(fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(out, metadata={"CreationDate": None})
for Ai, ki, *_ in pts:
    print(Ai, round(float(ki), 3), "d=", round(float(((y - f(Ai, ki, t)) ** 2).sum() / sig**2), 2))
