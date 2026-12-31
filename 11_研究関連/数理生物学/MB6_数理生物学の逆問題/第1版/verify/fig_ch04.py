"""第4章の図：振動数の残差平方和（観測数で割った値）。"""
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch04_rss.pdf"
w0 = 1.2
w = np.linspace(1e-4, np.pi - 1e-4, 4000)
fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.0), sharey=True)
for ax, n in zip(axes, (10, 60)):
    i = np.arange(1, n + 1)
    v = ((np.cos(w0 * i) - np.cos(np.outer(w, i))) ** 2).sum(1) / n
    ax.plot(w, v, color="#1f4e79", lw=1)
    ax.axvline(w0, color="#b35c00", ls=":", lw=1.2)
    ax.set_title(f"$n={n}$")
    ax.set_xlabel(r"$\omega$")
axes[0].set_ylabel(r"$\mathrm{RSS}(\omega)/n$")
fig.tight_layout()
fig.savefig(out, metadata={"CreationDate": None})

# 図2：出生死滅過程の1本の道と、隣どうしの残差（シード固定）
rng = np.random.default_rng(20260404)
k, dl, mbar = 5.0, 0.5, 10.0
T = 40.0
ts, ns = [0.0], [int(rng.poisson(mbar))]
t = 0.0
while True:
    rate = k + dl * ns[-1]
    t += rng.exponential(1 / rate)
    if t > T:
        break
    ns.append(ns[-1] + (1 if rng.random() < k / rate else -1))
    ts.append(t)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.0, 3.0), gridspec_kw={"width_ratios": [2.2, 1]})
a1.step(ts + [T], ns + [ns[-1]], where="post", color="#1f4e79", lw=0.9)
a1.axhline(mbar, color="#b35c00", ls="--", lw=1.2)
a1.set_xlabel("$t$")
a1.set_ylabel("$N_t$")
g = np.arange(0.0, 40.0 + 1e-9, 0.5)
v = np.array(ns)[np.searchsorted(ts, g, side="right") - 1] - mbar
a2.plot(v[:-1], v[1:], ".", color="#1f4e79", ms=5)
a2.set_xlabel("$r_i$")
a2.set_ylabel("$r_{i+1}$")
a2.set_aspect("equal", adjustable="datalim")
fig.tight_layout()
fig.savefig(out.with_name("ch04_bd.pdf"), metadata={"CreationDate": None})
print("corr", round(float(np.corrcoef(v[:-1], v[1:])[0, 1]), 3))
