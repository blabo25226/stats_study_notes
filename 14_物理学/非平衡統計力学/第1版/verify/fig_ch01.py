"""図 ch01_kac.pdf を作る。環の模型（N=2000、印の確率0.05、すべて白）の m(t) を3つの配置で描く。"""
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

N, mu, seeds = 2000, 0.05, (101, 202, 303)
OUT = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch01_kac.pdf"


def run(seed, tmax):
    rng = np.random.default_rng(seed)
    eps = np.where(rng.random(N) < mu, -1, 1)
    eta = np.ones(N, dtype=np.int64)
    m = np.empty(tmax + 1)
    for t in range(tmax + 1):
        m[t] = eta.mean()
        eta = np.roll(eps * eta, 1)  # eta_i(t+1) = eps_{i-1} eta_{i-1}(t)
    return m


plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.4))
styles = ["-", "--", ":"]
colors = ["#1F4E79", "#B35C00", "#A12A2A"]
for seed, ls, c in zip(seeds, styles, colors):
    m = run(seed, 2 * N)
    assert abs(m[2 * N] - 1) < 1e-12
    ax[0].plot(np.arange(41), m[:41], ls, color=c, lw=1.2)
    ax[1].plot(np.arange(2 * N + 1), m, lw=0.7, color=c, ls=ls)
t = np.arange(41)
ax[0].plot(t, (1 - 2 * mu) ** t, color="black", lw=1.0, dashes=(5, 3))
ax[0].set_xlabel("$t$ (steps)")
ax[0].set_ylabel("$m(t)$")
ax[1].set_xlabel("$t$ (steps)")
ax[1].set_ylim(-1.05, 1.05)
fig.tight_layout()
OUT.parent.mkdir(exist_ok=True)
fig.savefig(OUT, metadata={"CreationDate": None})
print("saved", OUT.name)
