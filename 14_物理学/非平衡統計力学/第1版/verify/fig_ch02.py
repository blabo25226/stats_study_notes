"""図 ch02_channel.pdf（計算で作った単一チャネルの記録と滞在時間）と ch02_fp.pdf を作る。"""
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gamma, poisson

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
FIGS.mkdir(exist_ok=True)
AL, BE = 100.0, 400.0
plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "font.family": "BIZ UDGothic",
                     "axes.unicode_minus": False})

rng = np.random.default_rng(202)
n = 2000
closed = rng.exponential(1 / AL, n)
opened = rng.exponential(1 / BE, n)
times = np.cumsum(np.column_stack([closed, opened]).ravel())  # 偶数番目で開き、奇数番目で閉じる
t = np.arange(0, 0.2, 5e-5)
state = np.searchsorted(times, t, side="right") % 2
current = 2.0 * state + rng.normal(0, 0.22, t.size)

fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.4), gridspec_kw={"width_ratios": [1.7, 1]})
ax[0].plot(t * 1000, current, lw=0.4, color="#1F4E79")
ax[0].set_xlabel("$t$ (ms)")
ax[0].set_ylabel("電流 (pA)")
for data, rate, mark, c in ((opened, BE, "o", "#B35C00"), (closed, AL, "s", "#1F4E79")):
    xs = np.linspace(0, 4.5 / rate, 10)
    ax[1].semilogy(xs * 1000, [np.mean(data > x) for x in xs], mark, ms=3, color=c)
    xx = np.linspace(0, 45, 200)
    ax[1].semilogy(xx, np.exp(-rate * xx / 1000), lw=0.9, color=c)
ax[1].set_xlim(0, 47)
ax[1].set_ylim(5e-3, 1.2)
ax[1].set_xlabel("$t$ (ms)")
ax[1].set_ylabel("$t$ より長い割合")
fig.tight_layout()
fig.savefig(FIGS / "ch02_channel.pdf")

nbar = 20
ns = np.arange(0, 66)
x = np.linspace(-6, 66, 600)
fig, ax = plt.subplots(figsize=(4.2, 2.5))
ax.semilogy(ns, poisson.pmf(ns, nbar), "o", ms=2.5, color="black", label="ポアソン分布")
ax.semilogy(x, gamma.pdf(x + nbar, 4 * nbar, scale=0.5), color="#A12A2A", lw=1.1, label="拡散近似")
ax.axvline(0, color="gray", lw=0.6, ls=":")
ax.set_ylim(1e-13, 0.3)
ax.set_xlabel("$n$")
ax.set_ylabel("確率（密度）")
ax.legend(frameon=False, loc="lower center")
fig.tight_layout()
fig.savefig(FIGS / "ch02_fp.pdf")
print("ok")
