"""第5章の図 ch05_work.pdf。左: 順の仕事の分布と、逆の仕事の符号を変えた分布。右: 推定量の偏りと標本数。"""
import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

from sim_ch05 import EM, K, T, eps, theory

OUT = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch05_work.pdf"
for name in ("Yu Gothic", "MS Gothic", "Meiryo"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.unicode_minus": False})


def works(rng, m, p1_0, e_of_t):
    counts = rng.poisson(K * T, size=m)
    nmax = counts.max()
    times = rng.uniform(0, T, size=(m, nmax))
    times[np.arange(nmax)[None, :] >= counts[:, None]] = T
    times.sort(axis=1)
    x = rng.random(m) < p1_0
    w = np.zeros(m)
    last = np.full(m, e_of_t(0.0))
    for j in range(nmax):
        e = e_of_t(times[:, j])
        w += x * (e - last)
        last = e
        x = np.where(j < counts, rng.random(m) < 1 / (1 + np.exp(e)), x)
    w += x * (e_of_t(T) - last)
    return w


rng = np.random.default_rng(52)
m = 400_000
wf = works(rng, m, 0.5, eps)
wr = works(rng, m, 1 / (1 + np.exp(EM)), lambda s: eps(T - s))
dF = -np.log((1 + np.exp(-EM)) / 2)

fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.6))
bins = np.linspace(-6.125, 6.125, 50)
ax[0].hist(wf, bins=bins, density=True, histtype="step", label="順 $P_F(W)$", color="#1F4E79")
ax[0].hist(-wr, bins=bins, density=True, histtype="step", label="逆 $P_R(-W)$", color="#B35C00", linestyle="--")
ax[0].axvline(dF, color="gray", lw=0.8)
ax[0].text(dF + 0.2, 1.2, "$\\Delta F$", color="gray")
ax[0].set_yscale("log")
ax[0].set_xlabel("$W/(k_BT)$")
ax[0].set_ylabel("密度")
ax[0].legend(frameon=False, fontsize=8, loc="lower left")

ns = np.array([1, 3, 10, 30, 100, 300, 1000])
y = np.exp(-works(rng, 3_000_000, 0.5, eps))
bias = np.array([(-np.log(y[: (y.size // n) * n].reshape(-1, n).mean(axis=1)) - dF).mean() for n in ns])
m1, m2, _ = theory()
c = (m2 / m1**2 - 1) / 2
ax[1].loglog(ns, bias, "o", color="#1F4E79", label="乱数の実験")
nn = np.array([100, 1000])
ax[1].loglog(nn, c / nn, color="#A12A2A", label="漸近式 $c/n$")
ax[1].set_xlabel("1組の本数 $n$")
ax[1].set_ylabel("偏り（$k_BT$）")
ax[1].legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(OUT)
for n, b in zip(ns, bias):
    print(n, round(float(b), 4))
for v in (0.0, 6.0):
    a, b = np.mean(np.abs(wf - v) < 1e-9), np.mean(np.abs(-wr - v) < 1e-9)
    print("atom", v, a, b, a / b, np.exp(v - dF))
