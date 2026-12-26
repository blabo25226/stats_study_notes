"""第15章の図15.1（figs/ch15_negative.pdf）と図15.5（figs/ch15_order.pdf）を作る。

本文の数値（中心差分の最小値 -0.185、V4 の L1 誤差）を同じ計算で確かめてから描く。
格子・時間の刻み・初期値は check_ch15.py と同じにしてある。
"""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import expm

HERE = pathlib.Path(__file__).resolve().parent
FIGS = HERE.parent / "figs"
sys.path.insert(0, str(HERE))
from fv_ch15 import march, operator  # noqa: E402

# ---------- 図15.1 中心差分の負の値（15.1節） ----------
Phi_c = lambda x: (x**4 / 4 - x**2 / 2) / 0.1
one = lambda x: 1.0
fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.7), sharey=True)
for ax, sch, title in zip(axes, ("central", "sg"), ("central difference", "exponential fitting")):
    x, h, Q, out, k = operator(Phi_c, one, -3.05, 3.05, 61, sch)
    P = np.zeros(61)
    P[45] = 1 / h                      # x = 1.5 のセル
    P = march(Q, P, 4e-6, 1350, 0.0)   # 陽解法で t = 0.0054
    assert abs(x[45] - 1.5) < 1e-12
    if sch == "central":
        assert abs(P.min() + 0.185) < 1e-3, P.min()
    else:
        assert P.min() >= 0
    ax.bar(x, P, width=0.085, color=np.where(P < -1e-6, "#9e2a2b", "#1f4e79"))
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xlim(0.5, 2.5)
    ax.set_title(f"{title}  (min {max(P.min(), 0.0) if sch == 'sg' else P.min():.3f})", fontsize=10)
    ax.set_xlabel("x")
axes[0].set_ylabel("P")
fig.tight_layout()
fig.savefig(FIGS / "ch15_negative.pdf")

# ---------- 図15.5 収束の次数（V4、OU過程、時刻 0.5 → 1.5） ----------
Phi_ou = lambda x: x**2
half = lambda x: 0.5
ou = lambda t, x: np.exp(-(x - np.exp(-t)) ** 2 / (1 - np.exp(-2 * t))) / np.sqrt(np.pi * (1 - np.exp(-2 * t)))
Ns = np.array([60, 120, 240, 480])
space = {}
for sch in ("sg", "central"):
    space[sch] = []
    for N in Ns:
        x, h, Q, out, k = operator(Phi_ou, half, -6, 6, int(N), sch)
        P = march(Q, ou(0.5, x), 2.5e-4, 4000, 0.5)
        space[sch].append(h * np.abs(P - ou(1.5, x)).sum())
assert np.allclose(space["sg"], [3.66e-3, 9.10e-4, 2.27e-4, 5.68e-5], rtol=5e-3), space["sg"]

x, h, Q, out, k = operator(Phi_ou, half, -6, 6, 240, "sg")
P0 = ou(0.5, x)
ref = expm(Q.toarray()) @ P0
dts = 1 / np.array([10, 20, 40, 80])
tim = {th: [h * np.abs(march(Q, P0, dt, round(1 / dt), th) - ref).sum() for dt in dts]
       for th in (1.0, 0.5)}

hs = 12 / Ns
fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 2.8))
a.loglog(hs, space["sg"], "o-", label="exp. fitting")
a.loglog(hs, space["central"], "s-", label="central")
a.loglog(hs, space["sg"][0] * (hs / hs[0]) ** 2, "k:", label="slope 2")
a.set_title("space error", fontsize=10)
a.set_xlabel("h")
b.loglog(dts, tim[1.0], "o-", label="implicit")
b.loglog(dts, tim[0.5], "s-", label="Crank-Nicolson")
b.loglog(dts, tim[1.0][0] * (dts / dts[0]), "k:", label="slope 1")
b.loglog(dts, tim[0.5][0] * (dts / dts[0]) ** 2, "k--", label="slope 2")
b.set_title("time error (same h)", fontsize=10)
b.set_xlabel("dt")
for ax, ticks in ((a, hs), (b, dts)):
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(numticks=8))
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIGS / "ch15_order.pdf")
print("wrote ch15_negative.pdf, ch15_order.pdf")
