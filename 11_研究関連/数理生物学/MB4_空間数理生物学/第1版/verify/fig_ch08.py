"""第8章の図を figs/ に作る（模型の計算。実データではない）。

前線の図は sim_ch08.py の出力 ch08_sim_summary.json を読む。
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np

from sim_ch08 import hsum

HERE = Path(__file__).resolve().parent
FIGS = HERE.parent / "figs"
matplotlib.rcParams.update({"font.family": ["Yu Gothic", "MS Gothic"], "pdf.fonttype": 42,
                            "font.size": 9, "axes.unicode_minus": False, "mathtext.fontset": "cm"})


def save(fig, name):
    fig.savefig(FIGS / name, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


# 図1：平均時間と箱の数
fig, ax = plt.subplots(figsize=(5.6, 2.6))
Ms = [2, 4, 8, 16, 32, 64]
for d, ls, mk in ((1, "-", "o"), (2, "--", "s"), (3, "-.", "^")):
    ax.plot(Ms, [1 + hsum(d, M) for M in Ms], ls=ls, marker=mk, ms=4, color="k", label=f"$d={d}$")
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xticks(Ms, [str(M) for M in Ms])
ax.set_yticks([1, 2, 4, 8], ["1", "2", "4", "8"])
ax.minorticks_off()
ax.set_xlabel("1辺の箱の数 $M=L/h$（右ほど箱が細かい）")
ax.set_ylabel("平均時間 $T_h/(L^d/k)$")
ax.legend(frameon=False, loc="upper left")
save(fig, "ch08_meet.pdf")

# 図3：波数ごとのゆらぎ
J = np.array([[0.8, 1.0], [-1.8, -1.0]])
Bl = np.array([[2.0, -0.9], [-0.9, 1.8]])


def s11(k, dv):
    A = J - k**2 * np.diag([1.0, dv])
    B = Bl + 2 * k**2 * np.diag([1.0, dv * 0.9])
    tr, det = np.trace(A), np.linalg.det(A)
    adj = np.array([[A[1, 1], -A[0, 1]], [-A[1, 0], A[0, 0]]])
    return (det * B + adj @ B @ adj.T)[0, 0] / (2 * -tr * det)


fig, ax = plt.subplots(figsize=(5.6, 2.5))
ks = np.linspace(0, 1.6, 400)
for dv, ls in ((4, ":"), (7, "--"), (8, "-")):
    ax.plot(ks, [s11(k, dv) for k in ks], ls=ls, color="k", label=f"$D_v={dv}$")
ax.axhline(1.0, color="0.6", lw=0.8)
ax.text(0.0, 1.08, "ポアソンの値 1", ha="left", va="bottom", fontsize=8, color="0.35")
ax.set_yscale("log")
ax.set_ylim(0.7, 500)
ax.set_xlabel("波数 $k$")
ax.set_ylabel("$S_{uu}(k)/u^*$")
ax.legend(frameon=False, loc="upper right", ncol=3)
save(fig, "ch08_spectrum.pdf")

# 図4：前線の速さ
res = json.loads((HERE / "ch08_sim_summary.json").read_text(encoding="utf-8"))
Ns = [x["N"] for x in res["iii"]]
fig, ax = plt.subplots(figsize=(5.6, 2.4))
ax.errorbar(Ns, [x["speed"] for x in res["iii"]], yerr=[4 * x["se"] for x in res["iii"]],
            fmt="o", color="k", ms=4, capsize=3, label="数値実験（棒は標準誤差の4倍）")
xx = np.logspace(2, 5, 100)
ax.plot(xx, 1 - np.pi**2 / (2 * np.log(xx) ** 2), "--", color="k", label="切り捨ての近似式 $c_N$")
ax.axhline(1.0, color="k", lw=0.8)
ax.text(100, 1.008, "決定論の速さ $2\\sqrt{rD}=1$", fontsize=8)
ax.set_ylim(0.74, 1.04)
ax.set_xscale("log")
ax.set_xlabel("箱あたりの飽和の個数 $N$")
ax.set_ylabel("前線の速さ")
ax.legend(frameon=False, loc="lower right")
save(fig, "ch08_front.pdf")
print("ok")
