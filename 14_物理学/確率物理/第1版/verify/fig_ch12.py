"""PH7 第12章の図を ../figs/ に PDF で出力する。曲線はすべて式か乱数なしの格子の計算。"""
import pathlib
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

plt.rcParams.update({"font.family": "Yu Gothic", "font.size": 9, "pdf.fonttype": 42,
                     "mathtext.fontset": "cm", "axes.unicode_minus": False})
OUT = pathlib.Path(__file__).resolve().parent.parent / "figs"

# 図1: 位相平面の等確率の楕円（2次形式 = 1）と安定な範囲
fig, axs = plt.subplots(1, 2, figsize=(6.2, 2.8))
t = np.linspace(0, 2 * np.pi, 300)
circ = np.c_[np.cos(t), np.sin(t)].T
h, g = 0.5, 2.0
den = (1 - h / g) * (1 - g * h / 2 + h * h / 4)
d = 1 / den
eul = np.array([[d * (1 - g * h / 2 + h * h / 2), -h * d / 2], [-h * d / 2, d]])
for C, lab, st, col in ((np.eye(2), "正確な値", "-", "k"), (np.diag([1, 1 - h * h / 4]), "BAOAB", "--", "C0"),
                        (eul, "オイラー型", "-.", "C3")):
    e = np.linalg.cholesky(C) @ circ
    axs[0].plot(e[0], e[1], st, color=col, label=lab, lw=1.2)
axs[0].set_aspect("equal", adjustable="box")
axs[0].set_xlim(-2.2, 2.2)
axs[0].set_ylim(-2.0, 3.0)
axs[0].set_xlabel(r"位置 $x$（$\sqrt{k_BT/\kappa}$）")
axs[0].set_ylabel(r"速度 $v$（$\sqrt{k_BT/m}$）")
axs[0].set_title(r"定常の広がり（$h\omega_0=0.5$、$\gamma h/m=1$）", fontsize=8.5)
axs[0].legend(fontsize=6, loc="upper center", ncol=2, columnspacing=0.6, handlelength=1.4)
gh = np.linspace(0.001, 6, 600)
lo = np.sqrt(np.maximum(0, 2 * gh - 4))
hi = np.sqrt(gh)
m = hi > lo
axs[1].fill_between(gh[m], lo[m], hi[m], color="C3", alpha=0.35, label="オイラー型が安定")
axs[1].axhline(2, color="C0", ls="--", label=r"BAOAB はこの線の下で安定")
axs[1].set_xlim(0, 6)
axs[1].set_ylim(0, 2.8)
axs[1].set_xlabel(r"$\gamma h/m$")
axs[1].set_ylabel(r"$h\omega_0$")
axs[1].legend(fontsize=7, loc="upper left")
fig.tight_layout()
fig.savefig(OUT / "fig12_phase.pdf")


# 図2: 平均到達時刻の偏り
def gl(a, b, n, panels):
    x, w = np.polynomial.legendre.leggauss(n)
    e = np.linspace(a, b, panels + 1)
    return (np.concatenate([(e1 - e0) / 2 * x + (e1 + e0) / 2 for e0, e1 in zip(e[:-1], e[1:])]),
            np.concatenate([(e1 - e0) / 2 * w for e0, e1 in zip(e[:-1], e[1:])]))


def mfpt(h, bridge):
    X, W = gl(-2.2, 0.0, 12, 90)
    f = lambda x: x - h * 16 * x * (x * x - 1)
    K = norm.pdf(X[None, :], f(X)[:, None], np.sqrt(2 * h)) * W[None, :]
    if bridge:
        K = K * (1 - np.exp(-np.outer(-X, -X) / h))
    tau = np.linalg.solve(np.eye(len(X)) - K, np.full(len(X), h))
    k0 = norm.pdf(X, f(-1.0), np.sqrt(2 * h)) * W
    if bridge:
        k0 = k0 * (1 - np.exp(X / h))
    v = h + k0 @ tau
    return v - h / 2 if bridge else v


tau_c = 8.486436
hs = np.array([0.01, 0.005, 0.0025, 0.00125])
g_ = np.array([mfpt(h_, False) - tau_c for h_ in hs])
b_ = np.array([mfpt(h_, True) - tau_c for h_ in hs])
fig, ax = plt.subplots(figsize=(3.6, 2.6))
ax.loglog(hs, g_, "o-", color="C3", label="格子点だけ（正のずれ）")
ax.loglog(hs, -b_, "s-", color="C0", label="橋の補正（負のずれ）")
ax.loglog(hs, g_[-1] * np.sqrt(hs / hs[-1]), ":", color="0.4", label=r"傾き $1/2$")
ax.loglog(hs, -b_[-1] * (hs / hs[-1]), "--", color="0.4", label=r"傾き $1$")
ax.set_xlabel(r"刻み $h$")
ax.set_xticks(hs, ["0.01", "0.005", "0.0025", "0.00125"])
ax.minorticks_off()
ax.set_ylabel(r"平均到達時刻のずれの大きさ（$a^2/D$）")
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "fig12_mfpt.pdf")

# 図3: 順と逆の仕事の分布
EW = 9 * (0.5 + np.exp(-1.5))
s = np.sqrt(2 * EW)
w = np.linspace(-17, 17, 500)
fig, ax = plt.subplots(figsize=(4.6, 2.4))
ax.plot(w, norm.pdf(w, EW, s), color="C3", label=r"順の仕事 $P_F(w)$")
ax.plot(w, norm.pdf(w, -EW, s), "--", color="C0", label=r"逆の仕事の符号を変えた $P_R(-w)$")
ax.axvline(0, color="0.4", lw=0.8)
ax.annotate(r"交点 $w=\Delta F=0$", (0, norm.pdf(0, EW, s)), (-15.5, 0.085), fontsize=8,
            arrowprops={"arrowstyle": "->", "lw": 0.7})
ax.set_xlabel(r"仕事 $w$（$k_BT$）")
ax.set_ylabel("密度")
ax.set_ylim(0, 0.15)
ax.legend(fontsize=7, loc="upper center", ncol=2)
fig.tight_layout()
fig.savefig(OUT / "fig12_work.pdf")
print("saved", g_, b_)
