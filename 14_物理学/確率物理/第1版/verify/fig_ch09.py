"""第9章の図（figs/fig09_*.pdf）。値は説明用の値。

T=300 K、摩擦係数 9.42e-9 kg/s（半径 0.5 um の球、粘性率 1.0e-3 Pa s）、
罠のばね定数 1.0e-6 N/m（1 pN/um）。
"""
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = pathlib.Path(__file__).resolve().parent.parent / "figs"
plt.rcParams.update({"font.family": "Yu Gothic", "font.size": 9, "pdf.fonttype": 42,
                     "axes.unicode_minus": False})
kT, g, kap = 4.14e-21, 9.42e-9, 1.0e-6
tau = g / kap
sd = np.sqrt(kT / kap)

# 1本の軌道
v, tf, h = 10e-6, 0.1, 1e-4
K = int(round(tf / h))
rng = np.random.default_rng(9)
e = np.exp(-h / tau)
t = h * np.arange(K + 1)
lam = v * t
x = np.empty(K + 1)
x[0] = sd * rng.standard_normal()
W = np.zeros(K + 1)
for k in range(K):
    W[k + 1] = W[k] + 0.5 * kap * ((x[k] - lam[k + 1]) ** 2 - (x[k] - lam[k]) ** 2)
    x[k + 1] = lam[k + 1] + (x[k] - lam[k + 1]) * e + sd * np.sqrt(1 - e * e) * rng.standard_normal()
U = 0.5 * kap * (x - lam) ** 2
Q = U - U[0] - W
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.5))
ax[0].plot(t * 1e3, lam * 1e9, "k--", lw=1.2, label="罠の中心 $\\lambda$")
ax[0].plot(t * 1e3, x * 1e9, color="C1", lw=0.8, label="粒の位置 $X$")
ax[0].set_xlabel("時間 (ms)"); ax[0].set_ylabel("位置 (nm)"); ax[0].legend(frameon=False)
ax[1].plot(t * 1e3, W / kT, color="C3", lw=1.2, label="仕事（積算）")
ax[1].plot(t * 1e3, Q / kT, color="C0", lw=1.0, label="熱（積算）")
ax[1].plot(t * 1e3, U / kT, color="0.5", lw=0.8, label="ばねのエネルギー $U$")
ax[1].set_xlabel("時間 (ms)"); ax[1].set_ylabel("エネルギー ($k_BT$)"); ax[1].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "fig09_traj.pdf"); plt.close(fig)
print(f"one run: W={W[-1]/kT:.1f} Q={Q[-1]/kT:.1f} U={U[-1]/kT:.1f} kT")

# 仕事の分布（順と逆）
mu = g * (3e-6) ** 2 * (0.1 - tau * (1 - np.exp(-0.1 / tau))) / kT
w = np.linspace(-6, 9, 600)
pdf = lambda a, m: np.exp(-(a - m) ** 2 / (4 * m)) / np.sqrt(4 * np.pi * m)
fig, ax = plt.subplots(figsize=(5.2, 2.4))
ax.plot(w, pdf(w, mu), color="C3", label="順の操作の仕事 $P_F(\\mathcal{W})$")
ax.plot(w, pdf(-w, mu), color="C0", ls="--", label="逆の操作 $P_R(-\\mathcal{W})$")
ax.axvline(0, color="0.6", lw=0.8)
ax.fill_between(w[w < 0], pdf(w[w < 0], mu), color="C3", alpha=0.25)
ax.set_xlabel("$\\mathcal{W}/(k_BT)$"); ax.set_ylabel("密度"); ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "fig09_work.pdf"); plt.close(fig)
print(f"mu={mu:.3f} kT")

# 最小の散逸の操作
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.4))
for a, T in zip(ax, (1.0, 5.0)):
    s = np.linspace(0, T, 50)
    a.plot(np.concatenate([[0, 0], s, [T, T]]),
           np.concatenate([[0, 1 / (T + 2)], (s + 1) / (T + 2), [(T + 1) / (T + 2), 1]]),
           color="C3", label="最小の仕事の操作")
    a.plot([0, T], [0, 1], "k--", lw=1, label="一定の速さ")
    mm = s / (T + 2)
    a.plot(s, mm, color="C1", lw=1, label="最適な操作での平均の位置")
    a.set_title(f"$t_f={int(T)}\\,\\tau_\\kappa$")
    a.set_xlabel("時間 $t/\\tau_\\kappa$")
ax[0].set_ylabel("位置 $/\\ell$")
ax[0].legend(frameon=False, fontsize=7.5)
fig.tight_layout(); fig.savefig(OUT / "fig09_opt.pdf"); plt.close(fig)
