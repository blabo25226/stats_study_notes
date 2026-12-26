"""第7章の図（figs/fig07_*.pdf）。値は乱数を使わない計算（ratchet_ch07.py）。"""
import os
import pathlib
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ratchet_ch07 import deff_corrector, flash_mean_step, m_twice, periodic_force  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent.parent / "figs"
plt.rcParams.update({"font.family": "Yu Gothic", "font.size": 9, "pdf.fonttype": 42,
                     "axes.unicode_minus": False})

# 傾いた周期ポテンシャル U = 2 cos x（k_BT=1、障壁 4 k_BT）、F_c = 2
r = np.linspace(0.02, 3.0, 90)
res = [deff_corrector(lambda x: 2 * np.cos(x), lambda x: -2 * np.sin(x), 2 * q, 1.0) for q in r]
v = np.array([a for a, _ in res])
De = np.array([b for _, b in res])
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.5))
ax[0].plot(r, v / (2 * r), label=r"$k_{\rm B}T>0$（障壁$4k_{\rm B}T$）")
r0 = np.linspace(1, 3, 300)
ax[0].plot(np.concatenate([[0, 1], r0]), np.concatenate([[0, 0], np.sqrt(1 - 1 / r0**2)]), "--",
           label=r"$T=0$")
ax[0].set_xlabel(r"力 $F/F_{\rm c}$")
ax[0].set_ylabel(r"$v_s/(F/\gamma)$")
ax[0].legend(frameon=False, fontsize=8)
ax[1].plot(r, De)
ax[1].axhline(1, color="gray", lw=0.8, ls=":")
ax[1].set_xlabel(r"力 $F/F_{\rm c}$")
ax[1].set_ylabel(r"$D_{\rm eff}/D$")
fig.tight_layout()
fig.savefig(OUT / "fig07_tilt.pdf")
plt.close(fig)

# 点滅型：alpha=0.2、L=2 µm、r_0=0.5 µm の球、点いている時間 0.3 s
L, D, ton = 2.0, 0.4395, 0.3
tau = np.linspace(0.02, 2.0, 60)
s = np.sqrt(2 * D * tau) / L
fig, ax = plt.subplots(figsize=(4.2, 2.5))
ax.plot(tau, [flash_mean_step(0.2, q) * L / (t + ton) for q, t in zip(s, tau)], "--",
        label=r"深い谷の極限（$\beta U_0\to\infty$）")
ax.plot(tau, [m_twice(0.2, q, 20.0) * L / (t + ton) for q, t in zip(s, tau)], label=r"$\beta U_0=20$")
ax.set_xlabel(r"消している時間 $\tau_{\rm off}$（s）")
ax.set_ylabel(r"平均の速さ（µm/s）")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "fig07_flash.pdf")
plt.close(fig)

# 2つの周波数の力（無次元、U = 2 cos x、振幅 2）
ph = np.linspace(0, 2 * np.pi, 41)
J = [periodic_force(2.0, 1.0, 2.0, 2.0, p, 1.0, K=16, M=20) for p in ph]
J1 = [periodic_force(2.0, 1.0, 2.0, 0.0, p, 1.0, K=16, M=20) for p in ph]
fig, ax = plt.subplots(figsize=(4.2, 2.3))
ax.plot(ph / np.pi, J, label=r"$A_2=2$")
ax.plot(ph / np.pi, J1, "--", label=r"$A_2=0$")
ax.set_xlabel(r"位相 $\varphi/\pi$")
ax.set_ylabel(r"1周期平均の速度")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "fig07_mix.pdf")
plt.close(fig)
print("ok")
