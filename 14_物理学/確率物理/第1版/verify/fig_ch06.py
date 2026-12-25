"""第6章の図。

figs/fig06_traj.pdf     二重井戸の中の粒の軌道（オイラー・丸山法、シード 20261226、説明用の値）。
                        直径 1 µm の球を水に入れた値 (gamma = 9.42e-9 kg/s, D = 4.40e-13 m^2/s)、
                        U = dU ((x/d)^2-1)^2, d = 200 nm, dU = 4 kT。
figs/fig06_tau.pdf      平均初到達時刻 tau(x) の厳密な式（U = x^4/4 - x^2/2, beta dU = 5）。
figs/fig06_turnover.pdf 低減衰の緩和の速さと摩擦。点は固有値の数値計算の値（check_ch06.py で
                        大きい摩擦の分を再計算。zeta = 0.005, 0.002 は細かい格子で別に求めた値）。
"""
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
plt.rcParams.update({"font.family": ["Yu Gothic", "MS Gothic"], "pdf.fonttype": 42,
                     "font.size": 9, "axes.unicode_minus": False})

# ---------- 軌道 ----------
rng = np.random.default_rng(20261226)
D, d, bdU = 4.40e-13, 200e-9, 4.0
t_unit = d * d / D                      # s
T_total = 20.0 / t_unit                  # 無次元の時間
h = 2e-3
n = int(T_total / h)
xi = rng.standard_normal(n) * np.sqrt(2 * h)
q = np.empty(n)
x = -1.0
for k in range(n):
    x += -4 * bdU * x * (x * x - 1) * h + xi[k]
    q[k] = x
t = np.arange(1, n + 1) * h * t_unit
fig, ax = plt.subplots(figsize=(6.3, 2.3))
ax.plot(t[::10], q[::10] * d * 1e9, lw=0.3, color="#1F4E79")
for y in (-200, 200):
    ax.axhline(y, ls="--", lw=0.6, color="#555555")
ax.axhline(0, ls=":", lw=0.6, color="#A12A2A")
ax.set_xlabel("時刻 $t$（s）")
ax.set_ylabel("位置 $x$（nm）")
ax.set_xlim(0, 20)
fig.tight_layout()
fig.savefig(FIGS / "fig06_traj.pdf")
# 井戸の間の移動の回数（x = ±d の外側まで行った向きの切り替わり）
state, jumps = -1, 0
for v in q:
    if state < 0 and v > 1:
        state, jumps = 1, jumps + 1
    elif state > 0 and v < -1:
        state, jumps = -1, jumps + 1
print("transitions in 20 s:", jumps)

# ---------- tau(x) ----------
kT = 0.05
y = np.linspace(-2.5, 1.0, 350001)
hh = y[1] - y[0]
U = y**4 / 4 - y**2 / 2 + 0.25
f = np.exp(-U / kT)
m = np.concatenate([[0], np.cumsum((f[1:] + f[:-1]) / 2)]) * hh
g = np.exp(U / kT) * m
G = np.concatenate([[0], np.cumsum((g[1:] + g[:-1]) / 2)]) * hh
tau = (G[-1] - G) / kT
tau0 = np.where(y <= 0, (np.interp(0.0, y, G) - G) / kT, np.nan)
fig, axs = plt.subplots(2, 1, figsize=(5.6, 3.6), sharex=True, height_ratios=[1, 1.6])
sel = y >= -1.7
axs[0].plot(y[sel], (U - 0.25)[sel], color="#555555")
axs[0].set_ylabel("$U(x)$")
axs[1].plot(y[sel], tau[sel], color="#1F4E79", label="吸収点 $b=1$")
axs[1].plot(y[sel], tau0[sel], color="#A12A2A", ls="--", label="吸収点を頂上 $b=0$ に置く")
axs[1].axhline(2 * np.pi / np.sqrt(2) * np.exp(5), color="#2E6B30", ls=":", label="クラマースの式 $1/k$")
axs[1].set_ylabel("平均初到達時刻 $\\tau(x)$")
axs[1].set_xlabel("出発点 $x$")
axs[1].set_ylim(-30, 1500)
axs[1].legend(fontsize=7.5, loc="upper right")
fig.tight_layout()
fig.savefig(FIGS / "fig06_tau.pdf")

# ---------- 摩擦と緩和の速さ ----------
zs = np.array([20, 10, 5, 2, 1, 0.5, 0.2, 0.1, 0.05, 0.02, 0.005, 0.002])
lam = np.array([1.38523e-4, 2.75372e-4, 5.38066e-4, 1.17896e-3, 1.78535e-3, 2.21681e-3,
                2.06574e-3, 1.49195e-3, 9.33946e-4, 4.47254e-4, 1.292e-4, 5.55e-5])
z = np.logspace(-3, np.log10(30), 300)
wa, wb = np.sqrt(2), 1.0
e = np.exp(-5)
ihd = wa / (2 * np.pi) * (np.sqrt(z * z / 4 + wb**2) - z / 2) / wb * e
fig, ax = plt.subplots(figsize=(5.6, 3.2))
ax.loglog(zs, lam / 2, "ko", ms=4, label="固有値の数値計算 $\\lambda_1/2$")
ax.loglog(z, ihd, color="#1F4E79", label="中〜強摩擦の式")
ax.loglog(z, np.full_like(z, wa / (2 * np.pi) * e), ls="--", color="#555555", label="遷移状態理論")
sel = z < 0.2
ax.loglog(z[sel], z[sel] / (2 * 33.8236), color="#A12A2A", ls="-.", label="エネルギー拡散の値 $k_{\\rm esc}/2$")
sel = z > 0.6
ax.loglog(z[sel], wa * wb / (2 * np.pi * z[sel]) * e, color="#2E6B30", ls=":", label="過減衰の式")
ax.set_ylim(1.5e-5, 4e-3)
ax.set_xlabel("摩擦の速さ $\\zeta=\\gamma/m$")
ax.set_ylabel("遷移率 $k$（無次元の時間）")
ax.legend(fontsize=7.5, loc="lower center")
fig.tight_layout()
fig.savefig(FIGS / "fig06_turnover.pdf")
print("figures written")
