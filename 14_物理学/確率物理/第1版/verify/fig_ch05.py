"""第5章の図（figs/fig05_*.pdf）。値は説明用の値（乱数で作った記録で、実験の記録ではない）。

T=300 K、摩擦係数 9.42e-9 kg/s、罠のばね定数 1.0e-6 N/m。
"""
import pathlib

import matplotlib
import numpy as np
from scipy import signal

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ring_ch05 import Ring

OUT = pathlib.Path(__file__).resolve().parent.parent / "figs"
plt.rcParams.update({"font.family": "Yu Gothic", "font.size": 9, "pdf.fonttype": 42,
                     "axes.unicode_minus": False})
kT, g, kap = 4.14e-21, 9.42e-9, 1.0e-6
th, D, s2 = kap / g, kT / g, kT / kap
fc = th / (2 * np.pi)


def record(fs, n, seed):
    rng = np.random.default_rng(seed)
    a = np.exp(-th / fs)
    e = rng.standard_normal(n) * np.sqrt(s2 * (1 - a * a))
    e[0] = rng.standard_normal() * np.sqrt(s2)
    return signal.lfilter([1.0], [1.0, -a], e)


def periodogram(x, fs, seg):
    X = np.fft.rfft(x.reshape(-1, seg), axis=1)
    f = np.fft.rfftfreq(seg, 1 / fs)
    return f[1:-1], (2 / (fs * seg) * np.abs(X) ** 2).mean(0)[1:-1]


def S(f):
    return D / (np.pi**2 * (fc**2 + f**2))


fs = 20000
x = record(fs, 200 * fs, 5)
fig, ax = plt.subplots(1, 2, figsize=(6.2, 2.4))
t = np.arange(int(0.5 * fs)) / fs
ax[0].plot(t, x[: len(t)] * 1e9, lw=0.5, color="0.2")
ax[0].set_xlabel("時間 (s)")
ax[0].set_ylabel("位置 x (nm)")
ax[0].set_title("(a) 粒の位置の記録")
f, P = periodogram(x, fs, fs)
idx = np.unique(np.round(np.logspace(0, np.log10(len(f)), 150)).astype(int)) - 1
ax[1].loglog(f[idx], P[idx] * 1e18, ".", ms=3, color="C0", label="記録から")
ff = np.logspace(0, 4, 200)
ax[1].loglog(ff, S(ff) * 1e18, "k", lw=1, label="理論")
ax[1].axvline(fc, ls="--", color="C3", lw=1)
ax[1].text(fc * 1.15, 3e-4, "$f_c$ = 17 Hz", color="C3")
ax[1].set_xlabel("周波数 f (Hz)")
ax[1].set_ylabel("$S_x$ (nm$^2$/Hz)")
ax[1].set_title("(b) 周波数ごとの強さ")
ax[1].legend(frameon=False, loc="upper right")
fig.tight_layout()
fig.savefig(OUT / "fig05_record.pdf")
plt.close(fig)

# 折り返し
fs, dt = 200, 1 / 200
a = np.exp(-th * dt)
x = record(fs, 400 * fs, 6)
f, P = periodogram(x, fs, fs)
ff = np.linspace(1, 100, 300)
SD = 2 * dt * s2 * (1 - a * a) / (1 - 2 * a * np.cos(2 * np.pi * ff * dt) + a * a)
fig, ax = plt.subplots(figsize=(4.4, 2.6))
ax.semilogy(f, P * 1e18, ".", ms=3, color="C0", label="200 Hz で記録した周期図の平均")
ax.semilogy(ff, SD * 1e18, "k", lw=1, label="折り返しを入れた式 $S_\\Delta$")
ax.semilogy(ff, S(ff) * 1e18, "--", color="C3", lw=1, label="連続時間の式 $S_x$")
ax.set_xlabel("周波数 f (Hz)")
ax.set_ylabel("$S$ (nm$^2$/Hz)")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "fig05_alias.pdf")
plt.close(fig)

# 環の上の非平衡の定常状態
r = Ring(1.5, 2.0)
w = np.linspace(0.02, 8, 300)
CR = np.array([r.spectra(v) for v in w])
fig, ax = plt.subplots(figsize=(4.4, 2.6))
ax.plot(w, CR[:, 0], "k", lw=1.2, label="揺れ $\\tilde C(\\omega)$")
ax.plot(w, CR[:, 1], "--", color="C3", lw=1.2, label="応答 $2k_BT\\,\\mathrm{Re}\\,\\tilde R(\\omega)$")
ax.fill_between(w, CR[:, 0], CR[:, 1], color="0.85")
ax.set_xlabel("角周波数 $\\omega$（無次元）")
ax.set_ylabel("速度のスペクトル（無次元）")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "fig05_ness.pdf")
plt.close(fig)
print("ok")
