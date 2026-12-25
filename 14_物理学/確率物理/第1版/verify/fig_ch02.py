"""第2章の図 figs/fig02_layer.pdf：同じ乱数の列で、低減衰の解と過減衰の解を比べる。

無次元: 速さ theta = kappa/gamma = 1、長さ sqrt(k_B T/kappa) = 1、eps = m kappa/gamma^2 = 0.01
（速度緩和時間 tau_p = 0.01）。初速は 1.0e2（eps の初期層を見せるための大きな値）。
刻み dt = 1e-4 で、位置と速度の線形方程式をオイラー・丸山法で解く（説明用の計算）。シード 20261225。
"""
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(20261225)
eps, v0, dt, T = 0.01, 100.0, 1e-4, 3.0
n = int(round(T / dt))
dW = rng.standard_normal(n) * np.sqrt(dt)
x = np.empty(n + 1)
v = np.empty(n + 1)
y = np.empty(n + 1)
x[0] = y[0] = 0.0
v[0] = v0
for i in range(n):
    x[i + 1] = x[i] + v[i] * dt
    v[i + 1] = v[i] + (-v[i] * dt - x[i] * dt + np.sqrt(2) * dW[i]) / eps
    y[i + 1] = y[i] - y[i] * dt + np.sqrt(2) * dW[i]
t = np.arange(n + 1) * dt

plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.3))
axes[0].plot(t, x, lw=0.9, color="#1F4E79", label="$X_t$")
axes[0].plot(t, y, lw=0.7, color="#B35C00", label="$Y_t$")
axes[0].set_xlabel(r"$t/(\gamma/\kappa)$")
axes[0].set_ylabel(r"$X_t,\ Y_t\;/\sqrt{k_BT/\kappa}$")
axes[0].legend(frameon=False, fontsize=7)
axes[1].plot(t, v, lw=0.4, color="#1F4E79")
axes[1].set_xlabel(r"$t/(\gamma/\kappa)$")
axes[1].set_ylabel(r"$V_t\;/\;(\kappa/\gamma)\sqrt{k_BT/\kappa}$")
fig.tight_layout()
out = pathlib.Path(__file__).resolve().parents[1] / "figs" / "fig02_layer.pdf"
fig.savefig(out)
print("max |X-Y| after t=0.1:", float(np.max(np.abs(x - y)[t > 0.1])))
print("X-Y at t=0.05:", float((x - y)[int(0.05 / dt)]), "eps*v0 =", eps * v0)
print("velocity sd (t>0.1):", float(np.std(v[t > 0.1])), "theory", 1 / np.sqrt(eps))
