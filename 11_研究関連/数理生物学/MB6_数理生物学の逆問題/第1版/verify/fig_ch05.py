"""第5章の図：線形ノイズ近似と厳密な分布。"""
import math
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rcParams
from scipy.sparse import diags
from scipy.sparse.linalg import expm_multiply
from scipy.stats import norm, poisson

rcParams["font.family"] = "MS Gothic"
rcParams["pdf.fonttype"] = 42
rcParams["axes.unicode_minus"] = False

out = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch05_lna.pdf"
fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.0))
n = np.arange(5)
ax[0].bar(n, poisson.pmf(n, 0.3), width=0.5, color="#9bb7d4", label="厳密（ポアソン）")
x = np.linspace(-2, 4, 400)
ax[0].plot(x, norm.pdf(x, 0.3, math.sqrt(0.3)), color="#b35c00", label="LNA（正規）")
ax[0].axvspan(-2, -0.5, color="#b35c00", alpha=0.12)
ax[0].set_xlabel("分子の数")
ax[0].legend(frameon=False, fontsize=8)

Om, t = 100, 8.0
K = 350
m = np.arange(K + 1)
xx = m / Om
up = Om * (0.1 + 2 * xx ** 2 / (1 + xx ** 2))
up[-1] = 0
dn = m.astype(float)
A = diags([up[:-1], -(up + dn), dn[1:]], [-1, 0, 1], format="csc")
p0 = np.zeros(K + 1)
p0[Om // 2] = 1
p = expm_multiply(A * t, p0)
sd = math.sqrt((math.exp(0.56 * t) - 1) / 0.56 / Om)
ax[1].plot(xx, p * Om, color="#1f4e79", label="厳密")
z = np.linspace(-1.5, 3, 500)
ax[1].plot(z, norm.pdf(z, 0.5, sd), color="#b35c00", label="LNA")
ax[1].axvspan(-1.5, 0, color="#b35c00", alpha=0.12)
ax[1].set_xlim(-1.5, 3)
ax[1].set_xlabel(r"$X/\Omega$")
ax[1].set_ylabel("密度")
ax[1].legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(out)
print("wrote", out.name, p[(xx >= 0) & (xx <= .3)].sum(), p[(xx >= .3) & (xx <= .7)].sum(), p[(xx >= 1.1) & (xx <= 1.8)].sum(), p.sum())
