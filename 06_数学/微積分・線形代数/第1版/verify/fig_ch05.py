"""第5章の図（中点公式の誤差）を作り、誤差の次数を判定する。乱数は使わない。

目的: I = int_0^1 cos(x)/sqrt(x) dx の中点公式の誤差を、x=t^2 の置換の前後で比べる。
理論: 置換前は h^{1/2}、置換後は h^2（本文 5.9 節）。
実行前に決めた合格の基準:
  (1) N=16,64,256,1024,4096 の log-log の傾き（最小二乗）が、-0.5 と -2.0 からそれぞれ 0.2 以内。
  (2) N=4096 で、置換前の誤差/sqrt(h) が [2-sqrt(2), 0.65] に入る。
  (3) すべての N で、置換後の誤差の絶対値が h^2/2 以下。
不合格なら非0で終わる。
"""
import math
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

print("python", sys.version.split()[0], "numpy", np.__version__)

# 級数による参照値
I = sum((-1) ** m / (math.factorial(2 * m) * (2 * m + 0.5)) for m in range(12))
Ns = np.array([16, 64, 256, 1024, 4096])
e1, e2 = [], []
for N in Ns:
    h = 1.0 / N
    m = (np.arange(N) + 0.5) * h
    e1.append(abs(np.sum(np.cos(m) / np.sqrt(m)) * h - I))
    e2.append(abs(np.sum(2 * np.cos(m ** 2)) * h - I))
e1, e2 = np.array(e1), np.array(e2)
s1 = np.polyfit(np.log(Ns), np.log(e1), 1)[0]
s2 = np.polyfit(np.log(Ns), np.log(e2), 1)[0]
r1 = e1[-1] * math.sqrt(Ns[-1])
r2 = e2[-1] * Ns[-1] ** 2
print(f"I={I:.10f} slopes {s1:.3f} {s2:.3f} e1/sqrt(h)={r1:.4f} e2/h^2={r2:.4f}")
print("e1 ratio N=16/N=4096:", e1[0] / e1[-1])
assert abs(s1 + 0.5) <= 0.2 and abs(s2 + 2.0) <= 0.2
assert 2 - math.sqrt(2) <= r1 <= 0.65
assert np.all(e2 <= 0.5 / Ns.astype(float) ** 2)

plt.rcParams.update({"font.size": 10, "font.family": ["Yu Gothic", "Meiryo", "sans-serif"],
                     "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(5.2, 3.2))
ax.loglog(Ns, e1, "o-", color="#A12A2A", label="そのまま")
ax.loglog(Ns, e2, "s-", color="#1F4E79", label="$x=t^2$ と置換")
ax.loglog(Ns, e1[0] * (Ns / Ns[0]) ** -0.5 * 1.6, "--", color="gray", lw=1)
ax.loglog(Ns, e2[0] * (Ns / Ns[0]) ** -2.0 * 1.6, "--", color="gray", lw=1)
ax.set_xlabel("分割数 $N$")
ax.set_ylabel("誤差の絶対値")
ax.legend(frameon=False)
fig.tight_layout()
out = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch05_midpoint.pdf"
fig.savefig(out, metadata={"CreationDate": None})
print("saved", out.name)
