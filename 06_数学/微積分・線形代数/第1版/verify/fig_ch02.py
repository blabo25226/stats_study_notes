"""M1 第2章の図2.3（ベルンシュタイン多項式の誤差）を figs/ch02_bernstein.pdf に作る。乱数は使わない。

理論（本文の定理と命題。実行の前に書く）:
  f1(x) = sin(pi x) は C^2 級なので、最大誤差は n^{-1} の次数で減る。
  f2(x) = |x - 1/2| はリプシッツ連続（定数1）で、最大誤差は n^{-1/2} の次数で減る。
次数 n = 10, 20, 40, 80, 160, 320 の両対数の傾きを最小二乗で求め、
理論の -1, -1/2 からのずれが 0.2 未満なら合格（設計書 §3.7 の基準）。不合格なら非0で終わる。
最大誤差は [0,1] を2000等分した格子点の上の最大値で測る。
"""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binom

NS = [10, 20, 40, 80, 160, 320]
X = np.linspace(0.0, 1.0, 2001)
FUNCS = {"f1": (lambda t: np.sin(np.pi * t), -1.0), "f2": (lambda t: np.abs(t - 0.5), -0.5)}


def bernstein(f, n, x):
    k = np.arange(n + 1)
    return binom.pmf(k[None, :], n, x[:, None]) @ f(k / n)


err = {name: [np.max(np.abs(bernstein(f, n, X) - f(X))) for n in NS] for name, (f, _) in FUNCS.items()}
ok = True
for name, (_, order) in FUNCS.items():
    slope = np.polyfit(np.log(NS), np.log(err[name]), 1)[0]
    ok &= abs(slope - order) < 0.2
    print(name, "slope", round(float(slope), 3), "theory", order, "errors", [f"{e:.4f}" for e in err[name]])

plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7))
ax = axes[0]
f2 = FUNCS["f2"][0]
ax.plot(X, f2(X), color="black", lw=1.2, label=r"$f_2$")
for n, ls in zip((10, 40, 160), (":", "--", "-.")):
    ax.plot(X, bernstein(f2, n, X), ls=ls, lw=1.2, label=rf"$B_{{{n}}}f_2$")
ax.set_xlabel(r"$x$")
ax.legend(frameon=False, fontsize=8)
ax = axes[1]
ax.loglog(NS, err["f1"], "o-", color="C0", label=r"$f_1(x)=\sin\pi x$")
ax.loglog(NS, err["f2"], "s-", color="C3", label=r"$f_2(x)=|x-1/2|$")
ax.loglog(NS, [err["f1"][-1] * (320 / n) for n in NS], ":", color="C0", label=r"slope $-1$")
ax.loglog(NS, [err["f2"][-1] * (320 / n) ** 0.5 for n in NS], ":", color="C3", label=r"slope $-1/2$")
ax.set_xlabel(r"$n$")
ax.set_ylabel(r"$\max|B_nf-f|$")
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
out = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch02_bernstein.pdf"
fig.savefig(out, metadata={"CreationDate": None})
print("saved", out.name)
sys.exit(0 if ok else 1)
