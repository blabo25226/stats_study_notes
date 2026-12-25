"""MB1 第5章の数値実験（乱数は使わない）。図 figs/ch05_error.pdf と表 figs/ch05_table.tex を作る。

目的: 全基質と複合体の近似誤差の最大値を、eps = E0/(S0+K_M) の関数として調べ、
      eps の小さい側の傾きを定理 thm:05-uniform の O(eps) と比べる。
母数: k1=1, k_{-1}=k2=0.5 (K_M=1, rho=0.5), S0=1 (sigma=1), E0=2*eps。
誤差: (a) max |z - s_o|      z=(S+C)/S0, s_o は標準準定常状態近似の外部解
      (b) max |z - u|        u = 全準定常状態近似の解 / S0
      (c) max |c - (h(s_o) - exp(-tau))|
解法: 遅い時間 T の固定刻み 4 次ルンゲ・クッタ法。刻み h=min(rho*eps/10, 0.01)、
      区間 [0, max(10, 10*eps)]。最大値は刻みの点の上でとる。
離散化の誤差: 刻みを h/2 にして同じ計算をやり直し、誤差の最大値の差をとる。
合否の基準（最初の実行の前に固定）:
  (1) すべての eps と 3 種の誤差で、刻みを半分にした差が、その誤差の 1% 以下。
  (2) 1e-3 <= eps <= 1e-2 の両対数の最小二乗の傾きが、3 種とも [0.9, 1.1]。
不合格なら非 0 で終わる。
"""
import math
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

K1, KM1, K2, S0 = 1.0, 0.5, 0.5, 1.0
KM = (KM1 + K2) / K1
SIGMA = S0 / KM
RHO = K2 / (KM1 + K2)
EPS = [1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]


def run(args):
    eps, div = args
    E0 = eps * (S0 + KM)
    h = min(RHO * eps / 10, 0.01) / div
    Tend = max(10.0, 10 * eps)
    n = int(math.ceil(Tend / h))
    h = Tend / n
    a, b_, inv = 1 + SIGMA, 1 - RHO, 1 / RHO

    def f(s, c, so, u):
        ds = -inv * (a * s - c * (SIGMA * s + b_))
        dc = inv * (a * s - c * (SIGMA * s + 1)) / eps
        dso = -a * so / (1 + SIGMA * so)
        Sb = S0 * u
        B = E0 + KM + Sb
        cm = 2 * E0 * Sb / (B + math.sqrt(B * B - 4 * E0 * Sb))
        du = -cm / (eps * S0)
        return ds, dc, dso, du

    y = (1.0, 0.0, 1.0, 1.0)
    ea = eb = 0.0
    ec = abs(0.0 - (1.0 - 1.0))
    for i in range(1, n + 1):
        k1 = f(*y)
        k2 = f(*[v + h / 2 * k for v, k in zip(y, k1)])
        k3 = f(*[v + h / 2 * k for v, k in zip(y, k2)])
        k4 = f(*[v + h * k for v, k in zip(y, k3)])
        y = tuple(v + h / 6 * (p + 2 * q + 2 * r + w) for v, p, q, r, w in zip(y, k1, k2, k3, k4))
        s, c, so, u = y
        z = s + eps * c
        tau = a * i * h / (RHO * eps)
        ea = max(ea, abs(z - so))
        eb = max(eb, abs(z - u))
        ec = max(ec, abs(c - (a * so / (1 + SIGMA * so) - math.exp(-tau))))
    return ea, eb, ec


def main():
    import matplotlib
    import scipy  # 計算には使わない。版の表示だけ
    print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__,
          "matplotlib", matplotlib.__version__)
    base =pathlib.Path(__file__).resolve().parent.parent
    figs = base / "figs"
    figs.mkdir(exist_ok=True)
    jobs = [(e, d) for d in (1, 2) for e in EPS]
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(run, jobs))
    coarse = np.array(res[: len(EPS)])
    fine = np.array(res[len(EPS):])
    rel = np.abs(coarse - fine) / fine
    print("max relative difference (h vs h/2):", rel.max())
    eps = np.array(EPS)
    m = eps <= 1e-2 * (1 + 1e-12)
    slopes = [np.polyfit(np.log(eps[m]), np.log(fine[m, j]), 1)[0] for j in range(3)]
    print("slopes:", [round(float(v), 4) for v in slopes])
    for e, row in zip(EPS, fine):
        print(f"{e:g}  " + "  ".join(f"{v:.4g}" for v in row))
    ok = rel.max() <= 0.01 and all(0.9 <= v <= 1.1 for v in slopes)

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "MS Gothic", "pdf.fonttype": 42, "font.size": 10})
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    for j, (lab, mk, ls) in enumerate([("全基質：標準準定常状態", "o", "-"),
                                       ("全基質：全準定常状態", "s", "--"),
                                       ("複合体：接合した一様近似", "^", ":")]):
        ax.loglog(eps, fine[:, j], marker=mk, ls=ls, ms=4, label=lab)
    ax.loglog(eps[:6], fine[0, 0] * eps[:6] / eps[0] * 3, color="gray", lw=0.8, label="傾き 1（参考）")
    ax.set_xlabel(r"$\varepsilon = E_0/(S_0+K_M)$（無次元）")
    ax.set_ylabel("誤差の最大値（無次元）")
    ax.grid(True, which="major", alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(figs / "ch05_error.pdf")

    def fmt(v):
        ex = int(math.floor(math.log10(v)))
        man = v / 10 ** ex
        if round(man, 2) >= 10:
            man, ex = man / 10, ex + 1
        return rf"${man:.2f}\times10^{{{ex}}}$"

    lines = [r"\begin{center}\begin{minipage}{\linewidth}\centering\small",
             r"\captionof{table}{誤差の最大値（\cref{fig:05-error}と同じ計算）}\label{tab:05-error}",
             r"\begin{tabular}{rlll}", r"\toprule",
             r"$\varepsilon$ & 全基質：標準 & 全基質：全準定常 & 複合体：一様近似 \\", r"\midrule"]
    for e, row in zip(EPS, fine):
        if e in (1e-3, 1e-2, 0.1, 1.0, 10.0):
            lines.append(f"${e:g}$ & " + " & ".join(fmt(v) for v in row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{minipage}\end{center}"]
    (figs / "ch05_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
