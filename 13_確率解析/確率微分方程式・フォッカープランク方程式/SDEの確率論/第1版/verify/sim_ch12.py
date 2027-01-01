"""第12章の数値実験：二重井戸 dX=(X-X^3)dt+sqrt(eps)dW、X0=-1 から 1 に着くまでの時間。

目的        : log E tau の 1/eps への傾きを、厳密な式・障壁の値 V=1/2 と比べる。
理論値      : T_eps = (2/eps) int_{-1}^{1} e^{2U(y)/eps} int_{-inf}^{y} e^{-2U(z)/eps} dz dy
              （PR6 定理10.7）。主要項 T_K = sqrt(2) pi e^{1/(2 eps)}（PR6 定理10.9、D=eps/2）。
方法        : オイラー・丸山法。到達は格子点で判定する。
シード      : 20261226（SeedSequence.spawn で条件ごと・分割ごとに独立な流れ）
反復数      : eps = 0.25, 0.2, 0.16, 0.125 の各値で 4000 本、刻み h = 0.01 と 0.005
誤差        : 統計誤差は標準誤差 s/sqrt(N)。離散化誤差は h を半分にした差で見る。
              打ち切りはしない（全部の道が着くまで進める）。
合否の基準（実行の前に固定）
  (a) 各 eps で |平均(h=0.005) - T_eps| <= 4*SE + 0.02*T_eps
  (b) log 平均(h=0.005) を 1/eps に回帰した傾きが、log T_eps の同じ回帰の傾きと 4*SE 以内
失敗条件    : (a) か (b) が 1つでも外れたら非0で終わる。
"""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import __version__ as scipy_version
from scipy.integrate import cumulative_trapezoid

SEED = 20261226
EPS = [0.25, 0.2, 0.16, 0.125]
HS = [0.01, 0.005]
N = 4000
CHUNKS = 4
ROOT = Path(__file__).resolve().parent.parent


def simulate(args):
    eps, h, n, ss = args
    rng = np.random.default_rng(ss)
    x = np.full(n, -1.0)
    out = np.empty(n)
    idx = np.arange(n)
    step = 0
    s = np.sqrt(eps * h)
    work = 0
    while x.size:
        step += 1
        work += x.size
        x += (x - x * x * x) * h + s * rng.standard_normal(x.size)
        hit = x >= 1.0
        if hit.any():
            out[idx[hit]] = step * h
            keep = ~hit
            x = x[keep]
            idx = idx[keep]
    return out, work


def exact(eps):
    z = np.linspace(-4.0, 1.0, 500001)
    u = z**4 / 4 - z**2 / 2
    inner = cumulative_trapezoid(np.exp(-2 * u / eps), z, initial=0.0)
    m = z >= -1.0
    return 2 / eps * np.trapz(np.exp(2 * u[m] / eps) * inner[m], z[m])


def main():
    print("Python", sys.version.split()[0], "NumPy", np.__version__, "SciPy", scipy_version)
    seeds = np.random.SeedSequence(SEED).spawn(len(EPS) * len(HS) * CHUNKS)
    jobs, keys, k = [], [], 0
    for eps in EPS:
        for h in HS:
            for _ in range(CHUNKS):
                jobs.append((eps, h, N // CHUNKS, seeds[k]))
                keys.append((eps, h))
                k += 1
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        res = list(ex.map(simulate, jobs))
    wall = time.time() - t0
    work = sum(r[1] for r in res)
    print(f"path-steps={work:.3g} wall={wall:.1f}s")

    stats = {}
    for eps in EPS:
        for h in HS:
            tau = np.concatenate([r[0] for r, key in zip(res, keys) if key == (eps, h)])
            stats[eps, h] = (tau.mean(), tau.std(ddof=1) / np.sqrt(tau.size),
                             float(np.mean(tau > tau.mean())), tau.std(ddof=1) / tau.mean())
    xs = 1 / np.array(EPS)
    T = np.array([exact(e) for e in EPS])
    TK = np.sqrt(2) * np.pi * np.exp(1 / (2 * np.array(EPS)))
    w = (xs - xs.mean()) / np.sum((xs - xs.mean()) ** 2)
    ok = True
    for e, t, tk in zip(EPS, T, TK):
        for h in HS:
            m, se, p, cv = stats[e, h]
            print(f"eps={e} h={h} mean={m:.2f} se={se:.2f} exact={t:.2f} TK={tk:.2f} P(tau>mean)={p:.3f} cv={cv:.3f}")
        m, se, _, _ = stats[e, 0.005]
        ok_a = abs(m - t) <= 4 * se + 0.02 * t
        print(f"  (a) {'pass' if ok_a else 'FAIL'} diff/se={(m - t) / se:.2f}")
        ok &= ok_a
    means = np.array([stats[e, 0.005][0] for e in EPS])
    ses = np.array([stats[e, 0.005][1] for e in EPS])
    slope = float(w @ np.log(means))
    slope_se = float(np.sqrt(np.sum((w * ses / means) ** 2)))
    slope_exact = float(w @ np.log(T))
    ok_b = abs(slope - slope_exact) <= 4 * slope_se
    ok &= ok_b
    print(f"slope sim={slope:.4f} se={slope_se:.4f} exact={slope_exact:.4f} TK=0.5 (b) {'pass' if ok_b else 'FAIL'}")
    print("eps*log(exact):", [round(float(e * np.log(t)), 3) for e, t in zip(EPS, T)])
    print("exact/TK:", [round(float(v), 3) for v in T / TK])

    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"$\varepsilon$ & 平均（$h=0.01$） & 平均（$h=0.005$） & 厳密な$T_\varepsilon$ & 主要項$T_{\mathrm K}$ \\",
             r"\midrule"]
    for e, t, tk in zip(EPS, T, TK):
        m1, s1 = stats[e, 0.01][:2]
        m2, s2 = stats[e, 0.005][:2]
        lines.append(rf"${e}$ & ${m1:.1f}\pm{s1:.1f}$ & ${m2:.1f}\pm{s2:.1f}$ & ${t:.1f}$ & ${tk:.1f}$ \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    (ROOT / "figs" / "ch12_table.tex").write_text("\n".join(lines), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    g = np.linspace(3.6, 8.4, 60)
    ax.plot(g, [np.log(exact(1 / v)) for v in g], "-", color="black", label="exact")
    ax.plot(g, np.log(np.sqrt(2) * np.pi) + g / 2, "--", color="tab:red", label=r"$\log T_K$")
    ax.plot(g, g / 2, ":", color="gray", label=r"$1/(2\varepsilon)$")
    ax.errorbar(xs, np.log(means), yerr=2 * ses / means, fmt="o", color="tab:blue", label="simulation (h=0.005)")
    ax.set_xlabel(r"$1/\varepsilon$")
    ax.set_ylabel(r"$\log\,E\tau$")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(ROOT / "figs" / "ch12_exit.pdf")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
