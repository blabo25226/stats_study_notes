"""第10章の数値実験：初到達時刻を格子点だけで判定する場合と、ブラウン橋で補正する場合。

--- 実行の前に決めた内容（結果を見て変えない） ---
乱数：numpy.random.default_rng、SeedSequence(20261226).spawn で刻みと問題ごとに独立な列。
      格子点の判定とブラウン橋の判定は同じ道の上で同時に行う（差は対応のある差）。
実験A（定数係数。厳密値 E tau = 1、Var = 1）：dX = -dt + dW、X0 = 1、0 に到達。
      刻み h = 0.08, 0.04, 0.02, 0.01, 0.005、道 200000 本。格子点の増分は厳密な正規分布。
      統計誤差：標準誤差 SE（目標 SE <= 0.01）。離散化の誤差：E の推定値 - 1。
      合格：(A1) 全ての h で |補正ありの平均 - 1| <= z*SE。z は両側確率 0.005/5 の点（約3.29）。
            (A2) 格子点だけの偏りの log h に対する回帰の傾きが 0.5 +- 0.15。
実験B（二重井戸。D=1/4、-1 から出て 0 で吸収。ドリフトはオイラー近似）：
      h = 0.1, 0.05, 0.025, 0.0125、道 20000 本。参照値 T_ref は二重積分の数値（下で計算）。
      合格：(B1) 全ての h で |補正ありの偏り| < |格子点だけの偏り|。
            (B2) 最小の h で |補正ありの平均 - T_ref| <= z*SE + 0.02*T_ref（z は同上）。
            (B3) 格子点だけの偏りの傾きが 0.5 +- 0.15。
打ち切り：A は t=60、B は t=400 まで。残った道があれば失敗とする。
--------------------------------------------------------------
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.stats import norm

SEED = 20261226
HS_A = [0.08, 0.04, 0.02, 0.01, 0.005]
HS_B = [0.1, 0.05, 0.025, 0.0125]
N_A, N_B = 200_000, 20_000
Z = norm.ppf(1 - 0.005 / 5 / 2)


def run(job):
    kind, h, ss = job
    rng = np.random.default_rng(ss)
    if kind == "A":
        n, x0, tmax, s2 = N_A, 1.0, 60.0, 1.0
        drift = lambda x: -np.ones_like(x)
    else:
        n, x0, tmax, s2 = N_B, -1.0, 400.0, 0.5  # sigma^2 = 2D
        drift = lambda x: -(x**3 - x)
    sgn = 1.0 if kind == "A" else -1.0  # 0 までの距離は sgn*x
    x = np.full(n, x0)
    grid = np.full(n, np.nan)
    bridge = np.full(n, np.nan)
    idx = np.arange(n)  # 格子点でまだ到達していない道
    alive_br = np.ones(n, bool)
    sd = np.sqrt(s2 * h)
    for k in range(1, int(round(tmax / h)) + 1):
        xo = x[idx]
        xn = xo + drift(xo) * h + sd * rng.standard_normal(idx.size)
        d0, d1 = sgn * xo, sgn * xn
        hit_grid = d1 <= 0
        p = np.where(hit_grid, 1.0, np.exp(-2 * d0 * np.maximum(d1, 0) / (s2 * h)))
        hit_br = (rng.random(idx.size) < p) & alive_br[idx]
        t = k * h
        # 補正ありの到達時刻は区間の中点とする（右端にすると h/2 の偏りが入る）
        bridge[idx[hit_br]] = t - h / 2
        alive_br[idx[hit_br]] = False
        grid[idx[hit_grid]] = t
        x[idx] = xn
        idx = idx[~hit_grid]
        if idx.size == 0:
            break
    assert idx.size == 0, "打ち切りに残った道がある"
    out = {}
    for name, v in (("grid", grid), ("bridge", bridge)):
        out[name] = (v.mean(), v.std(ddof=1) / np.sqrt(n))
    return kind, h, out


def t_ref():
    D = 0.25
    U = lambda y: y**4 / 4 - y**2 / 2
    y = np.linspace(-4, 0, 600001)
    Zc = cumulative_trapezoid(np.exp(-U(y) / D), y, initial=0)
    F = np.exp(U(y) / D) * Zc / D
    cum = cumulative_trapezoid(F, y, initial=0)
    return cum[-1] - np.interp(-1, y, cum)


def main():
    root = np.random.SeedSequence(SEED)
    jobs_hs = [("A", h) for h in HS_A] + [("B", h) for h in HS_B]
    jobs = [(k, h, s) for (k, h), s in zip(jobs_hs, root.spawn(len(jobs_hs)))]
    with ProcessPoolExecutor(max_workers=6) as ex:
        res = list(ex.map(run, jobs))
    Tr = t_ref()
    lines = [f"seed={SEED} z={Z:.3f} numpy={np.__version__} python={sys.version.split()[0]}", f"T_ref(B)={Tr:.4f}"]
    for kind, h, o in res:
        ref = 1.0 if kind == "A" else Tr
        lines.append(f"{kind} h={h}: grid {o['grid'][0]:.4f} (SE {o['grid'][1]:.4f}, bias {o['grid'][0]-ref:+.4f}) "
                     f"bridge {o['bridge'][0]:.4f} (SE {o['bridge'][1]:.4f}, bias {o['bridge'][0]-ref:+.4f}, {(o['bridge'][0]-ref)/o['bridge'][1]:+.2f} SE)")
    A = [r for r in res if r[0] == "A"]
    B = [r for r in res if r[0] == "B"]
    slope = lambda rs, ref: np.polyfit(np.log([r[1] for r in rs]), np.log([r[2]["grid"][0] - ref for r in rs]), 1)[0]
    sa, sb = slope(A, 1.0), slope(B, Tr)
    checks = {
        "A1": all(abs(o["bridge"][0] - 1) <= Z * o["bridge"][1] for _, _, o in A),
        "A2": abs(sa - 0.5) <= 0.15,
        "A-SE": all(o["bridge"][1] <= 0.01 for _, _, o in A),
        "B1": all(abs(o["bridge"][0] - Tr) < abs(o["grid"][0] - Tr) for _, _, o in B),
        "B2": abs(B[-1][2]["bridge"][0] - Tr) <= Z * B[-1][2]["bridge"][1] + 0.02 * Tr,
        "B3": abs(sb - 0.5) <= 0.15,
    }
    lines.append(f"slope A={sa:.3f} B={sb:.3f}")
    lines.append(" ".join(f"{k}:{'pass' if v else 'FAIL'}" for k, v in checks.items()))
    text = "\n".join(lines)
    print(text)
    Path(__file__).with_name("sim_ch10_out.txt").write_text(text + "\n", encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    hs = [r[1] for r in A]
    for key, lab, mk in (("grid", "grid points only", "o"), ("bridge", "Brownian-bridge correction", "s")):
        ax.errorbar(hs, [r[2][key][0] - 1 for r in A], yerr=[1.96 * r[2][key][1] for r in A], fmt=mk + "-", label=lab, capsize=3)
    ax.plot(hs, [0.5826 * np.sqrt(h) for h in hs], "k--", lw=0.8, label=r"$0.5826\sqrt{h}$")
    ax.set_xscale("log")
    ax.axhline(0, color="gray", lw=0.6)
    ax.set_ylim(-0.02, 0.22)
    ax.set_xlabel("step size h")
    ax.set_ylabel("bias of mean first passage time")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    figs = Path(__file__).resolve().parent.parent / "figs"
    fig.savefig(figs / "ch10_bias.pdf", metadata={"CreationDate": None})
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
