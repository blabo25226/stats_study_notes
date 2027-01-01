"""第8章の乱数実験: (-1,1) を出るブラウン運動の平均脱出時間を、格子点だけの判定で推定する。

理論値: E tau = 1（出発点 0）。格子点の値はブラウン運動では厳密で、誤差は脱出の見逃しだけ。
刻み: h = 0.04, 0.01, 0.0025, 0.000625。道の数: 各 2e5 本。
シード: 20261227。SeedSequence.spawn で刻みごとに流れを分ける。
合否（実行前に固定）:
  (1) 4つの刻みすべてで、偏り（推定値-1）が標準誤差の3倍を超える。
  (2) log(偏り) の log(h) への最小二乗の傾きが 0.5±0.15 に入る。
参考値（合否に使わない）: 境界を 0.5826*sqrt(h) 外にずらした連続の値 (1+0.5826 sqrt h)^2。
実行: python verify/sim_ch08.py（合格なら終了コード0）。
本文の表の数値は Python 3.12.5、NumPy 1.26.4 で得た。実行時に版を表示する。
"""
import pathlib
import platform
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SEED = 20261227
HS = (0.04, 0.01, 0.0025, 0.000625)
M = 200_000


def run(args):
    h, seq = args
    rng = np.random.default_rng(seq)
    x = np.zeros(M, dtype=np.float64)
    steps = np.zeros(M)
    idx = np.arange(M)
    k = 0
    sh = np.sqrt(h)
    while idx.size:
        k += 1
        x += sh * rng.standard_normal(idx.size)
        out = np.abs(x) >= 1.0
        if out.any():
            steps[idx[out]] = k
            keep = ~out
            x = x[keep]
            idx = idx[keep]
    tau = steps * h
    return float(tau.mean()), float(tau.std(ddof=1) / np.sqrt(M))


def main():
    print(f"Python {platform.python_version()} NumPy {np.__version__}")
    seqs = np.random.SeedSequence(SEED).spawn(len(HS))
    with ProcessPoolExecutor(max_workers=4) as ex:
        res = list(ex.map(run, zip(HS, seqs)))
    bias = np.array([m - 1 for m, _ in res])
    ok1 = all(b > 3 * se for b, (_, se) in zip(bias, res))
    slope = float(np.polyfit(np.log(HS), np.log(bias), 1)[0])
    ok2 = abs(slope - 0.5) <= 0.15
    for h, (m, se), b in zip(HS, res, bias):
        print(f"h={h}: mean={m:.5f} SE={se:.5f} bias={b:.5f} ref={(1+0.5826*np.sqrt(h))**2-1:.5f}")
    print(f"slope={slope:.4f} crit1={ok1} crit2={ok2}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    hs = np.array(HS)
    ax.errorbar(hs, bias, yerr=[1.96 * se for _, se in res], fmt="o", color="#1F4E79", label="estimate")
    c = np.exp(np.mean(np.log(bias) - 0.5 * np.log(hs)))
    ax.plot(hs, c * np.sqrt(hs), color="#A12A2A", label="slope 1/2")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("h")
    ax.set_ylabel("bias of mean exit time")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch08_sim.pdf")
    sys.exit(0 if (ok1 and ok2) else 1)


if __name__ == "__main__":
    main()
