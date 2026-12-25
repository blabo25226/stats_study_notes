"""第2章の図 fig:02-paths（M(t) の道）を作る。出力は ../figs/ch02_paths.pdf。

100人の和 M(t) の道を、独立打ち切り（左）と依存打ち切り（右）で描く。
  左: T~Ex(1)、C~Ex(0.5) は独立。M = N - int Y ds。理論の平均は 0。
  右: Z~Ga(1,1)、Z を与えて T,C は独立に Ex(Z)。M = N - int Y/(1+s) ds
      （母集団のハザードを使うので観測の履歴の補償過程ではない）。
      理論の平均は 100 { t/(1+2t) - log((1+2t)/(1+t)) }。
シード 20261226、2000組を作り、先頭の15組の道と2000組の平均を描く。
平均と理論値の差が、どの時刻でも標準誤差の5倍以内でなければ非0で終わる。
"""
import pathlib
import platform
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEED, REPS, N, SHOWN = 20261226, 2000, 100, 15


def paths(rng, dependent, grid):
    out = np.empty((REPS, grid.size))
    for k in range(REPS):
        if dependent:
            z = rng.gamma(1.0, 1.0, N)
            T = rng.exponential(size=N) / z
            C = rng.exponential(size=N) / z
        else:
            T = rng.exponential(size=N)
            C = rng.exponential(scale=2.0, size=N)
        obs = np.minimum(T, C)
        events = np.searchsorted(np.sort(obs[T <= C]), grid, side="right")
        u = np.minimum.outer(grid, obs)
        comp = (np.log1p(u) if dependent else u).sum(1)
        out[k] = events - comp
    return out


def main():
    grid = np.linspace(0, 2, 201)
    rng = np.random.default_rng(SEED)
    theory = [np.zeros_like(grid),
              N * (grid / (1 + 2 * grid) - np.log((1 + 2 * grid) / (1 + grid)))]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6), sharey=True)
    ok = True
    for ax, dep, th, color in zip(axes, (False, True), theory, ("#1f4e8c", "#b03a2e")):
        P = paths(rng, dep, grid)
        mean = P.mean(0)
        se = P.std(0, ddof=1) / np.sqrt(REPS)
        ok &= bool(np.all(np.abs(mean - th) <= 5 * se + 1e-12))
        for row in P[:SHOWN]:
            ax.plot(grid, row, color=color, lw=0.5, alpha=0.45)
        ax.plot(grid, mean, color=color, lw=2.4)
        ax.plot(grid, th, color="black", lw=1.0, ls="--")
        ax.axhline(0, color="gray", lw=0.5)
        ax.set_xlabel("$t$")
        ax.spines[["top", "right"]].set_visible(False)
        print(f"dependent={dep}: mean M(2)={mean[-1]:.3f}  theory {th[-1]:.3f}  SE {se[-1]:.3f}")
    axes[0].set_ylabel("$M(t)$")
    fig.tight_layout()
    out = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch02_paths.pdf"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, metadata={"CreationDate": None})
    print(f"Python {platform.python_version()}  NumPy {np.__version__}  Matplotlib {matplotlib.__version__}")
    print("OK" if ok else "NG")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
