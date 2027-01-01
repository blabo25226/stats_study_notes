"""第6章の数値実験: 回転つきOU過程の反対称な相関。

モデル  dX = (-X + w R X) dt + sqrt(2) dW,  R = [[0,-1],[1,0]],  定常分布 N(0, I)。
量      A(tau) = E[X1_t X2_{t+tau} - X2_t X1_{t+tau}]。
理論値  連続時間: Sigma = I, C(tau) = e^{(-I+wR) tau} より A(tau) = 2 e^{-tau} sin(w tau)。
        オイラー・丸山の連鎖 (刻み h): X_{n+1} = M X_n + sqrt(2h) Z, M = (1-h)I + h w R。
        M = r * (回転 phi)。定常共分散 v I, v = 2h/(1-r^2)。よって A_h(kh) = 2 v r^k sin(k phi)。
誤差    統計誤差 = 推定値 - A_h、離散化誤差 = A_h - A (後者は乱数を使わずに計算できる)。

次の設定と合否の基準は、実行の前に決めた。
  h = 0.01、経路数 400000、シード 20261225 (SeedSequence.spawn で w ごとに独立な流れ)。
  w = 2 と w = 0、tau = 0.25, 0.5, 1, 2。初期値は連鎖の定常分布 N(0, vI) から引く (助走の偏りがない)。
  合格: 8個すべてで |推定値 - A_h| <= z SE (z は両側確率 0.005/8 の点)、
        w = 2 では SE <= 0.02 |A_h|、w = 0 (理論値 0) では SE <= 0.005。
版  実行時に表示する。
"""
import pathlib
import sys

import matplotlib
import numpy as np
import scipy
from scipy.linalg import expm
from scipy.stats import norm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams.update({"pdf.fonttype": 42, "font.family": "Yu Gothic"})

H, N, SEED = 0.01, 400_000, 20261225
TAUS = [0.25, 0.5, 1.0, 2.0]
OMEGAS = [2.0, 0.0]
R = np.array([[0.0, -1.0], [1.0, 0.0]])


def anti_cont(w, tau):
    c = expm((-np.eye(2) + w * R) * tau)  # C(tau) = E[X_{t+tau} X_t^T], Sigma = I
    return c[1, 0] - c[0, 1]


def chain(w):
    m = (1 - H) * np.eye(2) + H * w * R
    r2 = (1 - H) ** 2 + (H * w) ** 2
    return m, 2 * H / (1 - r2)


def main():
    print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__)
    z = norm.isf(0.005 / (len(TAUS) * len(OMEGAS)) / 2)
    print(f"z = {z:.3f}")
    ok = True
    results = {}
    for w, ss in zip(OMEGAS, np.random.SeedSequence(SEED).spawn(len(OMEGAS))):
        rng = np.random.default_rng(ss)
        m, v = chain(w)
        x0 = np.sqrt(v) * rng.standard_normal((N, 2))
        x = x0.copy()
        steps = {int(round(t / H)): t for t in TAUS}
        for k in range(1, max(steps) + 1):
            x = x @ m.T + np.sqrt(2 * H) * rng.standard_normal((N, 2))
            if k in steps:
                tau = steps[k]
                y = x0[:, 0] * x[:, 1] - x0[:, 1] * x[:, 0]
                est, se = y.mean(), y.std(ddof=1) / np.sqrt(N)
                a_h = np.linalg.matrix_power(m, k) * v
                a_h = a_h[1, 0] - a_h[0, 1]
                a = anti_cont(w, tau)
                res = se <= (0.02 * abs(a_h) if w else 0.005)
                passed = abs(est - a_h) <= z * se and res
                ok &= bool(passed)
                results[(w, tau)] = (est, se, a_h, a)
                print(f"w={w:g} tau={tau:g}: est={est:+.5f} SE={se:.5f} chain={a_h:+.5f} "
                      f"cont={a:+.5f} dev={(est - a_h) / se:+.2f}SE disc={a_h - a:+.5f} pass={passed}")
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    grid = np.linspace(0, 3, 301)
    for w, mk in zip(OMEGAS, ["o", "s"]):
        ax.plot(grid, [anti_cont(w, t) for t in grid], lw=1.2,
                ls="-" if w else "--", color="C0" if w else "C1", label=rf"理論値 $\omega={w:g}$")
        ax.errorbar(TAUS, [results[(w, t)][0] for t in TAUS],
                    yerr=[1.96 * results[(w, t)][1] for t in TAUS],
                    fmt=mk, ms=4, capsize=3, color="C0" if w else "C1", label=rf"数値実験 $\omega={w:g}$")
    ax.set_xlabel(r"$\tau$")
    ax.set_ylabel(r"$A(\tau)$")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(pathlib.Path(__file__).resolve().parents[1] / "figs" / "ch06_antisym.pdf")
    print("ALL PASS" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
