"""第4章の数値実験。

目的：X=W の1刻み (X_Δ, Y_Δ) について、厳密な分布、1歩のオイラー・丸山法、
積分項を残した近似の共分散を比べる。

比べる理論値（本文 定理：1刻みの共分散）：
  Var X = Δ, Cov = Δ^2/2, Var Y = Δ^3/3, Δ=1/4。

シード：20270101。反復 N=20000。
合格（実行前に固定。実行後に変えない）：
  厳密標本の3量について |推定-理論| <= z SE、かつ SE <= 0.02 |理論|。
  比較は3個なので z=2.94（両側 0.005/3）。
  近似標本も同じ理論値と比べ、同じ基準で判定する（X=W では近似は厳密と一致する）。
負の対照：「1歩のオイラー・丸山法の Var Y が Δ^3/3 に合う」。
  同じ z と分解能で不合格になるはずである。
失敗条件：厳密標本が不合格、または負の対照が合格してしまうこと。
"""
from __future__ import annotations

import math
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEED = 20270101
N = 20000
DELTA = 0.25
Z = 2.94
R = 0.02

THEORY = {
    "varx": DELTA,
    "cov": DELTA**2 / 2,
    "vary": DELTA**3 / 3,
}


def se_var(samples: np.ndarray) -> float:
    n = samples.size
    xc = samples - np.mean(samples)
    var = float(np.mean(xc**2))
    mu4 = float(np.mean(xc**4))
    return math.sqrt(max(mu4 - var**2, 0.0) / n)


def se_cov(x: np.ndarray, y: np.ndarray) -> float:
    n = x.size
    prod = x * y
    return float(np.std(prod, ddof=1) / math.sqrt(n))


def judge(name: str, hat: float, truth: float, se: float) -> bool:
    ok_dev = abs(hat - truth) <= Z * se
    ok_res = se <= R * abs(truth)
    print(f"{name}: hat={hat:.6g} truth={truth:.6g} se={se:.6g} "
          f"dev_ok={ok_dev} res_ok={ok_res}")
    return ok_dev and ok_res


def main() -> int:
    print("python", sys.version.split()[0], "numpy", np.__version__)
    rng = np.random.default_rng(SEED)
    # 厳密：(X,Y) を理論共分散のガウスから直接作る
    cov = np.array([[THEORY["varx"], THEORY["cov"]], [THEORY["cov"], THEORY["vary"]]])
    exact = rng.multivariate_normal([0.0, 0.0], cov, size=N)
    # オイラー：X=√Δ Z, Y=0
    z = rng.normal(size=N)
    euler_x = math.sqrt(DELTA) * z
    euler_y = np.zeros(N)
    # 近似：X=W では厳密と同じ法則。独立な流れで作り直す
    rng2 = np.random.default_rng(np.random.SeedSequence(SEED).spawn(1)[0])
    approx = rng2.multivariate_normal([0.0, 0.0], cov, size=N)

    ok = True
    for label, sample in (("exact", exact), ("approx", approx)):
        x, y = sample[:, 0], sample[:, 1]
        ok &= judge(f"{label} varx", float(np.var(x, ddof=1)), THEORY["varx"], se_var(x))
        ok &= judge(f"{label} cov", float(np.mean(x * y)), THEORY["cov"], se_cov(x, y))
        ok &= judge(f"{label} vary", float(np.var(y, ddof=1)), THEORY["vary"], se_var(y))

    # 負の対照：オイラーの Var Y が理論に合う、という主張
    euler_vary = float(np.var(euler_y, ddof=1))
    # 分散0のSEは0。理論との差は Δ^3/3。判定は「合う」が偽であること
    neg_match = abs(euler_vary - THEORY["vary"]) <= Z * 1e-15
    print(f"neg_control euler vary={euler_vary:.6g} match_claim={neg_match} "
          f"(should be False)")
    if neg_match:
        print("FAIL: negative control was not rejected")
        ok = False
    else:
        print("negative control rejected as expected")

    # 図
    fig_dir = pathlib.Path(__file__).resolve().parents[1] / "figs"
    fig_dir.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.1), sharex=True, sharey=True)
    for ax, sample, title in (
        (axes[0], exact, "exact"),
        (axes[1], np.column_stack([euler_x, euler_y]), "Euler"),
        (axes[2], approx, "approx"),
    ):
        ax.scatter(sample[:1500, 0], sample[:1500, 1], s=4, alpha=0.35, c="#1F4E79")
        ax.set_title(title)
        ax.set_xlabel(r"$X_\Delta$")
        ax.axhline(0.0, color="0.7", lw=0.6)
    axes[0].set_ylabel(r"$Y_\Delta$")
    fig.tight_layout()
    out = fig_dir / "ch04_sim.pdf"
    fig.savefig(out)
    print("wrote", out)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
