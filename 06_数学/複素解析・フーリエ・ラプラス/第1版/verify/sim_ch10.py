"""第10章の乱数実験：数値ラプラス逆変換（固定タルボット法）にデータの雑音を入れる。

使い方: python verify/sim_ch10.py   （基準を満たさなければ非0で終了）

実行の前に固定した設定と合否の基準（結果を見た後に変えない）:
  - 対象: F(s) = 1/(s+1)^2、f(t) = t e^{-t}、t = 1
  - 雑音: 各節点の F(s_k) に eta*(Z1 + i Z2) を加える。Z1, Z2 は独立な標準正規乱数
  - M は 8, 12, 16, 24、eta は 1e-8, 1e-4（全8組）
  - シード 20261226、31415926、27182818（3つとも同じ基準で調べる）、反復数 4000（組ごと）
  - 理論値: 2乗誤差の平均 = e_M^2 + eta^2 B_M^2
            e_M は雑音なしの出力の誤差、B_M = (r/M) (sum_k |w_k|^2)^{1/2}
  - 合否: すべてのシードの全8組で |実験の平均2乗誤差 - 理論値| <= 4 * 標準誤差
            標準誤差 = 2乗誤差の標本標準偏差 / sqrt(反復数)
"""
import sys

import numpy as np

SEEDS, REPS = (20261226, 31415926, 27182818), 4000
MS = (8, 12, 16, 24)
ETAS = (1e-8, 1e-4)


def nodes(t, M):
    """固定タルボット法の節点 s_k、重み w_k、r。出力は (r/M) Re sum_k w_k F(s_k)。"""
    r = 2 * M / (5 * t)
    th = np.arange(1, M) * np.pi / M
    cot = 1 / np.tan(th)
    s = r * th * (cot + 1j)
    sig = th + (th * cot - 1) * cot
    w = np.exp(t * s) * (1 + 1j * sig)
    s = np.concatenate(([r + 0j], s))
    w = np.concatenate(([0.5 * np.exp(r * t) + 0j], w))
    return s, w, r


def run(seed) -> int:
    rng = np.random.default_rng(seed)
    t = 1.0
    truth = t * np.exp(-t)
    bad = 0
    print("seed", seed)
    print("M eta  mse_emp  mse_theory  z")
    for M in MS:
        s, w, r = nodes(t, M)
        F = 1 / (s + 1) ** 2
        clean = (r / M) * np.sum((w * F).real)
        B = (r / M) * np.sqrt(np.sum(np.abs(w) ** 2))
        for eta in ETAS:
            noise = eta * (rng.standard_normal((REPS, M)) + 1j * rng.standard_normal((REPS, M)))
            out = clean + (r / M) * (noise @ w).real
            sq = (out - truth) ** 2
            emp, se = sq.mean(), sq.std(ddof=1) / np.sqrt(REPS)
            th = (clean - truth) ** 2 + (eta * B) ** 2
            z = (emp - th) / se
            bad += abs(z) > 4
            print(f"{M:2d} {eta:.0e} {emp:.4e} {th:.4e} {z:+.2f}")
    print("NG" if bad else "OK: 8/8 が基準内")
    return int(bad)


def main() -> int:
    print("python", sys.version.split()[0], "numpy", np.__version__)
    bad = sum(run(seed) for seed in SEEDS)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
