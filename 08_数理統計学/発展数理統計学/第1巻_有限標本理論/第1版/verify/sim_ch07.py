"""第7章の数値実験：幅1の一様分布の中点のリスクと、q=2 の2つの検定の検出力。

結果を見る前に固定した設定と基準（変えない）:
- 実験1: X_i ~ U(θ-1/2, θ+1/2)、θ = 0.3、n ∈ {2, 5, 20}。中点 M の2乗誤差の平均を
  理論値 1/{2(n+1)(n+2)} と比べる。
- 実験2: Y1 ~ N_2((√6, 0), I)、W^2 ~ χ^2_10（λ=6、σ=1）。水準 0.05 の F 検定と、
  第1成分だけを使う両側 t 検定の棄却割合を、非心 F 分布から計算した検出力と比べる。
- 反復 R = 400000。シード numpy.random.SeedSequence(20261223 + 7) を条件ごとに spawn。
- 合否は全 5 比較。|平均 - 理論値| ≤ z·SE（z は両側確率 0.005/5 に対応する値）。
  1つでも外れたら非0で終了する。
"""
import sys

import numpy as np
from scipy import stats

R = 400_000
Z = stats.norm.ppf(1 - 0.005 / 5 / 2)


def main():
    seqs = np.random.SeedSequence(20261223 + 7).spawn(4)
    results = []
    for n, seq in zip((2, 5, 20), seqs[:3]):
        rng = np.random.default_rng(seq)
        x = 0.3 + rng.random((R, n)) - 0.5
        loss = ((x.min(axis=1) + x.max(axis=1)) / 2 - 0.3) ** 2
        results.append((f"M risk n={n}", loss.mean(), loss.std(ddof=1) / np.sqrt(R), 1 / (2 * (n + 1) * (n + 2))))
    rng = np.random.default_rng(seqs[3])
    y = rng.standard_normal((R, 2))
    y[:, 0] += np.sqrt(6)
    w2 = rng.chisquare(10, R)
    for name, stat, q in (("F test", (y ** 2).sum(axis=1) / 2 / (w2 / 10), 2),
                          ("t_v test", y[:, 0] ** 2 / (w2 / 10), 1)):
        rej = stat > stats.f.ppf(0.95, q, 10)
        p = stats.ncf.sf(stats.f.ppf(0.95, q, 10), q, 10, 6)
        results.append((name, rej.mean(), np.sqrt(rej.mean() * (1 - rej.mean()) / R), p))
    bad = 0
    for name, m, se, th in results:
        ok = abs(m - th) <= Z * se
        bad += not ok
        print(f"{name}: mean {m:.6f} theory {th:.6f} SE {se:.2e} {'ok' if ok else 'NG'}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
