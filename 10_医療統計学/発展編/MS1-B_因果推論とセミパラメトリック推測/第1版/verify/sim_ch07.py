"""第7章の数値実験：標準化の推定量を繰り返し、中心と散らばりを調べる。

実行前に固定した条件
  分布：例題7.1（X:0.4が重症、e(0)=0.7、e(1)=0.2、mu1=(0.9,0.6)、mu0=(0.8,0.4)）
  シード：20261231　反復：4000　n = 200, 2000, 20000
  理論値：psi = 0.14、漸近の標準偏差 sqrt(0.99954/n)（デルタ法。check_ch07.py で別に確かめる）
  合格の基準（n >= 2000）：(i) |平均 - 0.14| <= 3 MCSE、(ii) 標準偏差 / 理論値 が 0.95 から 1.05
  失敗：ある (x,a) の組に人がいない標本は推定量が定義できない。件数を数えて除く（黙って落とさない）。
"""
import json
import pathlib
import sys

import numpy as np

SEED, REPS = 20261231, 4000
NS = [200, 2000, 20000]
PSI, V = 0.14, 0.99954

px = {0: 0.6, 1: 0.4}
e = {0: 0.7, 1: 0.2}
mu = {(1, 0): 0.9, (1, 1): 0.6, (0, 0): 0.8, (0, 1): 0.4}
cells = [(x, a, y) for x in (0, 1) for a in (0, 1) for y in (0, 1)]
prob = np.array([px[x] * (e[x] if a else 1 - e[x]) * (mu[(a, x)] if y else 1 - mu[(a, x)]) for x, a, y in cells])
assert abs(prob.sum() - 1) < 1e-12


def run(n, rng):
    c = rng.multinomial(n, prob, size=REPS).reshape(REPS, 2, 2, 2).astype(float)  # [x][a][y]
    nxa = c.sum(axis=3)
    ok = (nxa > 0).all(axis=(1, 2))
    c, nxa = c[ok], nxa[ok]
    m = c[:, :, :, 1] / nxa
    w = nxa.sum(axis=2) / n
    est = (w * (m[:, :, 1] - m[:, :, 0])).sum(axis=1)
    return est, int((~ok).sum())


def main():
    out, bad = {}, []
    for n, ss in zip(NS, np.random.SeedSequence(SEED).spawn(len(NS))):
        est, fail = run(n, np.random.default_rng(ss))
        mean, sd = est.mean(), est.std(ddof=1)
        mcse = sd / np.sqrt(len(est))
        theo = float(np.sqrt(V / n))
        out[n] = dict(mean=float(mean), mcse=float(mcse), sd=float(sd), theo=theo, fail=fail)
        if n >= 2000:
            if abs(mean - PSI) > 3 * mcse:
                bad.append(f"n={n}: mean")
            if not 0.95 <= sd / theo <= 1.05:
                bad.append(f"n={n}: sd ratio {sd / theo:.3f}")
        print(f"n={n} mean={mean:.4f} mcse={mcse:.5f} sd={sd:.4f} theo={theo:.4f} fail={fail}")
    pathlib.Path(__file__).with_name("sim_ch07_result.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    if bad:
        print("FAIL", bad)
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
