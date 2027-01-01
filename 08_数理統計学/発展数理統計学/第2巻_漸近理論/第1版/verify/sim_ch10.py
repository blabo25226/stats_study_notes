"""第10章の被覆率の数値実験。基準は実行前にここに固定した（本文 10.7 節）。

目的: 過分散データにポアソンモデルを当てはめたときの、モデルに基づく区間とサンドイッチ区間の被覆率。
理論値（n→∞）: サンドイッチ 0.95、モデル 2Φ(1.96/√2)-1、同じ値を5個ずつ繰り返したデータで
  独立と思ったサンドイッチ 2Φ(1.96/√5)-1。
データ: μ=4、σ²=8。λ_i ~ Ga(形状4, 尺度1)、X_i | λ_i ~ Po(λ_i)。
シード 20261233、反復 R=20000、SeedSequence.spawn で条件ごとに独立な流れ。
合否（n=500 だけ）: |被覆率-理論値| <= 3*SE、SE=sqrt(p(1-p)/R)。n=20,100 は参考値。
繰り返しデータは、独立な n/5 個の値を5回ずつ使う（長さ n）。
失敗条件: n=500 で上の3つのどれかが外れる。外れてもシードは変えない。
離散化誤差・打ち切り誤差はない。統計誤差と、有限の n による近似誤差がある。
"""
import sys
from math import erf, sqrt

import numpy as np

SEED, R, Z = 20261233, 20000, 1.96
Phi = lambda x: 0.5 * (1 + erf(x / sqrt(2)))
MU = 4.0
NS = [20, 100, 500]


def cover(rng, n, dup):
    lam = rng.gamma(4.0, 1.0, size=(R, n // dup))
    x = rng.poisson(lam).astype(float)
    if dup > 1:
        x = np.repeat(x, dup, axis=1)
    xbar = x.mean(axis=1)
    s2 = ((x - xbar[:, None]) ** 2).mean(axis=1)
    model = np.mean(np.abs(xbar - MU) <= Z * np.sqrt(xbar / n))
    sand = np.mean(np.abs(xbar - MU) <= Z * np.sqrt(s2 / n))
    return float(model), float(sand)


def main():
    print("numpy", np.__version__, "python", sys.version.split()[0])
    children = np.random.SeedSequence(SEED).spawn(2 * len(NS))
    rows = []
    for i, n in enumerate(NS):
        m, s = cover(np.random.default_rng(children[2 * i]), n, 1)
        _, d = cover(np.random.default_rng(children[2 * i + 1]), n, 5)
        rows.append((n, m, s, d))
    se = lambda p: sqrt(p * (1 - p) / R)
    for n, m, s, d in rows:
        print(f"n={n}: model {m:.4f} ({se(m):.4f})  sandwich {s:.4f} ({se(s):.4f})  dup {d:.4f} ({se(d):.4f})")
    n, m, s, d = rows[-1]
    ok = True
    for name, val, th in [("model", m, 2 * Phi(Z / sqrt(2)) - 1), ("sandwich", s, 0.95),
                          ("dup", d, 2 * Phi(Z / sqrt(5)) - 1)]:
        z = (val - th) / se(th)
        res = abs(z) <= 3
        ok &= res
        print(f"{name}: theory {th:.4f} diff {val - th:+.4f} = {z:+.2f} SE -> {'PASS' if res else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
