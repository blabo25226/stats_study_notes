"""第7章の数値実験：表皮の解を差分法で確かめる（乱数は使わない）。

無次元化 z'=z/δ, t'=ωt で  ∂w/∂t' = (1/2) ∂²w/∂z'²,  w(0,t')=cos t'、 w(14,t')=0、 w(z',0)=exp(-z') cos z'（理論値の t'=0）。
理論値  w = exp(-z') cos(z' - t')。

合格の基準（実行の前に固定）
  (a) 最後の1周期の誤差の最大値の比から求めた収束次数が 2±0.2（2段の比の両方）。
  (b) いちばん細かい段の誤差が 2e-3 以下。
失敗の条件の再現: 陽解法を r = D Δt/Δz² > 1/2 で走らせ、値の最大が 1e3 を超える。
不合格なら非0で終わる。

経過: 初めの実行は初期値 w=0 で行い、次数の基準 (a) が不合格だった（1.86, 1.34）。8周期では初期値の影響が
残るためで（周期を32に増やすと誤差が下がる）、結果を見た後で初期値を理論値に変えた。基準は変えていない。
"""
import math
import sys

import numpy as np
from scipy.linalg import solve_banded

L = 14.0
D = 0.5
PERIODS = 8


def crank_nicolson(dz, nt):
    n = round(L / dz)
    dt = 2 * math.pi / nt
    r = D * dt / dz**2
    z = dz * np.arange(n + 1)
    w = np.exp(-z) * np.cos(z)
    ab = np.zeros((3, n - 1))
    ab[0, 1:] = -r / 2
    ab[1, :] = 1 + r
    ab[2, :-1] = -r / 2
    err = 0.0
    for m in range(1, PERIODS * nt + 1):
        left_new, left_old = math.cos(m * dt), math.cos((m - 1) * dt)
        rhs = w[1:-1] + r / 2 * (w[2:] - 2 * w[1:-1] + w[:-2])
        rhs[0] += r / 2 * left_new
        w[0] = left_old
        w[1:-1] = solve_banded((1, 1), ab, rhs)
        w[0] = left_new
        if m > (PERIODS - 1) * nt:
            err = max(err, np.max(np.abs(w - np.exp(-z) * np.cos(z - m * dt))))
    return err


def explicit_unstable(dz=0.2, r=0.55, steps=400):
    n = round(L / dz)
    dt = r * dz**2 / D
    w = np.zeros(n + 1)
    for m in range(1, steps + 1):
        w[1:-1] = w[1:-1] + r * (w[2:] - 2 * w[1:-1] + w[:-2])
        w[0] = math.cos(m * dt)
    return np.max(np.abs(w))


levels = [(0.2, 100), (0.1, 200), (0.05, 400)]
errs = [crank_nicolson(dz, nt) for dz, nt in levels]
orders = [math.log2(errs[i] / errs[i + 1]) for i in range(2)]
blow = explicit_unstable()
for (dz, nt), e, o in zip(levels, errs, [None] + orders):
    print(f"dz={dz} dt=2pi/{nt} err={e:.3e} order={'-' if o is None else f'{o:.3f}'}")
print(f"explicit r=0.55 max|w|={blow:.3e}")
ok = all(abs(o - 2) <= 0.2 for o in orders) and errs[-1] <= 2e-3 and blow > 1e3
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
