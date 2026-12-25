"""第2章の乱数実験。

目的
  E1: 自由粒子の低減衰ランジュバン方程式をオイラー・丸山法で解き、平均二乗変位を
      t = 0.1, 1, 10（単位 tau_p）で式(第1章の平均二乗変位)と比べる。
  E2: dX = -theta X dt + sqrt(2D) dW のオイラー・丸山法の定常分散を
      (D/theta)/(1 - theta h/2)（第2章の定理）と比べる。
単位: tau_p = 1, k_B T/m = 1（E1）、theta = D = 1（E2）。
シード: 20261225, 31415926, 27182818（SeedSequence から実験ごとに独立な流れを作る）。
標本数: E1, E2 とも 40000。E1 の刻み h = 0.002。
合否の基準（結果を見る前に固定）:
  (1) ずれ: |推定値 - その刻みの離散の連鎖の厳密値| <= z SE。
      比べる量は k = (3 + 3) x 3 シード = 18 個で、z は両側確率 0.005/18 の点。
  (2) 分解能: SE <= 0.02 x 厳密値。
  (3) E1 の離散化誤差: 離散の連鎖の厳密値と連続の式の相対差が 0.5 % 以下（乱数を使わない計算）。
失敗条件（合否に入れず記録する）: 刻み h = 0.5 の E1 の偏り、静止から放した場合 (V0 = 0)、
  theta h = 2.2 の E2（分散が限りなく増える）。
"""
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy
from scipy.stats import norm

SEEDS = [20261225, 31415926, 27182818]
N = 40000
H = 0.002
TIMES = [0.1, 1.0, 10.0]
HS = [0.1, 0.5, 1.5]
NCMP = (len(TIMES) + len(HS)) * len(SEEDS)
Z = norm.isf(0.005 / NCMP / 2)


def msd_formula(t):
    return 2 * (t - (1 - np.exp(-t)))


def msd_em_exact(h, t, s0=1.0):
    """オイラー・丸山法の連鎖の E[X_n^2]（X_0 = 0, Var V_0 = s0）を2次モーメントの漸化式で。"""
    n = int(round(t / h))
    xx, xv, vv = 0.0, 0.0, s0
    for _ in range(n):
        xx, xv, vv = (xx + 2 * h * xv + h * h * vv,
                      (1 - h) * (xv + h * vv),
                      (1 - h) ** 2 * vv + 2 * h)
    return xx


def em_underdamped(rng, h, s0=1.0):
    v = rng.standard_normal(N) * np.sqrt(s0)
    x = np.zeros(N)
    out = []
    step = 0
    for t in TIMES:
        n = int(round(t / h))
        while step < n:
            x += h * v
            v *= (1 - h)
            v += np.sqrt(2 * h) * rng.standard_normal(N)
            step += 1
        out.append(x * x)
    return [(q.mean(), q.std(ddof=1) / np.sqrt(N)) for q in out]


def em_ou(rng, h, steps=200):
    y = np.zeros(N)
    for _ in range(steps):
        y = (1 - h) * y + np.sqrt(2 * h) * rng.standard_normal(N)
    var = y.var(ddof=1)
    return var, var * np.sqrt(2 / (N - 1))  # 正規標本の分散の標準誤差


def run(seed):
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(6)]
    e1 = em_underdamped(streams[0], H)
    e2 = [em_ou(streams[1 + i], h) for i, h in enumerate(HS)]
    zero = em_underdamped(streams[4], H, s0=0.0)
    return seed, e1, e2, zero


def main():
    t0 = time.time()
    print("python", platform.python_version(), "numpy", np.__version__, "scipy", scipy.__version__)
    print(f"z = {Z:.3f} (k = {NCMP})")
    ok = True
    for t in TIMES:
        ex, cont = msd_em_exact(H, t), msd_formula(t)
        rel = ex / cont - 1
        print(f"E1 t={t}: formula {cont:.6g}  EM exact {ex:.6g}  rel.bias {rel:+.2e}")
        ok &= abs(rel) <= 0.005
    with ProcessPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(run, SEEDS))
    for seed, e1, e2, zero in results:
        print("seed", seed)
        for t, (m, se) in zip(TIMES, e1):
            ex = msd_em_exact(H, t)
            good = abs(m - ex) <= Z * se and se <= 0.02 * ex
            ok &= bool(good)
            print(f"  E1 t={t}: {m:.5g} ({se:.2g}) dev {(m - ex) / se:+.2f} SE  {'OK' if good else 'NG'}")
        for h, (v, se) in zip(HS, e2):
            ex = 1 / (1 - h / 2)
            good = abs(v - ex) <= Z * se and se <= 0.02 * ex
            ok &= bool(good)
            print(f"  E2 h={h}: {v:.5g} ({se:.2g}) theory {ex:.5g} dev {(v - ex) / se:+.2f} SE  {'OK' if good else 'NG'}")
        for t, (m, se) in zip(TIMES, zero):
            print(f"  [V0=0] t={t}: {m:.5g} ({se:.2g}) exact {msd_em_exact(H, t, 0.0):.5g} vs equilibrium {msd_formula(t):.5g}")
    print("[coarse h=0.5] EM exact / formula:", [round(msd_em_exact(0.5, t) / msd_formula(t), 3) for t in [1.0, 10.0]])
    a2 = (1 - 2.2) ** 2
    print("[theta h=2.2] Var after 50 steps:", f"{2 * 2.2 * (a2 ** 50 - 1) / (a2 - 1):.3g}")
    print(f"elapsed {time.time() - t0:.1f}s  {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
