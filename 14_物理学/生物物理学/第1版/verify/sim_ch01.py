"""PH12 第1章の乱数実験（直接法の模擬実験）。

目的: (A) 命題「球からの平均脱出時間」 E tau = (R^2-|x|^2)/(2dD) を d=1,2,3 で確かめる。
      (B) 溶液の一部の分子数: 独立な位置なら分散=平均、2個ずつ固まると分散=2*平均。
事前に固定する条件（結果を見る前に書いた）:
  シード 101, 202, 303（独立）。
  (A) R=1, D=1, 出発点は中心。時間刻み dt=4e-4、粒子数 20000/シード。
      オイラー法は境界の通過を見落として時間を長く見積もるので、判定の半径を
      R - 0.5826*sqrt(2 D dt)（Broadie, Glasserman, Kou の連続性補正）に置く。
      合格: 3シードの平均と理論値 1/(2d) の差が、標準誤差の3倍 + 理論値の1% 以内。
  (B) 全体の体積 1 に M=2000 個、部分の体積 0.003（平均6個）、反復 20000 回/シード。
      二量体は、部分の境界をまたぐ対を無視するモデル（対の位置1点で判定）。
      合格: 平均と 6 の差が 0.15 未満。分散/平均が、独立で 1（反復20000は相対0.05以内、
      位置から直接数える反復2000は相対0.15以内）、二量体で 2（反復2000、相対0.15以内）。
失敗条件: dt を大きくしたり補正を外したりすると (A) は数%ずれる。
"""
import platform
import time

import numpy as np

t0 = time.time()
print("python", platform.python_version(), "numpy", np.__version__)
SEEDS = (101, 202, 303)


def exit_time(d, seed, n=20000, dt=4e-4, R=1.0, D=1.0, corr=0.5826):
    rng = np.random.default_rng(seed)
    Rc2 = (R - corr * np.sqrt(2 * D * dt)) ** 2
    x = np.zeros((n, d))
    alive = np.arange(n)
    t = np.zeros(n)
    k = 0
    while alive.size:
        k += 1
        x += np.sqrt(2 * D * dt) * rng.standard_normal(x.shape)
        out = (x * x).sum(axis=1) >= Rc2
        t[alive[out]] = k * dt
        alive, x = alive[~out], x[~out]
    return t.mean(), t.std(ddof=1) / np.sqrt(n)


for d in (1, 2, 3):
    res = [exit_time(d, s) for s in SEEDS]
    m = np.mean([r[0] for r in res])
    se = np.sqrt(sum(r[1] ** 2 for r in res)) / len(res)
    th = 1 / (2 * d)
    ok = abs(m - th) <= 3 * se + 0.01 * th
    print(f"(A) d={d}: mean={m:.4f} se={se:.4f} theory={th:.4f} per-seed={[round(float(r[0]), 4) for r in res]} {'OK' if ok else 'NG'}")
    assert ok

# 失敗条件の確認: 補正を外すと、平均の時間が理論値より数%長く出る
for d in (1, 2, 3):
    m = np.mean([exit_time(d, s, corr=0.0)[0] for s in SEEDS])
    print(f"(A, no correction) d={d}: mean={m:.4f} excess={(m * 2 * d - 1) * 100:.2f}%")
    assert 0.02 < m * 2 * d - 1 < 0.06

V, M, REP = 0.003, 2000, 20000
for seed in SEEDS:
    rng = np.random.default_rng(seed)
    n_ind = rng.binomial(M, V, size=REP)  # 一様で独立な位置は二項分布（比較のため下で位置からも数える）
    # 位置から直接数える（最初の2000反復）
    pos = rng.random((2000, M))
    direct = (pos < V).sum(axis=1)
    pairs = rng.random((REP // 10, M // 2))
    dimer = 2 * (pairs < V).sum(axis=1)
    for name, a, mean_th, ratio in (("indep", n_ind, 6, 1), ("direct", direct, 6, 1), ("dimer", dimer, 6, 2)):
        mean, r = a.mean(), a.var(ddof=1) / a.mean()
        tol = 0.05 if a.size >= 20000 else 0.15
        ok = abs(mean - mean_th) < 0.15 and abs(r - ratio) < tol * ratio
        print(f"(B) seed={seed} {name:6s} n={a.size} mean={mean:.3f} var/mean={r:.3f} {'OK' if ok else 'NG'}")
        assert ok

print(f"all simulations passed, {time.time() - t0:.1f} s")
