"""第1章の乱数実験：環の模型で、印を独立に置いたときの m(t) の平均と分散（定理の確かめ）。

実行前に固定した条件（結果を見て変えない）：
  N=1000、mu=0.1（g=0.8）、すべて白から出発、t = 1, 5, 10, 20、
  配置の数 R=4000、シード 11, 22, 33。
理論値：E m(t) = g^t、Var m(t) = (1/N) sum_{|d|<t} (g^{2|d|} - g^{2t})（定理の等号の場合）。
合格の基準：
  (a) 各シード・各 t で |標本平均 - g^t| <= 4 * sqrt(理論分散/R)
  (b) |標本分散/理論分散 - 1| <= 0.10
  (c) 系（典型性）の確率の上界（delta=0.1, T=20）を、割合 max_{t<=20} |m-g^t| >= 0.1 が超えない
（実行後の注記：N=1000 では (c) の上界が1を超えるため、(c) は何も確かめていない。条件は変えていない。）
失敗条件（検出できることの確認）：誤った理論値 g_bad = 1 - mu を使うと (a) は不合格にならなければならない。
"""
import math
import sys

import numpy as np

N, mu, R, TS, SEEDS = 1000, 0.1, 4000, (1, 5, 10, 20), (11, 22, 33)
g = 1 - 2 * mu
var_th = {t: sum(g ** (2 * abs(d)) - g ** (2 * t) for d in range(-t + 1, t)) / N for t in TS}
bound = 20 * (1 + g * g) / (1 - g * g) / (N * 0.01)

ok = True
for seed in SEEDS:
    rng = np.random.default_rng(seed)
    eps = np.where(rng.random((R, N)) < mu, -1, 1).astype(np.int8)
    eta = np.ones((R, N), dtype=np.int8)
    worst = np.zeros(R)
    for t in range(1, max(TS) + 1):
        eta = np.roll(eps * eta, 1, axis=1)
        m = eta.mean(axis=1, dtype=np.float64)
        worst = np.maximum(worst, np.abs(m - g**t))
        if t in TS:
            se = math.sqrt(var_th[t] / R)
            z = (m.mean() - g**t) / se
            ratio = m.var(ddof=1) / var_th[t]
            bad_z = (m.mean() - (1 - mu) ** t) / se
            a, b, f = abs(z) <= 4, abs(ratio - 1) <= 0.10, abs(bad_z) > 4
            ok &= a and b and f
            print(f"seed {seed} t={t:2d} mean={m.mean():+.5f} th={g**t:+.5f} se={se:.5f} z={z:+.2f} "
                  f"var ratio={ratio:.3f} wrong-theory z={bad_z:+.0f} {'ok' if a and b and f else 'NG'}")
    frac = float(np.mean(worst >= 0.1))
    print(f"seed {seed} P(max dev>=0.1)={frac:.4f} bound={bound:.3f}")
    ok &= frac <= bound
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
