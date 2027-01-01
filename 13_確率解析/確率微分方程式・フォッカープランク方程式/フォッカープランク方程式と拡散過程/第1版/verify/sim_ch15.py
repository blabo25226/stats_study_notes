"""粒子法（オイラー・丸山法）と有限体積法の比較。

以下は実行の前に決めた（結果を見て変えない）。
  対象   : dX = -X dt + dW, X_0 = 1, T = 1 で q = P(X_T > 1/2)
  シード : 20261226（刻みごとに SeedSequence.spawn で独立な列）
  反復数 : 経路 M = 400000 本、刻み h = 0.2, 0.1, 0.05
  標準誤差: sqrt(q_h (1 - q_h) / M)（q_h はオイラー近似の厳密な確率）
  誤差の分け方: 離散化誤差 q_h - q は正規分布から厳密に計算し、統計誤差は 推定値 - q_h
  合格   : 3つの刻みすべてで |推定値 - q_h| <= 3.5 * 標準誤差

後から足した出力（合格の基準と乱数の列は変えていない）
  95%信頼区間（推定値 +- 1.96 * 標準誤差）と、厳密な離散化誤差の4段階（h=0.025 を追加）の回帰。
"""
import pathlib
import sys

import numpy as np
from scipy.special import ndtr

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fv_ch15 import march, operator  # noqa: E402

SEED, M, HS, T, X0, C = 20261226, 400_000, (0.2, 0.1, 0.05), 1.0, 1.0, 0.5
mean, var = X0 * np.exp(-T), (1 - np.exp(-2 * T)) / 2
q = ndtr((mean - C) / np.sqrt(var))
print(f"q = {q:.6f}")
ok = True
for h, ss in zip(HS, np.random.SeedSequence(SEED).spawn(len(HS))):
    rng = np.random.default_rng(ss)
    n = round(T / h)
    x = np.full(M, X0)
    for _ in range(n):
        x += -x * h + np.sqrt(h) * rng.standard_normal(M)
    mh = X0 * (1 - h) ** n
    vh = h * sum((1 - h) ** (2 * k) for k in range(n))
    qh = ndtr((mh - C) / np.sqrt(vh))
    est, se = np.mean(x > C), np.sqrt(qh * (1 - qh) / M)
    passed = abs(est - qh) <= 3.5 * se
    ok &= passed
    lo, hi = est - 1.96 * se, est + 1.96 * se
    print(f"h={h}: est={est:.6f} q_h={qh:.6f} disc={qh - q:+.6f} stat={est - qh:+.6f} se={se:.6f} {passed}"
          f" ci95=[{lo:.4f}, {hi:.4f}] q_h_in_ci={bool(lo <= qh <= hi)}")


def bias(h):  # オイラー近似の厳密な離散化誤差
    n = round(T / h)
    mh = X0 * (1 - h) ** n
    vh = h * sum((1 - h) ** (2 * k) for k in range(n))
    return ndtr((mh - C) / np.sqrt(vh)) - q


hs4 = [0.2, 0.1, 0.05, 0.025]
bs = [abs(bias(h)) for h in hs4]
order = np.polyfit(np.log(hs4), np.log(bs), 1)[0]
print(f"bias at h=0.025: {bias(0.025):+.6f}  slope over 4 levels: {order:.4f}")
ok &= abs(order - 1) <= 0.15

# 有限体積法（[-6, 6]、x = 1/2 がセルの面になる格子）。乱数は使わない
for N in (120, 240):
    x, dx, Q, out, k = operator(lambda y: y**2, lambda y: 0.5, -6, 6, N, "sg")
    t0 = 0.2
    m0, v0 = X0 * np.exp(-t0), (1 - np.exp(-2 * t0)) / 2
    P = np.exp(-(x - m0) ** 2 / (2 * v0)) / np.sqrt(2 * np.pi * v0)
    P = march(Q, P, (T - t0) / 800, 800, 0.5)
    qf = dx * P[x > C].sum()
    print(f"FV N={N}: q={qf:.6f} err={qf - q:+.6f}")
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
