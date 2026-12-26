"""第3章3.9節の乱数実験。3状態の輪を、直接法で作る。

実行の前に固定した条件（結果を見て変えない）
- モデル: 状態0,1,2の輪。右回り(x -> x+1 mod 3)の率 a、左回りの率 b (1/s)。
    回る系     a=2.5, b=0.5
    行き来する系 a=1.5, b=1.5     （どちらも出ていく率の合計は3）
- 初期状態は一様（定常分布）。1本の長さ T=4 s、1シードあたり 40000 本。
- シードは 20261, 20262, 20263 の3個。
- 測る量と理論値
    (1) 状態0にいた時間の割合: 1/3
    (2) 正味の跳びの数が増える速さ (右回りの跳び - 左回りの跳び)/T: a-b
    (3) tau=0.5 s の非対称 Delta_12 = P(X_0=0, X_tau=1) - P(X_0=1, X_tau=0):
        2/(3*sqrt(3)) * exp(-3(a+b)tau/2) * sin(sqrt(3)(a-b)tau/2)
- 合格: すべてのシード・系・量で |推定値 - 理論値| <= 3 * 標準誤差（標本は本ごとで独立）。
- 失敗の条件: 1つでも外れる。用意した飛びの回数の上限を超える本がある。
"""
import sys
import numpy as np

M, T, TAU, KMAX = 40000, 4.0, 0.5, 60
MODELS = {"cycle": (2.5, 0.5), "back-and-forth": (1.5, 1.5)}


def run(a, b, seed):
    rng = np.random.default_rng(seed)
    x0 = rng.integers(0, 3, M)
    t = np.cumsum(rng.exponential(1 / (a + b), (M, KMAX)), axis=1)
    assert np.all(t[:, -1] > T), "KMAX too small"
    step = np.where(rng.random((M, KMAX)) < a / (a + b), 1, -1)
    state = np.concatenate([x0[:, None], x0[:, None] + np.cumsum(step, axis=1)], axis=1) % 3
    start = np.concatenate([np.zeros((M, 1)), t], axis=1)
    end = np.concatenate([t, np.full((M, 1), np.inf)], axis=1)
    dur = np.clip(np.minimum(end, T) - np.minimum(start, T), 0, None)
    occ = (dur * (state == 0)).sum(axis=1) / T
    net = (step * (t <= T)).sum(axis=1) / T
    xt = state[np.arange(M), (t <= TAU).sum(axis=1)]
    asym = ((x0 == 0) & (xt == 1)).astype(float) - ((x0 == 1) & (xt == 0))
    return occ, net, asym


def theory(a, b):
    A = 2 / (3 * np.sqrt(3)) * np.exp(-1.5 * (a + b) * TAU) * np.sin(np.sqrt(3) / 2 * (a - b) * TAU)
    return 1 / 3, a - b, A


fail = 0
for seed in (20261, 20262, 20263):
    for name, (a, b) in MODELS.items():
        for label, v, th in zip(("occupancy0", "net_rate", "asym"), run(a, b, seed), theory(a, b)):
            m, se = v.mean(), v.std(ddof=1) / np.sqrt(M)
            z = (m - th) / se
            fail += abs(z) > 3
            print(f"{seed} {name:15s} {label:10s} est={m:+.5f} se={se:.5f} theory={th:+.5f} z={z:+.2f}")
print("PASS" if not fail else f"FAIL {fail}")
sys.exit(1 if fail else 0)
