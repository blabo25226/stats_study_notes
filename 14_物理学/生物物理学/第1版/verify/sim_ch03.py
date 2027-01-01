"""第3章の数値実験。

実験の前に決めた基準：3シード(401,402,403)の平均と理論値の差が、標準誤差の3倍以内で、
かつ標準誤差が理論値の2%以下。失敗条件：どちらかを満たさなければ非0で終わる。

(A) 2部位 Z=1+2x+9x^2, x=1/3。分子を独立にまねて（各部位の付き外れの連続時間の跳び）、
    多数の分子の時刻平均から占有数の分散を測る。理論 E N=1, Var N=0.75（n_H=1.5）。
(B) 校正の反応。酵素1つの跳びの列を多数並列にまねて、正しい基質と誤った基質の生成物を数える。
    f=0.25, a=b=l=1, m=kp=0.5。(B1) 強い駆動（直接の結合なし）、(B2) 駆動なし。
"""
import math
import sys

import numpy as np

SEEDS = (401, 402, 403)


def sim_binding(seed, R=20000, steps=200):
    rng = np.random.default_rng(seed)
    # 状態 0,1,2 は結合数。詳細釣り合いをみたす率：0->1 は 2x, 1->0 は 1, 1->2 は 9x, 2->1 は 2
    x = 1 / 3
    up = np.array([2 * x, 9 * x, 0.0])
    down = np.array([0.0, 1.0, 2.0])
    tot = up + down
    state = np.zeros(R, dtype=np.int64)
    t_int = np.zeros(3)
    for it in range(steps):
        dt = rng.exponential(1.0, R) / tot[state]
        if it >= 40:  # 緩和のぶんは捨てる
            np.add.at(t_int, state, dt)
        goup = rng.random(R) * tot[state] < up[state]
        state = state + np.where(goup, 1, -1)
    p = t_int / t_int.sum()
    N = np.arange(3)
    m = (p * N).sum()
    return (p * N * N).sum() - m * m


def sim_kpr(seed, drive, batches, W=200000, f=0.25):
    rng = np.random.default_rng(seed)
    a = 1.0
    b = 1.0
    m = 0.5
    l = 1.0
    kp = 0.5
    mp = 0.05
    kd = 0.0 if drive else a * m * l / (b * mp)  # Δμ=0 の直接の結合
    mp_used = 0.0 if drive else mp
    # 状態 0:E, 1:Cc, 2:Cc*, 3:Cw, 4:Cw*
    R = np.zeros((5, 6))  # 列：0..4 は行き先、5 は生成（行き先は E）
    for off, C in ((1.0, 1), (1 / f, 3)):
        D = C + 1
        R[0, C] = a
        R[0, D] = kd
        R[C, 0] = b * off
        R[C, D] = m
        R[D, C] = mp_used
        R[D, 0] = l * off
        R[D, 5] = kp
    cum = np.cumsum(R / R.sum(1, keepdims=True), axis=1)
    cnt = np.zeros(2)
    for _ in range(batches):
        state = np.zeros(W, dtype=np.int64)
        active = np.arange(W)
        first = True
        while active.size:
            s = state[active]
            nxt = (rng.random(active.size)[:, None] > cum[s]).sum(1)
            prod = nxt == 5
            cnt[0] += np.count_nonzero(prod & (s == 2))
            cnt[1] += np.count_nonzero(prod & (s == 4))
            nxt[prod] = 0
            state[active] = nxt
            active = active[nxt != 0]
    return cnt[1] / cnt[0]


def theory_kpr(drive, f=0.25):
    a = b = l = 1.0
    m = kp = 0.5
    mp = 0.05
    kd = 0.0 if drive else a * m * l / (b * mp)
    mpu = 0.0 if drive else mp
    Y = lambda bb, ll: (kd * (bb + m) + m * a) / ((mpu + ll + kp) * (bb + m) - m * mpu)
    return Y(b / f, l / f) / Y(b, l)


def judge(name, vals, th):
    mean = float(np.mean(vals))
    se = float(np.std(vals, ddof=1) / math.sqrt(len(vals)))
    ok = abs(mean - th) <= 3 * se and se <= 0.02 * th
    print(f"{name}: theory={th:.5f} mean={mean:.5f} se={se:.5f} {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    ok = True
    ok &= judge("A var N", [sim_binding(s) for s in SEEDS], 0.75)
    ok &= judge("B1 driven eta", [sim_kpr(s, True, 8) for s in SEEDS], theory_kpr(True))
    ok &= judge("B2 equilibrium eta", [sim_kpr(s, False, 8) for s in SEEDS], theory_kpr(False))
    sys.exit(0 if ok else 1)
