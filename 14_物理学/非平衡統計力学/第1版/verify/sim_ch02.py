"""第2章の乱数実験：直接法による3状態の緩和と、2状態の滞在時間。

実行前に固定した条件（結果を見て変えない）：
  (1) 3状態。w12=2, w21=0.5, w23=1, w32=0.3, w31=1.5, w13=0.2 (1/s)。状態1から M=100000 本。
      t=0.2, 0.5, 1, 2 s の各状態の割合を p(0) exp(tQ) と比べる（36個の比較）。
  (2) 2状態。alpha=100, beta=400 (1/s)。直接法の長い道から (閉, 開) の滞在時間を 200000 組。
      平均 1/alpha, 1/beta、1/q より長い割合 exp(-1)、続く閉と開の相関 0 を調べる。
  シード 11, 22, 33（SeedSequence で (1) と (2) を分ける）。
理論値：(1) 行列指数関数、(2) 指数分布。
合格の基準：すべての比較で |推定値 - 理論値| <= 3.9 SE、かつ SE <= 理論値の 2 %（相関は SE <= 0.02）。
  3.9 は、比較 51 個（(1) 36 個、(2) 15 個）に両側確率 0.005/51 を割り当てた値（品質基準 7.3）。
  （結果を見た後の変更：当初の 4 から厳しくした。(2) は閉・開を別々に引く形から、1本の道から切り出す形に直した。
  2状態では行き先が1つに決まるので (2) はプログラムの確認である。）
失敗条件（検出できることの確認、これらは不合格にならなければならない）：
  (A) 行列の向きを逆にした理論値 p(0) exp(t Q^T) と比べる。
  (B) 刻み dt=0.2 s の「確率 w*dt で移る」近似で作った割合を exp(tQ) と比べる。
      （結果を見た後の変更：t=0.5 は刻みの整数倍でないので、(B) の判定は t=0.2, 1, 2 だけにした。）
  (C) 2状態で alpha と beta を取り違えた平均と比べる。
"""
import math
import sys

import numpy as np
from scipy.linalg import expm

M, TS, SEEDS, PAIRS = 100000, (0.2, 0.5, 1.0, 2.0), (11, 22, 33), 200000
W = np.array([[0, 2, 0.2], [0.5, 0, 1], [1.5, 0.3, 0]], float)
Q = W - np.diag(W.sum(1))
P0 = np.array([1.0, 0, 0])
AL, BE = 100.0, 400.0


def direct(rng):
    q = W.sum(1)
    cum = np.cumsum(W / q[:, None], axis=1)
    cum[:, -1] = 1.0
    x, t = np.zeros(M, int), np.zeros(M)
    out = np.full((len(TS), M), -1)
    alive = np.arange(M)
    while alive.size:
        s = x[alive]
        new_t = t[alive] + rng.exponential(1.0, alive.size) / q[s]
        for k, obs in enumerate(TS):
            hit = (t[alive] <= obs) & (new_t > obs)
            out[k, alive[hit]] = s[hit]
        u = rng.random(alive.size)
        x[alive] = (u[:, None] >= cum[s]).sum(1)
        t[alive] = new_t
        alive = alive[new_t <= TS[-1]]
    assert (out >= 0).all()
    return np.stack([np.bincount(o, minlength=3) / M for o in out])


def path2(rng, jumps):
    """2状態の道を1本作り、(閉の滞在時間, 開の滞在時間) を返す。状態 0 が閉。"""
    W2 = np.array([[0, AL], [BE, 0]])
    q = W2.sum(1)
    cum = np.cumsum(W2 / q[:, None], axis=1)
    e, u = rng.exponential(1.0, jumps), rng.random(jumps)
    states, times = np.empty(jumps, int), np.empty(jumps)
    x, t = 0, 0.0
    for i in range(jumps):
        states[i] = x
        t += e[i] / q[x]
        times[i] = t
        x = int(np.searchsorted(cum[x], u[i], side="right"))
    stay = np.diff(times, prepend=0.0)
    return stay[states == 0], stay[states == 1]


def coarse(rng, dt=0.2):
    P = np.eye(3) + dt * Q
    cum = np.cumsum(P, axis=1)
    cum[:, -1] = 1.0
    x, res, step = np.zeros(M, int), [], 0
    for obs in TS:
        n = max(1, round(obs / dt))  # 0.5 s は 2 歩（0.4 s）になる
        while step < n:
            x = (rng.random(M)[:, None] >= cum[x]).sum(1)
            step += 1
        res.append(np.bincount(x, minlength=3) / M)
    return np.stack(res)


ok = True
Z = 3.9
th = np.stack([P0 @ expm(Q * t) for t in TS])
wrong = np.stack([P0 @ expm(Q.T * t) for t in TS])
se = np.sqrt(th * (1 - th) / M)
assert np.all(se <= 0.02 * th), (se / th).max()
for seed in SEEDS:
    s1, s2 = np.random.SeedSequence(seed).spawn(2)
    r1, r2 = np.random.default_rng(s1), np.random.default_rng(s2)
    est = direct(r1)
    z = np.abs(est - th) / se
    za = np.abs(est - wrong) / se
    zb = (np.abs(coarse(r1) - th) / se)[[0, 2, 3]]  # 刻みの整数倍の時刻だけ
    a = z.max() <= Z
    fa, fb = za.max() > Z, zb.max() > Z
    ok &= a and fa and fb
    print(f"seed {seed} relax: max z={z.max():.2f} max relSE={(se / th).max():.4f} "
          f"wrong-Q z={za.max():.0f} coarse z={zb.max():.0f} {'ok' if a and fa and fb else 'NG'}")
    closed, opened = path2(r2, 2 * PAIRS)
    assert closed.size == opened.size == PAIRS
    e1 = math.exp(-1)
    for name, val, truth, sd in (
        ("mean closed", closed.mean(), 1 / AL, (1 / AL) / math.sqrt(PAIRS)),
        ("mean open", opened.mean(), 1 / BE, (1 / BE) / math.sqrt(PAIRS)),
        ("tail closed", np.mean(closed > 1 / AL), e1, math.sqrt(e1 * (1 - e1) / PAIRS)),
        ("tail open", np.mean(opened > 1 / BE), e1, math.sqrt(e1 * (1 - e1) / PAIRS)),
    ):
        zz = abs(val - truth) / sd
        good = zz <= Z and sd <= 0.02 * truth
        ok &= good
        print(f"seed {seed} {name}: {val:.6g} th={truth:.6g} z={zz:.2f} {'ok' if good else 'NG'}")
    corr = float(np.corrcoef(closed, opened)[0, 1])
    zc = abs(corr) * math.sqrt(PAIRS)
    swapped = abs(closed.mean() - 1 / BE) / ((1 / BE) / math.sqrt(PAIRS))
    ok &= zc <= Z and swapped > Z
    print(f"seed {seed} corr={corr:+.4f} z={zc:.2f} swapped-rate z={swapped:.0f}")
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
