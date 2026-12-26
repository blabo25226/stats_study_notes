"""第2章の数値実験（乱数）。証明の代わりではない。

実行の前に固定した設定
  シード 301, 302, 303（SeedSequence(seed) から実験ごとに子を作る）
  合否: |3シードの平均 - 理論値| <= 3*標準誤差 かつ 標準誤差 <= 理論値の2%（標準誤差は各シードの推定の標準誤差から合成）
        （はじめは理論値の3%の余裕があった。検証の指摘を受け、結果を見た後で厳しくした）
  (A) 吸収して数える球: D=r0=c=1。時刻(0,1]に吸収される数の平均。理論 4*pi*(1+2/sqrt(pi))。
      出発点は球殻 0<r-1<7 に重みつきで置く。刻み 1/200、刻みの間の通過は平面の橋で補正。各シード 200000 本。
  (B) 受容体1つ: k+c=k-=1、T=200、各シード4000回。濃度の推定の相対分散。
      時間平均 c=p/(1-p) の理論 2/(k+c(1-p)T)=0.02、空き時間の最尤の理論 1/(k+c(1-p)T)=0.01。
  (C) DNAの探索: 格子（幅0.5）の連続時間酔歩。D1=1, tau1=9, tau3=4, L=60。各シード3000回。
      理論は定理の式 (1-eta)(tau1+tau3)/eta, eta=(2l/L)tanh(L/(2l))。
  失敗条件: (A)で補正を外す（通過の見落とし）と小さく出るはず。
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SEEDS = (301, 302, 303)


def sim_absorb(rng, n=200_000, steps=200, bridge=True):
    dt = 1.0 / steps
    s0 = 7.0 * rng.random(n)
    w = 7.0 * 4 * np.pi * (1 + s0) ** 2
    pos = np.zeros((n, 3))
    pos[:, 0] = 1 + s0
    d = s0.copy()
    alive = np.arange(n)
    total = np.zeros(n)
    for _ in range(steps):
        pos += np.sqrt(2 * dt) * rng.standard_normal(pos.shape)
        d_new = np.sqrt((pos * pos).sum(1)) - 1
        hit = d_new <= 0
        if bridge:
            hit |= rng.random(len(d)) < np.exp(-np.clip(d * d_new, 0, None) / dt)
        total[alive[hit]] = w[alive[hit]]
        keep = ~hit
        alive, pos, d = alive[keep], pos[keep], d_new[keep]
    return total.mean(), total.std(ddof=1) / np.sqrt(n)


def sim_receptor(rng, reps=4000, T=200.0, a=1.0, b=1.0):
    n = int(T * 1.5) + 100
    start_bound = rng.random(reps) < a / (a + b)
    U = rng.exponential(1 / a, (reps, n))
    B = rng.exponential(1 / b, (reps, n))
    B[~start_bound, 0] = 0.0          # 空きから始める試行は最初の塞がりを0にする
    seq = np.empty((reps, 2 * n))
    seq[:, 0::2], seq[:, 1::2] = B, U  # 塞がり, 空き, ... の順
    ends = np.cumsum(seq, axis=1)
    assert ends[:, -1].min() > T
    starts = ends - seq
    clipped = np.clip(np.minimum(ends, T) - starts, 0, None)
    bound = clipped[:, 0::2].sum(1)
    empty = clipped[:, 1::2].sum(1)
    n_bind = (ends[:, 1::2] < T).sum(1)  # 空きが終わった回数 = 結合の回数
    p = bound / T
    c_avg = b * p / (a * (1 - p))       # 真の c=1
    c_ml = n_bind / (a * empty)
    out = []
    for x in (c_avg, c_ml):
        v = x.var(ddof=1)
        mu4 = ((x - x.mean()) ** 4).mean()
        out.append((v, np.sqrt((mu4 - v * v) / reps)))
    return out


def sim_search(rng, reps=3000, D1=1.0, tau1=9.0, tau3=4.0, L=60.0, h=0.5):
    M = int(round(L / h))
    hop = 2 * D1 / h**2
    total = hop + 1 / tau1
    pos = rng.integers(0, M, reps)
    t = np.zeros(reps)
    alive = np.flatnonzero(pos != 0)
    while alive.size:
        t[alive] += rng.exponential(1 / total, alive.size)
        off = rng.random(alive.size) < (1 / tau1) / total
        mv = alive[~off]
        pos[mv] = (pos[mv] + 2 * rng.integers(0, 2, mv.size) - 1) % M
        jp = alive[off]
        t[jp] += rng.exponential(tau3, jp.size)
        pos[jp] = rng.integers(0, M, jp.size)
        alive = alive[pos[alive] != 0]
    return t.mean(), t.std(ddof=1) / np.sqrt(reps)


def one(seed):
    s = np.random.SeedSequence(seed).spawn(4)
    a = sim_absorb(np.random.default_rng(s[0]))
    r = sim_receptor(np.random.default_rng(s[1]))
    d = sim_search(np.random.default_rng(s[2]))
    nb = sim_absorb(np.random.default_rng(s[3]), bridge=False)
    return a, r[0], r[1], d, nb


def main():
    with ProcessPoolExecutor(3) as ex:
        res = list(ex.map(one, SEEDS))
    eta = 2 * 3.0 / 60 * np.tanh(60 / 6.0)
    theory = [("A", 4 * np.pi * (1 + 2 / np.sqrt(np.pi))), ("B_avg", 0.02), ("B_ml", 0.01),
              ("C", (1 - eta) * 13.0 / eta), ("A_nobridge", None)]
    ok = True
    for i, (name, th) in enumerate(theory):
        vals = [r[i][0] for r in res]
        se = np.sqrt(sum(r[i][1] ** 2 for r in res)) / 3
        mean = np.mean(vals)
        if th is None:
            print(f"{name}: seeds {[round(float(v), 4) for v in vals]} mean {mean:.4f} se {se:.4f}")
            continue
        passed = abs(mean - th) <= 3 * se and se <= 0.02 * th
        ok &= bool(passed)
        print(f"{name}: theory {th:.5f} seeds {[round(float(v), 5) for v in vals]} mean {mean:.5f} se {se:.5f} {'pass' if passed else 'FAIL'}")
    print("numpy", np.__version__, "python", sys.version.split()[0])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
