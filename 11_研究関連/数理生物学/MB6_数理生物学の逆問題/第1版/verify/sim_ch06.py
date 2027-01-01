"""第6章の数値実験：移入死滅過程で、厳密・擬似周辺・ABC の事後分布を比べる。

【目的】尤度が厳密に計算できるモデルで、尤度を使わない方法と不偏推定量を使う方法が、
どの分布を標本にしているかを確かめる。
【モデル】X は移入死滅過程（移入の率 k は未知、死滅の率 delta=1、X_0=0）。
時刻 i=1..10 に Y_i | X_i ~ Bin(X_i, q=0.7)（独立）。事前分布は k ~ U(0,30)。
データは k=10 で1回だけ作って固定した（下の Y）。
【理論値】前向きアルゴリズム（状態を 0..M に打ち切る）で尤度を計算し、k の格子で事後分布を作る。
ABC の目標も同じく厳密に計算する。
【方法】(A) 擬似周辺法（多項の再標本化を毎回する粒子フィルタ、粒子数 100 と 10）。
(B) 比較：現在の値の推定量を毎回作り直す方法（粒子数 10）。(C) 棄却法 ABC：要約 S=sum Y_i、
許容幅 0 と 20。(D) 要約を最後の観測 Y_10 だけにした場合は、厳密な目標の計算のみ。
【シード】20261231, 4096, 777（SeedSequence から方法ごとに独立な流れを作る）。
【反復数】(A)N=100: 連鎖64本×(捨てる500+残す1500)。N=10: 64本×(500+3000)。(B): 64本×(500+1500)。
(C): 模擬 4,000,000 回。
【誤差】MCMC の事後平均の標準誤差は、独立な64本の連鎖の平均の散らばりから作る。
ABC は採用した標本の標準偏差 / sqrt(採用数)。
【合否の基準（実行の前に固定）】各シードで
 C1: (A) N=100 と N=10 の事後平均と理論値の差が 3SE 以下で、SE <= 0.1×理論の事後標準偏差。
 C2: (A) の事後標準偏差 / 理論値 が [0.9, 1.1]。
 C3: (C) の2つの許容幅で、平均の差が 3SE 以下、標準偏差の比が [0.95, 1.05]、採用数 2000 以上。
【失敗条件（予想。外れたら記録して本文に反映する）】
 F1: (B) の事後標準偏差 / 理論値 が 1.1 より大きい。
 F2: (D) の事後標準偏差が、全データの事後標準偏差の 1.5 倍以上。
不一致（C1〜C3 のどれか）なら非0で終わる。
"""
import sys
from multiprocessing import Pool

import numpy as np
from scipy.stats import binom, poisson

Q, T, S = 0.7, 10, float(np.exp(-1.0))
Y = np.array([4, 7, 5, 8, 6, 9, 7, 5, 8, 7])
KMAX, M = 30.0, 90
SEEDS = [20261231, 4096, 777]


def grid(n=600):
    return (np.arange(n) + 0.5) * KMAX / n


def trans(k):
    """P[x, x'] : 生き残り Bin(x, s) と新しい分子 Po(k(1-s)) の和。"""
    x = np.arange(M + 1)
    B = binom.pmf(x[None, :], x[:, None], S)
    a = poisson.pmf(x, k * (1 - S))
    A = np.zeros((M + 1, M + 1))
    for j in range(M + 1):
        A[j, j:] = a[: M + 1 - j]
    return B @ A


def exact_all():
    """全データの尤度と、要約 S の確率（許容幅0と20）を k の格子で返す。"""
    ks = grid()
    x = np.arange(M + 1)
    sobs = int(Y.sum())
    smax = sobs + 20
    E = binom.pmf(np.arange(smax + 1)[:, None], x[None, :], Q)  # E[y, x]
    L, L0, L20 = [], [], []
    for k in ks:
        P = trans(k)
        a = np.zeros(M + 1)
        a[0] = 1.0
        for y in Y:
            a = (a @ P) * E[y]
        L.append(a.sum())
        F = np.zeros((smax + 1, M + 1))  # F[s, x] = P(S_i = s, X_i = x)
        F[0, 0] = 1.0
        for _ in range(T):
            G = F @ P
            F = np.zeros_like(G)
            for y in range(smax + 1):
                w = E[y]
                if w.max() < 1e-18:
                    continue
                F[y:] += G[: smax + 1 - y] * w
        ps = F.sum(axis=1)
        L0.append(ps[sobs])
        L20.append(ps[max(sobs - 20, 0): sobs + 21].sum())
    return ks, np.array(L), np.array(L0), np.array(L20)


def moments(ks, w):
    p = w / w.sum()
    m = float(np.sum(ks * p))
    return m, float(np.sqrt(np.sum((ks - m) ** 2 * p)))


def pf(rng, k, N, E):
    """k は長さ C の配列。各要素について粒子フィルタの尤度推定量を返す。"""
    C = k.size
    X = np.zeros((C, N), dtype=np.int64)
    W = np.full((C, N), 1.0)
    L = np.ones(C)
    off = np.arange(C)[:, None]
    for y in Y:
        tot = W.sum(axis=1, keepdims=True)
        dead = tot[:, 0] <= 0
        P = np.where(dead[:, None], 1.0 / N, W / np.where(dead[:, None], 1.0, tot))
        cdf = np.cumsum(P, axis=1)
        cdf[:, -1] = 1.0
        u = rng.random((C, N))
        idx = np.searchsorted((cdf + off).ravel(), (u + off).ravel(), side="right")
        Xa = X.ravel()[np.minimum(idx, C * N - 1)].reshape(C, N)
        X = rng.binomial(Xa, S) + rng.poisson(k[:, None] * (1 - S), size=(C, N))
        W = E[y][np.minimum(X, E.shape[1] - 1)]
        L *= W.mean(axis=1)
    return L


def mcmc(rng, N, burn, keep, recompute, C=64, step=1.6):
    E = binom.pmf(np.arange(Y.max() + 1)[:, None], np.arange(200)[None, :], Q)
    k = rng.uniform(5, 15, C)
    L = pf(rng, k, N, E)
    acc = np.zeros(C)
    out = np.empty((keep, C))
    for it in range(burn + keep):
        kp = k + step * rng.standard_normal(C)
        inside = (kp > 0) & (kp < KMAX)
        Lp = pf(rng, np.where(inside, kp, k), N, E)
        Lp = np.where(inside, Lp, 0.0)
        if recompute:
            L = pf(rng, k, N, E)
        ok = (rng.random(C) * L < Lp) | ((L <= 0) & inside)
        k = np.where(ok, kp, k)
        L = np.where(ok, Lp, L)
        if it >= burn:
            out[it - burn] = k
            acc += ok
    means = out.mean(axis=0)
    return (float(out.mean()), float(out.std()),
            float(means.std(ddof=1) / np.sqrt(C)), float(acc.mean() / keep))


def abc(rng, nsim=4_000_000, batch=500_000):
    sobs = int(Y.sum())
    res = {0: [], 20: []}
    for _ in range(nsim // batch):
        k = rng.uniform(0, KMAX, batch)
        lam = k * (1 - S)
        X = np.zeros(batch, dtype=np.int64)
        tot = np.zeros(batch, dtype=np.int64)
        for _i in range(T):
            X = rng.binomial(X, S) + rng.poisson(lam)
            tot += rng.binomial(X, Q)
        for eps in res:
            res[eps].append(k[np.abs(tot - sobs) <= eps])
    return {e: np.concatenate(v) for e, v in res.items()}


def run_task(job):
    seed, i = job
    r = np.random.default_rng(np.random.SeedSequence(seed).spawn(4)[i])
    if i == 3:
        a = abc(r)
        return {f"abc{e}": (float(v.mean()), float(v.std()), float(v.std() / np.sqrt(v.size)), v.size)
                for e, v in a.items()}
    name, N, keep, recompute = [("pm100", 100, 1500, False), ("pm10", 10, 3000, False),
                                ("re10", 10, 1500, True)][i]
    return {name: mcmc(r, N, 500, keep, recompute)}


def main():
    print("numpy", np.__version__, "Y", Y.tolist(), "sum", int(Y.sum()))
    ks, L, L0, L20 = exact_all()
    full = moments(ks, L)
    t0 = moments(ks, L0)
    t20 = moments(ks, L20)
    last = moments(ks, poisson.pmf(Y[-1], Q * ks * (1 - S ** T)))
    print("exact full mean/sd %.4f %.4f" % full)
    print("exact ABC eps=0 %.4f %.4f ; eps=20 %.4f %.4f" % (*t0, *t20))
    print("exact last-obs-only %.4f %.4f" % last)
    print("trunc tail", float(poisson.sf(M, KMAX)))
    bad = []
    jobs = [(seed, i) for seed in SEEDS for i in range(4)]
    with Pool(len(jobs)) as pool:
        parts = pool.map(run_task, jobs, chunksize=1)
    for seed in SEEDS:
        o = {}
        for job, part in zip(jobs, parts):
            if job[0] == seed:
                o.update(part)
        print("seed", seed)
        for key in ("pm100", "pm10", "re10"):
            m, sd, se, acc = o[key]
            print("  %-6s mean %.4f sd %.4f se %.4f acc %.3f z %.2f sdratio %.3f"
                  % (key, m, sd, se, acc, (m - full[0]) / se, sd / full[1]))
            if key != "re10":
                if not (abs(m - full[0]) <= 3 * se and se <= 0.1 * full[1]):
                    bad.append((seed, key, "C1"))
                if not 0.9 <= sd / full[1] <= 1.1:
                    bad.append((seed, key, "C2"))
        for e, tgt in ((0, t0), (20, t20)):
            m, sd, se, n = o[f"abc{e}"]
            print("  abc%-3d mean %.4f sd %.4f se %.4f n %d z %.2f sdratio %.3f"
                  % (e, m, sd, se, n, (m - tgt[0]) / se, sd / tgt[1]))
            if not (abs(m - tgt[0]) <= 3 * se and 0.95 <= sd / tgt[1] <= 1.05 and n >= 2000):
                bad.append((seed, f"abc{e}", "C3"))
        print("  F1", o["re10"][1] / full[1] > 1.1)
    print("F2", last[1] >= 1.5 * full[1], last[1] / full[1])
    if bad:
        print("FAIL", bad)
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
