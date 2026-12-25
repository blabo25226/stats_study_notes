"""第2章の乱数実験。本文の表2.5（tab:02-sim）の理論値と、演習 B1・C2 の値を比べる。

演習 B1（n=7、r=3、lambda=1: E[lambda W - r]=0、E[(lambda W - r)^2]=r）と
演習 C2（p=0.3、lambda=1: E[M(inf)]=0、E[M(inf)^2]=2-p）の4件は、独立検証の後に追加した。
追加分の乱数は各分割の最後に引くので、表の値は追加の前と変わらない。

実行前に固定した条件（結果を見た後に変えない）:
  シード         20261226（numpy の SeedSequence から項目ごと・分割ごとに分ける）
  反復数         1項目あたり 400,000（50,000 を8回に分ける）
  個体数         n = 20（Type II は n = 20、r = 10）
  比べる量の数   k = 出力する件数（実行時に数える）
  合否           |推定値 - 理論値| <= z * SE を全件でみたせば合格。
                 z は両側確率 0.005 / k の正規分布の点（ボンフェローニ）。
  分解能         SE <= 0.02 * max(|理論値|, 1)
不合格があれば非0で終わる。
"""
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from statistics import NormalDist

import numpy as np

SEED = 20261226
CHUNK = 50_000
NCHUNK = 8
N_SUBJ = 20


def draw(args):
    seq, size = args
    rng = np.random.default_rng(seq)
    n = N_SUBJ
    out = {}

    # 1. 独立打ち切り  T~Exp(1), C~Exp(0.5), t=1
    T = rng.exponential(size=(size, n))
    C = rng.exponential(scale=2.0, size=(size, n))
    Tt = np.minimum(T, C)
    M = ((Tt <= 1) & (T <= C)).sum(1) - np.minimum(Tt, 1).sum(1)
    out["indep mean M/n"] = (M / n, 0.0)
    out["indep M^2/n"] = (M ** 2 / n, (1 - np.exp(-1.5)) / 1.5)

    # 2. 依存打ち切り  Z~Ga(1,1), T,C | Z ~ Exp(Z), t=1
    Z = rng.gamma(1.0, 1.0, size=(size, n))
    T = rng.exponential(size=(size, n)) / Z
    C = rng.exponential(size=(size, n)) / Z
    Tt = np.minimum(T, C)
    ev = ((Tt <= 1) & (T <= C)).sum(1)
    u = np.minimum(Tt, 1)
    # 母集団の mu = 1/(1+t) を使う（補償過程ではない）
    M_mu = ev - np.log1p(u).sum(1)
    out["dep mean (mu)"] = (M_mu / n, 1 / 3 - np.log(1.5))
    # 観測ハザード lambda# = 1/(1+2t)
    M_cr = ev - (0.5 * np.log1p(2 * u)).sum(1)
    out["dep mean (crude)"] = (M_cr / n, 0.0)
    out["dep M^2/n (crude)"] = (M_cr ** 2 / n, 1 / 3)

    # 3. Type II  n=20, r=10, lambda=1:  M(inf) = r - W
    r = 10
    T = np.sort(rng.exponential(size=(size, n)), axis=1)
    W = T[:, :r].sum(1) + (n - r) * T[:, r - 1]
    out["typeII mean"] = (r - W, 0.0)
    out["typeII M^2"] = ((r - W) ** 2, float(r))

    # 4. 左切断  L=0.5, t=2  （T>L の条件のもと T = L + Exp(1)）
    L = 0.5
    T = L + rng.exponential(size=(size, n))
    M = (T <= 2).sum(1) - (np.minimum(T, 2) - L).sum(1)
    out["trunc mean M/n"] = (M / n, 0.0)
    out["trunc M^2/n"] = (M ** 2 / n, 1 - np.exp(-1.5))

    # 5. 尤度比  T~Exp(1), tau=1, r=2 （1人）
    T = rng.exponential(size=size)
    Lr = np.where(T <= 1, 2 * np.exp(-np.minimum(T, 1)), np.exp(-1.0))
    out["LR E[L]"] = (Lr, 1.0)
    out["LR E[L N]"] = (Lr * (T <= 1), 1 - np.exp(-2.0))

    # 6. 履歴による  kappa=theta=lambda=1: E[Z M(1)] = 3/8
    Z = rng.gamma(1.0, 1.0, size=size)
    T = rng.exponential(size=size) / Z
    M = (T <= 1) - np.log1p(np.minimum(T, 1))
    out["E[Z M(1)]"] = (Z * M, 0.375)

    # 7. 演習 B1  n=7, r=3, lambda=1:  lambda W ~ (平均 r, 分散 r)
    T = np.sort(rng.exponential(size=(size, 7)), axis=1)
    W = T[:, :3].sum(1) + 4 * T[:, 2]
    out["B1 mean"] = (W - 3, 0.0)
    out["B1 second"] = ((W - 3) ** 2, 3.0)

    # 8. 演習 C2  p=0.3, lambda=1:  M(inf) = N(inf) - W
    p = 0.3
    T = rng.exponential(size=(size, 2))
    stop = rng.random(size) < p
    first = T.min(1)
    W = 2 * first + np.where(stop, 0.0, T.max(1) - first)
    M = np.where(stop, 1.0, 2.0) - W
    out["C2 mean"] = (M, 0.0)
    out["C2 second"] = (M ** 2, 2 - p)

    return {k: (v.size, float(v.sum()), float((v * v).sum()), t)
            for k, (v, t) in out.items()}


def main():
    start = time.time()
    seqs = np.random.SeedSequence(SEED).spawn(NCHUNK)
    with ProcessPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(draw, [(s, CHUNK) for s in seqs]))
    agg = {}
    for res in results:
        for k, (n, s1, s2, t) in res.items():
            a = agg.setdefault(k, [0, 0.0, 0.0, t])
            a[0] += n
            a[1] += s1
            a[2] += s2
    k = len(agg)
    z = NormalDist().inv_cdf(1 - 0.005 / k / 2)
    print(f"Python {platform.python_version()}  NumPy {np.__version__}")
    print(f"k={k}  z={z:.3f}  reps={CHUNK * NCHUNK}")
    ok = True
    for name, (n, s1, s2, truth) in agg.items():
        mean = s1 / n
        se = (max(s2 / n - mean * mean, 0.0) / n) ** 0.5
        good = abs(mean - truth) <= z * se and se <= 0.02 * max(abs(truth), 1)
        ok &= good
        print(f"{'OK' if good else 'NG'}  {name}: {mean:.5f}  theory {truth:.5f}  SE {se:.5f}")
    print(f"{time.time() - start:.1f} s")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
