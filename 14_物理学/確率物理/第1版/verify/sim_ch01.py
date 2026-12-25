"""第1章の乱数実験：時間平均の平均二乗変位と、当てはめの範囲（thm:01-overlap と本文の表）。

実行前に固定した設定（結果を見た後で変えない）
  目的    : (a) M_k の分散が式 eq:01-var と合うか  (b) 原点を通る当てはめ D_K の標準偏差が
            本文の表の値と合うか  (c) 集団平均（独立な粒）の分散が 2/M と合うか
  模型    : D = 1, dt = 1（単位は任意）, N = 1000 区間の独立な正規増分。離散化の誤差はない。
  反復    : R = 20000 回。独立なシード 3 個（20261225, 31415926, 27182818）で同じ計算を繰り返す。
            各シードの中では SeedSequence から塊ごとに独立な流れを作る。
  比べる量: Var M_k (k=1,10,100), E M_10, SD(D_K) (K=1,10,50), 集団平均の相対分散 (M=100) の 8 個
  合否    : 3 個のシードのすべての量で |推定 - 理論| <= 3*SE（設計書P4 §3.0）かつ SE <= 0.02*理論
            （分散の SE は 4次中心モーメントから sqrt((mu4 - s^4)/R)。標準偏差の SE は分散の SE を 2s で割る）
  失敗条件: R が小さいと SE の条件を満たさない。k が N に近いと M_k の分布の裾が重く、SE が大きくなる。
  仮定を外した設定: 粒ごとに D が 0.5 か 1.5（確率 1/2 ずつ）のとき、D=1 とした式 eq:01-var は
            Var M_1 に合わないはず（式の値 0.008 に対し、全分散の公式から 8*E[D^2]/N + 4*Var D = 1.01）。
"""
import math
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SEEDS = (20261225, 31415926, 27182818)
R, N, CHUNK = 20000, 1000, 1000
KS = (1, 10, 100)
FIT = (1, 10, 50)
M_ENS, Z = 100, 3.0


def one_chunk(ss):
    rng = np.random.default_rng(ss)
    d = rng.normal(0.0, math.sqrt(2.0), (CHUNK, N))
    x = np.concatenate([np.zeros((CHUNK, 1)), np.cumsum(d, axis=1)], axis=1)
    msd = {}
    for k in sorted(set(KS) | set(range(1, max(FIT) + 1))):
        msd[k] = np.mean((x[:, k:] - x[:, :-k]) ** 2, axis=1)
    out = [msd[k] for k in KS]
    for K in FIT:
        num = sum(k * msd[k] for k in range(1, K + 1))
        out.append(num / (2 * sum(k * k for k in range(1, K + 1))))
    # 集団平均：独立な M 個の粒の、時刻 10 の位置の2乗の平均
    y = rng.normal(0.0, math.sqrt(2.0 * 10), (CHUNK, M_ENS))
    out.append(np.mean(y**2, axis=1))
    return np.array(out)


def var_theory(k):
    n = N - k + 1
    s = n * k**2 + 2 * sum((n - h) * (k - h) ** 2 for h in range(1, min(k, n)))
    return 8 * s / n**2


def var_se(a):
    c = a - a.mean()
    v = c.var(ddof=1)
    return v, math.sqrt((np.mean(c**4) - v**2) / a.size)


def mixed_chunk(ss):
    """仮定を外した設定：D が粒ごとに違う場合の M_1。"""
    rng = np.random.default_rng(ss)
    D = rng.choice([0.5, 1.5], size=(CHUNK, 1))
    d = rng.normal(0.0, 1.0, (CHUNK, N)) * np.sqrt(2.0 * D)
    return np.mean(d**2, axis=1)


def run(seed, ex):
    print("seed", seed)
    seeds = np.random.SeedSequence(seed).spawn(R // CHUNK)
    res = np.concatenate(list(ex.map(one_chunk, seeds)), axis=1)
    rows = []
    for i, k in enumerate(KS):
        v, se = var_se(res[i])
        rows.append((f"Var M_{k}", v, se, var_theory(k)))
    a = res[KS.index(10)]
    rows.append(("E M_10", a.mean(), a.std(ddof=1) / math.sqrt(R), 20.0))
    table = {1: 0.0447, 10: 0.100, 50: 0.221}
    for j, K in enumerate(FIT):
        v, se = var_se(res[len(KS) + j])
        s = math.sqrt(v)
        rows.append((f"SD D_{K}", s, se / (2 * s), table[K]))
    v, se = var_se(res[-1])
    rows.append(("ensemble relvar", v / 400.0, se / 400.0, 2 / M_ENS))
    ok = True
    for name, est, se, th in rows:
        passed = abs(est - th) <= Z * se and se <= 0.02 * abs(th)
        ok &= passed
        print(f"{name:16s} est={est:.5g} theory={th:.5g} SE={se:.2g} dev/SE={(est - th) / se:+.2f} {'pass' if passed else 'FAIL'}")
    return ok


def main():
    print("numpy", np.__version__, "python", sys.version.split()[0])
    with ProcessPoolExecutor() as ex:
        ok = all([run(seed, ex) for seed in SEEDS])
        mixed = np.concatenate(list(ex.map(mixed_chunk, np.random.SeedSequence(SEEDS[0]).spawn(R // CHUNK))))
    v, se = var_se(mixed)
    print(f"mixed D: Var M_1 est={v:.4g} SE={se:.2g} (eq:01-var with D=1: {var_theory(1):.4g}, total variance: {8 * 1.25 / N + 1:.4g})")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
