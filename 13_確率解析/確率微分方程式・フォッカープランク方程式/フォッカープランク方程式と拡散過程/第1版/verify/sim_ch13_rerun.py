"""第13章の実験Aの再実行（不合格になった組だけ、1回だけ）。

以下は再実行の前に書いた。sim_ch13.py の 18 組のうち beta=1、N=10 の 3 組が、
標準誤差の上限 0.002 を超えて不合格になったので、品質基準の手順に従う。
新しいシード：SeedSequence(20261315).spawn(3)。反復数は元の4倍の 16000。
刻み 0.01、T=40、理論値、合格の基準（|推定-理論| <= 3.6 SE + 0.002 かつ SE <= 0.002）は
sim_ch13.py と同じ。元の不合格の結果は取り消さず、両方を本文に書く。
"""
import concurrent.futures as cf
import sys

import numpy as np

from sim_ch13 import DT, T, TH, exact

BETA, N, R = 1.0, 10, 16000


def run(seed):
    rng = np.random.default_rng(seed)
    x = np.zeros((R, N), dtype=np.float32)
    dt = np.float32(DT)
    sd = np.float32(np.sqrt(2 * DT / BETA))
    th, one = np.float32(TH), np.float32(1.0)
    for _ in range(int(round(T / DT))):
        m = x.mean(axis=1, keepdims=True)
        drift = x * (one - x * x) - th * (x - m)
        drift *= dt
        x += drift
        x += sd * rng.standard_normal(x.shape, dtype=np.float32)
    return x.mean(axis=1, dtype=np.float64)


def main():
    seeds = np.random.SeedSequence(20261315).spawn(3)
    with cf.ProcessPoolExecutor(max_workers=3) as ex:
        results = list(ex.map(run, seeds))
    th = exact(BETA, N)
    fails = 0
    for si, r in enumerate(results):
        m2 = r**2
        est, se = m2.mean(), m2.std(ddof=1) / np.sqrt(len(m2))
        good = abs(est - th) <= 3.6 * se + 0.002 and se <= 0.002
        fails += not good
        print(f"beta={BETA:g} N={N} seed={si}: est={est:.5f} se={se:.5f} exact={th:.5f} {'OK' if good else 'NG'}")
    print(f"failures: {fails} / {len(results)}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
