"""第13章の数値実験（計算機を使う）。

以下は結果を見る前に決めて固定した。
シード 20261225（実験と分割ごとに SeedSequence で分ける）。
実験1：2標本ポアソンの等質性検定。lambda0=3、n=20000（和は直接ポアソン乱数で作る）、
  lambda_j=lambda0+h_j/sqrt(n)、h=(0, sqrt(24))、非心度 4。反復 200000。
  尤度比とワルドの棄却割合（水準5%）を P(chi2_1(4)>3.8415) と比べる。
  n は、有限の n の分散のずれによる差が 0.005 より小さくなるように選んだ。
  合否：|割合-理論| <= 4*SE + 0.005。
実験2：正規分布（真の平均0）、生データの平均を推定した適合度検定。
  階級の境界 {-1,0,1}。n=1000、反復 100000。chi2_{2,0.05}=5.9915 を超える割合と
  X^2 の平均を、chi2_2 + lambda Z^2 の値と比べる。
  合否：割合は |差| <= 4*SE + 0.003、平均は |差| <= 4*SE + 0.02。
実験3：同じく境界 {0}。chi2_{1,0.05}=3.8415 を超える割合を P(lambda Z^2>3.8415) と比べる
  （lambda=1-2/pi。極限は lambda Z^2 で、chi2_1 より小さい）。
  合否：|差| <= 4*SE + 0.002。
"""
import math
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SEED = 20261225
C1, C2 = 3.841459, 5.991465


def Phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def pois(args):
    key, reps = args
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 1, key]))
    n, l0 = 20000, 3.0
    l2 = l0 + math.sqrt(24) / math.sqrt(n)
    sx = rng.poisson(n * l0, reps).astype(float)
    sy = rng.poisson(n * l2, reps).astype(float)
    m = (sx + sy) / 2
    lr = 2 * (sx * np.log(sx / m) + sy * np.log(sy / m))
    w = (sx - sy) ** 2 / (sx + sy)
    return int((lr > C1).sum()), int((w > C1).sum())


def gof(args):
    key, reps, cuts, crit, exp_id = args
    rng = np.random.default_rng(np.random.SeedSequence([SEED, exp_id, key]))
    n = 1000
    x = rng.standard_normal((reps, n))
    xb = x.mean(axis=1)
    edges = [-np.inf, *cuts, np.inf]
    below = [np.zeros(reps)] + [(x <= c).sum(axis=1) for c in cuts] + [np.full(reps, n)]
    erf = np.vectorize(math.erf, otypes=[float])
    cdf = [np.zeros(reps)] + [0.5 * (1 + erf((c - xb) / math.sqrt(2))) for c in cuts] + [np.ones(reps)]
    x2 = np.zeros(reps)
    for j in range(len(edges) - 1):
        obs = below[j + 1] - below[j]
        ex = n * (cdf[j + 1] - cdf[j])
        x2 += (obs - ex) ** 2 / ex
    return int((x2 > crit).sum()), float(x2.sum()), float((x2**2).sum())


def main():
    bad = []

    def judge(name, got, theory, se, allow):
        ok = abs(got - theory) <= 4 * se + allow
        print(f"{name}: sim={got:.5f} theory={theory:.5f} se={se:.5f} {'OK' if ok else 'NG'}")
        if not ok:
            bad.append(name)

    with ProcessPoolExecutor(max_workers=4) as ex:
        R = 200000
        res = list(ex.map(pois, [(k, R // 4) for k in range(4)]))
        theory = Phi(2 - math.sqrt(C1)) + Phi(-2 - math.sqrt(C1))
        for i, nm in enumerate(("exp1 LR power", "exp1 Wald power")):
            p = sum(r[i] for r in res) / R
            judge(nm, p, theory, math.sqrt(theory * (1 - theory) / R), 0.005)

        R = 100000
        phi0 = 1 / math.sqrt(2 * math.pi)
        phi1 = phi0 * math.exp(-0.5)
        p1, p2 = Phi(-1), 0.5 - Phi(-1)
        lam = 1 - 2 * (phi1**2 / p1 + (phi0 - phi1) ** 2 / p2)
        z = np.linspace(-10, 10, 200001)
        g = np.where(C2 - lam * z**2 > 0, np.exp(-(C2 - lam * z**2) / 2), 1.0)
        tail = float(np.sum(g * np.exp(-z**2 / 2)) * (z[1] - z[0]) / math.sqrt(2 * math.pi))
        res = list(ex.map(gof, [(k, 2500, (-1.0, 0.0, 1.0), C2, 2) for k in range(R // 2500)]))
        rate = sum(r[0] for r in res) / R
        mean = sum(r[1] for r in res) / R
        var = sum(r[2] for r in res) / R - mean**2
        judge("exp2 rejection", rate, tail, math.sqrt(tail * (1 - tail) / R), 0.003)
        judge("exp2 mean", mean, 2 + lam, math.sqrt(var / R), 0.02)

        lam2 = 1 - 2 / math.pi
        th = 2 * (1 - Phi(math.sqrt(C1 / lam2)))
        res = list(ex.map(gof, [(k, 2500, (0.0,), C1, 3) for k in range(R // 2500)]))
        judge("exp3 rejection", sum(r[0] for r in res) / R, th, math.sqrt(th * (1 - th) / R), 0.002)

    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
