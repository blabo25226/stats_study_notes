"""事前基準（実行前に固定）。

各設定につき独立な3シード 14901,14902,14903、各 80000 標本。
(i) D=.5, eps=.1, t=1, h=1/8,1/16,1/32。各シードで
平均と標本分散は離散理論および極限の値から4標準誤差以内。
負の対照は tau=h、対称歩行。分散は h から4標準誤差以内、
隣接刻みの分散比は [.43,.57]。分散の標準誤差は平均の周りの
二乗偏差の標本標準偏差を sqrt(N) で割った近似。
周期 2π の差分は n=32,64,128 格子点、t≈1。同じ格子で
測る最大誤差の隣同士の比（粗/細）は両方 [3.8,4.2]。
(ii) s=2, lambda=1, t=.01,.02,10,20。各シードの標本
二乗平均は厳密値から4標準誤差以内（標本二乗の標準誤差）。
時間倍増時の比は短時間 [3.85,4.15]、長時間 [1.9,2.2]。
条件が1つでも破れたら、結果を出力したあと非0終了する。
"""
import json
import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np

SEEDS = (14901, 14902, 14903)
N = 80000
STEPS = (1 / 8, 1 / 16, 1 / 32)
TIMES = (.01, .02, 10, 20)


def mean_and_se(sample):
    return float(sample.mean()), float(sample.std(ddof=1) / math.sqrt(N))


def compare(estimate, se, *targets):
    return all(abs(estimate - target) <= 4 * se for target in targets)


def sample_seed(seed):
    rng = np.random.default_rng(seed)
    walks, controls, telegraph = [], [], []
    for h in STEPS:
        n = round(1 / h**2)
        x = h * (2 * rng.binomial(n, .5 + .1 * h, N) - n)
        mean, mean_se = mean_and_se(x)
        squared = (x - mean)**2
        variance = float(x.var(ddof=1))
        _, var_se = mean_and_se(squared)
        passed = compare(mean, mean_se, .2)
        passed &= compare(variance, var_se, 1 - .04 * h**2, 1)
        walks.append([mean, mean_se, variance, var_se, bool(passed)])

        x = h * (2 * rng.binomial(round(1 / h), .5, N) - round(1 / h))
        variance = float(x.var(ddof=1))
        _, var_se = mean_and_se((x - x.mean())**2)
        controls.append([variance, var_se, compare(variance, var_se, h)])

    for t in TIMES:
        count = rng.poisson(t, N)
        moving = count > 0
        right_fraction = np.ones(N)
        # Conditional on the count, uniform times split the interval into
        # Dirichlet spacings. Sum the even-indexed spacings by a beta draw.
        right_fraction[moving] = rng.beta(
            count[moving] // 2 + 1, (count[moving] + 1) // 2
        )
        squares = (2 * t * (2 * right_fraction - 1))**2
        mean, se = mean_and_se(squares)
        exact = 4 * t + 2 * math.expm1(-2 * t)
        telegraph.append([mean, se, exact, compare(mean, se, exact)])

    negative_ratios = [b[0] / a[0] for a, b in zip(controls, controls[1:])]
    time_ratios = [telegraph[1][0] / telegraph[0][0], telegraph[3][0] / telegraph[2][0]]
    passed = all(row[-1] for row in walks + controls + telegraph)
    passed &= all(.43 <= ratio <= .57 for ratio in negative_ratios)
    passed &= 3.85 <= time_ratios[0] <= 4.15 and 1.9 <= time_ratios[1] <= 2.2
    return dict(seed=seed, walks=walks, controls=controls, telegraph=telegraph,
                negative_ratios=negative_ratios, time_ratios=time_ratios, passed=passed)


def difference_errors():
    errors = []
    for n in (32, 64, 128):
        h = 2 * math.pi / n
        tau = h**2
        steps = round(1 / tau)
        initial = 1 + np.cos(h * np.arange(n))
        values = initial.copy()
        for _ in range(steps):
            values = (np.roll(values, 1) + np.roll(values, -1)) / 2
        exact = 1 + math.exp(-.5 * steps * tau) * (initial - 1)
        errors.append(float(np.max(np.abs(values - exact))))
    return errors


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=3) as pool:
        batches = list(pool.map(sample_seed, SEEDS))
    errors = difference_errors()
    ratios = [a / b for a, b in zip(errors, errors[1:])]
    passed = all(batch["passed"] for batch in batches)
    passed &= all(3.8 <= ratio <= 4.2 for ratio in ratios)
    print(json.dumps(dict(batches=batches, errors=errors, ratios=ratios, passed=passed)))
    raise SystemExit(0 if passed else 1)
