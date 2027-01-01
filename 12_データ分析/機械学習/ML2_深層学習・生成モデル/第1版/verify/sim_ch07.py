"""第7章の実験。実行前に固定した判定規約。

独立な3種で各200バッチ、各4096標本。対応のある勾配を同じ乱数で比較する。
不合格は、平均・不偏標本分散・分散差のいずれかが理論値から
4標準誤差を超える場合、ELBOの独立計算が1e-12を超えてずれる場合、
制約ELBOの共分散のずれが[0.15, 0.55]の外、負の対照が1e-8超、
目的関数が減るか、境界・勾配残差・全域の格子比較の検査に失敗する場合。
標準誤差はバッチごとの統計量から計算。行列と観測点は固定する。
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

SEEDS = (271, 733, 1201)
BATCHES = 200
SIZE = 4096


def gradient_trial(seed):
    noise = np.random.default_rng(seed).standard_normal((BATCHES, SIZE))
    path = 2 * (1 + noise)
    score = (1 + noise)**2 * noise
    path_var = path.var(axis=1, ddof=1)
    score_var = score.var(axis=1, ddof=1)
    estimates = np.stack([
        path.mean(axis=1), score.mean(axis=1), path_var, score_var,
        score_var - path_var,
    ])
    mean = estimates.mean(axis=1)
    se = estimates.std(axis=1, ddof=1) / np.sqrt(BATCHES)
    assert np.all(np.abs(mean - [2, 2, 4, 30, 26]) <= 4 * se)
    return mean, se


def gaussian_trial():
    basis = np.eye(4)[:, :2] * np.sqrt([3, 1])
    rotation = np.array([[1., 1.], [-1., 1.]]) / np.sqrt(2)
    loading = basis @ rotation
    target = np.eye(4) + basis @ basis.T
    points = 2 * np.diag(np.sqrt(np.diag(target)))
    data = np.concatenate([points, -points])
    assert np.allclose(data.T @ data / len(data), target)
    result = []
    for template in (loading, basis):
        gram = template.T @ template
        precision = np.eye(2) + gram
        mean = data @ template @ np.linalg.inv(precision)
        cov = np.linalg.inv(precision)
        diag = np.diag(1 / np.diag(precision))
        lp = -0.5 * (4 * np.log(2 * np.pi) + np.linalg.slogdet(target)[1]
                     + np.einsum("ij,ij->i", data @ np.linalg.inv(target), data))

        def elbo(variance):
            residual = data - mean @ template.T
            reconstruction = -0.5 * (4 * np.log(2 * np.pi)
                                      + np.sum(residual**2, axis=1)
                                      + np.trace(gram @ variance))
            kl = 0.5 * (np.sum(mean**2, axis=1) + np.trace(variance)
                        - 2 - np.linalg.slogdet(variance)[1])
            return reconstruction - kl

        gap = 0.5 * (np.log(np.diag(precision)).sum()
                     - np.linalg.slogdet(precision)[1])
        assert np.max(np.abs(lp - elbo(cov))) < 1e-12
        assert np.max(np.abs(lp - elbo(diag) - gap)) < 1e-12

        g = np.linalg.eigvalsh(gram)
        diagonal = np.diag(gram)

        def objective(t):
            v = 1 + np.asarray(t)[..., None] * g
            h = 1 + np.asarray(t)[..., None] * diagonal
            return -0.5 * (np.log(h) + (1 + g) / v).sum(axis=-1)

        def gradient(t):
            return -0.5 * np.sum(diagonal / (1 + t * diagonal)
                                 - (1 + g) * g / (1 + t * g)**2)

        t = 1.
        for _ in range(1500):
            next_t = np.clip(t + 0.25 * gradient(t), 0, 2)
            assert objective(next_t) >= objective(t) - 1e-13
            t = next_t
        assert 0 < t < 2 and abs(gradient(t)) < 1e-10
        assert objective(t) >= objective(np.linspace(0, 2, 20001)).max() - 1e-12
        distance = np.linalg.norm((t - 1) * (template @ template.T), "fro")
        result.append((gap, t, distance))
    assert 0.15 <= result[0][2] <= 0.55
    assert result[1][2] < 1e-8
    return result


def main():
    print(f"NumPy {np.__version__}; seeds={SEEDS}; {BATCHES} x {SIZE}")
    with ThreadPoolExecutor() as pool:
        for seed, (mean, se) in zip(SEEDS, pool.map(gradient_trial, SEEDS)):
            print(seed, "estimate", mean.round(5), "SE", se.round(5))
    for gap, scale, distance in gaussian_trial():
        print(f"gap={gap:.10f}, t={scale:.10f}, distance={distance:.10f}")
    print("PASS")


if __name__ == "__main__":
    main()
