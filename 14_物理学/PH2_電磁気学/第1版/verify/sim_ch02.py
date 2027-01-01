"""PH2 第2章の数値実験：閉じた面を貫く流束をモンテカルロ法で推定する。

【実行の前に固定した内容】
目的  : 定理(点電荷の流束) を乱数で確かめる。
設定  : 立方体 |x|,|y|,|z|<1 の表面の点を一様に N 個取り、
        24 * mean( (r - r0).n / |r - r0|^3 ) で流束を推定する（k_e q = 1、面積 24）。
理論値: 電荷が内側なら 4π、外側なら 0。
配置  : inside=(0.3,0.2,0.1)、outside=(1.5,0.2,0.1)、near=(0.999,0,0)。
乱数  : SeedSequence(20261231).spawn(3)。各シード N=10^6。
合否  : 各配置×各シード（9個の比較）で |m_hat - m| <= 3.45*SE かつ SE <= 0.02*4π。
失敗の予想: near は被積分関数が約10^6 に達し、SE が基準を超える。
"""
import platform

import numpy as np
import scipy

N = 10**6
SEED = 20261231
Z = 3.45
CASES = {"inside": ((0.3, 0.2, 0.1), 4 * np.pi),
         "outside": ((1.5, 0.2, 0.1), 0.0),
         "near": ((0.999, 0.0, 0.0), 4 * np.pi)}


def estimate(rng, r0, n=N):
    face = rng.integers(0, 6, n)
    u = rng.uniform(-1, 1, (n, 2))
    axis = face // 2
    sign = np.where(face % 2 == 0, -1.0, 1.0)
    p = np.empty((n, 3))
    idx = np.arange(n)
    p[idx, axis] = sign
    p[idx, (axis + 1) % 3] = u[:, 0]
    p[idx, (axis + 2) % 3] = u[:, 1]
    d = p - np.asarray(r0)
    normal_comp = d[idx, axis] * sign
    vals = 24.0 * normal_comp / np.sum(d * d, axis=1) ** 1.5
    return vals.mean(), vals.std(ddof=1) / np.sqrt(n)


def main():
    print("python", platform.python_version(), "numpy", np.__version__, "scipy", scipy.__version__)
    children = np.random.SeedSequence(SEED).spawn(3)
    result = {}
    for name, (r0, m) in CASES.items():
        for k, child in enumerate(children):
            est, se = estimate(np.random.default_rng(child), r0)
            z = (est - m) / se
            ok = abs(est - m) <= Z * se and se <= 0.02 * 4 * np.pi
            result[(name, k)] = ok
            print(f"{name:8s} seed{k}: est={est:9.4f} m={m:8.4f} SE={se:.4f} z={z:+.2f} pass={ok}")
    good = all(result[(n, k)] for n in ("inside", "outside") for k in range(3))
    near_fail = all(not result[("near", k)] for k in range(3))
    print("inside/outside all pass:", good, "  near all fail:", near_fail)
    assert good, "inside/outside failed"
    assert near_fail, "near-face case unexpectedly passed"


if __name__ == "__main__":
    main()
