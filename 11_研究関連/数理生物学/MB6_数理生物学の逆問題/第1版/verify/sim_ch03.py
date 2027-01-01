"""第3章の数値実験：区間の被覆率。

目的
  (1) 2時点の飽和モデル y(t)=A(1-exp(-kt)), t=T,2T（T=1）で、ワルド型とプロファイル型の区間の被覆率を比べる。
  (2) 3時点の減衰モデル y(t)=A exp(-kt), t=0,1,2 で真値 A=0（kが識別できない）のときの被覆率を調べる。

実行前に固定した条件（結果を見て変えない）
  A=1, sigma=0.02, u=kT in {0.2, 0.5, 1.0}, q=3.84, 反復 M=200000, 種 11, 22, 33（SeedSequence で独立）。
  減衰モデルは sigma=1, k0 は z0=exp(-k0)=0.5, 同じ M と種。
合否の基準
  (1) プロファイル型の被覆率 >= 0.95 - Phi(-|mu|/sigma) - 4*SE（定理3の下限。3つの種すべて）。
      ワルド型は理論がないので基準を置かず報告する。最尤推定量がないデータは「含まない」と数える。
  (2) 被覆率 >= 1-exp(-q/2) - 4*SE（命題の下限。n=3, chi2_2）。
  SE は sqrt(p(1-p)/M)。
失敗条件
  いずれかの基準を満たさなければ非0で終了する。
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from math import erf, exp, sqrt

import numpy as np

M, q, SEEDS = 200_000, 3.84, (11, 22, 33)
Phi = lambda x: 0.5 * (1 + erf(x / sqrt(2)))


def two_point(u, seed, A=1.0, sig=0.02):
    z0 = exp(-u)
    mu = A * (1 - z0) * np.array([1.0, 1 + z0])
    rng = np.random.default_rng(np.random.SeedSequence([seed, int(u * 10)]))
    Y = mu + sig * rng.standard_normal((M, 2))
    y1, y2 = Y[:, 0], Y[:, 1]
    inside = (y1 > 0) & (y2 > y1) & (y2 < 2 * y1)

    def ray_dist2(a):
        w = np.array([1.0, a]) / sqrt(1 + a * a)
        p = Y @ w
        return np.sum(Y * Y, 1) - np.where(p > 0, p, 0.0) ** 2

    cone = np.where(inside, 0.0, np.minimum(ray_dist2(1.0), ray_dist2(2.0)))
    d = (ray_dist2(1 + z0) - cone) / sig**2
    prof = np.mean(d <= q)
    z = y2[inside] / y1[inside] - 1
    Ah = y1[inside] / (1 - z)
    k = -np.log(z)
    se_k = sig * np.sqrt(1 + (1 + z) ** 2) / (Ah * z * (1 - z))
    wk = np.sum(np.abs(k - u) <= 1.96 * se_k) / M
    wz = np.sum(np.abs(z - z0) <= 1.96 * z * se_k) / M
    return float(prof), float(wk), float(wz), float(1 - inside.mean()), float(np.linalg.norm(mu) / sig)


def decay_zero(seed, z0=0.5):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 99]))
    xi = rng.standard_normal((M, 3))
    z = np.linspace(0, 1, 2001)
    E = np.stack([np.ones_like(z), z, z * z])
    E /= np.linalg.norm(E, axis=0)
    e0 = np.array([1, z0, z0 * z0]) / np.linalg.norm([1, z0, z0 * z0])
    hit = 0
    for i in range(0, M, 5000):
        x = xi[i:i + 5000]
        best = np.max((x @ E) ** 2, axis=1)
        hit += int(np.sum(best - (x @ e0) ** 2 <= q))
    return hit / M


def main():
    ok = True
    se = lambda p: sqrt(max(p * (1 - p), 1e-12) / M)
    with ThreadPoolExecutor(6) as ex:
        two = {(u, s): ex.submit(two_point, u, s) for u in (0.2, 0.5, 1.0) for s in SEEDS}
        zero = {s: ex.submit(decay_zero, s) for s in SEEDS}
        print("numpy", np.__version__)
        for (u, s), f in two.items():
            prof, wk, wz, none, snr = f.result()
            bound = 0.95 - Phi(-snr)
            passed = prof >= bound - 4 * se(prof)
            ok &= passed
            print(f"u={u} seed={s} snr={snr:.1f} wald_k={wk:.4f} wald_z={wz:.4f} profile={prof:.4f} "
                  f"nomle={none:.4f} SE={se(prof):.5f} {'PASS' if passed else 'FAIL'}")
        for s, f in zero.items():
            p = f.result()
            passed = p >= 1 - exp(-q / 2) - 4 * se(p)
            ok &= passed
            print(f"A0=0 seed={s} profile={p:.4f} SE={se(p):.5f} bound={1 - exp(-q / 2):.4f} {'PASS' if passed else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
