"""第9章の数値実験：ネイマン・スコットの例（表 tab:09-ns）。

目的：sigma^2 の最尤推定量 S_n が (m-1)/m * sigma^2 に近づくことを確かめる（証明の代わりではない）。
理論値：命題（ネイマン・スコット）。 E S_n = (m-1)/m、Var S_n = 2(m-1)/(n m^2)（sigma^2=1）。
設定（結果を見る前に固定）：
  シード 20261232（= 20261223 + 9）。SeedSequence(seed).spawn で m ごとに独立な流れ。
  群の数 n=2000、反復 R=1000、m = 2, 5, 20。mu_i は N(0, 3^2) から一度だけ引く（値は結果に影響しない）。
合否：各 m で |平均 - 理論値| <= 3 * SE かつ SE <= 0.02 * 理論値。
失敗条件：どれか1つでも外れたら非0で終了。
"""
import sys
import numpy as np

SEED = 20261232
N, R, MS = 2000, 1000, (2, 5, 20)


def run(m, ss):
    rng = np.random.default_rng(ss)
    mu = rng.normal(0.0, 3.0, size=(N, 1))
    est = np.empty(R)
    for r in range(R):
        x = mu + rng.standard_normal((N, m))
        x -= x.mean(axis=1, keepdims=True)
        est[r] = np.mean(x * x)
    return est


def main():
    print("python", sys.version.split()[0], "numpy", np.__version__)
    ok = True
    for m, ss in zip(MS, np.random.SeedSequence(SEED).spawn(len(MS))):
        est = run(m, ss)
        target = (m - 1) / m
        se = est.std(ddof=1) / np.sqrt(R)
        passed = abs(est.mean() - target) <= 3 * se and se <= 0.02 * target
        ok &= bool(passed)
        print(f"m={m:2d} mean={est.mean():.4f} target={target:.4f} se={se:.5f} "
              f"z={(est.mean()-target)/se:+.2f} {'OK' if passed else 'NG'}")
        print(f"     var*n={est.var(ddof=1)*N:.4f} theory={2*(m-1)/m**2:.4f}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
