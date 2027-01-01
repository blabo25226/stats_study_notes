"""第1章の乱数実験。実行の前に条件と合否の基準を固定する（下の定数は結果を見て変えない）。

目的と理論値（本文の式）
  E1 事後の95%区間（p=n=1, A=1, tau=varsigma=1）の被覆確率
     (a) theta を事前分布 N(0,1) から引く: 0.95
     (b) theta = 3 に固定: Phi(3+z)-Phi(3-z), z=1.96*sqrt(2)（本文は付表の値で 0.409）
  E2 チホノフ解の平均二乗誤差（命題: 偏りと分散と核の成分）
     A = [[1,0,1],[0,1,1]]（階数2、核あり）, theta=(1,2,0), tau=0.3, alpha=0.2
  E3 独立な雑音の前進差分の平均二乗誤差 = 偏り^2 + 2 tau^2/H^2 (f=sin, t=0.5, tau=0.01, H=(8 tau^2)^(1/4))
     と、演習の上界 M^2 H^2/4 + 2 tau^2/H^2 (M=1)
  F  失敗条件: E3 で全時刻の雑音を同じ値にすると独立性が壊れ、2 tau^2/H^2 の項が消える
     （推定量の二乗誤差が理論値より大幅に小さくなれば、理論の仮定が効いていることを確認できる）

シード: 11, 22, 33（SeedSequence から各実験へ独立な流れを作る）。各シードで N = 400000 回。
合否: |推定 - 理論| <= z_c * SE（z_c は比較の数 k=12 に対する両側 0.005/k, 約3.5）かつ SE <= 0.02*|理論|。
F は「推定値 < 理論値の0.5倍」を合格とする。
乱数: numpy.random.default_rng。
"""
import platform
import sys

import numpy as np
import scipy
from scipy.stats import norm

SEEDS = [11, 22, 33]
N = 400_000
K = 12
ZC = norm.ppf(1 - 0.005 / K / 2)
print(f"python {platform.python_version()} numpy {np.__version__} scipy {scipy.__version__}  zc={ZC:.3f}")

ok = True


def judge(name, seed, est, se, theory):
    global ok
    z = (est - theory) / se
    passed = abs(z) <= ZC and se <= 0.02 * abs(theory)
    ok &= passed
    print(f"{name} seed={seed} est={est:.6g} theory={theory:.6g} se={se:.2g} z={z:+.2f} {'OK' if passed else 'NG'}")


for seed in SEEDS:
    s1, s2, s3 = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]

    # E1
    half = 1.96 / np.sqrt(2)
    zz = 1.96 * np.sqrt(2)
    for label, theta, theory in [("E1a", s1.standard_normal(N), 0.95),
                                 ("E1b", np.full(N, 3.0), norm.cdf(3 + zz) - norm.cdf(3 - zz))]:
        y = theta + s1.standard_normal(N)
        cov = np.abs(y / 2 - theta) <= half
        p = cov.mean()
        judge(label, seed, p, np.sqrt(p * (1 - p) / N), theory)

    # E2
    A = np.array([[1.0, 0, 1], [0, 1, 1]])
    th = np.array([1.0, 2.0, 0.0])
    tau, al = 0.3, 0.2
    U, s, Vt = np.linalg.svd(A)
    c = Vt @ th
    theory = sum((al**2 * c[j] ** 2 + tau**2 * s[j] ** 2) / (s[j] ** 2 + al) ** 2 for j in range(2)) + c[2] ** 2
    M_ = np.linalg.solve(A.T @ A + al * np.eye(3), A.T)
    Y = th @ A.T + tau * s2.standard_normal((N, 2))
    err = np.sum((Y @ M_.T - th) ** 2, axis=1)
    judge("E2", seed, err.mean(), err.std(ddof=1) / np.sqrt(N), theory)

    # E3
    tau, t = 0.01, 0.5
    H = (8 * tau**2) ** 0.25
    bias = (np.sin(t + H) - np.sin(t)) / H - np.cos(t)
    theory = bias**2 + 2 * tau**2 / H**2
    e = tau * s3.standard_normal((N, 2))
    err = ((np.sin(t + H) + e[:, 1] - np.sin(t) - e[:, 0]) / H - np.cos(t)) ** 2
    judge("E3", seed, err.mean(), err.std(ddof=1) / np.sqrt(N), theory)
    bound = H**2 / 4 + 2 * tau**2 / H**2
    print(f"   E3 上界 {bound:.6g} >= 実測 {err.mean():.6g}: {err.mean() <= bound}")
    ok &= err.mean() <= bound
    # F
    common = tau * s3.standard_normal(N)
    errc = ((np.sin(t + H) + common - np.sin(t) - common) / H - np.cos(t)) ** 2
    f_ok = errc.mean() < 0.5 * theory
    ok &= f_ok
    print(f"F  seed={seed} 共通雑音の二乗誤差={errc.mean():.6g} 独立雑音の理論={theory:.6g} {'OK' if f_ok else 'NG'}")

print("sim_ch01:", "合格" if ok else "不合格")
sys.exit(0 if ok else 1)
