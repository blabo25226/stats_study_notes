"""第1章の乱数実験。解答・本文の理論値と比べる。

実行前に固定した条件（結果を見た後に変えない）:
  シード         20261225（numpy の SeedSequence から項目ごとに分ける）
  反復数         1項目あたり 4,000,000（500,000 を8回に分けて足し合わせる）
  比べる量の数   k = 下の CHECKS の件数（実行時に数える）
  合否           |推定値 - 理論値| <= z * SE を全件でみたせば合格。
                 z は両側水準 0.005 / k の正規分布の点（ボンフェローニ）。
                 SE は推定値の標準誤差（8回に分けずに全標本から計算）。
  精度の基準     SE <= 0.005（どの比較量も大きさは1の程度）。
不合格があれば非0で終わる。

実行環境（実行時にも版を出力する）: Python 3.12.5、NumPy 1.26.4。
"""
import platform
import sys
import time
from statistics import NormalDist

import numpy as np

SEED = 20261225
CHUNK = 500_000
NCHUNK = 8


def draw(rng, n):
    """1回分の標本。戻り値は {名前: (値の配列, 理論値)}。"""
    out = {}
    # 演習 D1: T, U ~ Exp(1)
    T = rng.exponential(size=n)
    U = rng.exponential(size=n)
    w = (U < T).astype(float)
    out["D1 int 1{U<s}dM (=0)"] = (w - np.maximum(T - U, 0.0), 0.0)
    out["D1 int 1{U<T}dM (=-1/4)"] = (w * (1.0 - T), -0.25)
    out["D1 P(U<T)"] = (w, 0.5)
    out["D1 E T1{U<T}"] = (w * T, 0.75)
    out["D1 E(T-U)+"] = (np.maximum(T - U, 0.0), 0.5)
    out["D1 E min(T,U)"] = (np.minimum(T, U), 0.5)
    # 反例1.16: T ~ U(0,1), X = 1 - Shat/S
    V = rng.random(size=n)
    for t in (0.25, 0.5):
        X = np.where(V <= t, 1.0, -t / (1.0 - t))
        out[f"反例 E X({t})"] = (X, 0.0)
        out[f"反例 E X({t})^2"] = (X * X, t / (1.0 - t))
    # 演習 B3: 2人の Exp(1)
    t = 1.0
    T2 = rng.exponential(size=(n, 2))
    lo = T2.min(axis=1)
    hi = T2.max(axis=1)
    lam_hat = 0.5 * (lo <= t) + 1.0 * (hi <= t)
    lam_star = np.minimum(hi, t)
    p1 = 2 * (1 - np.exp(-t)) - (1 - np.exp(-2 * t)) / 2
    p2 = 2 * (1 - np.exp(-t)) - 0.75 * (1 - np.exp(-2 * t))
    out["B3 E Lambda-hat(1)"] = (lam_hat, p1)
    out["B3 E (diff)^2"] = ((lam_hat - lam_star) ** 2, p2)
    # 演習 C1: T ~ Exp(1), C ~ Exp(0.6), t0 = 1
    b, t0 = 0.6, 1.0
    Tc = rng.exponential(size=n)
    C = rng.exponential(scale=1 / b, size=n)
    Tt = np.minimum(Tc, C)
    Nt = (Tc <= C) & (Tt <= t0)
    X = np.where(Nt, 1.0, 1.0 - np.exp(np.minimum(Tt, t0)))
    out["C1 E X(t0)"] = (X, 0.0)
    # int_0^t0 P(C>=s) f(s)/S(s)^2 ds = int_0^t0 exp((1-b)s) ds
    out["C1 E X(t0)^2"] = (X * X, (np.exp((1 - b) * t0) - 1) / (1 - b))
    return out


def main():
    start = time.time()
    seeds = np.random.SeedSequence(SEED).spawn(NCHUNK)
    stats = {}
    for ss in seeds:
        rng = np.random.default_rng(ss)
        for name, (x, truth) in draw(rng, CHUNK).items():
            s = stats.setdefault(name, [0, 0.0, 0.0, truth])
            s[0] += x.size
            s[1] += float(x.sum())
            s[2] += float((x * x).sum())
    k = len(stats)
    z = NormalDist().inv_cdf(1 - 0.005 / k / 2)
    ok = True
    print(f"Python {platform.python_version()}  NumPy {np.__version__}")
    print(f"k={k}  z={z:.3f}  N={CHUNK * NCHUNK}")
    for name, (n, s1, s2, truth) in stats.items():
        mean = s1 / n
        se = max(s2 / n - mean * mean, 0.0) ** 0.5 / n ** 0.5
        good = abs(mean - truth) <= z * se and se <= 0.005
        ok &= good
        print(f"{'OK' if good else 'NG'}  {name}: {mean:.5f}  理論 {truth:.5f}  SE {se:.5f}")
    print(f"{time.time() - start:.1f} 秒")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
