"""第2章の数値実験。合否の基準は実行の前に決めた（結果を見て変えない）。

目的 (1) int_0^t N_{s-} dM_s の平均は0、int_0^t N_s dM_s の平均は lambda*t。
     (2) ガンマ過程(kappa=beta=1, t=1)の大きさ(eps/1000, eps]の跳びを平均を引いて足した和の歪度が、
         厳密なキュムラントの値に合い、0(正規)ではないこと。
設定 シード 20270101（SeedSequence で4つに分ける）。(1) lambda=2, t=3, 反復 200000。
     (2) eps = 1, 0.1, 0.01、反復 1000000、100組の歪度のばらつきから標準誤差。
合否 比較 k=5 個: |推定値-理論値| <= 3.29*SE（両側 0.005/5）。分解能: SE <= 0.12（平均2つ）、
     SE <= 0.02*理論値（歪度3つ）。負の対照: 歪度=0 は3つとも棄却される（|推定値| > 3.29*SE）。
失敗条件 上のどれかが破れたら非0で終了する。
"""
import sys

import numpy as np
import scipy
from scipy.integrate import quad

print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__)
streams = [np.random.default_rng(s) for s in np.random.SeedSequence(20270101).spawn(4)]
Z = 3.29
ok = True

lam, t, R = 2.0, 3.0, 200_000
rng = streams[0]
n = rng.poisson(lam * t, R)
ids = np.repeat(np.arange(R), n)
S = np.bincount(ids, weights=t - rng.uniform(0, t, ids.size), minlength=R)
I = n * (n - 1) / 2 - lam * S
for name, val, exact in [("int N- dM", I, 0.0), ("int N dM", I + n, lam * t)]:
    m, se = val.mean(), val.std(ddof=1) / np.sqrt(R)
    good = abs(m - exact) <= Z * se and se <= 0.12
    ok &= bool(good)
    print(f"{name}: mean={m:.4f} exact={exact} SE={se:.4f} pass={good}")

B, per = 100, 10_000
for k, eps in enumerate([1.0, 0.1, 0.01]):
    rng = streams[1 + k]
    delta = eps / 1000
    k2 = quad(lambda z: z * np.exp(-z), delta, eps)[0]
    k3 = quad(lambda z: z * z * np.exp(-z), delta, eps)[0]
    mean = np.exp(-delta) - np.exp(-eps)
    exact = k3 / k2 ** 1.5
    skews, allv = [], []
    for _ in range(B):
        m_ = rng.poisson(np.log(eps / delta), per)
        ids = np.repeat(np.arange(per), m_)
        z = delta * (eps / delta) ** rng.random(ids.size)  # 強度 dz/z
        keep = rng.random(ids.size) < np.exp(-z)  # 間引きで強度 e^{-z}dz/z
        v = np.bincount(ids[keep], weights=z[keep], minlength=per) - mean
        allv.append(v)
    v = np.concatenate(allv)

    def skew(a):
        d = a - a.mean()
        return np.mean(d ** 3) / np.mean(d ** 2) ** 1.5

    est = skew(v)
    se = np.std([skew(a) for a in allv], ddof=1) / np.sqrt(B)
    good = abs(est - exact) <= Z * se and se <= 0.02 * exact and abs(est) > Z * se
    ok &= bool(good)
    print(f"eps={eps}: skew={est:.4f} exact={exact:.4f} SE={se:.4f} pass={good}")

print("ALL PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
