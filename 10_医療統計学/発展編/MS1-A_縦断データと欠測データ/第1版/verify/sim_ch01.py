"""MS1-A 第1章の乱数実験。理論値・合格の基準・失敗の条件・シードは、実行の前にここに固定する。

実験1（シード 20261226、反復 200000、各シードは SeedSequence.spawn で K ごとに分ける）
  変量切片モデル（mu=0, sigma_b^2=1, sigma^2=9, n=10000, K=4, 40、すべて正規）の 95% 区間の被覆確率。
  区間: (a) 全患者を独立とみた区間 (b) サンドイッチ分散と 1.960 (c) s^2/K と t_{K-1} 点
  理論値: (b) P(|t_{K-1}| <= 1.960 sqrt((K-1)/K))  (c) 0.95。(a) は理論値を置かず、判定しない。
  合格: (b)(c) の4つが |実験値-理論値| <= 3*MCSE。MCSE = sqrt(p(1-p)/R)。
  失敗条件: 有限でない分散推定値が1件でもあれば失敗として件数を出す。

実験2（シード 20261227、反復 100000、K=2000）
  X in {1,2}（半々）、pi=1/2（eta0=0）、Y=-1 (X=1), +1 (X=2)、theta=0。
  推定量: 真の pi / 最尤推定 / sum(R - pi(X eta))=0 の根。K*標本分散を理論値 2, 1.9, 19/9 と比べる。
  MCSE = V*sqrt(2/(R-1))。合格: 3つとも |実験値-理論値| <= 3*MCSE。
  失敗条件: ニュートン法が 50 回で |方程式の値|<1e-9 にならない反復があれば件数を出し、不合格とする。
"""
import json
import pathlib
import sys

import numpy as np
from scipy import stats

R1, R2, K2 = 200_000, 100_000, 2000
result = {}
ok = True


def expit(t):
    return 1.0 / (1.0 + np.exp(-t))


# ---- 実験1（十分統計量から厳密に生成する） ----
n, sb2, s2 = 10_000, 1.0, 9.0
for K, ss in zip((4, 40), np.random.SeedSequence(20261226).spawn(2)):
    rng = np.random.default_rng(ss)
    means = np.sqrt(sb2) * rng.standard_normal((R1, K)) + np.sqrt(s2 / n) * rng.standard_normal((R1, K))
    within = s2 * rng.chisquare(n - 1, size=(R1, K))
    grand = means.mean(axis=1)
    between = ((means - grand[:, None]) ** 2).sum(axis=1)
    naive = (within.sum(axis=1) + n * between) / (K * n - 1) / (K * n)
    sand = between / K**2
    corr = between / (K - 1) / K
    bad = int((~np.isfinite(naive)).sum() + (~np.isfinite(sand)).sum())
    cov = {
        "naive": float(np.mean(np.abs(grand) <= 1.960 * np.sqrt(naive))),
        "sand": float(np.mean(np.abs(grand) <= 1.960 * np.sqrt(sand))),
        "t": float(np.mean(np.abs(grand) <= stats.t.ppf(0.975, K - 1) * np.sqrt(corr))),
    }
    th = {"sand": float(2 * stats.t.cdf(1.960 * np.sqrt((K - 1) / K), K - 1) - 1), "t": 0.95}
    for key, p in th.items():
        mcse = np.sqrt(p * (1 - p) / R1)
        passed = abs(cov[key] - p) <= 3 * mcse
        ok &= bool(passed)
        print(f"K={K} {key}: emp={cov[key]:.4f} theory={p:.4f} mcse={mcse:.5f} pass={passed}")
    ratio = float(sand.mean() / ((sb2 + s2 / n) / K))
    print(f"K={K} naive: emp={cov['naive']:.4f}  mean(sandwich)/true={ratio:.4f} (theory {(K-1)/K:.4f})  bad={bad}")
    ok &= bad == 0
    result[f"K{K}"] = {"coverage": cov, "theory": th, "sand_ratio": ratio, "bad": bad}

# ---- 実験2 ----
rng = np.random.default_rng(20261227)
c = rng.multinomial(K2, [0.25] * 4, size=R2).astype(float)
n11, n10, n21, n20 = c.T
N1, N2 = n11 + n10, n21 + n20


def solve(score):
    eta = np.zeros(R2)
    for _ in range(50):
        val, der = score(eta)
        eta -= val / der
    val, _ = score(eta)
    return eta, int((~(np.abs(val) < 1e-9)).sum())


def mle_score(eta):
    p1, p2 = expit(eta), expit(2 * eta)
    return (n11 + 2 * n21 - N1 * p1 - 2 * N2 * p2), -(N1 * p1 * (1 - p1) + 4 * N2 * p2 * (1 - p2))


def other_score(eta):
    p1, p2 = expit(eta), expit(2 * eta)
    return (n11 + n21 - N1 * p1 - N2 * p2), -(N1 * p1 * (1 - p1) + 2 * N2 * p2 * (1 - p2))


def theta(eta):
    return (-n11 / expit(eta) + n21 / expit(2 * eta)) / K2


fails = 0
ests = {"known": theta(np.zeros(R2))}
for name, sc in (("mle", mle_score), ("other", other_score)):
    eta, f = solve(sc)
    fails += f
    ests[name] = theta(eta)
for name, V in (("known", 2.0), ("mle", 1.9), ("other", 19 / 9)):
    emp = float(K2 * ests[name].var(ddof=1))
    mcse = V * np.sqrt(2 / (R2 - 1))
    passed = abs(emp - V) <= 3 * mcse
    ok &= bool(passed)
    print(f"{name}: K*var={emp:.4f} theory={V:.4f} mcse={mcse:.4f} pass={passed}")
    result[name] = emp
ok &= fails == 0
print("non-converged:", fails)
result["fails"] = fails
(pathlib.Path(__file__).parent / "sim_ch01_result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
sys.exit(0 if ok else 1)
