"""MS1 第3章の数値実験。理論値と合格の基準は、実行の前にここに書いて固定する。

乱数: numpy.random.default_rng。シードは実験ごとに SeedSequence(31003).spawn(3)。
データは人ごとの正規乱数から作る。反復に失敗（NaN、無限大）があれば件数を報告し、黙って除かない。

E1  一元配置 (mu=0, sigma^2=1)。(K,n)=(3,3),(10,3)、gamma=0,1。反復 200000。
    量: REML と ML で sigma_b^2 の推定値が 0 になる割合。理論: F 分布の式 (本文の式)。
    合格: |割合-理論| <= 4 * SE。
E2  gamma=0、n=3、K=3,10,100。反復 200000。
    量: ML の尤度比が 2.706 を超える割合。理論: 尤度比は F の単調な関数なので F 分布の確率。
    合格: |割合-理論| <= 4 * SE。
E3  K=10, n=3, gamma=1。反復 200000。量: ML と REML の sigma_b^2 の推定値 (0 で切る) の平均。
    理論: E max(0,(l-s)/n) の1次元の数値積分。合格: |平均-理論| <= 4 * SE。
E4  不つり合いな変量切片 (大きさ 1,1,1,1,1,2,2,8,8,20、sigma^2=1, sigma_b^2=0.5, mu=0)。
    反復 40000。REML は gamma を格子 (0 と 1e-3..1e3 の対数等間隔 600 点) で最大化する。
    理論: 定理により Var(mu_hat(theta_hat)) >= Phi(theta_0)。
    合格: (経験分散 - Phi0) >= -4 * SE。
    報告のみ: Phi(theta_hat) の平均と Phi0 の比 (理論値はないので合否をつけない)。
    格子の上端に最大点が来た反復の数を報告する。
失敗条件: どれかの合格基準が破れたら非0で終了する。
"""
import json
import pathlib

import numpy as np
from scipy import integrate, optimize, stats

OUT = pathlib.Path(__file__).with_name("sim_ch03_result.json")
res, bad, nonfinite = {}, [], 0
rngs = [np.random.default_rng(s) for s in np.random.SeedSequence(31003).spawn(3)]


def check(name, est, se, theory):
    res[name] = {"est": float(est), "se": float(se), "theory": float(theory)}
    if not abs(est - theory) <= 4 * se:
        bad.append(name)


def sums(rng, K, n, gamma, reps):
    global nonfinite
    ssb, ssw = [], []
    done = 0
    while done < reps:
        m = min(20000, reps - done)
        Y = rng.standard_normal((m, K, 1)) * np.sqrt(gamma) + rng.standard_normal((m, K, n))
        ym = Y.mean(2)
        ssb.append(n * ((ym - ym.mean(1, keepdims=True)) ** 2).sum(1))
        ssw.append(((Y - ym[:, :, None]) ** 2).sum((1, 2)))
        done += m
    ssb, ssw = np.concatenate(ssb), np.concatenate(ssw)
    nonfinite += int((~np.isfinite(ssb + ssw)).sum())
    return ssb, ssw


R = 200000
# E1
for K, n in [(3, 3), (10, 3)]:
    for g in (0, 1):
        ssb, ssw = sums(rngs[0], K, n, g, R)
        s = ssw / (K * (n - 1))
        for name, df, x in [("REML", K - 1, 1 / (1 + n * g)), ("ML", K, K / ((K - 1) * (1 + n * g)))]:
            phat = np.mean(ssb / df <= s)
            th = stats.f.cdf(x, K - 1, K * (n - 1))
            check(f"E1 K={K} gamma={g} {name}", phat, np.sqrt(th * (1 - th) / R), th)
# E2
n = 3
for K in (3, 10, 100):
    ssb, ssw = sums(rngs[1], K, n, 0, R)
    u = (ssb / K) / (ssw / (K * (n - 1)))
    h = lambda u: K * (n * np.log((n - 1 + u) / n) - np.log(u))
    lr = np.where(u > 1, h(np.maximum(u, 1)), 0.0)
    for c in (2.706, 3.841):
        ucrit = optimize.brentq(lambda v: h(v) - c, 1, 1e4)
        th = stats.f.sf(ucrit * K / (K - 1), K - 1, K * (n - 1))
        check(f"E2 K={K} c={c}", np.mean(lr > c), np.sqrt(th * (1 - th) / R), th)
# E3
K, n, g = 10, 3, 1
ssb, ssw = sums(rngs[2], K, n, g, R)
s = ssw / (K * (n - 1))
m = K * (n - 1)
lam = 1 + n * g
for name, df in [("REML", K - 1), ("ML", K)]:
    est = np.maximum(0, (ssb / df - s) / n)
    k = K - 1
    c = lam / df  # l = c * chi2_k

    def pos(sv):
        return c * k * stats.chi2.sf(sv / c, k + 2) - sv * stats.chi2.sf(sv / c, k)

    th = integrate.quad(lambda w: pos(w / m) * stats.chi2.pdf(w, m), 0, np.inf)[0] / n
    check(f"E3 mean sigma_b^2 {name}", est.mean(), est.std(ddof=1) / np.sqrt(R), th)
# E4
ni = np.array([1, 1, 1, 1, 1, 2, 2, 8, 8, 20.0])
N, sb, reps = int(ni.sum()), 0.5, 40000
rng = np.random.default_rng(31004)
gam = np.concatenate([[0.0], np.logspace(-3, 3, 600)])
w = ni[None, :] / (1 + ni[None, :] * gam[:, None])  # (G, K)
sw = w.sum(1)
mu_hat, phi_hat, at_top = [], [], 0
for start in range(0, reps, 2000):
    m = min(2000, reps - start)
    b = rng.standard_normal((m, len(ni))) * np.sqrt(sb)
    ym = b + rng.standard_normal((m, len(ni))) / np.sqrt(ni)
    ssw = rng.chisquare(N - len(ni), m)  # クラスタ内の平方和は平均と独立
    mu = (ym @ w.T) / sw  # (m, G)
    Q = ssw[:, None] + (ym**2) @ w.T - mu**2 * sw
    crit = (N - 1) * np.log(Q / (N - 1)) + np.log1p(ni[None, :] * gam[:, None]).sum(1) + np.log(sw)
    j = crit.argmin(1)
    at_top += int((j == len(gam) - 1).sum())
    i = np.arange(m)
    mu_hat.append(mu[i, j])
    phi_hat.append(Q[i, j] / (N - 1) / sw[j])
mu_hat, phi_hat = np.concatenate(mu_hat), np.concatenate(phi_hat)
nonfinite += int((~np.isfinite(mu_hat + phi_hat)).sum())
phi0 = 1 / (ni / (1 + ni * sb)).sum()
v = np.mean(mu_hat**2)
se = np.std(mu_hat**2, ddof=1) / np.sqrt(reps)
res["E4"] = {"var_mu_hat": float(v), "se": float(se), "phi0": float(phi0), "mean_phi_hat": float(phi_hat.mean()),
             "se_phi_hat": float(phi_hat.std(ddof=1) / np.sqrt(reps)), "at_grid_top": at_top}
if not v - phi0 >= -4 * se:
    bad.append("E4")
res["nonfinite"] = nonfinite
res["failed"] = bad
OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
for k_, val in res.items():
    print(k_, val)
raise SystemExit(1 if bad or nonfinite else 0)
