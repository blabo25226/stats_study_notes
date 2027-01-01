"""第16章の乱数実験。以下の条件と合否の基準は、結果を見る前に決めて固定した。

シード 20261239（20261223+16）。SeedSequence を実験ごとに spawn する。反復数 R=200000。
(1) 選択確率: N(0,1) から n=25,100,1600。AIC は P(chi2_1>2)、BIC は P(chi2_1>log n)、
    一つ抜き交差検証は P(F(1,n-1)>(2n-1)/(n-1))（いずれも有限の n で厳密）。
    合格: |推定 - 理論| <= 3.3 SE（9個の比較）、SE <= 0.0012。
(2) 偏り: 平均4・分散9の負の二項分布にポアソンモデルを当てはめる。n=400。
    E[n(Xbar-4)log Xbar] を調べる（n(Xbar-4)log4 を引いた対照変量。期待値は0なので偏らない）。
    漸近値は kappa=9/4。合格: |推定-2.25| <= 3 SE + 0.05（有限の n の補正の許容）。
(3) 定理16(多面体): 2変数 Lasso。X は 3x2（相関あり）、mu=X(0.8,0)、sigma=1、lambda=0.8。
    事象 {M={1,2}, s=(+,+)}, {M={1}, s=(+)} ごとに、条件つきの U が一様かを
    コルモゴロフ・スミルノフ距離 D で調べる。合格: D*sqrt(件数) < 1.95（水準約0.001）。
    選ばれた対象 eta^T mu の 95% 区間の被覆も 0.95 との差が 3 SE 以内。
(4) 予備検定: n=(10,40)、sd=(2,1)。check_ch16.py の積分値との差が 3.3 SE 以内（3手順）。
失敗した比較があれば非0で終了する。
"""
import math
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import special, stats

SEED = 20261239
R = 200_000
fails = []


def judge(name, ok, msg):
    print(("OK   " if ok else "FAIL ") + name + " " + msg)
    return None if ok else name


def exp_select(ss):
    rng = np.random.default_rng(ss)
    out = []
    for n in (25, 100, 1600):
        # Xbar と偏差平方和は独立: 正確な分布から直接つくる
        xbar = rng.standard_normal(R) / math.sqrt(n)
        s2 = rng.chisquare(n - 1, R) / n
        T = n * xbar**2
        cv1 = (n / (n - 1)) ** 2 * s2
        cv0 = s2 + xbar**2
        for name, est, th in (
            ("AIC", np.mean(T > 2), stats.chi2.sf(2, 1)),
            ("BIC", np.mean(T > math.log(n)), stats.chi2.sf(math.log(n), 1)),
            ("CV", np.mean(cv1 < cv0), stats.f.sf((2 * n - 1) / (n - 1), 1, n - 1)),
        ):
            se = math.sqrt(est * (1 - est) / R)
            out.append(judge(f"select {name} n={n}", abs(est - th) <= 3.3 * se and se <= 0.0012,
                             f"est={est:.4f} theory={th:.4f} se={se:.4f}"))
    return out


def exp_bias(ss):
    rng = np.random.default_rng(ss)
    n, mu, var = 400, 4.0, 9.0
    p = mu / var
    r = mu * p / (1 - p)
    total = rng.negative_binomial(n * r, p, R)  # 和も負の二項
    xbar = total / n
    d = n * (xbar - mu) * (np.log(xbar) - math.log(mu))
    est, se = d.mean(), d.std(ddof=1) / math.sqrt(R)
    return [judge("bias poisson", abs(est - 2.25) <= 3 * se + 0.05, f"est={est:.4f} kappa=2.25 se={se:.4f}")]


def exp_poly(ss):
    rng = np.random.default_rng(ss)
    X = np.array([[1.0, 0.6], [0.0, 0.8], [0.0, 0.0]])
    lam = 0.8
    mu = X @ np.array([0.8, 0.0])
    Y = mu + rng.standard_normal((R * 2, 3))
    G = X.T @ X
    z = Y @ X
    beta = np.zeros_like(z)
    for _ in range(200):  # 座標降下法
        for j in range(2):
            k = 1 - j
            r = z[:, j] - G[j, k] * beta[:, k]
            beta[:, j] = np.sign(r) * np.maximum(np.abs(r) - lam, 0) / G[j, j]
    out = []
    for M, s in (((0, 1), (1, 1)), ((0,), (1,))):
        M, s = list(M), np.array(s, float)
        other = [j for j in range(2) if j not in M]
        sel = np.ones(len(Y), bool)
        for j in range(2):
            sel &= (beta[:, j] > 0) if j in M else (beta[:, j] == 0)
        XM = X[:, M]
        Gi = np.linalg.inv(XM.T @ XM)
        # 命題の不等式を AY <= b の形にする
        A1 = -np.diag(s) @ Gi @ XM.T
        b1 = -np.diag(s) @ Gi @ (lam * s)
        rows, bs = [A1], [b1]
        if other:
            Xo = X[:, other]
            P = XM @ Gi @ XM.T
            L = Xo.T @ (np.eye(3) - P)
            off = lam * Xo.T @ XM @ Gi @ s
            rows += [L, -L]
            bs += [lam - off, lam + off]
        A, b = np.vstack(rows), np.concatenate(bs)
        poly = np.all(Y @ A.T <= b, axis=1)
        out.append(judge(f"lasso event M={M}", np.mean(poly != sel) < 1e-4, f"mismatch={np.mean(poly != sel):.2e}"))
        eta = XM @ Gi[:, 0]
        Ys = Y[poly]
        T = Ys @ eta
        s2 = eta @ eta
        c = eta / s2
        W = Ys - np.outer(T, c)
        Ac = A @ c
        res = b - W @ A.T
        neg, pos = Ac < -1e-12, Ac > 1e-12
        lo = np.max(res[:, neg] / Ac[neg], axis=1) if neg.any() else np.full(len(T), -np.inf)
        hi = np.min(res[:, pos] / Ac[pos], axis=1) if pos.any() else np.full(len(T), np.inf)
        sd = math.sqrt(s2)
        m = eta @ mu
        # 右の裾での桁落ちを避けて計算する
        a_, b_, t_ = (lo - m) / sd, (hi - m) / sd, (T - m) / sd
        flip = a_ > 0
        num = np.where(flip, special.ndtr(-a_) - special.ndtr(-t_), special.ndtr(t_) - special.ndtr(a_))
        den = np.where(flip, special.ndtr(-a_) - special.ndtr(-b_), special.ndtr(b_) - special.ndtr(a_))
        U = num / den
        U.sort()
        k = len(U)
        grid = np.arange(1, k + 1) / k
        D = max(np.max(grid - U), np.max(U - grid + 1 / k))
        out.append(judge(f"uniform M={M}", D * math.sqrt(k) < 1.95, f"n={k} D*sqrt(n)={D*math.sqrt(k):.3f}"))
        cov = np.mean((U >= 0.025) & (U <= 0.975))
        se = math.sqrt(0.95 * 0.05 / k)
        out.append(judge(f"coverage M={M}", abs(cov - 0.95) <= 3 * se, f"cov={cov:.4f} se={se:.4f}"))
    return out


def exp_pretest(ss):
    rng = np.random.default_rng(ss)
    n1, n2 = 10, 40
    nu1, nu2 = n1 - 1, n2 - 1
    d = rng.standard_normal(R) * math.sqrt(4 / n1 + 1 / n2)
    a = 4 * rng.chisquare(nu1, R) / nu1
    b = rng.chisquare(nu2, R) / nu2
    sp = (nu1 * a + nu2 * b) / (nu1 + nu2)
    rS = np.abs(d) > stats.t.ppf(0.975, nu1 + nu2) * np.sqrt(sp * (1 / n1 + 1 / n2))
    se2 = a / n1 + b / n2
    df = se2**2 / ((a / n1) ** 2 / nu1 + (b / n2) ** 2 / nu2)
    rW = np.abs(d) > stats.t.ppf(0.975, df) * np.sqrt(se2)
    lo, hi = stats.f.ppf([0.025, 0.975], nu1, nu2)
    keep = (a / b >= lo) & (a / b <= hi)
    out = []
    # check_ch16.py の積分値
    for name, x, th in (("pretest", np.where(keep, rS, rW), None), ("student", rS, None), ("welch", rW, None)):
        out.append((name, x.mean(), math.sqrt(x.mean() * (1 - x.mean()) / R)))
    return out


def main():
    ss = np.random.SeedSequence(SEED).spawn(4)
    with ProcessPoolExecutor(4) as ex:
        f1 = ex.submit(exp_select, ss[0])
        f2 = ex.submit(exp_bias, ss[1])
        f3 = ex.submit(exp_poly, ss[2])
        f4 = ex.submit(exp_pretest, ss[3])
        res = f1.result() + f2.result() + f3.result()
        pre = f4.result()
    theory = {"pretest": PRE_TH[0], "student": PRE_TH[1], "welch": PRE_TH[2]}
    for name, est, se in pre:
        res.append(judge(f"pretest sim {name}", abs(est - theory[name]) <= 3.3 * se,
                         f"est={est:.4f} integral={theory[name]:.4f} se={se:.4f}"))
    bad = [x for x in res if x]
    print("failed:", bad)
    sys.exit(1 if bad else 0)


# check_ch16.py の数値積分の値（小数4桁。丸めの誤差は SE の1割以下）
PRE_TH = (0.0729, 0.1825, 0.0511)

if __name__ == "__main__":
    main()
