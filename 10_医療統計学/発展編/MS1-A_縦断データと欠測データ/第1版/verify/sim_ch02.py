"""MS1-A 第2章の乱数実験：少数クラスタでの対数オッズ比のワルド検定の第1種過誤。

実行の前に決めたこと（結果を見て変えない）。
帰無仮説 H0: 2群の割合は同じ（真の割合 p=0.3）。両側5%。
クラスタの割合 ~ Beta(a, b)、平均 0.3、級内相関 0.05（a+b=1/0.05-1=19）。クラスタ内は二項分布。
各群 k=K/2 クラスタ。反復 40000。検定は beta_hat/SE を 1.960 または t_{K-2} の点と比べる。
分散は、素朴（補正なし）、KC、MD の3種類。

実験A（大きさ m=20 で等しい）
  理論値の代わりに設計書の表（40000回）の値を参照値とする。
  合格：|実験値 - 参照値| <= 3*sqrt(2)*MCSE（両方にモンテカルロ誤差があるため）。
  K=6 は全列挙（乱数なし）の厳密値も計算し、合格：|実験値 - 厳密値| <= 3*MCSE。
実験B（大きさが不均等：各群で1クラスタが100人、残りは10人。作業相関は独立と、rho=0.05 を既知とした交換可能）
  参照値はない。判定：KC と t_{K-2} の組の実験値が 0.05+3*MCSE（0.0533）を超える K があれば
  「等しい大きさのときの結論（KC と t が名目に近い）は、この不均等な設定には持ち越せない」と書く。
失敗の条件：どちらかの群の p_hat が 0 か 1（対数オッズが定義できない）、または SE が 0。
失敗した反復は棄却しないと数え、件数を報告する。
シード：20261229（SeedSequence で設定ごとに分ける）。
"""
import itertools
import json
import math
import pathlib
import sys

import numpy as np
from scipy import stats

R = 40000
P, RHO, M = 0.3, 0.05, 20
A, B = P * (1 / RHO - 1), (1 - P) * (1 / RHO - 1)
KS = [6, 10, 20, 40]
REF = {  # 設計書の表：素朴z, 素朴t, KCz, KCt, MDz, MDt
    6: [.176, .079, .114, .044, .067, .024],
    10: [.116, .071, .084, .048, .058, .031],
    20: [.078, .060, .065, .048, .052, .039],
    40: [.062, .053, .055, .047, .049, .042],
}
NAMES = ["naive_z", "naive_t", "kc_z", "kc_t", "md_z", "md_t"]


def reject(counts, sizes, weights, K):
    """counts: (R, 2, k) の件数。sizes, weights: (k,)。各群の推定は重みつき平均。
    戻り値: 6通りの棄却の指示 (R, 6) と失敗の指示 (R,)。"""
    w = weights / weights.sum()          # てこ比（H_ii の固有値）
    ybar = counts / sizes                # (R,2,k)
    p = ybar @ w                         # (R,2)
    dev = ybar - p[..., None]
    with np.errstate(divide="ignore", invalid="ignore"):
        s = p * (1 - p)
        beta = np.log(p[:, 1] / (1 - p[:, 1])) - np.log(p[:, 0] / (1 - p[:, 0]))
        out, ses = [], []
        for power in (0.0, 0.5, 1.0):    # 素朴, KC, MD の残差の倍率 (1-w)^(-power)
            u = w * dev * (1 - w) ** (-power)
            var = ((u ** 2).sum(axis=2) / s ** 2).sum(axis=1)
            se = np.sqrt(var)
            ses.append(se)
            z = np.abs(beta / se)
            out += [z > 1.960, z > stats.t.ppf(0.975, K - 2)]
    fail = ((p <= 1e-12) | (p >= 1 - 1e-12)).any(axis=1) | (ses[0] <= 1e-12)
    rej = np.stack(out, axis=1) & ~fail[:, None]
    return rej, fail


def simulate(rng, sizes, weights, K):
    k = K // 2
    pr = rng.beta(A, B, size=(R, 2, k))
    counts = rng.binomial(sizes.astype(int), pr)
    rej, fail = reject(counts, sizes, weights, K)
    return rej.mean(axis=0), int(fail.sum())


def exact_k6():
    k, K = 3, 6
    pmf = stats.betabinom.pmf(np.arange(M + 1), M, A, B)
    combos = np.array(list(itertools.combinations_with_replacement(range(M + 1), k)))
    mult = np.array([math.factorial(k) // math.prod(math.factorial(c) for c in np.unique(row, return_counts=True)[1])
                     for row in combos])
    prob = mult * pmf[combos].prod(axis=1)
    n = len(combos)
    total = np.zeros(6)
    failp = 0.0
    sizes = np.full(k, float(M))
    for i in range(n):
        counts = np.empty((n, 2, k))
        counts[:, 0, :] = combos[i]
        counts[:, 1, :] = combos
        rej, fail = reject(counts, sizes, sizes, K)
        total += prob[i] * (prob @ rej)
        failp += prob[i] * float(prob @ fail)
    assert abs(prob.sum() - 1) < 1e-10
    return total, failp


def main():
    ok = True
    result = {}
    seeds = np.random.SeedSequence(20261229).spawn(20)
    idx = 0
    exact, failp = exact_k6()
    result["exact_K6"] = dict(zip(NAMES, map(float, exact)))
    print("exact K=6:", " ".join(f"{v:.4f}" for v in exact), f"P(fail)={failp:.2e}")
    for K in KS:
        k = K // 2
        sizes = np.full(k, float(M))
        rate, fails = simulate(np.random.default_rng(seeds[idx]), sizes, sizes, K)
        idx += 1
        ref = np.array(REF[K])
        mcse = np.sqrt(ref * (1 - ref) / R)
        passed = np.abs(rate - ref) <= 3 * np.sqrt(2) * mcse
        ok &= bool(passed.all())
        result[f"A_K{K}"] = {"rate": dict(zip(NAMES, map(float, rate))), "fail": fails}
        print(f"A K={K}:", " ".join(f"{v:.4f}" for v in rate), "pass", passed.astype(int), "fail", fails)
        if K == 6:
            m2 = np.sqrt(exact * (1 - exact) / R)
            p2 = np.abs(rate - exact) <= 3 * m2
            ok &= bool(p2.all())
            print("  vs exact pass", p2.astype(int))
    for label in ("ind", "exch"):
        for K in KS:
            k = K // 2
            sizes = np.array([100.0] + [10.0] * (k - 1))
            weights = sizes if label == "ind" else sizes / (1 + (sizes - 1) * RHO)
            rate, fails = simulate(np.random.default_rng(seeds[idx]), sizes, weights, K)
            idx += 1
            result[f"B_{label}_K{K}"] = {"rate": dict(zip(NAMES, map(float, rate))), "fail": fails}
            print(f"B {label} K={K}:", " ".join(f"{v:.4f}" for v in rate), "fail", fails)
    (pathlib.Path(__file__).parent / "sim_ch02_result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("ALL PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
