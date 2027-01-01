"""第9章の数値実験。重みの推定量と AIPW の、偏り・標準偏差・95%区間の被覆率を確かめる。

実行の前に固定した設計（結果を見てから変えない）。
- シード 20261231（numpy.random.SeedSequence(20261231).spawn で実験ごとに系列を分ける）。n=1000、反復1500。
- X1,X2 は独立な N(0,1)、logit e = 0.25 + 0.7 X1 + c2 X2^2、Y = A + X1 + X2^2 + N(0,1)。真値 1。
  実験1は c2=-0.2（設計書の表）、実験2は c2=-0.5（効率限界が無限大）。
- 傾向スコアはロジスティック回帰の最尤推定（正しいモデルの説明変数は 1,X1,X2^2、誤ったモデルは 1,X1,X2）で、
  [0.005, 0.995] に切り詰める。結果モデルは群ごとの最小二乗（正しい：1,X1,X2^2、誤り：1,X1,X2）。
  「IPW（真の e）」は切り詰めない真の e を使う。IPW は全体の人数で割る型（ホービッツ・トンプソン型）。
- 95%区間は、推定値 ± 1.96 × sqrt(代入した影響関数の値の標本分散 / n)。局外の推定の補正は入れない。
比べる理論値は check_ch09.theory（格子上の数値積分）で、実験の前に表示する。
合格の基準（実験1だけ）
- 偏り：|平均 - 理論の極限| <= 4×モンテカルロ標準誤差 + 0.01（全6行）。
- 両方正しい AIPW の分散：|n×標本分散/限界 - 1| <= 4×sqrt((尖度-1)/反復数) + 0.02。
- 被覆率：両方正しい、mu だけ正しい、は 0.95 ± 0.02。e だけ正しいは理論の予測値 ± 0.02。
- IPW と e だけ正しい行の標準偏差は、参考として報告し、合否に使わない（重みつきの項の4次の積率が無限大）。
実験2は定理の仮定の外なので、合格の基準を置かず、結果を報告するだけにする。
失敗の条件：ロジスティック回帰のニュートン法が60回で収束しない反復。件数を数え、実験1で1件でもあれば不合格
（除外して数え直さない）。
"""
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from check_ch09 import theory, Phi  # noqa: E402

SEED, N, R, CHUNK = 20261231, 1000, 1500, 250
NAMES = ("ipw_true", "ipw_est", "both", "e_only", "mu_only", "none")


def expit(t):
    return 1 / (1 + np.exp(-t))


def logit_fit(Z, A):
    eta = np.zeros((Z.shape[0], Z.shape[2]))
    done = np.zeros(Z.shape[0], bool)
    for _ in range(60):
        p = expit(np.einsum("rnk,rk->rn", Z, eta))
        g = np.einsum("rnk,rn->rk", Z, A - p)
        H = np.einsum("rnk,rn,rnl->rkl", Z, p * (1 - p), Z)
        step = np.linalg.solve(H, g[..., None])[..., 0]
        eta += step
        done = np.abs(step).max(axis=1) < 1e-9
        if done.all():
            break
    return np.clip(expit(np.einsum("rnk,rk->rn", Z, eta)), 0.005, 0.995), int((~done).sum())


def ols(W, Y, ind):
    M = np.einsum("rnk,rn,rnl->rkl", W, ind, W)
    v = np.einsum("rnk,rn->rk", W, ind * Y)
    return np.einsum("rnk,rk->rn", W, np.linalg.solve(M, v[..., None])[..., 0])


def run(c2, seq):
    rng = np.random.default_rng(seq)
    est = {k: [] for k in NAMES}
    cover = {k: [] for k in NAMES[2:]}
    fails = 0
    for start in range(0, R, CHUNK):
        m = min(CHUNK, R - start)
        x1, x2 = rng.standard_normal((m, N)), rng.standard_normal((m, N))
        e = expit(0.25 + 0.7 * x1 + c2 * x2 ** 2)
        A = (rng.random((m, N)) < e).astype(float)
        Y = A + x1 + x2 ** 2 + rng.standard_normal((m, N))
        one = np.ones_like(x1)
        Z = {True: np.stack([one, x1, x2 ** 2], -1), False: np.stack([one, x1, x2], -1)}
        eh, mh = {}, {}
        for c in (True, False):
            eh[c], f = logit_fit(Z[c], A)
            fails += f
            mh[c] = (ols(Z[c], Y, A), ols(Z[c], Y, 1 - A))
        est["ipw_true"] += list((A * Y / e - (1 - A) * Y / (1 - e)).mean(axis=1))
        est["ipw_est"] += list((A * Y / eh[True] - (1 - A) * Y / (1 - eh[True])).mean(axis=1))
        for name, ce, cm in (("both", True, True), ("e_only", True, False),
                             ("mu_only", False, True), ("none", False, False)):
            m1, m0 = mh[cm]
            D = m1 - m0 + A / eh[ce] * (Y - m1) - (1 - A) / (1 - eh[ce]) * (Y - m0)
            psi = D.mean(axis=1)
            se = D.std(axis=1, ddof=1) / np.sqrt(N)
            est[name] += list(psi)
            cover[name] += list(np.abs(psi - 1) <= 1.96 * se)
    out = {}
    for k in NAMES:
        x = np.array(est[k])
        d = x - x.mean()
        sd = x.std(ddof=1)
        out[k] = dict(mean=float(x.mean()), bias=float(x.mean() - 1), mcse=float(sd / np.sqrt(R)), sd=float(sd),
                      kurt=float((d ** 4).mean() / (d ** 2).mean() ** 2))
        if k in cover:
            out[k]["coverage"] = float(np.mean(cover[k]))
            out[k]["coverage_mcse"] = float(np.sqrt(np.mean(cover[k]) * (1 - np.mean(cover[k])) / R))
    return out, fails


def main():
    th = {c2: theory(c2) for c2 in (-0.2,)}[-0.2]
    pred = {k: 2 * Phi(1.96 * np.sqrt(v["V_naive"] / v["V"])) - 1 for k, v in th.items() if "V_naive" in v}
    print("theory:", {k: (round(float(v["limit"]), 4), round(float(np.sqrt(v["V"] / N)), 4)) for k, v in th.items()})
    print("predicted coverage:", {k: round(float(v), 4) for k, v in pred.items()})
    s1, s2 = np.random.SeedSequence(SEED).spawn(2)
    r1, f1 = run(-0.2, s1)
    r2, f2 = run(-0.5, s2)
    bad = []
    for k in NAMES:
        v = r1[k]
        if abs(v["mean"] - th[k]["limit"]) > 4 * v["mcse"] + 0.01:
            bad.append(f"bias {k}")
    v = r1["both"]
    ratio = N * v["sd"] ** 2 / th["both"]["V"]
    if abs(ratio - 1) > 4 * np.sqrt((v["kurt"] - 1) / R) + 0.02:
        bad.append("variance both")
    for k, target in (("both", 0.95), ("mu_only", 0.95), ("e_only", pred["e_only"])):
        if abs(r1[k]["coverage"] - target) > 0.02:
            bad.append(f"coverage {k}")
    if f1:
        bad.append("newton failures")
    for label, r, f in (("c2=-0.2", r1, f1), ("c2=-0.5", r2, f2)):
        print(label, "newton failures:", f)
        for k in NAMES:
            v = r[k]
            print(f"  {k:8s} bias={v['bias']:+.4f} mcse={v['mcse']:.4f} sd={v['sd']:.4f}"
                  + (f" cover={v['coverage']:.3f}" if "coverage" in v else ""))
    print("variance ratio (both, c2=-0.2):", round(float(ratio), 4))
    res = dict(seed=SEED, n=N, reps=R, c2_02=r1, c2_05=r2, failures=[f1, f2], failed_criteria=bad)
    pathlib.Path(__file__).with_name("sim_ch09_result.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("failed criteria:", bad)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
