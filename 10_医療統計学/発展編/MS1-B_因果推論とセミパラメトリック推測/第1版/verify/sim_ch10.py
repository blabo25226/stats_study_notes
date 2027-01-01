"""第10章の数値実験：2時点・2値で5つの推定法を比べる（証明の代わりではない）。

以下の設定・理論値・合否の基準・失敗の条件は、最初の実行の前に書いて固定した。

目的：例10.1の分布で、同時の効果 E[Y^{11}]-E[Y^{00}]=0.24 の5通りの推定の平均を、理論の極限と比べる。
      (i) L1なしの飽和回帰（(1,1)と(0,0)の組の平均の差）      極限 3/110
      (ii) Y ~ 1 + A0 + L1 + A1 の最小2乗の A0 と A1 の係数の和  極限 0.175
      (iii) 安定化した重み（分母の A1 は L1 の値ごとの割合、A0 は全体の割合）  極限 0.24
      (iv) g-formula（組の割合）                              極限 0.24
      (v) g 推定（e1 は L1 の値ごとの割合、z0=z1=1）            極限 0.24
設定A：P(A1=1|L1)=0.2+0.6 L1。設定B：P(A1=1|L1)=0.02+0.96 L1（重みが不安定になる）。
人数 n=2000、反復 R=4000、シード 20261231（設定ごとに SeedSequence.spawn）。
合否（設定Aだけ）：|平均-極限| <= z*SE。z は両側確率 0.005/5（5個の比較）の点。
      分解能は SE <= 0.02*0.24=0.0048。
設定B：合否をつけない。標準偏差を比べる。予想は sd(iii) > sd(iv)。
失敗の条件：推定に要る組（(a0,l1,a1) の8組）に人がいない反復は、その反復を全方法で除き、件数を報告する。
実行のしかた：観測する (a0,l1,a1,y) の16通りの人数を多項分布で作る（個人ごとの生成と同じ分布）。
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
from scipy.stats import norm

N, R, SEED = 2000, 4000, 20261231
LIMITS = np.array([3 / 110, 0.175, 0.24, 0.24, 0.24])
NAMES = ["naive_noL1", "naive_L1", "iptw", "gformula", "gest"]


def cell_probs(lo: float, hi: float) -> np.ndarray:
    """P(a0,l1,a1,y) を形 (2,2,2,2) で返す。U について周辺化する。"""
    p = np.zeros((2, 2, 2, 2))
    for u in (0, 1):
        for a0 in (0, 1):
            pl = 0.4 + 0.4 * u - 0.2 * a0
            for l1 in (0, 1):
                pa = lo if l1 == 0 else hi
                for a1 in (0, 1):
                    py = 0.7 - 0.3 * u - 0.2 * l1 + 0.1 * a0 + 0.1 * a1
                    base = 0.25 * (pl if l1 else 1 - pl) * (pa if a1 else 1 - pa)
                    p[a0, l1, a1, 1] += base * py
                    p[a0, l1, a1, 0] += base * (1 - py)
    assert abs(p.sum() - 1) < 1e-12
    return p


def estimates(c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """c: (R,2,2,2,2) の人数。推定値 (R',5)、使った反復の指示、重みの最大値。"""
    n3 = c.sum(axis=4).astype(float)            # (a0,l1,a1)
    ok = (n3 > 0).all(axis=(1, 2, 3))
    c, n3 = c[ok].astype(float), n3[ok]
    s3 = c[..., 1]                              # 改善の人数
    ybar = s3 / n3
    n = n3.sum(axis=(1, 2, 3))
    # (i)
    n_a = n3.sum(axis=2)                        # (a0,a1)
    s_a = s3.sum(axis=2)
    e1_ = s_a[:, 1, 1] / n_a[:, 1, 1] - s_a[:, 0, 0] / n_a[:, 0, 0]
    # (ii) 正規方程式
    X = np.array([[1, a0, l1, a1] for a0 in (0, 1) for l1 in (0, 1) for a1 in (0, 1)], float)
    w = n3.reshape(len(n), 8)
    XtX = np.einsum("rk,ki,kj->rij", w, X, X)
    Xty = np.einsum("rk,ki->ri", s3.reshape(len(n), 8), X)
    beta = np.linalg.solve(XtX, Xty[..., None])[..., 0]
    e2_ = beta[:, 1] + beta[:, 3]
    # 傾向スコア
    n_a0 = n3.sum(axis=(2, 3))                  # (a0)
    p_a1_l = n3.sum(axis=1)[:, :, 1] / n3.sum(axis=(1, 3))      # P(A1=1|L1=l)
    d1 = np.stack([1 - p_a1_l, p_a1_l], axis=2)                 # (r,l,a1)
    nu1 = n_a / n_a0[:, :, None]                                # P(a1|a0)
    sw = nu1[:, :, None, :] / d1[:, None, :, :]                 # (r,a0,l,a1)
    num = (s3 * sw).sum(axis=2)
    den = (n3 * sw).sum(axis=2)
    e3_ = num[:, 1, 1] / den[:, 1, 1] - num[:, 0, 0] / den[:, 0, 0]
    # (iv)
    n_al = n3.sum(axis=3)                       # (a0,l)
    pl = n_al / n_a0[:, :, None]
    g = (ybar * pl[:, :, :, None]).sum(axis=2)  # (a0,a1)
    e4_ = g[:, 1, 1] - g[:, 0, 0]
    # (v)
    e = d1[:, None, :, 1]                       # (r,1,l)
    resid = np.stack([-e * np.ones((1, 2, 1)), (1 - e) * np.ones((1, 2, 1))], axis=3)   # (r,a0,l,a1)
    psi1 = (s3 * resid).sum(axis=(1, 2, 3)) / (n3[..., 1] * resid[..., 1]).sum(axis=(1, 2))
    h = s3 - psi1[:, None, None, None] * n3 * np.array([0.0, 1.0])
    mh = h.sum(axis=(2, 3)) / n_a0
    psi0 = mh[:, 1] - mh[:, 0]                  # e0 は全体の割合なので群の平均の差
    e5_ = psi0 + psi1
    return np.stack([e1_, e2_, e3_, e4_, e5_], axis=1), ok, sw.reshape(len(n), 8).max(axis=1)


def run(lo: float, hi: float, ss: np.random.SeedSequence) -> dict:
    rng = np.random.default_rng(ss)
    p = cell_probs(lo, hi)
    c = rng.multinomial(N, p.ravel(), size=R).reshape(R, 2, 2, 2, 2)
    est, ok, wmax = estimates(c)
    mean, sd = est.mean(axis=0), est.std(axis=0, ddof=1)
    se = sd / np.sqrt(len(est))
    return {"failed": int((~ok).sum()), "mean": mean.tolist(), "sd": sd.tolist(), "se": se.tolist(),
            "median_max_weight": float(np.median(wmax))}


def main() -> None:
    print("numpy", np.__version__)
    ssa, ssb = np.random.SeedSequence(SEED).spawn(2)
    A, B = run(0.2, 0.8, ssa), run(0.02, 0.98, ssb)
    z = norm.ppf(1 - 0.005 / 5 / 2)
    dev = np.abs(np.array(A["mean"]) - LIMITS) / np.array(A["se"])
    ok = bool((dev <= z).all() and (np.array(A["se"]) <= 0.02 * 0.24).all())
    for tag, res in (("A", A), ("B", B)):
        print(tag, "failed", res["failed"], "median max weight %.2f" % res["median_max_weight"])
        for k, name in enumerate(NAMES):
            print("  %-11s mean %.5f sd %.5f se %.5f" % (name, res["mean"][k], res["sd"][k], res["se"][k]))
    print("A: deviation/SE", np.round(dev, 2).tolist(), "z", round(float(z), 3), "PASS" if ok else "FAIL")
    print("B: sd(iptw)/sd(gformula) = %.2f" % (B["sd"][2] / B["sd"][3]))
    out = pathlib.Path(__file__).with_name("sim_ch10_result.json")
    out.write_text(json.dumps({"A": A, "B": B, "pass": ok}, indent=1), encoding="utf-8")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
