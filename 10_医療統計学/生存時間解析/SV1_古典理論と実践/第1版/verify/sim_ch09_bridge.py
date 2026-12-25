"""SV1 第9章の橋の実験: 逆ガウス分布のデータにコックスモデルを当て、シェーンフェルド残差を見る。

以下の設定と合否の基準は、実行前に書いて固定した。
  モデル: 健康状態 X(t) = x0 - t + B(t) が初めて0に着く時刻 T。T は逆ガウス分布（平均 x0、形状 x0^2）。
          群0は x0=2、群1は x0=1。各群200人、打ち切りなし。反復 R=400、seed=20261225。
  当てはめ: 共変量は群の指示1個の部分尤度の最大化。尺度化シェーンフェルド残差 beta_hat + d*y_j/I。
            比例性のスコア検定（定理9.9の (1)、g(t)=log t、上側5%点 3.841）。
  区切り: (0,1], (1,2], (2,無限大)。各区間で尺度化残差を平均し、反復で平均する。
  対照: 群0が率1、群1が率2の指数分布（比例ハザード）で、同じ手順。
  判定:
    J1 逆ガウスのデータでの棄却率が 0.9 以上。
    J2 区間ごとの残差の平均が、時間の順に下がる（隣どうしの差が合成 MCSE の3倍を超える）。
    J3 対照の棄却率が 0.05 から 3*sqrt(0.05*0.95/R) 以内。
"""
import json
import pathlib
import sys

import numpy as np
import scipy
from scipy.stats import invgauss

HERE = pathlib.Path(__file__).resolve().parent
SEED, R, M = 20261225, 400, 200
CUTS = (0.0, 1.0, 2.0, np.inf)


def one(t, z):
    o = np.argsort(t)
    t, z = t[o], z[o]
    n = len(t)
    n1 = np.cumsum(z[::-1])[::-1]
    n0 = np.arange(n, 0, -1) - n1
    b = 0.0
    for _ in range(50):
        p = n1 * np.exp(b) / (n1 * np.exp(b) + n0)
        step = np.sum(z - p) / np.sum(p * (1 - p))
        b += float(np.clip(step, -1, 1))
        if abs(step) < 1e-10:
            break
    p = n1 * np.exp(b) / (n1 * np.exp(b) + n0)
    y, V = z - p, p * (1 - p)
    assert abs(y.sum()) < 1e-6
    g = np.log(t)
    J = np.sum(g * g * V) - np.sum(g * V) ** 2 / V.sum()
    stat = np.sum(g * y) ** 2 / J
    scaled = b + n * y / V.sum()
    means = [scaled[(t > lo) & (t <= hi)].mean() for lo, hi in zip(CUTS[:-1], CUTS[1:])]
    return b, stat, means


def experiment(rng, sampler):
    z = np.r_[np.zeros(M), np.ones(M)]
    rows = [one(sampler(rng), z) for _ in range(R)]
    b = np.array([r[0] for r in rows])
    rej = np.mean([r[1] > 3.841 for r in rows])
    m = np.array([r[2] for r in rows])
    return {"beta_mean": float(b.mean()), "beta_mcse": float(b.std(ddof=1) / np.sqrt(R)),
            "reject": float(rej), "period_mean": m.mean(0).tolist(),
            "period_mcse": (m.std(0, ddof=1) / np.sqrt(R)).tolist()}


def true_log_hr(t):
    def haz(x0):
        d = invgauss(mu=1 / x0, scale=x0 ** 2)  # 平均 x0、形状 x0^2
        return d.pdf(t) / d.sf(t)
    return float(np.log(haz(1.0) / haz(2.0)))


def main():
    print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__)
    sa, sb = np.random.SeedSequence(SEED).spawn(2)
    ig = experiment(np.random.default_rng(sa),
                    lambda g: np.r_[g.wald(2.0, 4.0, M), g.wald(1.0, 1.0, M)])
    ctl = experiment(np.random.default_rng(sb),
                     lambda g: np.r_[g.exponential(1.0, M), g.exponential(0.5, M)])
    truth = {str(t): true_log_hr(t) for t in (0.5, 1.5, 3.0)}
    m, s = ig["period_mean"], ig["period_mcse"]
    judge = {
        "J1": ig["reject"] >= 0.9,
        "J2": all(m[i] - m[i + 1] > 3 * np.hypot(s[i], s[i + 1]) for i in range(2)),
        "J3": abs(ctl["reject"] - 0.05) <= 3 * np.sqrt(0.05 * 0.95 / R),
    }
    judge = {k: bool(v) for k, v in judge.items()}
    out = {"seed": SEED, "inverse_gaussian": ig, "control": ctl, "true_log_hr": truth, "judge": judge}
    print(json.dumps(out, indent=1))
    (HERE / "sim_ch09_bridge_result.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    if not all(judge.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
