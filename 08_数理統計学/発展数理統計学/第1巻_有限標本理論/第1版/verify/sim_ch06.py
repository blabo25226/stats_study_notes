"""第6章の数値実験：ジェームズ・スタイン推定量の損失を直接平均し、ポアソン混合の級数の理論値と比べる。

結果を見る前に固定した設定と基準（変えない）:
- X ~ N_p(θ, I)、θ = (t, 0, ..., 0)、t ∈ {0, 1, 2, 4}、損失 |δ_JS(X) - θ|^2、c = p-2。
- 理論値 m = p - (p-2)^2 E|X|^{-2}、E|X|^{-2} = Σ_k Po(k; t^2/2) / (p-2+2k)。
- 反復 R = 400000（50000 ずつ）。シード numpy.random.SeedSequence(20261223 + 6) を条件ごとに spawn。
- 合否は p ∈ {5, 6, 10} の 12 通りだけに課す（p ≤ 4 は E|X|^{-4} = ∞ で損失の分散が無限）。
  |平均 - m| ≤ z·SE（z は両側確率 0.005/12 に対応する値）かつ SE ≤ 0.02·m。
  1つでも外れたら非0で終了する。p ∈ {3, 4} は参考値として表示するだけ。
図 figs/ch06_js_risk.pdf は理論値だけから描く（乱数を使わない）。
"""
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy import stats

PS = [3, 4, 5, 6, 10]
JUDGED = {5, 6, 10}
TS = [0.0, 1.0, 2.0, 4.0]
R, CHUNK = 400_000, 50_000


def theory(p, t):
    k = np.arange(600)
    lam = t * t
    pm = stats.poisson.pmf(k, lam / 2) if lam > 0 else (k == 0).astype(float)
    return p - (p - 2) ** 2 * float(np.sum(pm / (p - 2 + 2 * k)))


def run(job):
    p, t, seq = job
    rng = np.random.default_rng(seq)
    theta = np.zeros(p)
    theta[0] = t
    losses = []
    for _ in range(R // CHUNK):
        x = theta + rng.standard_normal((CHUNK, p))
        d = (1 - (p - 2) / np.sum(x * x, axis=1))[:, None] * x
        losses.append(np.sum((d - theta) ** 2, axis=1))
    v = np.concatenate(losses)
    return p, t, float(v.mean()), float(v.std(ddof=1) / np.sqrt(v.size))


def figure():
    out = pathlib.Path(__file__).resolve().parent.parent / "figs"
    out.mkdir(exist_ok=True)
    ts = np.linspace(0, 8, 161)
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    for p, ls in zip([3, 4, 5, 8, 10], ["-", "--", "-.", (0, (5, 1, 1, 1, 1, 1)), ":"]):
        ax.plot(ts, [theory(p, t) / p for t in ts], ls=ls, lw=1.8, label=f"$p={p}$")
    ax.axhline(1.0, color="gray", lw=1.2, label=r"$p=2$ ($=X$)")
    ax.set_xlabel(r"$|\theta|$")
    ax.set_ylabel(r"$R(\theta,\delta^{JS})/p$")
    ax.set_ylim(0, 1.08)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "ch06_js_risk.pdf", metadata={"CreationDate": None})


def main():
    print("numpy", np.__version__, "scipy", scipy.__version__, "python", sys.version.split()[0])
    figure()
    conds = [(p, t) for p in PS for t in TS]
    seqs = np.random.SeedSequence(20261223 + 6).spawn(len(conds))
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(run, [(p, t, s) for (p, t), s in zip(conds, seqs)]))
    z = stats.norm.ppf(1 - 0.005 / 12 / 2)
    bad = 0
    for p, t, m_hat, se in res:
        m = theory(p, t)
        judged = p in JUDGED
        passed = abs(m_hat - m) <= z * se and se <= 0.02 * m
        bad += judged and not passed
        tag = ("OK" if passed else "NG") if judged else "参考"
        print(f"p={p:2d} t={t:.0f} mean={m_hat:.4f} theory={m:.4f} se={se:.4f} "
              f"dev/se={(m_hat - m) / se:+.2f} {tag}")
    print(f"z={z:.3f} 不合格 {bad} / 12")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
