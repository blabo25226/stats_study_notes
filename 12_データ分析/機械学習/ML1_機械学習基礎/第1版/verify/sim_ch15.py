"""第15章の数値実験：シャープレイ値の厳密な計算と、並べ替えの標本による推定。

目的：並べ方を標本にした推定が、厳密なシャープレイ値に 1/sqrt(M) の速さで近づくかを調べる。
比べる理論値と導出箇所：本文 15.6 節（推定量は不偏で、分散は1項の分散の 1/M）。
したがって RMSE は M^(-1/2) に比例し、M=100 と M=10000 の比は 10 になる。
実行の前に書いた設定と合否の基準（結果を見てから変えない）。
模型：p=8、X は平均0・分散1・共通相関0.5の正規分布。
  f(x)=b'x + x1*x2 + x3*x4*x5, b=(1,.8,.6,.4,.2,0,0,0)、説明する点 x=(1,-1,1,.5,-.5,1,2,-1)。
ゲーム：周辺型 v(S)=E f(x_S,X_C)、条件付き型 v(S)=E[f(X)|X_S=x_S]（正規分布の積の平均の公式で厳密に計算）。
シード：20261501, 20261502, 20261503。M in {100,1000,10000}、反復 R=200。
2つのゲームは同じ並べ方で推定する（対応のある比較）。
合格の基準（どれか1つでも外れたら失敗、非0で終了）：
  C1 各シード・各M・各変数・各ゲームで、R回の推定の平均と厳密値の差が、平均の標準誤差の4倍以内
     （標準誤差が1e-12未満の変数は、差が1e-9以内）。
  C2 RMSE（8変数の2乗誤差の平均の平方根）の M=100 と M=10000 の比が 7 以上 14 以下（理論値10）。
  C3 どの並べ方でも、増分の和が v(N)-v(空) に 1e-9 以内で一致する。
  C4 条件付き型と周辺型の差の推定（同じ並べ方）も、C1 と同じ基準で厳密な差に一致する。
  C5 x6,x7,x8 の厳密値は、周辺型で絶対値1e-12以下、条件付き型で絶対値0.01より大きい。
"""
import itertools
import pathlib
import platform
import sys
from importlib.metadata import version
from math import factorial

import numpy as np

P, RHO, R = 8, 0.5, 200
BETA = np.array([1, .8, .6, .4, .2, 0, 0, 0.])
X = np.array([1, -1, 1, .5, -.5, 1, 2, -1.])
SIG = np.full((P, P), RHO) + (1 - RHO) * np.eye(P)
SEEDS = [20261501, 20261502, 20261503]
MS = [100, 1000, 10000]
PAIR, TRIPLE = (0, 1), (2, 3, 4)


def moments(mask, conditional):
    """S=mask を与えたときの X の平均ベクトルと共分散（S の成分は x で固定）。"""
    S = [j for j in range(P) if mask >> j & 1]
    C = [j for j in range(P) if not mask >> j & 1]
    m, cov = np.zeros(P), np.zeros((P, P))
    m[S] = X[S]
    if C:
        if conditional and S:
            K = SIG[np.ix_(C, S)] @ np.linalg.inv(SIG[np.ix_(S, S)])
            m[C] = K @ X[S]
            cov[np.ix_(C, C)] = SIG[np.ix_(C, C)] - K @ SIG[np.ix_(S, C)]
        else:
            cov[np.ix_(C, C)] = SIG[np.ix_(C, C)]
    return m, cov


def value(mask, conditional):
    m, c = moments(mask, conditional)
    a, b = PAIR
    i, j, k = TRIPLE
    return (BETA @ m + m[a] * m[b] + c[a, b]
            + m[i] * m[j] * m[k] + m[i] * c[j, k] + m[j] * c[i, k] + m[k] * c[i, j])


def table(conditional):
    return np.array([value(s, conditional) for s in range(1 << P)])


def exact(v):
    phi = np.zeros(P)
    for j in range(P):
        for s in range(1 << P):
            if not s >> j & 1:
                k = bin(s).count("1")
                phi[j] += factorial(k) * factorial(P - k - 1) / factorial(P) * (v[s | 1 << j] - v[s])
    return phi


def sample(rng, vs, M):
    """R回分の推定。戻り値の形は (ゲーム数, R, P)。"""
    out = np.zeros((len(vs), R, P))
    for r in range(R):
        perm = np.argsort(rng.random((M, P)), axis=1)
        bits = (1 << perm).astype(np.int64)
        after = np.cumsum(bits, axis=1)
        before = after - bits
        for g, v in enumerate(vs):
            inc = v[after] - v[before]
            assert np.max(np.abs(inc.sum(axis=1) - (v[-1] - v[0]))) < 1e-9, "C3"
            out[g, r] = np.bincount(perm.ravel(), weights=inc.ravel(), minlength=P) / M
    return out


def check_mean(est, truth, label):
    mean, se = est.mean(axis=0), est.std(axis=0, ddof=1) / np.sqrt(len(est))
    worst = 0.0
    for j in range(P):
        if se[j] < 1e-12:
            assert abs(mean[j] - truth[j]) < 1e-9, (label, j)
        else:
            z = abs(mean[j] - truth[j]) / se[j]
            worst = max(worst, z)
            assert z <= 4, (label, j, z)
    return worst


def main():
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {version('scipy')}")
    vs = [table(False), table(True)]
    ex = [exact(v) for v in vs]
    assert np.max(np.abs(ex[0][5:])) < 1e-12 and np.min(np.abs(ex[1][5:])) > 0.01, "C5"
    print("exact marginal   ", np.round(ex[0], 4))
    print("exact conditional", np.round(ex[1], 4))
    rmse = np.zeros((len(SEEDS), len(MS), 2))
    sd1000 = None
    for a, seed in enumerate(SEEDS):
        rng = np.random.default_rng(seed)
        worst = 0.0
        for b, M in enumerate(MS):
            est = sample(rng, vs, M)
            for g in range(2):
                worst = max(worst, check_mean(est[g], ex[g], (seed, M, g)))
                rmse[a, b, g] = np.sqrt(np.mean((est[g] - ex[g]) ** 2))
            worst = max(worst, check_mean(est[1] - est[0], ex[1] - ex[0], (seed, M, "diff")))
            if a == 0 and M == 1000:
                sd1000 = est.std(axis=1, ddof=1)
        ratio = rmse[a, 0] / rmse[a, 2]
        assert np.all((ratio >= 7) & (ratio <= 14)), ("C2", ratio)
        print(f"seed {seed}: max z {worst:.2f}, rmse ratio {np.round(ratio, 2)}, rmse {np.round(rmse[a].T, 5).tolist()}")
    figs = pathlib.Path(__file__).resolve().parent.parent / "figs"
    write_outputs(figs, ex, sd1000, rmse)
    print("all criteria passed")


def write_outputs(figs, ex, sd, rmse_seeds):
    rmse = rmse_seeds.mean(axis=0)
    def row(name, vals, fmt):
        return name + " & " + " & ".join(f"${fmt.format(v)}$" for v in vals) + r" \\"
    lines = [r"\begin{tabular}{l" + "r" * P + "}", r"\toprule",
             " & " + " & ".join(f"$x_{j + 1}$" for j in range(P)) + r" \\", r"\midrule",
             row("周辺型（厳密）", np.where(np.abs(ex[0]) < 1e-12, 0, ex[0]), "{:.3f}"),
             row("条件付き型（厳密）", ex[1], "{:.3f}"), r"\midrule",
             row("周辺型の標準偏差", sd[0], "{:.4f}"), row("条件付き型の標準偏差", sd[1], "{:.4f}"),
             r"\bottomrule", r"\end{tabular}", ""]
    (figs / "ch15_table.tex").write_text("\n".join(lines), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Yu Gothic", "Meiryo", "MS Gothic"], "font.size": 9,
                         "pdf.fonttype": 42, "axes.unicode_minus": False})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for g, (lab, mk) in enumerate([("周辺型", "o"), ("条件付き型", "s")]):
        err = [rmse[:, g] - rmse_seeds[:, :, g].min(axis=0), rmse_seeds[:, :, g].max(axis=0) - rmse[:, g]]
        a1.errorbar(MS, rmse[:, g], yerr=err, fmt=mk + "-", capsize=3, label=lab, color=f"C{g}")
    a1.set_xscale("log")
    a1.set_yscale("log")
    a1.loglog(MS, rmse[0, 0] * np.sqrt(MS[0] / np.array(MS)), ":", color="gray", label="傾き -1/2")
    a1.set_xlabel("並べ方の数 M")
    a1.set_ylabel("RMSE")
    a1.legend(frameon=False)
    idx = np.arange(P)
    a2.bar(idx - 0.2, ex[0], 0.4, label="周辺型")
    a2.bar(idx + 0.2, ex[1], 0.4, label="条件付き型")
    a2.axhline(0, color="black", lw=0.6)
    a2.set_xticks(idx, [f"x{j + 1}" for j in idx])
    a2.set_ylabel("シャープレイ値")
    a2.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(figs / "ch15_sim.pdf")


if __name__ == "__main__":
    sys.exit(main())
