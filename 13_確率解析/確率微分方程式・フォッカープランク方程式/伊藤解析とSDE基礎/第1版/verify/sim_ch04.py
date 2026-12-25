"""第4章の数値実験：M_t = int W dW を、時計 <M>_t = int W^2 ds が s=1 に達する所で止める。

目的と比べる理論値（本文 4.7 節、定理「ダンビス・デュビンス・シュワルツ」）
  分割して止める方（split）：階段にした被積分過程の積分を時間変更の定理で止めた値は、刻み幅によらず N(0,1)。
    理論値は 平均 0、分散 1、E[M^4] = 3、P(M<=1) = Phi(1)。
  格子の時刻で止める方（grid）：E[M_K^2] = E[A_K]（任意停止）。A_K - 1 >= 0 が離散化の偏り。
    理論値は E[M_K^2 - A_K] = 0。偏り E[A_K]-1 は合否の対象にせず、値を報告する。
誤差の分け方：split には離散化の偏りがない（統計誤差だけ）。grid の分散の偏りは E[A_K]-1（離散化誤差）で、
  M_K^2 - A_K の平均は統計誤差だけをもつ。
設定（実行前に固定）
  シード 20261225、各 h で N = 200000 本、h = 0.02 と 0.005。SeedSequence を h ごと・塊ごとに spawn する。
  合否：10項目（split 4項目 x 2 つの h、grid の M_K^2-A_K の平均 x 2 つの h）。
    ずれ |推定 - 理論| <= z * SE、z は両側確率 0.005/10 の点（3.481）。
    分解能 SE <= 0.02 * |理論値|。理論値が 0 の項目は尺度 1 に対して SE <= 0.02。
  失敗条件：どれかが不合格なら非0で終了する。シードを変えてやり直さない。
  比較（合否なし）：時計を使わず固定した時刻 t=1 で止めた値 (W_1^2-1)/2 の平均・分散・歪度。
実行：python sim_ch04.py  （図 ../figs/ch04_sim.pdf、結果 sim_ch04_result.json を作る）
"""
import json
import pathlib
import platform
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy
from scipy.stats import norm

HERE = pathlib.Path(__file__).resolve().parent
SEED = 20261225
N = 200_000
HS = (0.02, 0.005)
CHUNKS = 8
K_TESTS = 10
Z = float(norm.ppf(1 - 0.005 / K_TESTS / 2))
S_TARGET = 1.0


def run_chunk(args):
    seedseq, h, n = args
    rng = np.random.default_rng(seedseq)
    w = np.zeros(n)      # W_{t_k}
    a = np.zeros(n)      # A_k = sum_{j<k} W_j^2 h
    m = np.zeros(n)      # M_k = sum_{j<k} W_j dW
    idx = np.arange(n)
    split = np.empty(n)
    grid = np.empty(n)
    a_grid = np.empty(n)
    sq = np.sqrt(h)
    steps = 0
    while idx.size:
        steps += 1
        if steps > 2_000_000:
            raise RuntimeError("到達しない道がある")
        inc = w * w * h
        hit = a + inc >= S_TARGET
        dw = sq * rng.standard_normal(idx.size)
        if hit.any():
            wh, ah, mh, ih = w[hit], a[hit], m[hit], inc[hit]
            theta = (S_TARGET - ah) / ih
            # ブラウン橋：前半 theta*h と残りに分ける
            part = np.sqrt(theta * h) * rng.standard_normal(wh.size)
            rest = np.sqrt((1 - theta) * h) * rng.standard_normal(wh.size)
            j = idx[hit]
            split[j] = mh + wh * part
            grid[j] = mh + wh * (part + rest)
            a_grid[j] = ah + ih
        keep = ~hit
        m = m[keep] + w[keep] * dw[keep]
        a = a[keep] + inc[keep]
        w = w[keep] + dw[keep]
        idx = idx[keep]
    return split, grid, a_grid, steps * h


def est(x):
    return float(np.mean(x)), float(np.std(x, ddof=1) / np.sqrt(x.size))


def main():
    print("Python", platform.python_version(), "NumPy", np.__version__, "SciPy", scipy.__version__)
    print(f"seed={SEED} N={N} h={HS} z={Z:.3f}")
    root = np.random.SeedSequence(SEED)
    seqs = root.spawn(len(HS) + 1)
    results, checks, samples = {}, [], {}
    with ProcessPoolExecutor(max_workers=min(CHUNKS, 8)) as ex:
        for h, ss in zip(HS, seqs):
            args = [(c, h, N // CHUNKS) for c in ss.spawn(CHUNKS)]
            parts = list(ex.map(run_chunk, args))
            split = np.concatenate([p[0] for p in parts])
            grid = np.concatenate([p[1] for p in parts])
            a_grid = np.concatenate([p[2] for p in parts])
            r = {
                "split_mean": est(split),
                "split_var": est(split ** 2),
                "split_m4": est(split ** 4),
                "split_p1": est((split <= 1).astype(float)),
                "grid_var": est(grid ** 2),
                "grid_overshoot": est(a_grid - S_TARGET),
                "grid_diff": est(grid ** 2 - a_grid),
                "max_time": max(p[3] for p in parts),
            }
            results[str(h)] = r
            samples[h] = split
            for key, theo, scale in (("split_mean", 0.0, 1.0), ("split_var", 1.0, 1.0),
                                     ("split_m4", 3.0, 3.0), ("split_p1", float(norm.cdf(1)), float(norm.cdf(1))),
                                     ("grid_diff", 0.0, 1.0)):
                val, se = r[key]
                ok = abs(val - theo) <= Z * se and se <= 0.02 * scale
                checks.append((h, key, val, se, theo, bool(ok)))
    w1 = np.sqrt(1.0) * np.random.default_rng(seqs[-1]).standard_normal(N)
    fixed = (w1 ** 2 - 1) / 2
    results["fixed_t1"] = {"mean": est(fixed), "var": float(np.var(fixed, ddof=1)),
                           "skew": float(np.mean((fixed - fixed.mean()) ** 3) / np.std(fixed) ** 3)}
    for h, key, val, se, theo, ok in checks:
        print(f"h={h} {key}: {val:.5f} (SE {se:.5f}) theory {theo:.5f} dev {(val-theo)/se:+.2f}SE {'OK' if ok else 'NG'}")
    for h in HS:
        r = results[str(h)]
        print(f"h={h} grid_var {r['grid_var'][0]:.4f}({r['grid_var'][1]:.4f}) "
              f"overshoot {r['grid_overshoot'][0]:.5f}({r['grid_overshoot'][1]:.5f}) max_time {r['max_time']:.1f}")
    print("fixed t=1:", results["fixed_t1"])
    (HERE / "sim_ch04_result.json").write_text(json.dumps(
        {"seed": SEED, "N": N, "z": Z, "results": results, "all_ok": all(c[-1] for c in checks)},
        indent=1), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["pdf.fonttype"] = 42
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.1))
    x = np.linspace(-4, 4, 300)
    ax = axes[0]
    ax.hist(samples[HS[-1]], bins=80, range=(-4, 4), density=True, color="#9bb7d4")
    ax.plot(x, norm.pdf(x), color="#A12A2A", lw=1.6, label="N(0,1)")
    ax.set_title(r"$M_{T_1}$  ($\langle M\rangle_{T_1}=1$)")
    ax.legend(frameon=False)
    ax = axes[1]
    ax.hist(fixed, bins=80, range=(-1, 4), density=True, color="#c9c9c9")
    ax.set_title(r"$M_1=(W_1^2-1)/2$")
    for ax in axes:
        ax.set_ylabel("density")
    fig.tight_layout()
    (HERE.parent / "figs").mkdir(exist_ok=True)
    fig.savefig(HERE.parent / "figs" / "ch04_sim.pdf", metadata={"CreationDate": None})
    if not all(c[-1] for c in checks):
        sys.exit(1)


if __name__ == "__main__":
    main()
