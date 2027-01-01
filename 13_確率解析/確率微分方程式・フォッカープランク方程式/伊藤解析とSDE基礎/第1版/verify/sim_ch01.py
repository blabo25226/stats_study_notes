"""第1章の数値実験：同じ道を粗くして、左端・両端平均・右端の和と途中の時刻の和を計算する。

事前に固定した設定（結果を見る前に書いた。変えない）
  目的: T=1 のブラウン運動で、A^{1/2}-L と R-L の平均が 1/2 と 1、根平均2乗誤差が
        sqrt(h/2) と sqrt(2h)（本文の thm:01-eval の式と恒等式 A^{1/2}-L=Q/2, R-L=Q）になること、
        途中の時刻の和 B^{1/2} の平均2乗誤差が h/4 になることを確かめる。
  シード: 20261225（SeedSequence.spawn で 20 ブロックに分ける）。道の数 M=20000。
  刻み: 最も細かい 2^-13 で作り、h=2^-4,...,2^-12 に間引く。
  比較（k 個）: 各 h について、R-L の平均、A-L の平均、(R-L-1)^2 の平均（理論値 2h）、
        L の平均（理論値 0）、R の平均（理論値 1）、(B-J)^2 の平均（理論値 h/4、J=W_T^2/2）。
        9x6=54 個。
  合否: |推定-理論| <= z*SE（z は両側 0.005/k）かつ SE <= 0.02*|理論|（理論 0 の比較は SE<=0.02）。
        sqrt((R-L-1)^2の平均) と sqrt((B-J)^2の平均) の両対数の傾きは 0.5 +- 0.15。
  仮定を外す実験: 道を h0=2^-4 の折れ線にして分割だけ細かくする。R-L は h に比例して 0 に近づく
        （折れ線の二乗和 = Q_{h0} * h/h0）。
  失敗条件: 上の合否のどれか1つでも外れたら非0で終了する。
  設計書の「95%信頼区間に理論値が入らない」は、54個の比較では偶然でも外れるので、判定には
  品質基準 §7.3 の z*SE を使い、95%信頼区間は表示だけする。
"""
import pathlib
import platform
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy
from scipy.stats import norm

SEED, M, BLOCKS = 20261225, 20000, 20
FINE = 13
LEVELS = list(range(4, 13))


def block(ss):
    rng = np.random.default_rng(ss)
    m = M // BLOCKS
    n = 2**FINE
    w = np.concatenate([np.zeros((m, 1)), np.cumsum(rng.standard_normal((m, n)) * np.sqrt(1 / n), axis=1)], axis=1)
    out = {}
    for k in LEVELS:
        step = 2 ** (FINE - k)
        c = w[:, ::step]
        d = np.diff(c, axis=1)
        L = np.sum(c[:, :-1] * d, axis=1)
        R = np.sum(c[:, 1:] * d, axis=1)
        A = np.sum((c[:, :-1] + c[:, 1:]) / 2 * d, axis=1)
        B = np.sum(w[:, step // 2 :: step] * d, axis=1)
        J = w[:, -1] ** 2 / 2
        # 折れ線（h0=2^-4）を分割 h で区切る
        c0 = w[:, :: 2 ** (FINE - 4)]
        t = np.arange(2**k + 1) / 2**k
        x = t * 16
        i0 = np.minimum(x.astype(int), 15)
        lin = c0[:, i0] * (1 - (x - i0)) + c0[:, i0 + 1] * (x - i0)
        dl = np.diff(lin, axis=1)
        smooth = np.sum(dl**2, axis=1)
        q0 = np.sum(np.diff(c0, axis=1) ** 2, axis=1)
        out[k] = np.stack([R - L, A - L, (R - L - 1) ** 2, L, R, (B - J) ** 2, smooth, smooth - q0 * 16 / 2**k])
    return out


def main():
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}, seed {SEED}, M {M}")
    seeds = np.random.SeedSequence(SEED).spawn(BLOCKS)
    with ProcessPoolExecutor(max_workers=4) as ex:
        res = list(ex.map(block, seeds))
    data = {k: np.concatenate([r[k] for r in res], axis=1) for k in LEVELS}
    names = ["R-L", "A-L", "(R-L-1)^2", "L", "R", "(B-J)^2"]
    z = norm.isf(0.005 / (len(names) * len(LEVELS)) / 2)
    ok = True
    means = {}
    for k in LEVELS:
        h = 2.0**-k
        theory = [1, 0.5, 2 * h, 0, 1, h / 4]
        for j, (nm, th) in enumerate(zip(names, theory)):
            v = data[k][j]
            mean, se = v.mean(), v.std(ddof=1) / np.sqrt(M)
            means[(nm, k)] = (mean, se)
            res_ok = abs(mean - th) <= z * se and se <= 0.02 * (abs(th) if th else 1)
            ok &= bool(res_ok)
            print(f"h=2^-{k:2d} {nm:10s} mean={mean:.6g} theory={th:.6g} 95%CI=+-{1.96*se:.2g} "
                  f"diff/SE={(mean-th)/se:+.2f} {'OK' if res_ok else 'NG'}")
    hs = np.array([2.0**-k for k in LEVELS])
    for nm in ["(R-L-1)^2", "(B-J)^2"]:
        rmse = np.sqrt([means[(nm, k)][0] for k in LEVELS])
        slope = np.polyfit(np.log(hs), np.log(rmse), 1)[0]
        good = abs(slope - 0.5) <= 0.15
        ok &= bool(good)
        print(f"slope of rmse {nm}: {slope:.4f} {'OK' if good else 'NG'}")
    for k in LEVELS:
        s = data[k][6]
        print(f"polyline h0=2^-4, h=2^-{k}: mean R-L={s.mean():.5f}  max|identity error|={np.abs(data[k][7]).max():.1e}")
        ok &= bool(np.abs(data[k][7]).max() < 1e-9)
    print(f"z={z:.3f}")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    for nm, th, col, lab in [("R-L", 1.0, "C0", "R-L"), ("A-L", 0.5, "C1", "A-L")]:
        ax[0].errorbar(hs, [means[(nm, k)][0] for k in LEVELS], yerr=[1.96 * means[(nm, k)][1] for k in LEVELS],
                       fmt="o", color=col, label=lab)
        ax[0].axhline(th, ls=":", color=col)
    # 折れ線の点は、ほかの点と重なる所でも見えるように前面に大きく描く
    ax[0].plot(hs, [data[k][6].mean() for k in LEVELS], "x", color="black", ms=9, mew=1.8, zorder=5,
               label="R-L (polyline)")
    ax[0].set_xscale("log", base=2)
    ax[0].set_xlabel("h")
    ax[0].set_ylabel("mean of difference")
    ax[0].legend(fontsize=8, loc="center left", bbox_to_anchor=(0.02, 0.71))
    rmse_q = np.sqrt([means[("(R-L-1)^2", k)][0] for k in LEVELS])
    ax[1].loglog(hs, rmse_q, "o", color="C0", label="R-L-1")
    ax[1].loglog(hs, np.sqrt(2 * hs), "-", color="C0", label="sqrt(2h)")
    rmse_a = [np.sqrt(np.mean((data[k][1] - 0.5) ** 2)) for k in LEVELS]
    assert np.allclose(rmse_a, rmse_q / 2)  # 恒等式 A-L=(R-L)/2
    ax[1].loglog(hs, rmse_a, "s", color="C1", label="A-L-1/2")
    ax[1].loglog(hs, np.sqrt(hs / 2), "-", color="C1", label="sqrt(h/2)")
    ax[1].set_xlabel("h")
    ax[1].set_ylabel("root mean square error")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    out = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch01_sim.pdf"
    fig.savefig(out, metadata={"CreationDate": None})
    print("saved figure")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
