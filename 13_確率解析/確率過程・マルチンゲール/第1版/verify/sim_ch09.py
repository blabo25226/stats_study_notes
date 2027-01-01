"""PR3 第9章：格子点だけで到達を判定するときの偏りの数値実験と、図 fig:09-sim。

目的：P(max_{[0,1]} W >= 1) = 2(1-Phi(1))（thm:09-tau）を、格子の上の道で推定し、偏りの出方と補正を調べる
  （証明の代わりではない）。

設定（結果を見る前に固定した）
  シード 20261225。8 本の独立な系列（SeedSequence.spawn）、1本 5万、合計 N=40万。並列に計算する。
  水準 a=1、時刻 t=1。格子は n=64, 256, 1024 等分（刻み h=1/n）。格子の値は独立な正規の増分の和。

推定量
  P_h     格子点の最大値が a 以上の道の割合。
  P_cross 格子の区間ごとの越えの確率 exp(-2(a-x)(a-y)/h)（x,y<a）を使う 1 - prod(1-p)（条件つき期待値なので不偏）。

合否の基準（結果を見る前に固定した）。p=2(1-Phi(1))。SE は標本から計算する。
  (1) どの h でも P_h - p < -4 SE（格子点だけでは見逃す）。
  (2) どの h でも |P_cross - p| <= 4 SE。
  (3) h<=1/256 で |P_h - 2(1-Phi(a+0.5826*sqrt(h)))| <= 4 SE + 0.002（連続性補正の近似）。
  (4) 偏りの比 (P_{1/64}-p)/(P_{1/256}-p) が [1.6, 2.4]（sqrt(h) の速さなら 2）。

出力：標準出力の表と、図 ../figs/ch09_sim.pdf。
使い方: python sim_ch09.py
"""
import pathlib
import platform
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import norm

SEED, NSEQ, PER = 20261225, 8, 50_000
N = NSEQ * PER
A = 1.0
GRIDS = (64, 256, 1024)
BETA = 0.5826
FIG = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch09_sim.pdf"


def run(args):
    seq, n = args
    rng = np.random.default_rng(seq)
    h = 1.0 / n
    hit_sum = 0
    cross_sum = cross_sq = 0.0
    batch = 5000
    for start in range(0, PER, batch):
        m = min(batch, PER - start)
        w = np.cumsum(rng.standard_normal((m, n)) * np.sqrt(h), axis=1)
        hit = (w.max(axis=1) >= A)
        hit_sum += int(hit.sum())
        prev = np.concatenate([np.zeros((m, 1)), w[:, :-1]], axis=1)
        d = np.clip(A - prev, 0, None) * np.clip(A - w, 0, None)
        p = np.exp(-2.0 * d / h)  # どちらかが a 以上なら d=0 で p=1
        with np.errstate(divide="ignore"):
            stay = np.exp(np.log1p(-p).sum(axis=1))
        est = 1.0 - stay
        cross_sum += float(est.sum())
        cross_sq += float((est ** 2).sum())
    return hit_sum, cross_sum, cross_sq


def main():
    p = 2 * norm.sf(A)
    seqs = np.random.SeedSequence(SEED).spawn(NSEQ * len(GRIDS))
    jobs = [(seqs[i * NSEQ + k], n) for i, n in enumerate(GRIDS) for k in range(NSEQ)]
    with ProcessPoolExecutor(max_workers=8) as ex:
        res = list(ex.map(run, jobs))
    print(f"python {platform.python_version()} numpy {np.__version__} seed {SEED} N {N}  p={p:.6f}")
    rows, ok = [], True
    for i, n in enumerate(GRIDS):
        part = res[i * NSEQ:(i + 1) * NSEQ]
        ph = sum(r[0] for r in part) / N
        pc = sum(r[1] for r in part) / N
        se_h = np.sqrt(ph * (1 - ph) / N)
        se_c = np.sqrt(max(sum(r[2] for r in part) / N - pc ** 2, 0) / N)
        cc = 2 * norm.sf(A + BETA / np.sqrt(n))
        c1 = ph - p < -4 * se_h
        c2 = abs(pc - p) <= 4 * se_c
        c3 = True if n < 256 else abs(ph - cc) <= 4 * se_h + 0.002
        ok &= bool(c1 and c2 and c3)
        rows.append((n, ph, se_h, pc, se_c, cc))
        print(f"n={n:5d} P_h={ph:.5f} bias={ph - p:+.5f} se={se_h:.5f} | P_cross={pc:.5f} se={se_c:.5f} "
              f"| corr={cc:.5f} | {c1} {c2} {c3}")
    ratio = (rows[0][1] - p) / (rows[1][1] - p)
    c4 = 1.6 <= ratio <= 2.4
    ok &= c4
    print(f"ratio={ratio:.3f} {c4}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hs = np.array([1 / r[0] for r in rows])
    fig, ax = plt.subplots(figsize=(6.2, 3.3))
    ax.errorbar(hs, [r[1] for r in rows], yerr=[4 * r[2] for r in rows], fmt="o", color="#1F4E79",
                label="grid points only")
    ax.plot(hs, [r[3] for r in rows], "s", color="#2E6B30", label="with crossing probability")
    x = np.linspace(hs.min() / 2, hs.max() * 1.1, 200)
    ax.plot(x, 2 * norm.sf(A + BETA * np.sqrt(x)), ":", color="#B35C00", label="continuity correction")
    ax.axhline(p, color="black", lw=1, label="continuous path (exact)")
    ax.set_xscale("log")
    ax.set_xlabel("step size h")
    ax.set_ylabel("P(max W >= 1)")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG, metadata={"CreationDate": None})
    print("ALL PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
