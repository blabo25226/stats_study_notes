"""PR2 第2章：硬貨投げの最長連 L_n と log_2 n の比較の数値実験と図 fig:02-sim。

目的：公平な硬貨を n 回投げたときの表の最長連 L_n について、本文の次の主張を乱数と漸化式で検査する（証明の代わりではない）。
  (A) n=2^m での P(L_n<m), P(L_n>=m+2), E[L_n] が、漸化式による正確な値と合うこと。
  (B) L_n/log_2 n は 1 に近づくが遅く、L_n-log_2 n の散らばりは n を増やしても狭くならないこと（図）。

正確な値：q_n(k)=P(L_n<k) は q_n=1 (0<=n<k), q_k=1-2^{-k},
  q_n = q_{n-1} - 2^{-(k+1)} q_{n-k-1} (n>=k+1)
をみたす（長さ k の連が n 回目に初めて完成するのは、n-k 回目が裏、その後の k 回が表で、
n-k-1 回目までに長さ k の連がないときである）。同伴行列の冪で n=2^20.5 まで計算する。
E[L_n]=sum_{k>=1} (1-q_n(k)) は k<=n で切る（k は 60 で切る。残りは n 2^{-60} 以下）。

設定（結果を見る前に固定した）
  シード 20261225。n=2^8, 2^12, 2^16, 2^20 で、反復数は 400000, 100000, 16000, 2000。
  反復は 40 個の独立な系列（SeedSequence.spawn）に分け、並列に計算する。
  図の左の道は、別の系列で作った 6 本（n=2^22 まで）。

合否の基準（結果を見る前に固定した）
  比較は 12 個。|推定値-正確な値| <= z SE、z は両側確率 0.005/12 の値（約3.53）。かつ SE <= 0.1*|正確な値|。
  失敗条件の確認：どの n でも、E[L_n] の推定値が m=log_2 n から 5 SE 以上離れること。
  離れなければ、この実験は「L_n は log_2 n とほぼ同じ」と「平均が定数だけずれる」を見分けていない。

出力：標準出力の表と、図 ../figs/ch02_longestrun.pdf。
使い方: python sim_ch02.py
"""
import pathlib
import platform
import sys
from concurrent.futures import ThreadPoolExecutor
from math import floor, log2

import numpy as np
import scipy
from scipy import stats

SEED, STREAMS, K = 20261225, 40, 12
PLAN = {8: 400_000, 12: 100_000, 16: 16_000, 20: 2_000}
Z = stats.norm.isf(0.005 / K / 2)
FIG = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch02_longestrun.pdf"
KMAX = 60


def exact_q(n, k):
    """P(L_n<k)。状態 (q_n, q_{n-1}, ..., q_{n-k}) を同伴行列で進める"""
    if n < k:
        return 1.0
    M = np.zeros((k + 1, k + 1))
    M[0, 0], M[0, k] = 1.0, -(2.0 ** -(k + 1))
    M[np.arange(1, k + 1), np.arange(k)] = 1.0
    v = np.ones(k + 1)
    v[0] = 1 - 2.0 ** -k  # 時刻 k の状態
    if k == 0:
        return 0.0
    return float((np.linalg.matrix_power(M, n - k) @ v)[0])


def exact_dist(n):
    """q[k]=P(L_n<k), k=0..KMAX+1"""
    return np.array([0.0] + [exact_q(n, k) for k in range(1, KMAX + 2)])


def longest(bits):
    """各行の最長連。行の先頭に裏を1つ付けるので、連は行をまたがない"""
    r, n = bits.shape
    b = np.zeros((r, n + 1), dtype=np.uint8)
    b[:, 1:] = bits
    z = np.flatnonzero(b.ravel() == 0)
    gap = np.diff(np.append(z, b.size)) - 1
    return np.maximum.reduceat(gap, np.searchsorted(z, np.arange(r) * (n + 1)))


def block(args):
    ss, m, reps = args
    rng, n, out = np.random.default_rng(ss), 2 ** m, []
    while reps:
        r = min(reps, max(1, 2 ** 24 // n))
        out.append(longest(np.unpackbits(rng.integers(0, 256, (r, n // 8), dtype=np.uint8), axis=1)))
        reps -= r
    return np.concatenate(out)


def path(ss, grid):
    """1本の道の L_n を格子点で返す"""
    x = np.unpackbits(np.random.default_rng(ss).integers(0, 256, 2 ** 19, dtype=np.uint8))
    idx = np.arange(1, x.size + 1)
    last0 = np.maximum.accumulate(np.where(x == 0, idx, 0))
    return np.maximum.accumulate(idx - last0)[grid - 1]


def main():
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}")
    print(f"seed={SEED}, plan={PLAN}, streams={STREAMS}, z={Z:.3f}")
    root = np.random.SeedSequence(SEED)
    seqs = root.spawn(len(PLAN) + 1)
    ok, worst, data, count = True, 0.0, {}, 0
    with ThreadPoolExecutor() as ex:
        for ss, (m, reps) in zip(seqs, PLAN.items()):
            L = np.concatenate(list(ex.map(block, [(s, m, reps // STREAMS) for s in ss.spawn(STREAMS)])))
            assert len(L) == reps
            q = exact_dist(2 ** m)
            data[m] = (L, q)
            for nm, y, t in [(f"P(L<{m})", L < m, q[m]), (f"P(L>={m + 2})", L >= m + 2, 1 - q[m + 2]),
                             ("E[L]", L, np.sum(1 - q[1:]))]:
                y = y.astype(float)
                e, s = y.mean(), y.std(ddof=1) / np.sqrt(reps)
                d = abs(e - t) / s
                good = d <= Z and s <= 0.1 * abs(t)
                ok &= good
                worst = max(worst, d)
                count += 1
                print(f"n=2^{m:<2d} {nm:10s} est={e:.4f} exact={t:.4f} SE={s:.4f} |diff|/SE={d:.2f} {'ok' if good else 'NG'}")
            sep = abs(L.mean() - m) / (L.std(ddof=1) / np.sqrt(reps))
            ok &= sep > 5
            var = np.sum((2 * np.arange(1, KMAX + 2) - 1) * (1 - q[1:])) - np.sum(1 - q[1:]) ** 2
            print(f"       E[L]-m={np.sum(1 - q[1:]) - m:+.4f}  sd={var ** 0.5:.4f}  E[L]/m={np.sum(1 - q[1:]) / m:.4f}"
                  f"  sd/m={var ** 0.5 / m:.4f}  separation from m: {sep:.0f} SE")
        grid = np.unique(np.floor(2.0 ** np.arange(4, 22.01, 0.125)).astype(int))
        paths = list(ex.map(lambda s: path(s, grid), seqs[-1].spawn(6)))
    assert count == K
    print(f"max |diff|/SE = {worst:.2f}")
    draw(grid, paths, data)
    if not ok:
        sys.exit("FAILED")
    print("sim_ch02: ok")


def draw(grid, paths, data):
    import matplotlib
    matplotlib.use("pdf")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Yu Gothic", "mathtext.fontset": "cm", "font.size": 9, "pdf.fonttype": 42})
    blue, orange, gray = "#1F4E79", "#B35C00", "#777777"
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.6), constrained_layout=True)
    lg = np.log2(grid)
    for p in paths:
        ax[0].plot(lg, p / lg, color=blue, lw=0.7, alpha=0.55)
    ms = np.arange(4, 23)
    ax[0].plot(ms, [np.sum(1 - exact_dist(2 ** int(m))[1:]) / m for m in ms], color=orange, lw=1.6)
    ax[0].axhline(1, color=gray, lw=0.8, ls="--")
    ax[0].text(0.97, 0.05, "太線は平均", color=orange, transform=ax[0].transAxes, ha="right")
    ax[0].set(xlabel=r"$\log_2 n$", title=r"$L_n/\log_2 n$（6本の道）", xticks=[4, 10, 16, 22], ylim=(0, 2.4))
    for m, c, w in ((8, orange, 0.8), (20, blue, 0.4)):
        L, q = data[m]
        k = np.arange(0, m + 9)
        ax[1].bar(k - m, np.bincount(L, minlength=60)[k] / len(L), width=w, color=c, alpha=0.35)
        ax[1].plot(k - m, np.diff(q)[k], "o", ms=2.8, color=c)
    ax[1].text(0.50, 0.86, r"$n=2^{8}$", color=orange, transform=ax[1].transAxes)
    ax[1].text(0.50, 0.73, r"$n=2^{20}$", color=blue, transform=ax[1].transAxes)
    ax[1].set(xlabel=r"$L_n-\log_2 n$", title="確率（棒は実験、点は漸化式）", xlim=(-5, 8), xticks=[-4, 0, 4, 8])
    n2 = floor(2 ** 20.5)
    for n, c, mk in ((2 ** 20, blue, "o"), (n2, orange, "s")):
        q = exact_dist(n)
        k = np.arange(14, 31)
        ax[2].plot(k - log2(n), np.diff(q)[k], mk, ms=3.4, color=c)
        ax[2].vlines(k - log2(n), 0, np.diff(q)[k], color=c, lw=0.8)
    ax[2].text(0.50, 0.86, r"$n=2^{20}$", color=blue, transform=ax[2].transAxes)
    ax[2].text(0.50, 0.73, r"$n=\lfloor 2^{20.5}\rfloor$", color=orange, transform=ax[2].transAxes)
    ax[2].set(xlabel=r"$L_n-\log_2 n$", title="とる値がずれる", xlim=(-5, 8), xticks=[-4, 0, 4, 8])
    for a in ax:
        a.title.set_fontsize(9)
    ax[1].set_ylim(0, 0.32)
    ax[2].set_ylim(0, 0.32)
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG, metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
