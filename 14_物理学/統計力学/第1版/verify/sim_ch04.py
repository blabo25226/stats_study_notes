"""第4章の数値実験：気体の箱（格子の区画）と、吸着点のある表面。

モデル
  L 個の区画をもつ気体の箱と、M 個の吸着点をもつ表面がある。分子は全部で N_t 個で、
  1つの区画にも1つの吸着点にも1個まで入る。吸着点に入った分子のエネルギーは -eps、
  箱の中の分子は 0。w = exp(beta*eps) = 9。
  1ステップ：吸着点 i と区画 j を等確率で1つずつ選ぶ。ちょうど片方に分子があれば、
  分子を他方へ移す提案をする。吸着点へ入る移動は必ず受け入れ、出る移動は確率 1/w で
  受け入れる（メトロポリス法）。吸着している数 k だけを追えば、k の連鎖は
    k -> k+1 : (1 - k/M) * (N_t - k)/L
    k -> k-1 : (k/M) * (1 - (N_t - k)/L) / w
  である。

計算の前に決めたこと（実行した後で変えない）
  設定：(a) 大きい箱 L=10000, N_t=1000  (b) 小さい箱 L=100, N_t=10。どちらも M=50。
  乱数の種：20261401, 20261402, 20261403 の3つ。numpy.random.default_rng。
  各種で独立な連鎖 R=64 本。はじめの 5000 ステップを捨て、続く 200000 ステップで
  k の時間平均と、k の分散（連鎖ごと）を求める。出発点は k=0。
  標準誤差：64 本の連鎖ごとの値の標準偏差 / sqrt(64)。
  合否：2設定 x 3種 x (平均, 分散) の12個の比較がすべて、有限系の厳密値から
  標準誤差の3倍以内。
  失敗の例（合否に使わない）：(b) とは別に (a) で、捨てる部分をとらず、k=0 から
  最初の 200 ステップだけを平均する。

後から加えたもの：結果を本文の表に書き出す部分（figs/ch04_table.tex）。
独立検証の指摘による。設定、乱数の種、合否の基準、計算は変えていない。
"""
import math
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

M = 50
W = 9.0
SEEDS = [20261401, 20261402, 20261403]
R = 64
BURN = 5000
STEPS = 200000
SETTINGS = {"large": (10000, 1000), "small": (100, 10)}
FIGDIR = pathlib.Path(__file__).resolve().parent.parent / "figs"


def exact(L, Nt):
    """有限系の厳密な分布 P(k) ∝ C(M,k) C(L,Nt-k) w^k"""
    kmax = min(M, Nt)
    logw = np.array([
        math.lgamma(M + 1) - math.lgamma(k + 1) - math.lgamma(M - k + 1)
        + math.lgamma(L + 1) - math.lgamma(Nt - k + 1) - math.lgamma(L - Nt + k + 1)
        + k * math.log(W) for k in range(kmax + 1)])
    p = np.exp(logw - logw.max())
    return p / p.sum()


def run(L, Nt, seed, burn, steps):
    rng = np.random.default_rng(seed)
    k = np.zeros(R, dtype=np.int64)
    s1 = np.zeros(R)
    s2 = np.zeros(R)
    hist = np.zeros(M + 1)
    block = 5000
    total = burn + steps
    done = 0
    while done < total:
        n = min(block, total - done)
        u = rng.random((n, R))
        trace = np.empty((n, R), dtype=np.int64)
        for t in range(n):
            up = (1 - k / M) * (Nt - k) / L
            down = (k / M) * (1 - (Nt - k) / L) / W
            k = k + (u[t] < up) - (u[t] > 1 - down)
            trace[t] = k
        keep = trace[max(burn - done, 0):] if done + n > burn else trace[:0]
        if len(keep):
            s1 += keep.sum(axis=0)
            s2 += (keep.astype(float) ** 2).sum(axis=0)
            hist += np.bincount(keep.ravel(), minlength=M + 1)
        done += n
    mean = s1 / steps
    var = s2 / steps - mean ** 2
    return mean, var, hist / hist.sum()


def main():
    ok = True
    hists = {}
    rows = []
    for name, (L, Nt) in SETTINGS.items():
        p = exact(L, Nt)
        ks = np.arange(len(p))
        em = float((ks * p).sum())
        ev = float((ks ** 2 * p).sum() - em ** 2)
        print(f"[{name}] L={L} Nt={Nt} exact mean={em:.4f} var={ev:.4f}")
        hsum = np.zeros(M + 1)
        cells = {"mean": [], "var": []}
        for seed in SEEDS:
            mean, var, h = run(L, Nt, seed, BURN, STEPS)
            hsum += h
            for label, x, ex in (("mean", mean, em), ("var", var, ev)):
                m = x.mean()
                se = x.std(ddof=1) / math.sqrt(R)
                z = (m - ex) / se
                passed = abs(z) <= 3
                ok &= passed
                cells[label].append((m, se))
                print(f"   seed={seed} {label}: {m:.4f} +- {se:.4f} (z={z:+.2f}) {'ok' if passed else 'NG'}")
        hists[name] = (hsum / len(SEEDS), p)
        tag = "(a)" if name == "large" else "(b)"
        for label, jp, ex, d in (("mean", "平均", em, 3), ("var", "分散", ev, 2 if name == "large" else 3)):
            body = " & ".join(f"${m:.{d}f}\\pm{se:.{d}f}$" for m, se in cells[label])
            rows.append(f"{tag} & {jp} & ${ex:.{d}f}$ & {body} \\\\")
    L, Nt = SETTINGS["large"]
    mean, _, _ = run(L, Nt, SEEDS[0], 0, 200)
    print(f"[fail] large, no burn-in, first 200 steps: mean={mean.mean():.2f} "
          f"+- {mean.std(ddof=1) / math.sqrt(R):.2f}")

    FIGDIR.mkdir(exist_ok=True)
    (FIGDIR / "ch04_table.tex").write_text("\n".join(rows) + "\n\\bottomrule\n", encoding="utf-8")

    # 図
    plt.rcParams.update({"font.family": "Yu Gothic", "mathtext.fontset": "cm", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5))
    ks = np.arange(M + 1)
    binom = np.array([math.comb(M, k) * 0.5 ** M for k in ks])
    for ax, name, title in zip(axes, ["large", "small"],
                               [r"(a) $L=10^4$, $N_t=1000$", r"(b) $L=100$, $N_t=10$"]):
        h, p = hists[name]
        ax.bar(ks, h, color="#9bb7d4", label="数値実験")
        ax.plot(np.arange(len(p)), p, "o", ms=2.5, color="#1F4E79", label="厳密（有限の箱）")
        ax.plot(ks, binom, "-", lw=1, color="#B35C00", label="大きい熱浴の極限")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("埋まっている席の数 $k$")
        ax.set_xlim(-1, 40)
    axes[0].set_ylabel("確率")
    axes[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGDIR / "ch04_sim.pdf", metadata={"CreationDate": None})
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
