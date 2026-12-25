"""第3章の数値実験（図 figs/ch03_sim.pdf、表 figs/ch03_table.tex と figs/ch03_fail.tex）。熱浴に触れた振動子をメトロポリス法で調べる。

使い方: python verify/sim_ch03.py   （合否の基準を外れたら AssertionError で非0終了。numba を使う）

モデル
    N = 100 個の振動子。量子の数 n_i は 0..60（打ち切り）。エネルギー E = sum n_i（単位は hbar*omega）。
    1ステップ: 振動子を等確率で1つ選び、n_i + 1 か n_i - 1 を確率 1/2 ずつで提案する。範囲外なら何もしない。
    受理の確率は min(1, exp(-x * dE))、x = hbar*omega / (k_B T)。1掃引 = N ステップ。
理論（本文の命題「メトロポリス法は pi を保つ」）
    定常分布は、各 n_i が独立で P(n) = e^{-xn} / sum_{m=0}^{60} e^{-xm}。
    <E> = N <n>、Var E = N Var n。
設定
    x = 1.0 と 0.5。独立な連鎖 R = 64 本（種 20261301 から SeedSequence.spawn）。全部 n_i = 0 から出発し、
    2000 掃引を捨て、20000 掃引を測る。1掃引ごとに E を記録する。
結果を見る前に決めた基準
    S1  <E> の推定値（64本の時間平均の平均）と厳密値の差が、標準誤差（64本のばらつきから）の 3.29 倍以内（2つの x）。
        3.29 は、5つの比較で両側確率 0.005/5 に当たる。
    S2  Var E の推定値と厳密値の差が、標準誤差（64本のジャックナイフ）の 3.29 倍以内（2つの x）。
    分解能  SE(<E>) <= 0.005 <E>、SE(Var E) <= 0.02 Var E。
    S3  （失敗条件）x = 1 の1本の連鎖で、独立と思った標準誤差 sd/sqrt(n) は、長さ 1000 のバッチ平均から求めた
        標準誤差の 1/2 より小さい。
    S4  （失敗条件）捨てる部分をとらず、最初の 5 掃引だけ平均すると、厳密値より標準誤差の 10 倍以上小さい。
    S5  （失敗条件）n=0 で必ず +1 を提案する（非対称な）規則では、P'(0)/P'(1) = P(0)/(2 P(1)) となる分布になる。
        その予言の <E> と実験の差は 3.29 標準誤差以内で、本来の厳密値との差は 10 標準誤差より大きい。
後から加えたもの（基準は変えていない）
    S3〜S5 の値を表 figs/ch03_fail.tex に書き出す。図の左に 0 掃引目（E = 0）の点を入れた。
"""
import math
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numba import njit, prange

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
N, NMAX, R, BURN, SWEEPS = 100, 60, 64, 2000, 20000
XS = (1.0, 0.5)
Z = 3.29


@njit(parallel=True, cache=False)
def run(seeds, x, sweeps, wrong):
    """全部 0 から出発し、掃引ごとの E を返す（本, 掃引）"""
    out = np.zeros((len(seeds), sweeps), np.int64)
    acc = math.exp(-x)
    for r in prange(len(seeds)):
        np.random.seed(seeds[r])
        n = np.zeros(N, np.int64)
        e = 0
        for t in range(sweeps):
            for _ in range(N):
                i = np.random.randint(N)
                if wrong and n[i] == 0:
                    d = 1
                else:
                    d = 1 if np.random.random() < 0.5 else -1
                m = n[i] + d
                if m < 0 or m > NMAX:
                    continue
                if d < 0 or np.random.random() < acc:
                    n[i] = m
                    e += d
            out[r, t] = e
    return out


def exact(x, wrong=False):
    n = np.arange(NMAX + 1)
    p = np.exp(-x * n)
    if wrong:
        p[0] /= 2
    p /= p.sum()
    mean = (n * p).sum()
    return N * mean, N * ((n - mean) ** 2 * p).sum()


def estimate(data):
    """64本から <E>, Var E とそれぞれの標準誤差（Var はジャックナイフ）"""
    m1 = data.mean(axis=1)
    m2 = (data.astype(float) ** 2).mean(axis=1)
    mean, se = m1.mean(), m1.std(ddof=1) / math.sqrt(len(m1))
    var = m2.mean() - mean ** 2
    loo = np.array([np.delete(m2, k).mean() - np.delete(m1, k).mean() ** 2 for k in range(len(m1))])
    se_var = math.sqrt((len(m1) - 1) * ((loo - loo.mean()) ** 2).mean())
    return mean, se, var, se_var


def autocorr(y, lags):
    y = y - y.mean()
    v = (y * y).mean()
    return np.array([(y[:len(y) - k] * y[k:]).mean() / v for k in range(lags)])


def main():
    import numba
    print("numpy", np.__version__, "numba", numba.__version__)
    children = np.random.SeedSequence(20261301).spawn(4)
    seeds = [c.generate_state(R) for c in children]
    rows, keep = [], {}
    for k, x in enumerate(XS):
        full = run(seeds[k], x, BURN + SWEEPS, False)
        data = full[:, BURN:]
        mean, se, var, se_var = estimate(data)
        em, ev = exact(x)
        print(f"x={x}: <E> {mean:.4f} +- {se:.4f} (exact {em:.4f}), Var {var:.3f} +- {se_var:.3f} (exact {ev:.3f})")
        assert abs(mean - em) <= Z * se and se <= 0.005 * em, "S1"
        assert abs(var - ev) <= Z * se_var and se_var <= 0.02 * ev, "S2"
        rows.append(f"${x}$ & ${em:.3f}$ & ${mean:.3f}\\pm{se:.3f}$ & ${ev:.2f}$ & ${var:.2f}\\pm{se_var:.2f}$ \\\\")
        keep[x] = full

    # S3: 1本の連鎖の、独立と思った標準誤差と、バッチ平均
    one = keep[1.0][0, BURN:].astype(float)
    naive = one.std(ddof=1) / math.sqrt(len(one))
    batches = one.reshape(20, 1000).mean(axis=1)
    bm = batches.std(ddof=1) / math.sqrt(len(batches))
    print(f"naive SE {naive:.4f}, batch SE {bm:.4f}, ratio {naive / bm:.3f}")
    assert naive < 0.5 * bm, "S3"

    # S4: 捨てる部分なしの短い実験
    short = keep[1.0][:, :5].mean(axis=1)
    sm, sse = short.mean(), short.std(ddof=1) / math.sqrt(R)
    em, _ = exact(1.0)
    print(f"short run <E> {sm:.3f} +- {sse:.3f}, exact {em:.3f}")
    assert em - sm > 10 * sse, "S4"

    # S5: 非対称な提案
    bad = run(seeds[2], 1.0, BURN + SWEEPS, True)[:, BURN:]
    mean, se, _, _ = estimate(bad)
    wm, _ = exact(1.0, wrong=True)
    print(f"wrong rule <E> {mean:.3f} +- {se:.3f}, predicted {wm:.3f}, correct {em:.3f}")
    assert abs(mean - wm) <= Z * se and abs(mean - em) > 10 * se, "S5"

    FIGS.mkdir(exist_ok=True)
    fail = [f"(a) 最初の$5$掃引だけの$\\langle E\\rangle$ & ${sm:.1f}\\pm{sse:.1f}$ & 厳密値$\\,{em:.1f}$ \\\\",
            f"(b) 1本の連鎖の、独立とみなした標準誤差 & ${naive:.3f}$ & バッチから$\\,{bm:.3f}$ \\\\",
            f"(c) 非対称な提案の$\\langle E\\rangle$ & ${mean:.2f}\\pm{se:.2f}$ & 予言$\\,{wm:.2f}$、正しい値$\\,{em:.2f}$ \\\\"]
    (FIGS / "ch03_fail.tex").write_text("\n".join(fail) + "\n" + "\\bottomrule\n", encoding="utf-8")
    (FIGS / "ch03_table.tex").write_text("\n".join(rows) + "\n" + "\\bottomrule\n", encoding="utf-8")

    plt.rcParams.update({"font.family": "Yu Gothic", "mathtext.fontset": "cm", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    fig, ax = plt.subplots(1, 3, figsize=(8.2, 2.5), constrained_layout=True)
    full = keep[1.0]
    ax[0].plot(np.arange(0, 301), np.r_[0, full[0, :300]], color="#1F4E79", lw=0.8)
    ax[0].axhline(em, color="#A12A2A", ls="--", lw=1)
    ax[0].set_xlabel("掃引"); ax[0].set_title(r"$E/\hbar\omega$（1本の連鎖）", fontsize=9)
    data = full[:, BURN:].ravel()
    lo, hi = data.min(), data.max()
    ax[1].hist(data, bins=np.arange(lo - 0.5, hi + 1.5), density=True, color="#9DB8D6")
    es = np.arange(lo, hi + 1)
    x = 1.0
    logp = [math.lgamma(e + N) - math.lgamma(e + 1) - math.lgamma(N) - x * e + N * math.log(1 - math.exp(-x)) for e in es]
    ax[1].plot(es, np.exp(logp), color="#A12A2A", lw=1.2)
    ax[1].set_xlabel(r"$E/\hbar\omega$"); ax[1].set_title("分布（線は厳密）", fontsize=9)
    ac = np.mean([autocorr(full[r, BURN:].astype(float), 31) for r in range(R)], axis=0)
    ax[2].plot(np.arange(31), ac, color="#2E6B30", marker=".", lw=1)
    ax[2].axhline(0, color="gray", lw=0.6)
    ax[2].set_xlabel("ずれ（掃引）"); ax[2].set_title("自己相関", fontsize=9)
    fig.savefig(FIGS / "ch03_sim.pdf")
    tau = 1 + 2 * ac[1:][np.cumprod(ac[1:] > 0.02).astype(bool)].sum()
    print(f"autocorr lag1 {ac[1]:.3f}, lag5 {ac[5]:.3f}, lag10 {ac[10]:.3f}, lag20 {ac[20]:.3f}, tau~{tau:.1f}")
    print("all criteria passed")


if __name__ == "__main__":
    main()
