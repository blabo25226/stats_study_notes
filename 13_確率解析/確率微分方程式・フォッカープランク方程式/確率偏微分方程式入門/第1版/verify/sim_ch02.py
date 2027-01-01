"""第2章の数値実験（N(0,Q) と N(0,2Q) の識別）と図3枚の生成。

事前固定した数値実験の設計と合否基準（実行後に変更しない）:
- 対象: q_k = k^{-2} とした対角共分散の無限次元ガウス測度 mu = N(0, Q), nu = N(0, 2Q)。
- 統計量: T_N = (1/N) * sum_{k=1}^N x_k^2 / q_k。
  理論値: mu のもとで E[T_N] = 1, SD(T_N) = sqrt(2/N)。
          nu のもとで E[T_N] = 2, SD(T_N) = 2 * sqrt(2/N)。
- サンプル次元: N in {1, 10, 100, 10000}。
- しきい値: c = 1.5（T_N >= 1.5 なら nu と判定、T_N < 1.5 なら mu と判定）。
  誤り率: e1 = P_mu(T_N >= 1.5), e2 = P_nu(T_N < 1.5), e_avg = (e1 + e2) / 2。
- 乱数の種: SeedSequence([20270102, 2]) から spawn した独立な 5 系列（s = 0,1,2,3,4）。
  各系列・各分布・各 N につき M = 4000 回反復（合計 20000 回）。
  注: 同じ Z ~ N(0,1) を用いた分散縮小は行わず、mu と nu で独立な乱数を用いる。
  また N=1, 10, 100, 10000 の標本はメモリと速度のため各 N ごとに独立生成する。
- 合否基準:
  (C1) すべての N と両分布で、標本平均と理論平均の差の絶対値が 4 * (理論SD / sqrt(M_total)) 以内
       （M_total = 20000。多重比較を見込んで 4 標準誤差を許容）。
  (C2) すべての N と両分布で、標本SD と理論SD の相対誤差が 0.05 (5%) 以内。
  (C3) 負の対照 N = 1: e_avg の実測値が [0.38, 0.45] の範囲に入る（理論値 0.4171）。
       また 5 系列それぞれの e_avg も [0.37, 0.47] に入る（見分けられないことの確認）。
  (C4) N = 10000: e1 < 0.001, e2 < 0.001, e_avg < 0.001（ほぼ完全に分離すること）。
  (C5) 単調減少: e_avg(N=1) > e_avg(N=10) > e_avg(N=100) > e_avg(N=10000)。
- 失敗条件: (C1)〜(C5) のいずれかが成り立たない場合は非0で終了し、基準を変更せずそのまま報告する。

生成する図（第1版/figs/）:
1. ch02_intro_lln.pdf   : 最初の図（(1/N) sum xi_k^2 が 1 と 2 に集まる様子）
2. ch02_white_noise.pdf : d=1 の空間ホワイトノイズ部分和 N=10, 100, 1000（同じ乱数）
3. ch02_gauss_sep.pdf   : 数値実験の統計量 T_N のヒストグラム（N=1, 10, 100, 10^4）
"""
import json
import math
import pathlib
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 日本語フォント設定（Windows で利用可能なものを優先）
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
OUT_FIGS.mkdir(parents=True, exist_ok=True)


def run_experiment() -> dict:
    Ns = [1, 10, 100, 10000]
    n_seeds = 5
    M_per_seed = 4000
    M_total = n_seeds * M_per_seed
    threshold = 1.5

    root_ss = np.random.SeedSequence([20270102, 2])
    seed_seqs = root_ss.spawn(n_seeds)

    # 理論値（N=1 は厳密な chi^2_1、大きい N の誤り率は chi^2 ではなく参考値として表示）
    err1_N1 = math.erfc(math.sqrt(1.5) / math.sqrt(2.0))
    err2_N1 = math.erf(math.sqrt(0.75) / math.sqrt(2.0))

    results = {}
    samples_for_plot = {}
    all_passed = True
    checks = []

    for N in Ns:
        t1_all = np.empty(M_total, dtype=np.float64)
        t2_all = np.empty(M_total, dtype=np.float64)
        e_avg_per_seed = []

        for s, ss in enumerate(seed_seqs):
            rng = np.random.default_rng(ss.spawn(1)[0])
            i0, i1 = s * M_per_seed, (s + 1) * M_per_seed
            # q_k で割った後の Z_k = x_k / sqrt(q_k) は N(0,1) または N(0,2)
            # N=10000 でも χ^2_N / N を直接生成すればメモリ効率よく厳密（z_k^2 の和 = Gamma(N/2, scale=2)）
            # ただし概念的に独立な標準正規和と完全一致するよう、N<=100 は直接生成、N=10000 はGamma(N/2, 2)で生成
            # （どちらも数学的に同分布）
            if N <= 100:
                z1 = rng.standard_normal((M_per_seed, N))
                z2 = rng.standard_normal((M_per_seed, N))
                s1 = np.mean(z1 * z1, axis=1)
                s2 = 2.0 * np.mean(z2 * z2, axis=1)
            else:
                s1 = rng.chisquare(df=N, size=M_per_seed) / N
                s2 = 2.0 * rng.chisquare(df=N, size=M_per_seed) / N

            t1_all[i0:i1] = s1
            t2_all[i0:i1] = s2
            e1_s = float(np.mean(s1 >= threshold))
            e2_s = float(np.mean(s2 < threshold))
            e_avg_per_seed.append(0.5 * (e1_s + e2_s))

        samples_for_plot[N] = (t1_all, t2_all)
        mean1, sd1 = float(np.mean(t1_all)), float(np.std(t1_all, ddof=1))
        mean2, sd2 = float(np.mean(t2_all)), float(np.std(t2_all, ddof=1))
        th_sd1 = math.sqrt(2.0 / N)
        th_sd2 = 2.0 * math.sqrt(2.0 / N)
        se_mean1 = th_sd1 / math.sqrt(M_total)
        se_mean2 = th_sd2 / math.sqrt(M_total)

        e1 = float(np.mean(t1_all >= threshold))
        e2 = float(np.mean(t2_all < threshold))
        e_avg = 0.5 * (e1 + e2)

        # (C1) 平均のずれ
        c1_ok = (abs(mean1 - 1.0) <= 4.0 * se_mean1) and (abs(mean2 - 2.0) <= 4.0 * se_mean2)
        checks.append((f"C1_N{N}", c1_ok, f"|m1-1|={abs(mean1-1):.5f}<={4*se_mean1:.5f}, |m2-2|={abs(mean2-2):.5f}<={4*se_mean2:.5f}"))
        # (C2) SD の相対誤差
        rel1 = abs(sd1 - th_sd1) / th_sd1
        rel2 = abs(sd2 - th_sd2) / th_sd2
        c2_ok = (rel1 <= 0.05) and (rel2 <= 0.05)
        checks.append((f"C2_N{N}", c2_ok, f"rel1={rel1:.4f}, rel2={rel2:.4f}"))

        if N == 1:
            c3_ok = (0.38 <= e_avg <= 0.45) and all(0.37 <= x <= 0.47 for x in e_avg_per_seed)
            checks.append(("C3_neg_ctrl_N1", c3_ok, f"e_avg={e_avg:.5f}, per_seed={[round(x,4) for x in e_avg_per_seed]}"))
        if N == 10000:
            c4_ok = (e1 < 0.001) and (e2 < 0.001) and (e_avg < 0.001)
            checks.append(("C4_sep_N10000", c4_ok, f"e1={e1:.6f}, e2={e2:.6f}, e_avg={e_avg:.6f}"))

        results[N] = {
            "mean1": mean1, "sd1": sd1, "th_sd1": th_sd1, "se_mean1": se_mean1,
            "mean2": mean2, "sd2": sd2, "th_sd2": th_sd2, "se_mean2": se_mean2,
            "e1": e1, "e2": e2, "e_avg": e_avg,
            "e_avg_per_seed": e_avg_per_seed,
        }

    # (C5) 単調減少
    e_avgs = [results[N]["e_avg"] for N in Ns]
    c5_ok = e_avgs[0] > e_avgs[1] > e_avgs[2] > e_avgs[3]
    checks.append(("C5_monotone", c5_ok, f"e_avgs={[round(x,5) for x in e_avgs]}"))

    for name, ok, msg in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {msg}")
        if not ok:
            all_passed = False

    print("\n--- Summary Table ---")
    print(f"N=1 exact: e1={err1_N1:.6f}, e2={err2_N1:.6f}, e_avg={0.5*(err1_N1+err2_N1):.6f}")
    for N in Ns:
        r = results[N]
        print(
            f"N={N:5d} | mu: {r['mean1']:.4f} (sd {r['sd1']:.4f}, th {r['th_sd1']:.4f}) "
            f"| nu: {r['mean2']:.4f} (sd {r['sd2']:.4f}, th {r['th_sd2']:.4f}) "
            f"| e1={r['e1']:.5f}, e2={r['e2']:.5f}, avg={r['e_avg']:.5f}"
        )

    make_fig_gauss_sep(samples_for_plot, results, threshold)
    return {"passed": all_passed, "results": results, "checks": checks}


def make_fig_intro_lln() -> None:
    """図1: (1/N) sum_{k<=N} x_k^2/q_k が N(0,Q) では 1、N(0,2Q) では 2 に集まる様子。"""
    rng = np.random.default_rng(np.random.SeedSequence([20270102, 1]))
    N_max = 10000
    n_paths = 5
    ks = np.arange(1, N_max + 1, dtype=np.float64)

    fig, ax = plt.subplots(figsize=(6.8, 3.3))
    for i in range(n_paths):
        z1 = rng.standard_normal(N_max)
        z2 = rng.standard_normal(N_max)
        p1 = np.cumsum(z1 * z1) / ks
        p2 = 2.0 * np.cumsum(z2 * z2) / ks
        lbl1 = r"$N(0,Q)$ の標本（5本）" if i == 0 else None
        lbl2 = r"$N(0,2Q)$ の標本（5本）" if i == 0 else None
        ax.semilogx(ks, p1, color="#1F4E79", alpha=0.65, lw=1.0, label=lbl1)
        ax.semilogx(ks, p2, color="#A12A2A", alpha=0.65, lw=1.0, label=lbl2)

    ax.axhline(1.0, color="#1F4E79", ls="--", lw=1.2, label="極限 $1$")
    ax.axhline(2.0, color="#A12A2A", ls="--", lw=1.2, label="極限 $2$")
    ax.set_xlim(1, N_max)
    ax.set_ylim(0.0, 5.2)
    ax.set_xlabel(r"打ち切り個数 $N$（対数目盛、無次元）")
    ax.set_ylabel(r"$T_N = (1/N)\sum_{k=1}^N x_k^2/q_k$（無次元）")
    ax.grid(True, which="both", ls=":", alpha=0.45)
    ax.legend(loc="upper right", fontsize=8, frameon=True, framealpha=0.95, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT_FIGS / "ch02_intro_lln.pdf")
    plt.close(fig)


def make_fig_white_noise() -> None:
    """図2: d=1 の空間ホワイトノイズの部分和（同じ乱数列で N=10, 100, 1000）。"""
    rng = np.random.default_rng(np.random.SeedSequence([20270102, 3]))
    xi = rng.standard_normal(1000)
    x = np.linspace(0.0, np.pi, 2001)
    # e_k(x) = sqrt(2/pi) sin(kx)
    coef = math.sqrt(2.0 / math.pi)
    ks = np.arange(1, 1001)
    # 累積で計算（メモリ節約のためループ）
    partial = np.zeros_like(x)
    snapshots = {}
    for k in ks:
        partial = partial + xi[k - 1] * coef * np.sin(k * x)
        if k in (10, 100, 1000):
            snapshots[k] = partial.copy()

    fig, axes = plt.subplots(3, 1, figsize=(6.8, 5.2), sharex=True)
    colors = {10: "#1F4E79", 100: "#2E6B30", 1000: "#A12A2A"}
    for ax, N in zip(axes, (10, 100, 1000)):
        y = snapshots[N]
        ax.plot(x, y, color=colors[N], lw=0.8 if N == 1000 else 1.0, label=f"$N={N}$")
        ax.axhline(0.0, color="#555555", lw=0.6, ls=":")
        ymax = max(abs(y.min()), abs(y.max()))
        ax.set_ylim(-ymax * 1.12, ymax * 1.48)
        ax.set_ylabel(r"$W_N(x)$")
        ax.grid(True, ls=":", alpha=0.4)
        ax.legend(loc="upper right", fontsize=8, frameon=True, framealpha=0.95)
        rms = float(np.sqrt(np.mean(y * y)))
        ax.text(0.015, 0.85, f"最大振幅 {np.max(np.abs(y)):.1f}（RMS {rms:.1f}）",
                transform=ax.transAxes, fontsize=7.5, color="#333333",
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#cccccc", lw=0.5, alpha=0.92))

    axes[-1].set_xlim(0.0, np.pi)
    axes[-1].set_xticks([0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi])
    axes[-1].set_xticklabels(["$0$", r"$\pi/4$", r"$\pi/2$", r"$3\pi/4$", r"$\pi$"])
    axes[-1].set_xlabel(r"空間座標 $x \in (0,\pi)$")
    fig.tight_layout()
    fig.savefig(OUT_FIGS / "ch02_white_noise.pdf")
    plt.close(fig)

    # 本文引用用の統計量を出力
    for N in (10, 100, 1000):
        y = snapshots[N]
        print(f"White noise N={N:4d}: max|W_N|={np.max(np.abs(y)):.2f}, "
              f"||W_N||_L2={math.sqrt(np.sum(xi[:N]**2)):.2f}, sqrt(N)={math.sqrt(N):.2f}")


def make_fig_gauss_sep(samples: dict, results: dict, threshold: float) -> None:
    """図3: 数値実験の統計量 T_N のヒストグラム（N=1, 10, 100, 10000）。"""
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 4.8))
    Ns = [1, 10, 100, 10000]
    ranges = {1: (0.0, 6.0), 10: (0.0, 4.8), 100: (0.5, 3.2), 10000: (0.9, 2.1)}
    bins_n = {1: 48, 10: 45, 100: 45, 10000: 45}

    for ax, N in zip(axes.ravel(), Ns):
        t1, t2 = samples[N]
        lo, hi = ranges[N]
        edges = np.linspace(lo, hi, bins_n[N] + 1)
        ax.hist(t1, bins=edges, density=True, color="#1F4E79", alpha=0.45,
                edgecolor="#1F4E79", lw=0.4, label=r"$N(0,Q)$")
        ax.hist(t2, bins=edges, density=True, color="#A12A2A", alpha=0.45,
                edgecolor="#A12A2A", lw=0.4, label=r"$N(0,2Q)$")
        ax.axvline(threshold, color="#222222", ls="--", lw=1.1, label="しきい値 $1.5$")
        r = results[N]
        ax.set_title(f"$N={N}$（平均誤り率 {r['e_avg']:.4f}）", fontsize=9)
        ax.set_xlim(lo, hi)
        ax.set_ylabel("密度")
        ax.set_xlabel(r"$T_N$（無次元）")
        ax.grid(True, ls=":", alpha=0.35)
        if N in (1, 10000):
            ax.legend(loc="upper right", fontsize=7.5, frameon=True, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(OUT_FIGS / "ch02_gauss_sep.pdf")
    plt.close(fig)


if __name__ == "__main__":
    make_fig_intro_lln()
    make_fig_white_noise()
    exp_res = run_experiment()
    if not exp_res["passed"]:
        print("EXPERIMENT FAILED PRE-SPECIFIED CRITERIA")
        sys.exit(1)
    print("ALL EXPERIMENT CRITERIA PASSED: sim_ch02.py")
