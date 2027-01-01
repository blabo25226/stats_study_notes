"""第4章の数値実験と図の生成スクリプト。

合否の基準・標本数・シード・失敗条件は、結果を見る前にここで固定した。

【実験1】2状態テレグラフ型切替OU過程の定常平均・分散・峰の数
  モデル: dX_t = (s_t - delta * X_t) dt + sigma dW_t, s_t in {0, s}
          k_on: 0 -> s, k_off: s -> 0
  パラメータ: s=4, delta=1, sigma=0.5
              3組: (k_on, k_off) = (0.05, 0.1), (0.3, 0.6), (3, 6)
  シミュレーション法:
    - s_0 を定常分布 pi = k_on/(k_on+k_off) から抽出し、X_0 = s*pi/delta とおく。
    - 切替時刻を指数分布から厳密に生成し、切替と切替の間は OU 過程の厳密な推移式
      X_{t+dt} = m + (X_t - m) e^{-delta dt} + sigma * sqrt((1-e^{-2 delta dt})/(2 delta)) * Z
      （m = s_t / delta, Z ~ N(0,1)）で進める。離散化誤差は 0。
    - 終了時刻 T=20（e^{-delta T} = e^{-20} ≈ 2.1e-9 で過渡誤差は無視できる）。
  標本数: 各条件で 4 個の独立なシード（SeedSequence(20270104) から生成）× 100,000 本 = 400,000 本。
  理論値（check_ch04.py の4x4連立方程式で独立確認済み）:
    - 平均: 4/3 ≈ 1.333333（全3組）
    - 分散: (0.05, 0.1) -> 3.216787, (0.3, 0.6) -> 1.996345, (3, 6) -> 0.480556
  比べる量: 6個（3条件 × 平均・分散）。
  標準誤差: 平均は s_hat/sqrt(N)、分散は sqrt((mu4_hat - s_hat^4)/N)（非正規分布に対応）。
  合格基準（品質基準 §7.3）:
    1. ずれ: |est - theory| <= Z * SE （6個比較のため両側 0.005/6 に対応する Z = 3.34）
    2. 分解能: SE <= 0.02 * |theory|
  失敗条件: 不合格が出たらシードや基準を変えずそのまま報告する。

【実験2】平面切替線形系のリヤプノフ指数
  モデル: dX_t/dt = A_{I_t} X_t,
          A_0 = [[-1, 4], [0, -1]], A_1 = [[-1, 0], [4, -1]], 対称切替率 k
  パラメータ: k = 0.05, 0.5, 5, 100
  シミュレーション法:
    - 切替時刻の間隔 tau ~ Exp(k) を厳密に生成。
    - 各区間の厳密な行列指数 e^{A_0 tau} = e^{-tau} [[1, 4 tau], [0, 1]],
      e^{A_1 tau} = e^{-tau} [[1, 0], [4 tau, 1]] を掛けてノルムで正規化し、
      log(ノルム) を累積する（離散化誤差は 0。1次元への射影なので QR 分解の1列版と一致）。
    - 各 k について、4個の独立なシード（SeedSequence から生成）× 各 50,000 回の切替（計 200,000 回）。
      （最初の 2,000 回の切替は過渡期間として捨てる。）
  理論値 / 参照:
    - 解析解の閉形式は求めない（数値値として報告）。
    - 比較する既知の極限・判定:
      k = 0.05 は -1 に近い負の値、k = 100 は平均行列 (A_0+A_1)/2 の最大固有値 +1 に近い正の値。
      4つのシード間の標準誤差 SE = std(4推定値, ddof=1) / sqrt(4) を報告し、
      分解能基準 SE <= 0.02（および極限 k=100 で推定値が 0.9 < lambda < 1.05、k=0.05 で -1.05 < lambda < -0.5）
      を満たすことを確かめる。
  失敗条件: もしシード間の SE が 0.02 を超えたり符号が設計値と合わなければ、そのまま報告する。

生成する図（figs/ に PDF 保存、日本語フォント使用）:
  - fig04_paths.pdf : 2状態PDMPののこぎり状の道（開巻の図）
  - fig04_beta.pdf  : ベータ分布の形の変化（4組）
  - fig04_stat.pdf  : 実験1の3つの率での定常分布ヒストグラム（峰の変化）
  - fig04_lyap.pdf  : 実験2のリヤプノフ指数と切替率 k
"""
import math
import pathlib
import platform
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy import stats
from scipy.stats import norm

# 日本語フォント設定
plt.rcParams["font.family"] = ["BIZ UDGothic", "Meiryo", "Yu Gothic", "MS Gothic"]
plt.rcParams["axes.unicode_minus"] = False

OUT_FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
OUT_FIGS.mkdir(exist_ok=True)

SEED_MASTER = 20270104
Z_EXP1 = float(norm.isf(0.005 / (2 * 6)))  # 両側 0.005/6 -> 約 3.341


def exact_moments_ou_switch(s, delta, sigma, kon, koff):
    ksum = kon + koff
    pi = kon / ksum
    ex = s * pi / delta
    vx = sigma**2 / (2.0 * delta) + (s / delta)**2 * pi * (1.0 - pi) * delta / (delta + ksum)
    return ex, vx


def simulate_ou_switch_batch(rng, n_paths, s, delta, sigma, kon, koff, T):
    """切替時刻を厳密に生成し、区間内は OU 厳密推移で時刻 T まで進める。"""
    ksum = kon + koff
    pi = kon / ksum
    state = (rng.random(n_paths) < pi).astype(np.int8)  # 0 or 1
    x = np.full(n_paths, s * pi / delta, dtype=np.float64)
    t = np.zeros(n_paths, dtype=np.float64)
    active = np.ones(n_paths, dtype=bool)
    c_ou = sigma / math.sqrt(2.0 * delta)

    while np.any(active):
        idx = np.flatnonzero(active)
        st = state[idx]
        rates = np.where(st == 1, koff, kon)
        tau = rng.exponential(1.0 / rates)
        dt = np.minimum(tau, T - t[idx])
        decay = np.exp(-delta * dt)
        m = np.where(st == 1, s / delta, 0.0)
        std = c_ou * np.sqrt(1.0 - decay * decay)
        x[idx] = m + (x[idx] - m) * decay + std * rng.standard_normal(idx.size)
        t[idx] += dt
        still_going = (t[idx] < T - 1e-15)
        state[idx[still_going]] = 1 - state[idx[still_going]]
        active[idx[~still_going]] = False

    return x, state


def run_exp1(seeds):
    print("=== 実験1: 2状態テレグラフ型切替OU過程の定常分布 ===")
    print(f"Z基準値 (両側 0.005/6): {Z_EXP1:.4f}, 標本数: 各条件 4シード × 100,000 = 400,000")
    s, delta, sigma, T = 4.0, 1.0, 0.5, 20.0
    params = [(0.05, 0.1), (0.3, 0.6), (3.0, 6.0)]
    n_per_seed = 100_000
    all_ok = True
    hist_samples = {}
    exp1_summary = []

    for idx_p, (kon, koff) in enumerate(params):
        t0 = time.perf_counter()
        chunks = []
        for j in range(4):
            rng = np.random.default_rng(seeds[idx_p * 4 + j])
            x, _ = simulate_ou_switch_batch(rng, n_per_seed, s, delta, sigma, kon, koff, T)
            chunks.append(x)
        xs = np.concatenate(chunks)
        dt = time.perf_counter() - t0

        n = xs.size
        m_hat = float(np.mean(xs))
        xc = xs - m_hat
        v_hat = float(np.mean(xc**2) * n / (n - 1))
        mu4_hat = float(np.mean(xc**4))
        se_m = math.sqrt(v_hat / n)
        se_v = math.sqrt(max(mu4_hat - v_hat**2, 0.0) / n)

        ex_th, vx_th = exact_moments_ou_switch(s, delta, sigma, kon, koff)
        zm = (m_hat - ex_th) / se_m
        zv = (v_hat - vx_th) / se_v
        ok_m = abs(zm) <= Z_EXP1 and se_m <= 0.02 * abs(ex_th)
        ok_v = abs(zv) <= Z_EXP1 and se_v <= 0.02 * abs(vx_th)
        all_ok = all_ok and ok_m and ok_v

        print(f"  (k_on,k_off)=({kon},{koff}) [{dt:.1f}s]")
        print(f"    平均: est={m_hat:.5f}, se={se_m:.5f}, theory={ex_th:.5f}, z={zm:+.2f} {'OK' if ok_m else 'NG'}")
        print(f"    分散: est={v_hat:.5f}, se={se_v:.5f}, theory={vx_th:.5f}, z={zv:+.2f} {'OK' if ok_v else 'NG'}")
        hist_samples[(kon, koff)] = xs
        exp1_summary.append((kon, koff, m_hat, se_m, ex_th, v_hat, se_v, vx_th, ok_m and ok_v))

    return all_ok, hist_samples, exp1_summary


def simulate_planar_lyap_seed(rng, k, K=4.0, n_burn=2000, n_keep=50000):
    """厳密な行列指数と正規化（QRの1列版）によるリヤプノフ指数の推定。"""
    # 初期ベクトルを単位円上から取る
    theta = rng.uniform(0.0, 2.0 * math.pi)
    v0 = math.cos(theta)
    v1 = math.sin(theta)
    state = int(rng.integers(0, 2))

    # 全待ち時間を先に生成
    total = n_burn + n_keep
    taus = rng.exponential(1.0 / k, size=total)
    # 計算高速化のため Python ループ（52,000回は ~0.04s）
    sum_log_norm = 0.0
    sum_time = 0.0
    for i in range(total):
        tau = float(taus[i])
        if state == 0:
            nv0 = v0 + K * tau * v1
            nv1 = v1
        else:
            nv0 = v0
            nv1 = K * tau * v0 + v1
        r = math.hypot(nv0, nv1)
        v0 = nv0 / r
        v1 = nv1 / r
        if i >= n_burn:
            # e^{A_i tau} = e^{-tau} * [[1, K tau], [0, 1]] (or transpose)
            sum_log_norm += math.log(r) - tau
            sum_time += tau
        state = 1 - state
    return sum_log_norm / sum_time


def run_exp2(seeds):
    print("=== 実験2: 平面切替線形系 (K=4) のリヤプノフ指数 ===")
    ks = [0.05, 0.5, 5.0, 100.0]
    n_seeds = 4
    results = []
    all_ok = True
    for idx_k, k in enumerate(ks):
        t0 = time.perf_counter()
        vals = []
        for j in range(n_seeds):
            rng = np.random.default_rng(seeds[idx_k * n_seeds + j])
            vals.append(simulate_planar_lyap_seed(rng, k, K=4.0, n_burn=2000, n_keep=50000))
        vals = np.array(vals)
        mean_l = float(np.mean(vals))
        se_l = float(np.std(vals, ddof=1) / math.sqrt(n_seeds))
        dt = time.perf_counter() - t0
        ok = se_l <= 0.02
        if k == 0.05:
            ok = ok and (-1.05 < mean_l < -0.5)
        elif k == 100.0:
            ok = ok and (0.9 < mean_l < 1.05)
        all_ok = all_ok and ok
        print(f"  k={k:6.2f} [{dt:.2f}s]: est={mean_l:+.4f}, se={se_l:.4f}, "
              f"seeds={[round(float(v), 4) for v in vals]} {'OK' if ok else 'NG'}")
        results.append((k, mean_l, se_l, vals))
    return all_ok, results


# 図1だけに使う乱数の種（説明用の図。数値実験の種とは別）。
# 選び方: 1 から順に調べ、[0, 25] の切替が 8〜12 回で、端を除く滞在時間がすべて 0.6 以上になる最初の種。
PATH_SEED = 39


def make_fig_paths():
    """図1: 2状態PDMP（のこぎり状の道）と切替状態 I_t。"""
    rng = np.random.default_rng(PATH_SEED)
    s, delta, kon, koff = 4.0, 1.0, 0.35, 0.55
    T = 25.0
    t = 0.0
    x = 0.6
    state = 0
    ts = [0.0]
    xs = [x]
    st_ts = [0.0]
    st_vals = [state]
    while t < T:
        rate = koff if state == 1 else kon
        tau = float(rng.exponential(1.0 / rate))
        t_next = min(t + tau, T)
        grid = np.linspace(t, t_next, max(2, int((t_next - t) * 40)))
        eq = s / delta if state == 1 else 0.0
        xg = eq + (x - eq) * np.exp(-delta * (grid - t))
        ts.extend(grid[1:].tolist())
        xs.extend(xg[1:].tolist())
        x = float(xg[-1])
        st_ts.append(t_next)
        st_vals.append(state)
        t = t_next
        if t < T:
            state = 1 - state
            st_ts.append(t)
            st_vals.append(state)

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(7.0, 3.8), sharex=True,
        gridspec_kw={"height_ratios": [2.6, 1.0], "hspace": 0.14}
    )
    ax1.plot(ts, xs, color="#1F4E79", lw=1.6, label=r"蛋白質量 $X_t$")
    ax1.axhline(s / delta, color="#A12A2A", ls="--", lw=0.9, label=r"オンの平衡 $s/\delta = 4$")
    ax1.axhline(0.0, color="#555555", ls=":", lw=0.9, label=r"オフの平衡 $0$")
    ax1.set_ylabel(r"蛋白質量 $X_t$", fontsize=10)
    ax1.set_ylim(-0.2, 4.45)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=8.5, frameon=False, ncol=3)
    ax1.grid(alpha=0.25)

    ax2.plot(st_ts, st_vals, color="#2E6B30", lw=1.6)
    ax2.fill_between(st_ts, 0, st_vals, color="#2E6B30", alpha=0.18)
    ax2.set_yticks([0, 1])
    ax2.set_yticklabels(["切 (0)", "入 (1)"], fontsize=9)
    ax2.set_ylabel(r"状態 $I_t$", fontsize=10)
    ax2.set_xlabel(r"時刻 $t$", fontsize=10)
    ax2.set_ylim(-0.2, 1.25)
    ax2.set_xlim(0, T)
    ax2.grid(alpha=0.25)

    fig.subplots_adjust(left=0.11, right=0.97, top=0.91, bottom=0.13)
    fig.savefig(OUT_FIGS / "fig04_paths.pdf")
    plt.close(fig)


def make_fig_beta():
    """図2: ベータ分布の形の変化（4組の (alpha, beta)）。"""
    y = np.linspace(0.002, 0.998, 800)
    configs = [
        (0.5, 0.5, "#A12A2A", "-",  r"$\alpha=0.5,\ \beta=0.5$（両端で発散・二峰）"),
        (2.0, 2.0, "#1F4E79", "-",  r"$\alpha=2,\ \beta=2$（一峰・対称）"),
        (0.5, 2.0, "#B35C00", "--", r"$\alpha=0.5,\ \beta=2$（左端で発散・単調）"),
        (3.0, 1.5, "#2E6B30", "-.", r"$\alpha=3,\ \beta=1.5$（一峰・非対称）"),
    ]
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    for a, b, col, ls, lbl in configs:
        ax.plot(y, stats.beta.pdf(y, a, b), color=col, ls=ls, lw=1.7, label=lbl)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 3.6)
    ax.set_xlabel(r"無次元化した量 $y = \delta x / s$", fontsize=10)
    ax.set_ylabel(r"確率密度 $p(y)$", fontsize=10)
    ax.legend(loc="upper center", fontsize=8.3, frameon=True, ncol=2, bbox_to_anchor=(0.5, 1.0))
    ax.grid(alpha=0.25)
    fig.subplots_adjust(left=0.10, right=0.97, top=0.95, bottom=0.14)
    fig.savefig(OUT_FIGS / "fig04_beta.pdf")
    plt.close(fig)


def make_fig_stat(hist_samples):
    """図3: 実験1の3つの切替率での定常分布ヒストグラム（+ sigma=0 ベータ密度）。"""
    s, delta, sigma = 4.0, 1.0, 0.5
    configs = [
        ((0.05, 0.1), "遅い切替\n(0.05, 0.1)"),
        ((0.3,  0.6), "中間の切替\n(0.3, 0.6)"),
        ((3.0,  6.0), "速い切替\n(3, 6)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.1), sharex=True)
    x_grid = np.linspace(0.005, 3.995, 400)
    y_grid = delta * x_grid / s

    for ax, ((kon, koff), title) in zip(axes, configs):
        xs = hist_samples[(kon, koff)]
        ax.hist(xs, bins=80, range=(-0.8, 4.8), density=True,
                color="#1F4E79", alpha=0.55, edgecolor="none", label=r"実験（$\sigma=0.5$）")
        # 比較用: sigma=0 のベータ密度
        beta_pdf = (delta / s) * stats.beta.pdf(y_grid, kon / delta, koff / delta)
        ax.plot(x_grid, beta_pdf, color="#A12A2A", lw=1.4, ls="--", label=r"$\sigma=0$（ベータ）")
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel(r"$x$", fontsize=9.5)
        ax.set_xlim(-0.8, 4.8)
        ax.set_ylim(0, 1.15 if (kon, koff) == (0.05, 0.1) else (0.75 if (kon, koff) == (0.3, 0.6) else 0.9))
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("密度", fontsize=9.5)
    axes[0].legend(loc="upper center", fontsize=7.6, frameon=True)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.82, bottom=0.17, wspace=0.23)
    fig.savefig(OUT_FIGS / "fig04_stat.pdf")
    plt.close(fig)


def make_fig_lyap(exp2_results):
    """図4: 実験2のリヤプノフ指数と切替率 k（対数横軸）。"""
    ks = [r[0] for r in exp2_results]
    means = [r[1] for r in exp2_results]
    ses = [r[2] for r in exp2_results]

    fig, ax = plt.subplots(figsize=(6.8, 3.5))
    ax.axhline(0.0, color="#333333", lw=0.9, ls="-")
    ax.axhline(-1.0, color="#2E6B30", lw=1.0, ls=":", label=r"遅い切替の極限 $-1$")
    ax.axhline(1.0, color="#A12A2A", lw=1.0, ls="--", label=r"平均行列 $\bar A$ の最大固有値 $+1$")
    ax.errorbar(ks, means, yerr=[3.0 * s for s in ses], fmt="o-", color="#1F4E79",
                lw=1.6, ms=6, capsize=4, label=r"推定値（誤差棒は $\pm 3\mathrm{SE}$）")
    for k, m in zip(ks, means):
        offset = 0.08 if m < 0.7 else -0.14
        ax.annotate(f"{m:+.3f}", xy=(k, m), xytext=(0, 8 if offset > 0 else -13),
                    textcoords="offset points", ha="center", fontsize=8.5, color="#1F4E79")
    ax.set_xscale("log")
    ax.set_xlim(0.03, 180)
    ax.set_ylim(-1.25, 1.25)
    ax.set_xlabel(r"切替率 $k$（対数目盛）", fontsize=10)
    ax.set_ylabel(r"リヤプノフ指数 $\lambda(k)$", fontsize=10)
    ax.legend(loc="upper left", fontsize=8.3, frameon=True)
    ax.grid(alpha=0.25, which="both")
    fig.subplots_adjust(left=0.11, right=0.97, top=0.95, bottom=0.14)
    fig.savefig(OUT_FIGS / "fig04_lyap.pdf")
    plt.close(fig)


def main():
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}")
    print(f"Master seed: {SEED_MASTER}")
    ss = np.random.SeedSequence(SEED_MASTER)
    ss_exp1, ss_exp2, _ = ss.spawn(3)
    s_exp1 = ss_exp1.spawn(12)
    s_exp2 = ss_exp2.spawn(16)

    ok1, hist_samples, _ = run_exp1(s_exp1)
    ok2, exp2_results = run_exp2(s_exp2)

    make_fig_paths()
    make_fig_beta()
    make_fig_stat(hist_samples)
    make_fig_lyap(exp2_results)
    print(f"Saved figures to {OUT_FIGS}")

    if not (ok1 and ok2):
        print(f"RESULT: FAIL (exp1={ok1}, exp2={ok2})")
        sys.exit(1)
    print("RESULT: ALL PASS")


if __name__ == "__main__":
    main()
