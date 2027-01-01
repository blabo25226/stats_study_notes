"""SV4 第2章 数値実験: 離散観測による初到達確率の過大評価とブラウン橋の補正

目的:
  定数ドリフト・定数拡散係数 X_t = x0 - mu*t + sigma*W_t (x0=1, mu=0.5, sigma=1)
  の初到達時刻 T = inf{t>0: X_t <= 0} について、
  (a) 格子点 t_k = k*Delta のみで壁通過を判定する方法、
  (b) 格子点間のブラウン橋による通過確率 exp(-2 X_k X_{k+1}/(sigma^2 Delta)) で補正する方法
  の2通りで推定した P(T <= t) を、逆ガウス分布の理論値 F(t) と比較する。

実行前に固定した合否基準（結果を見た後に変更しない）:
  - 独立なシード 3 個: SEEDS = [20261231, 20261232, 20261233]
  - 各シードの反復数: N_PATHS = 200_000 (チャンクサイズ 40_000 で省メモリ実行)
  - 刻み幅: DELTAS = [0.5, 0.25, 0.1, 0.025]（すべて t in {1.0, 2.0, 4.0} を割り切る）
  - 評価時刻: TIMES = [1.0, 2.0, 4.0]
  - 理論値: F(t) = Phi((mu*t - x0)/(sigma*sqrt(t))) + exp(2*mu*x0/sigma^2)*Phi((-x0 - mu*t)/(sigma*sqrt(t)))
  - 基準 (C1) 方法 (b) の無偏性（離散化誤差0）:
      3シード × 4刻み幅 × 3時刻 = 36 比較すべてについて、
      |F_hat_b - F_exact| <= z_bonf * MCSE
      ただし z_bonf = Phi^{-1}(1 - 0.005 / (2 * 36)) (両側族誤り率 alpha=0.005 のボンフェローニ補正)
      かつ MCSE <= 0.002。
  - 基準 (C2) 方法 (a) の過小評価（Tの過大評価）:
      Delta = 0.5 において、3シード × 3時刻のすべてで F_exact - F_hat_a > 5 * MCSE_a。
  - 基準 (C3) 方法 (a) の収束の速さ O(sqrt(Delta)):
      各シード・各時刻で、log(F_exact - F_hat_a) を log(Delta) に単回帰した傾きが [0.40, 0.60] に入る。
      （理論的な主要次数は 0.5。）
  - 失敗条件: (C1), (C2), (C3) のいずれか1つでも破れたら非0で終了し、そのまま報告する。
"""
import json
import pathlib
import sys
import time
import numpy as np
from scipy.stats import norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- 固定設定 ----
X0 = 1.0
MU = 0.5
SIGMA = 1.0
TIMES = [1.0, 2.0, 4.0]
DELTAS = [0.5, 0.25, 0.1, 0.025]
SEEDS = [20261231, 20261232, 20261233]
N_PATHS = 200_000
CHUNK = 40_000

N_COMPARISONS_B = len(SEEDS) * len(DELTAS) * len(TIMES)  # 36
ALPHA_FW = 0.005
Z_BONF = float(norm.isf(ALPHA_FW / (2 * N_COMPARISONS_B)))
MCSE_MAX = 0.002
SLOPE_RANGE = (0.40, 0.60)

WORK = pathlib.Path(__file__).resolve().parent
FIGS = WORK.parent / "figs"
FIGS.mkdir(exist_ok=True)
OUT_JSON = WORK / "sim_ch02_results.json"


def ig_cdf(t: float, x0: float = X0, mu: float = MU, sigma: float = SIGMA) -> float:
    s = sigma * np.sqrt(t)
    z1 = (mu * t - x0) / s
    z2 = (-x0 - mu * t) / s
    # log-space to avoid overflow if exponent were large
    term2 = np.exp(2.0 * mu * x0 / sigma**2 + norm.logcdf(z2))
    return float(norm.cdf(z1) + term2)


def simulate_one(seed: int, delta: float) -> dict:
    rng = np.random.default_rng(seed)
    t_max = max(TIMES)
    n_steps = int(round(t_max / delta))
    check_steps = {int(round(t / delta)): t for t in TIMES}
    assert len(check_steps) == len(TIMES), "delta must divide all TIMES"

    drift = -MU * delta
    scale = SIGMA * np.sqrt(delta)

    hits_a = {t: 0 for t in TIMES}
    hits_b = {t: 0 for t in TIMES}

    n_done = 0
    while n_done < N_PATHS:
        m = min(CHUNK, N_PATHS - n_done)
        x = np.full(m, X0, dtype=np.float64)
        alive_a = np.ones(m, dtype=bool)
        alive_b = np.ones(m, dtype=bool)

        for k in range(1, n_steps + 1):
            z = rng.standard_normal(m)
            u = rng.random(m)
            x_next = x + drift + scale * z

            # Method (a): grid endpoint only
            hit_grid = x_next <= 0.0
            alive_a &= ~hit_grid

            # Method (b): grid endpoint or Brownian bridge crossing inside (t_{k-1}, t_k)
            cross_b = hit_grid.copy()
            surv_both = (~hit_grid) & (x > 0.0) & alive_b
            if np.any(surv_both):
                p_cross = np.exp(-2.0 * x[surv_both] * x_next[surv_both] / (SIGMA**2 * delta))
                cross_b[surv_both] = u[surv_both] < p_cross
            alive_b &= ~cross_b

            x = x_next
            if k in check_steps:
                tt = check_steps[k]
                hits_a[tt] += int(m - np.sum(alive_a))
                hits_b[tt] += int(m - np.sum(alive_b))

        n_done += m

    res = {}
    for t in TIMES:
        pa = hits_a[t] / N_PATHS
        pb = hits_b[t] / N_PATHS
        mcse_a = float(np.sqrt(pa * (1.0 - pa) / N_PATHS))
        mcse_b = float(np.sqrt(pb * (1.0 - pb) / N_PATHS))
        res[str(t)] = {
            "p_a": pa, "mcse_a": mcse_a,
            "p_b": pb, "mcse_b": mcse_b,
        }
    return res


def plot_figure(all_data, exact, slopes) -> None:
    """図 figs/sim_ch02.pdf を作る。保存済みの JSON から作り直すときもこれを呼ぶ。"""
    # ---- Plot (saved as figs/sim_ch02.pdf) ----
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))

    # Left: CDF comparison at Delta = 0.5 (seed 20261231)
    ax = axes[0]
    t_grid = np.linspace(0.02, 4.2, 300)
    f_grid = [ig_cdf(tt) for tt in t_grid]
    ax.plot(t_grid, f_grid, color="#1F4E79", lw=1.8, label="Exact IG CDF")
    s0 = all_data[str(SEEDS[0])]["0.5"]
    ts = np.array(TIMES)
    pa = np.array([s0[str(t)]["p_a"] for t in TIMES])
    ea = 3 * np.array([s0[str(t)]["mcse_a"] for t in TIMES])
    pb = np.array([s0[str(t)]["p_b"] for t in TIMES])
    eb = 3 * np.array([s0[str(t)]["mcse_b"] for t in TIMES])
    ax.errorbar(ts - 0.06, pa, yerr=ea, fmt="s", color="#A12A2A", markersize=5, capsize=3,
                label="(a) Grid only ($\\Delta=0.5$)")
    ax.errorbar(ts + 0.06, pb, yerr=eb, fmt="o", color="#2E6B30", markersize=5, capsize=3,
                label="(b) Bridge corr. ($\\Delta=0.5$)")
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("$\\mathrm{P}(T \\leq t)$")
    ax.set_title("CDF at $\\Delta = 0.5$ (error bars: $\\pm 3$ MCSE)")
    ax.set_xlim(0, 4.3)
    ax.set_ylim(0, 0.95)
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(fontsize=8, loc="lower right")

    # Right: log-log bias of method (a) vs Delta (seed 20261231)
    ax = axes[1]
    colors = {1.0: "#1F4E79", 2.0: "#B35C00", 4.0: "#5B3A8C"}
    markers = {1.0: "o", 2.0: "s", 4.0: "^"}
    d_arr = np.array(DELTAS)
    for t in TIMES:
        tk = str(t)
        errs = np.array([exact[tk] - all_data[str(SEEDS[0])][str(d)][tk]["p_a"] for d in DELTAS])
        ax.loglog(d_arr, errs, marker=markers[t], color=colors[t], lw=1.4, markersize=5,
                  label=f"$t={t:g}$ (slope {slopes[str(SEEDS[0])][tk]:.3f})")
    # Reference slope 1/2
    ref_d = np.array([0.025, 0.5])
    ref_y = 0.22 * np.sqrt(ref_d)
    ax.loglog(ref_d, ref_y, "k--", lw=1.0, label="Slope $1/2$ ($\\propto\\sqrt{\\Delta}$)")
    ax.set_xlabel("Step size $\\Delta$")
    ax.set_ylabel("Bias $F(t) - \\widehat{F}_{(a)}(t)$")
    ax.set_title("Log-log convergence of grid-only bias")
    ax.grid(True, which="both", ls=":", alpha=0.5)
    ax.legend(fontsize=8, loc="lower right")

    plt.tight_layout()
    fig_path = FIGS / "sim_ch02.pdf"
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure to {fig_path}")


def main() -> None:
    t0 = time.perf_counter()
    exact = {str(t): ig_cdf(t) for t in TIMES}
    print(f"Pre-registered: N_PATHS={N_PATHS}, SEEDS={SEEDS}, DELTAS={DELTAS}, TIMES={TIMES}")
    print(f"Exact CDF: { {k: round(v, 6) for k, v in exact.items()} }")
    print(f"Z_BONF (36 tests, FW alpha={ALPHA_FW}) = {Z_BONF:.4f}, MCSE_MAX={MCSE_MAX}")

    all_data = {}
    # Spawn independent child seeds per (seed, delta) so (delta) runs are mutually independent
    c1_pass = True
    c2_pass = True
    c3_pass = True
    max_z_b = 0.0
    max_mcse_b = 0.0

    for si, base_seed in enumerate(SEEDS):
        ss = np.random.SeedSequence(base_seed).spawn(len(DELTAS))
        seed_res = {}
        for di, d in enumerate(DELTAS):
            # Use integer seed derived from spawned SeedSequence
            sub_seed = int(ss[di].generate_state(1)[0])
            r = simulate_one(sub_seed, d)
            seed_res[str(d)] = r
            for t in TIMES:
                tk = str(t)
                f_ex = exact[tk]
                err_b = r[tk]["p_b"] - f_ex
                z_b = abs(err_b) / r[tk]["mcse_b"]
                max_z_b = max(max_z_b, z_b)
                max_mcse_b = max(max_mcse_b, r[tk]["mcse_b"])
                if z_b > Z_BONF or r[tk]["mcse_b"] > MCSE_MAX:
                    c1_pass = False
                    print(f"FAIL C1: seed={base_seed} d={d} t={t} p_b={r[tk]['p_b']:.6f} ex={f_ex:.6f} z={z_b:.3f} mcse={r[tk]['mcse_b']:.6f}")
                if d == 0.5:
                    z_a = (f_ex - r[tk]["p_a"]) / r[tk]["mcse_a"]
                    if z_a <= 5.0:
                        c2_pass = False
                        print(f"FAIL C2: seed={base_seed} t={t} z_a={z_a:.3f}")
        all_data[str(base_seed)] = seed_res

    slopes = {}
    log_d = np.log(np.array(DELTAS, dtype=np.float64))
    for base_seed in SEEDS:
        slopes[str(base_seed)] = {}
        for t in TIMES:
            tk = str(t)
            f_ex = exact[tk]
            errs = np.array([f_ex - all_data[str(base_seed)][str(d)][tk]["p_a"] for d in DELTAS])
            if np.any(errs <= 0):
                c3_pass = False
                slopes[str(base_seed)][tk] = None
                print(f"FAIL C3 (non-positive bias): seed={base_seed} t={t} errs={errs}")
                continue
            slope, intercept = np.polyfit(log_d, np.log(errs), 1)
            slopes[str(base_seed)][tk] = float(slope)
            if not (SLOPE_RANGE[0] <= slope <= SLOPE_RANGE[1]):
                c3_pass = False
                print(f"FAIL C3 (slope): seed={base_seed} t={t} slope={slope:.4f}")

    elapsed = time.perf_counter() - t0
    print(f"\nElapsed: {elapsed:.2f}s")
    print(f"C1 (method b unbiased, {N_COMPARISONS_B} tests): {'PASS' if c1_pass else 'FAIL'} (max |z|={max_z_b:.3f} <= {Z_BONF:.3f}, max MCSE={max_mcse_b:.5f})")
    print(f"C2 (method a underestimates at Delta=0.5): {'PASS' if c2_pass else 'FAIL'}")
    print(f"C3 (method a bias slope in {SLOPE_RANGE}): {'PASS' if c3_pass else 'FAIL'}")
    print("Slopes:")
    for bs in SEEDS:
        print(f"  seed {bs}: " + ", ".join(f"t={t}: {slopes[str(bs)][str(t)]:.4f}" for t in TIMES))

    # Print summary table (seed 20261231 and across-seed mean)
    print("\nSeed 20261231 detail (Delta=0.5):")
    for t in TIMES:
        tk = str(t)
        d0 = all_data[str(SEEDS[0])]["0.5"][tk]
        print(f"  t={t}: exact={exact[tk]:.5f}, a={d0['p_a']:.5f} (se {d0['mcse_a']:.5f}, err {exact[tk]-d0['p_a']:.5f}), "
              f"b={d0['p_b']:.5f} (se {d0['mcse_b']:.5f}, err {d0['p_b']-exact[tk]:+.5f})")

    out = {
        "params": {"x0": X0, "mu": MU, "sigma": SIGMA, "times": TIMES, "deltas": DELTAS,
                   "seeds": SEEDS, "n_paths": N_PATHS, "z_bonf": Z_BONF, "mcse_max": MCSE_MAX,
                   "slope_range": list(SLOPE_RANGE)},
        "exact": exact,
        "results": all_data,
        "slopes": slopes,
        "checks": {"C1": c1_pass, "C2": c2_pass, "C3": c3_pass, "max_z_b": max_z_b, "max_mcse_b": max_mcse_b},
        "elapsed_sec": elapsed,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    plot_figure(all_data, exact, slopes)

    if not (c1_pass and c2_pass and c3_pass):
        sys.exit(1)


if __name__ == "__main__":
    main()
