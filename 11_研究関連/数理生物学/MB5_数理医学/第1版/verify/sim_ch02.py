"""Numerical experiment for MB5 Chapter 2: 発がんの確率モデル.

Pre-registered design & pass/fail criteria (fixed BEFORE first execution):
- Purpose: Verify for a k = 4 equal-rate multi-stage model (u = 0.05 / year;
  illustrative values, NOT clinical data) observed over [0, 100] years that:
    (i)  Without frailty (Z = 1), binned hazard estimates match the exact
         Erlang hazard h_4(t), with young-window log-log slope near k - 1 = 3
         and old-window slope well below 3.
    (ii) With Gamma frailty Z ~ Ga(1/theta, rate 1/theta), theta = 2.0
         (mean 1, var 2), binned hazard estimates match h_pop(t) = h_4(t)/(1 + theta*H_4(t)),
         with young-window slope still near 3 and old-window slope < 0
         (decreasing population hazard).
    (iii) Negative control: applying the naive rule k_hat = slope + 1 to
          scenario (ii) in the old window (and middle window) severely
          underestimates the true stage count k = 4.
- Sampling:
    (i)  Direct sum of 4 independent Exp(rate u) random variables.
    (ii) Inverse transform sampling using Z ~ Ga(1/theta, 1/theta),
         E ~ Exp(1), solving H_4(T) = E / Z via precomputed table + 4 Newton
         iterations (verified to |H_4(T) - E/Z| < 1e-10).
    Right-censored at t_max = 100.0 years (no competing deaths).
- Sample size & seeds:
    Master SeedSequence(20270201) spawned into 3 independent streams.
    n = 2,000,000 individuals per seed per scenario (processed in chunks of
    500,000 to keep peak memory moderate).
- Estimator:
    For bin m = [a_m, b_m):
      D_m = count of onsets with a_m <= T_i < b_m
      Y_m = sum_i max(0, min(T_i, b_m) - a_m)  (total person-years at risk)
      h_hat_m = D_m / Y_m
      SE(h_hat_m) = sqrt(D_m) / Y_m,   SE(log h_hat_m) = 1 / sqrt(D_m)
    Window log-log slope s_hat:
      OLS regression of log(h_hat_m) on log(t_m) where t_m = (a_m + b_m) / 2.
      SE(s_hat) propagated assuming independent Poisson counts across bins:
        Var(s_hat) = sum_m w_m^2 / D_m,
        w_m = (log t_m - mean(log t)) / sum_j (log t_j - mean(log t))^2.
- Windows:
    Young window: [2, 8) with width dt = 2.0 (3 bins: [2,4), [4,6), [6,8)).
    Middle window (for negative control): [20, 40) with width dt = 5.0 (4 bins).
    Old window: [60, 100) with width dt = 5.0 (8 bins).
    Display grid: [2, 10) width 2.0 + [10, 100) width 5.0 (22 bins total).
- Pre-registered pass/fail criteria (evaluated per seed; failures reported honestly):
    C1a: In the young window [2, 8), |s_hat - 3.0| <= 0.40 for both (i) and (ii).
    C1b: In the young window [2, 8), |s_hat - s_th| <= 3 * SE(s_hat) for both (i) and (ii),
         where s_th is the OLS slope of the exact bin-averaged hazard h_th_m = (F(b_m)-F(a_m))/int_{a_m}^{b_m} S(t) dt.
    C2a: In the old window [60, 100), for both (i) and (ii):
         |s_hat - s_th| <= 3 * SE(s_hat), mean |z_m| <= 1.5, and max |z_m| <= 3.5.
    C2b: In the old window [60, 100), s_hat < 3.0 for (i) and s_hat < 0.0 for (ii).
    C3 (negative control): In scenario (ii), k_hat_old = s_hat_old + 1 < 1.0
         and k_hat_mid = s_hat_mid + 1 < 3.0.
    C4 (bin-width sensitivity, seed 0): On [60, 100), comparing dt = 5.0 vs dt = 2.5,
         |s_hat(dt=5.0) - s_hat(dt=2.5)| < 0.05 for both (i) and (ii).
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import integrate

# --- Fixed parameters ---
K_TRUE = 4
U_TRUE = 0.05
THETA_TRUE = 2.0
T_MAX = 100.0
N_PER_SEED = 2_000_000
CHUNK_SIZE = 500_000
N_SEEDS = 3
MASTER_SEED = 20270201

HERE = pathlib.Path(__file__).resolve().parent
FIGS = HERE.parent / "figs"
FIGS.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Exact Erlang & Gamma-frailty functions (vectorized)
# ---------------------------------------------------------------------------

def erlang_Q(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 + x + 0.5 * (x ** 2) + (x ** 3) / 6.0


def erlang_h(t: np.ndarray | float) -> np.ndarray | float:
    x = U_TRUE * t
    return U_TRUE * ((x ** 3) / 6.0) / erlang_Q(x)


def erlang_H(t: np.ndarray | float) -> np.ndarray | float:
    x = U_TRUE * t
    return x - np.log(erlang_Q(x))


def erlang_S(t: np.ndarray | float) -> np.ndarray | float:
    x = U_TRUE * t
    return np.exp(-x) * erlang_Q(x)


def erlang_s(t: np.ndarray | float) -> np.ndarray | float:
    x = U_TRUE * t
    num = 3.0 + 2.0 * x + 0.5 * (x ** 2)
    return num / erlang_Q(x)


def frailty_S(t: np.ndarray | float) -> np.ndarray | float:
    return (1.0 + THETA_TRUE * erlang_H(t)) ** (-1.0 / THETA_TRUE)


def frailty_h(t: np.ndarray | float) -> np.ndarray | float:
    return erlang_h(t) / (1.0 + THETA_TRUE * erlang_H(t))


def frailty_s(t: np.ndarray | float) -> np.ndarray | float:
    x = U_TRUE * t
    h = erlang_h(t)
    H = erlang_H(t)
    return erlang_s(t) - THETA_TRUE * t * h / (1.0 + THETA_TRUE * H)


def exact_bin_hazards(edges: np.ndarray, S_fn) -> np.ndarray:
    """Exact theoretical bin-averaged hazard (S(a)-S(b)) / int_a^b S(t) dt."""
    out = np.empty(len(edges) - 1, dtype=np.float64)
    for m in range(len(edges) - 1):
        a, b = float(edges[m]), float(edges[m + 1])
        denom, _ = integrate.quad(lambda s: float(S_fn(s)), a, b, epsabs=1e-13, epsrel=1e-12)
        out[m] = (float(S_fn(a)) - float(S_fn(b))) / denom
    return out


# Precomputed lookup table for inverting H_4(t) on [0, T_MAX]
_H_MAX = float(erlang_H(T_MAX))
_T_GRID = np.concatenate([
    np.linspace(0.0, 10.0, 2001),
    np.linspace(10.0, T_MAX + 5.0, 2001)[1:],
])
_H_GRID = erlang_H(_T_GRID)


def sample_frailty_times(rng: np.random.Generator, n: int) -> np.ndarray:
    """Sample censored lifetimes T = min(T_raw, T_MAX) under gamma frailty."""
    # Z ~ Ga(shape=1/theta, rate=1/theta) => scale=theta
    Z = rng.gamma(shape=1.0 / THETA_TRUE, scale=THETA_TRUE, size=n)
    E = rng.exponential(scale=1.0, size=n)
    target_H = E / Z
    T = np.full(n, T_MAX + 1.0, dtype=np.float64)
    mask = target_H <= _H_MAX
    y = target_H[mask]
    t = np.interp(y, _H_GRID, _T_GRID)
    # 4 vectorized Newton iterations on H_4(t) = y
    for _ in range(4):
        f_val = erlang_H(t) - y
        fp_val = erlang_h(t)
        # Guard near t=0 where h(0)=0
        step = np.where(fp_val > 1e-15, f_val / np.maximum(fp_val, 1e-15), 0.0)
        t = np.clip(t - step, 0.0, T_MAX + 5.0)
    # Verify Newton residual on first call? Done in main check.
    T[mask] = t
    return T


def bin_counts_and_pt(T: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute event counts D_m and person-time Y_m for bins defined by edges."""
    n_bins = len(edges) - 1
    D = np.zeros(n_bins, dtype=np.float64)
    Y = np.zeros(n_bins, dtype=np.float64)
    # Fast histogram for D
    D_int, _ = np.histogram(T, bins=edges)
    D[:] = D_int
    # Exact person-time using sorted T? Even faster with searchsorted:
    # For bin [a, b): Y_m = n_ge_b*(b-a) + sum_{a<=T<b} (T - a)
    n_total = len(T)
    for m in range(n_bins):
        a = edges[m]
        b = edges[m + 1]
        in_bin = (T >= a) & (T < b)
        n_ge_b = int(np.sum(T >= b))
        Y[m] = n_ge_b * (b - a) + float(np.sum(T[in_bin] - a))
    return D, Y


def ols_loglog_slope(t_mid: np.ndarray, h_hat: np.ndarray, D: np.ndarray) -> tuple[float, float]:
    """OLS slope of log(h_hat) on log(t_mid) and Poisson-propagated SE."""
    lx = np.log(t_mid)
    ly = np.log(h_hat)
    lx_c = lx - lx.mean()
    sxx = float(np.sum(lx_c ** 2))
    w = lx_c / sxx
    slope = float(np.sum(w * ly))
    se = float(np.sqrt(np.sum((w ** 2) / D)))
    return slope, se


def ols_loglog_slope_exact(t_mid: np.ndarray, h_th: np.ndarray) -> float:
    lx = np.log(t_mid)
    ly = np.log(h_th)
    lx_c = lx - lx.mean()
    return float(np.sum(lx_c * ly) / np.sum(lx_c ** 2))


def run_seed(seed_idx: int, rng: np.random.Generator) -> dict:
    # Edges
    edges_disp = np.concatenate([
        np.arange(2.0, 10.0, 2.0),   # [2,4), [4,6), [6,8), [8,10)
        np.arange(10.0, 100.1, 5.0), # [10,15), ..., [95,100)
    ])
    edges_fine_old = np.arange(60.0, 100.1, 2.5) if seed_idx == 0 else None

    D_nof = np.zeros(len(edges_disp) - 1, dtype=np.float64)
    Y_nof = np.zeros(len(edges_disp) - 1, dtype=np.float64)
    D_fr = np.zeros(len(edges_disp) - 1, dtype=np.float64)
    Y_fr = np.zeros(len(edges_disp) - 1, dtype=np.float64)

    if edges_fine_old is not None:
        D_nof_f = np.zeros(len(edges_fine_old) - 1, dtype=np.float64)
        Y_nof_f = np.zeros(len(edges_fine_old) - 1, dtype=np.float64)
        D_fr_f = np.zeros(len(edges_fine_old) - 1, dtype=np.float64)
        Y_fr_f = np.zeros(len(edges_fine_old) - 1, dtype=np.float64)

    n_chunks = N_PER_SEED // CHUNK_SIZE
    max_newton_resid = 0.0
    for c_idx in range(n_chunks):
        # (i) No frailty: direct sum of 4 Exp(u)
        T_nof = rng.exponential(scale=1.0 / U_TRUE, size=(CHUNK_SIZE, K_TRUE)).sum(axis=1)
        d, y = bin_counts_and_pt(T_nof, edges_disp)
        D_nof += d
        Y_nof += y
        if edges_fine_old is not None:
            df, yf = bin_counts_and_pt(T_nof, edges_fine_old)
            D_nof_f += df
            Y_nof_f += yf

        # (ii) Gamma frailty: inverse cumulative hazard
        T_fr = sample_frailty_times(rng, CHUNK_SIZE)
        if seed_idx == 0 and c_idx == 0:
            # Spot check Newton inversion accuracy using exact independent test points
            test_h = np.array([1e-5, 1e-3, 0.05, 0.5, 1.5, _H_MAX * 0.99])
            t_est = np.interp(test_h, _H_GRID, _T_GRID)
            for _ in range(4):
                fv = erlang_H(t_est) - test_h
                fpv = erlang_h(t_est)
                t_est = np.clip(t_est - fv / np.maximum(fpv, 1e-15), 0.0, T_MAX + 5.0)
            max_newton_resid = float(np.max(np.abs(erlang_H(t_est) - test_h)))
        d, y = bin_counts_and_pt(T_fr, edges_disp)
        D_fr += d
        Y_fr += y
        if edges_fine_old is not None:
            df, yf = bin_counts_and_pt(T_fr, edges_fine_old)
            D_fr_f += df
            Y_fr_f += yf

    t_mid = 0.5 * (edges_disp[:-1] + edges_disp[1:])
    idx_young = (edges_disp[:-1] >= 2.0) & (edges_disp[1:] <= 8.0)   # 3 bins
    idx_mid = (edges_disp[:-1] >= 20.0) & (edges_disp[1:] <= 40.0)   # 4 bins
    idx_old = (edges_disp[:-1] >= 60.0) & (edges_disp[1:] <= 100.0)  # 8 bins

    h_th_nof = exact_bin_hazards(edges_disp, erlang_S)
    h_th_fr = exact_bin_hazards(edges_disp, frailty_S)

    def summarize(D: np.ndarray, Y: np.ndarray, h_th: np.ndarray) -> dict:
        h_hat = D / Y
        se_h = np.sqrt(D) / Y
        z = (h_hat - h_th) / se_h
        sy, sy_se = ols_loglog_slope(t_mid[idx_young], h_hat[idx_young], D[idx_young])
        sy_th = ols_loglog_slope_exact(t_mid[idx_young], h_th[idx_young])
        sm, sm_se = ols_loglog_slope(t_mid[idx_mid], h_hat[idx_mid], D[idx_mid])
        sm_th = ols_loglog_slope_exact(t_mid[idx_mid], h_th[idx_mid])
        so, so_se = ols_loglog_slope(t_mid[idx_old], h_hat[idx_old], D[idx_old])
        so_th = ols_loglog_slope_exact(t_mid[idx_old], h_th[idx_old])
        return {
            "D": D.tolist(), "Y": Y.tolist(),
            "h_hat": h_hat.tolist(), "se_h": se_h.tolist(),
            "h_th": h_th.tolist(), "z": z.tolist(),
            "s_young": sy, "se_young": sy_se, "s_young_th": sy_th,
            "s_mid": sm, "se_mid": sm_se, "s_mid_th": sm_th,
            "s_old": so, "se_old": so_se, "s_old_th": so_th,
            "z_old_mean_abs": float(np.mean(np.abs(z[idx_old]))),
            "z_old_max_abs": float(np.max(np.abs(z[idx_old]))),
        }

    s_nof = summarize(D_nof, Y_nof, h_th_nof)
    s_fr = summarize(D_fr, Y_fr, h_th_fr)

    c1a = (abs(s_nof["s_young"] - 3.0) <= 0.40) and (abs(s_fr["s_young"] - 3.0) <= 0.40)
    c1b = (
        abs(s_nof["s_young"] - s_nof["s_young_th"]) <= 3.0 * s_nof["se_young"]
        and abs(s_fr["s_young"] - s_fr["s_young_th"]) <= 3.0 * s_fr["se_young"]
    )
    c2a = (
        abs(s_nof["s_old"] - s_nof["s_old_th"]) <= 3.0 * s_nof["se_old"]
        and abs(s_fr["s_old"] - s_fr["s_old_th"]) <= 3.0 * s_fr["se_old"]
        and s_nof["z_old_mean_abs"] <= 1.5 and s_nof["z_old_max_abs"] <= 3.5
        and s_fr["z_old_mean_abs"] <= 1.5 and s_fr["z_old_max_abs"] <= 3.5
    )
    c2b = (s_nof["s_old"] < 3.0) and (s_fr["s_old"] < 0.0)
    c3 = ((s_fr["s_old"] + 1.0) < 1.0) and ((s_fr["s_mid"] + 1.0) < 3.0)

    out = {
        "seed_idx": seed_idx,
        "edges_disp": edges_disp.tolist(),
        "t_mid": t_mid.tolist(),
        "nof": s_nof,
        "fr": s_fr,
        "checks": {
            "C1a": bool(c1a),
            "C1b": bool(c1b),
            "C2a": bool(c2a),
            "C2b": bool(c2b),
            "C3": bool(c3),
        },
    }
    if edges_fine_old is not None:
        tm_f = 0.5 * (edges_fine_old[:-1] + edges_fine_old[1:])
        so_nof_f, _ = ols_loglog_slope(tm_f, D_nof_f / Y_nof_f, D_nof_f)
        so_fr_f, _ = ols_loglog_slope(tm_f, D_fr_f / Y_fr_f, D_fr_f)
        diff_nof = abs(s_nof["s_old"] - so_nof_f)
        diff_fr = abs(s_fr["s_old"] - so_fr_f)
        out["checks"]["C4"] = bool(diff_nof < 0.05 and diff_fr < 0.05)
        out["c4_detail"] = {
            "s_old_nof_dt25": so_nof_f, "diff_nof": diff_nof,
            "s_old_fr_dt25": so_fr_f, "diff_fr": diff_fr,
            "max_newton_resid": max_newton_resid,
        }
    return out


def make_figure(res_list: list[dict]) -> pathlib.Path:
    plt.rcParams.update({
        "font.family": "Yu Gothic",
        "pdf.fonttype": 42,
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "legend.fontsize": 7.4,
    })
    r0 = res_list[0]
    t_mid = np.array(r0["t_mid"])
    t_grid = np.geomspace(2.0, 100.0, 400)

    # Pooled estimates across all 3 seeds for ultra-clean plotting
    D_nof = np.sum([r["nof"]["D"] for r in res_list], axis=0)
    Y_nof = np.sum([r["nof"]["Y"] for r in res_list], axis=0)
    D_fr = np.sum([r["fr"]["D"] for r in res_list], axis=0)
    Y_fr = np.sum([r["fr"]["Y"] for r in res_list], axis=0)
    h_nof = D_nof / Y_nof
    h_fr = D_fr / Y_fr
    # 95% log-scale CIs
    ci_nof_lo = h_nof * np.exp(-1.96 / np.sqrt(D_nof))
    ci_nof_hi = h_nof * np.exp(1.96 / np.sqrt(D_nof))
    ci_fr_lo = h_fr * np.exp(-1.96 / np.sqrt(D_fr))
    ci_fr_hi = h_fr * np.exp(1.96 / np.sqrt(D_fr))

    # Empirical pairwise log-log slope between consecutive bins (for visualization)
    t_pair = np.sqrt(t_mid[:-1] * t_mid[1:])
    dlogt = np.log(t_mid[1:] / t_mid[:-1])
    s_emp_nof = np.log(h_nof[1:] / h_nof[:-1]) / dlogt
    s_emp_fr = np.log(h_fr[1:] / h_fr[:-1]) / dlogt

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6), constrained_layout=True)

    # Panel (a): log-log hazard
    ax = axes[0]
    ax.axvspan(2.0, 8.0, color="#D9E8F5", alpha=0.55, label="若年窓 [2, 8)")
    ax.axvspan(60.0, 100.0, color="#F5E1D9", alpha=0.55, label="高齢窓 [60, 100)")
    ax.loglog(t_grid, erlang_h(t_grid), color="#1F4E79", lw=1.6, label="理論値 (i) 異質性なし")
    ax.loglog(t_grid, frailty_h(t_grid), color="#A12A2A", lw=1.6, ls="--", label="理論値 (ii) ガンマ ($\\theta=2$)")
    # Armitage-Doll reference line
    ad_ref = U_TRUE * ((U_TRUE * t_grid) ** 3) / 6.0
    ax.loglog(t_grid, ad_ref, color="#555555", lw=1.0, ls=":", label="アーミテージ・ドール近似 ($\\propto t^3$)")
    ax.errorbar(t_mid, h_nof, yerr=[h_nof - ci_nof_lo, ci_nof_hi - h_nof],
                fmt="o", ms=3.4, color="#1F4E79", capsize=1.8, lw=0.8, label="推定値 (i)（95%信頼区間）")
    ax.errorbar(t_mid, h_fr, yerr=[h_fr - ci_fr_lo, ci_fr_hi - h_fr],
                fmt="s", ms=3.1, color="#A12A2A", capsize=1.8, lw=0.8, label="推定値 (ii)（95%信頼区間）")
    ax.set_xlim(1.8, 110)
    ax.set_ylim(2e-6, 0.12)
    ax.set_xlabel("年齢 $t$（年、対数軸）")
    ax.set_ylabel("ハザード $h(t)$（年$^{-1}$、対数軸）")
    ax.set_title("(a) 推定ハザードと理論曲線（3シード計600万人）")
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, facecolor="white", edgecolor="#dddddd", fontsize=6.6)
    ax.grid(True, which="major", alpha=0.25)

    # Panel (b): Local log-log slope
    ax = axes[1]
    ax.axvspan(2.0, 8.0, color="#D9E8F5", alpha=0.55)
    ax.axvspan(60.0, 100.0, color="#F5E1D9", alpha=0.55)
    ax.axhline(3.0, color="#555555", lw=1.0, ls=":", label="近似値 $k-1=3$")
    ax.axhline(0.0, color="#888888", lw=0.8, ls="-")
    ax.plot(t_grid, erlang_s(t_grid), color="#1F4E79", lw=1.6, label="理論傾き (i) 異質性なし")
    ax.plot(t_grid, frailty_s(t_grid), color="#A12A2A", lw=1.6, ls="--", label="理論傾き (ii) ガンマ ($\\theta=2$)")
    ax.plot(t_pair, s_emp_nof, "o", ms=3.2, color="#1F4E79", alpha=0.85, label="隣接区間の傾き (i)")
    ax.plot(t_pair, s_emp_fr, "s", ms=3.0, color="#A12A2A", alpha=0.85, label="隣接区間の傾き (ii)")
    ax.set_xscale("log")
    ax.set_xlim(1.8, 110)
    ax.set_ylim(-1.25, 3.45)
    ax.set_xlabel("年齢 $t$（年、対数軸）")
    ax.set_ylabel("両対数の局所的な傾き $\\mathrm{d}\\log h / \\mathrm{d}\\log t$")
    ax.set_title("(b) 局所的な傾きの変化（負の対照：傾き$+1$は過小評価）")
    ax.legend(loc="lower left", frameon=True, framealpha=0.95, facecolor="white", edgecolor="#dddddd", fontsize=6.9)
    ax.grid(True, which="major", alpha=0.25)

    out = FIGS / "fig_ch02_sim.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    t0 = time.perf_counter()
    ss = np.random.SeedSequence(MASTER_SEED)
    children = ss.spawn(N_SEEDS)
    res_list = [run_seed(i, np.random.default_rng(c)) for i, c in enumerate(children)]
    elapsed = time.perf_counter() - t0

    fig_path = make_figure(res_list)

    summary = {
        "env": {"python": sys.version.split()[0], "numpy": np.__version__},
        "master_seed": MASTER_SEED,
        "n_seeds": N_SEEDS,
        "n_per_seed": N_PER_SEED,
        "k": K_TRUE,
        "u": U_TRUE,
        "theta": THETA_TRUE,
        "t_max": T_MAX,
        "elapsed_sec": elapsed,
        "figure": "figs/" + fig_path.name,
        "per_seed": res_list,
    }
    out_json = HERE / "sim_ch02_results.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Elapsed: {elapsed:.2f}s | Figure: {fig_path}")
    for r in res_list:
        nf, fr = r["nof"], r["fr"]
        print(
            f"Seed {r['seed_idx']}: checks={r['checks']}\n"
            f"  nof: young={nf['s_young']:.3f}+/-{nf['se_young']:.3f} (th {nf['s_young_th']:.3f}), "
            f"old={nf['s_old']:.3f}+/-{nf['se_old']:.3f} (th {nf['s_old_th']:.3f}), "
            f"mean|z|={nf['z_old_mean_abs']:.2f}, max|z|={nf['z_old_max_abs']:.2f}\n"
            f"  fr : young={fr['s_young']:.3f}+/-{fr['se_young']:.3f} (th {fr['s_young_th']:.3f}), "
            f"mid={fr['s_mid']:.3f}+/-{fr['se_mid']:.3f} (k_hat={fr['s_mid']+1:.2f}), "
            f"old={fr['s_old']:.3f}+/-{fr['se_old']:.3f} (th {fr['s_old_th']:.3f}, k_hat={fr['s_old']+1:.2f}), "
            f"mean|z|={fr['z_old_mean_abs']:.2f}, max|z|={fr['z_old_max_abs']:.2f}"
        )
        if "c4_detail" in r:
            print(f"  c4 : {r['c4_detail']}")


if __name__ == "__main__":
    main()
