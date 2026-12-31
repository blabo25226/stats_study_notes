"""Numerical experiment for MB5 Chapter 1:
Tumor growth model fitting under early-phase vs. full-curve observation windows.

Pre-registered design & pass/fail criteria (fixed BEFORE first execution):
- Purpose: Verify that when synthetic data come from a Gompertz curve with
  multiplicative lognormal error, (1) estimating log(K) from early-phase data
  alone produces drastically wider dispersion than from plateau-phase data,
  (2) exponential, logistic, and Gompertz give nearly indistinguishable in-sample
  log-scale RMSEs on the early window, and (3) extrapolation at t_ext = 16.0
  diverges wildly across models (and even within the true Gompertz family).
- True model (illustrative values, NOT clinical data):
    N(t) = K * exp(log(N0/K) * exp(-alpha * t))
    N0 = 1.0, K = 1000.0, alpha = 0.25 (1/month)
- Observation model:
    y_i = log(N(t_i)) + eps_i,   eps_i ~ i.i.d. N(0, sigma^2),  sigma = 0.08
- Observation windows (n = 8 equally spaced points each):
    Window A (early): t = np.linspace(0.0, 3.5, 8)   [N(3.5) ~ 56, 5.6% of K]
    Window B (full):  t = np.linspace(0.0, 21.0, 8)  [N(21.0) ~ 964, 96.4% of K]
- Parameter bounds (for numerical optimization in log space):
    Gompertz:  log(N0) in [-5, 10], log(K) in [log(N_max), log(1e7)], alpha in [1e-4, 5.0]
               (parameterized by logN0, d = log(K/N0) >= 0, alpha)
               Specifically bounds: logN0 in [-5, 10], d in [0.01, log(1e7)], alpha in [1e-4, 5.0]
    Logistic:  logN0 in [-5, 10], d = log(K/N0) in [0.01, log(1e7)], r in [1e-4, 5.0]
    Exponential: logN0 in [-5, 10], r in [-1.0, 5.0]
- Extrapolation target: t_ext = 16.0 months.
- Random seeds: Master SeedSequence(20270101) spawned into 3 independent streams
  (R = 200 replicates per seed; total 600 replicates).
- Pass/fail criteria (evaluated per seed AND pooled; failure reported honestly):
    C1a: In Window B, |mean(log K_hat) - log(1000)| <= 3 * SE(mean) for each seed
         and SD(log K_hat) < 0.25.
    C1b: IQR(log K_hat in Window A) / IQR(log K_hat in Window B) > 10.0 for each seed.
    C2:  In Window A, max(median RMSE) - min(median RMSE) < 0.02 across the
         three models (Gompertz, logistic, exponential) for each seed.
    C3:  In Window A at t_ext = 16.0, median |log N_hat - log N_true| > 2.0
         for exponential, > 0.5 for logistic, and IQR(log N_hat) > 1.0 for Gompertz
         (each seed).
    C4:  Solver tolerance check on first 50 replicates of seed 0 in Window B:
         |median(log K_hat, tol=1e-12) - median(log K_hat, tol=1e-8)| < 1e-4.
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.optimize import least_squares

# --- Parameters ---
N0_TRUE = 1.0
K_TRUE = 1000.0
ALPHA_TRUE = 0.25
SIGMA = 0.08
LOG_K_TRUE = float(np.log(K_TRUE))
D_TRUE = float(np.log(K_TRUE / N0_TRUE))

T_A = np.linspace(0.0, 3.5, 8)
T_B = np.linspace(0.0, 21.0, 8)
T_EXT = 16.0

R_PER_SEED = 200
N_SEEDS = 3
MASTER_SEED = 20270101
CAP_D = float(np.log(1e7))

HERE = pathlib.Path(__file__).resolve().parent
FIGS = HERE.parent / "figs"
FIGS.mkdir(exist_ok=True)


def log_gompertz(t: np.ndarray, logn0: float, d: float, alpha: float) -> np.ndarray:
    return logn0 + d * (1.0 - np.exp(-alpha * t))


def log_logistic(t: np.ndarray, logn0: float, d: float, r: float) -> np.ndarray:
    # u0 = exp(-d), log(u(t)) = log(u0) - log(u0 + (1-u0)*exp(-r*t))
    # log N(t) = logn0 + d - log(1 + (exp(d)-1)*exp(-r*t))
    # Stable form using logaddexp:
    #   exp(d) - 1 = expm1(d) > 0 for d > 0
    return logn0 + d - np.logaddexp(0.0, np.log(np.expm1(d)) - r * t)


def fit_exp(t: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    # Closed-form OLS
    A = np.column_stack([np.ones_like(t), t])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ beta
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    return beta, rmse


def fit_gompertz(t: np.ndarray, y: np.ndarray, tol: float = 1e-9) -> tuple[np.ndarray, float]:
    lb = np.array([-5.0, 0.01, 1e-4])
    ub = np.array([10.0, CAP_D, 5.0])
    # Multiple starts to avoid local traps
    starts = [
        np.array([float(y[0]), 6.9, 0.25]),
        np.array([float(y[0]), 2.5, 0.6]),
        np.array([float(y[0]), 11.0, 0.08]),
    ]
    best = None
    for x0 in starts:
        x0 = np.clip(x0, lb + 1e-6, ub - 1e-6)
        res = least_squares(
            lambda p: log_gompertz(t, p[0], p[1], p[2]) - y,
            x0, bounds=(lb, ub), ftol=tol, xtol=tol, gtol=tol, max_nfev=800,
        )
        if best is None or res.cost < best.cost:
            best = res
    rmse = float(np.sqrt(2.0 * best.cost / len(t)))
    return best.x, rmse


def fit_logistic(t: np.ndarray, y: np.ndarray, tol: float = 1e-9) -> tuple[np.ndarray, float]:
    lb = np.array([-5.0, 0.01, 1e-4])
    ub = np.array([10.0, CAP_D, 5.0])
    starts = [
        np.array([float(y[0]), 6.9, 0.8]),
        np.array([float(y[0]), 4.5, 1.3]),
        np.array([float(y[0]), 11.0, 0.5]),
    ]
    best = None
    for x0 in starts:
        x0 = np.clip(x0, lb + 1e-6, ub - 1e-6)
        res = least_squares(
            lambda p: log_logistic(t, p[0], p[1], p[2]) - y,
            x0, bounds=(lb, ub), ftol=tol, xtol=tol, gtol=tol, max_nfev=800,
        )
        if best is None or res.cost < best.cost:
            best = res
    rmse = float(np.sqrt(2.0 * best.cost / len(t)))
    return best.x, rmse


def run_seed(seed_idx: int, rng: np.random.Generator) -> dict:
    true_A = log_gompertz(T_A, np.log(N0_TRUE), D_TRUE, ALPHA_TRUE)
    true_B = log_gompertz(T_B, np.log(N0_TRUE), D_TRUE, ALPHA_TRUE)
    y_ext_true = float(log_gompertz(np.array([T_EXT]), np.log(N0_TRUE), D_TRUE, ALPHA_TRUE)[0])

    logK_A_g, logK_B_g = np.empty(R_PER_SEED), np.empty(R_PER_SEED)
    logK_A_l, logK_B_l = np.empty(R_PER_SEED), np.empty(R_PER_SEED)
    rmse_A_g, rmse_A_l, rmse_A_e = np.empty(R_PER_SEED), np.empty(R_PER_SEED), np.empty(R_PER_SEED)
    rmse_B_g, rmse_B_l, rmse_B_e = np.empty(R_PER_SEED), np.empty(R_PER_SEED), np.empty(R_PER_SEED)
    pred_A_g, pred_A_l, pred_A_e = np.empty(R_PER_SEED), np.empty(R_PER_SEED), np.empty(R_PER_SEED)
    pred_B_g = np.empty(R_PER_SEED)
    hit_cap_A = 0
    hit_cap_B = 0
    curves_A_g, curves_A_l, curves_A_e = [], [], []
    curves_B_g = []
    t_grid = np.linspace(0.0, 22.0, 221)

    logK_B_tol12 = []

    for r in range(R_PER_SEED):
        yA = true_A + rng.normal(0.0, SIGMA, size=len(T_A))
        yB = true_B + rng.normal(0.0, SIGMA, size=len(T_B))

        pAg, rAg = fit_gompertz(T_A, yA)
        pAl, rAl = fit_logistic(T_A, yA)
        pAe, rAe = fit_exp(T_A, yA)

        pBg, rBg = fit_gompertz(T_B, yB)
        pBl, rBl = fit_logistic(T_B, yB)
        pBe, rBe = fit_exp(T_B, yB)

        if seed_idx == 0 and r < 50:
            pBg12, _ = fit_gompertz(T_B, yB, tol=1e-12)
            pBg8, _ = fit_gompertz(T_B, yB, tol=1e-8)
            logK_B_tol12.append((float(pBg12[0] + pBg12[1]), float(pBg8[0] + pBg8[1])))

        logK_A_g[r] = pAg[0] + pAg[1]
        logK_B_g[r] = pBg[0] + pBg[1]
        logK_A_l[r] = pAl[0] + pAl[1]
        logK_B_l[r] = pBl[0] + pBl[1]
        if pAg[1] >= CAP_D - 1e-2:
            hit_cap_A += 1
        if pBg[1] >= CAP_D - 1e-2:
            hit_cap_B += 1

        rmse_A_g[r], rmse_A_l[r], rmse_A_e[r] = rAg, rAl, rAe
        rmse_B_g[r], rmse_B_l[r], rmse_B_e[r] = rBg, rBl, rBe

        pred_A_g[r] = log_gompertz(np.array([T_EXT]), pAg[0], pAg[1], pAg[2])[0]
        pred_A_l[r] = log_logistic(np.array([T_EXT]), pAl[0], pAl[1], pAl[2])[0]
        pred_A_e[r] = pAe[0] + pAe[1] * T_EXT
        pred_B_g[r] = log_gompertz(np.array([T_EXT]), pBg[0], pBg[1], pBg[2])[0]

        if seed_idx == 0 and r < 40:
            curves_A_g.append(log_gompertz(t_grid, pAg[0], pAg[1], pAg[2]))
            curves_A_l.append(log_logistic(t_grid, pAl[0], pAl[1], pAl[2]))
            curves_A_e.append(pAe[0] + pAe[1] * t_grid)
            curves_B_g.append(log_gompertz(t_grid, pBg[0], pBg[1], pBg[2]))

    def iqr(x: np.ndarray) -> float:
        return float(np.percentile(x, 75) - np.percentile(x, 25))

    mean_B = float(np.mean(logK_B_g))
    sd_B = float(np.std(logK_B_g, ddof=1))
    se_B = sd_B / np.sqrt(R_PER_SEED)
    z_B = abs(mean_B - LOG_K_TRUE) / se_B
    iqr_A = iqr(logK_A_g)
    iqr_B = iqr(logK_B_g)

    med_rmse_A = {
        "gompertz": float(np.median(rmse_A_g)),
        "logistic": float(np.median(rmse_A_l)),
        "exponential": float(np.median(rmse_A_e)),
    }
    med_rmse_B = {
        "gompertz": float(np.median(rmse_B_g)),
        "logistic": float(np.median(rmse_B_l)),
        "exponential": float(np.median(rmse_B_e)),
    }
    rmse_spread_A = max(med_rmse_A.values()) - min(med_rmse_A.values())

    med_ae_A = {
        "gompertz": float(np.median(np.abs(pred_A_g - y_ext_true))),
        "logistic": float(np.median(np.abs(pred_A_l - y_ext_true))),
        "exponential": float(np.median(np.abs(pred_A_e - y_ext_true))),
    }
    iqr_pred_A_g = iqr(pred_A_g)
    iqr_pred_B_g = iqr(pred_B_g)

    out = {
        "seed_idx": seed_idx,
        "y_ext_true": y_ext_true,
        "logK_B_mean": mean_B,
        "logK_B_sd": sd_B,
        "logK_B_se": se_B,
        "logK_B_z": float(z_B),
        "logK_B_iqr": iqr_B,
        "logK_A_med": float(np.median(logK_A_g)),
        "logK_A_iqr": iqr_A,
        "logK_A_sd": float(np.std(logK_A_g, ddof=1)),
        "iqr_ratio": iqr_A / iqr_B,
        "hit_cap_A_frac": hit_cap_A / R_PER_SEED,
        "hit_cap_B_frac": hit_cap_B / R_PER_SEED,
        "med_rmse_A": med_rmse_A,
        "med_rmse_B": med_rmse_B,
        "rmse_spread_A": rmse_spread_A,
        "med_ae_A": med_ae_A,
        "iqr_pred_A_g": iqr_pred_A_g,
        "iqr_pred_B_g": iqr_pred_B_g,
        "c1a_pass": bool(z_B <= 3.0 and sd_B < 0.25),
        "c1b_pass": bool(iqr_A / iqr_B > 10.0),
        "c2_pass": bool(rmse_spread_A < 0.02),
        "c3_pass": bool(
            med_ae_A["exponential"] > 2.0
            and med_ae_A["logistic"] > 0.5
            and iqr_pred_A_g > 1.0
        ),
        "_raw": {
            "logK_A_g": logK_A_g,
            "logK_B_g": logK_B_g,
            "pred_A_g": pred_A_g,
            "pred_A_l": pred_A_l,
            "pred_A_e": pred_A_e,
            "curves_A_g": curves_A_g,
            "curves_A_l": curves_A_l,
            "curves_A_e": curves_A_e,
            "curves_B_g": curves_B_g,
            "t_grid": t_grid,
            "logK_B_tol12": logK_B_tol12,
        },
    }
    if logK_B_tol12:
        arr = np.array(logK_B_tol12)
        diff_med = float(abs(np.median(arr[:, 0]) - np.median(arr[:, 1])))
        diff_max = float(np.max(np.abs(arr[:, 0] - arr[:, 1])))
        out["tol_diff_med"] = diff_med
        out["tol_diff_max"] = diff_max
        out["c4_pass"] = bool(diff_med < 1e-4)
    return out


def make_figure(res_list: list[dict]) -> pathlib.Path:
    plt.rcParams.update({
        "font.family": "Yu Gothic",
        "pdf.fonttype": 42,
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "legend.fontsize": 7.5,
    })
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.3), constrained_layout=True)

    r0 = res_list[0]["_raw"]
    t_grid = r0["t_grid"]
    y_true_grid = log_gompertz(t_grid, np.log(N0_TRUE), D_TRUE, ALPHA_TRUE)

    # Panel (a): Early window fits & extrapolation (log scale)
    ax = axes[0]
    ax.axvspan(T_A[0], T_A[-1], color="#D9E8F5", alpha=0.7, label="観測区間A")
    for k, c in enumerate(r0["curves_A_g"][:25]):
        ax.plot(t_grid, c, color="#1F4E79", alpha=0.18, lw=0.7,
                label="ゴンペルツ当てはめ" if k == 0 else None)
    ax.plot(t_grid, np.median(np.array(r0["curves_A_l"]), axis=0), color="#2E6B30", ls="--", lw=1.3, label="ロジスティック（中央値）")
    ax.plot(t_grid, np.median(np.array(r0["curves_A_e"]), axis=0), color="#A12A2A", ls=":", lw=1.4, label="指数（中央値）")
    ax.plot(t_grid, y_true_grid, color="black", lw=1.6, label="真のゴンペルツ")
    ax.axvline(T_EXT, color="#555555", ls="-.", lw=0.8)
    ax.set_ylim(-0.3, 13.5)
    ax.set_xlim(0, 22)
    ax.set_xlabel("時間 $t$（月）")
    ax.set_ylabel(r"$\log N(t)$")
    ax.set_title("(a) 区間A：$t \\in [0, 3.5]$")
    ax.legend(loc="lower right", frameon=True, framealpha=1.0, facecolor="white", edgecolor="none")

    # Panel (b): Full window fits, shown as differences from the true curve
    ax = axes[1]
    ax.axvspan(T_B[0], T_B[-1], color="#E5F2E5", alpha=0.55, label="観測区間B")
    for k, c in enumerate(r0["curves_B_g"][:25]):
        ax.plot(t_grid, c - y_true_grid, color="#1F4E79", alpha=0.3, lw=0.7,
                label="当てはめ − 真の曲線" if k == 0 else None)
    ax.axhline(0.0, color="black", lw=1.2, label="真の曲線（差 0）")
    ax.axvline(T_EXT, color="#555555", ls="-.", lw=0.8)
    ax.set_xlim(0, 22)
    ax.set_xlabel("時間 $t$（月）")
    ax.set_ylabel(r"$\log \hat N(t) - \log N(t)$")
    ax.set_title("(b) 区間B：$t \\in [0, 21]$")
    ax.legend(loc="upper right", frameon=False)

    # Panel (c): Histogram of log K_hat (pooled 600 replicates)
    ax = axes[2]
    all_A = np.concatenate([r["_raw"]["logK_A_g"] for r in res_list])
    all_B = np.concatenate([r["_raw"]["logK_B_g"] for r in res_list])
    bins = np.linspace(3.0, 16.5, 28)
    ax.hist(all_A, bins=bins, color="#A12A2A", alpha=0.45, edgecolor="#A12A2A", label="区間A（600回）")
    ax.hist(all_B, bins=bins, color="#1F4E79", alpha=0.75, edgecolor="#1F4E79", label="区間B（600回）")
    ax.axvline(LOG_K_TRUE, color="black", ls="--", lw=1.3, label=r"真の $\log K$")
    ax.set_xlabel(r"$\log \hat{K}$（ゴンペルツ）")
    ax.set_ylabel("度数")
    ax.set_title(r"(c) $\log \hat{K}$ の分布")
    ax.legend(loc="upper right", frameon=False)

    out = FIGS / "fig_ch01_sim.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    t0 = time.perf_counter()
    print(f"Python {sys.version.split()[0]}, NumPy {np.__version__}, SciPy {scipy.__version__}")
    ss = np.random.SeedSequence(MASTER_SEED)
    children = ss.spawn(N_SEEDS)
    res_list = [run_seed(i, np.random.default_rng(c)) for i, c in enumerate(children)]
    elapsed = time.perf_counter() - t0

    fig_path = make_figure(res_list)

    all_A = np.concatenate([r["_raw"]["logK_A_g"] for r in res_list])
    all_B = np.concatenate([r["_raw"]["logK_B_g"] for r in res_list])
    pooled = {
        "N_total": N_SEEDS * R_PER_SEED,
        "logK_B_mean": float(np.mean(all_B)),
        "logK_B_sd": float(np.std(all_B, ddof=1)),
        "logK_B_se": float(np.std(all_B, ddof=1) / np.sqrt(N_SEEDS * R_PER_SEED)),
        "logK_B_iqr": float(np.percentile(all_B, 75) - np.percentile(all_B, 25)),
        "logK_A_med": float(np.median(all_A)),
        "logK_A_iqr": float(np.percentile(all_A, 75) - np.percentile(all_A, 25)),
        "logK_A_cap_frac": float(np.mean(all_A >= CAP_D - 1e-2)),
        "elapsed_sec": elapsed,
    }
    pooled["iqr_ratio"] = pooled["logK_A_iqr"] / pooled["logK_B_iqr"]

    summary = {
        "env": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "master_seed": MASTER_SEED,
        "n_seeds": N_SEEDS,
        "r_per_seed": R_PER_SEED,
        "true": {"N0": N0_TRUE, "K": K_TRUE, "logK": LOG_K_TRUE, "alpha": ALPHA_TRUE, "sigma": SIGMA},
        "t_A": T_A.tolist(),
        "t_B": T_B.tolist(),
        "t_ext": T_EXT,
        "cap_logK_ratio": CAP_D,
        "per_seed": [{k: v for k, v in r.items() if k != "_raw"} for r in res_list],
        "pooled": pooled,
        "figure": "figs/" + fig_path.name,
    }

    out_json = HERE / "sim_ch01_results.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Elapsed: {elapsed:.2f}s | Figure: {fig_path}")
    print(f"Pooled logK_B: mean={pooled['logK_B_mean']:.4f} (true {LOG_K_TRUE:.4f}), SD={pooled['logK_B_sd']:.4f}, SE={pooled['logK_B_se']:.4f}, IQR={pooled['logK_B_iqr']:.4f}")
    print(f"Pooled logK_A: med={pooled['logK_A_med']:.4f}, IQR={pooled['logK_A_iqr']:.4f}, cap_frac={pooled['logK_A_cap_frac']:.3f}, IQR_ratio={pooled['iqr_ratio']:.1f}")
    for r in summary["per_seed"]:
        print(
            f"Seed {r['seed_idx']}: C1a={r['c1a_pass']} (z={r['logK_B_z']:.2f}, sdB={r['logK_B_sd']:.4f}) "
            f"C1b={r['c1b_pass']} (ratio={r['iqr_ratio']:.1f}, capA={r['hit_cap_A_frac']:.3f}) "
            f"C2={r['c2_pass']} (spread={r['rmse_spread_A']:.4f}, rmseA={r['med_rmse_A']}) "
            f"C3={r['c3_pass']} (aeA={r['med_ae_A']}, iqr_predAg={r['iqr_pred_A_g']:.2f})"
        )
        if "c4_pass" in r:
            print(f"  C4={r['c4_pass']} (tol_diff_med={r['tol_diff_med']:.2e}, tol_diff_max={r['tol_diff_max']:.2e})")


if __name__ == "__main__":
    main()
