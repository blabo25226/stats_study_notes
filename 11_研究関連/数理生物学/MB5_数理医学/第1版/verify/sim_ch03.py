"""Numerical experiment for MB5 Chapter 3: がんの進化動態.

Pre-registered design & pass/fail criteria (fixed BEFORE first execution):
- Purpose: Verify by Monte Carlo simulation (all values are illustrative model
  parameters, NOT clinical or experimental data):
    (i)  Direct Moran process (constant size N, self-replacement allowed,
         fitness r of mutant vs 1 of wild-type) starting from i = 1 mutant:
         empirical fixation probability matches rho_1(N, r) for
         (N, r) in {20, 50} x {0.9, 1.0, 1.1}.
    (ii) Continuous-time Luria-Delbruck fluctuation test (exponential sensitive
         growth S(t) = N_0 exp(b t), N_0 = 1, R = N_f/N_0 = 1000, b = 1,
         mutation probability u = 5e-4 per division, no death d = d' = 0):
         variance-to-mean ratio (Fano factor) is far greater than 1, the p_0
         method estimates m_R = u(N_f - N_0) accurately, and a negative control
         (induced mutation: Poisson with the same theoretical mean E[V]) yields
         Fano factor close to 1.
    (iii) Time-step discretization check (seed 0): compare exact Poisson
         random measure (PRM) simulation against fixed-step binomial/Poisson
         arrival grids with dt = 0.10 and dt = 0.02.
- Seeds & sample sizes:
    Master SeedSequence(20270301) spawned into 3 independent streams (0, 1, 2).
    Moran: n_rep = 10,000 trajectories per (N, r) per seed (180,000 total).
    Fluctuation test: C = 20,000 cultures per seed (60,000 total).
    Negative control (Poisson): C = 20,000 cultures per seed.
    Discretization check (seed 0): C = 20,000 cultures each for dt = 0.10, 0.02.
- Pre-registered pass/fail criteria (evaluated per seed; failures reported honestly):
    C1: For every seed and every (N, r) in {20, 50} x {0.9, 1.0, 1.1},
        |rho_hat - rho_th| <= 3.5 * SE_th, where SE_th = sqrt(rho_th*(1-rho_th)/n_rep).
    C2a: For every seed, Fano factor F_LD = s_V^2 / mean_V > 100.
    C2b: For every seed, negative control F_Po satisfies |F_Po - 1| <= 0.10.
    C3: For every seed, p_0 estimate m_hat = -log(Z/C) satisfies
        |m_hat - m_R| <= 3.5 * sqrt((exp(m_R) - 1) / C).
    C4 (seed 0 step-size check): For dt in {0.10, 0.02}, |m_hat(dt) - m_R|
        <= 3.5 * sqrt((exp(m_R) - 1) / C).
- Failure conditions (abort / model discrimination check):
    F1: For N = 20, rho_hat(r = 1.1) - rho_hat(r = 0.9) <= 0.05.
    F2: F_LD / F_Po <= 50.
- Outputs:
    verify/sim_ch03_results.json
    figs/fig_ch03_opening.pdf
    figs/fig_ch03_moran.pdf
    figs/fig_ch03_ld.pdf
"""

from __future__ import annotations

import json
import math
import pathlib
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# Paths & Japanese font configuration
# ---------------------------------------------------------------------------

WORK = pathlib.Path(__file__).resolve().parent.parent
OUT_JSON = pathlib.Path(__file__).resolve().parent / "sim_ch03_results.json"
FIGS_DIR = WORK / "figs"
FIGS_DIR.mkdir(exist_ok=True)

for font_name in ["Yu Gothic", "Meiryo", "MS Gothic", "Noto Sans CJK JP", "DejaVu Sans"]:
    if any(font_name.lower() in f.name.lower() for f in matplotlib.font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = font_name
        break
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

# Palette matching 00_preamble.tex
BKBLUE = "#1F4E79"
BKGREEN = "#2E6B30"
BKRED = "#A12A2A"
BKORANGE = "#B35C00"
BKGRAY = "#555555"
BKPURPLE = "#5B3A8C"


# ---------------------------------------------------------------------------
# Exact theoretical formulas
# ---------------------------------------------------------------------------

def moran_fixation(N: int, r: float, i: int = 1) -> float:
    """Exact fixation probability in the Moran process."""
    if r == 1.0:
        return i / N
    return (1.0 - r ** (-i)) / (1.0 - r ** (-N))


# ---------------------------------------------------------------------------
# Direct Moran simulator (with self-replacement, vectorized)
# ---------------------------------------------------------------------------

def simulate_moran_direct(
    N: int, r: float, n_rep: int, rng: np.random.Generator, batch_size: int = 5000
) -> tuple[int, float]:
    """Simulate n_rep Moran trajectories starting at i=1 with self-replacement.

    Each step chooses 1 cell to reproduce proportional to fitness (mutant: r,
    wild-type: 1) and 1 cell uniformly at random from all N cells (including the
    parent) to be replaced.
    Returns (num_fixed, mean_steps_to_absorption).
    """
    n_fixed = 0
    total_steps = 0
    done = 0
    while done < n_rep:
        m = min(batch_size, n_rep - done)
        i = np.ones(m, dtype=np.int32)
        steps = np.zeros(m, dtype=np.int64)
        active = np.ones(m, dtype=bool)
        while np.any(active):
            idx = np.flatnonzero(active)
            x = i[idx]
            denom = r * x + (N - x)
            p_up = (r * x / denom) * ((N - x) / N)
            p_dn = ((N - x) / denom) * (x / N)
            u = rng.random(idx.size)
            delta = np.where(u < p_up, 1, np.where(u < p_up + p_dn, -1, 0))
            x_new = x + delta
            i[idx] = x_new
            steps[idx] += 1
            finished = (x_new == 0) | (x_new == N)
            if np.any(finished):
                active[idx[finished]] = False
        n_fixed += int(np.sum(i == N))
        total_steps += int(np.sum(steps))
        done += m
    return n_fixed, total_steps / n_rep


# ---------------------------------------------------------------------------
# Exact Luria-Delbruck simulator (continuous-time exponential, Yule clones)
# ---------------------------------------------------------------------------

def simulate_ld_exact(
    N0: float, R: float, u: float, C: int, rng: np.random.Generator
) -> np.ndarray:
    """Exact PRM simulation of V (mutant count at N(t_f) = N0 * R).

    Sensitive growth: S(t) = N0 * exp(b*t), b > 0, t in [0, t_f] with exp(b*t_f) = R.
    Mutations arrive as NHPP with rate u * b * S(t) -> total count K ~ Po(m_R),
    m_R = u * N0 * (R - 1).
    Conditional on K, arrival times satisfy exp(b*T) = 1 + (R - 1)*U, U ~ Unif(0,1).
    Each Yule clone has size Y ~ Geom(p) on {1, 2, ...} with p = exp(-b*(t_f - T))
    = (1 + (R - 1)*U) / R. (Independent of b.)
    """
    m_R = u * N0 * (R - 1.0)
    K = rng.poisson(m_R, size=C)
    total_mut = int(np.sum(K))
    V = np.zeros(C, dtype=np.int64)
    if total_mut > 0:
        culture_ids = np.repeat(np.arange(C, dtype=np.int64), K)
        U = rng.random(total_mut)
        p = (1.0 + (R - 1.0) * U) / R
        Y = rng.geometric(p)
        np.add.at(V, culture_ids, Y)
    return V


def simulate_ld_discretized(
    N0: float, R: float, b: float, u: float, C: int, dt: float, rng: np.random.Generator
) -> np.ndarray:
    """Fixed time-step discretization check for mutation arrival times.

    Divides [0, t_f] into intervals of width dt (last clipped), evaluates the
    exact interval mean lambda_k = u * N0 * (exp(b*t_{k+1}) - exp(b*t_k)),
    places arrivals at interval midpoints, and draws exact Yule clone sizes.
    """
    t_f = math.log(R) / b
    edges = np.arange(0.0, t_f, dt)
    if edges[-1] < t_f:
        edges = np.append(edges, t_f)
    V = np.zeros(C, dtype=np.int64)
    for k in range(len(edges) - 1):
        t0, t1 = edges[k], edges[k + 1]
        lam = u * N0 * (math.exp(b * t1) - math.exp(b * t0))
        t_mid = 0.5 * (t0 + t1)
        p = math.exp(-b * (t_f - t_mid))
        K_bin = rng.poisson(lam, size=C)
        n_mut = int(np.sum(K_bin))
        if n_mut > 0:
            cids = np.repeat(np.arange(C, dtype=np.int64), K_bin)
            Y = rng.geometric(p, size=n_mut)
            np.add.at(V, cids, Y)
    return V


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def make_fig_opening(V_sample: np.ndarray, m_R: float, mean_th: float) -> None:
    """Figure 1: Opening simulated distribution of mutant counts across cultures."""
    bins = [
        ("0", V_sample == 0),
        ("1–5", (V_sample >= 1) & (V_sample <= 5)),
        ("6–20", (V_sample >= 6) & (V_sample <= 20)),
        ("21–100", (V_sample >= 21) & (V_sample <= 100)),
        ("101–500", (V_sample >= 101) & (V_sample <= 500)),
        ("501+", V_sample >= 501),
    ]
    labels = [b[0] for b in bins]
    fracs = [100.0 * float(np.mean(b[1])) for b in bins]
    colors = [BKBLUE, "#4C7CA6", "#4C7CA6", "#6A96BC", BKORANGE, BKRED]

    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    x = np.arange(len(labels))
    bars = ax.bar(x, fracs, color=colors, width=0.66, edgecolor="black", linewidth=0.5)
    for bar, f in zip(bars, fracs):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            f + 1.2,
            f"{f:.1f}%" if f >= 1.0 else f"{f:.2f}%",
            ha="center", va="bottom", fontsize=7.5,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_xlabel("培養終了時の耐性細胞数 $V$（模型の階級）", fontsize=9)
    ax.set_ylabel("培養の割合（%）", fontsize=9)
    ax.set_ylim(0, 76)
    ax.grid(axis="y", color="#DDDDDD", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.text(
        0.97, 0.92,
        f"模型の模擬（実データではない）\n"
        f"$C={len(V_sample):,}$ 培養、$m_R={m_R:.4f}$\n"
        f"0個の割合：{100*float(np.mean(V_sample==0)):.1f}%\n"
        f"標本平均：{float(np.mean(V_sample)):.2f}（理論 {mean_th:.2f}）\n"
        f"最大値：{int(np.max(V_sample))}",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#BBBBBB", alpha=0.95),
    )
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig_ch03_opening.pdf")
    plt.close(fig)


def make_fig_moran(moran_summary: list[dict]) -> None:
    """Figure 2: Moran fixation probability rho_1(N, r) theory + simulation."""
    r_grid = np.linspace(0.84, 1.25, 300)
    curves = [
        (10, BKRED, "-.", "$N=10$"),
        (20, BKBLUE, "-", "$N=20$"),
        (50, BKGREEN, "--", "$N=50$"),
        (200, BKORANGE, ":", "$N=200$"),
    ]
    fig, ax = plt.subplots(figsize=(6.2, 3.5))
    for N, col, ls, lbl in curves:
        y = [moran_fixation(N, float(rv), 1) for rv in r_grid]
        ax.plot(r_grid, y, color=col, linestyle=ls, linewidth=1.6, label=lbl)
    y_inf = np.where(r_grid > 1.0, 1.0 - 1.0 / r_grid, 0.0)
    ax.plot(r_grid, y_inf, color="black", linestyle="-", linewidth=1.1, alpha=0.75,
            label="$N\\to\\infty$（$\\max(0, 1-1/r)$）")

    # Overlay pooled simulation results (3 seeds = 30,000 trials per point)
    for N, marker, col in [(20, "o", BKBLUE), (50, "s", BKGREEN)]:
        pts = [d for d in moran_summary if d["N"] == N]
        rs = [d["r"] for d in pts]
        p_hat = [d["pooled_rho_hat"] for d in pts]
        err = [2.0 * d["pooled_se_hat"] for d in pts]
        ax.errorbar(
            rs, p_hat, yerr=err, fmt=marker, color=col, markersize=5,
            capsize=3, linewidth=1.0, linestyle="none",
            label=f"模擬 $N={N}$（$\\pm 2\\,\\mathrm{{SE}}$）",
        )

    ax.axvline(1.0, color="#888888", linewidth=0.7, linestyle=":")
    ax.set_xlabel("相対適応度 $r$", fontsize=9)
    ax.set_ylabel("変異体1個からの固定確率 $\\rho_1(N, r)$", fontsize=9)
    ax.set_xlim(0.84, 1.25)
    ax.set_ylim(-0.008, 0.245)
    ax.grid(True, color="#E2E2E2", linewidth=0.6)
    ax.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.95)
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig_ch03_moran.pdf")
    plt.close(fig)


def make_fig_ld(V_ld: np.ndarray, V_po: np.ndarray, m_R: float, mean_th: float) -> None:
    """Figure 3: Tail probability P(V >= k) on log-log axes: LD vs Poisson control."""
    ks = np.unique(np.geomspace(1, 500, 60).astype(int))
    surv_ld = np.array([np.mean(V_ld >= k) for k in ks])
    surv_po = np.array([np.mean(V_po >= k) for k in ks])
    # Exact Poisson CCDF
    from scipy.stats import poisson
    surv_po_th = poisson.sf(ks - 1, mu=mean_th)
    # Asymptotic limit tail m_R / k (for R -> inf)
    k_asym = np.array([10.0, 400.0])
    surv_asym = m_R / k_asym

    fig, ax = plt.subplots(figsize=(6.2, 3.5))
    mask_ld = surv_ld > 0
    mask_po = surv_po > 0
    ax.loglog(ks[mask_ld], surv_ld[mask_ld], color=BKBLUE, linewidth=1.8,
              label="揺動試験の模擬（$R=1000$、事前変異）")
    ax.loglog(k_asym, surv_asym, color=BKORANGE, linestyle="--", linewidth=1.3,
              label=f"極限裾の目安 $m_R/k$（$m_R={m_R:.4f}$）")
    ax.loglog(ks, np.maximum(surv_po_th, 1e-6), color=BKRED, linestyle=":", linewidth=1.5,
              label=f"ポアソン理論（平均 ${mean_th:.2f}$）")
    ax.loglog(ks[mask_po], surv_po[mask_po], "o", color=BKRED, markersize=3.5,
              fillstyle="none", label="ポアソン模擬（曝露後変異）")

    ax.set_xlabel("閾値 $k$（対数軸）", fontsize=9)
    ax.set_ylabel("上側確率 $P(V \\geq k)$（対数軸）", fontsize=9)
    ax.set_xlim(1, 550)
    ax.set_ylim(2e-5, 1.3)
    ax.grid(True, which="major", color="#DDDDDD", linewidth=0.6)
    ax.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.95)
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig_ch03_ld.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    t_start = time.perf_counter()
    master = np.random.SeedSequence(20270301)
    children = master.spawn(3)
    rngs = [np.random.default_rng(s) for s in children]

    # Part (i): Moran process
    Ns = [20, 50]
    rs = [0.9, 1.0, 1.1]
    n_rep = 10_000
    moran_rows = []
    moran_summary = []
    c1_pass_all = True

    for N in Ns:
        for r in rs:
            rho_th = moran_fixation(N, r, 1)
            se_th = math.sqrt(rho_th * (1.0 - rho_th) / n_rep)
            pooled_fixed = 0
            seed_entries = []
            for s_idx, rng in enumerate(rngs):
                n_fixed, mean_steps = simulate_moran_direct(N, r, n_rep, rng)
                rho_hat = n_fixed / n_rep
                z = (rho_hat - rho_th) / se_th
                passed = abs(z) <= 3.5
                if not passed:
                    c1_pass_all = False
                pooled_fixed += n_fixed
                seed_entries.append({
                    "seed": s_idx,
                    "n_fixed": n_fixed,
                    "rho_hat": round(rho_hat, 6),
                    "z": round(z, 3),
                    "mean_steps": round(mean_steps, 1),
                    "pass_C1": passed,
                })
                moran_rows.append({"N": N, "r": r, **seed_entries[-1]})
            pooled_rho = pooled_fixed / (3 * n_rep)
            pooled_se = math.sqrt(pooled_rho * (1.0 - pooled_rho) / (3 * n_rep))
            moran_summary.append({
                "N": N,
                "r": r,
                "rho_th": round(rho_th, 6),
                "se_th": round(se_th, 6),
                "pooled_rho_hat": round(pooled_rho, 6),
                "pooled_se_hat": round(pooled_se, 6),
                "pooled_z": round((pooled_rho - rho_th) / math.sqrt(rho_th * (1 - rho_th) / (3 * n_rep)), 3),
                "seeds": seed_entries,
            })

    # Failure condition F1
    r11_20 = next(d for d in moran_summary if d["N"] == 20 and d["r"] == 1.1)
    r09_20 = next(d for d in moran_summary if d["N"] == 20 and d["r"] == 0.9)
    f1_diff = r11_20["pooled_rho_hat"] - r09_20["pooled_rho_hat"]
    f1_triggered = f1_diff <= 0.05

    # Part (ii): Fluctuation test + Poisson negative control
    N0 = 1.0
    R = 1000.0
    b = 1.0
    u = 5e-4
    C = 20_000
    N_f = N0 * R
    m_R = u * N0 * (R - 1.0)
    mean_th = u * N_f * math.log(R)
    var_th = u * N_f * (2.0 * (R - 1.0) - math.log(R))
    fano_th = 2.0 * (R - 1.0) / math.log(R) - 1.0
    p0_th = math.exp(-m_R)
    se_m_th = math.sqrt((math.exp(m_R) - 1.0) / C)

    ld_seeds = []
    c2a_pass_all = True
    c2b_pass_all = True
    c3_pass_all = True
    f2_triggered = False
    V_ld_seed0 = None
    V_po_seed0 = None

    for s_idx, rng in enumerate(rngs):
        V_ld = simulate_ld_exact(N0, R, u, C, rng)
        V_po = rng.poisson(mean_th, size=C)
        if s_idx == 0:
            V_ld_seed0 = V_ld
            V_po_seed0 = V_po
        mean_ld = float(np.mean(V_ld))
        var_ld = float(np.var(V_ld, ddof=1))
        fano_ld = var_ld / mean_ld
        z_count = int(np.sum(V_ld == 0))
        p0_hat = z_count / C
        m_hat = -math.log(p0_hat)
        z_m = (m_hat - m_R) / se_m_th

        mean_po = float(np.mean(V_po))
        var_po = float(np.var(V_po, ddof=1))
        fano_po = var_po / mean_po

        p_c2a = fano_ld > 100.0
        p_c2b = abs(fano_po - 1.0) <= 0.10
        p_c3 = abs(z_m) <= 3.5
        if not p_c2a:
            c2a_pass_all = False
        if not p_c2b:
            c2b_pass_all = False
        if not p_c3:
            c3_pass_all = False
        if fano_ld / fano_po <= 50.0:
            f2_triggered = True

        ld_seeds.append({
            "seed": s_idx,
            "mean_ld": round(mean_ld, 4),
            "var_ld": round(var_ld, 2),
            "fano_ld": round(fano_ld, 2),
            "max_ld": int(np.max(V_ld)),
            "Z_zero": z_count,
            "p0_hat": round(p0_hat, 5),
            "m_hat": round(m_hat, 5),
            "z_m": round(z_m, 3),
            "mean_po": round(mean_po, 4),
            "var_po": round(var_po, 4),
            "fano_po": round(fano_po, 4),
            "fano_ratio": round(fano_ld / fano_po, 2),
            "pass_C2a": p_c2a,
            "pass_C2b": p_c2b,
            "pass_C3": p_c3,
        })

    # Part (iii): Discretized step-size comparison (seed 0)
    rng_disc = np.random.default_rng(np.random.SeedSequence(20270399))
    disc_results = []
    c4_pass_all = True
    for dt in [0.10, 0.02]:
        V_d = simulate_ld_discretized(N0, R, b, u, C, dt, rng_disc)
        p0_d = float(np.mean(V_d == 0))
        m_d = -math.log(p0_d)
        z_d = (m_d - m_R) / se_m_th
        passed = abs(z_d) <= 3.5
        if not passed:
            c4_pass_all = False
        disc_results.append({
            "dt": dt,
            "mean": round(float(np.mean(V_d)), 4),
            "fano": round(float(np.var(V_d, ddof=1) / np.mean(V_d)), 2),
            "p0_hat": round(p0_d, 5),
            "m_hat": round(m_d, 5),
            "z_m": round(z_d, 3),
            "pass_C4": passed,
        })

    # Generate figures from seed 0
    assert V_ld_seed0 is not None and V_po_seed0 is not None
    make_fig_opening(V_ld_seed0, m_R, mean_th)
    make_fig_moran(moran_summary)
    make_fig_ld(V_ld_seed0, V_po_seed0, m_R, mean_th)

    elapsed = time.perf_counter() - t_start
    results = {
        "master_seed": 20270301,
        "elapsed_sec": round(elapsed, 2),
        "moran": {
            "n_rep_per_seed": n_rep,
            "summary": moran_summary,
            "pass_C1_all": c1_pass_all,
            "F1_diff_N20": round(f1_diff, 5),
            "F1_triggered": f1_triggered,
        },
        "fluctuation": {
            "N0": N0,
            "R": R,
            "b": b,
            "u": u,
            "C_per_seed": C,
            "m_R": round(m_R, 6),
            "p0_th": round(p0_th, 6),
            "mean_th": round(mean_th, 6),
            "var_th": round(var_th, 4),
            "fano_th": round(fano_th, 4),
            "se_m_th": round(se_m_th, 6),
            "seeds": ld_seeds,
            "pass_C2a_all": c2a_pass_all,
            "pass_C2b_all": c2b_pass_all,
            "pass_C3_all": c3_pass_all,
            "F2_triggered": f2_triggered,
        },
        "discretization_check": {
            "seed": 20270399,
            "C": C,
            "rows": disc_results,
            "pass_C4_all": c4_pass_all,
        },
    }
    OUT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    # Compact summary output
    print(f"Done in {elapsed:.2f}s | C1={c1_pass_all} C2a={c2a_pass_all} C2b={c2b_pass_all} "
          f"C3={c3_pass_all} C4={c4_pass_all} | F1={f1_triggered} F2={f2_triggered}")
    for d in moran_summary:
        zs = [s["z"] for s in d["seeds"]]
        print(f"  Moran N={d['N']:2d} r={d['r']:.1f}: th={d['rho_th']:.5f} "
              f"pooled={d['pooled_rho_hat']:.5f} (z={d['pooled_z']:+.2f}) seed_z={zs}")
    for s in ld_seeds:
        print(f"  LD seed={s['seed']}: mean={s['mean_ld']:.3f} var={s['var_ld']:.1f} "
              f"F_LD={s['fano_ld']:.1f} F_Po={s['fano_po']:.3f} "
              f"m_hat={s['m_hat']:.5f} (z={s['z_m']:+.2f}) max={s['max_ld']}")
    for d in disc_results:
        print(f"  Disc dt={d['dt']:.2f}: mean={d['mean']:.3f} F={d['fano']:.1f} "
              f"m_hat={d['m_hat']:.5f} (z={d['z_m']:+.2f})")


if __name__ == "__main__":
    main()
