"""非平衡統計力学（PH6）第9章 数値実験：カッツの模型.

目的:
  N 個の1次元速度からなるカッツの模型（無次元単位、1粒子あたりの衝突率 gamma_K = 1）で、
  初期分布 v_i(0) in {+1, -1}（各 N/2 個、m_2 = 1、m_4(0) = 1）から始めたとき、
  (1) 4次モーメント m_4(t) = (1/N) sum_i v_i(t)^4 の平均が、
      本文で導いた理論曲線（および有限 N 補正つきの厳密式）に従って
      マクスウェル分布の値 3 m_2^2 = 3 へ指数的に近づくこと、
  (2) ヒストグラムから見積もった H(t) が、ゆらぎの範囲で単調に減ること、
  (3) 負の対照（衝突なし）では m_4 と H が動かないこと、
  を標準誤差つきで確かめる。

理論値（実行前に固定）:
  - 連続（N -> inf）極限: m_4^inf(t) = 3 - 2 exp(-t / 4)
  - 有限 N 厳密式:
      m_4^(N)(t) = 3N/(N+2) + (1 - 3N/(N+2)) * exp(-(t/4) * (N+2)/(N-1))
  - H のガウス極限（分散 1 の正規分布）:
      H_G = -0.5 * (1 + log(2 pi)) = -1.4189385332...
    （ビン幅 dv = 0.25 のヒストグラム推定では離散化誤差と有限標本の負バイアスが加わる）

実行前に固定した条件と合否基準（結果を見た後では変えない）:
  - 粒子数 N = 2000、衝突率 gamma_K = 1.0（全体の衝突率 N * gamma_K / 2 = 1000 / 単位時間）
  - 観測時刻 t in {0, 1, 2, 4, 8, 12}（P1 判定時刻は {1, 2, 4, 8, 12} の k = 5 点）
  - 独立なシード 3 個: 901, 902, 903（各シード内で SeedSequence で R = 40 試行を分離）
  - (P1) 各シード・各 t in {1, 2, 4, 8, 12} で:
         |mean(m_4(t)) - m_4^(N)(t)| <= 3.5 * SE(t) かつ SE(t) <= 0.02 * m_4^(N)(t)
         さらに |m_4^(N)(t) - m_4^inf(t)| < 0.005 を確認。
  - (P2) ビン [-5, 5] の 40 等分（dv = 0.25）によるヒストグラム推定 H_hat(t) で、
         各シードについて:
           (a) mean(H_hat(0) - H_hat(12)) > 3.5 * SE(H_hat(0) - H_hat(12))
           (b) 隣接時刻 t_k -> t_{k+1} で mean(H_hat(t_{k+1}) - H_hat(t_k)) <= 3.5 * SE(diff)
               （対応のある差から標準誤差を計算）
  - (P3) 全試行・全観測時刻でエネルギー保存誤差 max |m_2(t) - 1| < 1e-12
  - (P4) 負の対照（衝突なし、同じ初期状態）で max |m_4(t) - 1| < 1e-12 かつ H_hat(12) == H_hat(0)

失敗条件:
  (P1)〜(P4) のいずれか 1 つでも満たさない場合は不合格として非 0 で終了する。
  （結果を見てからシードを変えることはしない。）
"""

import json
import pathlib
import sys
import time
import numpy as np
import scipy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["mathtext.fontset"] = "cm"

WORK = pathlib.Path(__file__).resolve().parent.parent
FIGS = WORK / "figs"
OUT_JSON = pathlib.Path(__file__).resolve().parent / "sim_ch09_result.json"

N = 2000
GAMMA_K = 1.0
TIMES = np.array([0.0, 1.0, 2.0, 4.0, 8.0, 12.0])
EVAL_IDX = [1, 2, 3, 4, 5]  # t = 1, 2, 4, 8, 12
SEEDS = [901, 902, 903]
R = 40
Z_CRIT = 3.5
REL_SE_MAX = 0.02
BINS = np.linspace(-5.0, 5.0, 41)
DV = BINS[1] - BINS[0]


def m4_theory_inf(t):
    return 3.0 - 2.0 * np.exp(-t / 4.0)


def m4_theory_finite(t, n=N):
    eq = 3.0 * n / (n + 2.0)
    rate = 0.25 * (n + 2.0) / (n - 1.0)
    return eq + (1.0 - eq) * np.exp(-rate * t)


def hist_H(v):
    """v: shape (R, N) -> shape (R,)"""
    r_count = v.shape[0]
    out = np.empty(r_count, dtype=float)
    for r in range(r_count):
        counts, _ = np.histogram(v[r], bins=BINS)
        p = counts / v.shape[1]
        mask = p > 0
        f_hat = p[mask] / DV
        out[r] = np.sum(p[mask] * np.log(f_hat))
    return out


def simulate_seed(seed, n=N, r_reps=R):
    ss = np.random.SeedSequence(seed)
    rng_list = [np.random.default_rng(s) for s in ss.spawn(r_reps)]

    m4_all = np.zeros((r_reps, len(TIMES)))
    m2_err_max = 0.0
    H_all = np.zeros((r_reps, len(TIMES)))

    # 負の対照（衝突なし）
    v_nc = np.ones((r_reps, n), dtype=float)
    v_nc[:, n // 2:] = -1.0
    nc_m4_err = float(np.max(np.abs(np.mean(v_nc ** 4, axis=1) - 1.0)))
    H_nc_0 = hist_H(v_nc)
    H_nc_12 = hist_H(v_nc)
    nc_H_err = float(np.max(np.abs(H_nc_12 - H_nc_0)))

    total_rate = 0.5 * n * GAMMA_K  # 1000 collisions / unit time
    t_steps = np.diff(TIMES)

    for r, rng in enumerate(rng_list):
        v = np.empty(n, dtype=float)
        v[:n // 2] = 1.0
        v[n // 2:] = -1.0
        rng.shuffle(v)

        m4_all[r, 0] = np.mean(v ** 4)
        m2_err_max = max(m2_err_max, abs(np.mean(v ** 2) - 1.0))
        H_all[r, 0] = hist_H(v[None, :])[0]

        for ti, dt in enumerate(t_steps, start=1):
            k_col = int(rng.poisson(total_rate * dt))
            # 事前に一括で組と角度を生成して高速化
            # （同一時刻の衝突は順序に依存するので順次適用する）
            idx_i = rng.integers(0, n, size=k_col)
            off = rng.integers(1, n, size=k_col)
            idx_j = (idx_i + off) % n
            theta = rng.uniform(0.0, 2.0 * np.pi, size=k_col)
            c = np.cos(theta)
            s = np.sin(theta)
            for m in range(k_col):
                i = idx_i[m]
                j = idx_j[m]
                vi = v[i]
                vj = v[j]
                cm = c[m]
                sm = s[m]
                v[i] = vi * cm + vj * sm
                v[j] = -vi * sm + vj * cm
            m4_all[r, ti] = np.mean(v ** 4)
            m2_err_max = max(m2_err_max, abs(np.mean(v ** 2) - 1.0))
            H_all[r, ti] = hist_H(v[None, :])[0]

    return m4_all, H_all, m2_err_max, nc_m4_err, nc_H_err


def make_figure(results):
    FIGS.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6))

    t_fine = np.linspace(0.0, 12.0, 300)
    ax1.plot(t_fine, m4_theory_inf(t_fine), color="#1F4E79", lw=1.8,
             label=r"Theory: $3 - 2e^{-t/4}$")
    ax1.axhline(3.0, color="#555555", ls="--", lw=0.9, label="Maxwell value 3")
    ax1.axhline(1.0, color="#A12A2A", ls=":", lw=1.3, label="No collisions (control)")

    colors = ["#2E6B30", "#B35C00", "#5B3A8C"]
    offsets = [-0.14, 0.0, 0.14]
    for s_idx, res in enumerate(results):
        seed = res["seed"]
        m4_mean = np.array(res["m4_mean"])
        m4_se = np.array(res["m4_se"])
        ax1.errorbar(TIMES + offsets[s_idx], m4_mean, yerr=m4_se,
                     fmt="o", ms=3.8, capsize=2.5, lw=1.0,
                     color=colors[s_idx], label=f"Seed {seed}")

    ax1.set_xlabel(r"Dimensionless time $t$ (mean collisions/particle)")
    ax1.set_ylabel(r"Fourth moment $\langle v^4 \rangle$")
    ax1.set_ylim(0.85, 3.22)
    ax1.set_xlim(-0.4, 12.5)
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=7.2, loc="lower right", frameon=True)
    ax1.set_title(r"(a) Relaxation of $\langle v^4 \rangle$", fontsize=9.5)

    # Panel (b): H(t)
    H_gauss = -0.5 * (1.0 + np.log(2.0 * np.pi))
    ax2.axhline(H_gauss, color="#555555", ls="--", lw=0.9,
                label=rf"Gaussian $H_G \approx {H_gauss:.2f}$")
    for s_idx, res in enumerate(results):
        seed = res["seed"]
        H_mean = np.array(res["H_mean"])
        H_se = np.array(res["H_se"])
        ax2.errorbar(TIMES + offsets[s_idx], H_mean, yerr=H_se,
                     fmt="s-", ms=3.6, capsize=2.5, lw=1.0,
                     color=colors[s_idx], label=f"Seed {seed}")

    ax2.set_xlabel(r"Dimensionless time $t$ (mean collisions/particle)")
    ax2.set_ylabel(r"Estimated $\widehat{H}(t)$ ($\Delta v = 0.25$)")
    ax2.set_xlim(-0.4, 12.5)
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=7.2, loc="upper right", frameon=True)
    ax2.set_title(r"(b) Histogram estimate $\widehat{H}(t)$", fontsize=9.5)

    fig.tight_layout()
    out_pdf = FIGS / "ch09_kac_sim.pdf"
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"saved figure: {out_pdf}")


def main():
    t0 = time.perf_counter()
    print(f"Python {sys.version.split()[0]}, NumPy {np.__version__}, SciPy {scipy.__version__}")
    print(f"Kac model: N={N}, gamma_K={GAMMA_K}, R={R}, seeds={SEEDS}")

    m4_inf = m4_theory_inf(TIMES)
    m4_fin = m4_theory_finite(TIMES)
    max_fin_inf_diff = float(np.max(np.abs(m4_fin - m4_inf)))
    print(f"max |m4^(N) - m4^inf| = {max_fin_inf_diff:.6f}")

    all_ok = max_fin_inf_diff < 0.005
    results = []
    max_z_p1 = 0.0
    max_rel_se = 0.0
    global_m2_err = 0.0
    global_nc_m4_err = 0.0
    global_nc_H_err = 0.0

    for seed in SEEDS:
        m4_all, H_all, m2_err, nc_m4_err, nc_H_err = simulate_seed(seed)
        m4_mean = np.mean(m4_all, axis=0)
        m4_se = np.std(m4_all, axis=0, ddof=1) / np.sqrt(R)
        H_mean = np.mean(H_all, axis=0)
        H_se = np.std(H_all, axis=0, ddof=1) / np.sqrt(R)

        global_m2_err = max(global_m2_err, m2_err)
        global_nc_m4_err = max(global_nc_m4_err, nc_m4_err)
        global_nc_H_err = max(global_nc_H_err, nc_H_err)

        # P1
        p1_ok = True
        z_list = []
        for idx in EVAL_IDX:
            z = abs(m4_mean[idx] - m4_fin[idx]) / m4_se[idx]
            rel_se = m4_se[idx] / m4_fin[idx]
            z_list.append(float(z))
            max_z_p1 = max(max_z_p1, z)
            max_rel_se = max(max_rel_se, rel_se)
            if not (z <= Z_CRIT and rel_se <= REL_SE_MAX):
                p1_ok = False

        # P2 (paired differences)
        drop = H_all[:, 0] - H_all[:, -1]
        drop_mean = float(np.mean(drop))
        drop_se = float(np.std(drop, ddof=1) / np.sqrt(R))
        p2a_ok = drop_mean > Z_CRIT * drop_se

        step_z = []
        p2b_ok = True
        for k in range(len(TIMES) - 1):
            d = H_all[:, k + 1] - H_all[:, k]
            dm = float(np.mean(d))
            ds = float(np.std(d, ddof=1) / np.sqrt(R))
            sz = dm / ds if ds > 0 else 0.0
            step_z.append(sz)
            if dm > Z_CRIT * ds:
                p2b_ok = False

        p3_ok = m2_err < 1e-12
        p4_ok = (nc_m4_err < 1e-12) and (nc_H_err == 0.0)
        seed_ok = p1_ok and p2a_ok and p2b_ok and p3_ok and p4_ok
        all_ok = all_ok and seed_ok

        print(f"seed {seed}: P1={p1_ok} (max|z|={max(z_list):.2f}), "
              f"P2a={p2a_ok} (drop={drop_mean:.4f}+-{drop_se:.4f}), "
              f"P2b={p2b_ok} (max step z={max(step_z):.2f}), "
              f"P3={p3_ok} (m2err={m2_err:.1e}), P4={p4_ok}")

        results.append({
            "seed": seed,
            "m4_mean": m4_mean.tolist(),
            "m4_se": m4_se.tolist(),
            "H_mean": H_mean.tolist(),
            "H_se": H_se.tolist(),
            "z_p1": z_list,
            "H_drop_mean": drop_mean,
            "H_drop_se": drop_se,
            "H_step_z": step_z,
            "m2_err_max": m2_err,
            "nc_m4_err": nc_m4_err,
            "nc_H_err": nc_H_err,
            "pass": seed_ok,
        })

    elapsed = time.perf_counter() - t0
    summary = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "N": N,
        "gamma_K": GAMMA_K,
        "R": R,
        "seeds": SEEDS,
        "times": TIMES.tolist(),
        "m4_theory_inf": m4_inf.tolist(),
        "m4_theory_finite": m4_fin.tolist(),
        "max_fin_inf_diff": max_fin_inf_diff,
        "max_z_p1": float(max_z_p1),
        "max_rel_se": float(max_rel_se),
        "global_m2_err": float(global_m2_err),
        "global_nc_m4_err": float(global_nc_m4_err),
        "global_nc_H_err": float(global_nc_H_err),
        "elapsed_sec": elapsed,
        "all_pass": bool(all_ok),
        "results": results,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    make_figure(results)
    print(f"elapsed: {elapsed:.2f}s, all_pass={all_ok}")
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
