"""PH6 第8章の数値実験: 円周上の平均場モデル（HMF 模型）。

モデル（無次元単位: m=1, L=2*pi, 結合定数=1, U=0）:
    H_N = sum_i p_i^2 / 2 - (1/N) sum_{i<j} cos(x_i - x_j)
時間発展:
    固定刻み dt の速度ベルレ法（シンプレクティック、2次精度）。
    力 F_i = -Mx sin x_i + My cos x_i を O(N) で計算する。
初期分布:
    x_i(0) ~ Uniform(-pi, pi), p_i(0) ~ Normal(0, 1)（すべて独立）。
    これは T=1/k_B (> T_c=1/2) の一様なブラソフ定常解にあたる。

--- 実行前に固定した判定基準（結果を見た後で変えない） ---
対象:
    N_list = [100, 400, 1600, 6400]
    T_end = 1.0, dt = 0.05 (20ステップ)
    R_trials = 200（各 (N, seed) で独立な試行）
    seeds = [101, 202, 303]（3つの独立なシード）
測定量:
    M_x(T) = (1/N) sum_i cos x_i(T) の標本標準偏差 s_M(N) と標本平均 bar_M(N)、
    および最大エネルギー誤差 e_max = max_{0<=t<=T} |H_N(t) - H_N(0)| / N の試行平均。
合格基準:
    (P1) 各シードで log s_M(N) を log N に最小二乗回帰した傾き alpha が、
         |alpha - (-0.5)| <= 3 * SE(alpha) かつ -0.60 <= alpha <= -0.40。
         （ここでの SE(alpha) は回帰の理論的な標本誤差 1/sqrt(2*(R-1)*sum(z_i^2))）
    (P2) すべての (N, seed) の12組で |bar_M(N)| <= 3.5 * s_M(N) / sqrt(R_trials)。
    (P3) すべての (N, seed) で平均 max |H_N(t) - H_N(0)| / N < 1.0e-3。
         また N=400（シード 999, 50試行）で dt=0.05 と dt=0.025 のエネルギー誤差比が
         [3.5, 4.5] に入る（2次精度の確認）。
失敗条件:
    (P1)〜(P3) のいずれか1つでも満たさない場合、その項目をそのまま不合格として記録する。
"""
import json
import math
import pathlib
import time
import numpy as np

OUT_JSON = pathlib.Path(__file__).resolve().parent / "sim_ch08_result.json"

N_LIST = [100, 400, 1600, 6400]
T_END = 1.0
DT = 0.05
STEPS = int(round(T_END / DT))
R_TRIALS = 200
SEEDS = [101, 202, 303]


def energy_per_particle(x, p):
    """(R, N) 配列から各試行の H_N / N を返す。"""
    mx = np.mean(np.cos(x), axis=1)
    my = np.mean(np.sin(x), axis=1)
    n = x.shape[1]
    ke = 0.5 * np.mean(p * p, axis=1)
    # -(1/N) sum_{i<j} cos(x_i - x_j) = -(N/2)(mx^2 + my^2) + 1/2
    pe = -0.5 * (mx * mx + my * my) + 0.5 / n
    return ke + pe


def run_batch(rng, N, R, dt, steps):
    """R 試行をベクトル化して速度ベルレ法で進める。"""
    x = rng.uniform(-math.pi, math.pi, size=(R, N))
    p = rng.normal(0.0, 1.0, size=(R, N))
    e0 = energy_per_particle(x, p)
    max_de = np.zeros(R)

    cx = np.cos(x)
    sx = np.sin(x)
    mx = cx.mean(axis=1, keepdims=True)
    my = sx.mean(axis=1, keepdims=True)
    f = -mx * sx + my * cx

    for _ in range(steps):
        p += 0.5 * dt * f
        x = (x + dt * p + math.pi) % (2.0 * math.pi) - math.pi
        cx = np.cos(x)
        sx = np.sin(x)
        mx = cx.mean(axis=1, keepdims=True)
        my = sx.mean(axis=1, keepdims=True)
        f = -mx * sx + my * cx
        p += 0.5 * dt * f
        et = energy_per_particle(x, p)
        max_de = np.maximum(max_de, np.abs(et - e0))

    mx_final = mx[:, 0]
    return mx_final, max_de


def main():
    t0 = time.perf_counter()
    results = {
        "params": {
            "N_list": N_LIST,
            "T_end": T_END,
            "dt": DT,
            "steps": STEPS,
            "R_trials": R_TRIALS,
            "seeds": SEEDS,
        },
        "seeds": {},
    }

    logN = np.log(np.array(N_LIST, dtype=float))
    z = logN - logN.mean()
    # 独立な R 標本の正規近似に基づく log(s_M) の標準誤差 ≈ 1 / sqrt(2*(R-1))
    se_log_s = 1.0 / math.sqrt(2.0 * (R_TRIALS - 1))
    se_alpha = se_log_s / math.sqrt(float(np.sum(z * z)))

    p1_ok = True
    p2_ok = True
    p3_ok = True

    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        rows = []
        s_list = []
        for N in N_LIST:
            # メモリ節約のため N=6400 は 50 試行ずつ分割実行
            chunk = 50 if N >= 6400 else R_TRIALS
            mx_all = []
            de_all = []
            done = 0
            while done < R_TRIALS:
                r = min(chunk, R_TRIALS - done)
                mx_f, de_f = run_batch(rng, N, r, DT, STEPS)
                mx_all.append(mx_f)
                de_all.append(de_f)
                done += r
            mx_all = np.concatenate(mx_all)
            de_all = np.concatenate(de_all)
            mean_m = float(np.mean(mx_all))
            sd_m = float(np.std(mx_all, ddof=1))
            se_m = sd_m / math.sqrt(R_TRIALS)
            mean_de = float(np.mean(de_all))
            max_de_worst = float(np.max(de_all))
            cell_p2 = abs(mean_m) <= 3.5 * se_m
            cell_p3 = mean_de < 1.0e-3
            if not cell_p2:
                p2_ok = False
            if not cell_p3:
                p3_ok = False
            s_list.append(sd_m)
            rows.append({
                "N": N,
                "mean_Mx": mean_m,
                "sd_Mx": sd_m,
                "se_mean_Mx": se_m,
                "z_mean": mean_m / se_m,
                "mean_max_dE_per_N": mean_de,
                "worst_max_dE_per_N": max_de_worst,
                "p2_pass": cell_p2,
                "p3_pass": cell_p3,
            })

        log_s = np.log(np.array(s_list))
        alpha = float(np.sum(z * (log_s - log_s.mean())) / np.sum(z * z))
        intercept = float(log_s.mean() - alpha * logN.mean())
        seed_p1 = (abs(alpha - (-0.5)) <= 3.0 * se_alpha) and (-0.60 <= alpha <= -0.40)
        if not seed_p1:
            p1_ok = False
        results["seeds"][str(seed)] = {
            "rows": rows,
            "slope": alpha,
            "intercept": intercept,
            "se_slope_theory": se_alpha,
            "z_slope": (alpha - (-0.5)) / se_alpha,
            "p1_pass": seed_p1,
        }

    # 2次精度チェック: N=400, seed=999, 50試行, dt=0.05 vs dt=0.025
    rng_dt = np.random.default_rng(999)
    x_init = rng_dt.uniform(-math.pi, math.pi, size=(50, 400))
    p_init = rng_dt.normal(0.0, 1.0, size=(50, 400))

    def run_from_init(xi, pi, dt, steps):
        x = xi.copy()
        p = pi.copy()
        e0 = energy_per_particle(x, p)
        max_de = np.zeros(x.shape[0])
        cx, sx = np.cos(x), np.sin(x)
        f = -cx.mean(axis=1, keepdims=True) * sx + sx.mean(axis=1, keepdims=True) * cx
        hist_t = [0.0]
        hist_e = [0.0]
        for k in range(1, steps + 1):
            p += 0.5 * dt * f
            x = (x + dt * p + math.pi) % (2.0 * math.pi) - math.pi
            cx, sx = np.cos(x), np.sin(x)
            f = -cx.mean(axis=1, keepdims=True) * sx + sx.mean(axis=1, keepdims=True) * cx
            p += 0.5 * dt * f
            de = np.abs(energy_per_particle(x, p) - e0)
            max_de = np.maximum(max_de, de)
            hist_t.append(k * dt)
            hist_e.append(float(np.mean(de)))
        return float(np.mean(max_de)), hist_t, hist_e

    de_coarse, t_coarse, h_coarse = run_from_init(x_init, p_init, 0.05, 20)
    de_fine, t_fine, h_fine = run_from_init(x_init, p_init, 0.025, 40)
    ratio = de_coarse / de_fine
    dt_order_ok = 3.5 <= ratio <= 4.5
    if not dt_order_ok:
        p3_ok = False

    results["dt_check"] = {
        "N": 400,
        "R": 50,
        "seed": 999,
        "mean_max_dE_dt005": de_coarse,
        "mean_max_dE_dt0025": de_fine,
        "ratio": ratio,
        "pass": dt_order_ok,
        "t_coarse": t_coarse,
        "h_coarse": h_coarse,
        "t_fine": t_fine,
        "h_fine": h_fine,
    }
    results["summary"] = {
        "p1_all_pass": p1_ok,
        "p2_all_pass": p2_ok,
        "p3_all_pass": p3_ok,
        "all_pass": p1_ok and p2_ok and p3_ok,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "numpy_version": np.__version__,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"elapsed: {results['summary']['elapsed_sec']} s, numpy {np.__version__}")
    print(f"P1={p1_ok}, P2={p2_ok}, P3={p3_ok}, dt_ratio={ratio:.3f}")
    for seed in SEEDS:
        sd = results["seeds"][str(seed)]
        print(f"  seed {seed}: slope={sd['slope']:.4f} (z={sd['z_slope']:+.2f}), P1={sd['p1_pass']}")
        for r in sd["rows"]:
            print(f"    N={r['N']:4d}: mean={r['mean_Mx']:+.5f} (z={r['z_mean']:+.2f}), "
                  f"sd={r['sd_Mx']:.5f}, sqrt(2N)*sd={math.sqrt(2*r['N'])*r['sd_Mx']:.3f}, "
                  f"mean_dE/N={r['mean_max_dE_per_N']:.2e}")
    if not results["summary"]["all_pass"]:
        print("NOTE: at least one criterion FAILED (recorded honestly).")


if __name__ == "__main__":
    main()
