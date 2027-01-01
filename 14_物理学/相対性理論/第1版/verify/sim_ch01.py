"""第1章 数値実験：大気中ミュー粒子生存率のモンテカルロ確認

【実行前に固定した仕様・合格基準・失敗条件】
- 物理定数・設定（説明用の速度 v = 0.998 c を含む）：
    c   = 299792458.0 m/s（SI定義値）
    tau = 2.1969811e-6 s （PDG 2024 ミュー粒子の静止平均寿命）
    L   = 15000.0 m      （生成高度の目安）
    v   = 0.998 * c
    gamma = 1 / sqrt(1 - (v/c)^2)
- 理論生存率（固有時寿命 T_0 ~ Exp(scale=tau), 平均 tau）：
    特殊相対論（時間の遅れあり）: p_SR  = exp(-L / (gamma * v * tau))
    負の対照（gamma = 1、遅れなし）: p_Gal = exp(-L / (v * tau))
- サンプル数とシード（独立な5シード）：
    N_per_seed = 200_000, SEEDS = [101, 202, 303, 404, 505]
    合計 N_total = 1_000_000
- 合格基準（実行前に固定。結果を見た後で変えない）：
    (C1) 各シードの地上系判定による生存率 hat_p_SR が、
         |hat_p_SR - p_SR| <= 3 * sqrt(p_SR * (1 - p_SR) / N_per_seed) を満たす。
    (C2) 5シード統合の生存率 hat_p_pool が、
         |hat_p_pool - p_SR| <= 3 * sqrt(p_SR * (1 - p_SR) / N_total) を満たす。
    (C3) 同じ固有時寿命サンプル T_0 に対し、地上系判定（v * gamma * T_0 >= L）と
         ミュー粒子系判定（v * T_0 >= L / gamma）の結果が全件一致する。
    (C4) 負の対照（gamma = 1）の5シード統合生存率が、
         |hat_p_Gal - p_Gal| <= 3 * sqrt(p_Gal * (1 - p_Gal) / N_total) を満たす
         （p_Gal ~ 1.4e-10 のため、実測は 0 件と期待される）。
- 失敗条件：
    時間の遅れ（因子 gamma）を入れ忘れる、あるいは指数分布の尺度/率を取り違えて
    scale = 1/tau としてしまう場合、C1・C2 が破れて不合格となる。
    また、浮動小数点の桁落ち以外の理由で地上系とミュー粒子系の判定が食い違えば C3 不合格。
"""
import math
import time
import numpy as np

# ===== 固定パラメータ =====
C = 299792458.0          # m/s
TAU = 2.1969811e-6       # s (PDG 2024)
L = 15000.0              # m
BETA = 0.998
V = BETA * C
GAMMA = 1.0 / math.sqrt(1.0 - BETA * BETA)

N_PER_SEED = 200_000
SEEDS = [101, 202, 303, 404, 505]
N_TOTAL = N_PER_SEED * len(SEEDS)


def main() -> None:
    t0 = time.perf_counter()
    print(f"numpy version: {np.__version__}")
    print(f"c = {C:.1f} m/s, tau = {TAU:.7e} s, L = {L:.1f} m")
    print(f"beta = {BETA}, gamma = {GAMMA:.6f}, c*tau = {C*TAU:.3f} m")
    print(f"gamma*v*tau = {GAMMA*V*TAU:.2f} m, L/gamma = {L/GAMMA:.2f} m")

    p_sr = math.exp(-L / (GAMMA * V * TAU))
    p_gal = math.exp(-L / (V * TAU))
    se_seed_sr = math.sqrt(p_sr * (1.0 - p_sr) / N_PER_SEED)
    se_pool_sr = math.sqrt(p_sr * (1.0 - p_sr) / N_TOTAL)
    se_pool_gal = math.sqrt(p_gal * (1.0 - p_gal) / N_TOTAL)

    print(f"\nTheoretical survival probabilities:")
    print(f"  p_SR  (with time dilation) = {p_sr:.8f}")
    print(f"  p_Gal (gamma = 1, control) = {p_gal:.4e}")
    print(f"  3*SE (per seed, SR)        = {3*se_seed_sr:.8f}")
    print(f"  3*SE (pooled, SR)          = {3*se_pool_sr:.8f}")
    print(f"  3*SE (pooled, Gal)         = {3*se_pool_gal:.4e}")

    print("\nPer-seed results:")
    total_sr = 0
    total_gal = 0
    mismatch_count = 0
    c1_pass = True

    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        # 固有時での寿命（平均 tau の指数分布）
        tau_samples = rng.exponential(scale=TAU, size=N_PER_SEED)

        # 地上系 S：寿命が gamma * T_0 に伸び、距離 L を飛ぶ
        surv_ground = (V * (GAMMA * tau_samples)) >= L
        # ミュー粒子系 S'：大気の厚さが L / gamma に縮み、寿命は T_0 のまま
        surv_muon = (V * tau_samples) >= (L / GAMMA)
        # 負の対照：gamma = 1
        surv_gal = (V * tau_samples) >= L

        mism = int(np.sum(surv_ground != surv_muon))
        mismatch_count += mism

        k_sr = int(np.sum(surv_ground))
        k_gal = int(np.sum(surv_gal))
        total_sr += k_sr
        total_gal += k_gal

        hat_sr = k_sr / N_PER_SEED
        diff = hat_sr - p_sr
        z = diff / se_seed_sr
        ok = abs(diff) <= 3.0 * se_seed_sr
        c1_pass = c1_pass and ok
        print(
            f"  seed={seed}: k_SR={k_sr:6d}, p_hat={hat_sr:.6f}, "
            f"diff={diff:+.6f}, z={z:+.2f}, k_Gal={k_gal}, mismatch={mism}, "
            f"C1={'PASS' if ok else 'FAIL'}"
        )

    hat_pool_sr = total_sr / N_TOTAL
    diff_pool_sr = hat_pool_sr - p_sr
    z_pool_sr = diff_pool_sr / se_pool_sr
    c2_pass = abs(diff_pool_sr) <= 3.0 * se_pool_sr

    c3_pass = (mismatch_count == 0)

    hat_pool_gal = total_gal / N_TOTAL
    diff_pool_gal = hat_pool_gal - p_gal
    c4_pass = abs(diff_pool_gal) <= 3.0 * se_pool_gal

    elapsed = time.perf_counter() - t0
    print("\nPooled results:")
    print(f"  N_total    = {N_TOTAL}")
    print(f"  total_SR   = {total_sr}, p_hat_pool = {hat_pool_sr:.8f}, "
          f"diff = {diff_pool_sr:+.8f}, z = {z_pool_sr:+.2f}, C2={'PASS' if c2_pass else 'FAIL'}")
    print(f"  mismatch   = {mismatch_count}, C3={'PASS' if c3_pass else 'FAIL'}")
    print(f"  total_Gal  = {total_gal}, p_hat_Gal  = {hat_pool_gal:.4e}, "
          f"C4={'PASS' if c4_pass else 'FAIL'}")
    print(f"  elapsed    = {elapsed:.3f} s")

    # 基準に照らした合否（失敗すれば非0で終了）
    assert c1_pass, "C1 failed"
    assert c2_pass, "C2 failed"
    assert c3_pass, "C3 failed"
    assert c4_pass, "C4 failed"
    print("\nALL CRITERIA (C1-C4) PASSED.")


if __name__ == "__main__":
    main()
