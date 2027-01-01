"""SV3 第4章の数値実験：ガンマフレイルティ下の対数率比の95%信頼区間の被覆確率。

実行の前に固定した設定と合否の基準（結果を見た後で変えない）
  モデル：2群（対照 x=0、治療 x=1）、各群 n0 = n1 = 100、全員を時刻 tau = 4 まで追跡（打ち切りなし）。
    各個体のフレイルティ Z_i ~ Ga(1/theta, 率 1/theta)（E[Z_i]=1, Var(Z_i)=theta）、独立同分布。
    Z_i を与えた発作回数 N_i ~ Po(Z_i * lambda_{x_i} * tau)、ここで lambda_0 = 0.5, lambda_1 = 1.0。
    よって群ごとの期待発作数は mu_0 = 2.0, mu_1 = 4.0、真の対数率比は beta_0 = log(2)。
    推定量：beta_hat = log(Nbar_1 / Nbar_0)（Nbar_a == 0 の反復は除き、除いた数を報告する。
      被覆確率は、推定できた反復の中での割合）。
    モデルベース分散（ポアソン仮定）：Vhat_mod = 1/(n0 * Nbar_0) + 1/(n1 * Nbar_1)。
    ロバスト分散（サンドイッチ、個人をまとまりとする）：
      Vhat_rob = s0^2/(n0 * Nbar_0^2) + s1^2/(n1 * Nbar_1^2)（s_a^2 は群 a の不偏標本分散）。
    95% Wald 区間：beta_hat ± z_{0.025} * sqrt(Vhat), z_{0.025} = 1.959964...

  分散比の理論値（第4章の閉じた式）：
    w_a = (p_a * mu_a)^{-1} / ((p_0 * mu_0)^{-1} + (p_1 * mu_1)^{-1})。
    p_0 = p_1 = 0.5, mu_0 = 2, mu_1 = 4 => w_0 = 2/3, w_1 = 1/3。
    r(theta) = w_0 * (1 + theta * mu_0) + w_1 * (1 + theta * mu_1) = 1 + (8/3) * theta。
    theta = 0.00 : r = 1.000000, 理論被覆（モデル） = 2*Phi(z/sqrt(1)) - 1 = 0.950000
    theta = 0.25 : r = 1.666667, 理論被覆（モデル） = 2*Phi(z/sqrt(5/3)) - 1 = 0.871090
    theta = 1.00 : r = 3.666667, 理論被覆（モデル） = 2*Phi(z/sqrt(11/3)) - 1 = 0.693954
    ロバスト分散の理論被覆確率は3段階とも 0.950000。

  シードと反復数：
    独立な3つの親シード（SeedSequence(20261231).spawn(3) からではなく、明示的に独立な3個）：
      SEEDS = [20260401, 20260402, 20260403]
    各シード・各 theta で R = 5000 回反復（1条件合計 15000 回）。
    （名目被覆 0.95 の MCSE ≈ sqrt(0.95*0.05/5000) ≈ 0.00308、3シード合計 15000 回で ≈ 0.00178。）

  合格の基準（1つでも外れたら終了コード 1）：
    主検査は 3段階 × 2手法 = 6 個の全体被覆確率（各 15000 回）。
    両側 0.005/6 の正規分位点 z_bonf = 3.3414...（安全のため厳密に scipy.stats.norm.isf(0.005/12) を使用）。
    C1（ずれ）：6個すべてで |推定被覆 - 理論被覆| <= z_bonf * MCSE。
      注：理論値は漸近近似であり、n=100 での有限標本誤差を含まない。
    C2（分解能）：6個すべてで MCSE <= 0.005（< 0.01 × 0.95）。
    C3（単調性）：モデルベース分散の被覆確率が theta=0 > theta=0.25 > theta=1.0 の順。
    C4（3シードそれぞれの再現性）：3シード × 6条件 = 18個で、それぞれのシードでも
      |シード別被覆 - 理論被覆| <= z * MCSE_seed、z = norm.isf(0.005/36) = 3.635...（両側 0.005/18）。

  失敗条件（大標本近似が破れる設定）：
    小標本 n0 = n1 = 10, theta = 1.0, R = 10000（シード 20260499）。
    個体数が少ないため、ロバスト分散の95% Wald 区間が過小被覆（0.95 より 3 MCSE 以上低い）になることを確認する。

原稿の表（tab:04-sim）と本文との対応
  表の分散比・理論被覆は theory_cov_mod の値、モデルベース・ロバストの列は POOLED 行の mod・rob と MCSE、
  本文の「差/MCSE」は POOLED 行の diff、シード別の値は seed 行、小標本の値は Failure condition の行。
"""
import platform
import sys

import numpy as np
import scipy
from scipy.stats import norm

Z95 = float(norm.ppf(0.975))
THETAS = [0.0, 0.25, 1.0]
SEEDS = [20260401, 20260402, 20260403]
N0, N1 = 100, 100
LAM0, LAM1 = 0.5, 1.0
TAU = 4.0
MU0, MU1 = LAM0 * TAU, LAM1 * TAU
BETA0 = float(np.log(LAM1 / LAM0))
R_PER_SEED = 5000


def theory_cov_mod(theta: float) -> float:
    p0 = N0 / (N0 + N1)
    p1 = N1 / (N0 + N1)
    a0 = 1.0 / (p0 * MU0)
    a1 = 1.0 / (p1 * MU1)
    w0, w1 = a0 / (a0 + a1), a1 / (a0 + a1)
    ratio = w0 * (1.0 + theta * MU0) + w1 * (1.0 + theta * MU1)
    return float(2.0 * norm.cdf(Z95 / np.sqrt(ratio)) - 1.0), float(ratio)


def simulate_batch(theta: float, n0: int, n1: int, R: int, seed: int):
    rng = np.random.default_rng(seed)
    if theta == 0.0:
        y0 = rng.poisson(MU0, size=(R, n0))
        y1 = rng.poisson(MU1, size=(R, n1))
    else:
        shape = 1.0 / theta
        scale = theta
        z0 = rng.gamma(shape, scale, size=(R, n0))
        z1 = rng.gamma(shape, scale, size=(R, n1))
        y0 = rng.poisson(z0 * MU0)
        y1 = rng.poisson(z1 * MU1)

    m0 = y0.mean(axis=1)
    m1 = y1.mean(axis=1)
    zero_cnt = int(np.sum((m0 == 0) | (m1 == 0)))
    ok = (m0 > 0) & (m1 > 0)
    m0, m1 = m0[ok], m1[ok]
    v0 = y0[ok].var(axis=1, ddof=1)
    v1 = y1[ok].var(axis=1, ddof=1)

    bhat = np.log(m1 / m0)
    se_mod = np.sqrt(1.0 / (n0 * m0) + 1.0 / (n1 * m1))
    se_rob = np.sqrt(v0 / (n0 * m0 * m0) + v1 / (n1 * m1 * m1))

    cov_mod = (np.abs(bhat - BETA0) <= Z95 * se_mod)
    cov_rob = (np.abs(bhat - BETA0) <= Z95 * se_rob)
    return cov_mod, cov_rob, zero_cnt, len(bhat), bhat, se_mod, se_rob


def main() -> int:
    print(f"Python {sys.version.split()[0]}, NumPy {np.__version__}, SciPy {scipy.__version__}, {platform.platform()}")
    print(f"n0={N0}, n1={N1}, lam0={LAM0}, lam1={LAM1}, tau={TAU}, mu0={MU0}, mu1={MU1}, beta0={BETA0:.6f}")
    print(f"SEEDS={SEEDS}, R_per_seed={R_PER_SEED}, Z95={Z95:.6f}")

    z_bonf_6 = float(norm.isf(0.005 / 12.0))
    z_bonf_18 = float(norm.isf(0.005 / 36.0))
    print(f"z_bonf (k=6)={z_bonf_6:.4f}, z_bonf (k=18)={z_bonf_18:.4f}\n")

    all_ok = True
    pooled_mod_cov = {}

    for theta in THETAS:
        th_mod, ratio = theory_cov_mod(theta)
        th_rob = 0.95
        mod_list, rob_list = [], []
        zeros_tot = 0
        print(f"=== theta = {theta:.2f} (ratio = {ratio:.6f}, theory mod = {th_mod:.6f}, theory rob = {th_rob:.6f}) ===")
        for sd in SEEDS:
            cmod, crob, zc, R_ok, bhat, se_m, se_r = simulate_batch(theta, N0, N1, R_PER_SEED, sd)
            zeros_tot += zc
            pm, pr = float(cmod.mean()), float(crob.mean())
            sm = float(np.sqrt(pm * (1 - pm) / R_ok))
            sr = float(np.sqrt(pr * (1 - pr) / R_ok))
            ok_m = abs(pm - th_mod) <= z_bonf_18 * sm
            ok_r = abs(pr - th_rob) <= z_bonf_18 * sr
            all_ok = all_ok and ok_m and ok_r
            print(f"  seed {sd} (ok={R_ok}, zero={zc}): mod={pm:.4f} (MCSE={sm:.4f}, ok={ok_m}), rob={pr:.4f} (MCSE={sr:.4f}, ok={ok_r})")
            mod_list.append(cmod)
            rob_list.append(crob)

        cm = np.concatenate(mod_list)
        cr = np.concatenate(rob_list)
        pm, pr = float(cm.mean()), float(cr.mean())
        sm = float(np.sqrt(pm * (1 - pm) / len(cm)))
        sr = float(np.sqrt(pr * (1 - pr) / len(cr)))
        ok_m = (abs(pm - th_mod) <= z_bonf_6 * sm) and (sm <= 0.005)
        ok_r = (abs(pr - th_rob) <= z_bonf_6 * sr) and (sr <= 0.005)
        all_ok = all_ok and ok_m and ok_r
        pooled_mod_cov[theta] = pm
        print(f"  POOLED (R={len(cm)}, zero={zeros_tot}): "
              f"mod={pm:.4f} ± {sm:.4f} (diff={(pm-th_mod)/sm:+.2f} SE, ok={ok_m}), "
              f"rob={pr:.4f} ± {sr:.4f} (diff={(pr-th_rob)/sr:+.2f} SE, ok={ok_r})\n")

    mono_ok = pooled_mod_cov[0.0] > pooled_mod_cov[0.25] > pooled_mod_cov[1.0]
    print(f"C3 monotonicity: {mono_ok} ({pooled_mod_cov})")
    all_ok = all_ok and mono_ok

    # Failure condition: small sample n0 = n1 = 10, theta = 1.0
    cmod_s, crob_s, zc_s, R_ok_s, _, _, _ = simulate_batch(1.0, 10, 10, 10000, 20260499)
    pm_s, pr_s = float(cmod_s.mean()), float(crob_s.mean())
    sm_s = float(np.sqrt(pm_s * (1 - pm_s) / R_ok_s))
    sr_s = float(np.sqrt(pr_s * (1 - pr_s) / R_ok_s))
    fail_cond = pr_s < 0.95 - 3.0 * sr_s
    print(f"\nFailure condition (n0=n1=10, theta=1.0, seed=20260499, R_ok={R_ok_s}, zero={zc_s}):")
    print(f"  mod={pm_s:.4f} ± {sm_s:.4f}, rob={pr_s:.4f} ± {sr_s:.4f}, rob < 0.95 - 3 SE: {fail_cond}")
    all_ok = all_ok and fail_cond

    print(f"\nOVERALL: {'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
