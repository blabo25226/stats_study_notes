"""SV3 第7章（Joint Model I）の数値実験と図の生成。

【実行前に固定する設定・基準・失敗条件】
目的: 共有変量効果 Joint Model から生成した縦断測定＋生存時間データで、
  (i)   観測値をそのまま時間依存共変量に入れたコックスモデル（LOCF: 直前値の持ち越し）
  (ii)  二段階法（線形混合モデルで b_i を予測し、hat m_i(t) をコックスに入れる）
  (iii) Joint Model の最尤推定（ガウス・エルミート求積 Q=15、定数基準ハザード）
  の3法について、関連係数 alpha の推定値の平均とモンテカルロ標準誤差（MCSE）を比べる。

データ生成モデル:
  縦断: y_i(t_ij) = beta0 + beta1 * t_ij + b_i + eps_ij
        beta0 = 0.0, beta1 = 0.3, b_i ~ N(0, sigma_b^2) (sigma_b = 1.0),
        eps_ij ~ N(0, sigma^2) (sigma = 0.8)  => 時刻0の信頼度 rho = 1/(1+0.64) = 0.6098
  来院時刻: t_j in {0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0}
        観測するのは t_ij < T_tilde_i のみ（t_0=0 は常に観測）
  生存: lambda_i(t | b_i) = lambda_0 * exp(alpha * (beta0 + beta1 * t + b_i))
        lambda_0 = 0.15, 真の alpha = 0.8（対照実験では alpha = 0.0）
  打ち切り: C_i ~ U(2.0, 4.5)（(T_i, b_i, eps_i) と独立なランダム打ち切り）
  症例数: n = 250 / 反復
  反復数: R = 60 / シード × 独立なシード3個 = 計 180 反復
  シード: [20270701, 20270702, 20270703]（対照 alpha=0 用シード: 20270799, R=60）

合否基準（結果を見る前に固定。正式な判定は2項目）:
  (P1) Joint Model (iii) の統合平均（180反復）と真値 alpha=0.8 の差の絶対値が
       3 * MCSE 以下である。
  (P2) 素朴な時間依存コックス (i) の統合平均が、真値 alpha=0.8 から 0 の向きに
       3 * MCSE を超えて外れる（mean_naive < 0.8 - 3 * MCSE_naive かつ mean_naive > 0）。
  (予想・合否外) 二段階法 (ii) は、誤差と生存選択を無視するため真値 0.8 から偏る
       と予想する（向きは結果でそのまま報告し、合否の判定には使わない）。

失敗条件（負の対照と収束性）:
  (F1) alpha = 0.0 の対照実験（n=250, R=60, seed=20270799）で Joint Model の平均が
       0 から 3 * MCSE を超えて外れたら実装の誤りとみなす。
  (F2) 収束した反復の割合が 98% 未満なら失敗とする。

出力:
  - verify/sim_ch07_results.json
  - figs/ch07_intro.pdf（冒頭の説明図：人工の4人の軌跡と測定点）
  - figs/ch07_sim.pdf（数値実験の結果図）
"""
import json
import math
import pathlib
import platform
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from numpy.polynomial.hermite import hermgauss
from scipy import optimize

# ---------- 固定設定 ----------
SEEDS = [20270701, 20270702, 20270703]
NULL_SEED = 20270799
R_PER_SEED = 60
N_SUBJ = 250
BETA0_TRUE = 0.0
BETA1_TRUE = 0.3
SIGMA_B_TRUE = 1.0
SIGMA_E_TRUE = 0.8
LAM0_TRUE = 0.15
ALPHA_TRUE = 0.8
VISITS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
C_LOW, C_HIGH = 2.0, 4.5
GH_Q = 15
GH_U, GH_W = hermgauss(GH_Q)
GH_LOG_W = np.log(GH_W) - 0.5 * math.log(math.pi)

WORK = pathlib.Path(__file__).resolve().parent.parent
FIGS = WORK / "figs"
FIGS.mkdir(exist_ok=True)
OUT_JSON = pathlib.Path(__file__).resolve().parent / "sim_ch07_results.json"

# 日本語フォント（Windows で使えるものを選ぶ）
for fname in ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"]:
    try:
        plt.rcParams["font.family"] = fname
        break
    except Exception:
        pass
plt.rcParams["axes.unicode_minus"] = False


def simulate_dataset(rng, n, alpha_true):
    b = rng.normal(0.0, SIGMA_B_TRUE, size=n)
    E_exp = rng.exponential(1.0, size=n)
    ab1 = alpha_true * BETA1_TRUE
    if abs(ab1) < 1e-12:
        rate = LAM0_TRUE * np.exp(alpha_true * (BETA0_TRUE + b))
        T_true = E_exp / rate
    else:
        inner = 1.0 + (ab1 * E_exp) / (LAM0_TRUE * np.exp(alpha_true * (BETA0_TRUE + b)))
        # ab1 < 0 のとき inner <= 0 になりうるが、ここでは alpha >= 0, beta1 = 0.3 > 0 なので常に正
        T_true = np.log(inner) / ab1
    C = rng.uniform(C_LOW, C_HIGH, size=n)
    T_obs = np.minimum(T_true, C)
    delta = (T_true <= C).astype(int)

    # 観測された測定値: t_j < T_obs_i
    eps = rng.normal(0.0, SIGMA_E_TRUE, size=(n, len(VISITS)))
    m_mat = BETA0_TRUE + BETA1_TRUE * VISITS[None, :] + b[:, None]
    y_mat = m_mat + eps
    mask = VISITS[None, :] < T_obs[:, None]
    # 念のため t=0 は常に観測
    mask[:, 0] = True
    return T_obs, delta, y_mat, mask


def fit_cox_1d_at_events(T_obs, delta, z_func):
    """1変数コックス部分尤度（タイなし）をニュートン・ラフソンで最大化。
    z_func(ev_idx_array, t_ev) はイベント時刻 t_ev での全 n 人の共変量ベクトル（形状 (n,)）を返す
    か、行列 Z_ev (n_ev, n) を直接渡す。
    """
    ev_idx = np.where(delta == 1)[0]
    t_ev = T_obs[ev_idx]
    # Z_ev[k, i] = event k の時刻における個体 i の共変量
    Z_ev = z_func(t_ev)
    risk = T_obs[None, :] >= t_ev[:, None]  # (n_ev, n)
    z_event = Z_ev[np.arange(len(ev_idx)), ev_idx]

    a = 0.0
    for _ in range(30):
        eta = a * Z_ev
        # オーバーフロー回避
        eta_max = np.max(np.where(risk, eta, -1e9), axis=1, keepdims=True)
        w = np.where(risk, np.exp(np.clip(eta - eta_max, -500, 50)), 0.0)
        s0 = np.sum(w, axis=1)
        s1 = np.sum(w * Z_ev, axis=1)
        s2 = np.sum(w * Z_ev * Z_ev, axis=1)
        e1 = s1 / s0
        v = s2 / s0 - e1 * e1
        score = float(np.sum(z_event - e1))
        info = float(np.sum(v))
        if info <= 1e-12:
            return np.nan, False
        step = score / info
        if abs(step) > 2.0:
            step = math.copysign(2.0, step)
        a += step
        if abs(step) < 1e-8 and abs(score) < 1e-6:
            return float(a), True
    return float(a), False


def fit_naive_locf(T_obs, delta, y_mat, mask):
    """(i) 直前の観測値を持ち越した時間依存コックス（LOCF）。"""
    def z_func(t_ev):
        # イベント時刻 t_ev に対して t_j < t_ev を満たす最大の来院番号 j
        # (直前の観測値。同時刻の測定がもしあれば < で厳密に過去を使う)
        idx = np.searchsorted(VISITS, t_ev, side="left") - 1
        idx = np.clip(idx, 0, len(VISITS) - 1)
        return y_mat[:, idx].T  # (n_ev, n)
    return fit_cox_1d_at_events(T_obs, delta, z_func)


def fit_lmm_ri(y_mat, mask):
    """ランダム切片 + 固定傾きの線形混合モデルを厳密な最尤法で当てはめる。"""
    n = y_mat.shape[0]
    ni = np.sum(mask, axis=1).astype(float)
    t_mat = np.broadcast_to(VISITS[None, :], y_mat.shape)
    sum_y = np.sum(np.where(mask, y_mat, 0.0), axis=1)
    sum_t = np.sum(np.where(mask, t_mat, 0.0), axis=1)
    sum_yy = np.sum(np.where(mask, y_mat * y_mat, 0.0), axis=1)
    sum_yt = np.sum(np.where(mask, y_mat * t_mat, 0.0), axis=1)
    sum_tt = np.sum(np.where(mask, t_mat * t_mat, 0.0), axis=1)

    def nll_and_grad(theta):
        b0, b1, log_sb, log_se = theta
        sb2 = math.exp(2.0 * log_sb)
        se2 = math.exp(2.0 * log_se)
        denom = se2 + ni * sb2
        sum_r = sum_y - ni * b0 - b1 * sum_t
        sum_rr = (sum_yy - 2 * b0 * sum_y - 2 * b1 * sum_yt
                  + ni * b0 * b0 + 2 * b0 * b1 * sum_t + b1 * b1 * sum_tt)
        logdet = (ni - 1.0) * math.log(se2) + np.log(denom)
        quad = sum_rr / se2 - (sb2 / (se2 * denom)) * (sum_r * sum_r)
        val = 0.5 * float(np.sum(logdet + quad))

        # Exact gradient via V_i^{-1} r_i = (r_i - (sb2/denom) sum_r 1) / se2
        c = sb2 / denom
        one_Vinv_r = sum_r / denom
        r_Vinv_r_b0 = -float(np.sum(one_Vinv_r))
        # t^T V_i^{-1} r_i = (t^T r - c * sum_t * sum_r) / se2
        sum_tr = sum_yt - b0 * sum_t - b1 * sum_tt
        t_Vinv_r = (sum_tr - c * sum_t * sum_r) / se2
        r_Vinv_r_b1 = -float(np.sum(t_Vinv_r))
        # d/d(sb2) (0.5*(log|V| + r^T V^{-1} r)) = 0.5*(n_i/denom - (sum_r/denom)^2)
        g_sb2 = 0.5 * float(np.sum(ni / denom - one_Vinv_r * one_Vinv_r))
        g_log_sb = 2.0 * sb2 * g_sb2
        # d/d(se2) = 0.5*sum( (n_i-1)/se2 + 1/denom - ||V^{-1} r||^2 )
        # ||V^{-1} r||^2 = (sum_rr - 2*c*sum_r^2 + n_i*c^2*sum_r^2)/se2^2
        vinv_r_sq = (sum_rr - (2.0 * c - ni * c * c) * sum_r * sum_r) / (se2 * se2)
        g_se2 = 0.5 * float(np.sum((ni - 1.0) / se2 + 1.0 / denom - vinv_r_sq))
        g_log_se = 2.0 * se2 * g_se2
        return val, np.array([r_Vinv_r_b0, r_Vinv_r_b1, g_log_sb, g_log_se])

    init = np.array([0.0, 0.0, 0.0, 0.0])
    res = optimize.minimize(nll_and_grad, init, jac=True, method="BFGS", options={"gtol": 1e-5})
    b0, b1, log_sb, log_se = res.x
    sb2 = math.exp(2.0 * log_sb)
    se2 = math.exp(2.0 * log_se)
    sum_r = sum_y - ni * b0 - b1 * sum_t
    b_hat = (sb2 / (se2 + ni * sb2)) * sum_r
    return res.x, b_hat, bool(res.success)


def fit_twostage(T_obs, delta, y_mat, mask):
    """(ii) 二段階法: LMM で b_hat を予測し、hat m_i(t) = b0 + b1*t + b_hat_i をコックスに入れる。"""
    theta_lmm, b_hat, ok_lmm = fit_lmm_ri(y_mat, mask)
    b0, b1 = theta_lmm[0], theta_lmm[1]

    def z_func(t_ev):
        return (b0 + b_hat)[None, :] + b1 * t_ev[:, None]

    alpha_hat, ok_cox = fit_cox_1d_at_events(T_obs, delta, z_func)
    return alpha_hat, theta_lmm, bool(ok_lmm and ok_cox)


def fit_joint_model(T_obs, delta, y_mat, mask, init_theta):
    """(iii) 共有変量効果 Joint Model の最尤推定（ガウス・エルミート求積 Q=15、定数基準ハザード）。"""
    ni = np.sum(mask, axis=1).astype(float)
    t_mat = np.broadcast_to(VISITS[None, :], y_mat.shape)
    sum_y = np.sum(np.where(mask, y_mat, 0.0), axis=1)
    sum_t = np.sum(np.where(mask, t_mat, 0.0), axis=1)
    sum_yy = np.sum(np.where(mask, y_mat * y_mat, 0.0), axis=1)
    sum_yt = np.sum(np.where(mask, y_mat * t_mat, 0.0), axis=1)
    sum_tt = np.sum(np.where(mask, t_mat * t_mat, 0.0), axis=1)
    const_y = -0.5 * ni * math.log(2.0 * math.pi)
    delta_f = delta.astype(float)

    def nll(theta):
        b0, b1, log_sb, log_se, log_lam0, alpha = theta
        sb = math.exp(np.clip(log_sb, -8.0, 5.0))
        se = math.exp(np.clip(log_se, -8.0, 5.0))
        se2 = se * se
        lam0 = math.exp(np.clip(log_lam0, -15.0, 5.0))
        alpha_c = float(np.clip(alpha, -10.0, 10.0))

        # b_nodes: (Q,)
        b_nodes = (math.sqrt(2.0) * sb) * GH_U
        # 縦断対数密度 (n, Q)
        r_sum = (sum_y - ni * b0 - b1 * sum_t)[:, None] - ni[:, None] * b_nodes[None, :]
        rr_sum_0 = (sum_yy - 2 * b0 * sum_y - 2 * b1 * sum_yt
                    + ni * b0 * b0 + 2 * b0 * b1 * sum_t + b1 * b1 * sum_tt)[:, None]
        sum_r0 = (sum_y - ni * b0 - b1 * sum_t)[:, None]
        ss = rr_sum_0 - 2.0 * b_nodes[None, :] * sum_r0 + ni[:, None] * (b_nodes[None, :] ** 2)
        lp_y = const_y[:, None] - ni[:, None] * log_se - 0.5 * ss / se2

        # 生存対数尤度 (n, Q)
        m_0 = (b0 + b_nodes)[None, :]  # (1, Q)
        m_T = m_0 + b1 * T_obs[:, None]  # (n, Q)
        ab1 = alpha_c * b1
        if abs(ab1) < 1e-8:
            # テイラー展開: (e^{x} - 1)/x ≈ 1 + x/2 + x^2/6
            x = ab1 * T_obs[:, None]
            factor = T_obs[:, None] * (1.0 + 0.5 * x + x * x / 6.0)
            H = lam0 * np.exp(np.clip(alpha_c * m_0, -40.0, 40.0)) * factor
        else:
            exp_t = np.exp(np.clip(alpha_c * m_T, -40.0, 40.0))
            exp_0 = np.exp(np.clip(alpha_c * m_0, -40.0, 40.0))
            H = (lam0 / ab1) * (exp_t - exp_0)
        lp_s = delta_f[:, None] * (log_lam0 + alpha_c * m_T) - H

        # log-sum-exp over Q nodes
        log_terms = GH_LOG_W[None, :] + lp_y + lp_s
        m_max = np.max(log_terms, axis=1, keepdims=True)
        log_L = m_max[:, 0] + np.log(np.sum(np.exp(log_terms - m_max), axis=1))
        val = -float(np.sum(log_L))
        if not np.isfinite(val):
            return 1e12
        return val

    res = optimize.minimize(
        nll, init_theta, method="BFGS",
        options={"gtol": 1e-4, "maxiter": 200},
    )
    return res.x, bool(res.success)


def make_intro_figure():
    """冒頭の説明図: 人工の4人の真の軌跡、測定点、死亡・打ち切り時刻。"""
    rng = np.random.default_rng(1001)
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    t_grid = np.linspace(0, 4.0, 200)
    # 説明用の人工の4人: (label, b_i, T_tilde, delta, color)
    subjects = [
        ("患者A（死亡）",  1.35, 1.35, 1, "#B22222"),
        ("患者B（死亡）",  0.65, 2.25, 1, "#D96B27"),
        ("患者C（打ち切り）", -0.25, 3.10, 0, "#2E6B30"),
        ("患者D（打ち切り）", -1.05, 3.85, 0, "#1F4E79"),
    ]
    b0, b1, se = 0.0, 0.35, 0.45
    visits = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5])
    for idx, (lab, bi, t_end, d, col) in enumerate(subjects):
        tt = t_grid[t_grid <= t_end]
        mt = b0 + b1 * tt + bi
        ax.plot(tt, mt, color=col, lw=1.8, alpha=0.9, label=lab)
        # 測定点
        tv = visits[visits < t_end]
        yv = b0 + b1 * tv + bi + rng.normal(0.0, se, size=len(tv))
        ax.scatter(tv, yv, color=col, s=28, zorder=4, alpha=0.85)
        for tvi, yvi, mvi in zip(tv, yv, b0 + b1 * tv + bi):
            ax.plot([tvi, tvi], [mvi, yvi], color=col, lw=0.8, ls=":", alpha=0.7)
        # 終点マーカー
        m_end = b0 + b1 * t_end + bi
        if d == 1:
            ax.scatter([t_end], [m_end], color=col, marker="x", s=70, lw=2.2, zorder=5)
        else:
            ax.scatter([t_end], [m_end], color=col, marker="o", s=55, facecolors="white", lw=1.8, zorder=5)
        # 患者Aの死亡後の真の軌跡を薄い破線で（観測されない）
        if idx == 0:
            t_after = t_grid[t_grid >= t_end]
            ax.plot(t_after, b0 + b1 * t_after + bi, color=col, lw=1.0, ls="--", alpha=0.35)
            ax.text(t_end + 0.12, b0 + b1 * t_end + bi + 0.28, "死亡後は測定なし", fontsize=8, color=col)

    ax.annotate("測定誤差 $\\varepsilon_{ij}$", xy=(0.5, b0 + b1 * 0.5 + 1.35 + 0.3),
                xytext=(0.15, 2.55), fontsize=8, color="#444444",
                arrowprops=dict(arrowstyle="->", color="#666666", lw=0.8))
    ax.annotate("測定と測定の間は\n値が分からない", xy=(1.75, b0 + b1 * 1.75 - 0.25),
                xytext=(1.75, -1.55), fontsize=8, color="#444444", ha="center",
                arrowprops=dict(arrowstyle="->", color="#666666", lw=0.8))
    ax.set_xlabel("追跡時間 $t$（年）")
    ax.set_ylabel("血液マーカー値 $y_i(t),\\ m_i(t)$")
    ax.set_xlim(-0.15, 4.15)
    ax.set_ylim(-1.85, 2.95)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=8, frameon=True, facecolor="white", framealpha=0.9)
    # 注記: ×死亡、○打ち切り
    ax.text(0.02, 0.96, "実線：真の軌跡 $m_i(t)$　点：測定値 $y_i(t_{ij})$　×：死亡　○：打ち切り（説明用の人工値）",
            transform=ax.transAxes, fontsize=7.5, va="top", color="#333333")
    fig.tight_layout()
    fig.savefig(FIGS / "ch07_intro.pdf")
    plt.close(fig)


def make_sim_figure(summary):
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    labels = ["(i) 時間依存コックス\n（直前値の持ち越し）",
              "(ii) 二段階法\n（LMM予測値を代入）",
              "(iii) Joint Model\n（最尤推定）"]
    x_pos = np.arange(3)
    colors = ["#B22222", "#B35C00", "#1F4E79"]
    offsets = [-0.18, 0.0, 0.18]
    for s_idx, seed_res in enumerate(summary["per_seed"]):
        for m_idx, key in enumerate(["naive", "twostage", "jm"]):
            mu = seed_res[key]["mean"]
            se = seed_res[key]["mcse"]
            ax.errorbar(
                x_pos[m_idx] + offsets[s_idx], mu, yerr=se,
                fmt="o", color=colors[m_idx], alpha=0.55, markersize=4.5,
                capsize=2.5, lw=1.0,
            )
    # 統合値
    for m_idx, key in enumerate(["naive", "twostage", "jm"]):
        mu = summary["pooled"][key]["mean"]
        se = summary["pooled"][key]["mcse"]
        ax.errorbar(
            x_pos[m_idx], mu, yerr=3.0 * se,
            fmt="s", color=colors[m_idx], markersize=7,
            capsize=5, lw=2.0, zorder=5,
            label="統合平均 ± 3×MCSE" if m_idx == 2 else None,
        )
        ax.text(x_pos[m_idx], mu + 3.0 * se + 0.025, f"{mu:.3f}\n(±{se:.3f})",
                ha="center", va="bottom", fontsize=7.8, color=colors[m_idx])

    ax.axhline(ALPHA_TRUE, color="#2E6B30", lw=1.6, ls="--", label=f"真の値 $\\alpha = {ALPHA_TRUE:.1f}$")
    ax.axhline(0.0, color="#777777", lw=0.8, ls=":")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("関連係数 $\\hat{\\alpha}$ の推定値")
    ax.set_ylim(0.25, 1.05)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right", fontsize=8, frameon=True)
    ax.set_title("小丸：3シード別の平均±MCSE　四角：全180反復の統合平均±3×MCSE", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGS / "ch07_sim.pdf")
    plt.close(fig)


def run_block(seed, R, alpha_true):
    rng_root = np.random.SeedSequence(seed)
    children = rng_root.spawn(R)
    res_naive, res_2s, res_jm = [], [], []
    jm_other = []
    ev_rates, visit_counts = [], []
    conv = {"naive": 0, "twostage": 0, "jm": 0}
    for r in range(R):
        rng = np.random.default_rng(children[r])
        T_obs, delta, y_mat, mask = simulate_dataset(rng, N_SUBJ, alpha_true)
        ev_rates.append(float(np.mean(delta)))
        visit_counts.append(float(np.mean(np.sum(mask, axis=1))))

        a_n, ok_n = fit_naive_locf(T_obs, delta, y_mat, mask)
        if ok_n and np.isfinite(a_n):
            conv["naive"] += 1
            res_naive.append(a_n)

        a_2s, th_lmm, ok_2s = fit_twostage(T_obs, delta, y_mat, mask)
        if ok_2s and np.isfinite(a_2s):
            conv["twostage"] += 1
            res_2s.append(a_2s)

        # Joint Model 初期値: LMM 推定値 + 粗い log(lam0) + 二段階 alpha
        ev_rate = max(float(np.sum(delta)) / max(float(np.sum(T_obs)), 1e-6), 1e-3)
        init_jm = np.array([
            th_lmm[0], th_lmm[1], th_lmm[2], th_lmm[3],
            math.log(ev_rate), a_2s if np.isfinite(a_2s) else 0.0,
        ])
        th_jm, ok_jm = fit_joint_model(T_obs, delta, y_mat, mask, init_jm)
        if ok_jm and np.all(np.isfinite(th_jm)):
            conv["jm"] += 1
            res_jm.append(float(th_jm[5]))
            jm_other.append([float(x) for x in th_jm[:5]])

    def stats_dict(arr):
        a = np.asarray(arr, dtype=float)
        return {
            "n_ok": int(len(a)),
            "mean": float(np.mean(a)),
            "sd": float(np.std(a, ddof=1)),
            "mcse": float(np.std(a, ddof=1) / math.sqrt(len(a))),
        }

    return {
        "seed": int(seed),
        "R": int(R),
        "event_rate": float(np.mean(ev_rates)),
        "mean_visits": float(np.mean(visit_counts)),
        "conv": conv,
        "naive": stats_dict(res_naive),
        "twostage": stats_dict(res_2s),
        "jm": stats_dict(res_jm),
        "raw": {"naive": res_naive, "twostage": res_2s, "jm": res_jm, "jm_other": jm_other},
    }


def main():
    t0 = time.time()
    print(f"Env: Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}")
    make_intro_figure()

    per_seed = []
    all_raw = {"naive": [], "twostage": [], "jm": [], "jm_other": []}
    for s in SEEDS:
        blk = run_block(s, R_PER_SEED, ALPHA_TRUE)
        print(f"Seed {s}: ev={blk['event_rate']:.3f}, visits={blk['mean_visits']:.2f}, "
              f"conv={blk['conv']}, "
              f"naive={blk['naive']['mean']:.4f}({blk['naive']['mcse']:.4f}), "
              f"2s={blk['twostage']['mean']:.4f}({blk['twostage']['mcse']:.4f}), "
              f"jm={blk['jm']['mean']:.4f}({blk['jm']['mcse']:.4f})")
        for k in all_raw:
            all_raw[k].extend(blk["raw"][k])
        per_seed.append({k: v for k, v in blk.items() if k != "raw"})

    def pool(arr):
        a = np.asarray(arr, dtype=float)
        return {
            "n_ok": int(len(a)),
            "mean": float(np.mean(a)),
            "sd": float(np.std(a, ddof=1)),
            "mcse": float(np.std(a, ddof=1) / math.sqrt(len(a))),
            "bias": float(np.mean(a) - ALPHA_TRUE),
            "z_bias": float((np.mean(a) - ALPHA_TRUE) / (np.std(a, ddof=1) / math.sqrt(len(a)))),
        }

    pooled = {k: pool(all_raw[k]) for k in ["naive", "twostage", "jm"]}
    oth = np.asarray(all_raw["jm_other"], dtype=float)
    jm_params = {
        "beta0": float(np.mean(oth[:, 0])),
        "beta1": float(np.mean(oth[:, 1])),
        "sigma_b": float(np.mean(np.exp(oth[:, 2]))),
        "sigma_e": float(np.mean(np.exp(oth[:, 3]))),
        "lam0": float(np.mean(np.exp(oth[:, 4]))),
    }

    # 負の対照: alpha = 0
    null_blk = run_block(NULL_SEED, R_PER_SEED, 0.0)
    null_summary = {k: v for k, v in null_blk.items() if k != "raw"}
    null_z = null_summary["jm"]["mean"] / null_summary["jm"]["mcse"]
    print(f"Null (alpha=0, seed={NULL_SEED}): ev={null_summary['event_rate']:.3f}, "
          f"conv={null_summary['conv']}, jm={null_summary['jm']['mean']:.4f}({null_summary['jm']['mcse']:.4f}), z={null_z:.2f}")

    # 合否判定
    p1_pass = abs(pooled["jm"]["z_bias"]) <= 3.0
    p2_pass = (pooled["naive"]["z_bias"] < -3.0) and (pooled["naive"]["mean"] > 0.0)
    f1_pass = abs(null_z) <= 3.0
    f2_pass = all(pooled[k]["n_ok"] >= 0.98 * len(SEEDS) * R_PER_SEED for k in ["naive", "twostage", "jm"])

    summary = {
        "env": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "config": {
            "seeds": SEEDS, "null_seed": NULL_SEED, "R_per_seed": R_PER_SEED, "n": N_SUBJ,
            "beta0": BETA0_TRUE, "beta1": BETA1_TRUE, "sigma_b": SIGMA_B_TRUE, "sigma_e": SIGMA_E_TRUE,
            "lam0": LAM0_TRUE, "alpha": ALPHA_TRUE, "visits": VISITS.tolist(),
            "c_range": [C_LOW, C_HIGH], "gh_q": GH_Q,
        },
        "per_seed": per_seed,
        "pooled": pooled,
        "jm_other_means": jm_params,
        "null_control": null_summary,
        "null_z": float(null_z),
        "checks": {"P1_jm_unbiased": bool(p1_pass), "P2_naive_attenuated": bool(p2_pass),
                   "F1_null_control": bool(f1_pass), "F2_convergence": bool(f2_pass)},
        "elapsed_sec": float(time.time() - t0),
    }
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    make_sim_figure(summary)
    print(f"\nPooled (n_rep={len(SEEDS)*R_PER_SEED}):")
    for k in ["naive", "twostage", "jm"]:
        d = pooled[k]
        print(f"  {k:8s}: mean={d['mean']:.4f}, mcse={d['mcse']:.4f}, bias={d['bias']:+.4f} ({d['z_bias']:+.2f} MCSE)")
    print(f"JM other means: {jm_params}")
    print(f"Checks: {summary['checks']}")
    print(f"Elapsed: {summary['elapsed_sec']:.1f}s")
    if not (p1_pass and p2_pass and f1_pass and f2_pass):
        raise SystemExit("One or more simulation checks did NOT pass (see summary).")


if __name__ == "__main__":
    main()
