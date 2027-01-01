"""第4章「治療の数理」の決定論的数値実験と図の生成。

目的:
  (i) ゴンペルツ成長上のノートン・サイモン模型を、投与間隔 tau = 21 日と 14 日
      （同じ総量、同じパルス幅、説明用の値）で数値積分し、時間付け替えの厳密解
      N(t) = N_free(t - kappa * D(t)) との一致、治療終了後の同一時刻での一致、
      および途中の最小値（底）が tau = 14 の方で深いことを確かめる。
  (ii) 感受性・耐性の競争模型で、最大量継続（MTD）と全体 N* 維持（適応療法、
      フィードバック制御を上限 c_max で頭打ち）を比較し、比較定理の不等式、
      しきい値到達時刻の理論式との一致、負の対照（K -> 巨大）で差が消えること、
      および刻みを半分にしたときの結果の不変性を確かめる。

実行前の事前固定基準（結果を見た後に変更しない）:
  - 乱数は使用しない（決定論的常微分方程式）。
  - 数値積分法: 古典的4次ルンゲ・クッタ法（RK4）。
    実験(i)の基本刻み h1 = 0.02 日、半刻み h1/2 = 0.01 日。
    実験(ii)の基本刻み h2 = 0.05 日、半刻み h2/2 = 0.025 日。
    不連続点（投与開始・終了）を正確に格子点に合わせる。
  - 実験(i)の合格基準:
      C1a: tau=21, 14 の両方で、全格子点における |log(N_num(t) / N_exact(t))| の最大値が 1e-4 未満。
      C1b: 治療終了後の共通評価時刻 t_eval = 120 日で、|log(N_21(t_eval) / N_14(t_eval))| < 1e-6。
      C1c: 途中の最小値について、N_min(14) < N_min(21) かつ比率 N_min(21) / N_min(14) > 5。
      C1d: 刻みを半分（h1/2 = 0.01）にしても、log(N) の最大差が 1e-5 未満。
  - 実験(ii)の合格基準:
      C2a: 全時刻 t in [0, 360] で N_AT(t) >= N_MTD(t) - 1e-6 * K かつ R_AT(t) <= R_MTD(t) + 1e-6 * K。
           さらに R_AT(t) が R_th = 0.40 K に達する時刻まで c*(t) <= c_max が成り立つこと。
      C2b: 適応療法の R が R_th に達する時刻 T_AT が、理論式
           (1 / (r_R * (1 - N*/K))) * log(R_th / R_0) と 0.1 日以内で一致する。
      C2c: 初期 S_0 = 0（即時絶滅の基準）での MTD 到達時刻が、理論式
           (1 / r_R) * log(R_th * (K - R_0) / (R_0 * (K - R_th))) と 0.1 日以内で一致する。
      C2d: 有限 c_max = 0.10 の MTD（S_0 > 0）では、T_MTD_finite >= T_MTD_ideal - 0.1 かつ
           T_AT - T_MTD_finite > 100 日。
      C2e: 負の対照 K_big = 1e16（競争が実質的にない）では、t in [0, 200] で
           max |log(R_AT(t) / R_MTD(t))| < 1e-4。
      C2f: 刻みを半分（h2/2 = 0.025）にしても、T_AT と T_MTD_finite の変化が 0.05 日未満、
           t in [0, 360] での max |log(R_num_h / R_num_half)| < 1e-5。
  - 失敗条件:
      F1: C1a〜C1d のいずれかが偽。
      F2: C2a〜C2f のいずれかが偽（とくに負の対照で差が残れば競争仮説の実装誤りを疑う）。

使い方:
    PYTHONIOENCODING=utf-8 python sim_ch04.py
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
import scipy

# 日本語フォント設定（環境で利用可能なものを選択）
plt.rcParams["axes.unicode_minus"] = False
for fname in ("Yu Gothic", "Meiryo", "MS Gothic", "Hiragino Sans", "Noto Sans CJK JP", "IPAexGothic"):
    if any(f.name == fname for f in matplotlib.font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = fname
        break

HERE = pathlib.Path(__file__).resolve().parent
FIGS = HERE.parent / "figs"
FIGS.mkdir(exist_ok=True)
RESULTS_PATH = HERE / "sim_ch04_results.json"


# ---------------------------------------------------------------------------
# 共通パラメータ（すべて説明用の値。実測データではない）
# ---------------------------------------------------------------------------
# 実験(i): ゴンペルツ + ノートン・サイモン
NS_K = 1e11
NS_N0 = 1e9
NS_RHO = 0.015       # day^{-1}
NS_KAPPA = 1.0       # 濃度^{-1}
NS_N_DOSES = 4
NS_DOSE = 25.0       # 濃度 * day（kappa * d = 25 日）
NS_PULSE = 1.0       # day（パルス幅。c_pulse = 25.0）
NS_T_END = 140.0     # day
NS_T_EVAL = 120.0    # day

# 実験(ii): 感受性・耐性競争 + 適応療法
CP_K = 1e10
CP_N_STAR = 0.5 * CP_K
CP_S0 = 0.99 * CP_N_STAR
CP_R0 = 0.01 * CP_N_STAR
CP_RS = 0.04         # day^{-1}
CP_RR = 0.025        # day^{-1}
CP_KAPPA = 1.0
CP_CMAX = 0.10       # day^{-1}
CP_R_TH = 0.40 * CP_K
CP_T_END = 360.0     # day
CP_K_BIG = 1e16
CP_T_NEG = 200.0     # day

H1 = 0.02
H2 = 0.05


def n_free_gompertz(u: np.ndarray | float) -> np.ndarray | float:
    return NS_K * np.exp(math.log(NS_N0 / NS_K) * np.exp(-NS_RHO * np.asarray(u)))


def dose_schedule_c(t: float, tau: float) -> float:
    c_val = NS_DOSE / NS_PULSE
    for k in range(NS_N_DOSES):
        tk = k * tau
        if tk <= t < tk + NS_PULSE:
            return c_val
    return 0.0


def dose_schedule_D(t: float, tau: float) -> float:
    total = 0.0
    for k in range(NS_N_DOSES):
        tk = k * tau
        if t <= tk:
            continue
        elif t >= tk + NS_PULSE:
            total += NS_DOSE
        else:
            total += (NS_DOSE / NS_PULSE) * (t - tk)
    return total


def simulate_norton_simon(tau: float, h: float, t_end: float = NS_T_END) -> dict:
    """不連続点（投与開始・終了）で区間を分け、RK4で対数座標 y = log(N/K) を積分する。"""
    breaks = sorted(set(
        [0.0, t_end, NS_T_EVAL]
        + [k * tau for k in range(NS_N_DOSES) if k * tau < t_end]
        + [k * tau + NS_PULSE for k in range(NS_N_DOSES) if k * tau + NS_PULSE < t_end]
    ))
    ts = [0.0]
    ys = [math.log(NS_N0 / NS_K)]
    y = ys[0]

    for a, b in zip(breaks[:-1], breaks[1:]):
        if b <= a:
            continue
        n_steps = max(1, int(round((b - a) / h)))
        dt = (b - a) / n_steps
        # この開区間 (a, b) 上では c(t) は定数
        c_mid = dose_schedule_c(0.5 * (a + b), tau)
        for j in range(n_steps):
            # y' = -rho * y * (1 - kappa * c)
            factor = -NS_RHO * (1.0 - NS_KAPPA * c_mid)
            k1 = factor * y
            k2 = factor * (y + 0.5 * dt * k1)
            k3 = factor * (y + 0.5 * dt * k2)
            k4 = factor * (y + dt * k3)
            y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            ts.append(a + (j + 1) * dt)
            ys.append(y)

    t_arr = np.array(ts)
    y_arr = np.array(ys)
    N_num = NS_K * np.exp(y_arr)
    D_arr = np.array([dose_schedule_D(float(t), tau) for t in t_arr])
    u_arr = t_arr - NS_KAPPA * D_arr
    N_exact = n_free_gompertz(u_arr)
    log_err = np.abs(np.log(N_num / N_exact))
    idx_eval = int(np.argmin(np.abs(t_arr - NS_T_EVAL)))
    idx_min = int(np.argmin(N_num))
    return {
        "t": t_arr,
        "N": N_num,
        "N_exact": N_exact,
        "u": u_arr,
        "max_log_err": float(np.max(log_err)),
        "N_eval": float(N_num[idx_eval]),
        "N_eval_exact": float(N_exact[idx_eval]),
        "N_min": float(N_num[idx_min]),
        "t_min": float(t_arr[idx_min]),
        "u_min": float(u_arr[idx_min]),
    }


def c_adaptive(S: float, R: float, K: float, N_star: float) -> float:
    """全体 N = S + R を N* に保つフィードバック制御（上限 c_max、下限 0 でクリップ）。"""
    if S <= 0.0:
        return CP_CMAX
    if S + R < N_star - 1e-12 * K:
        return 0.0
    raw = (1.0 / CP_KAPPA) * (CP_RS + CP_RR * (R / S)) * (1.0 - N_star / K)
    return float(min(max(raw, 0.0), CP_CMAX))


def simulate_competition(mode: str, K: float, h: float, t_end: float,
                         S0: float = CP_S0, R0: float = CP_R0) -> dict:
    """競争模型のRK4数値積分。mode in {'mtd', 'at'}。"""
    n_steps = int(round(t_end / h))
    dt = t_end / n_steps
    t_arr = np.linspace(0.0, t_end, n_steps + 1)
    S_arr = np.empty(n_steps + 1)
    R_arr = np.empty(n_steps + 1)
    c_arr = np.empty(n_steps + 1)

    S = S0
    R = R0
    S_arr[0] = S
    R_arr[0] = R

    def rhs(s: float, r: float) -> tuple[float, float, float]:
        n_tot = s + r
        if mode == "mtd":
            c = CP_CMAX
        elif mode == "at":
            c = c_adaptive(s, r, K, CP_N_STAR)
        else:
            raise ValueError(mode)
        growth = 1.0 - n_tot / K
        ds = CP_RS * s * growth - CP_KAPPA * c * s
        dr = CP_RR * r * growth
        return ds, dr, c

    for i in range(n_steps):
        k1s, k1r, c1 = rhs(S, R)
        c_arr[i] = c1
        k2s, k2r, _ = rhs(max(S + 0.5 * dt * k1s, 0.0), max(R + 0.5 * dt * k1r, 0.0))
        k3s, k3r, _ = rhs(max(S + 0.5 * dt * k2s, 0.0), max(R + 0.5 * dt * k2r, 0.0))
        k4s, k4r, _ = rhs(max(S + dt * k3s, 0.0), max(R + dt * k3r, 0.0))
        S = max(S + (dt / 6.0) * (k1s + 2.0 * k2s + 2.0 * k3s + k4s), 0.0)
        R = max(R + (dt / 6.0) * (k1r + 2.0 * k2r + 2.0 * k3r + k4r), 0.0)
        S_arr[i + 1] = S
        R_arr[i + 1] = R
    _, _, c_last = rhs(S, R)
    c_arr[-1] = c_last
    return {"t": t_arr, "S": S_arr, "R": R_arr, "N": S_arr + R_arr, "c": c_arr}


def crossing_time(t: np.ndarray, y: np.ndarray, threshold: float) -> float | None:
    idx = np.where(y >= threshold)[0]
    if len(idx) == 0:
        return None
    i = int(idx[0])
    if i == 0:
        return float(t[0])
    # 線形補間
    y0, y1 = float(y[i - 1]), float(y[i])
    t0, t1 = float(t[i - 1]), float(t[i])
    return t0 + (threshold - y0) / (y1 - y0) * (t1 - t0)


def main() -> int:
    t0_wall = time.time()
    print(f"python {sys.version.split()[0]} numpy {np.__version__} scipy {scipy.__version__}")

    # ---------------- 実験(i) ----------------
    ns21 = simulate_norton_simon(21.0, H1)
    ns14 = simulate_norton_simon(14.0, H1)
    ns21_half = simulate_norton_simon(21.0, H1 / 2.0)
    ns14_half = simulate_norton_simon(14.0, H1 / 2.0)

    # 刻み比較（共通の粗い格子点）
    # ns21_half の格子点は ns21 の各サブ区間をちょうど2等分する
    def compare_halved(coarse: dict, fine: dict) -> float:
        # 補間で共通時刻 t_coarse を評価（端点は一致）
        f_interp = np.interp(coarse["t"], fine["t"], np.log(fine["N"]))
        return float(np.max(np.abs(np.log(coarse["N"]) - f_interp)))

    diff_half_21 = compare_halved(ns21, ns21_half)
    diff_half_14 = compare_halved(ns14, ns14_half)
    post_diff = abs(math.log(ns21["N_eval"] / ns14["N_eval"]))
    nadir_ratio = ns21["N_min"] / ns14["N_min"]

    # 瞬間投与極限の理論値（比較参考）
    u_min_imp_21 = 3.0 * 21.0 - 4.0 * NS_KAPPA * NS_DOSE  # -37
    u_min_imp_14 = 3.0 * 14.0 - 4.0 * NS_KAPPA * NS_DOSE  # -58

    C1a = (ns21["max_log_err"] < 1e-4) and (ns14["max_log_err"] < 1e-4)
    C1b = post_diff < 1e-6
    C1c = (ns14["N_min"] < ns21["N_min"]) and (nadir_ratio > 5.0)
    C1d = (diff_half_21 < 1e-5) and (diff_half_14 < 1e-5)

    # ---------------- 実験(ii) ----------------
    cp_mtd = simulate_competition("mtd", CP_K, H2, CP_T_END)
    cp_at = simulate_competition("at", CP_K, H2, CP_T_END)
    cp_mtd_ideal = simulate_competition("mtd", CP_K, H2, CP_T_END, S0=0.0, R0=CP_R0)

    cp_mtd_half = simulate_competition("mtd", CP_K, H2 / 2.0, CP_T_END)
    cp_at_half = simulate_competition("at", CP_K, H2 / 2.0, CP_T_END)

    cp_mtd_big = simulate_competition("mtd", CP_K_BIG, H2, CP_T_NEG)
    cp_at_big = simulate_competition("at", CP_K_BIG, H2, CP_T_NEG)

    # 理論到達時刻
    T_at_theory = (1.0 / (CP_RR * (1.0 - CP_N_STAR / CP_K))) * math.log(CP_R_TH / CP_R0)
    T_mtd_ideal_theory = (1.0 / CP_RR) * math.log(
        CP_R_TH * (CP_K - CP_R0) / (CP_R0 * (CP_K - CP_R_TH))
    )
    q_cap = (1.0 / CP_RR) * (CP_KAPPA * CP_CMAX / (1.0 - CP_N_STAR / CP_K) - CP_RS)
    R_cap = (q_cap / (1.0 + q_cap)) * CP_N_STAR
    T_cap_theory = (1.0 / (CP_RR * (1.0 - CP_N_STAR / CP_K))) * math.log(R_cap / CP_R0)
    T_fail_theory = (1.0 / (CP_RR * (1.0 - CP_N_STAR / CP_K))) * math.log(CP_N_STAR / CP_R0)

    T_at_num = crossing_time(cp_at["t"], cp_at["R"], CP_R_TH)
    T_mtd_num = crossing_time(cp_mtd["t"], cp_mtd["R"], CP_R_TH)
    T_mtd_ideal_num = crossing_time(cp_mtd_ideal["t"], cp_mtd_ideal["R"], CP_R_TH)

    T_at_half = crossing_time(cp_at_half["t"], cp_at_half["R"], CP_R_TH)
    T_mtd_half = crossing_time(cp_mtd_half["t"], cp_mtd_half["R"], CP_R_TH)

    # 比較定理の確認
    # N_AT >= N_MTD かつ R_AT <= R_MTD（全時刻 [0, 360]）
    min_N_diff = float(np.min(cp_at["N"] - cp_mtd["N"]))
    max_R_diff = float(np.max(cp_at["R"] - cp_mtd["R"]))
    # R_AT <= R_th の間の最大 c*(t)
    mask_before_th = cp_at["R"] <= CP_R_TH
    max_c_before_th = float(np.max(cp_at["c"][mask_before_th]))

    # 負の対照
    neg_max_log_diff = float(np.max(np.abs(np.log(cp_at_big["R"] / cp_mtd_big["R"]))))

    # 刻み半分比較
    max_log_R_at_half = float(np.max(np.abs(np.log(cp_at["R"] / cp_at_half["R"][::2]))))
    max_log_R_mtd_half = float(np.max(np.abs(np.log(cp_mtd["R"] / cp_mtd_half["R"][::2]))))

    C2a = (min_N_diff >= -1e-6 * CP_K) and (max_R_diff <= 1e-6 * CP_K) and (max_c_before_th <= CP_CMAX)
    C2b = (T_at_num is not None) and (abs(T_at_num - T_at_theory) < 0.1)
    C2c = (T_mtd_ideal_num is not None) and (abs(T_mtd_ideal_num - T_mtd_ideal_theory) < 0.1)
    C2d = (T_mtd_num is not None) and (T_mtd_num >= T_mtd_ideal_theory - 0.1) and ((T_at_num - T_mtd_num) > 100.0)
    C2e = neg_max_log_diff < 1e-4
    C2f = (
        abs(T_at_num - T_at_half) < 0.05
        and abs(T_mtd_num - T_mtd_half) < 0.05
        and max_log_R_at_half < 1e-5
        and max_log_R_mtd_half < 1e-5
    )

    # ---------------- 図1: 冒頭の模式図（無治療・tau=21・tau=14） ----------------
    t_dense = np.linspace(0.0, NS_T_END, 701)
    N_untreated = n_free_gompertz(t_dense)

    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    ax.semilogy(t_dense, N_untreated, color="#555555", linestyle="--", linewidth=1.6, label="無治療（ゴンペルツ成長）")
    ax.semilogy(ns21["t"], ns21["N"], color="#1F4E79", linewidth=1.8, label=r"投与間隔 $\tau = 21$ 日（4回、総量同一）")
    ax.semilogy(ns14["t"], ns14["N"], color="#A12A2A", linewidth=1.8, label=r"投与間隔 $\tau = 14$ 日（4回、総量同一）")
    ax.axvline(NS_T_EVAL, color="#2E6B30", linestyle=":", linewidth=1.2)
    ax.text(NS_T_EVAL - 1.8, 1.4e10, "評価時刻\n120日", fontsize=8, color="#2E6B30", ha="right", va="top")
    ax.set_xlabel("時刻 $t$（日）")
    ax.set_ylabel("腫瘍細胞数 $N(t)$（対数目盛、説明用の値）")
    ax.set_xlim(0, NS_T_END)
    ax.set_ylim(1e6, 3e10)
    ax.grid(True, which="major", alpha=0.3)
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_ch04_opening.pdf")
    plt.close(fig)

    # ---------------- 図2: ノートン・サイモン（細胞数と付け替え時刻） ----------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.4))
    ax1.semilogy(ns21["t"], ns21["N"], color="#1F4E79", linewidth=1.7, label=r"$\tau=21$ 日")
    ax1.semilogy(ns14["t"], ns14["N"], color="#A12A2A", linewidth=1.7, label=r"$\tau=14$ 日")
    ax1.plot([ns21["t_min"]], [ns21["N_min"]], "o", color="#1F4E79", markersize=5)
    ax1.plot([ns14["t_min"]], [ns14["N_min"]], "s", color="#A12A2A", markersize=5)
    ax1.axvline(NS_T_EVAL, color="#2E6B30", linestyle=":", linewidth=1.1)
    ax1.set_xlabel("時刻 $t$（日）")
    ax1.set_ylabel("細胞数 $N(t)$")
    ax1.set_title("(a) 腫瘍細胞数の時間変化")
    ax1.set_xlim(0, NS_T_END)
    ax1.set_ylim(1e6, 1e10)
    ax1.grid(True, which="major", alpha=0.3)
    ax1.legend(loc="lower right", frameon=True, fontsize=8)

    ax2.plot(ns21["t"], ns21["u"], color="#1F4E79", linewidth=1.7, label=r"$\tau=21$ 日")
    ax2.plot(ns14["t"], ns14["u"], color="#A12A2A", linewidth=1.7, label=r"$\tau=14$ 日")
    ax2.axhline(0.0, color="#777777", linestyle="--", linewidth=0.9)
    ax2.axvline(NS_T_EVAL, color="#2E6B30", linestyle=":", linewidth=1.1)
    ax2.set_xlabel("時刻 $t$（日）")
    ax2.set_ylabel(r"付け替え時刻 $u(t)=t-\kappa D(t)$（日）")
    ax2.set_title("(b) 付け替え時刻の軌跡")
    ax2.set_xlim(0, NS_T_END)
    ax2.set_ylim(-68, 48)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="lower right", frameon=True, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_ch04_norton.pdf")
    plt.close(fig)

    # ---------------- 図3: 競争模型（MTD vs 適応療法） ----------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.6))
    scale = 1e9
    ax1.plot(cp_mtd["t"], cp_mtd["N"] / scale, color="#A12A2A", linewidth=1.8, linestyle="--", label="MTD：$N$")
    ax1.plot(cp_mtd["t"], cp_mtd["S"] / scale, color="#A12A2A", linewidth=1.2, linestyle=":", label="MTD：$S$")
    ax1.plot(cp_mtd["t"], cp_mtd["R"] / scale, color="#D95F02", linewidth=1.7, label="MTD：$R$")
    ax1.plot(cp_at["t"], cp_at["N"] / scale, color="#1F4E79", linewidth=1.8, linestyle="--", label="適応：$N$")
    ax1.plot(cp_at["t"], cp_at["S"] / scale, color="#1F4E79", linewidth=1.2, linestyle=":", label="適応：$S$")
    ax1.plot(cp_at["t"], cp_at["R"] / scale, color="#2E6B30", linewidth=1.8, label="適応：$R$")
    ax1.axhline(CP_R_TH / scale, color="#555555", linestyle=":", linewidth=1.0)
    ax1.text(10, CP_R_TH / scale + 0.2, r"$R_{\mathrm{th}}=0.4K$", fontsize=7.5, color="#555555")
    ax1.set_xlabel("時刻 $t$（日）")
    ax1.set_ylabel(r"細胞数（$\times 10^9$ 個）")
    ax1.set_title("(a) 感受性・耐性・全体の推移")
    ax1.set_xlim(0, CP_T_END)
    ax1.set_ylim(0, 10.8)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper left", ncol=2, frameon=True, fontsize=7.0, columnspacing=0.9, handlelength=1.8)

    ax2.plot(cp_mtd["t"], cp_mtd["c"], color="#A12A2A", linewidth=1.5, linestyle="--", label="MTD：$c(t)=c_{\\max}$")
    ax2.plot(cp_at["t"], cp_at["c"], color="#1F4E79", linewidth=1.7, label="適応療法：$c(t)$")
    ax2.axvline(T_cap_theory, color="#5B3A8C", linestyle=":", linewidth=1.2)
    ax2.text(T_cap_theory - 12, 0.082, r"$T_{\mathrm{cap}}$", fontsize=8.5, color="#5B3A8C", ha="right")
    ax2.set_xlabel("時刻 $t$（日）")
    ax2.set_ylabel(r"投与強度 $c(t)$（日$^{-1}$）")
    ax2.set_title("(b) 投与強度の比較")
    ax2.set_xlim(0, CP_T_END)
    ax2.set_ylim(-0.005, 0.115)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="center left", frameon=True, fontsize=7.8)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_ch04_comp.pdf")
    plt.close(fig)

    # 事後の診断値（事前基準 C2a の判定は変えない）
    t_cross_mtd = crossing_time(cp_mtd["t"], cp_mtd["N"] - cp_at["N"], 0.0)
    # t=0 では一致するので、t > 1 以降で N_MTD が N_AT を上回る時刻を探す
    idx_cross = np.where((cp_mtd["t"] > 1.0) & (cp_mtd["N"] > cp_at["N"]))[0]
    t_cross = float(cp_mtd["t"][idx_cross[0]]) if len(idx_cross) > 0 else CP_T_END
    mask_dom = cp_at["t"] <= t_cross
    max_R_diff_on_dom = float(np.max(cp_at["R"][mask_dom] - cp_mtd["R"][mask_dom]))
    min_N_diff_on_dom = float(np.min(cp_at["N"][mask_dom] - cp_mtd["N"][mask_dom]))

    elapsed = time.time() - t0_wall
    results = {
        "env": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "elapsed_sec": round(elapsed, 2),
        },
        "exp1_norton_simon": {
            "tau21": {
                "max_log_err": ns21["max_log_err"],
                "N_eval": ns21["N_eval"],
                "N_eval_exact": ns21["N_eval_exact"],
                "N_min": ns21["N_min"],
                "t_min": ns21["t_min"],
                "u_min": ns21["u_min"],
                "u_min_impulse": u_min_imp_21,
                "N_min_impulse": float(n_free_gompertz(u_min_imp_21)),
                "diff_half_max_log": diff_half_21,
            },
            "tau14": {
                "max_log_err": ns14["max_log_err"],
                "N_eval": ns14["N_eval"],
                "N_eval_exact": ns14["N_eval_exact"],
                "N_min": ns14["N_min"],
                "t_min": ns14["t_min"],
                "u_min": ns14["u_min"],
                "u_min_impulse": u_min_imp_14,
                "N_min_impulse": float(n_free_gompertz(u_min_imp_14)),
                "diff_half_max_log": diff_half_14,
            },
            "post_log_diff": post_diff,
            "nadir_ratio_21_over_14": nadir_ratio,
            "criteria": {"C1a": C1a, "C1b": C1b, "C1c": C1c, "C1d": C1d},
        },
        "exp2_competition": {
            "T_at_theory": T_at_theory,
            "T_at_num": T_at_num,
            "T_at_half": T_at_half,
            "T_mtd_ideal_theory": T_mtd_ideal_theory,
            "T_mtd_ideal_num": T_mtd_ideal_num,
            "T_mtd_finite_num": T_mtd_num,
            "T_mtd_finite_half": T_mtd_half,
            "R_cap": R_cap,
            "T_cap_theory": T_cap_theory,
            "T_fail_theory": T_fail_theory,
            "min_N_at_minus_mtd": min_N_diff,
            "max_R_at_minus_mtd": max_R_diff,
            "max_c_before_th": max_c_before_th,
            "neg_control_max_log_diff": neg_max_log_diff,
            "max_log_R_at_half": max_log_R_at_half,
            "max_log_R_mtd_half": max_log_R_mtd_half,
            "posthoc_t_cross_N": t_cross,
            "posthoc_min_N_diff_before_cross": min_N_diff_on_dom,
            "posthoc_max_R_diff_before_cross": max_R_diff_on_dom,
            "criteria": {"C2a": C2a, "C2b": C2b, "C2c": C2c, "C2d": C2d, "C2e": C2e, "C2f": C2f},
        },
    }
    RESULTS_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    all_ok = all([C1a, C1b, C1c, C1d, C2a, C2b, C2c, C2d, C2e, C2f])
    print(f"ALL_CRITERIA_PASS={all_ok} elapsed={elapsed:.2f}s")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
