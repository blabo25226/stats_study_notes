"""第5章「ウイルス・免疫動態」の数値実験と図の生成。

目的:
  (i) 標的細胞制限モデルを数値積分し、初期の指数増殖率が線形化の最大固有値 lambda_+ と、
      最終状態 T_inf が最終状態の方程式の唯一の解と一致すること、および R_0 の変化に対する
      頂点と T_inf の挙動を確かめる。
  (ii) 尺度変換 (T_0, I_0, p) -> (T_0/s, I_0/s, s*p)（s=10）で V(t) が変わらないこと、
       および負の対照として beta -> s*beta の変換では V(t) が大きく変わることを確かめる。
  (iii) 慢性感染の治療モデルで、逆転写阻害（完全阻止）・プロテアーゼ阻害（完全阻止）・
        不完全阻止（eps=0.8）・2相性減衰の閉じた解と数値積分を照合し、
        T を定数とみなす近似 T(t) = T* の誤差が治療開始後の時間とともにどう増えるかを測る。
  (iv) R_0 > 1 でも少数の感染細胞から確率的に絶滅しうることを、
       連続産生・準定常の仮定下の線形出生死滅近似（埋め込みランダムウォーク）で確かめる。

実行前の事前固定基準（結果を見た後に変更しない）:
  - 数値積分法: 古典的4次ルンゲ・クッタ法（RK4）。
    実験(i)(ii)の基本刻み h1 = 0.01 日、半刻み h1/2 = 0.005 日。
    実験(iii)の基本刻み h3 = 0.005 日、半刻み h3/2 = 0.0025 日。
  - 実験(i)の合格基準:
      C1a: 初期の直線区間（V が十分に増え、かつ T/T_0 >= 0.99 の範囲）で
           log V(t) に最小二乗直線を引き、その傾きと理論値 lambda_+ の相対誤差が 0.05 未満。
      C1b: t = T_END での T(T_END)/T_0 と最終状態方程式の理論解 T_inf/T_0 の差の絶対値が 1e-4 未満。
      C1c: 刻みを半分（h1/2 = 0.005）にしても、t in [0, T_END] での
           max |log(V_h / V_half)| < 1e-5 かつ max |T_h - T_half|/T_0 < 1e-6。
  - 実験(ii)の合格基準:
      C2a: s=10 の尺度変換 (T_0/s, p*s)（I_0=0）で、t in [0, T_END] 全体における
           V の最大相対誤差 max |V_scaled - V_orig| / max(V_orig, 1e-12) < 1e-9。
           一方、T の相対差 max |T_scaled - T_orig|/T_orig は 0.85 以上（理論値は 0.9）。
      C2b: 負の対照（beta -> s*beta のみ、p と T_0 は固定）では、
           max |V_ctrl - V_orig| / max(V_orig) > 0.5（曲線が明確に異なること）。
  - 実験(iii)の合格基準:
      C3a: 100% 逆転写阻害（beta=0）の数値解と厳密解の最大相対誤差が 1e-6 未満。
      C3b: 100% プロテアーゼ阻害（T=T* 固定）の数値解と厳密解の最大相対誤差が 1e-6 未満。
      C3c: 2相性減衰（beta=beta_M=0）の数値解と厳密解の最大相対誤差が 1e-6 未満。
      C3d: 不完全逆転写阻害（eps=0.8）の T=T* 近似の誤差 |V_full - V_constT|/V_full が、
           短期（t=1 日）では 0.05 未満であり、長期（t=10 日）では 1 日より厳密に大きくなること。
      C3e: 刻みを半分（h3/2 = 0.0025）にしても、実験(iii)の主要曲線で
           最大相対誤差が 1e-6 未満。
  - 実験(iv)の合格基準（独立な乱数シード 3 個、各 N_rep = 10000 試行）:
      C4: R_0 = 2.0（理論絶滅確率 q = 0.5）および R_0 = 3.0（理論絶滅確率 q = 1/3）について、
          すべてのシードで |q_hat - q_theory| <= 3 * sqrt(q_theory * (1 - q_theory) / N_rep)。
  - 失敗条件:
      F1: C1a〜C1c のいずれかが偽。
      F2: C2a〜C2b のいずれかが偽。
      F3: C3a〜C3e のいずれかが偽。
      F4: C4 のいずれかのシードまたは R_0 で基準を超える。

使い方:
    PYTHONIOENCODING=utf-8 python sim_ch05.py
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
from scipy.optimize import brentq

# 日本語フォント設定（環境で利用可能なものを選択）
plt.rcParams["axes.unicode_minus"] = False
for fname in ("Yu Gothic", "Meiryo", "MS Gothic", "Hiragino Sans", "Noto Sans CJK JP", "IPAexGothic"):
    if any(f.name == fname for f in matplotlib.font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = fname
        break

HERE = pathlib.Path(__file__).resolve().parent
FIGS = HERE.parent / "figs"
FIGS.mkdir(exist_ok=True)
RESULTS_PATH = HERE / "sim_ch05_results.json"

# ---------------------------------------------------------------------------
# 共通パラメータ（すべて説明用の値。実測データではない）
# ---------------------------------------------------------------------------
# 急性感染（標的細胞制限モデル）
AC_T0 = 1.0e6      # cells/mL
AC_I0 = 0.0        # cells/mL
AC_V0 = 10.0       # copies/mL
AC_C = 3.0         # day^{-1}
AC_DELTA = 0.5     # day^{-1}
AC_P = 10.0        # copies/(cell*day)
AC_R0 = 3.0        # 無次元
AC_BETA = AC_R0 * AC_C * AC_DELTA / (AC_P * AC_T0)  # 4.5e-7 mL/(copies*day)
AC_T_END = 40.0    # day

# 慢性感染（治療モデル）
CH_LAMBDA = 2.0e4  # cells/(mL*day)
CH_D = 0.02        # day^{-1}
CH_DELTA = 0.5     # day^{-1}
CH_C = 3.0         # day^{-1}
CH_P = 100.0       # copies/(cell*day)
CH_R0 = 3.0
CH_BETA = CH_R0 * CH_C * CH_DELTA * CH_D / (CH_P * CH_LAMBDA)  # 4.5e-8
CH_T_STAR = CH_C * CH_DELTA / (CH_BETA * CH_P)
CH_I_STAR = (CH_LAMBDA / CH_DELTA) - (CH_C * CH_D) / (CH_BETA * CH_P)
CH_V_STAR = (CH_P / CH_C) * CH_I_STAR
CH_T_END = 14.0    # day

# 2相性減衰
BI_C = 3.0         # day^{-1}
BI_DELTA = 0.5     # day^{-1}
BI_MU_M = 0.05     # day^{-1}
BI_V0 = 1.0e5      # copies/mL
BI_FRAC_SHORT = 0.99  # 治療開始時点で短寿命感染細胞に由来するウイルス産生の割合
BI_T_END = 30.0    # day

# 確率的絶滅シミュレーション（事前固定シード）
ST_SEEDS = [20270501, 20270502, 20270503]
ST_N_REP = 10000
ST_R0_LIST = [2.0, 3.0]


# ---------------------------------------------------------------------------
# 汎用 RK4 積分器
# ---------------------------------------------------------------------------
def rk4_integrate(f, y0: np.ndarray, t_end: float, h: float) -> tuple[np.ndarray, np.ndarray]:
    n_steps = int(round(t_end / h))
    ts = np.linspace(0.0, n_steps * h, n_steps + 1)
    ys = np.empty((n_steps + 1, len(y0)), dtype=float)
    ys[0] = y0
    y = np.array(y0, dtype=float)
    for k in range(n_steps):
        t = ts[k]
        k1 = f(t, y)
        k2 = f(t + 0.5 * h, y + 0.5 * h * k1)
        k3 = f(t + 0.5 * h, y + 0.5 * h * k2)
        k4 = f(t + h, y + h * k3)
        y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        ys[k + 1] = y
    return ts, ys


def tcl_rhs(beta: float, delta: float, p: float, c: float):
    def f(_t: float, y: np.ndarray) -> np.ndarray:
        T, I, V = y
        inf = beta * T * V
        return np.array([-inf, inf - delta * I, p * I - c * V], dtype=float)
    return f


def final_size_theory(R0: float, T0: float, I0: float, V0: float, beta: float, c: float) -> float:
    """log(T0/x) = R0*(1 - x/T0) + R0*(I0/T0) + (beta/c)*V0 の (0, T0) 上の唯一解 x を求める。"""
    C0 = R0 * (I0 / T0) + (beta / c) * V0
    def H(u: float) -> float:
        return -math.log(u) - R0 * (1.0 - u) - C0
    u_hi = min(1.0, 1.0 / R0) if R0 > 1.0 else 1.0
    u_lo = 1.0e-15
    while H(u_lo) <= 0.0:
        u_lo *= 0.1
    return T0 * brentq(H, u_lo, u_hi, xtol=1.0e-14, rtol=1.0e-14)


def lambda_plus_theory(R0: float, c: float, delta: float) -> float:
    return 0.5 * (-(c + delta) + math.sqrt((c - delta) ** 2 + 4.0 * c * delta * R0))


# ---------------------------------------------------------------------------
# 実験(i): 急性感染（標的細胞制限モデル）
# ---------------------------------------------------------------------------
def exp1_acute(h: float = 0.01) -> dict:
    f = tcl_rhs(AC_BETA, AC_DELTA, AC_P, AC_C)
    y0 = np.array([AC_T0, AC_I0, AC_V0], dtype=float)
    ts, ys = rk4_integrate(f, y0, AC_T_END, h)
    ts_half, ys_half = rk4_integrate(f, y0, AC_T_END, h / 2.0)
    ys_half_sub = ys_half[::2]

    T, I, V = ys[:, 0], ys[:, 1], ys[:, 2]
    lam_th = lambda_plus_theory(AC_R0, AC_C, AC_DELTA)
    T_inf_th = final_size_theory(AC_R0, AC_T0, AC_I0, AC_V0, AC_BETA, AC_C)

    # 初期の直線区間: t >= 3.0（初期一過的な落ち込みの後）かつ T/T0 >= 0.99
    mask = (ts >= 3.0) & (T / AC_T0 >= 0.99)
    slope_fit, intercept_fit = np.polyfit(ts[mask], np.log(V[mask]), 1)
    lam_rel_err = abs(slope_fit - lam_th) / lam_th

    T_end_err = abs(T[-1] - T_inf_th) / AC_T0
    idx_peak_V = int(np.argmax(V))
    idx_peak_I = int(np.argmax(I))

    max_logV_step_diff = float(np.max(np.abs(np.log(V / ys_half_sub[:, 2]))))
    max_T_step_diff = float(np.max(np.abs(T - ys_half_sub[:, 0])) / AC_T0)

    c1a = lam_rel_err < 0.05
    c1b = T_end_err < 1.0e-4
    c1c = (max_logV_step_diff < 1.0e-5) and (max_T_step_diff < 1.0e-6)

    # R_0 を変えた曲線（図用）
    r0_curves = {}
    for r0 in (0.8, 1.5, 3.0, 5.0):
        b = r0 * AC_C * AC_DELTA / (AC_P * AC_T0)
        tr, yr = rk4_integrate(tcl_rhs(b, AC_DELTA, AC_P, AC_C), y0, AC_T_END, h)
        ti = final_size_theory(r0, AC_T0, AC_I0, AC_V0, b, AC_C)
        r0_curves[r0] = {
            "t": tr, "T": yr[:, 0], "I": yr[:, 1], "V": yr[:, 2],
            "T_inf_frac_th": ti / AC_T0,
            "T_end_frac_num": float(yr[-1, 0] / AC_T0),
            "V_peak": float(np.max(yr[:, 2])),
            "t_peak_V": float(tr[int(np.argmax(yr[:, 2]))]),
        }

    return {
        "h": h,
        "lambda_plus_theory": lam_th,
        "lambda_fit_num": float(slope_fit),
        "lambda_fit_window": [float(ts[mask][0]), float(ts[mask][-1])],
        "lambda_rel_err": float(lam_rel_err),
        "T_inf_frac_theory": T_inf_th / AC_T0,
        "T_end_frac_num": float(T[-1] / AC_T0),
        "T_end_frac_err": float(T_end_err),
        "t_peak_V": float(ts[idx_peak_V]),
        "V_peak": float(V[idx_peak_V]),
        "t_peak_I": float(ts[idx_peak_I]),
        "I_peak": float(I[idx_peak_I]),
        "step_half_max_logV_diff": max_logV_step_diff,
        "step_half_max_T_frac_diff": max_T_step_diff,
        "checks": {"C1a": bool(c1a), "C1b": bool(c1b), "C1c": bool(c1c)},
        "arrays": {"t": ts, "T": T, "I": I, "V": V, "r0_curves": r0_curves},
    }


# ---------------------------------------------------------------------------
# 実験(ii): 識別可能性の尺度変換と負の対照
# ---------------------------------------------------------------------------
def exp2_ident(h: float = 0.01) -> dict:
    s = 10.0
    y0_orig = np.array([AC_T0, AC_I0, AC_V0], dtype=float)
    y0_scaled = np.array([AC_T0 / s, AC_I0 / s, AC_V0], dtype=float)

    ts, ys_orig = rk4_integrate(tcl_rhs(AC_BETA, AC_DELTA, AC_P, AC_C), y0_orig, AC_T_END, h)
    _, ys_scaled = rk4_integrate(tcl_rhs(AC_BETA, AC_DELTA, s * AC_P, AC_C), y0_scaled, AC_T_END, h)
    # 負の対照: beta だけ s 倍する（p と T0 は固定）
    _, ys_ctrl = rk4_integrate(tcl_rhs(s * AC_BETA, AC_DELTA, AC_P, AC_C), y0_orig, AC_T_END, h)

    V_orig, T_orig = ys_orig[:, 2], ys_orig[:, 0]
    V_scaled, T_scaled = ys_scaled[:, 2], ys_scaled[:, 0]
    V_ctrl = ys_ctrl[:, 2]

    max_V_rel_err = float(np.max(np.abs(V_scaled - V_orig) / np.maximum(V_orig, 1.0e-12)))
    max_T_rel_diff = float(np.max(np.abs(T_scaled - T_orig) / T_orig))
    max_V_ctrl_rel_diff = float(np.max(np.abs(V_ctrl - V_orig) / np.max(V_orig)))

    c2a = (max_V_rel_err < 1.0e-9) and (max_T_rel_diff >= 0.85)
    c2b = max_V_ctrl_rel_diff > 0.5

    return {
        "scale_s": s,
        "max_V_rel_err": max_V_rel_err,
        "max_T_rel_diff": max_T_rel_diff,
        "max_V_ctrl_rel_diff": max_V_ctrl_rel_diff,
        "checks": {"C2a": bool(c2a), "C2b": bool(c2b)},
        "arrays": {
            "t": ts, "T_orig": T_orig, "T_scaled": T_scaled,
            "V_orig": V_orig, "V_scaled": V_scaled, "V_ctrl": V_ctrl,
        },
    }


# ---------------------------------------------------------------------------
# 実験(iii): 治療下のウイルス量減衰と T=T* 近似の誤差
# ---------------------------------------------------------------------------
def V_rt_exact(t: np.ndarray, V0: float, c: float, d: float) -> np.ndarray:
    return V0 * (c * np.exp(-d * t) - d * np.exp(-c * t)) / (c - d)


def V_pi_exact(t: np.ndarray, V0: float, c: float, d: float) -> np.ndarray:
    term1 = np.exp(-c * t)
    term2 = (c / (c - d)) * ((c / (c - d)) * (np.exp(-d * t) - np.exp(-c * t)) - d * t * np.exp(-c * t))
    return V0 * (term1 + term2)


def V_imperfect_constT_exact(t: np.ndarray, V0: float, c: float, d: float, eps: float) -> np.ndarray:
    """dot I = (1-eps)*c*d/p * V - d*I, dot V = p*I - c*V, I(0)=c*V0/p, V(0)=V0."""
    disc = math.sqrt((c - d) ** 2 + 4.0 * (1.0 - eps) * c * d)
    l1 = 0.5 * (-(c + d) + disc)
    l2 = 0.5 * (-(c + d) - disc)
    # V(0) = V0, V'(0) = 0 -> A + B = V0, l1*A + l2*B = 0
    A = -l2 * V0 / (l1 - l2)
    B = l1 * V0 / (l1 - l2)
    return A * np.exp(l1 * t) + B * np.exp(l2 * t)


def V_biphasic_exact(t: np.ndarray, V0: float, f_short: float, c: float, d: float, mu_m: float) -> np.ndarray:
    pI0 = c * V0 * f_short
    pM0 = c * V0 * (1.0 - f_short)
    return (
        V0 * np.exp(-c * t)
        + (pI0 / (c - d)) * (np.exp(-d * t) - np.exp(-c * t))
        + (pM0 / (c - mu_m)) * (np.exp(-mu_m * t) - np.exp(-c * t))
    )


def exp3_therapy(h: float = 0.005) -> dict:
    # (a) 100% RT inhibitor (full ODE)
    def rhs_rt(_t, y):
        T, I, V = y
        return np.array([CH_LAMBDA - CH_D * T, -CH_DELTA * I, CH_P * I - CH_C * V], dtype=float)

    # (b) 100% PI (const T vs full ODE)
    def rhs_pi_constT(_t, y):
        I, VI, VNI = y
        return np.array([
            CH_BETA * CH_T_STAR * VI - CH_DELTA * I,
            -CH_C * VI,
            CH_P * I - CH_C * VNI,
        ], dtype=float)

    def rhs_pi_full(_t, y):
        T, I, VI, VNI = y
        inf = CH_BETA * T * VI
        return np.array([
            CH_LAMBDA - CH_D * T - inf,
            inf - CH_DELTA * I,
            -CH_C * VI,
            CH_P * I - CH_C * VNI,
        ], dtype=float)

    # (c) Imperfect RT inhibitor (eps = 0.8): const T vs full ODE
    eps = 0.8
    def rhs_imp_constT(_t, y):
        I, V = y
        return np.array([(1.0 - eps) * CH_BETA * CH_T_STAR * V - CH_DELTA * I, CH_P * I - CH_C * V], dtype=float)

    def rhs_imp_full(_t, y):
        T, I, V = y
        inf = (1.0 - eps) * CH_BETA * T * V
        return np.array([CH_LAMBDA - CH_D * T - inf, inf - CH_DELTA * I, CH_P * I - CH_C * V], dtype=float)

    # (d) Two-phase decay (beta = beta_M = 0)
    pI0 = BI_C * BI_V0 * BI_FRAC_SHORT
    pM0 = BI_C * BI_V0 * (1.0 - BI_FRAC_SHORT)
    def rhs_bi(_t, y):
        pI, pM, V = y
        return np.array([-BI_DELTA * pI, -BI_MU_M * pM, pI + pM - BI_C * V], dtype=float)

    ts, y_rt = rk4_integrate(rhs_rt, np.array([CH_T_STAR, CH_I_STAR, CH_V_STAR]), CH_T_END, h)
    _, y_pi_c = rk4_integrate(rhs_pi_constT, np.array([CH_I_STAR, CH_V_STAR, 0.0]), CH_T_END, h)
    _, y_pi_f = rk4_integrate(rhs_pi_full, np.array([CH_T_STAR, CH_I_STAR, CH_V_STAR, 0.0]), CH_T_END, h)
    _, y_imp_c = rk4_integrate(rhs_imp_constT, np.array([CH_I_STAR, CH_V_STAR]), CH_T_END, h)
    _, y_imp_f = rk4_integrate(rhs_imp_full, np.array([CH_T_STAR, CH_I_STAR, CH_V_STAR]), CH_T_END, h)
    ts_bi, y_bi = rk4_integrate(rhs_bi, np.array([pI0, pM0, BI_V0]), BI_T_END, h)

    # Step-halving check on key curves
    _, y_rt_h2 = rk4_integrate(rhs_rt, np.array([CH_T_STAR, CH_I_STAR, CH_V_STAR]), CH_T_END, h / 2.0)
    _, y_pi_f_h2 = rk4_integrate(rhs_pi_full, np.array([CH_T_STAR, CH_I_STAR, CH_V_STAR, 0.0]), CH_T_END, h / 2.0)
    _, y_imp_f_h2 = rk4_integrate(rhs_imp_full, np.array([CH_T_STAR, CH_I_STAR, CH_V_STAR]), CH_T_END, h / 2.0)

    V_rt_ex = V_rt_exact(ts, CH_V_STAR, CH_C, CH_DELTA)
    V_pi_ex = V_pi_exact(ts, CH_V_STAR, CH_C, CH_DELTA)
    V_imp_ex = V_imperfect_constT_exact(ts, CH_V_STAR, CH_C, CH_DELTA, eps)
    V_bi_ex = V_biphasic_exact(ts_bi, BI_V0, BI_FRAC_SHORT, BI_C, BI_DELTA, BI_MU_M)

    V_pi_c_tot = y_pi_c[:, 1] + y_pi_c[:, 2]
    V_pi_f_tot = y_pi_f[:, 2] + y_pi_f[:, 3]
    V_pi_f_tot_h2 = y_pi_f_h2[::2, 2] + y_pi_f_h2[::2, 3]

    err_rt = float(np.max(np.abs(y_rt[:, 2] - V_rt_ex) / V_rt_ex))
    err_pi_c = float(np.max(np.abs(V_pi_c_tot - V_pi_ex) / V_pi_ex))
    err_bi = float(np.max(np.abs(y_bi[:, 2] - V_bi_ex) / V_bi_ex))

    # T=T* 近似の誤差（時間ごと）
    pi_approx_rel = np.abs(V_pi_f_tot - V_pi_c_tot) / V_pi_f_tot
    imp_approx_rel = np.abs(y_imp_f[:, 2] - y_imp_c[:, 1]) / y_imp_f[:, 2]
    imp_exact_chk = float(np.max(np.abs(y_imp_c[:, 1] - V_imp_ex) / V_imp_ex))

    def at_time(t_arr: np.ndarray, v_arr: np.ndarray, t_val: float) -> float:
        idx = int(round(t_val / h))
        return float(v_arr[idx])

    step_diff_rt = float(np.max(np.abs(y_rt[:, 2] - y_rt_h2[::2, 2]) / y_rt[:, 2]))
    step_diff_pi = float(np.max(np.abs(V_pi_f_tot - V_pi_f_tot_h2) / V_pi_f_tot))
    step_diff_imp = float(np.max(np.abs(y_imp_f[:, 2] - y_imp_f_h2[::2, 2]) / y_imp_f[:, 2]))

    c3a = err_rt < 1.0e-6
    c3b = err_pi_c < 1.0e-6
    c3c = err_bi < 1.0e-6
    c3d = (at_time(ts, imp_approx_rel, 1.0) < 0.05) and (
        at_time(ts, imp_approx_rel, 10.0) > at_time(ts, imp_approx_rel, 1.0)
    )
    c3e = max(step_diff_rt, step_diff_pi, step_diff_imp) < 1.0e-6

    return {
        "h": h,
        "CH_T_STAR": CH_T_STAR,
        "CH_I_STAR": CH_I_STAR,
        "CH_V_STAR": CH_V_STAR,
        "eps_imperfect": eps,
        "max_rel_err_rt_vs_exact": err_rt,
        "max_rel_err_pi_constT_vs_exact": err_pi_c,
        "max_rel_err_imp_constT_vs_exact": imp_exact_chk,
        "max_rel_err_bi_vs_exact": err_bi,
        "pi_constT_rel_err_at_days": {
            str(d): at_time(ts, pi_approx_rel, float(d)) for d in (1, 2, 5, 10, 14)
        },
        "imp_constT_rel_err_at_days": {
            str(d): at_time(ts, imp_approx_rel, float(d)) for d in (1, 2, 5, 10, 14)
        },
        "T_ratio_at_days_imp": {
            str(d): at_time(ts, y_imp_f[:, 0] / CH_T_STAR, float(d)) for d in (1, 2, 5, 10, 14)
        },
        "step_half_max_rel_diff": {
            "rt": step_diff_rt, "pi_full": step_diff_pi, "imp_full": step_diff_imp
        },
        "checks": {"C3a": bool(c3a), "C3b": bool(c3b), "C3c": bool(c3c), "C3d": bool(c3d), "C3e": bool(c3e)},
        "arrays": {
            "t": ts, "V_rt": y_rt[:, 2], "V_pi_c": V_pi_c_tot, "V_pi_f": V_pi_f_tot,
            "V_imp_c": y_imp_c[:, 1], "V_imp_f": y_imp_f[:, 2],
            "t_bi": ts_bi, "V_bi": y_bi[:, 2],
        },
    }


# ---------------------------------------------------------------------------
# 実験(iv): 確率的絶滅（線形出生死滅過程の埋め込みランダムウォーク）
# ---------------------------------------------------------------------------
def exp4_stochastic() -> dict:
    """I_0 = 1 から出発し、出生率 R_0 * delta、死亡率 delta の過程で
    吸収壁 0 に達する確率を、十分に高い壁 M_cap = 200 への到達と比較して推定する。
    (1/R_0)^{200} <= 2^{-200} < 10^{-60} なので打ち切り誤差は無視できる。
    """
    m_cap = 200
    results = {}
    all_ok = True
    for r0 in ST_R0_LIST:
        p_up = r0 / (1.0 + r0)
        q_th = 1.0 / r0
        se_th = math.sqrt(q_th * (1.0 - q_th) / ST_N_REP)
        per_seed = []
        for seed in ST_SEEDS:
            rng = np.random.default_rng(seed + int(round(100 * r0)))
            pos = np.ones(ST_N_REP, dtype=np.int32)
            active = np.ones(ST_N_REP, dtype=bool)
            while np.any(active):
                idx = np.flatnonzero(active)
                steps = np.where(rng.random(len(idx)) < p_up, 1, -1)
                new_pos = pos[idx] + steps
                pos[idx] = new_pos
                done = (new_pos == 0) | (new_pos >= m_cap)
                active[idx[done]] = False
            q_hat = float(np.mean(pos == 0))
            diff = abs(q_hat - q_th)
            ok = diff <= 3.0 * se_th
            all_ok = all_ok and ok
            per_seed.append({
                "seed": seed, "q_hat": q_hat, "diff": diff,
                "z_score": diff / se_th, "pass": bool(ok),
            })
        results[str(r0)] = {
            "R0": r0, "q_theory": q_th, "se_theory": se_th,
            "tol_3se": 3.0 * se_th, "seeds": per_seed,
        }
    return {"N_rep": ST_N_REP, "m_cap": m_cap, "by_R0": results, "checks": {"C4": bool(all_ok)}}


# ---------------------------------------------------------------------------
# 図の生成（4枚）
# ---------------------------------------------------------------------------
def make_figures(e1: dict, e2: dict, e3: dict) -> None:
    # 図1: 標的細胞制限モデルの時間変化（Vは対数目盛、説明用の模型計算）
    a1 = e1["arrays"]
    t = a1["t"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    ax = axes[0]
    ax.semilogy(t, a1["V"], color="#1F4E79", lw=2.0, label=r"ウイルス $V(t)$")
    ax.axvline(e1["t_peak_V"], color="#A12A2A", ls="--", lw=1.0,
               label=f"頂点 $t={e1['t_peak_V']:.1f}$ 日")
    ax.set_xlabel("時間 $t$（日）")
    ax.set_ylabel(r"ウイルス量 $V$（コピー/mL、対数目盛）")
    ax.set_title("(a) ウイルス量の時間変化（模型）")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower center", fontsize=8.5, frameon=True)

    ax = axes[1]
    ax.plot(t, a1["T"] / AC_T0, color="#2E6B30", lw=2.0, label=r"標的細胞 $T/T_0$")
    ax.plot(t, a1["I"] / AC_T0, color="#B35C00", lw=2.0, label=r"感染細胞 $I/T_0$")
    ax.axhline(1.0 / AC_R0, color="#555555", ls=":", lw=1.1, label=r"しきい値 $1/R_0$")
    ax.set_xlabel("時間 $t$（日）")
    ax.set_ylabel(r"初期標的細胞に対する比")
    ax.set_title("(b) 標的細胞と感染細胞の比")
    ax.set_ylim(-0.03, 1.05)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="center right", fontsize=8.5, frameon=True)

    fig.tight_layout()
    fig.savefig(FIGS / "fig_ch05_opening.pdf")
    plt.close(fig)

    # 図2: R_0 を変えたときのウイルス量曲線と T_inf/T_0
    r0_curves = a1["r0_curves"]
    colors = {0.8: "#555555", 1.5: "#2E6B30", 3.0: "#1F4E79", 5.0: "#A12A2A"}
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    ax = axes[0]
    for r0, d in r0_curves.items():
        ax.semilogy(d["t"], d["V"], color=colors[r0], lw=1.8, label=f"$R_0={r0}$")
    ax.set_xlabel("時間 $t$（日）")
    ax.set_ylabel(r"ウイルス量 $V$（コピー/mL、対数目盛）")
    ax.set_title(r"(a) $R_0$ によるウイルス量曲線の違い")
    ax.set_ylim(1e-2, 1e8)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)

    ax = axes[1]
    r0_grid = np.linspace(1.001, 6.0, 200)
    tinf_grid = [
        final_size_theory(r, AC_T0, 0.0, 0.0 + 1e-6, r * AC_C * AC_DELTA / (AC_P * AC_T0), AC_C) / AC_T0
        for r in r0_grid
    ]
    ax.plot(r0_grid, tinf_grid, color="#1F4E79", lw=2.0, label=r"最終残存比 $T_\infty/T_0$")
    ax.plot(r0_grid, 1.0 / r0_grid, color="#555555", ls="--", lw=1.2, label=r"しきい値 $1/R_0$")
    for r0 in (1.5, 3.0, 5.0):
        ax.plot(r0, r0_curves[r0]["T_inf_frac_th"], "o", color=colors[r0], ms=5.5)
    ax.set_xlabel(r"基本再生産数 $R_0$")
    ax.set_ylabel(r"標的細胞の比")
    ax.set_title(r"(b) $T_\infty/T_0$ としきい値 $1/R_0$（行き過ぎ）")
    ax.set_xlim(1.0, 6.0)
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)

    fig.tight_layout()
    fig.savefig(FIGS / "fig_ch05_r0.pdf")
    plt.close(fig)

    # 図3: 識別できない2組のパラメータ（V は一致、T は10倍違う）
    a2 = e2["arrays"]
    t2 = a2["t"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5))
    ax = axes[0]
    ax.semilogy(t2, a2["V_orig"], color="#1F4E79", lw=2.4, label=r"組A: $(T_0,p)=(10^6,\,10)$")
    ax.semilogy(t2, a2["V_scaled"], color="#A12A2A", lw=1.6, ls="--",
                label=r"組B: $(T_0,p)=(10^5,\,100)$")
    ax.semilogy(t2, a2["V_ctrl"], color="#555555", lw=1.3, ls=":",
                label=r"対照: $\beta$ のみ$10$倍")
    ax.set_xlabel("時間 $t$（日）")
    ax.set_ylabel(r"ウイルス量 $V$（コピー/mL、対数目盛）")
    ax.set_title(r"(a) 観測される $V(t)$（組Aと組Bは一致）")
    ax.set_ylim(1e-1, 1e8)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True)

    ax = axes[1]
    ax.semilogy(t2, a2["T_orig"], color="#1F4E79", lw=2.2, label=r"組A: $T(t)$（$T_0=10^6$）")
    ax.semilogy(t2, a2["T_scaled"], color="#A12A2A", lw=2.0, ls="--",
                label=r"組B: $T(t)$（$T_0=10^5$）")
    ax.set_xlabel("時間 $t$（日）")
    ax.set_ylabel(r"標的細胞 $T$（個/mL、対数目盛）")
    ax.set_title(r"(b) 観測できない $T(t)$（常に10倍違う）")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower left", fontsize=8.5, frameon=True)

    fig.tight_layout()
    fig.savefig(FIGS / "fig_ch05_ident.pdf")
    plt.close(fig)

    # 図4: 治療下の減衰（1相性 RT/PI と 2相性）
    a3 = e3["arrays"]
    t3 = a3["t"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    ax = axes[0]
    ax.semilogy(t3, a3["V_rt"] / CH_V_STAR, color="#1F4E79", lw=2.0,
                label=r"逆転写阻害（$\varepsilon=1$）")
    ax.semilogy(t3, a3["V_pi_c"] / CH_V_STAR, color="#A12A2A", lw=1.8, ls="--",
                label=r"プロテアーゼ阻害（$T=T^*$近似）")
    ax.semilogy(t3, a3["V_imp_f"] / CH_V_STAR, color="#B35C00", lw=1.8, ls="-.",
                label=r"逆転写阻害（$\varepsilon=0.8$、全系）")
    ax.semilogy(t3, np.exp(-CH_DELTA * t3), color="#555555", lw=1.1, ls=":",
                label=r"傾き $-\delta$ の参照線")
    ax.set_xlabel("治療開始後の時間 $t$（日）")
    ax.set_ylabel(r"正規化ウイルス量 $V(t)/V^*$（対数目盛）")
    ax.set_title("(a) 薬の作用と不完全阻止による減衰の違い")
    ax.set_xlim(0, 10)
    ax.set_ylim(5e-3, 1.3)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower left", fontsize=7.8, frameon=True)

    ax = axes[1]
    tbi = a3["t_bi"]
    ax.semilogy(tbi, a3["V_bi"] / BI_V0, color="#1F4E79", lw=2.1,
                label=r"2相性モデル（短寿命$99\%$・長寿命$1\%$）")
    ax.semilogy(tbi, BI_FRAC_SHORT * np.exp(-BI_DELTA * tbi), color="#2E6B30", lw=1.3, ls="--",
                label=r"第1相成分 $\propto e^{-\delta t}$")
    ax.semilogy(tbi, (1.0 - BI_FRAC_SHORT) * np.exp(-BI_MU_M * tbi), color="#B35C00", lw=1.3, ls=":",
                label=r"第2相成分 $\propto e^{-\mu_M t}$")
    ax.set_xlabel("治療開始後の時間 $t$（日）")
    ax.set_ylabel(r"正規化ウイルス量 $V(t)/V_0$（対数目盛）")
    ax.set_title(r"(b) 2相性の減衰（$\delta=0.5$、$\mu_M=0.05$）")
    ax.set_ylim(1e-4, 1.3)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper right", fontsize=7.8, frameon=True)

    fig.tight_layout()
    fig.savefig(FIGS / "fig_ch05_therapy.pdf")
    plt.close(fig)


def strip_arrays(d: dict) -> dict:
    return {k: v for k, v in d.items() if k != "arrays"}


def main() -> None:
    t0 = time.time()
    e1 = exp1_acute()
    e2 = exp2_ident()
    e3 = exp3_therapy()
    e4 = exp4_stochastic()
    make_figures(e1, e2, e3)
    elapsed = time.time() - t0

    summary = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "elapsed_sec": round(elapsed, 2),
        "exp1_acute": strip_arrays(e1),
        "exp2_ident": strip_arrays(e2),
        "exp3_therapy": strip_arrays(e3),
        "exp4_stochastic": e4,
        "all_pass": bool(
            all(e1["checks"].values())
            and all(e2["checks"].values())
            and all(e3["checks"].values())
            and all(e4["checks"].values())
        ),
    }
    RESULTS_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"elapsed: {elapsed:.2f}s  all_pass: {summary['all_pass']}")
    print("exp1 checks:", e1["checks"],
          f"lam_th={e1['lambda_plus_theory']:.6f} fit={e1['lambda_fit_num']:.6f} err={e1['lambda_rel_err']:.4f}",
          f"T_inf={e1['T_inf_frac_theory']:.6f} num={e1['T_end_frac_num']:.6f} peak_t={e1['t_peak_V']:.2f} V_peak={e1['V_peak']:.3e}")
    print("exp2 checks:", e2["checks"],
          f"V_rel={e2['max_V_rel_err']:.3e} T_diff={e2['max_T_rel_diff']:.4f} ctrl={e2['max_V_ctrl_rel_diff']:.4f}")
    print("exp3 checks:", e3["checks"],
          f"rt={e3['max_rel_err_rt_vs_exact']:.2e} pi={e3['max_rel_err_pi_constT_vs_exact']:.2e} bi={e3['max_rel_err_bi_vs_exact']:.2e}",
          "imp_approx_err:", {k: round(v, 4) for k, v in e3["imp_constT_rel_err_at_days"].items()})
    print("exp4 checks:", e4["checks"])
    for r0, info in e4["by_R0"].items():
        hats = [round(s["q_hat"], 4) for s in info["seeds"]]
        print(f"  R0={r0}: th={info['q_theory']:.4f} tol={info['tol_3se']:.4f} hats={hats}")
    if not summary["all_pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
