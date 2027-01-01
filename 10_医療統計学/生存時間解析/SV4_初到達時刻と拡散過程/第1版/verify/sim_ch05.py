"""SV4 第5章「準定常分布とハザードの長時間挙動」の数値実験と図生成スクリプト。

目的:
  (i) 区間 (0, 1) のブラウン運動（σ=1）について、固有関数展開の打ち切りと
      フォッカープランク前進方程式の差分法（クランク・ニコルソン法）の2通りでハザードを計算し、
      両端吸収・片側反射それぞれで |λ(t)-ν_1| の片対数傾きと条件つき分布誤差の片対数傾きを検証する。
  (ii) 半直線 (0, ∞) のドリフトつきブラウン運動（μ=1, σ=1, x0=1, 0で吸収）について、
       逆ガウス分布の閉じた式から λ(t) - μ^2/(2σ^2) を計算し、
       両対数傾き -1 と前因子 3/2 への収束を検証する。
  (iii) 半直線 (0, ∞) の OU 過程（θ=1, σ=1, x0=1, 0で吸収）について、
        前進方程式の差分法（領域を [0, R] で打ち切り）でハザードを計算し、
        厳密解（SV4 定理4.8）および主固有値 ν_1 = θ との一致と、
        片対数傾き -(ν_2 - ν_1) = -2θ を検証する。

【事前登録】（実行前に固定し、結果を見た後に変更しない）
- 乱数: 不使用（決定論的な固有関数展開・閉じた式・差分法のみ）。
  ただし共通規約に従い SEED = 20270105 を定数として記録する。
- 環境: Python 3 + NumPy + SciPy。
- (i) 両端吸収 (0, 1), σ=1:
  - 固有展開打ち切り K=120 項。前進差分 N=200（細格子 N=400）、dt=5e-4。
  - 比較区間: t ∈ [0.05, 0.30]（x0=0.25 と x0=0.50）。
  - 基準 (I-a): 差分法（N=400）と固有展開のハザードの最大相対差 < 0.005（t ∈ [0.05, 0.30]）。
  - 基準 (I-b): 格子細分化（N=200 vs N=400）のハザードの最大相対差 < 0.005。
  - 基準 (I-c): 偶モード c_2=0 のため、x0=0.25 と x0=0.50 の両方で
    |λ(t)-ν_1| の片対数傾き（t ∈ [0.10, 0.25]）が -(ν_3 - ν_1) = -4π^2 の相対誤差 2% 以内。
  - 基準 (I-d): x0=0.25 の条件つき分布誤差 |P(X_t < 0.5 | T>t) - 0.5| の
    片対数傾き（t ∈ [0.20, 0.60]）が -(ν_2 - ν_1) = -3π^2/2 の相対誤差 2% 以内。
- (i') 0反射・1吸収 (0, 1), σ=1:
  - 固有展開 K=120 項。x0=0.1（c_2 φ_2(x0) ≠ 0）と x0=1/3（φ_2(1/3)=0）。
  - 基準 (I'-a): x0=0.1 の |λ(t)-ν_1| の片対数傾き（t ∈ [0.30, 0.80]）が
    -(ν_2 - ν_1) = -π^2 の相対誤差 2% 以内。
  - 基準 (I'-b): x0=1/3 の |λ(t)-ν_1| の片対数傾き（t ∈ [0.15, 0.35]）が
    -(ν_3 - ν_1) = -3π^2 の相対誤差 2% 以内。
- (ii) 半直線ドリフトつきブラウン運動 μ=1, σ=1, x0=1:
  - 評価区間: t ∈ [20, 200]（対数等間隔 200 点）。
  - 基準 (II-a): log(λ(t) - 1/2) vs log(t) の最小二乗傾きが -1.0 ± 0.05。
  - 基準 (II-b): t=200 で t*(λ(t) - 1/2) が 1.5 ± 0.05。
- (iii) 半直線 OU 過程 θ=1, σ=1, x0=1, R=6.0:
  - 前進差分（Chang-Cooper 重み付きでなく、保存形中心差分 + CN）: N=300（細格子 N=600）, dt=2e-3。
  - 初期条件は平滑化不要のため時刻 t_init=0.25 の厳密生存密度ではなく、
    t=0 の狭ガウス分布 (σ_0 = 0.03) を x0=1 に置くか、厳密遷移密度（鏡像法）で t_init=0.20 から始める。
    ここでは厳密遷移密度（t_init=0.20）から前進させて初期の δ 関数誤差を避ける。
  - 評価区間: t ∈ [0.5, 2.5]。
  - 基準 (III-a): 差分法（N=600）と厳密解（SV4 定理4.8）のハザード最大相対差 < 0.01（t ∈ [0.5, 2.5]）。
  - 基準 (III-b): 格子細分化（N=300 vs N=600）のハザード最大相対差 < 0.01。
  - 基準 (III-c): 厳密解と差分法の両方で |λ(t)-1| の片対数傾き（t ∈ [1.0, 2.5]）が
    -(ν_2 - ν_1) = -2.0 の相対誤差 3% 以内。
- 失敗条件: 上記基準のどれか1つでも外れたら FAIL として終了コード 1 を返す。
"""
import json
import math
import pathlib
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import solve_banded
from scipy.special import erfc

# 日本語フォント設定
plt.rcParams["font.family"] = ["Yu Gothic", "MS Gothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SEED = 20270105
HERE = pathlib.Path(__file__).resolve().parent
FIGS = HERE.parent / "figs"
FIGS.mkdir(exist_ok=True)
OUT_JSON = HERE / "sim_ch05_results.json"

# 色（プリアンブルと合わせる）
BKBLUE = "#1F4E79"
BKGREEN = "#2E6B30"
BKRED = "#A12A2A"
BKORANGE = "#B35C00"
BKPURPLE = "#5B3A8C"
BKGRAY = "#555555"


def norm_cdf(z):
    return 0.5 * erfc(-np.asarray(z) / math.sqrt(2.0))


def norm_pdf(z):
    z = np.asarray(z)
    return np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


# ---------- (i) 区間 (0, 1) 両端吸収ブラウン運動 ----------
def bm_abs_series(t, x0, K=120):
    """両端吸収 (0,1), σ=1 の生存確率 S(t), 密度 f(t), ハザード λ(t)"""
    t = np.asarray(t, dtype=float)
    k = np.arange(0, K)
    n = 2 * k + 1
    nu = 0.5 * (n * math.pi) ** 2
    coef = (4.0 / (n * math.pi)) * np.sin(n * math.pi * x0)
    E = np.exp(-t[:, None] * nu[None, :])
    S = E @ coef
    f = E @ (coef * nu)
    return S, f, f / S


def bm_abs_cond_left(t, x0, K=120):
    """P_{x0}(X_t < 0.5 | T > t) を固有展開で計算"""
    t = np.asarray(t, dtype=float)
    n = np.arange(1, K + 1)
    nu = 0.5 * (n * math.pi) ** 2
    phi_x = np.sqrt(2.0) * np.sin(n * math.pi * x0)
    # ∫_0^{1/2} √2 sin(nπy) dy = √2 (1 - cos(nπ/2)) / (nπ)
    int_half = math.sqrt(2.0) * (1.0 - np.cos(0.5 * n * math.pi)) / (n * math.pi)
    int_full = math.sqrt(2.0) * (1.0 - (-1.0) ** n) / (n * math.pi)
    E = np.exp(-t[:, None] * nu[None, :])
    num = E @ (phi_x * int_half)
    den = E @ (phi_x * int_full)
    return num / den


def bm_abs_cn(t_eval, x0, N=400, dt=5e-4):
    """両端吸収 (0,1), σ=1 のフォッカープランク方程式 ∂_t q = (1/2) ∂_xx q を
    クランク・ニコルソン法で解く。初期時刻は t0=0.02 の鏡像法厳密密度で与える。"""
    dx = 1.0 / N
    x = np.linspace(dx, 1.0 - dx, N - 1)  # 内点のみ（端点は q=0）
    M = N - 1
    t0 = 0.02
    # 鏡像法で t0 での厳密密度（±6 周期で機械精度）
    q = np.zeros_like(x)
    for m in range(-6, 7):
        q += np.exp(-0.5 * ((x - x0 - 2 * m) / math.sqrt(t0)) ** 2)
        q -= np.exp(-0.5 * ((x + x0 - 2 * m) / math.sqrt(t0)) ** 2)
    q /= math.sqrt(2.0 * math.pi * t0)

    r = 0.5 * dt / (2.0 * dx * dx)  # (1/2) * (dt/2) / dx^2
    # (I - r A) q^{n+1} = (I + r A) q^n, A = tridiag(1, -2, 1)
    ab = np.zeros((3, M))
    ab[0, 1:] = -r
    ab[1, :] = 1.0 + 2.0 * r
    ab[2, :-1] = -r

    t_max = float(np.max(t_eval))
    n_steps = int(round((t_max - t0) / dt))
    idx_map = {}
    for i, tv in enumerate(t_eval):
        step = int(round((tv - t0) / dt))
        idx_map.setdefault(step, []).append(i)

    def trapz_q(qv):
        # 端点は 0 なので dx * sum(q)
        return float(np.sum(qv) * dx)

    def flux_out(qv):
        # 両端流出流: J(1) - J(0) = -(1/2) q'(1) + (1/2) q'(0)
        # 2次片側差分: q'(0) ≈ (4 q1 - q2)/(2 dx), -q'(1) ≈ (4 q_{M} - q_{M-1})/(2 dx)
        qp0 = (4.0 * qv[0] - qv[1]) / (2.0 * dx)
        mqp1 = (4.0 * qv[-1] - qv[-2]) / (2.0 * dx)
        return 0.5 * (qp0 + mqp1)

    S_out = np.zeros(len(t_eval))
    f_out = np.zeros(len(t_eval))
    if 0 in idx_map:
        sv, fv = trapz_q(q), flux_out(q)
        for i in idx_map[0]:
            S_out[i], f_out[i] = sv, fv

    for step in range(1, n_steps + 1):
        rhs = (1.0 - 2.0 * r) * q
        rhs[:-1] += r * q[1:]
        rhs[1:] += r * q[:-1]
        q = solve_banded((1, 1), ab, rhs)
        if step in idx_map:
            sv, fv = trapz_q(q), flux_out(q)
            for i in idx_map[step]:
                S_out[i], f_out[i] = sv, fv
    return S_out, f_out, f_out / S_out


# ---------- (i') 区間 (0, 1) 0反射・1吸収ブラウン運動 ----------
def bm_refabs_series(t, x0, K=120):
    t = np.asarray(t, dtype=float)
    k = np.arange(1, K + 1)
    omega = (2 * k - 1) * math.pi / 2.0
    nu = 0.5 * omega ** 2
    coef = (2.0 * ((-1) ** (k - 1)) / omega) * np.cos(omega * x0)
    E = np.exp(-t[:, None] * nu[None, :])
    S = E @ coef
    f = E @ (coef * nu)
    return S, f, f / S


# ---------- (ii) 半直線ドリフトつきブラウン運動 ----------
def ig_hazard(t, x0=1.0, mu=1.0, sigma=1.0):
    t = np.asarray(t, dtype=float)
    log_f = (math.log(x0) - math.log(sigma) - 0.5 * math.log(2.0 * math.pi)
             - 1.5 * np.log(t) - (x0 - mu * t) ** 2 / (2.0 * sigma * sigma * t))
    z1 = (x0 - mu * t) / (sigma * np.sqrt(t))
    z2 = (-x0 - mu * t) / (sigma * np.sqrt(t))
    # 数値安定な形: S = Φ(z1) - exp(2μx0/σ²) Φ(z2)
    # ここでは exp(2μx0/σ² - z2²/2) = exp(-z1²/2) を用いる
    # erfcx を使うと大 t でも桁落ちゼロ
    from scipy.special import erfcx
    # Φ(-u) = 0.5 * erfc(u/√2) = 0.5 * exp(-u²/2) * erfcx(u/√2)
    u1 = -z1  # > 0 for large t
    u2 = -z2  # > 0
    # z1^2 = (-u1)^2, and 2μx0/σ² - u2²/2 = -u1²/2
    S = 0.5 * np.exp(-0.5 * u1 * u1) * (erfcx(u1 / math.sqrt(2.0)) - erfcx(u2 / math.sqrt(2.0)))
    f = np.exp(log_f)
    return f / S


# ---------- (iii) 半直線 OU 過程（0で吸収） ----------
def ou_exact_hazard(t, x0=1.0, theta=1.0, sigma=1.0):
    t = np.asarray(t, dtype=float)
    s = sigma * sigma * (np.exp(2.0 * theta * t) - 1.0) / (2.0 * theta)
    z = x0 / np.sqrt(s)
    S = 2.0 * norm_cdf(z) - 1.0
    f = (x0 * sigma * sigma * np.exp(2.0 * theta * t) / (s ** 1.5)) * norm_pdf(z)
    return S, f, f / S


def ou_cn(t_eval, x0=1.0, theta=1.0, sigma=1.0, R=6.0, N=600, dt=2e-3):
    """0吸収 OU 過程の前進方程式 ∂_t q = ∂_x(θ x q) + (σ²/2) ∂_xx q を
    [0, R] 上でクランク・ニコルソン法（中心差分）で解く。
    t0 = 0.20 での厳密遷移密度（鏡像法）を初期値とする。"""
    dx = R / N
    x = np.linspace(dx, R - dx, N - 1)
    M = N - 1
    t0 = 0.20
    # 鏡像法で厳密遷移密度: Y_t = e^{θt} X_t = x0 + M_t, Var(M_t)=s(t0)
    s0 = sigma * sigma * (math.exp(2.0 * theta * t0) - 1.0) / (2.0 * theta)
    e0 = math.exp(theta * t0)
    q = (e0 / math.sqrt(2.0 * math.pi * s0)) * (
        np.exp(-0.5 * ((e0 * x - x0) ** 2) / s0)
        - np.exp(-0.5 * ((e0 * x + x0) ** 2) / s0)
    )

    # 作用素 (L* q)_i = θ q_i + θ x_i (q_{i+1}-q_{i-1})/(2dx) + (σ²/2)(q_{i+1}-2q_i+q_{i-1})/dx²
    # 保存形: [θ x_{i+1/2} (q_{i+1}+q_i)/2 - θ x_{i-1/2}(q_i+q_{i-1})/2]/dx + (σ²/2)(q_{i+1}-2q_i+q_{i-1})/dx²
    D = 0.5 * sigma * sigma
    xm = x - 0.5 * dx
    xp = x + 0.5 * dx
    sub = -0.5 * theta * xm / dx + D / (dx * dx)   # q_{i-1} の係数
    dia = 0.5 * theta * (xp - xm) / dx - 2.0 * D / (dx * dx)  # q_i の係数
    sup = 0.5 * theta * xp / dx + D / (dx * dx)    # q_{i+1} の係数

    # (I - (dt/2) L*) q^{n+1} = (I + (dt/2) L*) q^n
    hdt = 0.5 * dt
    ab = np.zeros((3, M))
    ab[0, 1:] = -hdt * sup[:-1]
    ab[1, :] = 1.0 - hdt * dia
    ab[2, :-1] = -hdt * sub[1:]

    t_max = float(np.max(t_eval))
    n_steps = int(round((t_max - t0) / dt))
    idx_map = {}
    for i, tv in enumerate(t_eval):
        step = int(round((tv - t0) / dt))
        idx_map.setdefault(step, []).append(i)

    def surv_and_flux(qv):
        S = float(np.sum(qv) * dx)
        qp0 = (4.0 * qv[0] - qv[1]) / (2.0 * dx)
        f = D * qp0
        return S, f

    S_out = np.zeros(len(t_eval))
    f_out = np.zeros(len(t_eval))
    if 0 in idx_map:
        sv, fv = surv_and_flux(q)
        for i in idx_map[0]:
            S_out[i], f_out[i] = sv, fv

    for step in range(1, n_steps + 1):
        rhs = (1.0 + hdt * dia) * q
        rhs[:-1] += hdt * sup[:-1] * q[1:]
        rhs[1:] += hdt * sub[1:] * q[:-1]
        q = solve_banded((1, 1), ab, rhs)
        if step in idx_map:
            sv, fv = surv_and_flux(q)
            for i in idx_map[step]:
                S_out[i], f_out[i] = sv, fv
    return S_out, f_out, f_out / S_out


def ols_slope(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    xm = x - x.mean()
    return float(np.dot(xm, y - y.mean()) / np.dot(xm, xm))


def main():
    t_start = time.time()
    results = {"seed": SEED, "checks": {}}
    all_ok = True

    def record(name, ok, detail):
        nonlocal all_ok
        results["checks"][name] = {"pass": bool(ok), "detail": detail}
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name}: {detail}")
        if not ok:
            all_ok = False

    # === (i) 両端吸収 (0, 1) BM ===
    nu1_bm = 0.5 * math.pi ** 2
    nu2_bm = 2.0 * math.pi ** 2
    nu3_bm = 4.5 * math.pi ** 2
    t_grid_bm = np.linspace(0.05, 0.30, 51)
    _, _, lam_ser_25 = bm_abs_series(t_grid_bm, 0.25)
    _, _, lam_ser_50 = bm_abs_series(t_grid_bm, 0.50)
    _, _, lam_cn200_25 = bm_abs_cn(t_grid_bm, 0.25, N=200, dt=5e-4)
    _, _, lam_cn400_25 = bm_abs_cn(t_grid_bm, 0.25, N=400, dt=5e-4)
    _, _, lam_cn400_50 = bm_abs_cn(t_grid_bm, 0.50, N=400, dt=5e-4)

    rel_diff_ser_cn = float(max(
        np.max(np.abs(lam_cn400_25 - lam_ser_25) / lam_ser_25),
        np.max(np.abs(lam_cn400_50 - lam_ser_50) / lam_ser_50),
    ))
    rel_diff_grid_bm = float(np.max(np.abs(lam_cn200_25 - lam_cn400_25) / lam_cn400_25))
    record("I-a", rel_diff_ser_cn < 0.005, f"max rel diff CN400 vs series = {rel_diff_ser_cn:.3e} (tol 5e-3)")
    record("I-b", rel_diff_grid_bm < 0.005, f"max rel diff CN200 vs CN400 = {rel_diff_grid_bm:.3e} (tol 5e-3)")

    t_sl = np.linspace(0.10, 0.25, 31)
    _, _, l25 = bm_abs_series(t_sl, 0.25)
    _, _, l50 = bm_abs_series(t_sl, 0.50)
    slope_25 = ols_slope(t_sl, np.log(np.abs(l25 - nu1_bm)))
    slope_50 = ols_slope(t_sl, np.log(np.abs(l50 - nu1_bm)))
    target_31 = -(nu3_bm - nu1_bm)
    err_31 = max(abs(slope_25 - target_31), abs(slope_50 - target_31)) / abs(target_31)
    record("I-c", err_31 < 0.02, f"slope_25={slope_25:.4f}, slope_50={slope_50:.4f}, target={target_31:.4f}, rel_err={err_31:.4f}")

    t_dist = np.linspace(0.20, 0.60, 41)
    p_left_25 = bm_abs_cond_left(t_dist, 0.25)
    slope_dist_25 = ols_slope(t_dist, np.log(np.abs(p_left_25 - 0.5)))
    target_21 = -(nu2_bm - nu1_bm)
    err_21 = abs(slope_dist_25 - target_21) / abs(target_21)
    record("I-d", err_21 < 0.02, f"dist slope_25={slope_dist_25:.4f}, target={target_21:.4f}, rel_err={err_21:.4f}")

    # === (i') 0反射・1吸収 (0, 1) BM ===
    nu1_ra = math.pi ** 2 / 8.0
    nu2_ra = 9.0 * math.pi ** 2 / 8.0
    nu3_ra = 25.0 * math.pi ** 2 / 8.0
    t_ra1 = np.linspace(0.30, 0.80, 51)
    _, _, lra_10 = bm_refabs_series(t_ra1, 0.1)
    slope_ra_10 = ols_slope(t_ra1, np.log(np.abs(lra_10 - nu1_ra)))
    tgt_ra_21 = -(nu2_ra - nu1_ra)
    err_ra_21 = abs(slope_ra_10 - tgt_ra_21) / abs(tgt_ra_21)
    record("I'-a", err_ra_21 < 0.02, f"slope_0.1={slope_ra_10:.4f}, target={tgt_ra_21:.4f}, rel_err={err_ra_21:.4f}")

    t_ra2 = np.linspace(0.15, 0.35, 41)
    _, _, lra_33 = bm_refabs_series(t_ra2, 1.0 / 3.0)
    slope_ra_33 = ols_slope(t_ra2, np.log(np.abs(lra_33 - nu1_ra)))
    tgt_ra_31 = -(nu3_ra - nu1_ra)
    err_ra_31 = abs(slope_ra_33 - tgt_ra_31) / abs(tgt_ra_31)
    record("I'-b", err_ra_31 < 0.02, f"slope_1/3={slope_ra_33:.4f}, target={tgt_ra_31:.4f}, rel_err={err_ra_31:.4f}")

    # === (ii) 半直線ドリフトつき BM (μ=1, σ=1, x0=1) ===
    t_ig = np.logspace(math.log10(20.0), math.log10(200.0), 200)
    lam_ig = ig_hazard(t_ig, x0=1.0, mu=1.0, sigma=1.0)
    diff_ig = lam_ig - 0.5
    slope_ig = ols_slope(np.log(t_ig), np.log(diff_ig))
    pref_ig_200 = float(t_ig[-1] * diff_ig[-1])
    record("II-a", abs(slope_ig + 1.0) < 0.05, f"log-log slope={slope_ig:.5f} (target -1.0 ± 0.05)")
    record("II-b", abs(pref_ig_200 - 1.5) < 0.05, f"t*(lam-0.5) at t=200 = {pref_ig_200:.5f} (target 1.5 ± 0.05)")

    # === (iii) 半直線 OU (θ=1, σ=1, x0=1, R=6.0) ===
    t_ou = np.linspace(0.5, 2.5, 41)
    _, _, lam_ou_ex = ou_exact_hazard(t_ou, x0=1.0, theta=1.0, sigma=1.0)
    _, _, lam_ou_300 = ou_cn(t_ou, x0=1.0, theta=1.0, sigma=1.0, R=6.0, N=300, dt=2e-3)
    _, _, lam_ou_600 = ou_cn(t_ou, x0=1.0, theta=1.0, sigma=1.0, R=6.0, N=600, dt=2e-3)
    rel_diff_ou_ex = float(np.max(np.abs(lam_ou_600 - lam_ou_ex) / lam_ou_ex))
    rel_diff_ou_grid = float(np.max(np.abs(lam_ou_300 - lam_ou_600) / lam_ou_600))
    record("III-a", rel_diff_ou_ex < 0.01, f"max rel diff CN600 vs exact = {rel_diff_ou_ex:.3e} (tol 1e-2)")
    record("III-b", rel_diff_ou_grid < 0.01, f"max rel diff CN300 vs CN600 = {rel_diff_ou_grid:.3e} (tol 1e-2)")

    mask_ou = t_ou >= 1.0
    slope_ou_ex = ols_slope(t_ou[mask_ou], np.log(np.abs(lam_ou_ex[mask_ou] - 1.0)))
    slope_ou_cn = ols_slope(t_ou[mask_ou], np.log(np.abs(lam_ou_600[mask_ou] - 1.0)))
    err_ou = max(abs(slope_ou_ex + 2.0), abs(slope_ou_cn + 2.0)) / 2.0
    record("III-c", err_ou < 0.03, f"slope_exact={slope_ou_ex:.4f}, slope_CN600={slope_ou_cn:.4f}, target=-2.0000, rel_err={err_ou:.4f}")

    # ========== 図1: 冒頭の図 ch05_opening.pdf ==========
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.3))
    t_open = np.linspace(0.015, 0.30, 300)
    # 0反射・1吸収の3集団（c_2≠0なので一般の出発点では傾き -(ν_2-ν_1)、x0=1/3 では -(ν_3-ν_1)）
    starts = [(0.05, r"$x_0=0.05$", BKBLUE, "-"),
              (1.0 / 3.0, r"$x_0=1/3$", BKGREEN, "--"),
              (0.75, r"$x_0=0.75$", BKORANGE, "-.")]
    ax = axes[0]
    for x0, lab, col, ls in starts:
        _, _, lv = bm_refabs_series(t_open, x0)
        ax.plot(t_open, lv, label=lab, color=col, ls=ls, lw=1.7)
    ax.axhline(nu1_ra, color=BKGRAY, ls=":", lw=1.2, label=r"$\nu_1=\pi^2/8$")
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$\lambda(t)$")
    ax.set_title(r"(a) ハザードの収束（$0$反射・$1$吸収BM）", fontsize=9.5)
    ax.set_ylim(0, 6.0)
    ax.legend(fontsize=7.5, frameon=True, loc="upper right", framealpha=0.9)
    ax.grid(alpha=0.25)

    ax = axes[1]
    t_log = np.linspace(0.06, 0.32, 200)
    for x0, lab, col, ls in starts:
        _, _, lv = bm_refabs_series(t_log, x0)
        ax.semilogy(t_log, np.abs(lv - nu1_ra), label=lab, color=col, ls=ls, lw=1.7)
    # 参照傾き
    tr1 = np.array([0.16, 0.30])
    ax.semilogy(tr1, 4.5 * np.exp(tgt_ra_21 * (tr1 - 0.16)), color="black", ls=":", lw=1.0)
    ax.text(0.215, 2.7, r"傾き $-(\nu_2-\nu_1)$", fontsize=7.5, rotation=-20)
    tr2 = np.array([0.12, 0.24])
    ax.semilogy(tr2, 1.2 * np.exp(tgt_ra_31 * (tr2 - 0.12)), color=BKRED, ls=":", lw=1.0)
    ax.text(0.145, 0.045, r"傾き $-(\nu_3-\nu_1)$", fontsize=7.2, rotation=-40, color=BKRED)
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$|\lambda(t)-\nu_1|$")
    ax.set_title(r"(b) 片対数プロット（模型の曲線）", fontsize=9.5)
    ax.set_ylim(1e-3, 15)
    ax.grid(alpha=0.25, which="both")
    fig.tight_layout()
    fig.savefig(FIGS / "ch05_opening.pdf", bbox_inches="tight")
    plt.close(fig)

    # ========== 図2: 準定常分布 vs Q過程の定常分布 ch05_qsd_vs_q.pdf ==========
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.1))
    ax = axes[0]
    y = np.linspace(0, 1, 300)
    pi_qs_bm = 0.5 * math.pi * np.sin(math.pi * y)
    pi_Q_bm = 2.0 * np.sin(math.pi * y) ** 2
    ax.plot(y, pi_qs_bm, color=BKBLUE, lw=1.8, label=r"準定常 $\pi_{\mathrm{qs}}(y)=\frac{\pi}{2}\sin(\pi y)$")
    ax.plot(y, pi_Q_bm, color=BKRED, ls="--", lw=1.8, label=r"$Q$過程 $\pi_Q(y)=2\sin^2(\pi y)$")
    ax.set_xlabel(r"$y$")
    ax.set_ylabel("密度")
    ax.set_title(r"(a) 区間$(0,1)$両端吸収BM", fontsize=9.5)
    ax.set_ylim(0, 2.65)
    ax.legend(fontsize=7.3, frameon=True, loc="upper center", framealpha=0.9)
    ax.grid(alpha=0.25)

    ax = axes[1]
    y = np.linspace(0, 4.0, 300)
    pi_qs_ou = 2.0 * y * np.exp(-y * y)
    pi_Q_ou = (4.0 / math.sqrt(math.pi)) * (y ** 2) * np.exp(-y * y)
    m_qs = math.sqrt(math.pi) / 2.0
    m_Q = 2.0 / math.sqrt(math.pi)
    ax.plot(y, pi_qs_ou, color=BKBLUE, lw=1.8, label=r"準定常 $\pi_{\mathrm{qs}}$（平均 $0.886$）")
    ax.plot(y, pi_Q_ou, color=BKRED, ls="--", lw=1.8, label=r"$Q$過程 $\pi_Q$（平均 $1.128$）")
    ax.axvline(m_qs, color=BKBLUE, ls=":", lw=1.0)
    ax.axvline(m_Q, color=BKRED, ls=":", lw=1.0)
    ax.set_xlabel(r"$y$")
    ax.set_ylabel("密度")
    ax.set_title(r"(b) 半直線OU過程（$\theta=\sigma=1$）", fontsize=9.5)
    ax.set_ylim(0, 1.12)
    ax.legend(fontsize=7.3, frameon=True, loc="upper right", framealpha=0.9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGS / "ch05_qsd_vs_q.pdf", bbox_inches="tight")
    plt.close(fig)

    # ========== 図3: ハザード収束の比較（片対数と両対数） ch05_conv_compare.pdf ==========
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2))
    ax = axes[0]
    t_ou_plot = np.linspace(0.5, 3.0, 200)
    _, _, l_ou_ex_p = ou_exact_hazard(t_ou_plot, 1.0, 1.0, 1.0)
    t_bm_plot = np.linspace(0.05, 0.30, 200)
    _, _, l_bm_ex_p = bm_abs_series(t_bm_plot, 0.25)
    t_ou_pts = np.linspace(0.5, 2.5, 11)
    _, _, l_ou_pts = ou_cn(t_ou_pts, 1.0, 1.0, 1.0, R=6.0, N=600, dt=2e-3)
    ax.semilogy(t_ou_plot, np.abs(l_ou_ex_p - 1.0), color=BKBLUE, lw=1.8, label=r"OU厳密解（傾き $-2$）")
    ax.semilogy(t_ou_pts, np.abs(l_ou_pts - 1.0), "o", color=BKBLUE, ms=4, mfc="none", label="OU差分（CN600）")
    t_ig_short = np.linspace(0.5, 3.0, 200)
    ax.semilogy(t_ig_short, ig_hazard(t_ig_short, 1.0, 1.0, 1.0) - 0.5, color=BKRED, ls="--", lw=1.8,
                label=r"半直線BM（$\mu=1$）")
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$|\lambda(t)-\lambda(\infty)|$")
    ax.set_title("(a) 片対数：指数収束 vs 代数収束", fontsize=9.5)
    ax.set_ylim(1e-3, 3.0)
    ax.legend(fontsize=7.3, frameon=True, loc="lower left", framealpha=0.9)
    ax.grid(alpha=0.25, which="both")

    ax = axes[1]
    t_ig_long = np.logspace(np.log10(2.0), np.log10(200.0), 200)
    d_ig_long = ig_hazard(t_ig_long, 1.0, 1.0, 1.0) - 0.5
    t_ou_long = np.linspace(0.5, 6.0, 200)
    _, _, l_ou_long = ou_exact_hazard(t_ou_long, 1.0, 1.0, 1.0)
    ax.loglog(t_ig_long, d_ig_long, color=BKRED, lw=1.8, label=r"半直線BM（$\mu=1$）")
    ax.loglog(t_ig_long, 1.5 / t_ig_long, color="black", ls=":", lw=1.3, label=r"$3/(2t)$（傾き $-1$）")
    mask_pos = np.abs(l_ou_long - 1.0) > 1e-6
    ax.loglog(t_ou_long[mask_pos], np.abs(l_ou_long[mask_pos] - 1.0), color=BKBLUE, ls="--", lw=1.6,
              label=r"OU（$\theta=1$）")
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$|\lambda(t)-\lambda(\infty)|$")
    ax.set_title("(b) 両対数：$1/t$ の漸近直線", fontsize=9.5)
    ax.set_ylim(1e-4, 2.0)
    ax.legend(fontsize=7.3, frameon=True, loc="lower left", framealpha=0.9)
    ax.grid(alpha=0.25, which="both")
    fig.tight_layout()
    fig.savefig(FIGS / "ch05_conv_compare.pdf", bbox_inches="tight")
    plt.close(fig)

    # 本文で使う代表値も記録
    results["values"] = {
        "bm_abs_nu1": nu1_bm,
        "bm_abs_nu2": nu2_bm,
        "bm_abs_nu3": nu3_bm,
        "bm_ra_nu1": nu1_ra,
        "bm_ra_nu2": nu2_ra,
        "bm_ra_nu3": nu3_ra,
        "slope_bm_abs_25": slope_25,
        "slope_bm_abs_50": slope_50,
        "slope_bm_abs_dist_25": slope_dist_25,
        "slope_bm_ra_10": slope_ra_10,
        "slope_bm_ra_33": slope_ra_33,
        "slope_ig": slope_ig,
        "pref_ig_200": pref_ig_200,
        "ig_t20": float(ig_hazard(20.0, 1.0, 1.0, 1.0)),
        "ig_t50": float(ig_hazard(50.0, 1.0, 1.0, 1.0)),
        "ig_t200": float(ig_hazard(200.0, 1.0, 1.0, 1.0)),
        "slope_ou_ex": slope_ou_ex,
        "slope_ou_cn": slope_ou_cn,
        "ou_mean_qs": m_qs,
        "ou_mean_Q": m_Q,
        "rel_diff_ser_cn": rel_diff_ser_cn,
        "rel_diff_grid_bm": rel_diff_grid_bm,
        "rel_diff_ou_ex": rel_diff_ou_ex,
        "rel_diff_ou_grid": rel_diff_ou_grid,
        "elapsed_sec": time.time() - t_start,
    }
    OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"elapsed: {results['values']['elapsed_sec']:.2f}s, all_ok={all_ok}")
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
