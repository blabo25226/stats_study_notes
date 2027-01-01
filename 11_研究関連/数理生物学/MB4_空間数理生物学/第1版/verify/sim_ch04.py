"""MB4 第4章「パターン選択と弱非線形解析」数値実験と図生成スクリプト。

【事前基準（実行前に固定。結果を見た後で変えない）】
対象方程式: 1次元スウィフト・ホーエンバーグ方程式
  u_t = eps * u - (1 + d_x^2)^2 u - u^3
  x in [0, 2*pi]（長さ L = 2*pi、周期境界条件）。
  許される波数は整数 k = 0, 1, 2, ... なので k = 1 が格子に乗り、
  eps in {0.01, 0.04, 0.09} では k = 1 のみが線形不安定になる（lambda(1)=eps>0, lambda(0)<= -0.91, lambda(k>=2)<= -8.91）。

数値解法: 周期境界の擬スペクトル法（空間）と半陰解法（時間、線形項を後退オイラーで陰的、3次項 -u^3 を陽的）:
  u_hat_k^{n+1} = (u_hat_k^n - dt * fft((u^n)^3)_k) / (1 - dt * lambda_k)
  ここで lambda_k = eps - (1 - k^2)^2。
  NumPy のみで計算する（図の描画のみ matplotlib を使用）。

初期条件・乱数:
  u(x_j, 0) = 0.01 * z_j,  z_j ~ i.i.d. N(0, 1)。
  乱数流れは np.random.SeedSequence(202704).spawn(3) による独立な 3 本（stream 0, 1, 2）。
  （比較する格子細分化チェックでは stream 0 の粗い格子の初期値をフーリエ補間で細かい格子に埋め込む。）

計算パラメータ:
  主実験: eps in {0.01, 0.04, 0.09}, N = 64, dt = 0.1,
          T = 2000 (eps=0.01), 500 (eps=0.04), 250 (eps=0.09)  （いずれも eps*T >= 20）。
  負の対照: eps = -0.05, N = 64, dt = 0.1, T = 100。
  細分化チェック: eps = 0.04, stream 0, T = 500 について
          基準 (N=64, dt=0.1) と (N=128, dt=0.05) を比較（あわせて (N=64, dt=0.05) も参考記録）。

合格の基準と失敗の条件（実行前に固定）:
1. 振幅の一致: 各 eps in {0.01, 0.04, 0.09} と各ストリーム (0, 1, 2) で、
   時刻 T の k=1 成分の振幅 a_1(T) = 2 * |u_hat_1(T)| が 1モード近似 a_1m(eps) = 2 * sqrt(eps / 3) と
   相対誤差 0.02（2%）以内で一致すること（k=3 高次モードからの補正は理論上 O(eps/256) の桁）。
2. スケーリングの傾き: 3ストリーム平均 a_bar(eps) の両対数回帰（log a_bar 対 log eps）の傾きが
   0.5（sqrt(eps) に比例）と ±0.01 以内で一致すること。
3. 負の対照（eps = -0.05）: 全 3 ストリームで max_x |u(x, T)| < 0.1 * max_x |u(x, 0)| となること。
4. 細分化チェック（eps = 0.04, stream 0）: (N=64, dt=0.1) と (N=128, dt=0.05) の
   a_1(T) の差の絶対値が 1.0e-4 以内であること（超えたら失敗）。
5. リヤプノフ汎関数の単調非増加性:
   F[u] = int_0^{2pi} { -eps*u^2/2 + ((1 + d_x^2)u)^2/2 + u^4/4 } dx
   を毎ステップで擬スペクトル計算し、主実験および負の対照のすべてで
   F(t_{n+1}) <= F(t_n) + 1.0e-10（浮動小数点丸めの余裕のみ）を満たすこと（超えたら失敗）。

出力する図（../figs/、計4枚）:
- ch04_bifurcation.pdf : 導入の分岐図（超臨界ピッチフォークと亜臨界・履歴、模型の曲線）
- ch04_sh_spacetime.pdf : eps = 0.04（stream 0）の時空図と最終波形
- ch04_sh_amp.pdf : 測定振幅と 2*sqrt(eps/3) の比較、両対数プロット、リヤプノフ汎関数 F[u(t)] の推移
- ch04_stripe_hex.pdf : 平面の縞と六角形の分岐図（gamma = 1, h = 2、模型の曲線）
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

WORK = pathlib.Path(__file__).resolve().parent
FIG_DIR = WORK.parent / "figs"
FIG_DIR.mkdir(exist_ok=True)

for font_name in ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"]:
    if font_name in {f.name for f in matplotlib.font_manager.fontManager.ttflist}:
        plt.rcParams["font.family"] = font_name
        break
plt.rcParams["axes.unicode_minus"] = False

BKBLUE = "#1F4E79"
BKGREEN = "#2E6B30"
BKRED = "#A12A2A"
BKORANGE = "#B35C00"
BKGRAY = "#555555"
BKPURPLE = "#5B3A8C"

BASE_SEED = 202704
N_STREAMS = 3
EPS_LIST = [0.01, 0.04, 0.09]
T_END_MAP = {0.01: 2000.0, 0.04: 500.0, 0.09: 250.0}
EPS_NEG = -0.05
T_NEG = 100.0
N_BASE = 64
DT_BASE = 0.1
INIT_STD = 0.01

TOL_AMP_REL = 0.02
TOL_SLOPE = 0.01
TOL_REFINE = 1.0e-4
TOL_LYAP_INC = 1.0e-10


def lyapunov_F(u_hat, u, k, eps, N):
    """周期区間 [0, 2*pi] 上の F[u] を擬スペクトルで計算。"""
    op_u = np.fft.ifft((1.0 - k**2) * u_hat).real
    integrand = -0.5 * eps * u**2 + 0.5 * op_u**2 + 0.25 * u**4
    return float((2.0 * math.pi / N) * np.sum(integrand))


def fourier_pad_real(u_coarse, N_fine):
    """周期実関数 u_coarse をフーリエ補間で N_fine 点に埋め込む（N_fine > N_coarse, 偶数）。"""
    N_c = len(u_coarse)
    hat_c = np.fft.fft(u_coarse) / N_c
    hat_f = np.zeros(N_fine, dtype=complex)
    half = N_c // 2
    hat_f[:half] = hat_c[:half]
    hat_f[N_fine - half + 1:] = hat_c[half + 1:]
    # ナイキスト成分は対称に分ける
    hat_f[half] = 0.5 * hat_c[half]
    hat_f[N_fine - half] = 0.5 * hat_c[half]
    return (np.fft.ifft(hat_f * N_fine)).real


def simulate_sh(eps, u0, T_end, dt, save_every=None, save_lyap_every=None):
    """周期 [0, 2*pi] の1次元 SH 方程式を擬スペクトル + 半陰解法オイラーで解く。"""
    N = len(u0)
    k = np.fft.fftfreq(N, d=1.0 / N)  # 周期 2*pi の整数波数
    lam = eps - (1.0 - k**2)**2
    denom = 1.0 - dt * lam
    n_steps = int(round(T_end / dt))
    assert abs(n_steps * dt - T_end) < 1e-9

    u = u0.copy().astype(float)
    u_hat = np.fft.fft(u)
    F_prev = lyapunov_F(u_hat, u, k, eps, N)
    max_F_inc = -np.inf
    lyap_times = [0.0] if save_lyap_every else None
    lyap_vals = [F_prev] if save_lyap_every else None
    snap_times = [0.0] if save_every else None
    snap_u = [u.copy()] if save_every else None

    for step in range(1, n_steps + 1):
        u3_hat = np.fft.fft(u**3)
        u_hat = (u_hat - dt * u3_hat) / denom
        u = np.fft.ifft(u_hat).real
        F_curr = lyapunov_F(u_hat, u, k, eps, N)
        inc = F_curr - F_prev
        if inc > max_F_inc:
            max_F_inc = inc
        F_prev = F_curr
        if save_lyap_every and (step % save_lyap_every == 0 or step == n_steps):
            lyap_times.append(step * dt)
            lyap_vals.append(F_curr)
        if save_every and (step % save_every == 0 or step == n_steps):
            snap_times.append(step * dt)
            snap_u.append(u.copy())

    a1_final = float(2.0 * abs(u_hat[1]) / N)
    a3_final = float(2.0 * abs(u_hat[3]) / N)
    max_abs_init = float(np.max(np.abs(u0)))
    max_abs_final = float(np.max(np.abs(u)))
    return {
        "u_final": u,
        "u_hat_final": u_hat,
        "a1": a1_final,
        "a3": a3_final,
        "max_F_inc": float(max_F_inc),
        "F_init": float(lyapunov_F(np.fft.fft(u0), u0, k, eps, N)),
        "F_final": float(F_prev),
        "max_abs_init": max_abs_init,
        "max_abs_final": max_abs_final,
        "lyap_times": lyap_times,
        "lyap_vals": lyap_vals,
        "snap_times": snap_times,
        "snap_u": snap_u,
    }


def make_fig_bifurcation():
    """図1: 超臨界ピッチフォークと亜臨界（5次項つき）・履歴（模型の曲線）。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6))

    # (a) Supercritical: A' = sigma*A - A^3 (g = 1)
    s_neg = np.linspace(-1.0, 0.0, 100)
    s_pos = np.linspace(0.0, 1.5, 200)
    ax1.plot(s_neg, np.zeros_like(s_neg), color=BKBLUE, lw=2.2, label="安定な平衡")
    ax1.plot(s_pos, np.zeros_like(s_pos), color=BKRED, lw=1.6, ls="--", label="不安定な平衡")
    ax1.plot(s_pos, np.sqrt(s_pos), color=BKBLUE, lw=2.2)
    ax1.plot(s_pos, -np.sqrt(s_pos), color=BKBLUE, lw=2.2)
    ax1.axvline(0.0, color=BKGRAY, lw=0.7, ls=":")
    ax1.set_xlim(-1.0, 1.5)
    ax1.set_ylim(-1.45, 1.45)
    ax1.set_xlabel(r"臨界からの距離 $\sigma$", fontsize=9.5)
    ax1.set_ylabel(r"定常振幅 $A$", fontsize=9.5)
    ax1.set_title(r"(a) 超臨界型：$A' = \sigma A - A^3$（なめらかに立ち上がる）", fontsize=9.5)
    ax1.legend(loc="upper left", fontsize=8, frameon=True)
    ax1.grid(True, color="#e5e5e5", lw=0.6)

    # (b) Subcritical cubic-quintic: A' = sigma*A + 2*A^3 - A^5 (a = 2, sigma_sn = -1, sigma_M = -0.75)
    a = 2.0
    s_s = np.linspace(-1.5, 0.0, 120)
    s_u = np.linspace(0.0, 0.8, 80)
    s_b = np.linspace(-1.0, 0.8, 300)
    s_m = np.linspace(-1.0, 0.0, 200)
    Ap = np.sqrt((a + np.sqrt(a**2 + 4.0 * s_b)) / 2.0)
    Am = np.sqrt((a - np.sqrt(a**2 + 4.0 * s_m)) / 2.0)

    ax2.plot(s_s, np.zeros_like(s_s), color=BKBLUE, lw=2.2, label="安定な枝")
    ax2.plot(s_u, np.zeros_like(s_u), color=BKRED, lw=1.6, ls="--", label="不安定な枝")
    ax2.plot(s_b, Ap, color=BKBLUE, lw=2.2)
    ax2.plot(s_b, -Ap, color=BKBLUE, lw=2.2)
    ax2.plot(s_m, Am, color=BKRED, lw=1.6, ls="--")
    ax2.plot(s_m, -Am, color=BKRED, lw=1.6, ls="--")
    ax2.axvline(-0.75, color=BKPURPLE, lw=1.1, ls="-.", label=r"マクスウェル点 $\sigma_M=-3/4$")
    ax2.axvline(-1.0, color=BKGRAY, lw=0.7, ls=":")
    ax2.axvline(0.0, color=BKGRAY, lw=0.7, ls=":")
    # Hysteresis arrows (upper half)
    ax2.annotate("", xy=(0.02, 1.50), xytext=(0.02, 0.08),
                 arrowprops=dict(arrowstyle="->", color=BKORANGE, lw=1.6))
    ax2.annotate("", xy=(-1.02, 0.08), xytext=(-1.02, 0.96),
                 arrowprops=dict(arrowstyle="->", color=BKGREEN, lw=1.6))
    ax2.text(0.08, 0.72, "上げる", fontsize=7.5, color=BKORANGE)
    ax2.text(-1.42, 0.50, "下げる", fontsize=7.5, color=BKGREEN)
    ax2.set_xlim(-1.5, 0.8)
    ax2.set_ylim(-2.75, 1.85)
    ax2.set_xlabel(r"臨界からの距離 $\sigma$", fontsize=9.5)
    ax2.set_ylabel(r"定常振幅 $A$", fontsize=9.5)
    ax2.set_title(r"(b) 亜臨界型：$A' = \sigma A + 2A^3 - A^5$（跳びと履歴）", fontsize=9.5)
    ax2.legend(loc="lower left", fontsize=7.5, frameon=True)
    ax2.grid(True, color="#e5e5e5", lw=0.6)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "ch04_bifurcation.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig_spacetime(x, snap_times, snap_u, u_final, eps):
    """図2: 1次元スウィフト・ホーエンバーグ方程式（eps=0.04, stream 0）の時空図と最終波形。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.5), gridspec_kw={"width_ratios": [1.35, 1.0]})

    data = np.array(snap_u)
    t_arr = np.array(snap_times)
    # 周期端を閉じて表示
    x_plot = np.append(x, 2.0 * math.pi)
    data_plot = np.hstack([data, data[:, :1]])
    vmax = max(abs(data_plot.min()), abs(data_plot.max()))
    im = ax1.pcolormesh(x_plot, t_arr, data_plot, shading="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    cbar = fig.colorbar(im, ax=ax1, pad=0.02)
    cbar.set_label(r"$u(x,t)$", fontsize=9)
    ax1.set_xlabel(r"空間座標 $x$（周期 $2\pi$）", fontsize=9.5)
    ax1.set_ylabel(r"時刻 $t$", fontsize=9.5)
    ax1.set_title(rf"時空図（$\varepsilon={eps}$, $N=64$, $\Delta t=0.1$）", fontsize=9.5)
    ax1.set_xticks([0, math.pi, 2 * math.pi])
    ax1.set_xticklabels(["0", r"$\pi$", r"$2\pi$"])

    # 最終波形 vs 1モード近似（位相を合わせる）
    u_hat = np.fft.fft(u_final)
    amp = 2.0 * abs(u_hat[1]) / len(u_final)
    phi = -np.angle(u_hat[1])
    x_dense = np.linspace(0.0, 2.0 * math.pi, 256)
    a_1m = 2.0 * math.sqrt(eps / 3.0)
    ax2.plot(x_plot, np.append(u_final, u_final[0]), color=BKBLUE, lw=2.0, label=rf"数値解 $t={int(t_arr[-1])}$")
    ax2.plot(x_dense, a_1m * np.cos(x_dense - phi), color=BKORANGE, lw=1.6, ls="--",
             label=rf"1モード近似 $2\sqrt{{\varepsilon/3}}\cos(x-\phi)$")
    ax2.axhline(a_1m, color=BKGRAY, lw=0.7, ls=":")
    ax2.axhline(-a_1m, color=BKGRAY, lw=0.7, ls=":")
    ax2.set_xlim(0, 2 * math.pi)
    ax2.set_ylim(-0.33, 0.36)
    ax2.set_xticks([0, math.pi, 2 * math.pi])
    ax2.set_xticklabels(["0", r"$\pi$", r"$2\pi$"])
    ax2.set_xlabel(r"空間座標 $x$", fontsize=9.5)
    ax2.set_ylabel(r"$u(x,T)$", fontsize=9.5)
    ax2.set_title(rf"最終波形（測定 $|a_1|={amp:.5f}$, 理論 ${a_1m:.5f}$）", fontsize=9.2)
    ax2.legend(loc="upper center", fontsize=7.6, frameon=True)
    ax2.grid(True, color="#e5e5e5", lw=0.6)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "ch04_sh_spacetime.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig_amp(eps_list, mean_a1, se_a1, slope, lyap_times, lyap_vals, eps_lyap):
    """図3: 測定振幅 vs 2*sqrt(eps/3)、両対数スケーリング、リヤプノフ汎関数 F[u(t)]。"""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10.5, 3.2))

    eps_dense = np.linspace(0.0, 0.105, 200)
    a_th_dense = 2.0 * np.sqrt(eps_dense / 3.0)
    ax1.plot(eps_dense, a_th_dense, color=BKBLUE, lw=1.8, label=r"$2\sqrt{\varepsilon/3}$")
    ax1.errorbar(eps_list, mean_a1, yerr=se_a1, fmt="o", color=BKRED, markersize=5.5,
                 capsize=3, label="測定平均±SE（3流れ）", zorder=4)
    ax1.set_xlim(0.0, 0.105)
    ax1.set_ylim(0.0, 0.42)
    ax1.set_xlabel(r"母数 $\varepsilon$", fontsize=9.2)
    ax1.set_ylabel(r"$k=1$ 振幅 $a_1$", fontsize=9.2)
    ax1.set_title("(a) 振幅の比較", fontsize=9.5)
    ax1.legend(loc="upper left", fontsize=7.5, frameon=True)
    ax1.grid(True, color="#e5e5e5", lw=0.6)

    log_e = np.log(eps_list)
    log_a = np.log(mean_a1)
    intercept = float(np.mean(log_a - slope * log_e))
    e_line = np.logspace(math.log10(0.008), math.log10(0.11), 100)
    ax2.loglog(e_line, 2.0 * np.sqrt(e_line / 3.0), color=BKBLUE, lw=1.7, label=r"傾き $1/2$（理論）")
    ax2.loglog(e_line, np.exp(intercept) * (e_line**slope), color=BKORANGE, lw=1.2, ls="--",
               label=rf"回帰（傾き ${slope:.4f}$）")
    ax2.loglog(eps_list, mean_a1, "o", color=BKRED, markersize=5.5, label="測定平均", zorder=4)
    ax2.set_xlabel(r"$\varepsilon$（対数軸）", fontsize=9.2)
    ax2.set_ylabel(r"$a_1$（対数軸）", fontsize=9.2)
    ax2.set_title(r"(b) $\sqrt{\varepsilon}$ スケーリング", fontsize=9.5)
    ax2.legend(loc="upper left", fontsize=7.3, frameon=True)
    ax2.grid(True, which="both", color="#e5e5e5", lw=0.5)

    ts_arr = np.array(lyap_times)
    vs_arr = np.array(lyap_vals)
    mask = (ts_arr >= 50.0) & (ts_arr <= 250.0)
    ax3.plot(ts_arr[mask], vs_arr[mask] * 1e3, color=BKGREEN, lw=1.8, label=r"$F[u(t)]$（$t\geq 50$）")
    F_eq_1m = -math.pi * (eps_lyap**2) / 3.0
    ax3.axhline(F_eq_1m * 1e3, color=BKGRAY, lw=0.9, ls="--", label=r"1モード値 $-\pi\varepsilon^2/3$")
    ax3.set_xlim(50.0, 250.0)
    ax3.set_ylim(-1.85, 0.25)
    ax3.set_xlabel(r"時刻 $t$", fontsize=9.2)
    ax3.set_ylabel(r"$F[u(t)]\ (\times 10^{-3})$", fontsize=9.2)
    ax3.set_title(rf"(c) リヤプノフ汎関数（$\varepsilon={eps_lyap}$）", fontsize=9.2)
    ax3.legend(loc="upper right", fontsize=7.3, frameon=True)
    ax3.grid(True, color="#e5e5e5", lw=0.6)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "ch04_sh_amp.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig_stripe_hex():
    """図4: 平面での縞と六角形の分岐図（実3次元系, gamma=1, h=2, 模型の曲線）。"""
    gamma, h = 1.0, 2.0
    sig0 = -(gamma**2) / (4.0 * (1.0 + 2.0 * h))  # -0.05
    sigs = (gamma**2) / ((h - 1.0)**2)             # 1.0
    sigh = (h + 2.0) * (gamma**2) / ((h - 1.0)**2) # 4.0

    fig, ax = plt.subplots(figsize=(7.6, 3.8))

    # Trivial branch
    s_t_s = np.linspace(-0.6, 0.0, 80)
    s_t_u = np.linspace(0.0, 5.0, 120)
    ax.plot(s_t_s, np.zeros_like(s_t_s), color="#222222", lw=2.0, label="一様状態（実線：安定／破線：不安定）")
    ax.plot(s_t_u, np.zeros_like(s_t_u), color="#222222", lw=1.4, ls="--")

    # Stripes branch A_s = sqrt(sigma)
    s_su = np.linspace(0.0, sigs, 100)
    s_ss = np.linspace(sigs, 5.0, 200)
    ax.plot(s_su, np.sqrt(s_su), color=BKBLUE, lw=1.6, ls="--")
    ax.plot(s_ss, np.sqrt(s_ss), color=BKBLUE, lw=2.2, label=r"縞 $(A_s,0,0)$（安定：$\sigma>\sigma_s$）")

    # Hexagon A_+ branch (positive, spots for gamma>0)
    s_hs = np.linspace(sig0, sigh, 200)
    s_hu = np.linspace(sigh, 5.0, 100)
    A_hs = (gamma + np.sqrt(gamma**2 + 4.0 * (1.0 + 2.0 * h) * s_hs)) / (2.0 * (1.0 + 2.0 * h))
    A_hu = (gamma + np.sqrt(gamma**2 + 4.0 * (1.0 + 2.0 * h) * s_hu)) / (2.0 * (1.0 + 2.0 * h))
    ax.plot(s_hs, A_hs, color=BKRED, lw=2.2, label=r"六角形 $A_+$（安定：$\sigma_0<\sigma<\sigma_h$）")
    ax.plot(s_hu, A_hu, color=BKRED, lw=1.6, ls="--")

    # Hexagon A_- branch (unstable lower branch for sigma_0 < sigma < 0)
    s_hl = np.linspace(sig0, 0.0, 100)
    A_hl = (gamma - np.sqrt(gamma**2 + 4.0 * (1.0 + 2.0 * h) * s_hl)) / (2.0 * (1.0 + 2.0 * h))
    ax.plot(s_hl, A_hl, color=BKRED, lw=1.4, ls="--")

    # Bistability shading
    ax.axvspan(sigs, sigh, color=BKORANGE, alpha=0.10, label=r"双安定域 $(\sigma_s,\sigma_h)$")
    ax.axvline(sig0, color=BKGRAY, lw=0.7, ls=":")
    ax.axvline(sigs, color=BKGRAY, lw=0.7, ls=":")
    ax.axvline(sigh, color=BKGRAY, lw=0.7, ls=":")
    ax.text(sig0 - 0.03, 1.35, r"$\sigma_0$", ha="right", fontsize=8.5, color=BKGRAY)
    ax.text(sigs, 2.38, r"$\sigma_s=1$", ha="center", fontsize=8.5, color=BKBLUE)
    ax.text(sigh, 2.38, r"$\sigma_h=4$", ha="center", fontsize=8.5, color=BKRED)
    ax.text(2.5, 2.05, "六角形と縞がともに安定", ha="center", fontsize=8, color=BKORANGE)

    ax.set_xlim(-0.6, 5.0)
    ax.set_ylim(-0.15, 2.55)
    ax.set_xlabel(r"臨界からの距離 $\sigma$", fontsize=9.5)
    ax.set_ylabel(r"振幅（縞は $A_s$、六角形は $A_+$）", fontsize=9.5)
    ax.set_title(r"縞と六角形の分岐図（実3次元系、$\gamma=1,\ h=2$、模型の曲線）", fontsize=9.8)
    ax.legend(loc="lower right", fontsize=7.6, frameon=True)
    ax.grid(True, color="#e5e5e5", lw=0.6)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "ch04_stripe_hex.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    t0 = time.perf_counter()
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, matplotlib {matplotlib.__version__}")
    print(f"Base seed: {BASE_SEED}, streams: {N_STREAMS} (via SeedSequence.spawn)")

    ss = np.random.SeedSequence(BASE_SEED)
    streams = ss.spawn(N_STREAMS)
    x_base = np.linspace(0.0, 2.0 * math.pi, N_BASE, endpoint=False)
    init_fields = []
    for st in streams:
        rng = np.random.default_rng(st)
        init_fields.append(INIT_STD * rng.standard_normal(N_BASE))

    results = {}
    all_amp_ok = True
    all_lyap_ok = True
    max_F_inc_global = -np.inf
    mean_a1 = []
    se_a1 = []
    snap_data = None
    lyap_plot = None

    for eps in EPS_LIST:
        T_end = T_END_MAP[eps]
        a_th = 2.0 * math.sqrt(eps / 3.0)
        amps = []
        a3s = []
        max_incs = []
        for idx, u0 in enumerate(init_fields):
            save_every = 20 if (eps == 0.04 and idx == 0) else None
            save_lyap = 10 if (eps == 0.04 and idx == 0) else None
            res = simulate_sh(eps, u0, T_end, DT_BASE, save_every=save_every, save_lyap_every=save_lyap)
            amps.append(res["a1"])
            a3s.append(res["a3"])
            max_incs.append(res["max_F_inc"])
            max_F_inc_global = max(max_F_inc_global, res["max_F_inc"])
            rel_err = abs(res["a1"] - a_th) / a_th
            if rel_err > TOL_AMP_REL:
                all_amp_ok = False
            if res["max_F_inc"] > TOL_LYAP_INC:
                all_lyap_ok = False
            if eps == 0.04 and idx == 0:
                snap_data = (res["snap_times"], res["snap_u"], res["u_final"])
                lyap_plot = (res["lyap_times"], res["lyap_vals"])

        m = float(np.mean(amps))
        se = float(np.std(amps, ddof=1) / math.sqrt(len(amps)))
        mean_a1.append(m)
        se_a1.append(se)
        max_rel = max(abs(a - a_th) / a_th for a in amps)
        results[str(eps)] = {
            "T_end": T_end,
            "a_1m": a_th,
            "amps": amps,
            "a3_mean": float(np.mean(a3s)),
            "mean": m,
            "se": se,
            "max_rel_err": float(max_rel),
            "max_F_inc": float(max(max_incs)),
        }
        print(f"eps={eps:.2f} (T={T_end:6.1f}): th={a_th:.6f}, mean={m:.6f} ± {se:.6e}, "
              f"max_rel={max_rel:.5e}, a3={np.mean(a3s):.3e}, max_dF={max(max_incs):.3e}")

    # 2. スケーリングの傾き（両対数 OLS）
    log_e = np.log(np.array(EPS_LIST))
    log_a = np.log(np.array(mean_a1))
    slope = float(np.polyfit(log_e, log_a, 1)[0])
    slope_ok = abs(slope - 0.5) <= TOL_SLOPE
    print(f"log-log slope = {slope:.6f} (target 0.5 ± {TOL_SLOPE}): {'PASS' if slope_ok else 'FAIL'}")

    # 3. 負の対照 eps = -0.05
    neg_ratios = []
    neg_max_dF = []
    for u0 in init_fields:
        res_neg = simulate_sh(EPS_NEG, u0, T_NEG, DT_BASE)
        ratio = res_neg["max_abs_final"] / res_neg["max_abs_init"]
        neg_ratios.append(float(ratio))
        neg_max_dF.append(res_neg["max_F_inc"])
        max_F_inc_global = max(max_F_inc_global, res_neg["max_F_inc"])
        if res_neg["max_F_inc"] > TOL_LYAP_INC:
            all_lyap_ok = False
    neg_ok = all(r < 0.1 for r in neg_ratios)
    print(f"Negative control (eps={EPS_NEG}, T={T_NEG}): max ratio = {max(neg_ratios):.3e}, "
          f"ratios = {[round(r, 6) for r in neg_ratios]}: {'PASS' if neg_ok else 'FAIL'}")

    # 4. 細分化チェック (eps = 0.04, stream 0)
    u0_c = init_fields[0]
    u0_f = fourier_pad_real(u0_c, 128)
    res_base = results["0.04"]["amps"][0]
    res_dt_half = simulate_sh(0.04, u0_c, 500.0, 0.05)
    res_both_half = simulate_sh(0.04, u0_f, 500.0, 0.05)
    diff_dt = abs(res_dt_half["a1"] - res_base)
    diff_both = abs(res_both_half["a1"] - res_base)
    refine_ok = diff_both <= TOL_REFINE
    print(f"Refinement (eps=0.04, stream 0): base={res_base:.8f}, "
          f"dt=0.05: {res_dt_half['a1']:.8f} (diff={diff_dt:.3e}), "
          f"N=128,dt=0.05: {res_both_half['a1']:.8f} (diff={diff_both:.3e}): "
          f"{'PASS' if refine_ok else 'FAIL'}")

    print(f"Lyapunov monotonic non-increasing (max dF <= {TOL_LYAP_INC:.1e}): "
          f"global max dF = {max_F_inc_global:.3e}: {'PASS' if all_lyap_ok else 'FAIL'}")

    # 図を生成
    make_fig_bifurcation()
    make_fig_spacetime(x_base, snap_data[0], snap_data[1], snap_data[2], 0.04)
    make_fig_amp(EPS_LIST, mean_a1, se_a1, slope, lyap_plot[0], lyap_plot[1], 0.04)
    make_fig_stripe_hex()

    elapsed = time.perf_counter() - t0
    overall = all_amp_ok and slope_ok and neg_ok and refine_ok and all_lyap_ok
    print(f"OVERALL: {'PASS' if overall else 'FAIL'} (elapsed {elapsed:.2f}s)")

    summary = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
        "elapsed_sec": round(elapsed, 2),
        "base_seed": BASE_SEED,
        "n_streams": N_STREAMS,
        "domain_length": 2.0 * math.pi,
        "N_base": N_BASE,
        "dt_base": DT_BASE,
        "init_std": INIT_STD,
        "criteria": {
            "tol_amp_rel": TOL_AMP_REL,
            "tol_slope": TOL_SLOPE,
            "neg_ratio_max": 0.1,
            "tol_refine": TOL_REFINE,
            "tol_lyap_inc": TOL_LYAP_INC,
        },
        "main_results": results,
        "loglog_slope": slope,
        "neg_control": {
            "eps": EPS_NEG,
            "T_end": T_NEG,
            "ratios": neg_ratios,
            "max_F_inc": float(max(neg_max_dF)),
        },
        "refinement": {
            "base_a1": res_base,
            "dt_half_a1": res_dt_half["a1"],
            "dt_half_diff": float(diff_dt),
            "both_half_a1": res_both_half["a1"],
            "both_half_diff": float(diff_both),
        },
        "global_max_F_inc": float(max_F_inc_global),
        "checks": {
            "amp_ok": all_amp_ok,
            "slope_ok": slope_ok,
            "neg_ok": neg_ok,
            "refine_ok": refine_ok,
            "lyap_ok": all_lyap_ok,
            "overall": overall,
        },
    }
    out_path = WORK / "ch04_sim_summary.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    if not overall:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
