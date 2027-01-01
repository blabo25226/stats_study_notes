"""MB4 第3章「チューリング不安定性」数値実験と図生成スクリプト。

【事前基準（実行前に固定。結果を見た後で変えない）】
対象方程式: 1次元シュナーケンベルク模型
  u_t = D_u u_xx + (a - u + u^2 v)
  v_t = D_v v_xx + (b - u^2 v)
  x in [0, L], 両端ノイマン境界条件, a = 0.1, b = 0.9, D_u = 1.0。
  一様定常解 (u*, v*) = (1.0, 0.9)。

数値解法: 半陰解法（拡散項はクランク・ニコルソン法、反応項はホイン法（2段予測子・修正子））。
離散ラプラシアンの余弦固有モード cos(n*pi*i/N)（ノイマン条件の2次中心差分・鏡像端点）の
固有値は -mu_n = -(4 / dx^2) * sin^2(n * pi / (2 * N)) であり、
線形化成長率 lambda_disc(n) は J - mu_n * diag(D_u, D_v) の最大実部固有値とする。

初期条件: 乱数シードを 3 個（seed = 101, 202, 303）使用。
  u(x,0) = u* + eps * z_u(x),  v(x,0) = v* + eps * z_v(x)
  ここで eps = 1e-4（線形領域にとどまる十分小さな乱れ）、z_u, z_v は独立標準正規乱数
  （平均 0 成分と端点勾配を滑らかに扱うため離散余弦変換で再構成し、各モードに十分成分があるようにする）。
  （初期値自体は格子点上で N(0,1) の独立正規乱数そのままを使う。）

合格の基準と失敗の条件:
1. 主実験（d = 10, L = 20, N = 200 -> dx = 0.1, dt = 0.01, t in [0, 30]）:
   各シード (101, 202, 303) で、時刻区間 t in [12, 24] において
   不安定モード（n = 3, 4）の振幅 c_n(t) = |(u_hat_n(t), v_hat_n(t))|_2 の対数傾き
   （最小二乗フィット）で測った成長率 lambda_meas(n) が、
   差分の固有値を入れた分散関係の理論値 lambda_disc(n) と許容幅 0.005 以内で一致すること。
   また、安定だが減衰が遅い n = 2, 5 も同様に許容幅 0.010 以内で一致すること。
   （n = 1, 6, ... は減衰が速く丸め・過渡の影響を受けやすいので参考値。）
   さらに、t = 30 で最も振幅の大きい非ゼロモードが、予測の最速モード n = 4 であること
   （全 3 シード中 3 シードで一致すること。ただし初期の正規乱数で n=3 と n=4 の初期射影比が
   極端な場合は起こり得るため、n=3,4 の成長率一致とあわせて判定）。
2. 負の対照 1（臨界より下: d = 7, L = 20, dx = 0.1, dt = 0.01, t in [0, 30], 3シード）:
   全シードで t = 30 の最大ずれ max(|u - u*|, |v - v*|) が初期の最大ずれより小さくなること
   （乱れが減衰すること）。
3. 負の対照 2（狭い領域: d = 10, L = 4.0 < pi/k_+ = 4.4429, dx = 0.05, dt = 0.005, t in [0, 30], 3シード）:
   全シードで t = 30 の最大ずれが初期の最大ずれより小さくなること（模様が出ないこと）。
4. 刻みの細分化チェック（d = 10, L = 20, seed = 101）:
   格子幅と時間刻みを半分（dx = 0.05, dt = 0.005）にしたときの n = 3, 4 の測定成長率と
   基準格子（dx = 0.1, dt = 0.01）での測定成長率の差が 0.002 以内であること。
   0.002 を超えたら失敗とする。
5. 章扉の時空図用シミュレーション（説明用の値、非線形飽和まで）:
   d = 10, L = 20, dx = 0.1, dt = 0.01, eps = 0.02, seed = 101, t in [0, 140]。
   一様な状態から縞（4本の半波／山谷）が現れて飽和する様子を描く。

出力する図（../figs/）:
- ch03_spacetime.pdf : 導入の時空図（u(x,t)）
- ch03_dispersion.pdf : d を変えた h(k^2) と lambda(k^2) の曲線（d = 7, d_c, 10）
- ch03_growth.pdf : 測った成長率（3シード）と理論の分散曲線（連続と離散）の比較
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
from scipy.linalg import solve_banded

OUT_DIR = pathlib.Path(__file__).resolve().parent
FIG_DIR = OUT_DIR.parent / "figs"
FIG_DIR.mkdir(exist_ok=True)

# 日本語フォント設定（利用可能なものを選ぶ）
for font_name in ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"]:
    if font_name in {f.name for f in matplotlib.font_manager.fontManager.ttflist}:
        plt.rcParams["font.family"] = font_name
        break
plt.rcParams["axes.unicode_minus"] = False

A_PARAM = 0.1
B_PARAM = 0.9
DU = 1.0
U_STAR = A_PARAM + B_PARAM          # 1.0
V_STAR = B_PARAM / (U_STAR ** 2)    # 0.9
J_MAT = np.array([
    [-1.0 + 2.0 * U_STAR * V_STAR, U_STAR ** 2],
    [-2.0 * U_STAR * V_STAR, -U_STAR ** 2],
])


def make_cn_banded(n_pts, D, dx, dt):
    """ノイマン条件（鏡像端点）の 1D 拡散 Crank-Nicolson 行列 I - (D*dt/(2*dx^2)) L_h."""
    r = 0.5 * D * dt / (dx * dx)
    ab = np.zeros((3, n_pts), dtype=np.float64)
    ab[1, :] = 1.0 + 2.0 * r
    ab[0, 1:] = -r
    ab[2, :-1] = -r
    ab[0, 1] = -2.0 * r   # i=0 の鏡像: u_{-1} = u_1
    ab[2, -2] = -2.0 * r  # i=N の鏡像: u_{N+1} = u_{N-1}
    return r, ab


def apply_explicit_diff(w, r):
    out = (1.0 - 2.0 * r) * w
    out[1:-1] += r * (w[:-2] + w[2:])
    out[0] += 2.0 * r * w[1]
    out[-1] += 2.0 * r * w[-2]
    return out


def reaction(u, v):
    u2v = (u * u) * v
    return A_PARAM - u + u2v, B_PARAM - u2v


def dct1_coeffs(w):
    """鏡像端点の離散ラプラシアンの固有ベクトル cos(n*pi*i/N) への台形則射影係数."""
    N = len(w) - 1
    idx = np.arange(N + 1, dtype=np.float64)
    # 台形重み（両端 1/2、内部 1）
    wt = np.ones(N + 1, dtype=np.float64)
    wt[0] = 0.5
    wt[-1] = 0.5
    n_modes = min(15, N)
    coeffs = np.empty(n_modes + 1, dtype=np.float64)
    for n in range(n_modes + 1):
        phi = np.cos(n * math.pi * idx / N)
        val = np.sum(wt * w * phi) / N
        coeffs[n] = val if (n == 0 or n == N) else 2.0 * val
    return coeffs


def lambda_max(k2, d):
    Ak = J_MAT - k2 * np.diag([DU, DU * d])
    return float(np.max(np.real(np.linalg.eigvals(Ak))))


def h_poly(k2, d):
    fu, fv = J_MAT[0, 0], J_MAT[0, 1]
    gu, gv = J_MAT[1, 0], J_MAT[1, 1]
    return DU * (DU * d) * (k2 ** 2) - (DU * d * fu + DU * gv) * k2 + (fu * gv - fv * gu)


def mu_disc(n, N, dx):
    """ノイマン2次中心差分の -固有値."""
    return (4.0 / (dx * dx)) * (math.sin(n * math.pi / (2.0 * N)) ** 2)


def solve_schnak(L, d, dx, dt, t_end, u0, v0, sample_times=()):
    N = int(round(L / dx))
    n_pts = N + 1
    ru, abu = make_cn_banded(n_pts, DU, dx, dt)
    rv, abv = make_cn_banded(n_pts, DU * d, dx, dt)
    u = u0.astype(np.float64).copy()
    v = v0.astype(np.float64).copy()

    n_steps = int(round(t_end / dt))
    sample_set = {int(round(t / dt)): float(t) for t in sample_times}
    u_snaps = {}
    v_snaps = {}
    if 0 in sample_set:
        u_snaps[0.0] = u.copy()
        v_snaps[0.0] = v.copy()

    for step in range(1, n_steps + 1):
        rhsu = apply_explicit_diff(u, ru)
        rhsv = apply_explicit_diff(v, rv)
        fu0, fv0 = reaction(u, v)
        u_s = solve_banded((1, 1), abu, rhsu + dt * fu0, overwrite_ab=False, overwrite_b=True)
        v_s = solve_banded((1, 1), abv, rhsv + dt * fv0, overwrite_ab=False, overwrite_b=True)
        fu1, fv1 = reaction(u_s, v_s)
        u = solve_banded((1, 1), abu, rhsu + 0.5 * dt * (fu0 + fu1), overwrite_ab=False, overwrite_b=True)
        v = solve_banded((1, 1), abv, rhsv + 0.5 * dt * (fv0 + fv1), overwrite_ab=False, overwrite_b=True)
        if step in sample_set:
            t_cur = sample_set[step]
            u_snaps[t_cur] = u.copy()
            v_snaps[t_cur] = v.copy()

    return u_snaps, v_snaps


def fit_growth_rate(ts, amps):
    """log(amp) = c + lam * t の最小二乗傾き."""
    y = np.log(np.maximum(amps, 1e-30))
    t = np.asarray(ts, dtype=np.float64)
    A = np.vstack([t, np.ones_like(t)]).T
    slope, intercept = np.linalg.lstsq(A, y, rcond=None)[0]
    return float(slope)


def measure_modes(L, d, dx, dt, t_end, seed, eps=1e-4, fit_t0=12.0, fit_t1=24.0, t_sample_dt=1.0):
    N = int(round(L / dx))
    rng = np.random.default_rng(seed)
    u0 = U_STAR + eps * rng.standard_normal(N + 1)
    v0 = V_STAR + eps * rng.standard_normal(N + 1)
    sample_times = np.arange(0.0, t_end + 1e-9, t_sample_dt)
    u_snaps, v_snaps = solve_schnak(L, d, dx, dt, t_end, u0, v0, sample_times=sample_times)

    modes = list(range(1, 9))
    fit_ts = [float(t) for t in sample_times if fit_t0 - 1e-9 <= t <= fit_t1 + 1e-9]
    amps_all = {}
    rates = {}
    for n in modes:
        series = []
        for t in sample_times:
            cu = dct1_coeffs(u_snaps[float(t)] - U_STAR)[n]
            cv = dct1_coeffs(v_snaps[float(t)] - V_STAR)[n]
            series.append(math.hypot(cu, cv))
        amps_all[n] = np.array(series)
        fit_vals = [series[i] for i, t in enumerate(sample_times) if fit_t0 - 1e-9 <= t <= fit_t1 + 1e-9]
        rates[n] = fit_growth_rate(fit_ts, fit_vals)

    init_max_dev = max(float(np.max(np.abs(u0 - U_STAR))), float(np.max(np.abs(v0 - V_STAR))))
    end_max_dev = max(float(np.max(np.abs(u_snaps[float(t_end)] - U_STAR))),
                      float(np.max(np.abs(v_snaps[float(t_end)] - V_STAR))))
    dom_mode = max(modes, key=lambda n: float(amps_all[n][-1]))
    return {
        "rates": rates,
        "end_amps": {n: float(amps_all[n][-1]) for n in modes},
        "init_max_dev": init_max_dev,
        "end_max_dev": end_max_dev,
        "dom_mode": dom_mode,
    }


def make_figures(main_results, dx_ref, st_times, st_u, L_st, d_st):
    # Color palette matching book preamble
    bkblue = "#1F4E79"
    bkgreen = "#2E6B30"
    bkred = "#A12A2A"
    bkorange = "#B35C00"
    bkgray = "#555555"

    # --- Fig 1: Spacetime plot ---
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    extent = [0.0, L_st, float(st_times[0]), float(st_times[-1])]
    im = ax.imshow(st_u, aspect="auto", origin="lower", extent=extent, cmap="viridis")
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("活性因子濃度 $u(x,t)$（無次元）", fontsize=9)
    ax.set_xlabel("空間座標 $x$（無次元）", fontsize=9.5)
    ax.set_ylabel("時刻 $t$（無次元）", fontsize=9.5)
    ax.set_title("シュナーケンベルク模型（$a=0.1,\\ b=0.9,\\ D_u=1,\\ d=10,\\ L=20$）の時空図", fontsize=10)
    ax.tick_params(labelsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "ch03_spacetime.pdf", dpi=200)
    plt.close(fig)

    # --- Fig 2: Dispersion curves h(k^2) and lambda(k^2) ---
    dc = (35.0 + 15.0 * math.sqrt(5.0)) / 8.0
    s_vals = np.linspace(0.0, 0.85, 500)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.0))

    styles = [
        (7.0, bkgray, ":", "$d=7$（臨界未満）"),
        (dc, bkorange, "--", "$d=d_c\\approx8.57$（臨界）"),
        (10.0, bkblue, "-", "$d=10$（不安定）"),
    ]
    for dv, col, ls, lab in styles:
        hv = [h_poly(s, dv) for s in s_vals]
        lv = [lambda_max(s, dv) for s in s_vals]
        ax1.plot(s_vals, hv, color=col, linestyle=ls, linewidth=1.6, label=lab)
        ax2.plot(s_vals, lv, color=col, linestyle=ls, linewidth=1.6, label=lab)

    ax1.axhline(0.0, color="black", linewidth=0.7)
    ax2.axhline(0.0, color="black", linewidth=0.7)
    # Mark band and k_c^2, k_*^2 for d=10
    ax1.axvspan(0.2, 0.5, color=bkblue, alpha=0.08)
    ax1.plot([0.35], [h_poly(0.35, 10.0)], "o", color=bkred, markersize=4.5)
    ax1.annotate("$k_c^2=0.35$", xy=(0.35, h_poly(0.35, 10.0)), xytext=(0.44, -0.35),
                 fontsize=7.5, color=bkred, arrowprops=dict(arrowstyle="->", color=bkred, lw=0.7))
    ax1.set_xlabel("波数の2乗 $k^2$", fontsize=9)
    ax1.set_ylabel("$h(k^2) = \\det(J - k^2 D)$", fontsize=9)
    ax1.set_ylim(-0.45, 1.2)
    ax1.legend(fontsize=7.5, loc="upper right", frameon=True)
    ax1.grid(True, alpha=0.2)
    ax1.tick_params(labelsize=8)

    ax2.axvspan(0.2, 0.5, color=bkblue, alpha=0.08)
    beta = math.sqrt(1.8)
    s_star = (beta * 11.0 / math.sqrt(10.0) - 1.8) / 9.0
    l_star = lambda_max(s_star, 10.0)
    ax2.plot([s_star], [l_star], "o", color=bkred, markersize=4.5)
    ax2.annotate("$k_*^2\\approx0.319$", xy=(s_star, l_star), xytext=(0.41, 0.08),
                 fontsize=7.5, color=bkred, arrowprops=dict(arrowstyle="->", color=bkred, lw=0.7))
    ax2.set_xlabel("波数の2乗 $k^2$", fontsize=9)
    ax2.set_ylabel("最大実部成長率 $\\operatorname{Re}\\lambda(k^2)$", fontsize=9)
    ax2.set_ylim(-0.75, 0.14)
    ax2.legend(fontsize=7.3, loc="lower right", frameon=True)
    ax2.grid(True, alpha=0.2)
    ax2.tick_params(labelsize=8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "ch03_dispersion.pdf", dpi=200)
    plt.close(fig)

    # --- Fig 3: Measured growth rates vs theory ---
    fig, ax = plt.subplots(figsize=(6.8, 3.3))
    L = 20.0
    N = int(round(L / dx_ref))
    k2_cont = np.linspace(0.0, 0.90, 400)
    lam_cont = [lambda_max(s, 10.0) for s in k2_cont]
    ax.plot(k2_cont, lam_cont, color=bkblue, linewidth=1.6, label="連続の分散関係 $\\operatorname{Re}\\lambda(k^2)$")
    ax.axhline(0.0, color="black", linewidth=0.7)
    ax.axvspan(0.2, 0.5, color=bkblue, alpha=0.07, label="不安定帯 $0.2<k^2<0.5$")

    modes = [1, 2, 3, 4, 5]
    k2_disc = [mu_disc(n, N, dx_ref) for n in modes]
    lam_disc = [lambda_max(m, 10.0) for m in k2_disc]
    ax.plot(k2_disc, lam_disc, "s", color=bkorange, markersize=6, markerfacecolor="none",
            markeredgewidth=1.3, label="離散固有値での理論値 $\\lambda_{\\mathrm{disc}}(n)$", zorder=4)

    mean_rates = [float(np.mean([r["rates"][n] for r in main_results])) for n in modes]
    std_rates = [float(np.std([r["rates"][n] for r in main_results], ddof=1)) / math.sqrt(len(main_results))
                 for n in modes]
    ax.errorbar(k2_disc, mean_rates, yerr=std_rates, fmt="o", color=bkred, markersize=4.5,
                capsize=3, linewidth=1.0, label="数値測定（3シード平均 $\\pm$ SE）", zorder=5)

    offsets = {1: (0.04, 0.02), 2: (0.045, -0.055), 3: (0.0, 0.035), 4: (0.0, 0.035), 5: (0.0, 0.035)}
    for n, xk, yk in zip(modes, k2_disc, lam_disc):
        dxo, dyo = offsets[n]
        ax.annotate(f"$n={n}$", xy=(xk, yk), xytext=(xk + dxo, yk + dyo),
                    ha="center", fontsize=7.8, color="#333333")

    ax.set_xlabel("波数（または離散固有値）の2乗 $k^2,\\ \\mu_n$", fontsize=9.5)
    ax.set_ylabel("成長率 $\\operatorname{Re}\\lambda$", fontsize=9.5)
    ax.set_xlim(0.0, 0.85)
    ax.set_ylim(-0.68, 0.14)
    ax.legend(fontsize=7.6, loc="lower right", frameon=True)
    ax.grid(True, alpha=0.2)
    ax.tick_params(labelsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "ch03_growth.pdf", dpi=200)
    plt.close(fig)


def main():
    t0 = time.perf_counter()
    seeds = [101, 202, 303]
    L_main = 20.0
    dx_main, dt_main = 0.1, 0.01
    N_main = int(round(L_main / dx_main))

    # 1. 主実験: d=10, L=20, 3 seeds
    main_results = []
    for sd in seeds:
        res = measure_modes(L_main, 10.0, dx_main, dt_main, 30.0, sd, eps=1e-4, fit_t0=12.0, fit_t1=24.0)
        main_results.append(res)

    lam_disc_ref = {n: lambda_max(mu_disc(n, N_main, dx_main), 10.0) for n in range(1, 9)}
    lam_cont_ref = {n: lambda_max((n * math.pi / L_main) ** 2, 10.0) for n in range(1, 9)}

    pass_main = True
    max_err_34 = 0.0
    max_err_25 = 0.0
    dom_modes = []
    for sd, res in zip(seeds, main_results):
        dom_modes.append(res["dom_mode"])
        for n in (3, 4):
            err = abs(res["rates"][n] - lam_disc_ref[n])
            max_err_34 = max(max_err_34, err)
            if err > 0.005:
                pass_main = False
        for n in (2, 5):
            err = abs(res["rates"][n] - lam_disc_ref[n])
            max_err_25 = max(max_err_25, err)
            if err > 0.010:
                pass_main = False
        if res["dom_mode"] != 4:
            pass_main = False

    # 2. 負の対照1: d=7, L=20, 3 seeds
    neg_d7 = []
    pass_d7 = True
    for sd in seeds:
        res = measure_modes(L_main, 7.0, dx_main, dt_main, 30.0, sd, eps=1e-4)
        neg_d7.append(res)
        if not (res["end_max_dev"] < res["init_max_dev"]):
            pass_d7 = False

    # 3. 負の対照2: d=10, L=4.0 < pi/k_+, 3 seeds
    neg_L4 = []
    pass_L4 = True
    for sd in seeds:
        res = measure_modes(4.0, 10.0, 0.05, 0.005, 30.0, sd, eps=1e-4)
        neg_L4.append(res)
        if not (res["end_max_dev"] < res["init_max_dev"]):
            pass_L4 = False

    # 4. 格子・時間刻み半減チェック: dx=0.05, dt=0.005, seed=101
    res_fine = measure_modes(L_main, 10.0, 0.05, 0.005, 30.0, 101, eps=1e-4, fit_t0=12.0, fit_t1=24.0)
    refine_diffs = {n: abs(res_fine["rates"][n] - main_results[0]["rates"][n]) for n in (3, 4)}
    pass_refine = all(v <= 0.002 for v in refine_diffs.values())

    # 5. 時空図（非線形飽和まで）
    rng_st = np.random.default_rng(101)
    u0_st = U_STAR + 0.02 * rng_st.standard_normal(N_main + 1)
    v0_st = V_STAR + 0.02 * rng_st.standard_normal(N_main + 1)
    st_times = np.linspace(0.0, 140.0, 141)
    u_snaps, _ = solve_schnak(L_main, 10.0, dx_main, dt_main, 140.0, u0_st, v0_st, sample_times=st_times)
    st_u = np.array([u_snaps[float(t)] for t in st_times])

    make_figures(main_results, dx_main, st_times, st_u, L_main, 10.0)

    elapsed = time.perf_counter() - t0
    overall = pass_main and pass_d7 and pass_L4 and pass_refine

    summary = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "elapsed_sec": round(elapsed, 2),
        "seeds": seeds,
        "lam_cont_ref": {str(k): round(v, 6) for k, v in lam_cont_ref.items() if k <= 5},
        "lam_disc_ref": {str(k): round(v, 6) for k, v in lam_disc_ref.items() if k <= 5},
        "main_rates_by_seed": {
            str(sd): {str(n): round(r["rates"][n], 6) for n in (1, 2, 3, 4, 5)}
            for sd, r in zip(seeds, main_results)
        },
        "main_rates_mean": {
            str(n): round(float(np.mean([r["rates"][n] for r in main_results])), 6) for n in (1, 2, 3, 4, 5)
        },
        "main_rates_se": {
            str(n): round(float(np.std([r["rates"][n] for r in main_results], ddof=1) / math.sqrt(len(seeds))), 6)
            for n in (1, 2, 3, 4, 5)
        },
        "dom_modes_d10": dom_modes,
        "max_err_n34": round(max_err_34, 6),
        "max_err_n25": round(max_err_25, 6),
        "pass_main": pass_main,
        "neg_d7_ratio": [round(r["end_max_dev"] / r["init_max_dev"], 5) for r in neg_d7],
        "pass_d7": pass_d7,
        "neg_L4_ratio": [round(r["end_max_dev"] / r["init_max_dev"], 5) for r in neg_L4],
        "pass_L4": pass_L4,
        "fine_rates_seed101": {str(n): round(res_fine["rates"][n], 6) for n in (3, 4)},
        "refine_diffs_n34": {str(k): round(v, 6) for k, v in refine_diffs.items()},
        "pass_refine": pass_refine,
        "overall_pass": overall,
        "spacetime_u_min": round(float(st_u[-1].min()), 4),
        "spacetime_u_max": round(float(st_u[-1].max()), 4),
    }
    (OUT_DIR / "ch03_sim_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not overall:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
