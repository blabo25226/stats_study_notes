"""PH9 第1章 数値実験と図の生成スクリプト (sim_ch01.py).

このスクリプトは決定論的な数値実験（乱数は使用しない）であり、
結果を見る前に以下の合否基準と失敗条件を固定して実行する。

【実験の構成】
(i) 発散が0でない2次元定常速度場
    u_c(x, y) = (0.4 sin(x) + 0.3 cos(y),  0.3 sin(y) - 0.2 sin(x))
    div u_c(x, y) = 0.4 cos(x) + 0.3 cos(y)（位置依存、有界・C^∞・大域リプシッツ）
    ・微小正方形 Ω_0（中心 X_0=(0.3, 0.2), 辺長 l=0.02）の境界 M=400 点を RK4 で t=0..1.5 まで追跡し、
      靴ひも公式による面積比 A(t)/A_0 を、中心点の軌道に沿って積分した
      J_theo(t) = exp(∫_0^t div u_c(χ(X_0, s)) ds) と比較する。
    ・刻み幅 Δt = 0.05, 0.025, 0.0125 の3段階で収束を確認する。
    ・可視化用に、有限サイズ正方形（辺長 0.40, 中心 (0.3, 0.2)）の変形も描く。
(ii) 発散が0の2次元定常速度場（細胞状渦流）
    u_i(x, y) = (sin(x) cos(y),  -cos(x) sin(y))
    div u_i(x, y) = 0 恒等的に成立。
    ・有限正方形（辺長 0.60, 中心 (0.9, 0.9)）の境界 M=400 点を RK4 で t=0..1.5 まで追跡する。
(iii) 非定常2次元速度場
    u_t(x, y, t) = (U,  V cos(ω t)),  U=1.0, V=1.0, ω=2π,  観測時刻 t_0=1.25.
    基準点 x_0=(0, 0) について、流線（t=t_0 で x_0 を通る曲線）、
    流跡線（t=0 に x_0 を出た粒子の t∈[0, 1.25] の軌道）、
    流脈線（τ∈[0, 1.25] に x_0 を出た粒子の t_0=1.25 における集合）を
    RK4 数値積分と解析式で比較し、図を作成する。

【事前固定の合否基準】
C1: (i) の微小領域（l=0.02, Δt=0.0125）で max_{t∈[0,1.5]} |A(t)/A_0 - J_theo(t)| < 1.0e-3。
C2: (i) の J_theo(1.5) の刻み幅誤差について、Δt を半分にしたときの差
    |J_{0.025} - J_{0.0125}| / |J_{0.05} - J_{0.025}| < 0.2（RK4 の 4次精度では ~1/16=0.0625 を期待）。
C3: (i) の微小領域で |A(1.5)/A_0 - J_theo(1.5)| が、有限領域（l=0.40）より小さいこと（点近似誤差の減少）。
C4: (ii) の発散0場（Δt=0.0125）で max_{t∈[0,1.5]} |A(t)/A_0 - 1| < 1.0e-4。
C5: (iii) の数値積分で得た流跡線・流脈線と解析式との最大差が < 1.0e-5。
C6: (iii) で t_0=1.25 における3曲線の y 座標の最大差がいずれのペアでも > 0.15（明確に異なる）。

【失敗条件（この条件では合わなくて正しい）】
F1: 発散が0でない場で、有限サイズの領域（l=0.40）の面積変化を、中心点1点だけの J_theo と
    そのまま比べると、領域内で div u が変わるため O(l^2) の差が残る（l→0 の極限で一致）。
F2: 空間分解能（境界の点数 M）や時間刻み Δt が粗すぎると、特に大きく曲がる境界で靴ひも公式の誤差が増える。
F3: 非定常流でも ω t_0 が 2π の整数倍だと、u_t=(U, V cos(ωt)) では流跡線と流脈線が一致する（偶然の一致）。
"""

import math
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

# 日本語フォント設定（Windows 環境で利用可能なフォントを自動選択）
rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False

OUT_DIR = pathlib.Path(__file__).resolve().parent.parent / "figs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def rk4_step(f, y, t, dt):
    k1 = f(y, t)
    k2 = f(y + 0.5 * dt * k1, t + 0.5 * dt)
    k3 = f(y + 0.5 * dt * k2, t + 0.5 * dt)
    k4 = f(y + dt * k3, t + dt)
    return y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def make_square_boundary(cx, cy, side, n_per_edge=100):
    half = 0.5 * side
    s = np.linspace(-half, half, n_per_edge, endpoint=False)
    bottom = np.column_stack([cx + s, np.full_like(s, cy - half)])
    right = np.column_stack([np.full_like(s, cx + half), cy + s])
    top = np.column_stack([cx - s, np.full_like(s, cy + half)])
    left = np.column_stack([np.full_like(s, cx - half), cy - s])
    return np.vstack([bottom, right, top, left])


def polygon_area(pts):
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


# --- (i) 発散 ≠ 0 ---
def u_comp(pos, t):
    x, y = pos[..., 0], pos[..., 1]
    return np.stack([
        0.4 * np.sin(x) + 0.3 * np.cos(y),
        0.3 * np.sin(y) - 0.2 * np.sin(x),
    ], axis=-1)


def div_u_comp(x, y):
    return 0.4 * np.cos(x) + 0.3 * np.cos(y)


def integrate_comp_with_J(x0, y0, T, dt):
    n_steps = int(round(T / dt))
    state = np.array([x0, y0, 0.0])  # [x, y, log J]

    def rhs(st, t):
        vx = 0.4 * math.sin(st[0]) + 0.3 * math.cos(st[1])
        vy = 0.3 * math.sin(st[1]) - 0.2 * math.sin(st[0])
        dv = div_u_comp(st[0], st[1])
        return np.array([vx, vy, dv])

    ts = np.zeros(n_steps + 1)
    Js = np.ones(n_steps + 1)
    for k in range(n_steps):
        state = rk4_step(rhs, state, k * dt, dt)
        ts[k + 1] = (k + 1) * dt
        Js[k + 1] = math.exp(state[2])
    return ts, Js


def integrate_patch(u_fn, pts0, T, dt, save_times=()):
    n_steps = int(round(T / dt))
    pts = pts0.copy()
    area0 = polygon_area(pts)
    ts = np.zeros(n_steps + 1)
    ratios = np.ones(n_steps + 1)
    snaps = {0.0: pts.copy()} if 0.0 in save_times else {}
    save_idx = {int(round(st / dt)): st for st in save_times}
    for k in range(n_steps):
        pts = rk4_step(u_fn, pts, k * dt, dt)
        ts[k + 1] = (k + 1) * dt
        ratios[k + 1] = polygon_area(pts) / area0
        if (k + 1) in save_idx:
            snaps[save_idx[k + 1]] = pts.copy()
    return ts, ratios, snaps


# --- (ii) 発散 = 0 ---
def u_incomp(pos, t):
    x, y = pos[..., 0], pos[..., 1]
    return np.stack([
        np.sin(x) * np.cos(y),
        -np.cos(x) * np.sin(y),
    ], axis=-1)


# --- (iii) 非定常流 ---
U_VAL = 1.0
V_VAL = 1.0
OMEGA_VAL = 2.0 * math.pi
T0_VAL = 1.25


def u_unsteady(pos, t):
    vy = V_VAL * np.cos(OMEGA_VAL * t)
    if pos.ndim == 1:
        return np.array([U_VAL, vy])
    out = np.empty_like(pos)
    out[..., 0] = U_VAL
    out[..., 1] = vy
    return out


def main():
    print(f"NumPy {np.__version__}, Matplotlib {matplotlib.__version__}")
    T = 1.5
    dts = [0.05, 0.025, 0.0125]
    cx, cy = 0.3, 0.2

    # (i) J_theo 刻み幅収束
    J_results = {}
    for dt in dts:
        ts_J, Js = integrate_comp_with_J(cx, cy, T, dt)
        J_results[dt] = (ts_J, Js)
    J_end = [J_results[dt][1][-1] for dt in dts]
    conv_ratio = abs(J_end[1] - J_end[2]) / abs(J_end[0] - J_end[1])
    print(f"(i) J_theo(1.5): dt=0.05 -> {J_end[0]:.12f}, dt=0.025 -> {J_end[1]:.12f}, dt=0.0125 -> {J_end[2]:.12f}")
    print(f"    step-halving diff ratio = {conv_ratio:.6f} (limit < 0.2)")

    # (i) 微小領域と有限領域
    dt = 0.0125
    ts_J, Js = J_results[dt]
    pts_tiny = make_square_boundary(cx, cy, 0.02, n_per_edge=100)
    ts_c, ratio_tiny, _ = integrate_patch(u_comp, pts_tiny, T, dt)
    pts_fin = make_square_boundary(cx, cy, 0.40, n_per_edge=100)
    _, ratio_fin, snaps_c = integrate_patch(u_comp, pts_fin, T, dt, save_times=(0.0, 0.75, 1.5))

    err_tiny = float(np.max(np.abs(ratio_tiny - Js)))
    err_tiny_end = float(abs(ratio_tiny[-1] - Js[-1]))
    err_fin_end = float(abs(ratio_fin[-1] - Js[-1]))
    print(f"(i) tiny (l=0.02): A(1.5)/A0 = {ratio_tiny[-1]:.8f}, J_theo(1.5) = {Js[-1]:.8f}, max_err = {err_tiny:.3e}")
    print(f"(i) finite (l=0.40): A(1.5)/A0 = {ratio_fin[-1]:.8f}, end_err vs center J = {err_fin_end:.3e}")

    # (ii) 発散0の場
    pts_inc = make_square_boundary(0.9, 0.9, 0.60, n_per_edge=100)
    ts_i, ratio_inc, snaps_i = integrate_patch(u_incomp, pts_inc, T, dt, save_times=(0.0, 0.75, 1.5))
    err_inc = float(np.max(np.abs(ratio_inc - 1.0)))
    print(f"(ii) incomp (l=0.60): A(1.5)/A0 = {ratio_inc[-1]:.10f}, max|A/A0 - 1| = {err_inc:.3e}")

    # (iii) 非定常流: 流線・流跡線・流脈線
    # 解析式 (x ∈ [0, U*T0])
    n_grid = 250
    s_vals = np.linspace(0.0, T0_VAL, n_grid)
    x_grid = U_VAL * s_vals
    y_stream_ana = np.zeros_like(x_grid)  # cos(2π*1.25)=0
    y_path_ana = (V_VAL / OMEGA_VAL) * np.sin(OMEGA_VAL * s_vals)
    y_streak_ana = (V_VAL / OMEGA_VAL) * (math.sin(OMEGA_VAL * T0_VAL) - np.sin(OMEGA_VAL * (T0_VAL - s_vals)))

    # 数値積分による流跡線 (t=0..1.25, dt=0.005)
    dt_p = 0.005
    n_p = int(round(T0_VAL / dt_p))
    pos_p = np.zeros((n_p + 1, 2))
    t_p = np.linspace(0.0, T0_VAL, n_p + 1)
    for k in range(n_p):
        pos_p[k + 1] = rk4_step(u_unsteady, pos_p[k], t_p[k], dt_p)
    y_path_ana_p = (V_VAL / OMEGA_VAL) * np.sin(OMEGA_VAL * t_p)
    err_path_num = float(np.max(np.abs(pos_p[:, 1] - y_path_ana_p)))

    # 数値積分による流脈線 (放出時刻 τ_j ∈ [0, 1.25] を 101 点取り、各粒子を τ_j -> t_0 へ RK4 で積分)
    n_tau = 101
    taus = np.linspace(0.0, T0_VAL, n_tau)
    streak_pts = np.zeros((n_tau, 2))
    for j, tau in enumerate(taus):
        dur = T0_VAL - tau
        if dur <= 0.0:
            continue
        m_sub = max(1, int(math.ceil(dur / 0.005)))
        h = dur / m_sub
        st = np.array([0.0, 0.0])
        for k in range(m_sub):
            st = rk4_step(u_unsteady, st, tau + k * h, h)
        streak_pts[j] = st
    y_streak_ana_tau = (V_VAL / OMEGA_VAL) * (math.sin(OMEGA_VAL * T0_VAL) - np.sin(OMEGA_VAL * taus))
    err_streak_num = float(np.max(np.abs(streak_pts[:, 1] - y_streak_ana_tau)))

    diff_sp = float(np.max(np.abs(y_stream_ana - y_path_ana)))
    diff_sk = float(np.max(np.abs(y_stream_ana - y_streak_ana)))
    diff_pk = float(np.max(np.abs(y_path_ana - y_streak_ana)))
    print(f"(iii) num vs ana: path_err={err_path_num:.3e}, streak_err={err_streak_num:.3e}")
    print(f"(iii) pairwise max |Δy|: stream-path={diff_sp:.4f}, stream-streak={diff_sk:.4f}, path-streak={diff_pk:.4f}")

    # --- 合否判定 ---
    assert err_tiny < 1.0e-3, f"C1 failed: {err_tiny}"
    assert conv_ratio < 0.2, f"C2 failed: {conv_ratio}"
    assert err_tiny_end < err_fin_end, f"C3 failed: {err_tiny_end} >= {err_fin_end}"
    assert err_inc < 1.0e-4, f"C4 failed: {err_inc}"
    assert max(err_path_num, err_streak_num) < 1.0e-5, f"C5 failed: {err_path_num}, {err_streak_num}"
    assert min(diff_sp, diff_sk, diff_pk) > 0.15, f"C6 failed: {(diff_sp, diff_sk, diff_pk)}"
    print("ALL CRITERIA C1-C6 PASSED.")

    # --- 図1: ch01_area.pdf ---
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.45))

    # パネル(a): 発散 ≠ 0 の変形
    ax = axes[0]
    xs = np.linspace(-0.2, 1.35, 16)
    ys = np.linspace(-0.2, 1.05, 13)
    XX, YY = np.meshgrid(xs, ys)
    UV = u_comp(np.stack([XX, YY], axis=-1), 0.0)
    ax.quiver(XX, YY, UV[..., 0], UV[..., 1], color="#bbbbbb", alpha=0.8, scale=8.0, width=0.004)
    colors = {0.0: "#1F4E79", 0.75: "#B35C00", 1.5: "#A12A2A"}
    for tv, poly in snaps_c.items():
        poly_c = np.vstack([poly, poly[0]])
        ax.fill(poly_c[:, 0], poly_c[:, 1], color=colors[tv], alpha=0.20)
        ax.plot(poly_c[:, 0], poly_c[:, 1], color=colors[tv], lw=1.6, label=f"$t={tv:.2f}$")
    ax.set_title("(a) 圧縮性の場（$\\nabla\\cdot\\boldsymbol{u}\\neq 0$）", fontsize=10)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax.set_aspect("equal")
    ax.set_xlim(-0.1, 1.3)
    ax.set_ylim(-0.1, 1.0)
    ax.legend(fontsize=7.5, loc="upper left", framealpha=0.9)

    # パネル(b): 発散 = 0 の変形
    ax = axes[1]
    xs2 = np.linspace(0.4, 2.7, 16)
    ys2 = np.linspace(0.1, 1.4, 13)
    XX2, YY2 = np.meshgrid(xs2, ys2)
    UV2 = u_incomp(np.stack([XX2, YY2], axis=-1), 0.0)
    ax.quiver(XX2, YY2, UV2[..., 0], UV2[..., 1], color="#bbbbbb", alpha=0.8, scale=12.0, width=0.004)
    for tv, poly in snaps_i.items():
        poly_c = np.vstack([poly, poly[0]])
        ax.fill(poly_c[:, 0], poly_c[:, 1], color=colors[tv], alpha=0.20)
        ax.plot(poly_c[:, 0], poly_c[:, 1], color=colors[tv], lw=1.6, label=f"$t={tv:.2f}$")
    ax.set_title("(b) 非圧縮の場（$\\nabla\\cdot\\boldsymbol{u}=0$）", fontsize=10)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax.set_aspect("equal")
    ax.set_xlim(0.4, 2.65)
    ax.set_ylim(0.1, 1.4)
    ax.legend(fontsize=7.5, loc="upper right", framealpha=0.9)

    # パネル(c): 面積比の比較
    ax = axes[2]
    ax.plot(ts_J, Js, color="#1F4E79", lw=2.0, label="理論 $J=\\exp\\int\\nabla\\cdot\\boldsymbol{u}\\,\\mathrm{d}s$")
    ax.plot(ts_c[::6], ratio_tiny[::6], "o", color="#B35C00", ms=4.0, label="微小正方形 ($\\ell=0.02$)")
    ax.plot(ts_c, ratio_fin, "--", color="#A12A2A", lw=1.3, label="有限正方形 ($\\ell=0.40$)")
    ax.plot(ts_i, ratio_inc, "-", color="#2E6B30", lw=1.8, label="非圧縮場 ($\\ell=0.60$)")
    ax.set_title("(c) 面積比 $A(t)/A_0$ と $J(t)$ の比較", fontsize=10)
    ax.set_xlabel("$t$")
    ax.set_ylabel("$A(t)/A_0$")
    ax.set_ylim(0.9, 2.95)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.2, loc="upper left", framealpha=0.9)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "ch01_area.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- 図2: ch01_lines.pdf ---
    fig, ax = plt.subplots(figsize=(6.8, 3.1))
    ax.plot(x_grid, y_stream_ana, color="#1F4E79", lw=2.0, label="流線（$t_0=1.25\\,\\mathrm{s}$ で固定）: $y=0$")
    ax.plot(x_grid, y_path_ana, color="#B35C00", lw=1.8, label="流跡線（$t=0$ に原点発）: $\\frac{V}{\\omega}\\sin(\\frac{\\omega x}{U})$")
    ax.plot(x_grid, y_streak_ana, color="#A12A2A", lw=1.8, ls="--", label="流脈線（$\\tau\\in[0,t_0]$ に原点放出）: $\\frac{V}{\\omega}(1-\\cos\\frac{\\omega x}{U})$")
    # 数値積分の点を間引いて重ねる
    ax.plot(pos_p[::18, 0], pos_p[::18, 1], "o", color="#B35C00", ms=4.2, mfc="white", mew=1.1, label="数値積分（流跡線）")
    ax.plot(streak_pts[::8, 0], streak_pts[::8, 1], "s", color="#A12A2A", ms=4.0, mfc="white", mew=1.1, label="数値積分（流脈線）")
    ax.scatter([0.0], [0.0], color="black", s=36, zorder=5)
    ax.annotate("基準点 $\\boldsymbol{x}_0=(0,0)$", xy=(0.0, 0.0), xytext=(0.07, -0.14),
                arrowprops=dict(arrowstyle="->", lw=0.8), fontsize=8.5)
    ax.set_xlabel("$x\\ [\\mathrm{m}]$")
    ax.set_ylabel("$y\\ [\\mathrm{m}]$")
    ax.set_xlim(-0.04, 1.32)
    ax.set_ylim(-0.22, 0.37)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.6, loc="upper right", ncol=1, framealpha=0.92)
    ax.set_title("非定常流 $\\boldsymbol{u}=(1,\\,\\cos(2\\pi t))$ における3本の曲線（$t_0=1.25\\,\\mathrm{s}$）", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "ch01_lines.pdf", bbox_inches="tight")
    plt.close(fig)

    print(f"Saved figures to {OUT_DIR}")


if __name__ == "__main__":
    main()
