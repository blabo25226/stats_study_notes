"""SV4 第4章「一般の拡散過程の初到達」の数値実験（E1・E2・E3）と図の生成。

実行: PYTHONIOENCODING=utf-8 python sim_ch04.py
結果は sim_ch04_results.json に保存し、図は ../figs/ に PDF で出力する。
不合格の基準が1つでもあれば、そのまま記録して非0で終了する。

以下は実行の前に書いて固定した設定・合格基準・失敗条件であり、結果を見た後で変えない。

実験(E1) 有限差分による OU 過程の最小固有値（決定論的実験）
  対象: dX = -theta X dt + sigma dW（theta = 1, sigma = 1）を区間 [0, R] で打ち切り、
        左端 0 で吸収（u=0）、右端 R で反射（u'(R)=0）。
  理論値: 半直線 (0, infty) で 0 吸収のときの主固有値（指数減衰率）は theta = 1.0。
  離散化: 格子点 x_i = i*h（i=1..N, h=R/N）での 2 次中心差分。右端 i=N の反射条件は
          仮想点 u_{N+1} = u_{N-1} で課す（u_xx(R) ≈ 2(u_{N-1} - u_N)/h^2、u_x(R) = 0）。
          対称化した相似変換（スピード測度の平方根）で実対称三重対角行列にして最小固有値 nu_1(N, R) を求める。
  設定: (a) R = 6.0 固定で N in {50, 100, 200, 400}。
        (b) N = 200 固定で R in {3.0, 4.0, 5.0, 6.0}。
  合格基準 (E1a): R = 6.0, N = 400 で |nu_1(400, 6) - 1.0| < 1e-3。
  合格基準 (E1b): R = 6.0 で |nu_1(N, 6) - 1.0| が N の増加に対して狭義に減少すること
                  （N=50 -> 100 -> 200 -> 400）。
  合格基準 (E1c): N = 200 で |nu_1(200, R) - 1.0| が R=3.0 より R=6.0 で小さいこと
                  （打ち切りの影響を数値で確認）。
  失敗条件: (E1a)(E1b)(E1c) のいずれかが成り立たない。

実験(E2) クラマースの公式と平均初到達時刻の厳密な二重積分公式の比較（決定論的実験）
  対象: 二重井戸ポテンシャル U(x) = x^4/4 - x^2/2（井戸底 x_a = -1, 頂上 x_b = 0, Delta U = 1/4,
        U''(-1) = 2, U''(0) = -1）。dX = -U'(X) dt + sqrt(2D) dW。吸収端 r = 1.0（頂上の向こう）。
  厳密値: m_exact(-1) = (1/D) int_{-1}^{1} exp(U(y)/D) [int_{-infty}^{y} exp(-U(z)/D) dz] dy。
          左端の自然境界を -M（M=4.0）で打ち切り、指数オーバーフローを避けるため
          U(y)/D - U(z)/D の形（log-sum-exp / 平行移動）で数値積分（scipy.integrate.quad 併用）。
  クラマース近似: T_K(D) = (2 pi / sqrt(U''(-1) |U''(0)|)) exp(Delta U / D) = sqrt(2) pi exp(1/(4D))。
  設定: D in {0.25, 0.125, 0.0625, 0.03125, 0.02}（障壁の高さ Delta U / D in {1, 2, 4, 8, 12.5}）。
  合格基準 (E2a): D = 0.02（Delta U / D = 12.5）で |m_exact(-1) / T_K(D) - 1.0| < 0.05。
  合格基準 (E2b): D が 0.125 -> 0.0625 -> 0.03125 -> 0.02 と小さくなるにつれて
                  |m_exact(-1) / T_K(D) - 1.0| が単調に減少すること。
  失敗条件: (E2a) または (E2b) が成り立たない。

実験(E3) OU 過程の壁 0 への初到達シミュレーション（乱数実験）
  対象: dX = -theta X dt + sigma dW（theta = 1, sigma = 1, x_0 = 1.5）, T = inf{t > 0: X_t <= 0}。
  理論値: S(t) = 2 Phi(x_0 / sqrt(s(t))) - 1, s(t) = sigma^2 (e^{2 theta t} - 1) / (2 theta)。
  評価時刻: t in {0.25, 0.5, 1.0, 1.5, 2.0, 3.0}（6時点）。
  シード: [20270101, 20270102, 20270103]（3本、各シード独立に R = 100000 本の道）。
  方法:
    (a) 粗い離散監視: 厳密 OU 遷移（dt = 0.05）で格子点上の X_n <= 0 のみを判定（通過見逃しあり）。
    (b) 細かい離散監視 + ブラウン橋補正: 厳密 OU 遷移（dt = 0.005）に加え、各区間 [t_n, t_{n+1}] で
        X_n > 0 かつ X_{n+1} > 0 のときの近似通過確率 exp(-2 X_n X_{n+1} / (sigma^2 dt)) で到達を判定
        （OU 過程の小さい dt 上での定数ドリフト近似）。
  合格基準 (E3a): 方法(b) で 6時点 x 3シード = 18 個すべての比較において
                  |S_hat(t) - S(t)| <= 3.5 * MCSE（3シードx6時点の多重比較を考慮した事前基準）。
                  MCSE = sqrt(S_hat(1 - S_hat) / R)。
  合格基準 (E3b): 粗い方法(a) が、t in {0.5, 1.0, 1.5, 2.0} の 4時点 x 3シード = 12 個すべてで
                  S_hat_a(t) - S(t) > 3 * MCSE_a（到達を見逃すため生存確率を過大評価する）。
  失敗条件: (E3a) または (E3b) の1個でも破れたら不合格としてそのまま記録する。
"""
import json
import pathlib
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import integrate, linalg
from scipy.stats import norm

HERE = pathlib.Path(__file__).resolve().parent
FIGS = HERE.parent / "figs"
FIGS.mkdir(exist_ok=True)
OUT_JSON = HERE / "sim_ch04_results.json"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "mathtext.fontset": "cm",
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ---- 共通関数 ----
def ou_surv_exact(t, x0=1.5, theta=1.0, sigma=1.0):
    t = np.asarray(t, dtype=np.float64)
    s = sigma**2 * np.expm1(2.0 * theta * t) / (2.0 * theta)
    return 2.0 * norm.cdf(x0 / np.sqrt(s)) - 1.0


def ou_fd_min_eig(N, R, theta=1.0, sigma=1.0):
    """OU 過程 on [0, R], u(0)=0, u'(R)=0 の -L の最小固有値（実対称三重対角化）。"""
    h = R / N
    x = np.arange(1, N + 1, dtype=np.float64) * h  # x_1,...,x_N (= R)
    # 離散作用素: (-L u)_i = -(sigma^2/(2 h^2))(u_{i-1} - 2 u_i + u_{i+1})
    #                        + theta x_i (u_{i+1} - u_{i-1}) / (2 h)
    # i=N で u_{N+1} = u_{N-1} を代入: (-L u)_N = -(sigma^2/h^2)(u_{N-1} - u_N)
    main = np.full(N, sigma**2 / (h**2), dtype=np.float64)
    lower = np.zeros(N - 1, dtype=np.float64)  # A[i, i-1] for i=1..N-1 (0-indexed)
    upper = np.zeros(N - 1, dtype=np.float64)  # A[i, i+1] for i=0..N-2
    for i in range(N):
        if i > 0:
            if i < N - 1:
                lower[i - 1] = -sigma**2 / (2.0 * h**2) - theta * x[i] / (2.0 * h)
            else:
                lower[i - 1] = -sigma**2 / (h**2)
        if i < N - 1:
            upper[i] = -sigma**2 / (2.0 * h**2) + theta * x[i] / (2.0 * h)

    # 相似変換で対称化: d_0 = 1, d_i = d_{i-1} * sqrt(lower[i-1] / upper[i-1])
    # （すべて負のとき比は正。Peclet条件 h*theta*R/sigma^2 < 1 を確認）
    assert np.all(lower < 0) and np.all(upper < 0), (
        f"Non-negative off-diagonal for N={N}, R={R}; refine grid."
    )
    sub = np.sqrt(lower * upper)
    evals = linalg.eigh_tridiagonal(main, -sub, eigvals_only=True, select="i", select_range=(0, 1))
    return float(evals[0]), float(evals[1])


def ou_fd_survival(times, x0, N=300, R=6.0, theta=1.0, sigma=1.0, K=40):
    """有限差分固有関数展開による OU 過程 on [0, R] の生存確率 S(t, x0)。"""
    h = R / N
    x = np.arange(1, N + 1, dtype=np.float64) * h
    main = np.full(N, sigma**2 / (h**2), dtype=np.float64)
    lower = np.zeros(N - 1, dtype=np.float64)
    upper = np.zeros(N - 1, dtype=np.float64)
    for i in range(N):
        if i > 0:
            lower[i - 1] = (
                -sigma**2 / (2.0 * h**2) - theta * x[i] / (2.0 * h)
                if i < N - 1
                else -sigma**2 / (h**2)
            )
        if i < N - 1:
            upper[i] = -sigma**2 / (2.0 * h**2) + theta * x[i] / (2.0 * h)
    # D A D^{-1} が対称になるよう d_i = sqrt(prod_{j<i} upper[j]/lower[j])
    log_d = np.zeros(N, dtype=np.float64)
    for i in range(1, N):
        log_d[i] = log_d[i - 1] + 0.5 * np.log(upper[i - 1] / lower[i - 1])
    sub = np.sqrt(lower * upper)
    evals, evecs = linalg.eigh_tridiagonal(
        main, -sub, select="i", select_range=(0, K - 1)
    )
    # 元の固有ベクトル u = D^{-1} v（ただし D^{-1} diag(v) * (D 1)）
    # (exp(-tA) 1)_i = sum_k exp(-evals[k] t) * (v_k[i] / d[i]) * (v_k^T d)
    # シフトして数値安定化
    max_ld = np.max(log_d)
    d_scaled = np.exp(log_d - max_ld)
    coeffs = d_scaled @ evecs  # length K
    # x0 に最も近い格子点で線形補間
    idx = int(np.searchsorted(x, x0)) - 1
    idx = max(0, min(N - 2, idx))
    w = (x0 - x[idx]) / h
    v_at_x0 = (1.0 - w) * evecs[idx, :] * np.exp(-(log_d[idx] - max_ld)) + \
              w * evecs[idx + 1, :] * np.exp(-(log_d[idx + 1] - max_ld))
    # u(t, x0) = sum_k coeffs[k] * v_at_x0[k] * exp(-evals[k] * t)
    times = np.asarray(times, dtype=np.float64)
    out = (coeffs * v_at_x0) @ np.exp(-np.outer(evals, times))
    return out


def double_well_U(x):
    return 0.25 * x**4 - 0.5 * x**2


def double_well_mfpt_exact(D, x_start=-1.0, r=1.0, M=4.0):
    """m(x_start) = (1/D) int_{x_start}^{r} int_{-M}^{y} exp((U(y)-U(z))/D) dz dy.

    数値オーバーフローを避けるため、二重積分の各 y でシフトして計算する。
    """
    Ua = double_well_U(-1.0)
    # 固定格子（Simpson/台形）だと D=0.02 で急峻になるため、適応積分 + exp スケール分離を使う
    def inner_scaled(y):
        # Z_scaled(y) = int_{-M}^{y} exp(-(U(z) - Ua)/D) dz
        val, _ = integrate.quad(
            lambda z: np.exp(-(double_well_U(z) - Ua) / D),
            -M, y,
            points=[-1.0],
            epsabs=1e-13, epsrel=1e-11, limit=200,
        )
        return val

    # 外側の積分: exp((U(y) - Ua)/D) * Z_scaled(y) / D
    # Delta U = 0.25, D = 0.02 でも 0.25/0.02 = 12.5 なので exp(12.5) ~ 2.7e5 で安全に計算可能
    val, err = integrate.quad(
        lambda y: np.exp((double_well_U(y) - Ua) / D) * inner_scaled(y) / D,
        x_start, r,
        points=[0.0],
        epsabs=1e-12, epsrel=1e-10, limit=200,
    )
    return float(val), float(err)


def kramers_double_well(D):
    # U(-1) = -1/4, U(0) = 0, Delta U = 1/4, U''(-1) = 2, |U''(0)| = 1
    return float((2.0 * np.pi / np.sqrt(2.0 * 1.0)) * np.exp(0.25 / D))


def simulate_ou_hitting(seed, R=100000, dt=0.05, t_max=3.0, x0=1.5, theta=1.0, sigma=1.0,
                        use_bridge=False):
    """厳密 OU 遷移で [0, t_max] を模擬し、0 への到達時刻 T を返す（未到達は inf）。"""
    rng = np.random.default_rng(seed)
    n_steps = int(round(t_max / dt))
    a = np.exp(-theta * dt)
    sd = sigma * np.sqrt(-np.expm1(-2.0 * theta * dt) / (2.0 * theta))
    X = np.full(R, x0, dtype=np.float64)
    alive = np.ones(R, dtype=bool)
    hit_time = np.full(R, np.inf, dtype=np.float64)

    for step in range(1, n_steps + 1):
        idx = np.flatnonzero(alive)
        if idx.size == 0:
            break
        x_prev = X[idx]
        z = rng.standard_normal(idx.size)
        x_next = a * x_prev + sd * z
        hit = x_next <= 0.0
        if use_bridge:
            pos = ~hit
            if np.any(pos):
                p_cross = np.exp(-2.0 * x_prev[pos] * x_next[pos] / (sigma**2 * dt))
                u = rng.random(np.count_nonzero(pos))
                hit[pos] = u < p_cross
        if np.any(hit):
            hit_idx = idx[hit]
            hit_time[hit_idx] = step * dt
            alive[hit_idx] = False
        stay_idx = idx[~hit]
        X[stay_idx] = x_next[~hit]

    return hit_time


def run_all():
    t0 = time.perf_counter()
    results = {"E1": {}, "E2": {}, "E3": {}}

    # ---- E1 ----
    print("=== E1: Finite-difference minimum eigenvalue for OU on [0, R] ===")
    N_list = [50, 100, 200, 400]
    e1_grid = []
    for N in N_list:
        nu1, nu2 = ou_fd_min_eig(N=N, R=6.0)
        e1_grid.append({"N": N, "R": 6.0, "nu1": nu1, "nu2": nu2, "err": abs(nu1 - 1.0)})
        print(f"  R=6.0, N={N:3d}: nu1={nu1:.8f}, |nu1-1|={abs(nu1-1.0):.2e}, nu2={nu2:.6f}")

    R_list = [3.0, 4.0, 5.0, 6.0]
    e1_trunc = []
    for R in R_list:
        nu1, nu2 = ou_fd_min_eig(N=200, R=R)
        e1_trunc.append({"N": 200, "R": R, "nu1": nu1, "nu2": nu2, "err": abs(nu1 - 1.0)})
        print(f"  N=200, R={R:.1f}: nu1={nu1:.8f}, |nu1-1|={abs(nu1-1.0):.2e}, nu2={nu2:.6f}")

    e1a_pass = e1_grid[-1]["err"] < 1e-3
    e1b_pass = all(e1_grid[i]["err"] > e1_grid[i + 1]["err"] for i in range(len(e1_grid) - 1))
    e1c_pass = e1_trunc[-1]["err"] < e1_trunc[0]["err"]
    results["E1"] = {
        "grid_refinement": e1_grid,
        "truncation_sweep": e1_trunc,
        "criteria": {"E1a": e1a_pass, "E1b": e1b_pass, "E1c": e1c_pass},
    }
    print(f"  E1 pass: E1a={e1a_pass}, E1b={e1b_pass}, E1c={e1c_pass}")

    # ---- E2 ----
    print("=== E2: Kramers formula vs exact double-integral MFPT ===")
    D_list = [0.25, 0.125, 0.0625, 0.03125, 0.02]
    e2_rows = []
    for D in D_list:
        m_ex, m_err = double_well_mfpt_exact(D)
        t_k = kramers_double_well(D)
        ratio = m_ex / t_k
        e2_rows.append({
            "D": D,
            "barrier_over_D": 0.25 / D,
            "m_exact": m_ex,
            "quad_err": m_err,
            "T_K": t_k,
            "ratio": ratio,
            "abs_rel_err": abs(ratio - 1.0),
        })
        print(f"  D={D:7.5f} (dU/D={0.25/D:4.1f}): m={m_ex:12.4f}, T_K={t_k:12.4f}, ratio={ratio:.5f}")

    e2a_pass = e2_rows[-1]["abs_rel_err"] < 0.05
    # D in {0.125, 0.0625, 0.03125, 0.02} -> indices 1,2,3,4
    e2b_pass = all(e2_rows[i]["abs_rel_err"] > e2_rows[i + 1]["abs_rel_err"] for i in range(1, 4))
    results["E2"] = {
        "rows": e2_rows,
        "criteria": {"E2a": e2a_pass, "E2b": e2b_pass},
    }
    print(f"  E2 pass: E2a={e2a_pass}, E2b={e2b_pass}")

    # ---- E3 ----
    print("=== E3: OU hitting time Monte Carlo vs closed form ===")
    seeds = [20270101, 20270102, 20270103]
    times_eval = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0]
    S_exact = {t: float(ou_surv_exact(t, x0=1.5, theta=1.0, sigma=1.0)) for t in times_eval}
    R_mc = 100000
    e3_rows = []
    e3a_max_z = 0.0
    e3a_pass = True
    e3b_pass = True
    t_grid_plot = np.linspace(0.02, 3.0, 150)
    surv_mc_plot = None

    for seed in seeds:
        hit_a = simulate_ou_hitting(seed, R=R_mc, dt=0.05, t_max=3.0, use_bridge=False)
        hit_b = simulate_ou_hitting(seed + 1000, R=R_mc, dt=0.005, t_max=3.0, use_bridge=True)
        if seed == seeds[0]:
            surv_mc_plot = np.array([np.mean(hit_b > tt) for tt in t_grid_plot])
            surv_coarse_plot = np.array([np.mean(hit_a > tt) for tt in t_grid_plot])
        seed_rec = {"seed": seed, "points": []}
        for t in times_eval:
            sa = float(np.mean(hit_a > t))
            ma = float(np.sqrt(sa * (1.0 - sa) / R_mc))
            sb = float(np.mean(hit_b > t))
            mb = float(np.sqrt(sb * (1.0 - sb) / R_mc))
            st = S_exact[t]
            zb = (sb - st) / mb
            za = (sa - st) / ma
            e3a_max_z = max(e3a_max_z, abs(zb))
            if abs(zb) > 3.5:
                e3a_pass = False
            if t in (0.5, 1.0, 1.5, 2.0) and not (za > 3.0):
                e3b_pass = False
            seed_rec["points"].append({
                "t": t, "S_exact": st,
                "S_coarse": sa, "mcse_coarse": ma, "z_coarse": za,
                "S_fine_bridge": sb, "mcse_fine": mb, "z_fine": zb,
            })
        e3_rows.append(seed_rec)
        print(f"  seed={seed}: max |z_fine|={max(abs(p['z_fine']) for p in seed_rec['points']):.3f}, "
              f"min z_coarse(0.5..2.0)={min(p['z_coarse'] for p in seed_rec['points'] if p['t'] in (0.5,1.0,1.5,2.0)):.2f}")

    results["E3"] = {
        "R": R_mc,
        "seeds": seeds,
        "dt_coarse": 0.05,
        "dt_fine_bridge": 0.005,
        "rows": e3_rows,
        "max_abs_z_fine": e3a_max_z,
        "criteria": {"E3a": e3a_pass, "E3b": e3b_pass},
    }
    print(f"  E3 pass: E3a={e3a_pass} (max|z|={e3a_max_z:.3f}), E3b={e3b_pass}")

    # ---- 図の生成 ----
    # 図1: ch04_opening.pdf (OU sample paths + 3-way survival comparison)
    rng_fig = np.random.default_rng(20270401)
    dt_p = 0.005
    n_p = int(round(3.0 / dt_p))
    t_p = np.linspace(0.0, 3.0, n_p + 1)
    a_p = np.exp(-dt_p)
    sd_p = np.sqrt(-np.expm1(-2.0 * dt_p) / 2.0)
    paths = []
    hit_times_fig = []
    for _ in range(3):
        x = np.empty(n_p + 1)
        x[0] = 1.5
        ht = None
        for k in range(n_p):
            x[k + 1] = a_p * x[k] + sd_p * rng_fig.standard_normal()
            if ht is None and x[k + 1] <= 0.0:
                ht = (k + 1) * dt_p
                x[k + 1] = 0.0
                x[k + 2:] = np.nan
                break
        paths.append(x)
        hit_times_fig.append(ht)

    s_closed_plot = ou_surv_exact(t_grid_plot, x0=1.5, theta=1.0, sigma=1.0)
    s_eig_plot = ou_fd_survival(t_grid_plot, x0=1.5, N=300, R=6.0, theta=1.0, sigma=1.0, K=40)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.55))
    colors = ["#1F4E79", "#2E6B30", "#B35C00"]
    labels_p = ["Path 1", "Path 2", "Path 3"]
    for x, ht, col, lab in zip(paths, hit_times_fig, colors, labels_p):
        ax1.plot(t_p, x, color=col, lw=1.25, label=lab + (f" ($T={ht:.2f}$)" if ht is not None else " ($T>3$)"))
        if ht is not None:
            ax1.scatter([ht], [0.0], color=col, s=26, zorder=5)
    ax1.axhline(0.0, color="#A12A2A", lw=1.1, ls="--", label="Barrier $x=0$")
    ax1.set_xlim(0, 3.0)
    ax1.set_ylim(-0.25, 2.35)
    ax1.set_xlabel("$t$")
    ax1.set_ylabel("$X_t$")
    ax1.set_title("(a) OU sample paths ($\\theta=1,\\ \\sigma=1,\\ x_0=1.5$)")
    ax1.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.92, edgecolor="#cccccc")
    ax1.grid(alpha=0.22)

    ax2.plot(t_grid_plot, s_closed_plot, color="#1F4E79", lw=2.2, label="Closed form (Thm 4.8)")
    ax2.plot(t_grid_plot, s_eig_plot, color="#A12A2A", lw=1.35, ls="--", label="FD eigenexpansion ($R=6$)")
    ax2.plot(t_grid_plot[::5], surv_mc_plot[::5], "o", ms=3.5, mfc="none", mec="#2E6B30", mew=1.0,
             label="MC + bridge ($\\Delta t=0.005$)")
    ax2.plot(t_grid_plot, surv_coarse_plot, color="#B35C00", lw=1.2, ls=":", label="Coarse monitoring ($\\Delta t=0.05$)")
    ax2.set_xlim(0, 3.0)
    ax2.set_ylim(0, 1.04)
    ax2.set_xlabel("$t$")
    ax2.set_ylabel("$S(t) = \\mathrm{P}_{1.5}(T > t)$")
    ax2.set_title("(b) Survival function: 3 methods + coarse Euler")
    ax2.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.92, edgecolor="#cccccc")
    ax2.grid(alpha=0.22)

    fig.tight_layout(pad=1.3)
    fig.savefig(FIGS / "ch04_opening.pdf", bbox_inches="tight")
    plt.close(fig)

    # 図2: ch04_mfpt.pdf (Exact MFPT vs Kramers formula & ratio)
    dU_vals = np.array([r["barrier_over_D"] for r in e2_rows])
    m_vals = np.array([r["m_exact"] for r in e2_rows])
    tk_vals = np.array([r["T_K"] for r in e2_rows])
    rat_vals = np.array([r["ratio"] for r in e2_rows])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.45))
    ax1.semilogy(dU_vals, m_vals, "o-", color="#1F4E79", lw=1.7, ms=5.5, label="Exact double integral")
    ax1.semilogy(dU_vals, tk_vals, "s--", color="#A12A2A", lw=1.4, ms=5.0, label="Kramers $T_{\\mathrm{K}}$")
    ax1.set_xlabel("Barrier height $\\Delta U / D$")
    ax1.set_ylabel("Mean first passage time $m(-1)$")
    ax1.set_title("(a) MFPT vs barrier height (log scale)")
    ax1.legend(loc="upper left", fontsize=8.2, frameon=True, framealpha=0.92, edgecolor="#cccccc")
    ax1.grid(alpha=0.22, which="both")

    ax2.plot(dU_vals, rat_vals, "o-", color="#2E6B30", lw=1.7, ms=5.5, label="$m(-1) / T_{\\mathrm{K}}$")
    ax2.axhline(1.0, color="#555555", lw=1.0, ls="--", label="Asymptotic limit $1$")
    ax2.set_xlabel("Barrier height $\\Delta U / D$")
    ax2.set_ylabel("Ratio $m(-1) / T_{\\mathrm{K}}$")
    ax2.set_ylim(0.88, max(rat_vals) * 1.12)
    ax2.set_title("(b) Convergence of ratio to $1$")
    ax2.legend(loc="upper right", fontsize=8.2, frameon=True, framealpha=0.92, edgecolor="#cccccc")
    ax2.grid(alpha=0.22)

    fig.tight_layout(pad=1.3)
    fig.savefig(FIGS / "ch04_mfpt.pdf", bbox_inches="tight")
    plt.close(fig)

    # 図3: ch04_eigen.pdf (Eigenfunctions and truncated series convergence on (0,1))
    xs = np.linspace(0.0, 1.0, 300)
    def bm_surv_series(x, t, M_terms, sigma=1.0, a=1.0):
        s = np.zeros_like(x, dtype=np.float64)
        for k in range(M_terms):
            n = 2 * k + 1
            nu = (n * np.pi * sigma / a) ** 2 / 2.0
            s += (4.0 / (n * np.pi)) * np.sin(n * np.pi * x / a) * np.exp(-nu * t)
        return s

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.45))
    for n, col, ls in [(1, "#1F4E79", "-"), (2, "#2E6B30", "--"), (3, "#B35C00", "-.")]:
        ax1.plot(xs, np.sqrt(2.0) * np.sin(n * np.pi * xs), color=col, lw=1.6, ls=ls,
                 label=f"$\\varphi_{n}(x)=\\sqrt{{2}}\\sin({n}\\pi x)$")
    ax1.axhline(0.0, color="#888888", lw=0.7)
    ax1.set_xlim(0, 1.0)
    ax1.set_ylim(-1.6, 1.85)
    ax1.set_xlabel("$x$")
    ax1.set_ylabel("$\\varphi_n(x)$")
    ax1.set_title("(a) First three eigenfunctions on $(0,1)$")
    ax1.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.92, edgecolor="#cccccc")
    ax1.grid(alpha=0.22)

    t_plot = 0.03
    s_ref = bm_surv_series(xs, t_plot, 60)
    s_1 = bm_surv_series(xs, t_plot, 1)
    s_2 = bm_surv_series(xs, t_plot, 2)
    s_3 = bm_surv_series(xs, t_plot, 3)
    ax2.plot(xs, s_ref, color="black", lw=2.0, label="Ref (60 odd terms)")
    ax2.plot(xs, s_1, color="#A12A2A", lw=1.3, ls="--", label="1 term ($n=1$)")
    ax2.plot(xs, s_2, color="#B35C00", lw=1.3, ls="-.", label="2 terms ($n=1,3$)")
    ax2.plot(xs, s_3, color="#2E6B30", lw=1.2, ls=":", label="3 terms ($n=1,3,5$)")
    ax2.set_xlim(0, 1.0)
    ax2.set_ylim(-0.08, 1.18)
    ax2.set_xlabel("$x$")
    ax2.set_ylabel("$u(0.03, x)$")
    ax2.set_title("(b) Series convergence at $t=0.03$ ($\\sigma=1$)")
    ax2.legend(loc="lower center", fontsize=7.8, frameon=True, framealpha=0.92, edgecolor="#cccccc")
    ax2.grid(alpha=0.22)

    fig.tight_layout(pad=1.3)
    fig.savefig(FIGS / "ch04_eigen.pdf", bbox_inches="tight")
    plt.close(fig)

    elapsed = time.perf_counter() - t0
    results["elapsed_sec"] = round(elapsed, 2)
    all_pass = all([
        e1a_pass, e1b_pass, e1c_pass,
        e2a_pass, e2b_pass,
        e3a_pass, e3b_pass,
    ])
    results["all_pass"] = all_pass
    OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Done in {elapsed:.1f}s. all_pass={all_pass}. Saved {OUT_JSON.name} and 3 PDF figures.")
    if not all_pass:
        sys.exit(1)


if __name__ == "__main__":
    run_all()
