"""第6章の数値実験と図の作成。

実行の前に決めた合否の基準（結果を見て変えない）
目的:
  実験1（主実験）: 平面の回転対称なメキシカンハット系
      dX = ((mu - |X|^2) X + omega G X) dt + sqrt(eps) dW
    （mu=1, omega=2, eps=0.2）の定常な1本の長い道から、両側増分
      delta_h X_t = (X_{t+h} - X_{t-h}) / (2h)
    を用いて確率流の速度 v(x) = omega G x、全体の角速度 omega、
    エントロピー生成率 Sigma_dot = (2 omega^2 / eps) E[R^2] を推定し、理論値と比べる。
  実験2（対照・失敗条件）:
    (a) omega = 0（詳細釣り合い）で流れと角速度が 0 と区別されないことを確かめる。
    (b) 観測間隔 h = 1.0 の大きな間隔では、回転の折り畳みと減衰により
        omega が大きく過小推定される（場合により符号が反転する）失敗条件を示す。
  実験3（補助図）:
    (a) 3遺伝子リプレッシレーター（タンパク質のみ、ヒル係数 n=3）の ODE 解
        （alpha = 3 < alpha_H vs alpha = 10 > alpha_H）。
    (b) 安定な2成分負のフィードバック線形 SDE のパワースペクトル S_22(nu)
        （理論式とシミュレーションの比較、一方向活性化との比較）。

シードと乱数:
  numpy.random.SeedSequence(20260601).spawn(4) により独立な 4 本の流れを作る
  （実験1・2(a)・2(b)にシード 0,1,2、実験3(b)にシード 3）。
  各実験条件で同じ 3 本の独立シードの道を生成し、誤差棒は 20 ブロックの
  ブロック平均による標準誤差 SE を用いる（道の自己相関を考慮）。

刻みと長さ:
  オイラー・丸山法の刻み dt = 0.005（バーンイン時間 20）、
  さらに dt = 0.0025 でも走らせて離散化の偏りの小ささを確認する。
  観測間隔 h in {0.02, 0.05, 0.10}（3段階）、道の長さ T in {500, 2000, 5000}（3段階）。

合格基準（連続時間の理論値との比較。すべて事前に固定）:
  1. h = 0.02, T = 5000 の3シードをまとめた角速度推定 hat_omega について、
     |hat_omega - omega| <= 0.08（h=0.02 の観測間隔の偏りを含む許容幅）
     かつ 3シードまとめた SE <= 0.02 * omega (= 0.04)。
  2. 各シード単体の h = 0.02, T = 5000 でも |hat_omega_s - omega| <= 0.12、
     かつ T=500 -> 2000 -> 5000 で平均 SE が単調に減少する。
  3. 実験1の格子推定（1辺 w=0.4 の正方形区画、標本数 >= 200 の区画）について、
     hat_v と理論 v(c) の成分ごとの RMS 誤差が h=0.02, T=5000 で <= 0.25。
  4. エントロピー生成率推定 hat_Sigma_dot = (2 hat_omega^2 / eps) mean(|X|^2) について、
     h=0.02, T=5000 の3シード統合値の理論値に対する相対誤差が <= 0.08。
  5. 対照 omega = 0（h=0.02, T=5000）の3シード統合値で |hat_omega| <= 3 * SE かつ |hat_omega| <= 0.05。
  6. 失敗条件 h = 1.0, omega = 2, T = 2000 で |hat_omega - omega| > 0.5（大きな偏りを再現）。
  7. dt 比較（dt=0.005 vs 0.0025, h=0.02, T=2000）で |hat_omega_coarse - hat_omega_fine| <= 0.10。
  8. 1次元積分で計算した E[R^2] が、mu=1, eps=0.2 のとき 2通りの積分区間/点数で相対差 <= 1e-8。
  どれか 1 つでも破れたら非 0 で終了する。
"""
import json
import pathlib
import sys
import time
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.integrate import quad

plt.rcParams["font.family"] = ["Yu Gothic", "MS Gothic", "DejaVu Sans"]
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["axes.unicode_minus"] = False

HERE = pathlib.Path(__file__).resolve().parent
FIGS = HERE.parent / "figs"
FIGS.mkdir(exist_ok=True)
OUT_JSON = HERE / "sim_ch06_results.json"

# 共通パラメータ（説明用の値）
MU = 1.0
OMEGA = 2.0
EPS = 0.2
DT = 0.005
BURN = 20.0
HS = (0.02, 0.05, 0.10)
TS = (500.0, 2000.0, 5000.0)
N_BLOCKS = 20


def exact_ER2(mu=MU, eps=EPS, rmax=5.0):
    """p_ss(r) propto r * exp(-(r^2 - mu)^2 / (2*eps)) から E[R^2] を1次元積分で厳密計算。"""
    # u = r^2 と置くと E[R^2] = int_0^inf u exp(-(u-mu)^2/(2eps)) du / int_0^inf exp(-(u-mu)^2/(2eps)) du
    umax = mu + rmax * np.sqrt(eps) * 4
    num, _ = quad(lambda u: u * np.exp(-(u - mu) ** 2 / (2.0 * eps)), 0.0, umax, epsrel=1e-11)
    den, _ = quad(lambda u: np.exp(-(u - mu) ** 2 / (2.0 * eps)), 0.0, umax, epsrel=1e-11)
    return num / den


def simulate_mexican_batch(T, dt, omegas, seed_seqs, mu=MU, eps=EPS, burn=BURN, save_dt=0.01):
    """複数の独立な道をベクトル化してオイラー・丸山法で同時に生成する。"""
    n_p = len(seed_seqs)
    rngs = [np.random.default_rng(s) for s in seed_seqs]
    om = np.asarray(omegas, dtype=np.float64)
    stride = int(round(save_dt / dt))
    assert abs(stride * dt - save_dt) < 1e-12
    n_burn = int(round(burn / dt))
    n_save = int(round(T / save_dt))
    n_steps = n_save * stride
    sq = np.sqrt(eps * dt)

    x = np.full(n_p, np.sqrt(mu), dtype=np.float64)
    y = np.zeros(n_p, dtype=np.float64)
    chunk = 20000
    done = 0
    while done < n_burn:
        m = min(chunk, n_burn - done)
        zx = np.stack([r.standard_normal(m) for r in rngs], axis=1)
        zy = np.stack([r.standard_normal(m) for r in rngs], axis=1)
        for k in range(m):
            r2 = x * x + y * y
            rad = mu - r2
            nx = x + (rad * x - om * y) * dt + sq * zx[k]
            ny = y + (rad * y + om * x) * dt + sq * zy[k]
            x, y = nx, ny
        done += m

    out = np.empty((n_p, n_save + 1, 2), dtype=np.float64)
    out[:, 0, 0] = x
    out[:, 0, 1] = y
    idx = 0
    step_done = 0
    while step_done < n_steps:
        m = min(chunk, n_steps - step_done)
        zx = np.stack([r.standard_normal(m) for r in rngs], axis=1)
        zy = np.stack([r.standard_normal(m) for r in rngs], axis=1)
        for k in range(m):
            r2 = x * x + y * y
            rad = mu - r2
            nx = x + (rad * x - om * y) * dt + sq * zx[k]
            ny = y + (rad * y + om * x) * dt + sq * zy[k]
            x, y = nx, ny
            step_done += 1
            if step_done % stride == 0:
                idx += 1
                out[:, idx, 0] = x
                out[:, idx, 1] = y
    return [out[i] for i in range(n_p)]


def estimate_omega_and_ep(path, save_dt, h, eps=EPS, n_blocks=N_BLOCKS):
    """両側増分から角速度 omega とエントロピー生成率、ブロック平均 SE を推定。"""
    lag = int(round(h / save_dt))
    assert abs(lag * save_dt - h) < 1e-12
    X = path[lag:-lag]
    dX = (path[2 * lag:] - path[:-2 * lag]) / (2.0 * h)
    # GX = (-y, x)
    GX = np.column_stack((-X[:, 1], X[:, 0]))
    num = np.sum(dX * GX, axis=1)
    den = np.sum(X * X, axis=1)

    # 全体推定
    w_hat = float(np.sum(num) / np.sum(den))
    r2_mean = float(np.mean(den))
    ep_hat = float(2.0 * (w_hat ** 2) * r2_mean / eps)

    # ブロック平均 SE
    M = len(num)
    bsz = M // n_blocks
    w_blk = np.empty(n_blocks)
    ep_blk = np.empty(n_blocks)
    for b in range(n_blocks):
        s = slice(b * bsz, (b + 1) * bsz)
        wb = float(np.sum(num[s]) / np.sum(den[s]))
        rb = float(np.mean(den[s]))
        w_blk[b] = wb
        ep_blk[b] = 2.0 * wb * wb * rb / eps
    w_se = float(np.std(w_blk, ddof=1) / np.sqrt(n_blocks))
    ep_se = float(np.std(ep_blk, ddof=1) / np.sqrt(n_blocks))
    return {
        "w_hat": w_hat,
        "w_se": w_se,
        "r2_mean": r2_mean,
        "ep_hat": ep_hat,
        "ep_se": ep_se,
        "w_blk": w_blk,
        "ep_blk": ep_blk,
    }


def grid_velocity_estimate(path, save_dt, h, w_cell=0.4, lim=1.6, min_count=200):
    """正方形格子上で両側増分を平均し、確率流速度 v(x) を推定。"""
    lag = int(round(h / save_dt))
    X = path[lag:-lag]
    dX = (path[2 * lag:] - path[:-2 * lag]) / (2.0 * h)
    edges = np.arange(-lim, lim + 1e-9, w_cell)
    centers = 0.5 * (edges[:-1] + edges[1:])
    ix = np.floor((X[:, 0] + lim) / w_cell).astype(int)
    iy = np.floor((X[:, 1] + lim) / w_cell).astype(int)
    n_grid = len(centers)
    res_c = []
    res_v = []
    res_vt = []
    res_cnt = []
    for i in range(n_grid):
        for j in range(n_grid):
            mask = (ix == i) & (iy == j)
            cnt = int(mask.sum())
            if cnt >= min_count:
                cx, cy = centers[i], centers[j]
                vx, vy = dX[mask].mean(axis=0)
                res_c.append((cx, cy))
                res_v.append((float(vx), float(vy)))
                res_vt.append((float(-OMEGA * cy), float(OMEGA * cx)))
                res_cnt.append(cnt)
    res_c = np.array(res_c)
    res_v = np.array(res_v)
    res_vt = np.array(res_vt)
    rms = float(np.sqrt(np.mean((res_v - res_vt) ** 2)))
    return res_c, res_v, res_vt, np.array(res_cnt), rms


def rk4_repressilator(alpha, hill_n=3.0, T=60.0, dt=0.02, x0=(1.0, 0.2, 0.5)):
    """3遺伝子リプレッシレーター dx_i = alpha/(1+x_{i-1}^n) - x_i の RK4 積分。"""
    steps = int(round(T / dt))
    t = np.linspace(0.0, T, steps + 1)
    X = np.empty((steps + 1, 3))
    x = np.array(x0, dtype=float)
    X[0] = x

    def rhs(v):
        return np.array([
            alpha / (1.0 + max(v[2], 0.0) ** hill_n) - v[0],
            alpha / (1.0 + max(v[0], 0.0) ** hill_n) - v[1],
            alpha / (1.0 + max(v[1], 0.0) ** hill_n) - v[2],
        ])

    for i in range(steps):
        k1 = rhs(x)
        k2 = rhs(x + 0.5 * dt * k1)
        k3 = rhs(x + 0.5 * dt * k2)
        k4 = rhs(x + dt * k3)
        x = x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        X[i + 1] = x
    return t, X


def simulate_linear_psd(seed_seq, delta=1.0, w1=1.2, w2=1.2, a1=1.0, a2=1.0, eps=0.5,
                        T=400.0, dt=0.01, n_traj=200):
    """2成分線形系の SDE を多数本シミュレートし、Welch 風の平均ピリオドグラムで S_22(nu) を推定。"""
    rng = np.random.default_rng(seed_seq)
    n_burn = int(round(10.0 / dt))
    n_steps = int(round(T / dt))
    save_stride = 5  # save_dt = 0.05
    save_dt = dt * save_stride
    n_save = n_steps // save_stride
    sq1 = np.sqrt(eps * a1 * dt)
    sq2 = np.sqrt(eps * a2 * dt)

    x1 = np.zeros(n_traj)
    x2 = np.zeros(n_traj)
    for _ in range(n_burn):
        z1 = rng.standard_normal(n_traj)
        z2 = rng.standard_normal(n_traj)
        nx1 = x1 + (-delta * x1 - w1 * x2) * dt + sq1 * z1
        nx2 = x2 + (w2 * x1 - delta * x2) * dt + sq2 * z2
        x1, x2 = nx1, nx2

    X2 = np.empty((n_traj, n_save))
    for k in range(n_steps):
        z1 = rng.standard_normal(n_traj)
        z2 = rng.standard_normal(n_traj)
        nx1 = x1 + (-delta * x1 - w1 * x2) * dt + sq1 * z1
        nx2 = x2 + (w2 * x1 - delta * x2) * dt + sq2 * z2
        x1, x2 = nx1, nx2
        if (k + 1) % save_stride == 0:
            X2[:, (k + 1) // save_stride - 1] = x2

    # ハン窓付き平均ピリオドグラム（両側スペクトル密度 S(nu) = int exp(-i nu t) C(t) dt）
    win = np.hanning(n_save)
    scale = save_dt / np.sum(win ** 2)
    X2w = X2 * win[None, :]
    F = np.fft.rfft(X2w, axis=1)
    per_path = scale * np.abs(F) ** 2
    P = np.mean(per_path, axis=0)
    P_se = np.std(per_path, axis=0, ddof=1) / np.sqrt(n_traj)  # 道の間のばらつきによる標準誤差
    freqs = 2.0 * np.pi * np.fft.rfftfreq(n_save, d=save_dt)
    return freqs, P, P_se


def main():
    t0 = time.time()
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}")

    # 理論値 E[R^2] とチェック
    er2_a = exact_ER2(MU, EPS, rmax=5.0)
    er2_b = exact_ER2(MU, EPS, rmax=8.0)
    rel_er2 = abs(er2_a - er2_b) / er2_a
    assert rel_er2 <= 1e-8, f"E[R^2] quadrature mismatch: {rel_er2}"
    ep_exact = 2.0 * (OMEGA ** 2) * er2_a / EPS
    print(f"Exact E[R^2] = {er2_a:.8f} (rel diff {rel_er2:.2e}), Exact ep = {ep_exact:.6f}")

    ss = np.random.SeedSequence(20260601)
    seeds_main = ss.spawn(3)
    seed_psd = ss.spawn(1)[0]

    # 最大長 T=5000 の道を omega=2 (3本) と omega=0 (3本) まとめて生成
    save_dt = 0.01
    T_max = max(TS)
    ss_ctrl = np.random.SeedSequence(20260602).spawn(3)
    print("Simulating 3 main + 3 control paths (T=5000, dt=0.005)...")
    all_paths = simulate_mexican_batch(
        T_max, DT,
        [OMEGA, OMEGA, OMEGA, 0.0, 0.0, 0.0],
        list(seeds_main) + list(ss_ctrl),
        save_dt=save_dt,
    )
    paths = all_paths[:3]
    paths_ctrl = all_paths[3:]

    # テーブル集計
    table_rows = {}
    for h in HS:
        for T in TS:
            n_pts = int(round(T / save_dt)) + 1
            ests = [estimate_omega_and_ep(p[:n_pts], save_dt, h) for p in paths]
            w_vals = np.array([e["w_hat"] for e in ests])
            ep_vals = np.array([e["ep_hat"] for e in ests])
            w_mean = float(np.mean(w_vals))
            w_se_comb = float(np.sqrt(np.sum([e["w_se"] ** 2 for e in ests])) / 3.0)
            ep_mean = float(np.mean(ep_vals))
            ep_se_comb = float(np.sqrt(np.sum([e["ep_se"] ** 2 for e in ests])) / 3.0)
            table_rows[f"h{h:.2f}_T{int(T)}"] = {
                "h": h, "T": T,
                "w_seeds": [float(v) for v in w_vals],
                "w_se_seeds": [float(e["w_se"]) for e in ests],
                "w_mean": w_mean, "w_se": w_se_comb,
                "ep_mean": ep_mean, "ep_se": ep_se_comb,
            }
            print(f"  h={h:.2f}, T={int(T):4d}: w={w_mean:.4f}+-{w_se_comb:.4f}, "
                  f"ep={ep_mean:.3f}+-{ep_se_comb:.3f} (exact {ep_exact:.3f})")

    # 格子推定（h=0.02, T=5000, シード0）
    c_g, v_g, vt_g, cnt_g, rms_g = grid_velocity_estimate(paths[0], save_dt, h=0.02)
    print(f"Grid velocity RMS error (h=0.02, T=5000, seed 0, {len(cnt_g)} cells): {rms_g:.4f}")

    # 対照 omega = 0（3シード）
    ctrl_ests = [estimate_omega_and_ep(p, save_dt, h=0.02) for p in paths_ctrl]
    w_ctrl = float(np.mean([e["w_hat"] for e in ctrl_ests]))
    se_ctrl = float(np.sqrt(np.sum([e["w_se"] ** 2 for e in ctrl_ests])) / 3.0)
    print(f"  control omega=0 (h=0.02, T=5000): w={w_ctrl:.4f}+-{se_ctrl:.4f}")

    # 失敗条件 h = 1.0, T = 2000（既存 paths から抽出）
    n_2000 = int(round(2000.0 / save_dt)) + 1
    fail_ests = [estimate_omega_and_ep(p[:n_2000], save_dt, h=1.0) for p in paths]
    w_fail = float(np.mean([e["w_hat"] for e in fail_ests]))
    se_fail = float(np.sqrt(np.sum([e["w_se"] ** 2 for e in fail_ests])) / 3.0)
    print(f"  failure condition h=1.0 (T=2000): w={w_fail:.4f}+-{se_fail:.4f} (true {OMEGA})")

    # dt 比較（dt=0.005 vs 0.0025, h=0.02, T=2000）
    print("Checking dt sensitivity (dt=0.0025, T=2000)...")
    p_fine = simulate_mexican_batch(2000.0, 0.0025, [OMEGA], [np.random.SeedSequence(20260603)], save_dt=save_dt)[0]
    est_fine = estimate_omega_and_ep(p_fine, save_dt, h=0.02)
    est_coarse = estimate_omega_and_ep(paths[0][:n_2000], save_dt, h=0.02)
    dt_diff = abs(est_coarse["w_hat"] - est_fine["w_hat"])
    print(f"  dt=0.005: w={est_coarse['w_hat']:.4f}, dt=0.0025: w={est_fine['w_hat']:.4f}, diff={dt_diff:.4f}")

    # 動径方向リングでの omega(r) 推定（図2右パネル用）
    lag = int(round(0.02 / save_dt))
    Xp = paths[0][lag:-lag]
    dXp = (paths[0][2 * lag:] - paths[0][:-2 * lag]) / (2.0 * 0.02)
    rp = np.hypot(Xp[:, 0], Xp[:, 1])
    GXp = np.column_stack((-Xp[:, 1], Xp[:, 0]))
    r_edges = np.array([0.4, 0.7, 0.85, 0.95, 1.05, 1.15, 1.3, 1.6])
    r_mids, r_ws, r_ses = [], [], []
    for a, b in zip(r_edges[:-1], r_edges[1:]):
        m = (rp >= a) & (rp < b)
        if m.sum() >= 500:
            num = np.sum(dXp[m] * GXp[m], axis=1)
            den = np.sum(Xp[m] * Xp[m], axis=1)
            wb = float(np.sum(num) / np.sum(den))
            # 粗いブロック SE（10分割）
            bsz = len(num) // 10
            bl = [np.sum(num[i*bsz:(i+1)*bsz]) / np.sum(den[i*bsz:(i+1)*bsz]) for i in range(10)]
            r_mids.append(float(0.5 * (a + b)))
            r_ws.append(wb)
            r_ses.append(float(np.std(bl, ddof=1) / np.sqrt(10)))

    # 補助実験3: リプレッシレーター ODE と 2成分線形 SDE のパワースペクトル
    t_damp, X_damp = rk4_repressilator(alpha=3.0, hill_n=3.0, T=30.0)
    t_osc, X_osc = rk4_repressilator(alpha=10.0, hill_n=3.0, T=30.0)
    freqs_psd, P_psd, SE_psd = simulate_linear_psd(seed_psd, delta=1.0, w1=1.2, w2=1.2, a1=1.0, a2=1.0, eps=0.5)
    om02 = 1.0 ** 2 + 1.2 * 1.2
    S_theory = 0.5 * (1.0 * (freqs_psd ** 2 + 1.0 ** 2) + 1.0 * 1.2 ** 2) / (
        (om02 - freqs_psd ** 2) ** 2 + 4.0 * 1.0 ** 2 * freqs_psd ** 2
    )
    S_cascade = 0.5 * (1.0 * (freqs_psd ** 2 + 1.0 ** 2) + 1.0 * 1.2 ** 2) / (
        (1.0 ** 2 - freqs_psd ** 2) ** 2 + 4.0 * 1.0 ** 2 * freqs_psd ** 2
    )

    # ===== 図1: メキシカンハット型地形と確率流（理論と格子推定） =====
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.4))
    gx = np.linspace(-1.6, 1.6, 200)
    GX_m, GY_m = np.meshgrid(gx, gx)
    R2_m = GX_m ** 2 + GY_m ** 2
    phi_m = 0.5 * (R2_m - MU) ** 2

    ax = axes[0]
    levels = [0.02, 0.08, 0.2, 0.4, 0.8, 1.5]
    cs = ax.contour(GX_m, GY_m, phi_m, levels=levels, cmap="Blues_r", linewidths=1.0)
    ax.clabel(cs, inline=True, fontsize=7, fmt="%.2f")
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.sqrt(MU) * np.cos(th), np.sqrt(MU) * np.sin(th), "k--", lw=1.1, label="周期軌道 $r=1$")
    # 理論の確率流ベクトル
    qx = np.linspace(-1.35, 1.35, 9)
    QXm, QYm = np.meshgrid(qx, qx)
    QR = np.hypot(QXm, QYm)
    mask = (QR >= 0.35) & (QR <= 1.45)
    ax.quiver(QXm[mask], QYm[mask], -OMEGA * QYm[mask], OMEGA * QXm[mask],
              color="#A12A2A", scale=28, width=0.005, label="流速 $v=\\omega Gx$")
    ax.set_aspect("equal")
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-1.6, 1.6)
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_title("$\\phi_\\varepsilon-\\min\\phi_\\varepsilon$ の等高線と確率流速度（理論）")
    ax.legend(loc="upper right", fontsize=8)

    ax = axes[1]
    ax.plot(np.sqrt(MU) * np.cos(th), np.sqrt(MU) * np.sin(th), "k--", lw=0.9, alpha=0.6)
    ax.quiver(c_g[:, 0], c_g[:, 1], vt_g[:, 0], vt_g[:, 1],
              color="#1F4E79", scale=28, width=0.005, alpha=0.6, label="理論 $v(c)$")
    ax.quiver(c_g[:, 0], c_g[:, 1], v_g[:, 0], v_g[:, 1],
              color="#A12A2A", scale=28, width=0.0045, label="格子推定 $\\hat v(c)$")
    ax.set_aspect("equal")
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-1.6, 1.6)
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_title(f"格子での流速推定（$h=0.02,\\ T=5000$, RMS={rms_g:.3f}）")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "ch06_mexican.pdf")
    plt.close(fig)

    # ===== 図2: h と T に対する omega 推定と失敗条件 =====
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
    ax = axes[0]
    colors = {0.02: "#1F4E79", 0.05: "#2E6B30", 0.10: "#B35C00"}
    markers = {0.02: "o", 0.05: "s", 0.10: "^"}
    for h in HS:
        ys = [table_rows[f"h{h:.2f}_T{int(T)}"]["w_mean"] for T in TS]
        es = [table_rows[f"h{h:.2f}_T{int(T)}"]["w_se"] for T in TS]
        ax.errorbar([T * (0.94 if h == 0.02 else 1.0 if h == 0.05 else 1.06) for T in TS],
                    ys, yerr=es, fmt=f"-{markers[h]}", color=colors[h], capsize=4,
                    label=f"$h={h:.2f}$")
    ax.axhline(OMEGA, color="k", linestyle="--", lw=1.0, label="真値 $\\omega=2$")
    ax.set_xscale("log")
    ax.set_xticks(TS)
    ax.set_xticklabels([f"{int(T)}" for T in TS])
    ax.set_xlabel("道の長さ $T$")
    ax.set_ylabel("角速度の推定値 $\\hat\\omega$")
    ax.set_title("観測間隔 $h$・道の長さ $T$ と推定精度（3シード）")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.45 * (hi - lo))
    ax.legend(fontsize=8, loc="upper center", ncol=2)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.errorbar(r_mids, r_ws, yerr=r_ses, fmt="o-", color="#1F4E79", capsize=4, label="リング別推定（$h=0.02$）")
    ax.axhline(OMEGA, color="k", linestyle="--", lw=1.0, label="真値 $\\omega=2$")
    ax.axhline(w_fail, color="#A12A2A", linestyle=":", lw=1.4, label=f"失敗条件 $h=1.0$（$\\hat\\omega={w_fail:.2f}$）")
    ax.set_xlabel("半径 $r=|x|$")
    ax.set_ylabel("角速度 $\\hat\\omega(r)$")
    ax.set_title("半径別の角速度と大観測間隔での失敗")
    ax.set_ylim(min(-0.3, w_fail - 0.3), 2.4)
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGS / "ch06_flux_est.pdf")
    plt.close(fig)

    # ===== 図3: リプレッシレーターと雑音誘起準振動のパワースペクトル =====
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
    ax = axes[0]
    ax.plot(t_osc, X_osc[:, 0], color="#1F4E79", lw=1.5, label="$\\alpha=10$（$x_1$, 持続振動）")
    ax.plot(t_osc, X_osc[:, 1], color="#A12A2A", lw=1.1, alpha=0.75, label="$\\alpha=10$（$x_2$）")
    ax.plot(t_damp, X_damp[:, 0], color="#2E6B30", lw=1.3, linestyle="--", label="$\\alpha=3$（$x_1$, 安定平衡へ）")
    ax.set_xlabel("無次元時間 $t$")
    ax.set_ylabel("濃度 $x_i$")
    ax.set_title("3遺伝子リプレッシレーター（ヒル係数 $3$）")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    sel = freqs_psd <= 4.0
    ax.fill_between(freqs_psd[sel], (P_psd - 2 * SE_psd)[sel], (P_psd + 2 * SE_psd)[sel],
                    color="#BBBBBB", alpha=0.6, label="推定値 $\\pm 2$SE")
    ax.plot(freqs_psd[sel], P_psd[sel], color="#777777", lw=0.9, label="推定値（200本の平均）")
    ax.plot(freqs_psd[sel], S_theory[sel], color="#1F4E79", lw=1.7, label="理論 $S_{22}(\\nu)$（山あり）")
    ax.plot(freqs_psd[sel], S_cascade[sel], color="#A12A2A", lw=1.4, linestyle="--", label="一方向活性化（山なし）")
    ax.set_xlabel("角振動数 $\\nu$")
    ax.set_ylabel("パワースペクトル $S_{22}(\\nu)$")
    ax.set_title("安定な線形系での雑音誘起の準振動")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGS / "ch06_osc.pdf")
    plt.close(fig)

    # ===== 事後の記録（合否基準には含めない） =====
    # 有限の h での目標の近似値 omega_h = sin(omega h)/h * (1 - eps h / E[R^2])
    omega_h = {f"{h:.2f}": float(np.sin(OMEGA * h) / h * (1.0 - EPS * h / er2_a)) for h in HS}
    z_true = {k: abs(r["w_mean"] - OMEGA) / r["w_se"] for k, r in table_rows.items()}
    z_h = {k: abs(r["w_mean"] - omega_h[f"{r['h']:.2f}"]) / r["w_se"] for k, r in table_rows.items()}
    psd_in = int(np.sum(np.abs(P_psd - S_theory)[sel] <= 3 * SE_psd[sel]))
    psd_n = int(np.sum(sel))
    print("omega_h:", omega_h)
    print("|w-2|/SE:", {k: round(v, 2) for k, v in z_true.items()})
    print("|w-omega_h|/SE:", {k: round(v, 2) for k, v in z_h.items()})
    print(f"PSD: theory within 3SE at {psd_in}/{psd_n} frequencies, "
          f"median SE/theory={np.median(SE_psd[sel] / S_theory[sel]):.3f}")

    # ===== 合否判定（事前固定の基準） =====
    best = table_rows["h0.02_T5000"]
    c1 = abs(best["w_mean"] - OMEGA) <= 0.08 and best["w_se"] <= 0.02 * OMEGA
    c2_seeds = all(abs(w - OMEGA) <= 0.12 for w in best["w_seeds"])
    ses_h02 = [table_rows[f"h0.02_T{int(T)}"]["w_se"] for T in TS]
    c2_mono = ses_h02[0] > ses_h02[1] > ses_h02[2]
    c3 = rms_g <= 0.25
    rel_ep = abs(best["ep_mean"] - ep_exact) / ep_exact
    c4 = rel_ep <= 0.08
    c5 = abs(w_ctrl) <= 3.0 * se_ctrl and abs(w_ctrl) <= 0.05
    c6 = abs(w_fail - OMEGA) > 0.5
    c7 = dt_diff <= 0.10

    checks = {
        "c1_omega_mean_and_se": bool(c1),
        "c2_seeds_and_mono_se": bool(c2_seeds and c2_mono),
        "c3_grid_rms": bool(c3),
        "c4_ep_rel": bool(c4),
        "c5_control_zero": bool(c5),
        "c6_failure_large_h": bool(c6),
        "c7_dt_sensitivity": bool(c7),
    }

    summary = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "elapsed_sec": round(time.time() - t0, 2),
        "exact_ER2": er2_a,
        "exact_ep": ep_exact,
        "table": table_rows,
        "grid_cells": int(len(cnt_g)),
        "grid_rms": rms_g,
        "control_omega0": {"w_mean": w_ctrl, "w_se": se_ctrl},
        "failure_h1": {"w_mean": w_fail, "w_se": se_fail},
        "dt_check": {"dt002": est_coarse["w_hat"], "dt001": est_fine["w_hat"], "diff": dt_diff},
        "ep_rel_err": rel_ep,
        "omega_h": omega_h,
        "z_true": z_true,
        "z_omega_h": z_h,
        "psd_within_3se": [psd_in, psd_n],
        "checks": checks,
    }
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Checks:", checks)
    print(f"Elapsed: {summary['elapsed_sec']} s")
    if not all(checks.values()):
        print("FAILED some checks!", file=sys.stderr)
        sys.exit(1)
    print("ALL SIM CHECKS PASSED")


if __name__ == "__main__":
    main()
