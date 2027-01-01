"""第14章の数値実験：標準写像の相図、不変円（黄金比の近く）と拡散、リヤプノフ指数の有限時間見積もり。

目的:
  蹴られる回転子の標準写像
      p_{m+1} = p_m + K sin(theta_m)
      theta_{m+1} = theta_m + p_{m+1}  (mod 2*pi)
  について、(i) K=0 と小さい K での黄金比回転数に近い軌道の p の振れ幅、
  (ii) 大きい K での p の 2*pi を超える移動（障壁となる不変円の消失の傍証）、
  (iii) 有限時間リヤプノフ指数の見積もりが K=0 で 0 に近く、大きい K のカオス領域で正になること、
  を確かめる。K_c そのものを精密に決める実験ではない（グリーンによる残差法など別の方法が要る）。

注意:
  倍精度浮動小数点（約15〜16桁）の丸め誤差により、正のリヤプノフ指数をもつ長い軌道は真の軌道からずれる。

使用ライブラリ: numpy, matplotlib のみ。乱数は使わない（初期値は決めた格子と固定点一覧）。

【実験設定と合格基準（実行前に固定。結果を見た後で変えない）】
  1. 相図（figs/ch14_phase.pdf）:
     K in [0.5, 0.9716, 2.0]。
     初期値: theta_0 in linspace(0, 2*pi, 10, endpoint=False),
             p_0 in linspace(0, 2*pi, 10, endpoint=False) の100点格子から
             各 400 ステップ反復（プロットは p mod 2*pi）。
     （K=0.9716 はグリーンの数値計算による臨界値の近くとして選んだ比較値。）
  2. 基準 (E1) 黄金比に近い軌道の振れ幅:
     alpha = (sqrt(5) - 1) / 2, p_0 = 2 * pi * alpha, theta_0 = 0.0, N = 5000 ステップ。
     - K = 0.0 のとき: max_m |p_m - p_0| == 0.0（許容誤差 1e-12）。
     - K = 0.3 のとき: max_m |p_m - p_0| < 1.0（2*pi に比べて十分小さい）。
  3. 基準 (E2) 大きい K での p の大域的な移動（unwrapped p）:
     K = 2.0, (theta_0, p_0) = (0.1, 0.0)（不安定固定点 (0,0) の近傍）から N = 2000 ステップ。
     mod 2*pi をとらない p_m が |p_m - p_0| > 2*pi を達成する。
     （もし円筒を横に一周する不変円が上下に存在すれば、軌道はそこを越えられない。）
  4. 基準 (E3) リヤプノフ指数の有限時間見積もり（接ベクトルを毎歩正規化）:
     初期接ベクトル u_0 = (1.0, 0.0)、初期点 (theta_0, p_0) = (0.1, 0.0)（K=0 では (0.0, 2*pi*alpha)）、
     N = 20000 ステップ。
     - K = 0.0: hat_lambda < 0.01。
     - K = 2.0, 5.0, 10.0: hat_lambda > 0.1（すべて正であること）。
     ※ K >= 5 での参考比較としてチリコフの近似 log(K/2) を表に出すが、合否には使わない。
  5. 失敗条件:
     (E1)〜(E3) のいずれか1つでも満たさなければ FAIL とし、終了コード 1 を返す。

出力図:
  ../figs/ch14_phase.pdf     （標準写像の相図3枚組）
  ../figs/ch14_smalldiv.pdf  （小分母 q|q*alpha - p| の最小値の比較）
  ../figs/ch14_lyap.pdf      （有限時間リヤプノフ指数の見積もりの収束）
"""
import math
import pathlib
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
FIGS.mkdir(exist_ok=True)

plt.rcParams["font.family"] = ["Yu Gothic", "MS Gothic"]
plt.rcParams["axes.unicode_minus"] = False

TWO_PI = 2.0 * math.pi
PHI = (math.sqrt(5.0) - 1.0) / 2.0  # 黄金比の逆数 ≈ 0.6180339887...


def step_standard(theta, p, K):
    p_new = p + K * np.sin(theta)
    theta_new = theta + p_new
    return theta_new, p_new


def lyapunov_estimate(K, theta0, p0, n_steps, u0=(1.0, 0.0), record_at=None):
    """毎歩接ベクトルを正規化して有限時間リヤプノフ指数を見積もる。"""
    th = float(theta0)
    p = float(p0)
    u = np.array(u0, dtype=float)
    u /= np.linalg.norm(u)
    s_log = 0.0
    hist_n = []
    hist_l = []
    rec_set = set(record_at) if record_at is not None else set()
    for m in range(1, n_steps + 1):
        # DF(theta, p) = [[1 + K cos(theta), 1], [K cos(theta), 1]]
        c = K * math.cos(th)
        v0 = (1.0 + c) * u[0] + u[1]
        v1 = c * u[0] + u[1]
        nrm = math.hypot(v0, v1)
        s_log += math.log(nrm)
        u[0], u[1] = v0 / nrm, v1 / nrm
        p = p + K * math.sin(th)
        th = (th + p) % TWO_PI
        if m in rec_set:
            hist_n.append(m)
            hist_l.append(s_log / m)
    return s_log / n_steps, np.array(hist_n), np.array(hist_l)


def make_phase_fig():
    K_list = [0.5, 0.9716, 2.0]
    n_grid = 10
    n_steps = 400
    th_g = np.linspace(0.0, TWO_PI, n_grid, endpoint=False)
    p_g = np.linspace(0.0, TWO_PI, n_grid, endpoint=False)
    TH0, P0 = np.meshgrid(th_g, p_g)
    th0_flat = TH0.ravel()
    p0_flat = P0.ravel()

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.35), sharey=True)
    for ax, K in zip(axes, K_list):
        th = th0_flat.copy()
        p = p0_flat.copy()
        all_th = np.empty((n_steps, th.size))
        all_p = np.empty((n_steps, p.size))
        for m in range(n_steps):
            th, p = step_standard(th, p, K)
            th = th % TWO_PI
            p = p % TWO_PI
            all_th[m] = th
            all_p[m] = p
        ax.scatter(all_th.ravel(), all_p.ravel(), s=0.18, c="#1F4E79", alpha=0.55,
                   edgecolors="none", rasterized=True)
        ax.set_xlim(0.0, TWO_PI)
        ax.set_ylim(0.0, TWO_PI)
        ax.set_xticks([0.0, math.pi, TWO_PI])
        ax.set_xticklabels(["$0$", "$\\pi$", "$2\\pi$"])
        ax.set_yticks([0.0, math.pi, TWO_PI])
        ax.set_yticklabels(["$0$", "$\\pi$", "$2\\pi$"])
        ax.set_xlabel("$\\theta$")
        ax.set_title(f"$K = {K}$", fontsize=10.5)
        ax.set_aspect("equal", adjustable="box")
    axes[0].set_ylabel("$p \\; (\\mathrm{mod}\\,2\\pi)$")
    fig.tight_layout(w_pad=1.0)
    out = FIGS / "ch14_phase.pdf"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"wrote {out}")


def make_smalldiv_fig():
    q_arr = np.arange(1, 201)

    def min_q_dist(alpha):
        vals = np.empty(q_arr.size)
        for i, q in enumerate(q_arr):
            d = abs(q * alpha - round(q * alpha))
            vals[i] = q * d
        return vals

    alphas = [
        ("黄金比 $(\\sqrt{5}-1)/2$", PHI, "#1F4E79", "-", 1.3),
        ("$\\sqrt{2}-1$", math.sqrt(2.0) - 1.0, "#2E6B30", "--", 1.1),
        ("有理数 $3/5$", 3.0 / 5.0, "#A12A2A", ":", 1.3),
    ]
    fig, ax = plt.subplots(figsize=(4.0, 1.58))
    # 線で結ぶと点の下端が読めないので、点だけで描く（0 は対数軸の下端付近 1e-3 に置く）
    for (label, a, col, _ls, _lw), marker, size in zip(alphas, ("o", "^", "x"), (2.0, 2.0, 2.6)):
        v = min_q_dist(a)
        ax.plot(q_arr, np.where(v < 1e-9, 1e-3, v), label=label, color=col,
                linestyle="none", marker=marker, markersize=size)
    bound = 1.0 / (math.sqrt(5.0) + 1.0)
    ax.axhline(bound, color="#B35C00", linestyle="-.", linewidth=1.1,
               label=f"証明した下界 $1/(\\sqrt{{5}}+1)\\approx {bound:.3f}$")
    ax.set_yscale("log")
    ax.set_xlim(1, 200)
    ax.set_ylim(5e-4, 2e2)
    ax.set_xlabel("整数 $q$")
    ax.set_ylabel("$q\\,\\min_{p\\in\\mathbb{Z}}|q\\alpha - p|$")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7.0, loc="center right", bbox_to_anchor=(1.0, 0.27), ncol=2,
              handlelength=1.0, handletextpad=0.3, columnspacing=0.6, borderpad=0.25, labelspacing=0.2)
    fig.tight_layout()
    out = FIGS / "ch14_smalldiv.pdf"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"wrote {out}")


def make_lyap_fig(n_steps=20000):
    rec = np.unique(np.logspace(1, math.log10(n_steps), 180).astype(int))
    cases = [
        (0.0, 0.0, TWO_PI * PHI, "$K=0$（$(0, 2\\pi\\alpha)$）", "#555555", "-"),
        (0.5, 0.0, TWO_PI * PHI, "$K=0.5$（黄金比付近）", "#2E6B30", "--"),
        (2.0, 0.1, 0.0, "$K=2.0$（$(0.1, 0)$）", "#1F4E79", "-"),
        (5.0, 0.1, 0.0, "$K=5.0$（$(0.1, 0)$）", "#A12A2A", "-"),
    ]
    fig, ax = plt.subplots(figsize=(4.0, 1.58))
    for K, th0, p0, label, col, ls in cases:
        final_l, ns, ls_arr = lyapunov_estimate(K, th0, p0, n_steps, record_at=rec)
        ax.plot(ns, ls_arr, label=f"$K={K}$: {final_l:.4f}", color=col, linestyle=ls, linewidth=1.35)
    ref5 = math.log(5.0 / 2.0)
    ax.axhline(ref5, color="#A12A2A", linestyle=":", linewidth=1.0,
               label=f"$\\log(5/2)\\approx {ref5:.3f}$")
    ax.set_xscale("log")
    ax.set_xlim(10, n_steps)
    ax.set_ylim(-0.08, 2.3)  # 上側の余白は凡例の置き場所
    ax.set_xlabel("反復回数 $N$")
    ax.set_ylabel("有限時間見積もり $\\hat\\lambda_N$")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7.0, loc="upper right", ncol=2,
              handlelength=1.6, columnspacing=0.8, borderpad=0.25, labelspacing=0.2)
    fig.tight_layout()
    out = FIGS / "ch14_lyap.pdf"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"wrote {out}")


def main():
    t0 = time.perf_counter()
    print(f"Python {sys.version.split()[0]}, NumPy {np.__version__}, Matplotlib {matplotlib.__version__}")

    ok = True

    # (E1) 黄金比に近い軌道の振れ幅
    n_e1 = 5000
    p_init = TWO_PI * PHI
    for K, limit in [(0.0, 1e-12), (0.3, 1.0)]:
        th, p = 0.0, p_init
        max_dp = 0.0
        for _ in range(n_e1):
            th, p = step_standard(th, p, K)
            max_dp = max(max_dp, abs(p - p_init))
        passed = (max_dp <= limit) if K == 0.0 else (max_dp < limit)
        ok = ok and passed
        print(f"(E1) K={K:.1f}: max|p_m - p_0| = {max_dp:.6f} (limit {limit}) -> {'PASS' if passed else 'FAIL'}")

    # (E2) K=2.0 で unwrapped p が 2*pi を超えて動く
    n_e2 = 2000
    th, p = 0.1, 0.0
    p0 = p
    max_dp2 = 0.0
    p_min, p_max = p, p
    for _ in range(n_e2):
        th, p = step_standard(th, p, 2.0)
        max_dp2 = max(max_dp2, abs(p - p0))
        p_min = min(p_min, p)
        p_max = max(p_max, p)
    passed_e2 = max_dp2 > TWO_PI
    ok = ok and passed_e2
    print(f"(E2) K=2.0: p in [{p_min:.3f}, {p_max:.3f}], max|p_m-p_0|={max_dp2:.3f} (> 2pi={TWO_PI:.3f}) -> {'PASS' if passed_e2 else 'FAIL'}")

    # (E3) リヤプノフ指数の有限時間見積もり
    n_e3 = 20000
    print("(E3) Lyapunov estimates (N=20000):")
    for K, th0, p0 in [
        (0.0, 0.0, TWO_PI * PHI),
        (0.5, 0.0, TWO_PI * PHI),
        (2.0, 0.1, 0.0),
        (5.0, 0.1, 0.0),
        (10.0, 0.1, 0.0),
    ]:
        l_est, _, _ = lyapunov_estimate(K, th0, p0, n_e3)
        ref = math.log(K / 2.0) if K >= 2.0 else float("nan")
        if K == 0.0:
            passed = l_est < 0.01
            ok = ok and passed
            status = "PASS" if passed else "FAIL"
        elif K in (2.0, 5.0, 10.0):
            passed = l_est > 0.1
            ok = ok and passed
            status = "PASS" if passed else "FAIL"
        else:
            status = "INFO"
        ref_str = f", ref log(K/2)={ref:.4f}" if math.isfinite(ref) else ""
        print(f"  K={K:4.1f}, z0=({th0:.1f},{p0:.4f}): hat_lambda={l_est:.5f}{ref_str} -> {status}")

    # 図を生成
    make_phase_fig()
    make_smalldiv_fig()
    make_lyap_fig(n_steps=n_e3)

    elapsed = time.perf_counter() - t0
    print(f"elapsed: {elapsed:.2f}s")
    if not ok:
        raise SystemExit(1)
    print("ALL EXPERIMENTS PASSED")


if __name__ == "__main__":
    main()
