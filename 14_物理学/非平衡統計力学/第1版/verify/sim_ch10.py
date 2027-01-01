"""非平衡統計力学（PH6）第10章 数値実験：線形化BGK方程式のずれ波の減衰率.

目的:
  空間1次元 x にだけ変化する横波（ずれ波 u_y(x, t) = U exp(i k x - lambda t)）について、
  線形化した BGK 方程式の無次元減衰率 Gamma(alpha)（alpha = k v_th tau, v_th = sqrt(k_B T_0 / m)）を
  ガウス・エルミート求積（v_x を離散化した行列固有値問題）で求め、
  (1) 小さい alpha でナビエ・ストークス近似 Gamma_NS(alpha) = alpha^2 に一致し、
      相対誤差 |Gamma(alpha) - alpha^2| / alpha^2 が alpha^2 に比例して減ること（収束次数 2）、
  (2) 大きい alpha（負の対照: alpha = 1, 2）ではナビエ・ストークス近似から大きく外れ、
      特に臨界波数 alpha_c = sqrt(pi / 2) ~ 1.253 を超えると離散固有値が消え
      連続スペクトル（減衰率 1）に近づくこと、
  (3) 求積点数 N_q を倍にしても離散固有値が有効桁で変わらないこと、
  を確かめる。乱数は使わない（決定論的計算）。

理論値・解析的予測（実行前に固定）:
  - 無次元方程式（xi = c_x / v_th, t_hat = t / tau, alpha = k v_th tau）:
      d_t phi_hat + i alpha xi phi_hat = u_hat - phi_hat,
      u_hat = integral_{-inf}^{inf} phi_hat(xi) * exp(-xi^2 / 2) / sqrt(2 pi) d xi
  - ナビエ・ストークス近似（mu = n k_B T tau, mu / rho_m = v_th^2 tau）:
      Gamma_NS(alpha) = alpha^2
  - 摂動展開（演習 C1 で導出）:
      Gamma(alpha) = alpha^2 - alpha^4 + O(alpha^6)
    より相対誤差 e(alpha) = |Gamma(alpha) - alpha^2| / alpha^2 ~ alpha^2。
    alpha を半分にすると e(alpha) が約 1/4（収束次数 p = log2(e(2a)/e(a)) ~ 2）になる。
  - 臨界波数（分散関係 1 = int (1 / (1 - Gamma + i alpha xi)) w(xi) d xi で Gamma -> 1^-）:
      alpha_c = sqrt(pi / 2) = 1.253314...
    alpha > alpha_c では実の離散固有値は存在せず、連続スペクトルの縁 Re(-lambda) = 1 に移行する。

実行前に固定した条件と合否基準（結果を見た後では変えない）:
  - 評価する波数: ALPHAS = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
  - 求積点数: N_Q1 = 40, N_Q2 = 80（倍精度チェック）
  - 比較用の独立な方法: alpha < alpha_c で分散関係（Dawson/ファデーエワ関数 wofz）の根を
    scipy.optimize.brentq で求めた厳密分散解 Gamma_disp(alpha)。
  - (P1) 小さい側 alpha = 0.05 で、相対誤差 |Gamma - alpha^2| / alpha^2 <= 0.01（1% 以内）。
  - (P2) alpha = 0.05 と 0.10 の組、および 0.10 と 0.20 の組で、
         相対誤差の収束次数 p = log(e(2a)/e(a)) / log(2) が [1.85, 2.15] に入る。
  - (P3) 大きい側（負の対照）alpha = 1.0 で |Gamma - alpha^2| / alpha^2 >= 0.20、
         alpha = 2.0 で最小減衰率 Re(-lambda_min) が [0.99, 1.05] にあり（連続スペクトルの縁）、
         alpha^2 = 4.0 からの相対ずれが 0.70 以上。
  - (P4) 求積点数の収束: alpha in {0.05, 0.1, 0.2, 0.5} で
         |Gamma(N_Q2) - Gamma(N_Q1)| / Gamma(N_Q2) <= 1e-6。
         さらに厳密分散解との相対差が N_Q2 で 1e-6 以下。
         （alpha = 1.0 は alpha_c = 1.253 に近く、連続スペクトルが近くにあるため、
           N_Q1 と N_Q2 の差および分散解との差をそのまま記録し、合否とは分けない。
           ただし 1e-3 を超えていたら警告する。）
  - (P5) 実行時間は約 60 秒以内。

失敗条件:
  (P1)〜(P5) のいずれか 1 つでも満たさない場合は不合格として非 0 で終了する。
"""

import json
import pathlib
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from numpy.polynomial.hermite import hermgauss
from scipy import optimize
from scipy.special import wofz

plt.rcParams["font.family"] = "Yu Gothic"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["mathtext.fontset"] = "cm"

WORK = pathlib.Path(__file__).resolve().parent.parent
FIGS = WORK / "figs"
OUT_JSON = pathlib.Path(__file__).resolve().parent / "sim_ch10_result.json"

ALPHAS = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
ALPHA_C = float(np.sqrt(np.pi / 2.0))
N_Q1 = 40
N_Q2 = 80


def build_gh_operator(alpha: float, n_q: int):
    """標準正規重み N(0,1) のガウス・エルミート求積で線形化BGK行列 A を作る.

    d_t phi_hat = A phi_hat なので、減衰モードは exp(lambda t) で Re(-lambda) が減衰率。
    """
    z, omega = hermgauss(n_q)
    xi = np.sqrt(2.0) * z
    w = omega / np.sqrt(np.pi)
    # A_{ab} = w_b - (1 + i alpha xi_a) delta_{ab}
    A = np.broadcast_to(w, (n_q, n_q)).copy().astype(complex)
    A[np.arange(n_q), np.arange(n_q)] -= (1.0 + 1j * alpha * xi)
    return A, xi, w


def min_decay_gh(alpha: float, n_q: int) -> tuple[float, float]:
    """最小減衰率 Re(-lambda) と、対応する虚部 Im(lambda) を返す."""
    A, _, _ = build_gh_operator(alpha, n_q)
    eigs = np.linalg.eigvals(A)
    rates = -eigs.real
    idx = int(np.argmin(rates))
    return float(rates[idx]), float(eigs[idx].imag)


def dispersion_residual(gamma: float, alpha: float) -> float:
    """1 - integral (1 / (1 - gamma + i alpha xi)) * N(0,1)(xi) d xi の実部.

    ファデーエワ関数 wofz(z) = exp(-z^2) erfc(-i z) = (i/pi) int exp(-t^2)/(z - t) dt
    より、int exp(-xi^2/2)/sqrt(2pi) / (a + i alpha xi) d xi
      = (sqrt(pi/2) / alpha) * wofz(i * a / (sqrt(2) * alpha))  (a = 1 - gamma > 0).
    """
    a = 1.0 - gamma
    z = 1j * a / (np.sqrt(2.0) * alpha)
    val = (np.sqrt(np.pi / 2.0) / alpha) * wofz(z)
    return float(val.real - 1.0)


def exact_decay_disp(alpha: float) -> float | None:
    """alpha < alpha_c での厳密な実の分散解 Gamma を返す."""
    if alpha >= ALPHA_C:
        return None
    # gamma -> 0^+ で val < 1 (residual < 0)、gamma -> 1^- で val -> alpha_c/alpha > 1 (residual > 0)
    lo = 1e-12
    hi = 1.0 - 1e-12
    return float(optimize.brentq(dispersion_residual, lo, hi, args=(alpha,), xtol=1e-14, rtol=1e-14))


def plot_shear_decay(rows: list[dict]) -> None:
    """図: 減衰率 Gamma(alpha) とクヌーセンパラメータ alpha の関係（2パネル）."""
    FIGS.mkdir(exist_ok=True)

    a_dense = np.linspace(0.01, ALPHA_C - 0.002, 200)
    g_disp = np.array([exact_decay_disp(float(a)) for a in a_dense])
    a_full = np.linspace(0.01, 2.2, 200)

    a_pts = np.array([r["alpha"] for r in rows])
    g_q2 = np.array([r["gamma_q80"] for r in rows])
    rel_err = np.array([r["rel_err_ns"] for r in rows])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.8))

    # 左パネル: 減衰率 vs alpha
    ax1.plot(a_dense, g_disp, color="#1F4E79", lw=2.0, label=r"厳密分散解（BGK）")
    ax1.plot(a_full, a_full ** 2, color="#A12A2A", lw=1.6, ls="--", label=r"ナビエ・ストークス $\alpha^2$")
    ax1.axhline(1.0, color="#555555", lw=1.0, ls=":", label=r"連続スペクトルの縁 $\Gamma=1$")
    ax1.axvline(ALPHA_C, color="#B35C00", lw=1.0, ls="-.", label=rf"臨界値 $\alpha_c=\sqrt{{\pi/2}}\approx{ALPHA_C:.2f}$")
    ax1.scatter(a_pts, g_q2, color="#2E6B30", s=38, zorder=5, label=r"ガウス・エルミート（$N_q=80$）")
    ax1.set_xlim(0.0, 2.15)
    ax1.set_ylim(0.0, 1.35)
    ax1.set_xlabel(r"無次元波数 $\alpha = k v_{\mathrm{th}} \tau$")
    ax1.set_ylabel(r"無次元減衰率 $\Gamma = \operatorname{Re}(-\lambda)\tau$")
    ax1.set_title(r"ずれ波の減衰率とクヌーセン数")
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=7.5, loc="lower right")

    # 右パネル: 相対誤差（両対数）
    mask = a_pts <= 1.0
    ax2.loglog(a_pts[mask], rel_err[mask], "o-", color="#1F4E79", ms=5, lw=1.5, label=r"$|\Gamma - \alpha^2| / \alpha^2$（$N_q=80$）")
    a_ref = np.array([0.04, 0.35])
    ax2.loglog(a_ref, a_ref ** 2, "--", color="#A12A2A", lw=1.4, label=r"基準線 $\alpha^2$（傾き $2$）")
    ax2.scatter(a_pts[~mask], rel_err[~mask], color="#B35C00", marker="s", s=45, zorder=5, label=r"$\alpha=2$（連続スペクトル域）")
    ax2.set_xlabel(r"無次元波数 $\alpha = k v_{\mathrm{th}} \tau$")
    ax2.set_ylabel(r"相対誤差 $|\Gamma - \alpha^2| / \alpha^2$")
    ax2.set_title(r"流体近似からの相対誤差（両対数）")
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(fontsize=7.5, loc="upper left")

    fig.tight_layout()
    out_pdf = FIGS / "ch10_shear_decay.pdf"
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"wrote {out_pdf}")


def plot_f1_shape() -> None:
    """図: BGK 1次分布 f^(1)/(tau M) の無次元形（単純せん断と温度勾配）."""
    FIGS.mkdir(exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.8))

    # 左パネル: 単純せん断流れ (d u_y / d x > 0) の等高線（c_z = 0 断面）
    cx = np.linspace(-3.0, 3.0, 161)
    cy = np.linspace(-3.0, 3.0, 161)
    CX, CY = np.meshgrid(cx, cy)
    # 無次元形: - xi_x * xi_y (ただし du_y/dx * tau を単位とする)
    val_shear = -CX * CY
    # 分子数で重み付けしたずれ (- xi_x xi_y exp(-(xi_x^2+xi_y^2)/2)) の方が物理的な形も見やすいので両方見比べられるが、
    # 指示は「f_1 の形（c の関数としての等高線か断面）」。f^(1)/(M_0 * tau * du_y/dx) = -xi_x xi_y と、
    # 分布そのものの変化 f^(1)/(M_0_peak * tau * du_y/dx) = -xi_x xi_y * exp(-(xi_x^2+xi_y^2)/2) を描く。
    val_shear_weighted = -CX * CY * np.exp(-0.5 * (CX ** 2 + CY ** 2))
    levels = np.linspace(-0.36, 0.36, 13)
    cf = ax1.contourf(CX, CY, val_shear_weighted, levels=levels, cmap="RdBu_r", extend="both")
    ax1.contour(CX, CY, val_shear_weighted, levels=[0.0], colors="#333333", linewidths=0.8)
    cb = fig.colorbar(cf, ax=ax1, shrink=0.9)
    cb.set_label(r"$f^{(1)} / (M_{\max}\,\tau\,\partial_x u_y)$", fontsize=8)
    ax1.set_xlabel(r"$c_x / v_{\mathrm{th}}$")
    ax1.set_ylabel(r"$c_y / v_{\mathrm{th}}$")
    ax1.set_title(r"単純せん断流の $f^{(1)}$（$c_z=0$ 断面）")
    ax1.set_aspect("equal")

    # 右パネル: 温度勾配 (d log T / d x > 0) の断面（c_y = c_z = 0）
    xi = np.linspace(-3.8, 3.8, 301)
    g_temp = -(0.5 * xi ** 2 - 2.5) * xi
    g_temp_weighted = g_temp * np.exp(-0.5 * xi ** 2)
    ax2.axhline(0.0, color="#555555", lw=0.8)
    ax2.axvline(0.0, color="#555555", lw=0.6, ls=":")
    ax2.plot(xi, g_temp_weighted, color="#1F4E79", lw=2.0, label=r"$-\left(\frac{1}{2}\xi_x^2-\frac{5}{2}\right)\xi_x e^{-\xi_x^2/2}$")
    ax2.fill_between(xi, 0.0, g_temp_weighted, where=(g_temp_weighted >= 0), color="#A12A2A", alpha=0.18, label=r"正のずれ（分子が増える）")
    ax2.fill_between(xi, 0.0, g_temp_weighted, where=(g_temp_weighted < 0), color="#1F4E79", alpha=0.18, label=r"負のずれ（分子が減る）")
    ax2.axvline(np.sqrt(5.0), color="#B35C00", lw=0.9, ls="--", label=r"符号反転 $|\xi_x|=\sqrt{5}\approx 2.24$")
    ax2.axvline(-np.sqrt(5.0), color="#B35C00", lw=0.9, ls="--")
    ax2.set_xlim(-3.8, 3.8)
    ax2.set_xlabel(r"$c_x / v_{\mathrm{th}}$")
    ax2.set_ylabel(r"$f^{(1)} / (M_{\max}\,v_{\mathrm{th}}\tau\,\partial_x \log T)$")
    ax2.set_title(r"温度勾配の $f^{(1)}$（$c_y=c_z=0$ 断面）")
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=7.2, loc="lower right")

    fig.tight_layout()
    out_pdf = FIGS / "ch10_f1_shape.pdf"
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"wrote {out_pdf}")


def main() -> int:
    t0 = time.perf_counter()
    print(f"Python {sys.version.split()[0]}, NumPy {np.__version__}, SciPy {scipy.__version__}")
    print(f"alpha_c = sqrt(pi/2) = {ALPHA_C:.6f}")

    rows = []
    for alpha in ALPHAS:
        g1, im1 = min_decay_gh(alpha, N_Q1)
        g2, im2 = min_decay_gh(alpha, N_Q2)
        g_disp = exact_decay_disp(alpha)
        g_ns = alpha ** 2
        rel_err_ns = abs(g2 - g_ns) / g_ns
        rel_diff_q = abs(g2 - g1) / g2
        rel_diff_disp = (abs(g2 - g_disp) / g_disp) if g_disp is not None else None
        rows.append({
            "alpha": alpha,
            "gamma_ns": g_ns,
            "gamma_q40": g1,
            "gamma_q80": g2,
            "imag_q80": im2,
            "gamma_disp": g_disp,
            "rel_err_ns": rel_err_ns,
            "rel_diff_q": rel_diff_q,
            "rel_diff_disp": rel_diff_disp,
        })
        disp_str = f"{g_disp:.8f}" if g_disp is not None else "   (none) "
        diff_d_str = f"{rel_diff_disp:.2e}" if rel_diff_disp is not None else "   -    "
        print(
            f"alpha={alpha:4.2f} | NS={g_ns:6.4f} | Q40={g1:.8f} | Q80={g2:.8f} "
            f"| disp={disp_str} | rel_NS={rel_err_ns:.4f} | dQ={rel_diff_q:.2e} | dDisp={diff_d_str}"
        )

    # 収束次数
    by_a = {r["alpha"]: r for r in rows}
    p_005_010 = float(np.log(by_a[0.1]["rel_err_ns"] / by_a[0.05]["rel_err_ns"]) / np.log(2.0))
    p_010_020 = float(np.log(by_a[0.2]["rel_err_ns"] / by_a[0.1]["rel_err_ns"]) / np.log(2.0))
    print(f"convergence order (0.05->0.10): {p_005_010:.4f}")
    print(f"convergence order (0.10->0.20): {p_010_020:.4f}")

    # 判定（事前に固定した基準）
    checks = []

    def check(name: str, ok: bool, detail: str):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name}: {detail}")

    check("P1_small_alpha_0.05", by_a[0.05]["rel_err_ns"] <= 0.01, f"rel_err={by_a[0.05]['rel_err_ns']:.6f} <= 0.01")
    check("P2_order_0.05_0.10", 1.85 <= p_005_010 <= 2.15, f"p={p_005_010:.4f} in [1.85, 2.15]")
    check("P2_order_0.10_0.20", 1.85 <= p_010_020 <= 2.15, f"p={p_010_020:.4f} in [1.85, 2.15]")
    check("P3_large_alpha_1.0", by_a[1.0]["rel_err_ns"] >= 0.20, f"rel_err={by_a[1.0]['rel_err_ns']:.4f} >= 0.20")
    check(
        "P3_large_alpha_2.0",
        (0.99 <= by_a[2.0]["gamma_q80"] <= 1.05) and (by_a[2.0]["rel_err_ns"] >= 0.70),
        f"gamma={by_a[2.0]['gamma_q80']:.6f}, rel_err={by_a[2.0]['rel_err_ns']:.4f}",
    )

    for a in [0.05, 0.1, 0.2, 0.5]:
        check(
            f"P4_quad_conv_{a}",
            (by_a[a]["rel_diff_q"] <= 1e-6) and (by_a[a]["rel_diff_disp"] <= 1e-6),
            f"dQ={by_a[a]['rel_diff_q']:.2e}, dDisp={by_a[a]['rel_diff_disp']:.2e}",
        )

    if by_a[1.0]["rel_diff_q"] > 1e-3 or by_a[1.0]["rel_diff_disp"] > 1e-3:
        print(f"[INFO] alpha=1.0 near alpha_c: dQ={by_a[1.0]['rel_diff_q']:.2e}, dDisp={by_a[1.0]['rel_diff_disp']:.2e}")
    else:
        print(f"[INFO] alpha=1.0 converged well: dQ={by_a[1.0]['rel_diff_q']:.2e}, dDisp={by_a[1.0]['rel_diff_disp']:.2e}")

    plot_shear_decay(rows)
    plot_f1_shape()

    elapsed = time.perf_counter() - t0
    check("P5_runtime", elapsed <= 60.0, f"elapsed={elapsed:.2f}s <= 60s")

    all_ok = all(c["ok"] for c in checks)
    payload = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "alpha_c": ALPHA_C,
        "n_q1": N_Q1,
        "n_q2": N_Q2,
        "elapsed_s": elapsed,
        "order_005_010": p_005_010,
        "order_010_020": p_010_020,
        "rows": rows,
        "checks": checks,
        "all_ok": all_ok,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {OUT_JSON} (all_ok={all_ok}, elapsed={elapsed:.2f}s)")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
