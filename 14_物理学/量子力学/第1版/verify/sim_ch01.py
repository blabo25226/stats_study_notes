"""PH8 第1章 数値実験: プランクの式の数値積分によるシュテファン・ボルツマン定数とウィーンの変位則定数の検証。

【実行前に固定した目的・合格基準・失敗条件】
目的:
  無次元化されたプランクの被積分関数 f(x) = x^3 / (exp(x) - 1) を数値積分して
  シュテファン・ボルツマン定数 sigma を求め、また x = 5(1 - exp(-x)) を二分法で解いて
  ウィーンの波長変位則定数 b = hc / (k_B x*) を求め、理論値（SI定義値と pi^4/15、
  および CODATA 推奨値）と比較する。あわせて黒体放射スペクトル図 figs/ch01_blackbody.pdf を生成する。

乱数: 使用しない（完全に決定論的）。

合格基準（実行前に固定）:
  (C1) scipy.integrate.quad による区間 [0, 50] の積分と解析値 pi^4/15 の相対誤差が 1e-10 未満。
       さらに x > 50 の裾の上界が 1e-15 未満であることを解析的評価で確認する。
  (C2) 複合台形則（区間 [0, 50]、分割数 N=2000）による積分の相対誤差が 1e-6 未満であり、
       N=500 と N=1000 の比較で誤差が概ね 1/4 以下（2次収束）に減る。
  (C3) 数値積分から得た sigma と理論値 pi^2 k_B^4 / (60 hbar^3 c^2) の相対誤差が 1e-10 未満。
  (C4) 二分法（初期区間 [4.0, 6.0]、60反復）で得た x* の残差 |x* - 5(1 - exp(-x*))| < 1e-12、
       かつ b_num = hc/(k_B x*) と CODATA 値 2.897771955e-3 m K の相対誤差が 1e-9 未満。
  (C5) 振動数表示の変位則 x_nu = 3(1 - exp(-x_nu)) の解について残差 < 1e-12、
       b'_num = k_B x_nu / h と 5.878925757e10 Hz/K の相対誤差が 1e-9 未満。

失敗条件（この条件では合わなくて正しい）:
  - 積分の上端 X_max が小さすぎる（例: X_max = 5）と、裾の欠落で sigma が系統的に小さく出る。
  - x = 0 近傍の特異性の見かけ（0/0）を処理しない、または格子が粗すぎると台形則の誤差が大きくなる。

実行方法:
  PYTHONIOENCODING=utf-8 python verify/sim_ch01.py
"""
import math
import pathlib
import numpy as np
from scipy import integrate
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# SI 2019 定義値（厳密）
h = 6.62607015e-34       # J s
hbar = h / (2.0 * math.pi)
e_charge = 1.602176634e-19  # C
k_B = 1.380649e-23       # J / K
c = 299792458.0          # m / s

# 比較用の参照値（NIST / CODATA）
b_ref_codata = 2.897771955e-3    # m K
bp_ref_codata = 5.878925757e10   # Hz / K

OUT_DIR = pathlib.Path(__file__).resolve().parent.parent / "figs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def planck_integrand(x: float) -> float:
    if x == 0.0:
        return 0.0
    if x > 700.0:
        return 0.0
    # x^3 / expm1(x) により x -> 0 近傍での桁落ちを避ける
    return (x ** 3) / math.expm1(x)


def planck_integrand_vec(x: np.ndarray) -> np.ndarray:
    out = np.zeros_like(x, dtype=float)
    mask = (x > 0.0) & (x <= 700.0)
    xm = x[mask]
    out[mask] = (xm ** 3) / np.expm1(xm)
    return out


def bisect_root(func, a: float, b: float, n_iter: int = 60) -> float:
    fa = func(a)
    fb = func(b)
    assert fa * fb < 0.0, f"sign change required: f({a})={fa}, f({b})={fb}"
    for _ in range(n_iter):
        m = 0.5 * (a + b)
        fm = func(m)
        if fa * fm <= 0.0:
            b, fb = m, fm
        else:
            a, fa = m, fm
    return 0.5 * (a + b)


def make_figure() -> None:
    plt.rcParams.update({
        "font.size": 10,
        "font.family": ["Yu Gothic", "MS Gothic", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "axes.unicode_minus": False,
        "axes.labelsize": 11,
        "legend.fontsize": 9,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
    })

    # 波長表示のエネルギー密度 u_lambda(lambda, T) [J / m^4] = 8 pi h c / lambda^5 / (exp(hc/(lambda k_B T)) - 1)
    # 1 J/m^4 = 1e-6 J / (m^3 um) = 1e-9 J / (m^3 nm) = 1e-6 mJ / (m^3 nm)
    lam_nm = np.linspace(120.0, 2200.0, 800)
    lam_m = lam_nm * 1e-9

    def u_lam_planck(lam, T):
        x = h * c / (lam * k_B * T)
        return (8.0 * math.pi * h * c / (lam ** 5)) / np.expm1(x) * 1e-6

    def u_lam_rj(lam, T):
        return (8.0 * math.pi * k_B * T / (lam ** 4)) * 1e-6

    def u_lam_wien(lam, T):
        x = h * c / (lam * k_B * T)
        return (8.0 * math.pi * h * c / (lam ** 5)) * np.exp(-x) * 1e-6

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.6))

    # 左パネル: T = 5000 K でプランク・レイリー・ジーンズ・ウィーンを比較
    T0 = 5000.0
    y_p0 = u_lam_planck(lam_m, T0)
    y_max = float(np.max(y_p0)) * 1.35
    ax1.axvspan(380, 750, color="#ffe8a3", alpha=0.38, label="可視光（380〜750 nm）")
    ax1.plot(lam_nm, y_p0, color="#1F4E79", lw=2.1, label="プランク")
    ax1.plot(lam_nm, u_lam_rj(lam_m, T0), color="#A12A2A", lw=1.6, ls="--", label="レイリー・ジーンズ")
    ax1.plot(lam_nm, u_lam_wien(lam_m, T0), color="#2E6B30", lw=1.6, ls="-.", label="ウィーンの近似")
    ax1.set_xlim(120, 2200)
    ax1.set_ylim(0, y_max)
    ax1.set_xlabel(r"波長 $\lambda$ (nm)")
    ax1.set_ylabel(r"$u_\lambda$ ($\mathrm{mJ\,m^{-3}\,nm^{-1}}$)")
    ax1.set_title(r"$T = 5000\,\mathrm{K}$")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax1.grid(alpha=0.25)

    # 右パネル: 異なる温度 (3000, 4000, 5000 K) でのプランク分布とピーク位置の移動
    for T, col in [(3000.0, "#A12A2A"), (4000.0, "#B35C00"), (5000.0, "#1F4E79")]:
        y = u_lam_planck(lam_m, T)
        ax2.plot(lam_nm, y, color=col, lw=2.0, label=f"$T={int(T)}\\,\\mathrm{{K}}$")
        lam_peak_nm = (b_ref_codata / T) * 1e9
        if lam_peak_nm <= 2200:
            y_peak = u_lam_planck(lam_peak_nm * 1e-9, T)
            ax2.plot([lam_peak_nm], [y_peak], "o", color=col, ms=4.8)
    ax2.axvspan(380, 750, color="#ffe8a3", alpha=0.38)
    ax2.set_xlim(120, 2200)
    ax2.set_ylim(0, y_max)
    ax2.set_xlabel(r"波長 $\lambda$ (nm)")
    ax2.set_ylabel(r"$u_\lambda$ ($\mathrm{mJ\,m^{-3}\,nm^{-1}}$)")
    ax2.set_title("ピーク波長の移動")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    out_path = OUT_DIR / "ch01_blackbody.pdf"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"saved figure: {out_path}")


def main() -> None:
    print(f"numpy={np.__version__}, matplotlib={matplotlib.__version__}")
    import scipy
    print(f"scipy={scipy.__version__}")

    I_exact = (math.pi ** 4) / 15.0

    # (C1) quad 積分と裾の上界
    I_quad, est_err = integrate.quad(planck_integrand, 0.0, 50.0, epsabs=1e-14, epsrel=1e-13)
    rel_quad = abs(I_quad - I_exact) / I_exact
    # x >= 50 では e^x - 1 >= e^x / 2 なので、被積分関数 <= 2 x^3 e^{-x}
    # int_{X}^\infty x^3 e^{-x} dx = e^{-X} (X^3 + 3X^2 + 6X + 6)
    X_max = 50.0
    tail_bound = 2.0 * math.exp(-X_max) * (X_max**3 + 3*X_max**2 + 6*X_max + 6)
    print(f"I_exact = {I_exact:.15f}")
    print(f"I_quad  = {I_quad:.15f} (est_err={est_err:.2e}, rel_err={rel_quad:.2e})")
    print(f"tail_bound (x>=50) = {tail_bound:.2e}")
    assert rel_quad < 1e-10, f"C1 failed: rel_quad={rel_quad}"
    assert tail_bound < 1e-15, f"C1 tail failed: tail_bound={tail_bound}"

    # 失敗条件の確認（参考出力: X_max = 5 と短く切った場合）
    I_trunc5, _ = integrate.quad(planck_integrand, 0.0, 5.0)
    print(f"ref (trunc X_max=5): I={I_trunc5:.6f}, rel_err={abs(I_trunc5-I_exact)/I_exact:.4f}")

    # (C2) 複合台形則の収束確認（区間 [0, 50]）
    trap_errs = {}
    for N in [500, 1000, 2000]:
        xs = np.linspace(0.0, 50.0, N + 1)
        ys = planck_integrand_vec(xs)
        I_trap = float(np.trapezoid(ys, xs)) if hasattr(np, "trapezoid") else float(np.trapz(ys, xs))
        rel_trap = abs(I_trap - I_exact) / I_exact
        trap_errs[N] = (I_trap, rel_trap)
        print(f"trap N={N:4d}: I={I_trap:.15f}, rel_err={rel_trap:.3e}")
    assert trap_errs[2000][1] < 1e-6, f"C2 failed: {trap_errs[2000][1]}"
    ratio = trap_errs[1000][1] / trap_errs[500][1]
    print(f"trap error ratio (N=1000 / N=500) = {ratio:.4f}")
    assert ratio <= 0.26, f"C2 convergence ratio failed: {ratio}"

    # (C3) シュテファン・ボルツマン定数
    # u = (8 pi k_B^4 / (h^3 c^3)) * I * T^4,  sigma = c u / (4 T^4) = (2 pi k_B^4 / (h^3 c^2)) * I
    sigma_num = (2.0 * math.pi * (k_B ** 4) / ((h ** 3) * (c ** 2))) * I_quad
    sigma_exact = (math.pi ** 2) * (k_B ** 4) / (60.0 * (hbar ** 3) * (c ** 2))
    rel_sigma = abs(sigma_num - sigma_exact) / sigma_exact
    a_r = 4.0 * sigma_exact / c
    print(f"sigma_num   = {sigma_num:.12e} W m^-2 K^-4")
    print(f"sigma_exact = {sigma_exact:.12e} W m^-2 K^-4 (rel_err={rel_sigma:.2e})")
    print(f"a_r         = {a_r:.12e} J m^-3 K^-4")
    assert rel_sigma < 1e-10, f"C3 failed: rel_sigma={rel_sigma}"

    # (C4) ウィーンの変位則（波長表示）: x = 5(1 - exp(-x))
    g_lam = lambda x: x - 5.0 * (1.0 - math.exp(-x))
    x_lam = bisect_root(g_lam, 4.0, 6.0, n_iter=60)
    res_lam = abs(g_lam(x_lam))
    b_num = h * c / (k_B * x_lam)
    rel_b = abs(b_num - b_ref_codata) / b_ref_codata
    print(f"x_lam   = {x_lam:.12f} (residual={res_lam:.2e})")
    print(f"b_num   = {b_num:.12e} m K (rel_err vs CODATA={rel_b:.2e})")
    assert res_lam < 1e-12, f"C4 residual failed: {res_lam}"
    assert rel_b < 1e-9, f"C4 b_num failed: {rel_b}"

    # (C5) ウィーンの変位則（振動数表示）: x_nu = 3(1 - exp(-x_nu))
    g_nu = lambda x: x - 3.0 * (1.0 - math.exp(-x))
    x_nu = bisect_root(g_nu, 2.0, 4.0, n_iter=60)
    res_nu = abs(g_nu(x_nu))
    bp_num = k_B * x_nu / h
    rel_bp = abs(bp_num - bp_ref_codata) / bp_ref_codata
    print(f"x_nu    = {x_nu:.12f} (residual={res_nu:.2e})")
    print(f"bp_num  = {bp_num:.12e} Hz/K (rel_err vs CODATA={rel_bp:.2e})")
    assert res_nu < 1e-12, f"C5 residual failed: {res_nu}"
    assert rel_bp < 1e-9, f"C5 bp_num failed: {rel_bp}"

    # 補足: lambda_max * nu_max / c = x_nu / x_lam != 1
    print(f"x_nu / x_lam = {x_nu / x_lam:.6f}")

    make_figure()
    print("ALL SIM_CH01 CHECKS PASSED")


if __name__ == "__main__":
    main()
