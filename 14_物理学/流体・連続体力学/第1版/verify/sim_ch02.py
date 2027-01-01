"""PH9 第2章 数値実験と図の生成スクリプト (verify/sim_ch02.py).

決定論的な数値実験（乱数は使用しない）。
結果を見る前に以下の目的・合否基準・失敗条件を固定して実行する。

【目的】
周期区間 [0, 2π) 上で発散が0でない定常速度場 u(x) = sin(x) に従う
1次元連続の式 ∂_t ρ + ∂_x(ρ u) = 0（初期密度 ρ_0(x) = 2 + cos(x)）を、
  (i) 保存形の有限体積法（1次風上流束、前進オイラー法）
  (ii) 非保存形 ∂_t ρ + u ∂_x ρ + ρ ∂_x u = 0 の風上差分（前進オイラー法）
の2通りで解き、特性曲線に沿うラグランジュ形の厳密解 ρ(χ(X,t),t) J(X,t) = ρ_0(X)
と比較して、全質量保存の誤差と格子細分化による収束次数を確認する。

【事前固定の合否基準】
C1: 厳密解（閉形式）と流跡線・ヤコビアンの RK4 数値積分による参照解の
    t=1.0 での最大差が < 1.0e-8。
C2: 保存形有限体積法 (i) の全質量相対誤差 max_{t∈[0,1.0]} |M(t)-M(0)|/M(0) が
    すべての格子数 N ∈ {32, 64, 128, 256, 512} で < 1.0e-13（丸め誤差の範囲）。
C3: 非保存形差分 (ii) の全質量相対誤差 |M(1.0)-M(0)|/M(0) が、N=64 で保存形より
    十分大きく（> 1.0e-3）、N を倍にするごとに減少すること（N=64 と N=512 の比 > 4）。
C4: 保存形 (i) の厳密解に対する L^1 誤差 e_1(N) = ∫|ρ_N - ρ_exact| dx が、
    N=256→512 で収束次数 p = log2(e_1(256)/e_1(512)) ∈ [0.85, 1.15]（1次収束）。
C5: 非保存形 (ii) の厳密解に対する L^1 誤差も、N=256→512 で
    収束次数 p ∈ [0.85, 1.15]（滑らかな解なので非保存形も収束はする）。

【失敗条件（この条件では合わなくて正しい）】
F1: CFL 数 ν = (dt/dx) max|u| が 1 を超える（本実験では ν = 0.4）と、
    前進オイラー＋風上差分は不安定になり振動・発散する。
F2: 解が不連続（衝撃波）を含む場合、非保存形差分は誤った位置・速さの
    弱解へ収束するか破綻する（C5 は滑らかな解でのみ成立する）。
F3: u=sin(x) では x=π に密度が指数的に集まるため、t を大きくする（例 t=5）と
    固定格子ではピークの厚みが Δx を下回り、相対誤差が大きくなる。
"""

import math
import pathlib
import sys
import numpy as np
import scipy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False

OUT_DIR = pathlib.Path(__file__).resolve().parent.parent / "figs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def u_vel(x):
    return np.sin(x)


def ux_vel(x):
    return np.cos(x)


def rho0(X):
    return 2.0 + np.cos(X)


def rho_exact(x, t):
    """u(x)=sin(x) に対するラグランジュ形 ρ(x,t) = ρ_0(X(x,t)) * (dX/dx) の閉形式."""
    X = 2.0 * np.arctan2(np.exp(-t) * np.sin(x / 2.0), np.cos(x / 2.0))
    dX_dx = 1.0 / (np.cosh(t) + np.cos(x) * np.sinh(t))
    return rho0(X) * dX_dx


def verify_exact_with_rk4(t_end=1.0):
    """C1: 閉形式の厳密解を RK4 で解いた (χ, J) の流跡線積分と比較する."""
    Xs = np.linspace(0.15, 2.0 * np.pi - 0.15, 40)
    steps = 1000
    dt = t_end / steps

    def rhs(y):
        x, J = y[0], y[1]
        return np.array([np.sin(x), J * np.cos(x)])

    y = np.vstack([Xs, np.ones_like(Xs)])
    for _ in range(steps):
        k1 = rhs(y)
        k2 = rhs(y + 0.5 * dt * k1)
        k3 = rhs(y + 0.5 * dt * k2)
        k4 = rhs(y + dt * k3)
        y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    x_end, J_end = y[0], y[1]
    rho_rk4 = rho0(Xs) / J_end
    rho_cf = rho_exact(x_end, t_end)
    err = float(np.max(np.abs(rho_rk4 - rho_cf)))
    return err


def solve_conservative_fv(N, t_end=1.0, cfl=0.4):
    """(i) 保存形有限体積法（1次風上流束、前進オイラー法）."""
    L = 2.0 * np.pi
    dx = L / N
    x = (np.arange(N) + 0.5) * dx
    x_face = np.arange(N) * dx  # 左面 x_{i-1/2}
    u_face = u_vel(x_face)

    dt_target = cfl * dx
    steps = int(math.ceil(t_end / dt_target))
    dt = t_end / steps

    rho = rho0(x).copy()
    m0 = float(np.sum(rho) * dx)
    times = np.linspace(0.0, t_end, steps + 1)
    mass_rel = np.zeros(steps + 1)

    for n in range(steps):
        rho_left = np.roll(rho, 1)  # ρ_{i-1}
        # 面 x_{i-1/2} の風上流束 F_{i-1/2}
        F_left = np.where(u_face >= 0.0, u_face * rho_left, u_face * rho)
        F_right = np.roll(F_left, -1)  # F_{i+1/2}
        rho = rho - (dt / dx) * (F_right - F_left)
        m = float(np.sum(rho) * dx)
        mass_rel[n + 1] = abs(m - m0) / m0

    return x, rho, times, mass_rel, dx


def solve_nonconservative_fd(N, t_end=1.0, cfl=0.4):
    """(ii) 非保存形差分 ∂_t ρ + u ∂_x ρ + ρ ∂_x u = 0（1次風上差分、前進オイラー法）."""
    L = 2.0 * np.pi
    dx = L / N
    x = (np.arange(N) + 0.5) * dx
    u = u_vel(x)
    ux = ux_vel(x)

    dt_target = cfl * dx
    steps = int(math.ceil(t_end / dt_target))
    dt = t_end / steps

    rho = rho0(x).copy()
    m0 = float(np.sum(rho) * dx)
    times = np.linspace(0.0, t_end, steps + 1)
    mass_rel = np.zeros(steps + 1)

    for n in range(steps):
        drho_back = (rho - np.roll(rho, 1)) / dx
        drho_fwd = (np.roll(rho, -1) - rho) / dx
        drho = np.where(u >= 0.0, drho_back, drho_fwd)
        rho = rho - dt * (u * drho + rho * ux)
        m = float(np.sum(rho) * dx)
        mass_rel[n + 1] = abs(m - m0) / m0

    return x, rho, times, mass_rel, dx


def main():
    print(f"Python {sys.version.split()[0]}, NumPy {np.__version__}, SciPy {scipy.__version__}, Matplotlib {matplotlib.__version__}")
    t_end = 1.0
    Ns = [32, 64, 128, 256, 512]

    # C1
    err_rk4 = verify_exact_with_rk4(t_end)
    print(f"C1 exact vs RK4 max diff: {err_rk4:.3e}")
    assert err_rk4 < 1.0e-8, f"C1 failed: {err_rk4}"

    # 実験実行
    l1_cons = []
    l1_nonc = []
    merr_cons = []
    merr_nonc = []
    data_64 = {}
    data_128 = {}

    for N in Ns:
        xc, rhoc, tc, mc, dx = solve_conservative_fv(N, t_end=t_end)
        xn, rhon, tn, mn, _ = solve_nonconservative_fd(N, t_end=t_end)
        rex = rho_exact(xc, t_end)
        e_c = float(np.sum(np.abs(rhoc - rex)) * dx)
        e_n = float(np.sum(np.abs(rhon - rex)) * dx)
        l1_cons.append(e_c)
        l1_nonc.append(e_n)
        merr_cons.append(float(np.max(mc)))
        merr_nonc.append(float(mn[-1]))
        print(f"N={N:3d}: cons mass_max={merr_cons[-1]:.2e}, L1={e_c:.4e} | nonc mass_end={merr_nonc[-1]:.4e}, L1={e_n:.4e}")
        if N == 64:
            data_64 = dict(x=xc, rhoc=rhoc, rhon=rhon, tc=tc, mc=mc, tn=tn, mn=mn)
        if N == 128:
            data_128 = dict(x=xc, rhoc=rhoc, rhon=rhon, tc=tc, mc=mc, tn=tn, mn=mn)

    # 合否判定
    assert max(merr_cons) < 1.0e-13, f"C2 failed: {merr_cons}"
    idx64 = Ns.index(64)
    idx512 = Ns.index(512)
    ratio_m = merr_nonc[idx64] / merr_nonc[idx512]
    assert merr_nonc[idx64] > 1.0e-3 and ratio_m > 4.0, f"C3 failed: m64={merr_nonc[idx64]}, ratio={ratio_m}"

    p_cons = math.log2(l1_cons[-2] / l1_cons[-1])
    p_nonc = math.log2(l1_nonc[-2] / l1_nonc[-1])
    print(f"Order (256->512): cons p={p_cons:.3f}, nonc p={p_nonc:.3f}")
    assert 0.85 <= p_cons <= 1.15, f"C4 failed: p_cons={p_cons}"
    assert 0.85 <= p_nonc <= 1.15, f"C5 failed: p_nonc={p_nonc}"

    # 失敗条件の記録（参考）: N=64, t=1.0, CFL=1.25 で振動・発散が起きるか
    _, rho_bad, _, _, _ = solve_conservative_fv(64, t_end=t_end, cfl=1.25)
    print(f"Failure check (CFL=1.25): max|rho|={np.max(np.abs(rho_bad)):.3e}, min(rho)={np.min(rho_bad):.3e}")

    # ---------- 図の生成（3パネル横並び） ----------
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.35), constrained_layout=True)

    # (a) 密度分布 (t=1.0, N=64)
    ax = axes[0]
    xf = np.linspace(0.0, 2.0 * np.pi, 400)
    ax.plot(xf, rho_exact(xf, t_end), color="#222222", lw=1.8, label="厳密解（$t=1$）")
    ax.plot(xf, rho0(xf), color="#888888", lw=1.1, ls=":", label="初期密度（$t=0$）")
    ax.plot(data_64["x"][::2], data_64["rhoc"][::2], "o", ms=3.5, mfc="none",
            mec="#1F4E79", mew=1.0, label="保存形（$N=64$）")
    ax.plot(data_64["x"][1::2], data_64["rhon"][1::2], "s", ms=3.0, mfc="none",
            mec="#A12A2A", mew=0.9, label="非保存形（$N=64$）")
    ax.set_xlabel("位置 $x$（無次元）", fontsize=9.5)
    ax.set_ylabel("密度 $\\rho(x,t)$（無次元）", fontsize=9.5)
    ax.set_title("(a) 密度の形（$u=\\sin x$）", fontsize=10)
    ax.set_xlim(0, 2 * np.pi)
    ax.set_xticks([0, np.pi / 2, np.pi, 3 * np.pi / 2, 2 * np.pi])
    ax.set_xticklabels(["$0$", "$\\pi/2$", "$\\pi$", "$3\\pi/2$", "$2\\pi$"])
    ax.set_ylim(0.6, 4.65)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.3, loc="upper center", ncol=2, frameon=True, framealpha=0.95, columnspacing=0.9, handlelength=1.8)

    # (b) 全質量の相対誤差の時間推移
    ax = axes[1]
    floor = 1e-16
    ax.semilogy(data_64["tc"], np.maximum(data_64["mc"], floor), color="#1F4E79", lw=1.5,
                label="保存形（$N=64$）")
    ax.semilogy(data_64["tn"][1:], data_64["mn"][1:], color="#A12A2A", lw=1.6,
                label="非保存形（$N=64$）")
    ax.semilogy(data_128["tn"][1:], data_128["mn"][1:], color="#B35C00", lw=1.4, ls="--",
                label="非保存形（$N=128$）")
    ax.set_xlabel("時刻 $t$（無次元）", fontsize=9.5)
    ax.set_ylabel("$|M(t)-M(0)|/M(0)$", fontsize=9.5)
    ax.set_title("(b) 全質量の相対誤差", fontsize=10)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(2e-17, 1e-1)
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=7.6, loc="center right", frameon=True, framealpha=0.92)
    ax.text(0.03, 3.5e-16, "丸め誤差の範囲（$1.4\\times10^{-16}$以下）", fontsize=6.9, color="#1F4E79")

    # (c) L^1 誤差と収束次数
    ax = axes[2]
    Ns_arr = np.array(Ns, dtype=float)
    ax.loglog(Ns_arr, l1_cons, "o-", color="#1F4E79", lw=1.5, ms=4.5, label="保存形")
    ax.loglog(Ns_arr, l1_nonc, "s--", color="#A12A2A", lw=1.4, ms=4.2, label="非保存形")
    ref = l1_cons[0] * (Ns_arr / Ns_arr[0]) ** (-1.0) * 0.65
    ax.loglog(Ns_arr, ref, ":", color="#444444", lw=1.2, label="傾き $-1$（1次精度）")
    ax.set_xlabel("格子数 $N$", fontsize=9.5)
    ax.set_ylabel("$L^1$ 誤差（$t=1$）", fontsize=9.5)
    ax.set_title("(c) 厳密解への収束", fontsize=10)
    ax.set_xticks(Ns)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=7.6, loc="lower left", frameon=True, framealpha=0.92)

    out_pdf = OUT_DIR / "ch02_continuity_exp.pdf"
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {out_pdf}")
    print("ALL SIM CRITERIA C1-C5 PASSED")


if __name__ == "__main__":
    main()
