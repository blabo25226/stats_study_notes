"""第13章の数値実験：断熱不変量（遅い角振動数変化）、急な切り替え（負の対照）、
積分法の比較、およびセパラトリクス通過の図示。

乱数は使わない。設定・合格基準・失敗条件は実行の前に決めた（結果を見た後で変えない）。

【実験の設定】
  系: 1自由度の調和振動子 H(q,p,t) = p^2/(2m) + (1/2) m omega(eps*t)^2 q^2
      m = 1.0, omega_0 = 1.0, J(0) = 1.0
      初期条件: q(0) = 0.0, p(0) = sqrt(2 * m * omega_0 * J(0)) = sqrt(2) (位相 theta(0) = 0)
      変化: omega(tau) = 1.0 + tau (0 <= tau <= 1, tau = eps * t)、1.0 から 2.0 へ線形に増加
  eps の4水準: [0.08, 0.04, 0.02, 0.01]
  時間刻み: 速度ベレ法 (時間依存 omega に対する kick-drift-kick) で dt = 0.005
            eps = 0.04 において、比較用に非シンプレクティックな4次ルンゲ・クッタ法 (RK4, dt = 0.005)
            および刻み半分 (dt = 0.0025) の速度ベレ法も実行する。
  負の対照: t = 0 で omega を 1.0 から 2.0 へ急に切り替える (q(0)=0, p(0)=sqrt(2) を保つ)。
            理論値 J_+ / J_- = omega_0 / omega_1 = 0.5 なので |J_+ - J_-| = 0.5。

【合格基準（実行前に固定）】
  (P1) 4水準の eps について log(max_{0<=t<=1/eps} |J(t) - J(0)|) を log(eps) に線形回帰した傾きが
       0.85 <= slope <= 1.15 の範囲にある。
  (P2) 4水準すべてで max_{0<=t<=1/eps} |J(t) - J(0)| / eps <= C_theo。
       ここで C_theo は定理の証明から出る明示的な上界（eps_0 = 0.5 として）
       C_theo = J(0)*exp(M1)*(2*M1/w_min + (M2 + M1^2)/w_min + 2*M1*A_theta/w_min^2) = 11.5 * e ≈ 31.26。
  (P3) 負の対照の |J_+ - J_-| が、最も遅い eps = 0.01 の max_t |J(t) - J(0)| の 10 倍以上である。
  (P4) eps = 0.04 で、速度ベレ法 (dt = 0.005) と RK4 (dt = 0.005) の J(t) の差の最大が 1e-4 以下であり、
       かつ dt = 0.0025 の速度ベレ法と RK4 の差の最大が dt = 0.005 のときより小さい。

【失敗条件（実行前に固定）】
  (P1)〜(P4) のいずれか1つでも満たさない場合は FAIL とし、終了コード 1 を返す。

【セパラトリクス通過の図（ch13_sep.pdf、定理の検証ではなく現象の可視化）】
  単振り子 H(phi, p, t) = p^2/2 + g(eps*t)*(1 - cos(phi)) (m=1, ell=1)
  g(tau) = 1.0 + 2.0*tau (0 <= tau <= 1), eps = 0.02, dt = 0.005 (速度ベレ法)
  初期条件: phi(0) = 0, E(0) = 2.5 (初期セパラトリクス E_sep(0) = 2.0 より上なので回転運動から開始)。
  g が増えると E_sep = 2*g が 2.0 から 6.0 へ増え、セパラトリクスを横切って振動運動に捕獲される。
  回転では1周分の作用 J_rot = (1/2pi) int_{-pi}^{pi} |p| dphi、
  振動では1往復分の作用 J_lib = (2/pi) int_0^{phi_max} |p| dphi を数値積分で計算して描く。

図は ../figs/ch13_num.pdf と ../figs/ch13_sep.pdf に保存する。
"""
import math
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import integrate

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
FIGS.mkdir(exist_ok=True)
plt.rcParams["font.family"] = ["Yu Gothic", "MS Gothic"]
plt.rcParams["axes.unicode_minus"] = False

# ---- 実験パラメータ（固定） ----
M = 1.0
W0 = 1.0
J0 = 1.0
EPS_LIST = [0.08, 0.04, 0.02, 0.01]
DT = 0.005
Q0 = 0.0
P0 = math.sqrt(2.0 * M * W0 * J0)

# 定理の証明から得る明示定数（eps_0 = 0.5）
W_MIN, W_MAX, W1 = 1.0, 2.0, 1.0
M1, M2 = 1.0, 1.0
EPS0 = 0.5
THETA_MAX = W_MAX + 0.5 * W_MIN
A_THETA = W1 + 0.5 * EPS0 * M2 + M1 * THETA_MAX
C_THEO = J0 * math.exp(M1) * (2.0 * M1 / W_MIN + (M2 + M1**2) / W_MIN + 2.0 * M1 * A_THETA / W_MIN**2)


def omega_fn(tau):
    return W0 * (1.0 + tau)


def integrate_verlet_osc(eps, dt=DT):
    t_end = 1.0 / eps
    n_steps = int(round(t_end / dt))
    h = t_end / n_steps
    ts = np.linspace(0.0, t_end, n_steps + 1)
    ws = omega_fn(eps * ts)
    qs = np.empty(n_steps + 1)
    ps = np.empty(n_steps + 1)
    q, p = Q0, P0
    qs[0], ps[0] = q, p
    for i in range(n_steps):
        w_i = ws[i]
        w_next = ws[i + 1]
        p_half = p - 0.5 * h * M * (w_i * w_i) * q
        q = q + h * p_half / M
        p = p_half - 0.5 * h * M * (w_next * w_next) * q
        qs[i + 1], ps[i + 1] = q, p
    Js = (ps * ps) / (2.0 * M * ws) + 0.5 * M * ws * (qs * qs)
    return ts, ws, qs, ps, Js


def integrate_rk4_osc(eps, dt=DT):
    t_end = 1.0 / eps
    n_steps = int(round(t_end / dt))
    h = t_end / n_steps
    ts = np.linspace(0.0, t_end, n_steps + 1)
    ws = omega_fn(eps * ts)
    qs = np.empty(n_steps + 1)
    ps = np.empty(n_steps + 1)
    q, p = Q0, P0
    qs[0], ps[0] = q, p

    def rhs(t, qv, pv):
        w = omega_fn(eps * t)
        return pv / M, -M * w * w * qv

    for i in range(n_steps):
        t = ts[i]
        k1q, k1p = rhs(t, q, p)
        k2q, k2p = rhs(t + 0.5 * h, q + 0.5 * h * k1q, p + 0.5 * h * k1p)
        k3q, k3p = rhs(t + 0.5 * h, q + 0.5 * h * k2q, p + 0.5 * h * k2p)
        k4q, k4p = rhs(t + h, q + h * k3q, p + h * k3p)
        q += (h / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q)
        p += (h / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
        qs[i + 1], ps[i + 1] = q, p
    Js = (ps * ps) / (2.0 * M * ws) + 0.5 * M * ws * (qs * qs)
    return ts, ws, qs, ps, Js


def pendulum_action(E, gval):
    e_sep = 2.0 * gval
    if E > e_sep:
        val, _ = integrate.quad(
            lambda phi: math.sqrt(max(0.0, 2.0 * (E - gval * (1.0 - math.cos(phi))))),
            -math.pi, math.pi, epsabs=1e-10, epsrel=1e-10, limit=100
        )
        return val / (2.0 * math.pi), True
    else:
        c = max(-1.0, min(1.0, 1.0 - E / gval))
        phi_max = math.acos(c)
        val, _ = integrate.quad(
            lambda phi: math.sqrt(max(0.0, 2.0 * (E - gval * (1.0 - math.cos(phi))))),
            0.0, phi_max, epsabs=1e-10, epsrel=1e-10, limit=100
        )
        return 2.0 * val / math.pi, False


def run_separatrix():
    eps_sep = 0.02
    dt_sep = 0.005
    t_end = 1.0 / eps_sep
    n_steps = int(round(t_end / dt_sep))
    h = t_end / n_steps
    ts = np.linspace(0.0, t_end, n_steps + 1)
    gs = 1.0 + 2.0 * (eps_sep * ts)
    phis = np.empty(n_steps + 1)
    ps = np.empty(n_steps + 1)
    phi, p = 0.0, math.sqrt(2.0 * 2.5)
    phis[0], ps[0] = phi, p
    for i in range(n_steps):
        p_half = p - 0.5 * h * gs[i] * math.sin(phi)
        phi = phi + h * p_half
        p = p_half - 0.5 * h * gs[i + 1] * math.sin(phi)
        phis[i + 1], ps[i + 1] = phi, p
    Es = 0.5 * ps * ps + gs * (1.0 - np.cos(phis))

    # サンプル点で瞬時の作用変数を計算
    idx = np.linspace(0, n_steps, 401, dtype=int)
    taus = eps_sep * ts[idx]
    Js = np.empty(len(idx))
    is_rot = np.empty(len(idx), dtype=bool)
    for k, j in enumerate(idx):
        Js[k], is_rot[k] = pendulum_action(Es[j], gs[j])

    # セパラトリクス通過時刻の検出（E - 2g が最初に負になる位置）
    cross_idx = np.where(Es < 2.0 * gs)[0]
    tau_cross = eps_sep * ts[cross_idx[0]] if len(cross_idx) > 0 else float("nan")
    J_before = Js[max(0, np.searchsorted(taus, tau_cross) - 25)]
    J_after = Js[min(len(Js) - 1, np.searchsorted(taus, tau_cross) + 25)]
    print(f"SEP: tau_cross={tau_cross:.4f}, g_cross={1+2*tau_cross:.4f}, "
          f"J_start={Js[0]:.4f}, J_before={J_before:.4f}, J_after={J_after:.4f}, "
          f"J_end={Js[-1]:.4f}, ratio_after_before={J_after/J_before:.4f}")

    fig, ax = plt.subplots(1, 2, figsize=(10.2, 3.8))
    ax[0].plot(taus, Js, color="tab:blue", lw=1.6, label="瞬時の作用 $J(t)$")
    ax[0].axvline(tau_cross, color="tab:red", ls="--", lw=1.0, label=f"通過 $\\tau_c\\approx{tau_cross:.2f}$")
    ax[0].set_xlabel("遅い時刻 $\\tau = \\varepsilon t$")
    ax[0].set_ylabel("作用変数 $J$")
    ax[0].set_title("セパラトリクス通過に伴う $J$ の跳び")
    ax[0].legend(frameon=False, loc="lower right")
    ax[0].grid(True, alpha=0.25)

    # 右パネル：相空間の軌道（phi を [-pi, pi] に折り返す）
    phi_wrap = ((phis + np.pi) % (2.0 * np.pi)) - np.pi
    # 折り返し点の縦線を避けるため、大きく跳ぶ箇所を NaN で切る
    jumps = np.abs(np.diff(phi_wrap)) > np.pi
    pw = phi_wrap.copy()
    pp = ps.copy()
    pw[np.where(jumps)[0]] = np.nan
    pp[np.where(jumps)[0]] = np.nan
    k_c = int(cross_idx[0])
    ax[1].plot(pw[:k_c], pp[:k_c], color="tab:blue", lw=0.7, alpha=0.85, label="捕獲前（回転）")
    ax[1].plot(pw[k_c:], pp[k_c:], color="tab:green", lw=0.7, alpha=0.6, label="捕獲後（振動）")
    # 進む向きの矢印（phi = 0 を通る点を、初めの回転で1つ、終わりの振動で上下1つずつ）
    zero = np.where((np.abs(phi_wrap[:-1]) < 0.5) & (phi_wrap[:-1] * phi_wrap[1:] <= 0.0))[0]
    zero = zero[(zero > 100) & (zero < len(ps) - 100)]
    for k in (zero[0], zero[-1], zero[-2]):
        j = k + 40
        ax[1].annotate("", xy=(phi_wrap[j], ps[j]), xytext=(phi_wrap[k - 40], ps[k - 40]),
                       arrowprops=dict(arrowstyle="-|>", color="black", lw=1.2, mutation_scale=14))
    pg = np.linspace(-np.pi, np.pi, 300)
    ax[1].plot(pg, 2.0 * np.sqrt(1.0) * np.cos(0.5 * pg), color="gray", ls="--", lw=1.0, label="初期セパラトリクス ($g=1$)")
    ax[1].plot(pg, -2.0 * np.sqrt(1.0) * np.cos(0.5 * pg), color="gray", ls="--", lw=1.0)
    ax[1].plot(pg, 2.0 * np.sqrt(3.0) * np.cos(0.5 * pg), color="tab:orange", ls=":", lw=1.2, label="終端セパラトリクス ($g=3$)")
    ax[1].plot(pg, -2.0 * np.sqrt(3.0) * np.cos(0.5 * pg), color="tab:orange", ls=":", lw=1.2)
    ax[1].set_xlim(-np.pi, np.pi)
    ax[1].set_ylim(-3.8, 3.8)
    ax[1].set_xticks([-np.pi, -np.pi/2, 0, np.pi/2, np.pi])
    ax[1].set_xticklabels(["$-\\pi$", "$-\\pi/2$", "$0$", "$\\pi/2$", "$\\pi$"])
    ax[1].set_xlabel("角 $\\varphi$（$[-\\pi,\\pi]$ に折り返し）")
    ax[1].set_ylabel("角運動量 $p$")
    ax[1].set_title("回転から振動への捕獲")
    ax[1].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7.5)
    ax[1].grid(True, alpha=0.25)

    fig.tight_layout()
    out = FIGS / "ch13_sep.pdf"
    fig.savefig(out)
    plt.close(fig)
    print("saved", out.name)


def main():
    print(f"C_theo = {C_THEO:.4f}")
    jmax_list = []
    jend_list = []
    traces = {}
    for eps in EPS_LIST:
        ts, ws, qs, ps, Js = integrate_verlet_osc(eps, DT)
        jmax = float(np.max(np.abs(Js - J0)))
        jend = float(abs(Js[-1] - J0))
        jmax_list.append(jmax)
        jend_list.append(jend)
        traces[eps] = (eps * ts, Js)
        print(f"eps={eps:.3f}: max|J-J0|={jmax:.6f}, |J(end)-J0|={jend:.6f}, max|J-J0|/eps={jmax/eps:.4f}")

    # (P1) 両対数の傾き
    log_e = np.log(np.array(EPS_LIST))
    log_j = np.log(np.array(jmax_list))
    slope, intercept = np.polyfit(log_e, log_j, 1)
    p1 = 0.85 <= slope <= 1.15
    print(f"(P1) slope(max|J-J0| vs eps) = {slope:.4f} -> {'PASS' if p1 else 'FAIL'}")

    # 参考: 終端値 |J(1/eps)-J0| の傾き
    slope_end, _ = np.polyfit(log_e, np.log(np.array(jend_list)), 1)
    print(f"(info) slope(|J(end)-J0| vs eps) = {slope_end:.4f}")

    # (P2) 明示定数による上界
    p2 = all(jm / e <= C_THEO for jm, e in zip(jmax_list, EPS_LIST))
    print(f"(P2) max_eps(max|J-J0|/eps) = {max(jm/e for jm, e in zip(jmax_list, EPS_LIST)):.4f} <= {C_THEO:.4f} -> {'PASS' if p2 else 'FAIL'}")

    # (P3) 負の対照（急な切り替え）
    J_jump = (P0 * P0) / (2.0 * M * 2.0) + 0.5 * M * 2.0 * (Q0 * Q0)
    jump_err = abs(J_jump - J0)
    ratio = jump_err / jmax_list[-1]
    p3 = ratio >= 10.0
    print(f"(P3) sudden jump J+={J_jump:.4f}, |J+-J0|={jump_err:.4f}, ratio to eps=0.01 = {ratio:.2f} -> {'PASS' if p3 else 'FAIL'}")

    # (P4) 積分法の比較（eps=0.04）
    _, _, _, _, J_v1 = integrate_verlet_osc(0.04, DT)
    _, _, _, _, J_rk = integrate_rk4_osc(0.04, DT)
    _, _, _, _, J_v2 = integrate_verlet_osc(0.04, DT / 2.0)
    diff_v1_rk = float(np.max(np.abs(J_v1 - J_rk)))
    diff_v2_rk = float(np.max(np.abs(J_v2[::2] - J_rk)))
    p4 = (diff_v1_rk <= 1e-4) and (diff_v2_rk < diff_v1_rk)
    print(f"(P4) max|Verlet(dt)-RK4|={diff_v1_rk:.2e}, max|Verlet(dt/2)-RK4|={diff_v2_rk:.2e} -> {'PASS' if p4 else 'FAIL'}")

    # 図1: ch13_num.pdf
    fig, ax = plt.subplots(1, 2, figsize=(10.2, 3.8))
    tau_8, J_8 = traces[0.08]
    tau_2, J_2 = traces[0.02]
    ax[0].plot(tau_8, J_8, color="tab:blue", lw=1.2, label="$\\varepsilon=0.08$")
    ax[0].plot(tau_2, J_2, color="tab:orange", lw=1.2, label="$\\varepsilon=0.02$")
    ax[0].axhline(J0, color="gray", ls="--", lw=0.8, label="初期値 $J(0)=1$")
    ax[0].plot([0.0, 1.0], [J_jump, J_jump], color="tab:red", ls=":", lw=1.6, label="急な切り替え（負の対照）")
    ax[0].set_xlabel("遅い時刻 $\\tau = \\varepsilon t$")
    ax[0].set_ylabel("作用変数 $J(t)$")
    ax[0].set_ylim(0.42, 1.12)
    ax[0].set_title("遅い変化と急な切り替えの比較")
    ax[0].legend(frameon=False, loc="center left", fontsize=8)
    ax[0].grid(True, alpha=0.25)

    eps_arr = np.array(EPS_LIST)
    jm_arr = np.array(jmax_list)
    je_arr = np.array(jend_list)
    ax[1].loglog(eps_arr, jm_arr, "o-", color="tab:blue", lw=1.4, label="$\\max_t |J(t)-J(0)|$")
    ax[1].loglog(eps_arr, je_arr, "s--", color="tab:green", lw=1.1, label="$|J(1/\\varepsilon)-J(0)|$")
    ref_y = math.exp(intercept) * eps_arr**slope
    ax[1].loglog(eps_arr, ref_y, ":", color="black", lw=1.1, label=f"回帰線（傾き {slope:.2f}）")
    ax[1].set_xlabel("$\\varepsilon$")
    ax[1].set_ylabel("ずれの大きさ")
    ax[1].set_title("両対数プロット（理論の傾き $1$）")
    ax[1].legend(frameon=True, facecolor="white", framealpha=0.9, edgecolor="none",
                 loc="upper left", fontsize=8)
    ax[1].grid(True, which="both", alpha=0.25)
    ax[1].set_xticks(EPS_LIST)
    ax[1].set_xticklabels([f"{e:g}" for e in EPS_LIST])
    ax[1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())

    fig.tight_layout()
    out = FIGS / "ch13_num.pdf"
    fig.savefig(out)
    plt.close(fig)
    print("saved", out.name)

    run_separatrix()

    all_ok = p1 and p2 and p3 and p4
    print("RESULT:", "PASS" if all_ok else "FAIL")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
