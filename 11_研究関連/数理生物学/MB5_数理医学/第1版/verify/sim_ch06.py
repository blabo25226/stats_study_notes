"""第6章「薬物動態・薬力学」の数値実験と図の生成。

目的:
  (i)  経口1区画モデルの人工データに、2つの解 (ka,ke,W) と (ke,ka,W*ke/ka) の側から
       最小二乗法を行い、残差平方和が一致することを確かめる（W=V/F）。
       負の対照として、静注のデータを同時に使うと2つの側がはっきり違うことを見る。
  (ii) 飽和する消失の反復投与で、d<Vm*tau なら投与直前の濃度が収束し、d>=Vm*tau なら
       増え続けることを、陰な解と数値積分の2通りで確かめる。
  (iii) 定常状態の1間隔の平均濃度が、線形モデルでは AUC(1回投与)/tau に一致し、
       飽和する消失では一致しないことを確かめる。

実行前の事前固定基準（結果を見た後に変更しない）:
  共通の値はすべて説明用の値で、実データではない。
  実験(i): D=100, (ka,ke,W)=(1.0,0.2,10)。経口の観測時刻 13 点、静注の観測時刻 8 点、
    加法的な正規誤差 sd=0.1。SeedSequence(20270601).spawn(20) の独立な20本の流れ。
    当てはめは scipy.optimize.least_squares（ftol=xtol=gtol=1e-12）。母数は対数で持ち、
    A側は ka>ke、B側は ka<ke に制限する。出発点は各側の解に exp(N(0,0.3^2)) を掛けた点。
    C1a: 経口だけ: 全シードで |RSS_A-RSS_B|/RSS_A <= 1e-6。
    C1b: 全シードで、B側の推定値が、A側の推定値の入れ替え (ke,ka,W*ke/ka) と
         成分ごとの相対差 1e-4 以下。
    C1c: 負の対照（経口と静注を同時に当てはめる。母数 ka,ke,V,F）: 全シードで
         RSS_B/RSS_A >= 2（「はっきり違う」の基準）。
    C1d: 許容誤差を 1e-8 に緩めても、経口だけのA側のRSSの相対変化が 1e-6 以下。
  実験(ii): Vm=2, Km=5, tau=6（Vm*tau=12）、d = 6, 10, 11.5, 12, 13, 18、4000 間隔、x_0=0。
    方法1: 陰な解 G(x_{n+1})=G(x_n+d)-Vm*tau（G(c)=Km*log c+c）をニュートン法で解く。
    方法2: 4次ルンゲ・クッタ法、刻み h=0.05（半刻み h=0.025 も行う）。
    C2a: 2つの方法の x_n の相対差が、全ての n と d で 1e-8 以下（半刻みも同じ）。
    C2b: d<12 で |x_4000-x*|/x* <= 1e-6（x*=d/(exp((Vm*tau-d)/Km)-1)）。
    C2c: d>=12 で x_n が狭義増加し、x_4000-x_2000 > 0.2*x_2000。
  実験(iii):
    C3a: 線形の3モデル（静注1区画、経口1区画、静注2区画）で、tau=8、60回の投与を
         RK4（h=0.01）で積分した最後の1間隔の平均濃度と AUC/tau の相対差が 1e-6 以下。
    C3b: 飽和する消失で d=6, 10, 11.5 のとき、定常の平均濃度は AUC/tau と相対差 5% 以上
         食い違う（「合わない」の基準）。かつ式 d(Km+x*+d/2)/(Vm*tau) と相対差 1e-6 以下。
  失敗条件: 上のいずれかが偽なら、不合格として結果の JSON に残し、非0で終了する。

使い方:
    PYTHONIOENCODING=utf-8 python sim_ch06.py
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
from scipy.integrate import quad
from scipy.optimize import least_squares

plt.rcParams["axes.unicode_minus"] = False
for fname in ("Yu Gothic", "Meiryo", "MS Gothic", "Hiragino Sans", "Noto Sans CJK JP", "IPAexGothic"):
    if any(f.name == fname for f in matplotlib.font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = fname
        break

HERE = pathlib.Path(__file__).resolve().parent
FIGS = HERE.parent / "figs"
FIGS.mkdir(exist_ok=True)
T0 = time.time()
RES = {"numpy": np.__version__, "scipy": scipy.__version__, "python": sys.version.split()[0]}
PASS = {}

D = 100.0
TRUE = np.array([1.0, 0.2, 10.0])  # ka, ke, W=V/F


def c_oral(t, ka, ke, W):
    return D * ka / (W * (ka - ke)) * (np.exp(-ke * t) - np.exp(-ka * t))


def flip(p):
    ka, ke, W = p
    return np.array([ke, ka, W * ke / ka])


# ---------------------------------------------------------------- 実験(i)
T_ORAL = np.array([0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 10, 12, 16, 24], float)
T_IV = np.array([0.5, 1, 2, 4, 6, 8, 12, 16], float)
SIG = 0.1


def unpack(u, side):
    """u[0], u[1] は小さい方の速度定数と差の対数。side=A は ka>ke。"""
    small, diff = np.exp(u[0]), np.exp(u[1])
    big = small + diff
    return (big, small) if side == "A" else (small, big)


def pack(ka, ke, side):
    small = ke if side == "A" else ka
    return [np.log(small), np.log(abs(ka - ke))]


def fit(y_oral, y_iv, side, start, tol=1e-12):
    """start=(ka,ke,W,F)。y_iv が None なら経口だけ（W=V/F を推定）。"""
    ka0, ke0, W0, F0 = start
    if y_iv is None:
        x0 = pack(ka0, ke0, side) + [np.log(W0)]

        def res(u):
            ka, ke = unpack(u, side)
            return c_oral(T_ORAL, ka, ke, np.exp(u[2])) - y_oral
    else:
        x0 = pack(ka0, ke0, side) + [np.log(W0 * F0), np.log(F0)]

        def res(u):
            ka, ke = unpack(u, side)
            V, F = np.exp(u[2]), np.exp(u[3])
            return np.concatenate([c_oral(T_ORAL, ka, ke, V / F) - y_oral,
                                   D / V * np.exp(-ke * T_IV) - y_iv])
    sol = least_squares(res, x0, ftol=tol, xtol=tol, gtol=tol, max_nfev=4000)
    ka, ke = unpack(sol.x, side)
    rest = np.exp(sol.x[2:])
    return np.array([ka, ke, *rest]), float(np.sum(sol.fun ** 2))


def exp_i():
    rss_rel, par_rel, ratio, tol_rel, ests = [], [], [], [], []
    for ss in np.random.SeedSequence(20270601).spawn(20):
        rng = np.random.default_rng(ss)
        y_oral = c_oral(T_ORAL, *TRUE) + rng.normal(0, SIG, T_ORAL.size)
        y_iv = D / 10.0 * np.exp(-0.2 * T_IV) + rng.normal(0, SIG, T_IV.size)
        stA = np.r_[TRUE, 1.0] * np.exp(rng.normal(0, 0.3, 4))
        stB = np.r_[flip(TRUE), 1.0] * np.exp(rng.normal(0, 0.3, 4))
        if stA[0] <= stA[1]:
            stA[0] = 1.5 * stA[1]
        if stB[0] >= stB[1]:
            stB[0] = stB[1] / 1.5
        pA, rA = fit(y_oral, None, "A", stA)
        pB, rB = fit(y_oral, None, "B", stB)
        rss_rel.append(abs(rA - rB) / rA)
        par_rel.append(float(np.max(np.abs(pB - flip(pA)) / flip(pA))))
        _, jA = fit(y_oral, y_iv, "A", stA)
        _, jB = fit(y_oral, y_iv, "B", stB)
        ratio.append(jB / jA)
        _, rA8 = fit(y_oral, None, "A", stA, tol=1e-8)
        tol_rel.append(abs(rA8 - rA) / rA)
        ests.append(pA)
    ests = np.array(ests)
    RES["i"] = {
        "max_rss_rel": max(rss_rel), "max_par_rel": max(par_rel),
        "min_joint_ratio": min(ratio), "median_joint_ratio": float(np.median(ratio)),
        "max_tol_rel": max(tol_rel),
        "mean_A": ests.mean(0).tolist(), "se_A": (ests.std(0, ddof=1) / np.sqrt(len(ests))).tolist(),
        "sd_A": ests.std(0, ddof=1).tolist(),
    }
    PASS.update(C1a=max(rss_rel) <= 1e-6, C1b=max(par_rel) <= 1e-4,
                C1c=min(ratio) >= 2, C1d=max(tol_rel) <= 1e-6)


# ---------------------------------------------------------------- 実験(ii)
VM, KM, TAU = 2.0, 5.0, 6.0
DS = np.array([6, 10, 11.5, 12, 13, 18], float)
N = 4000


def G(c):
    return KM * np.log(c) + c


def step_implicit(y):
    """G(z)=G(y)-Vm*tau を u=log z のニュートン法で解く。"""
    rhs = G(y) - VM * TAU
    u = np.log(y)
    for _ in range(60):
        du = (KM * u + np.exp(u) - rhs) / (KM + np.exp(u))
        u = u - du
        if np.max(np.abs(du)) < 1e-15:
            break
    return np.exp(u)


def step_rk4(y, h):
    f = lambda c: -VM * c / (KM + c)
    for _ in range(int(round(TAU / h))):
        k1 = f(y)
        k2 = f(y + h / 2 * k1)
        k3 = f(y + h / 2 * k2)
        k4 = f(y + h * k3)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return y


def iterate(step):
    x = np.zeros(DS.size)
    hist = [x]
    for _ in range(N):
        x = step(x + DS)
        hist.append(x)
    return np.array(hist)


def exp_ii():
    h1 = iterate(step_implicit)
    h2 = iterate(lambda y: step_rk4(y, 0.05))
    # 半刻みは時間がかかるので、同じ初期値 x_n+d から1間隔だけ進めて全 n で照合する
    half = step_rk4((h1[:-1] + DS).ravel(), 0.025).reshape(N, DS.size)
    rel = float(np.max(np.abs(h2[1:] - h1[1:]) / h1[1:]))
    rel_half = float(np.max(np.abs(half - h1[1:]) / h1[1:]))
    out = {"max_rel_rk4": rel, "max_rel_half_one_step": rel_half, "cases": []}
    ok_b, ok_c = True, True
    for j, d in enumerate(DS):
        x = h1[:, j]
        case = {"d": float(d), "x100": float(x[100]), "x2000": float(x[2000]), "x4000": float(x[N])}
        if d < VM * TAU:
            xs = d / np.expm1((VM * TAU - d) / KM)
            case["xstar"] = float(xs)
            case["rel_limit"] = float(abs(x[N] - xs) / xs)
            case["n99"] = int(np.argmax(x >= 0.99 * xs))
            ok_b &= case["rel_limit"] <= 1e-6
        else:
            ok_c &= bool(np.all(np.diff(x) > 0) and x[N] - x[2000] > 0.2 * x[2000])
        out["cases"].append(case)
    RES["ii"] = out
    PASS.update(C2a=max(rel, rel_half) <= 1e-8, C2b=bool(ok_b), C2c=bool(ok_c))


# ---------------------------------------------------------------- 実験(iii)
def avg_last(M, jump, tau=8.0, n=60, h=0.01, obs=0):
    """x'=Mx を n 回の瞬間投与で RK4 積分し、最後の間隔の平均（成分 obs）を返す。"""
    m = int(round(tau / h))
    A = h * np.array(M, float)
    step = np.eye(len(A)) + A + A @ A / 2 + A @ A @ A / 6 + A @ A @ A @ A / 24  # 線形系の RK4 1歩
    x = np.zeros(len(A))
    for _ in range(n - 1):
        x = np.linalg.matrix_power(step, m) @ (x + jump)
    x = x + jump
    vals = [x[obs]]
    for _ in range(m):
        x = step @ x
        vals.append(x[obs])
    v = np.array(vals)
    return h / 3 * (v[0] + v[-1] + 4 * v[1:-1:2].sum() + 2 * v[2:-1:2].sum()) / tau


def exp_iii():
    tau, V, ke, ka = 8.0, 10.0, 0.2, 1.0
    lin = {
        "iv1": (avg_last([[-ke]], np.array([D / V])), D / (V * ke) / tau),
        # 状態は（吸収部位の量/V, 中心の濃度）
        "oral1": (avg_last([[-ka, 0], [ka, -ke]], np.array([D / V, 0.0]), obs=1), D / (V * ke) / tau),
        "iv2": (avg_last([[-1.6, 0.5], [1.2, -0.5]], np.array([D / 10.0, 0.0])), D / (10.0 * 0.4) / tau),
    }
    rel = {k: float(abs(a - b) / b) for k, (a, b) in lin.items()}
    sat, ok = [], True
    for d in (6.0, 10.0, 11.5):
        xs = d / np.expm1((VM * TAU - d) / KM)
        def conc(s, y0):
            rhs = G(y0) - VM * s
            u = np.log(y0)
            for _ in range(60):
                du = (KM * u + np.exp(u) - rhs) / (KM + np.exp(u))
                u -= du
                if abs(du) < 1e-15:
                    break
            return np.exp(u)
        ss = quad(conc, 0, TAU, args=(xs + d,), epsabs=1e-12, epsrel=1e-12)[0] / TAU
        single = (KM * d + d * d / 2) / VM / TAU
        formula = d * (KM + xs + d / 2) / (VM * TAU)
        sat.append({"d": d, "ss_avg": float(ss), "single_auc_over_tau": float(single),
                    "ratio": float(ss / single), "rel_formula": float(abs(ss - formula) / formula)})
        ok &= abs(ss / single - 1) >= 0.05 and abs(ss - formula) / formula <= 1e-6
    RES["iii"] = {"linear_rel": rel, "saturable": sat}
    PASS.update(C3a=max(rel.values()) <= 1e-6, C3b=bool(ok))


# ---------------------------------------------------------------- 図
def figures():
    t = np.linspace(0, 24, 1201)
    # 図1: 吸収の速い場合と遅い場合
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.0))
    for ax, logy in zip(axes, (False, True)):
        for ka, col, ls, lab in ((2.0, "#1F4E79", "-", r"吸収が速い ($k_a=2$)"),
                                 (0.3, "#A12A2A", "--", r"吸収が遅い ($k_a=0.3$)")):
            ax.plot(t[1:], c_oral(t[1:], ka, 0.2, 10.0), color=col, ls=ls, lw=1.8, label=lab)
        ax.set_xlabel("時間 $t$（時間）")
        ax.grid(True, which="both", alpha=0.25)
        if logy:
            ax.set_yscale("log")
            ax.set_ylim(0.05, 20)
            ax.set_title("(b) 対数目盛")
        else:
            ax.set_ylim(0, 10)
            ax.set_ylabel("濃度 $C$（mg/L）")
            ax.set_title("(a) 普通の目盛")
        ax.legend(fontsize=8.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGS / "fig_ch06_opening.pdf")
    plt.close(fig)

    # 図2: 入れ替えの2組
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.0))
    axes[0].plot(t, c_oral(t, 1.0, 0.2, 10.0), color="#1F4E79", lw=3.0, label="組1")
    axes[0].plot(t, c_oral(t, 0.2, 1.0, 2.0), color="#F28E2B", lw=1.4, ls="--", label="組2")
    axes[0].set_title("(a) 血液中の濃度 $C(t)$（重なる）")
    axes[0].set_ylabel("mg/L")
    axes[0].set_ylim(0, 7.5)
    axes[1].plot(t, D * np.exp(-1.0 * t), color="#1F4E79", lw=1.8, label="組1 ($k_a=1$)")
    axes[1].plot(t, D * np.exp(-0.2 * t), color="#F28E2B", lw=1.8, ls="--", label="組2 ($k_a=0.2$)")
    axes[1].set_title("(b) 吸収前に残っている量 $A_g(t)$")
    axes[1].set_ylabel("mg")
    for ax in axes:
        ax.set_xlabel("時間 $t$（時間）")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGS / "fig_ch06_flip.pdf")
    plt.close(fig)

    # 図3: 反復投与（線形と飽和）
    n = 16
    tt = np.linspace(0, TAU, 121)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.0))
    x = 0.0
    for i in range(n):
        seg = (x + 6.0) * np.exp(-0.2 * tt)
        axes[0].plot(i * TAU + tt, seg, color="#1F4E79", lw=1.3,
                     label="$d=6$" if i == 0 else None)
        x = seg[-1]
    x13 = 0.0
    for i in range(n):
        seg = (x13 + 13.0) * np.exp(-0.2 * tt)
        axes[0].plot(i * TAU + tt, seg, color="#A12A2A", lw=1.0, ls="--",
                     label="$d=13$" if i == 0 else None)
        x13 = seg[-1]
    for d, col, ls, lw in ((6.0, "#1F4E79", "-", 1.3), (13.0, "#A12A2A", "--", 1.0)):
        x = 0.0
        for i in range(n):
            seg = [x + d]
            y = x + d
            for _ in range(len(tt) - 1):
                y = step_rk4_short(y, TAU / (len(tt) - 1))
                seg.append(y)
            axes[1].plot(i * TAU + tt, seg, color=col, lw=lw, ls=ls, label=f"$d={d:g}$" if i == 0 else None)
            x = y
    axes[0].set_title(r"(a) 線形な消失（$k_e=0.2$）")
    axes[1].set_title(r"(b) 飽和する消失（$V_m\tau=12$）")
    axes[0].set_ylim(0, 27)
    axes[1].set_ylim(0, 85)
    axes[0].set_ylabel("濃度（mg/L）")
    for ax in axes:
        ax.set_xlabel("時間（時間）")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8.5, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_ch06_repeat.pdf")
    plt.close(fig)

    # 図4: 効果の履歴の輪
    ka, ke, k0, EC = 1.0, 0.2, 0.3, 3.0
    t = np.linspace(0, 30, 3001)
    C = c_oral(t, ka, ke, 10.0)
    # 効果区画の閉じた解（指数関数の和）
    K = D * ka / (10.0 * (ka - ke))
    Ce = K * k0 * ((np.exp(-ke * t) - np.exp(-k0 * t)) / (k0 - ke)
                   - (np.exp(-ka * t) - np.exp(-k0 * t)) / (k0 - ka))
    E = 100 * Ce / (EC + Ce)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.0))
    axes[0].plot(t, C, color="#1F4E79", lw=1.8, label="血液中 $C$")
    axes[0].plot(t, Ce, color="#A12A2A", lw=1.8, ls="--", label="効果区画 $C_e$")
    axes[0].set_xlabel("時間 $t$（時間）")
    axes[0].set_ylabel("mg/L")
    axes[0].set_title("(a) 濃度の時間変化")
    axes[0].legend(fontsize=8.5, loc="upper right")
    axes[1].plot(C, E, color="#2E6B30", lw=1.8)
    for ti in (0.6, 2.0, 6.0, 12.0):
        i = int(ti * 100)
        axes[1].annotate("", xy=(C[i + 25], E[i + 25]), xytext=(C[i], E[i]),
                         arrowprops=dict(arrowstyle="-|>", color="#2E6B30", lw=1.2))
        axes[1].annotate(f"$t={ti:g}$", (C[i], E[i]), fontsize=8, textcoords="offset points", xytext=(5, -9))
    axes[1].axvline(3.0, color="#555555", ls=":", lw=1.0)
    axes[1].set_xlabel("血液中の濃度 $C$（mg/L）")
    axes[1].set_ylabel("効果 $E$")
    axes[1].set_xlim(0, 7)
    axes[1].set_ylim(0, 75)
    axes[1].set_title("(b) 濃度と効果（矢印は時間の向き）")
    for ax in axes:
        ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_ch06_hyst.pdf")
    plt.close(fig)


def step_rk4_short(y, h):
    f = lambda c: -VM * c / (KM + c)
    k1 = f(y)
    k2 = f(y + h / 2 * k1)
    k3 = f(y + h / 2 * k2)
    k4 = f(y + h * k3)
    return y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


if __name__ == "__main__":
    exp_i()
    exp_ii()
    exp_iii()
    figures()
    RES["pass"] = {k: bool(v) for k, v in PASS.items()}
    RES["seconds"] = round(time.time() - T0, 1)
    (HERE / "sim_ch06_results.json").write_text(
        json.dumps(RES, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(RES, ensure_ascii=False))
    sys.exit(0 if all(PASS.values()) else 1)
