"""SV3 第6章の数値実験（人工データ）。

実行の前に固定したこと
  目的        : (1) 帰無仮説 H_0 (alpha_02 = alpha_12) の下で、誤った固定群分けのコックス・
                    ランドマーク・コックス・時間依存共変量コックスの3法の対数ハザード比を比べる。
                (2) 効果がある設定 (theta = 0.5) で、ランドマーク生存確率 S_1^{(s)}(t), S_0^{(s)}(t)
                    およびランドマーク・ハザード比の薄まり（本文の定理）を確かめる。
  理論値      :
    実験1 (H_0: a=0.5, lam=0.3, theta=1.0, C ~ Exp(0.1) ∧ 6, n=400, s=1.0):
      - landmark Cox (T>1, window t<=6): 0
      - time-dependent Cox (Z(t-)=1{R<t}): 0
      - naive fixed-group Cox (1{R<=T~}): 負の偏り（< 0）
      - 打ち切りなし (C=inf) の naive 対数率比: log(lam/(a+2*lam)) = log(3/11) (SV1 定理9.14)
    実験2 (theta=0.5: a=0.5, lam=0.3, alpha_12=0.15, C ~ Exp(0.1) ∧ 6, n=400, s=1.0):
      - S_1^{(1)}(2), S_0^{(1)}(2), S_1^{(1)}(3), S_0^{(1)}(3): 本文の閉じた式
      - landmark Cox (T>1, window t<=3): 母集団スコア方程式の解 beta*_LM (SV1 定理9.15)
        log(0.5) < beta*_LM < 0 となる（1 のほうへ薄まる）
      - time-dependent Cox: log(0.5)
  シード      : SEEDS = (20260601, 20260602, 20260603)（独立な3個）
  乱数の生成  : 各シードについて np.random.default_rng(seed) と SeedSequence(seed).spawn(R)
  反復数      : R = 200（1シードあたり）
  標準誤差    : MCSE = 反復の標本標準偏差 / sqrt(R)
  比べる数    : 1シードあたり等号検査 k = 9 個
                (Null: beta_LM, beta_TD, naive_noci_logRR;
                 Non-null: S1(2), S0(2), S1(3), S0(3), beta_LM_win, beta_TD_eff)
                ＋ 向き検査 1 個 (Null: naive_logHR < -3*MCSE)
  合格の基準  : 3シードすべてで、すべての等号検査が |平均 - 理論値| <= 3.0 * MCSE を満たし、
                かつ Null の naive_logHR が -3.0 * MCSE 未満（さらにボンフェローニ基準
                z_{0.005/(2*9)} ≈ 3.45 も併記して記録する）。
  失敗の条件  : いずれか1つでも上の基準を外れたら非0で終了し、結果を見た後にシードや基準を変えない。
  分解能      : MCSE <= 0.02*|理論値| は事前の合否基準に含めていなかった。事後の確認として、
                理論値が 0 でない項目の比を表示する（合否には使わない）。
  図だけ作る  : python sim_ch06.py --figs は保存済みの結果 JSON から図を作り直す（再実行しない）。
  依存        : numpy（新しいパッケージは入れない。図は matplotlib があれば ../figs/ に PDF 保存）。
"""
import json
import math
import pathlib
import sys

import numpy as np

trap = getattr(np, "trapezoid", None) or np.trapz
SEEDS = (20260601, 20260602, 20260603)
R = 200
N = 400
A_RATE = 0.5
LAM = 0.3
C_RATE = 0.1
TAU = 6.0
S_LM = 1.0
THETA_EFF = 0.5
OUT_DIR = pathlib.Path(__file__).resolve().parent
FIG_DIR = OUT_DIR.parent / "figs"


def S1_closed(h, lam, theta):
    return math.exp(-theta * lam * h)


def S0_closed(h, a, lam, theta):
    d = a + (1.0 - theta) * lam
    if abs(d) < 1e-12:
        return (1.0 + a * h) * math.exp(-theta * lam * h)
    return (a * math.exp(-theta * lam * h) + (1.0 - theta) * lam * math.exp(-(a + lam) * h)) / d


def hr_lm_closed(h, a, lam, theta):
    d = a + (1.0 - theta) * lam
    if abs(d) < 1e-12:
        p1 = (a * h) / (1.0 + a * h)
    else:
        p1 = a * (math.exp(-theta * lam * h) - math.exp(-(a + lam) * h)) / (
            a * math.exp(-theta * lam * h) + (1.0 - theta) * lam * math.exp(-(a + lam) * h)
        )
    return theta / (1.0 + (theta - 1.0) * p1)


def theory_lm_cox_limit(a, lam, theta, s, t_end, c_rate):
    """SV1 定理9.15 の母集団スコア方程式 h(beta)=0 の解（打ち切りは群と独立なので G は重みだけ）。"""
    grid = np.linspace(0.0, t_end - s, 8001)
    p_s1 = np.array([
        a * (math.exp(-theta * lam * u) - math.exp(-(a + lam) * u)) / (a + (1.0 - theta) * lam)
        if abs(a + (1.0 - theta) * lam) > 1e-12
        else a * u * math.exp(-theta * lam * u)
        for u in np.full_like(grid, s)
    ])[0]
    p_s0 = math.exp(-(a + lam) * s)
    q = p_s1 / (p_s1 + p_s0)

    s1_h = np.array([S1_closed(h, lam, theta) for h in grid])
    s0_h = np.array([S0_closed(h, a, lam, theta) for h in grid])
    lam1_h = np.full_like(grid, theta * lam)
    lam0_h = np.array([lam * (1.0 + (theta - 1.0) * (
        a * (math.exp(-theta * lam * h) - math.exp(-(a + lam) * h)) /
        (a * math.exp(-theta * lam * h) + (1.0 - theta) * lam * math.exp(-(a + lam) * h))
    )) for h in grid])
    g_h = np.exp(-c_rate * (s + grid))
    w1 = q * s1_h * g_h
    w0 = (1.0 - q) * s0_h * g_h
    nu = lam1_h * w1 + lam0_h * w0
    e_tr = lam1_h * w1 / nu

    def score(b):
        eb = math.exp(b)
        e_b = eb * w1 / (eb * w1 + w0)
        return float(trap((e_tr - e_b) * nu, grid))

    lo, hi = -2.0, 1.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if score(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def simulate_data(rng, n, a, lam, theta, c_rate, tau):
    """病気・死亡モデル（定数強度）の生成。連続時間なのでタイなし。"""
    u_r = rng.exponential(scale=1.0 / a, size=n)
    u_d0 = rng.exponential(scale=1.0 / lam, size=n)
    resp = u_r < u_d0
    t_death = np.where(resp, u_r + rng.exponential(scale=1.0 / (theta * lam), size=n), u_d0)
    r_time = np.where(resp, u_r, np.inf)
    if c_rate is None and tau is None:
        return r_time, t_death, np.ones(n, dtype=bool)
    c_raw = rng.exponential(scale=1.0 / c_rate, size=n)
    c = np.minimum(c_raw, tau)
    obs = np.minimum(t_death, c)
    ev = t_death <= c
    return r_time, obs, ev


def cox_binary_td(t_obs, ev, r_time, t_start=0.0):
    """2値時間依存共変量 Z_i(t-) = 1{R_i < t} のコックス部分尤度（連続時間・ニュートン法）。
    t_start > 0 のときは t_obs > t_start に限定（ランドマークにも共用できる）。
    """
    ev_idx = np.flatnonzero(ev & (t_obs > t_start))
    if ev_idx.size == 0:
        return np.nan
    ev_t = t_obs[ev_idx]
    ev_z = (r_time[ev_idx] < ev_t).astype(float)

    # 並べ替えてベクトル化された累積和でリスク集合人数 n1, n0 を求める
    # 全イベント時刻 t に対し:
    #   n_all(t) = #{i: t_obs[i] >= t}
    #   n1(t)    = #{i: t_obs[i] >= t かつ r_time[i] < t}
    # r_time < t となる人のうち t_obs >= t である人は
    #   #{i: t_obs[i] >= t} - #{i: t_obs[i] >= t かつ r_time[i] >= t}
    # ただし r_time >= t => t_obs >= t は成り立たないので、各人の区間 (start, stop] でカウント！
    #   z=0 区間: (0, min(r_time, t_obs)] -> 寄与は t <= min(r_time, t_obs)
    #   z=1 区間: (r_time, t_obs] (if r_time < t_obs) -> 寄与は r_time < t <= t_obs
    o_t = np.sort(t_obs)
    n_tot = len(t_obs) - np.searchsorted(o_t, ev_t, side="left")
    z0_end = np.sort(np.minimum(r_time, t_obs))
    n0 = len(t_obs) - np.searchsorted(z0_end, ev_t, side="left")
    n1 = n_tot - n0

    b = 0.0
    for _ in range(30):
        eb = math.exp(np.clip(b, -20.0, 20.0))
        p = (n1 * eb) / (n0 + n1 * eb)
        u = float(np.sum(ev_z - p))
        info = float(np.sum(p * (1.0 - p)))
        if info < 1e-12:
            return np.nan
        step = u / info
        b += step
        if abs(step) < 1e-10:
            break
    return float(b)


def cox_binary_fixed(t_obs, ev, z):
    """固定2値共変量 z in {0,1} のコックス部分尤度（連続時間・ベクトル化ニュートン法）。"""
    o = np.argsort(t_obs)
    t_s, e_s, z_s = t_obs[o], ev[o], z[o].astype(float)
    n1_all = np.cumsum(z_s[::-1])[::-1]
    n0_all = np.arange(len(t_s), 0, -1, dtype=float) - n1_all
    d_mask = e_s
    if not np.any(d_mask):
        return np.nan
    zd = z_s[d_mask]
    n1 = n1_all[d_mask]
    n0 = n0_all[d_mask]
    b = 0.0
    for _ in range(30):
        eb = math.exp(np.clip(b, -20.0, 20.0))
        p = (n1 * eb) / (n0 + n1 * eb)
        u = float(np.sum(zd - p))
        info = float(np.sum(p * (1.0 - p)))
        if info < 1e-12:
            return np.nan
        step = u / info
        b += step
        if abs(step) < 1e-10:
            break
    return float(b)


def km_at(t_obs, ev, t_target):
    """カプラン・マイヤー推定量の t_target での値（連続時間）。"""
    ev_t = np.sort(t_obs[ev & (t_obs <= t_target)])
    if ev_t.size == 0:
        return 1.0
    o_t = np.sort(t_obs)
    n_at = len(t_obs) - np.searchsorted(o_t, ev_t, side="left")
    return float(np.prod(1.0 - 1.0 / n_at))


def run_seed(seed, th_dict):
    ss = np.random.SeedSequence(seed)
    children = ss.spawn(R)
    keys = [
        "null_naive_hr", "null_lm_hr", "null_td_hr", "null_naive_noci_rr",
        "eff_s1_t2", "eff_s0_t2", "eff_s1_t3", "eff_s0_t3",
        "eff_lm_hr_win", "eff_td_hr",
    ]
    buf = {k: np.empty(R) for k in keys}
    for r in range(R):
        rng = np.random.default_rng(children[r])
        # --- 実験1: H_0 (theta=1.0) ---
        r_t, obs, ev = simulate_data(rng, N, A_RATE, LAM, 1.0, C_RATE, TAU)
        z_naive = (r_t <= obs).astype(float)
        buf["null_naive_hr"][r] = cox_binary_fixed(obs, ev, z_naive)
        lm_m = obs > S_LM
        z_lm = (r_t[lm_m] <= S_LM).astype(float)
        buf["null_lm_hr"][r] = cox_binary_fixed(obs[lm_m] - S_LM, ev[lm_m], z_lm)
        buf["null_td_hr"][r] = cox_binary_td(obs, ev, r_t)
        # 打ち切りなしの SV1 定理9.14 の対数率比
        r_nc, t_nc, _ = simulate_data(rng, N, A_RATE, LAM, 1.0, None, None)
        resp_nc = r_nc < t_nc
        rate_r = np.sum(resp_nc) / np.sum(t_nc[resp_nc])
        rate_nr = np.sum(~resp_nc) / np.sum(t_nc[~resp_nc])
        buf["null_naive_noci_rr"][r] = math.log(rate_r / rate_nr)

        # --- 実験2: theta=0.5 ---
        r_e, obs_e, ev_e = simulate_data(rng, N, A_RATE, LAM, THETA_EFF, C_RATE, TAU)
        lm_e = obs_e > S_LM
        o_e, e_e, z_e = obs_e[lm_e] - S_LM, ev_e[lm_e], (r_e[lm_e] <= S_LM)
        buf["eff_s1_t2"][r] = km_at(o_e[z_e], e_e[z_e], 1.0)
        buf["eff_s0_t2"][r] = km_at(o_e[~z_e], e_e[~z_e], 1.0)
        buf["eff_s1_t3"][r] = km_at(o_e[z_e], e_e[z_e], 2.0)
        buf["eff_s0_t3"][r] = km_at(o_e[~z_e], e_e[~z_e], 2.0)
        # 窓 t <= 3.0 (h <= 2.0) のランドマーク・コックス
        obs_w = np.minimum(o_e, 2.0)
        ev_w = e_e & (o_e <= 2.0)
        buf["eff_lm_hr_win"][r] = cox_binary_fixed(obs_w, ev_w, z_e.astype(float))
        buf["eff_td_hr"][r] = cox_binary_td(obs_e, ev_e, r_e)

    stats = {}
    ok = True
    for k in keys:
        vals = buf[k]
        mean = float(np.mean(vals))
        mcse = float(np.std(vals, ddof=1) / math.sqrt(R))
        if k == "null_naive_hr":
            passed = mean < -3.0 * mcse
            stats[k] = {"mean": mean, "mcse": mcse, "theory": None, "z": mean / mcse, "pass": bool(passed)}
        else:
            th = th_dict[k]
            z = (mean - th) / mcse
            passed = abs(z) <= 3.0
            stats[k] = {"mean": mean, "mcse": mcse, "theory": th, "z": z, "pass": bool(passed)}
        if not stats[k]["pass"]:
            ok = False
    return stats, ok


def make_figs(results, th_dict):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"matplotlib unavailable ({exc}); skipping figure PDFs")
        return
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = ["Yu Gothic", "MS Gothic", "DejaVu Sans"]
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["axes.unicode_minus"] = False

    # Fig 1: 8-patient naive KM vs landmark s=3 KM
    data8 = [
        (1, None, 2, 1), (2, None, 4, 1), (3, None, 5, 0), (4, None, 7, 1),
        (5, 1, 6, 1), (6, 2, 8, 1), (7, 5, 10, 1), (8, 2, 11, 0),
    ]

    def step_xy(rows, t0=0.0, tmax=11.0):
        ts = sorted({t for t, d in rows if d == 1})
        xs, ys = [t0], [1.0]
        s = 1.0
        for u in ts:
            n = sum(1 for t, _ in rows if t >= u)
            d = sum(1 for t, ev in rows if t == u and ev == 1)
            xs.extend([u, u])
            ys.extend([s, s * (n - d) / n])
            s *= (n - d) / n
        xs.append(max(t for t, _ in rows))
        ys.append(s)
        return xs, ys

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.9), sharey=True)
    ax = axes[0]
    xr, yr = step_xy([(t, d) for _, R_, t, d in data8 if R_ is not None], 0.0)
    xn, yn = step_xy([(t, d) for _, R_, t, d in data8 if R_ is None], 0.0)
    ax.plot(xr, yr, color="#A12A2A", lw=1.9, label="奏効群（$R<\\infty$、4人）")
    ax.plot(xn, yn, color="#1F4E79", lw=1.9, ls="--", label="非奏効群（$R=\\infty$、4人）")
    ax.set_title("$t=0$ から群分け（誤り）", fontsize=9.5)
    ax.set_xlabel("時間（月）", fontsize=9)
    ax.set_ylabel("生存確率の推定値", fontsize=9)
    ax.set_xlim(0, 11.5); ax.set_ylim(-0.03, 1.05); ax.grid(alpha=0.25)
    ax.legend(fontsize=7.3, loc="lower left")

    ax = axes[1]
    xr, yr = step_xy([(t, d) for _, R_, t, d in data8 if t > 3 and R_ is not None and R_ <= 3], 3.0)
    xn, yn = step_xy([(t, d) for _, R_, t, d in data8 if t > 3 and not (R_ is not None and R_ <= 3)], 3.0)
    ax.plot(xr, yr, color="#A12A2A", lw=1.9, label="$Z(3)=1$（3人）")
    ax.plot(xn, yn, color="#1F4E79", lw=1.9, ls="--", label="$Z(3)=0$（4人）")
    ax.axvline(3.0, color="gray", lw=0.8, ls=":")
    ax.set_title("ランドマーク $s=3$ か月", fontsize=9.5)
    ax.set_xlabel("時間（月）", fontsize=9)
    ax.set_xlim(0, 11.5); ax.grid(alpha=0.25)
    ax.legend(fontsize=7.3, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "ch06_naive.pdf")
    plt.close(fig)

    # Fig 2: Dilution curve HR_LM(s+h | s) vs h for theta=0.5, 2.0, 3.0
    hs = np.linspace(0.0, 6.0, 301)
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    ax.plot(hs, [hr_lm_closed(h, 0.5, 0.3, 0.5) for h in hs], color="#1F4E79", lw=1.9,
            label=r"$\theta=0.5,\ a=0.5,\ \lambda=0.3$ （極限 $1$）")
    ax.axhline(0.5, color="#1F4E79", lw=0.8, ls=":")
    ax.plot(hs, [hr_lm_closed(h, 0.5, 0.3, 2.0) for h in hs], color="#2E6B30", lw=1.9, ls="--",
            label=r"$\theta=2.0,\ a=0.5,\ \lambda=0.3$ （極限 $1$）")
    ax.axhline(2.0, color="#2E6B30", lw=0.8, ls=":")
    ax.plot(hs, [hr_lm_closed(h, 0.2, 0.3, 3.0) for h in hs], color="#A12A2A", lw=1.9, ls="-.",
            label=r"$\theta=3.0,\ a=0.2,\ \lambda=0.3$ （極限 $1.8$）")
    ax.axhline(3.0, color="#A12A2A", lw=0.8, ls=":")
    ax.axhline(1.0, color="black", lw=0.8, alpha=0.6)
    ax.set_xlabel("ランドマークからの時間 $h=t-s$", fontsize=9)
    ax.set_ylabel(r"ランドマークのハザード比 $\mathrm{HR}_{\mathrm{LM}}(s+h\mid s)$", fontsize=9)
    ax.set_xlim(0, 6.0); ax.set_ylim(0.35, 3.18); ax.grid(alpha=0.25)
    ax.legend(fontsize=7.2, loc="center right", bbox_to_anchor=(1.0, 0.76))
    fig.tight_layout()
    fig.savefig(FIG_DIR / "ch06_dilution.pdf")
    plt.close(fig)

    # Fig 3: Simulation log-HR across 3 seeds
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.8))
    labels_null = ["誤った\n固定群分け", "ランドマーク\n(s=1)", "時間依存\nコックス"]
    keys_null = ["null_naive_hr", "null_lm_hr", "null_td_hr"]
    labels_eff = ["ランドマーク\n(s=1, w=2)", "時間依存\nコックス"]
    keys_eff = ["eff_lm_hr_win", "eff_td_hr"]
    colors = ["#1F4E79", "#2E6B30", "#A12A2A"]
    offsets = [-0.16, 0.0, 0.16]

    ax = axes[0]
    for si, (seed, st) in enumerate(results.items()):
        for xi, k in enumerate(keys_null):
            ax.errorbar(xi + offsets[si], st[k]["mean"], yerr=3 * st[k]["mcse"],
                        fmt="o", color=colors[si], capsize=3, ms=4,
                        label=f"シード {seed}" if xi == 0 else None)
    ax.axhline(0.0, color="black", lw=0.9, ls="--", label="真の値 $\\beta=0$")
    ax.set_xticks(range(len(labels_null))); ax.set_xticklabels(labels_null, fontsize=8.5)
    ax.set_ylabel("対数ハザード比（平均 $\\pm$ 3 MCSE）", fontsize=8.5)
    ax.set_title("帰無仮説（$\\theta=1$）", fontsize=9.5)
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=6.8, loc="lower right")

    ax = axes[1]
    for si, (seed, st) in enumerate(results.items()):
        for xi, k in enumerate(keys_eff):
            ax.errorbar(xi + offsets[si], st[k]["mean"], yerr=3 * st[k]["mcse"],
                        fmt="o", color=colors[si], capsize=3, ms=4)
    ax.axhline(math.log(THETA_EFF), color="black", lw=0.9, ls="--", label=r"真の値 $\log 0.5$")
    ax.axhline(th_dict["eff_lm_hr_win"], color="#B35C00", lw=1.0, ls=":", label=r"極限 $\beta^*_{\mathrm{LM}}$")
    ax.set_xticks(range(len(labels_eff))); ax.set_xticklabels(labels_eff, fontsize=8.5)
    ax.set_ylabel("対数ハザード比（平均 $\\pm$ 3 MCSE）", fontsize=8.5)
    ax.set_title("効果あり（$\\theta=0.5$）", fontsize=9.5)
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=7.2, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "ch06_sim.pdf")
    plt.close(fig)
    print(f"saved PDFs to {FIG_DIR}")


def print_resolution(results):
    for seed, st in results.items():
        for k, v in st.items():
            if v["theory"]:
                ratio = v["mcse"] / abs(v["theory"])
                if ratio > 0.02:
                    print(f"resolution (post hoc) seed {seed} {k}: MCSE/|theory| = {ratio:.3f} > 0.02")


def figs_only():
    d = json.loads((OUT_DIR / "sim_ch06_results.json").read_text(encoding="utf-8"))
    print_resolution(d["results"])
    make_figs(d["results"], d["theory"])


def main():
    print(f"Python {sys.version.split()[0]}, NumPy {np.__version__}")
    th = {
        "null_lm_hr": 0.0,
        "null_td_hr": 0.0,
        "null_naive_noci_rr": math.log(LAM / (A_RATE + 2.0 * LAM)),
        "eff_s1_t2": S1_closed(1.0, LAM, THETA_EFF),
        "eff_s0_t2": S0_closed(1.0, A_RATE, LAM, THETA_EFF),
        "eff_s1_t3": S1_closed(2.0, LAM, THETA_EFF),
        "eff_s0_t3": S0_closed(2.0, A_RATE, LAM, THETA_EFF),
        "eff_lm_hr_win": theory_lm_cox_limit(A_RATE, LAM, THETA_EFF, S_LM, 3.0, C_RATE),
        "eff_td_hr": math.log(THETA_EFF),
    }
    print("Theory:", {k: round(v, 5) for k, v in th.items()})
    results = {}
    all_ok = True
    for seed in SEEDS:
        st, ok = run_seed(seed, th)
        results[str(seed)] = st
        all_ok = all_ok and ok
        print(f"=== Seed {seed} ({'PASS' if ok else 'FAIL'}) ===")
        for k, v in st.items():
            th_s = "None" if v["theory"] is None else f"{v['theory']:+.4f}"
            print(f"  {k:18s}: mean={v['mean']:+.4f} mcse={v['mcse']:.4f} theory={th_s:>8s} z={v['z']:+.2f} {'OK' if v['pass'] else 'NG'}")

    out_json = OUT_DIR / "sim_ch06_results.json"
    out_json.write_text(json.dumps({"seeds": SEEDS, "R": R, "N": N, "theory": th, "results": results, "all_pass": all_ok},
                                   indent=2, ensure_ascii=False), encoding="utf-8")
    print_resolution(results)
    make_figs(results, th)
    if not all_ok:
        raise SystemExit("sim_ch06.py FAILED pre-specified criteria")
    print("sim_ch06.py: ALL 3 SEEDS PASSED")


if __name__ == "__main__":
    if "--figs" in sys.argv:
        figs_only()
    else:
        main()
