"""MB2 第2章「出生死滅過程」の数値実験と図の生成。

合否の基準（実行前に固定。結果を見て変更しない）
  シード: np.random.SeedSequence(20261231).spawn(3) の3本。基準は3本それぞれに別々に当てる。
  比べる量（シードごとに 9 項目、3シード合計 K=27 項目）:
    (a) 線形出生死滅 (lam=1.0, mu=0.6, m=1) の絶滅確率。上限 M=30 で停止（生き残りと数える。
        打ち切り誤差の上界は (mu/lam)^30 = 2.21e-7）。R=40000 本。
    (b) 同じモデルで m=2 の絶滅確率（設計書の検証値 0.36）。上限 M=30。R=40000 本。
    (c) 超臨界 (lam=1.0, mu=0.6, m=1, t=2) の p_0(2)。R=40000 本。
    (d) 臨界 (lam=1.0, mu=1.0, m=1, t=2) の p_0(2)=2/3。R=40000 本。
    (e) 亜臨界 (lam=0.6, mu=1.0, m=1, t=5) の p_0(5)。R=40000 本。
    (f) 亜臨界 (e) の生存条件つき確率 P_1(X_5=1 | X_5>0)。同じ R=40000 本のうち生存した道で計算。
    (g) SIS モデル (R_0=2, Omega=10, I_0=5) の平均絶滅時間（定理10.2の厳密和と比較）。R=4000 本。
    (h) SIS モデル (R_0=2, Omega=16, I_0=8) の平均絶滅時間。R=4000 本。
    (i) SIS モデル (R_0=2, Omega=22, I_0=11) の平均絶滅時間。R=4000 本。
  合格: すべての項目で |推定値 - 理論値| <= z * SE（z は両側確率 0.005/K の正規分位点）
        かつ SE <= 0.03 * |理論値|。
  失敗条件（誤った主張を退けられること）:
    - 超臨界 (c) の生存条件つき平均 E_1[X_2 | X_2>0] の標本推定値と、無条件平均 e^{0.8} の差が 10*SE を超える。
    - 亜臨界 (f) の標本推定値と、極限の幾何分布の値 1-lam/mu=0.4 の比較を参考値として記録する。
  上限（止める規則）を変えた比較（合否外）:
    - シード0 で (b) の上限を M=5, 10, 30 と変え、打ち切り誤差の実測値を理論の誤差式と比較する。
"""
import math
import pathlib
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.stats import norm

SEED = 20261231
K = 27
Z = float(norm.ppf(1.0 - 0.005 / K / 2.0))


def lin_p0_q(lam, mu, t):
    if abs(lam - mu) < 1e-14:
        a = lam * t / (1.0 + lam * t)
        return a, a
    e = math.exp((lam - mu) * t)
    d = lam * e - mu
    return mu * (e - 1.0) / d, lam * (e - 1.0) / d


def sim_extinction_prob(rng, lam, mu, m, M, R):
    """上限 M に着いたら生き残りと数えて止める。"""
    x = np.full(R, m, dtype=np.int64)
    p_up = lam / (lam + mu)
    active = np.arange(R)
    while active.size:
        step = np.where(rng.random(active.size) < p_up, 1, -1)
        x[active] += step
        keep = (x[active] > 0) & (x[active] < M)
        active = active[keep]
    return x == 0


def sim_lin_at_t(rng, lam, mu, m, t_end, R):
    x = np.full(R, m, dtype=np.int64)
    t = np.zeros(R)
    p_up = lam / (lam + mu)
    rate_unit = lam + mu
    active = np.arange(R)
    while active.size:
        n = x[active]
        h = rng.exponential(size=active.size) / (rate_unit * n)
        t[active] += h
        go = t[active] <= t_end
        active = active[go]
        if active.size:
            x[active] += np.where(rng.random(active.size) < p_up, 1, -1)
            active = active[x[active] > 0]
    return x


def sis_exact_mean(N, R0, m):
    D = np.zeros(N + 1)
    for k in range(N, 0, -1):
        lam_k = R0 * k * (1.0 - k / N)
        mu_k = float(k)
        D[k] = 1.0 / mu_k + (lam_k / mu_k) * (D[k + 1] if k < N else 0.0)
    return float(D[1:m + 1].sum())


def sim_sis_ext_time(rng, N, R0, m, R):
    x = np.full(R, m, dtype=np.int64)
    t = np.zeros(R)
    active = np.arange(R)
    while active.size:
        n = x[active]
        lam_n = R0 * n * (1.0 - n / N)
        mu_n = n.astype(float)
        tot = lam_n + mu_n
        t[active] += rng.exponential(size=active.size) / tot
        up = rng.random(active.size) * tot < lam_n
        x[active] += np.where(up, 1, -1)
        active = active[x[active] > 0]
    return t


def make_figures(sis_sim_points):
    plt.rcParams["font.family"] = "Yu Gothic"
    figs_dir = pathlib.Path(__file__).resolve().parents[1] / "figs"
    figs_dir.mkdir(exist_ok=True)

    # 図1: 冒頭の図（lam=1, mu=0.6, X_0=1 の道6本 + 平均 + 生存条件つき平均）
    rng = np.random.default_rng(np.random.SeedSequence(SEED + 1))
    lam, mu, T = 1.0, 0.6, 8.0
    p_up = lam / (lam + mu)
    fig, ax = plt.subplots(figsize=(6.8, 3.0))
    n_ext_shown, n_surv_shown = 0, 0
    paths = []
    for _ in range(40):
        t, x, ts, xs = 0.0, 1, [0.0], [1]
        while t < T and x > 0 and x < 120:
            t += rng.exponential() / ((lam + mu) * x)
            if t > T:
                break
            x += 1 if rng.random() < p_up else -1
            ts.append(t)
            xs.append(x)
        ts.append(T)
        xs.append(xs[-1])
        if x == 0 and n_ext_shown < 4:
            paths.append((ts, xs, True))
            n_ext_shown += 1
        elif x > 0 and n_surv_shown < 3:
            paths.append((ts, xs, False))
            n_surv_shown += 1
        if n_ext_shown == 4 and n_surv_shown == 3:
            break
    lab_e, lab_s = False, False
    for ts, xs, is_ext in paths:
        if is_ext:
            ax.step(ts, xs, where="post", color="#A12A2A", alpha=0.7, lw=1.0,
                    label="絶滅した道" if not lab_e else None)
            lab_e = True
        else:
            ax.step(ts, xs, where="post", color="#1F4E79", alpha=0.8, lw=1.1,
                    label="生存した道" if not lab_s else None)
            lab_s = True
    tg = np.linspace(0, T, 200)
    mean_g = np.exp((lam - mu) * tg)
    p0_g = mu * (np.exp((lam - mu) * tg) - 1.0) / (lam * np.exp((lam - mu) * tg) - mu)
    cond_g = mean_g / (1.0 - p0_g)
    ax.plot(tg, mean_g, color="#2E6B30", lw=1.6, ls="--", label=r"全体の平均 $e^{0.4t}$")
    ax.plot(tg, cond_g, color="#B35C00", lw=1.6, ls="-.", label=r"生存者の平均 $E_1[X_t\mid X_t>0]$")
    ax.set_xlim(0, T)
    ax.set_ylim(-0.5, 55)
    ax.set_xlabel("時間 t")
    ax.set_ylabel("個体数 X(t)")
    ax.legend(fontsize=8, loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(figs_dir / "ch02_intro.pdf")
    plt.close(fig)

    # 図2: 左 = 3つの領域の生存条件つき平均 / 全体の平均、右 = SIS 平均絶滅時間の対数
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.9))
    t2 = np.linspace(0.01, 6.0, 200)
    for l, u, col, ls, lab in [
        (1.0, 0.6, "#1F4E79", "-", r"$\lambda=1,\mu=0.6$（超臨界）"),
        (1.0, 1.0, "#2E6B30", "--", r"$\lambda=1,\mu=1$（臨界）"),
        (0.6, 1.0, "#A12A2A", "-.", r"$\lambda=0.6,\mu=1$（亜臨界）"),
    ]:
        p0, q = np.vectorize(lambda s: lin_p0_q(l, u, s)[0])(t2), np.vectorize(lambda s: lin_p0_q(l, u, s)[1])(t2)
        ax[0].plot(t2, 1.0 / (1.0 - q), color=col, ls=ls, lw=1.4, label=lab)
    ax[0].axhline(2.5, color="#555555", lw=0.7, ls=":")
    ax[0].text(5.85, 2.65, r"亜臨界の極限 $2.5$", fontsize=6.5, ha="right", color="#555555")
    ax[0].set_xlabel("時間 t")
    ax[0].set_ylabel(r"生存者の平均 $E_1[X_t\mid X_t>0]$")
    ax[0].set_ylim(0, 16)
    ax[0].legend(fontsize=7, loc="upper left", frameon=False)

    Ns = np.arange(6, 42, 2)
    h_vals = np.array([sis_exact_mean(int(N), 2.0, int(N // 2)) for N in Ns])
    S0 = math.log(2.0) - 0.5
    ax[1].semilogy(Ns, h_vals, color="#1F4E79", lw=1.5, label="厳密な和（定理10.2）")
    # 基準点を N=40 にそろえた傾き S_0 の線
    ref = h_vals[-1] * np.exp(S0 * (Ns - Ns[-1]))
    ax[1].semilogy(Ns, ref, color="#A12A2A", lw=1.1, ls="--", label=r"傾き $S_0=\log 2-1/2$")
    for si, pts in enumerate(sis_sim_points):
        xs_p = [p[0] for p in pts]
        ys_p = [p[1] for p in pts]
        es_p = [p[2] for p in pts]
        ax[1].errorbar(xs_p, ys_p, yerr=es_p, fmt="o", ms=3.5, capsize=2,
                       label="模擬（3シード）" if si == 0 else None, color="#2E6B30", alpha=0.85)
    ax[1].set_xlabel(r"人口の大きさ $\Omega$")
    ax[1].set_ylabel(r"平均絶滅時間 $E_{\Omega/2}[T_0]$")
    ax[1].legend(fontsize=7, loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(figs_dir / "ch02_cond_sis.pdf")
    plt.close(fig)
    print("figures saved: ch02_intro.pdf, ch02_cond_sis.pdf")


def main():
    t0 = time.time()
    print("Python", sys.version.split()[0], "NumPy", np.__version__, "SciPy", scipy.__version__)
    print(f"SEED={SEED}, K={K}, z={Z:.3f}")

    p0_c, q_c = lin_p0_q(1.0, 0.6, 2.0)
    p0_d, _ = lin_p0_q(1.0, 1.0, 2.0)
    p0_e, q_e = lin_p0_q(0.6, 1.0, 5.0)
    theory = {
        "a": 0.6,
        "b": 0.36,
        "c": p0_c,
        "d": p0_d,
        "e": p0_e,
        "f": 1.0 - q_e,
        "g": sis_exact_mean(10, 2.0, 5),
        "h": sis_exact_mean(16, 2.0, 8),
        "i": sis_exact_mean(22, 2.0, 11),
    }
    print("theory:", {k: round(v, 5) for k, v in theory.items()})
    S0 = math.log(2.0) - 0.5
    print(f"SIS S0={S0:.5f}, exp(Omega*S0): 10->{math.exp(10*S0):.2f}, 16->{math.exp(16*S0):.2f}, 22->{math.exp(22*S0):.2f}")
    print(f"p0_e={p0_e:.5f}, cond_mean_c={1/(1-q_c):.5f}, uncond_mean_c={math.exp(0.8):.5f}")

    ok_all = True
    zmax = 0.0
    sis_sim_points = []
    for i, ss in enumerate(np.random.SeedSequence(SEED).spawn(3)):
        rs = [np.random.default_rng(s) for s in ss.spawn(8)]
        ea = sim_extinction_prob(rs[0], 1.0, 0.6, 1, 30, 40_000)
        eb = sim_extinction_prob(rs[1], 1.0, 0.6, 2, 30, 40_000)
        xc = sim_lin_at_t(rs[2], 1.0, 0.6, 1, 2.0, 40_000)
        xd = sim_lin_at_t(rs[3], 1.0, 1.0, 1, 2.0, 40_000)
        xe = sim_lin_at_t(rs[4], 0.6, 1.0, 1, 5.0, 40_000)
        surv_e = xe[xe > 0]
        f_ind = (surv_e == 1).astype(float)
        tg = sim_sis_ext_time(rs[5], 10, 2.0, 5, 4_000)
        th = sim_sis_ext_time(rs[6], 16, 2.0, 8, 4_000)
        ti = sim_sis_ext_time(rs[7], 22, 2.0, 11, 4_000)
        sis_sim_points.append([
            (10, tg.mean(), tg.std(ddof=1) / math.sqrt(tg.size)),
            (16, th.mean(), th.std(ddof=1) / math.sqrt(th.size)),
            (22, ti.mean(), ti.std(ddof=1) / math.sqrt(ti.size)),
        ])
        est = {
            "a": (ea.mean(), ea.std(ddof=1) / math.sqrt(ea.size)),
            "b": (eb.mean(), eb.std(ddof=1) / math.sqrt(eb.size)),
            "c": ((xc == 0).mean(), (xc == 0).std(ddof=1) / math.sqrt(xc.size)),
            "d": ((xd == 0).mean(), (xd == 0).std(ddof=1) / math.sqrt(xd.size)),
            "e": ((xe == 0).mean(), (xe == 0).std(ddof=1) / math.sqrt(xe.size)),
            "f": (f_ind.mean(), f_ind.std(ddof=1) / math.sqrt(f_ind.size)),
            "g": (tg.mean(), tg.std(ddof=1) / math.sqrt(tg.size)),
            "h": (th.mean(), th.std(ddof=1) / math.sqrt(th.size)),
            "i": (ti.mean(), ti.std(ddof=1) / math.sqrt(ti.size)),
        }
        for key, (v, se) in est.items():
            zz = (v - theory[key]) / se
            passed = abs(zz) <= Z and se <= 0.03 * abs(theory[key])
            ok_all &= passed
            zmax = max(zmax, abs(zz))
            print(f"seed{i} ({key}) est={v:.5f} se={se:.5f} z={zz:+.2f} {'ok' if passed else 'NG'}")
        # 失敗条件: 超臨界の生存条件つき平均 vs 無条件平均
        surv_c = xc[xc > 0]
        cm = surv_c.mean()
        cm_se = surv_c.std(ddof=1) / math.sqrt(surv_c.size)
        gap = (cm - math.exp(0.8)) / cm_se
        print(f"seed{i} (失敗条件) E[X2|X2>0]={cm:.4f}±{cm_se:.4f}, uncond={math.exp(0.8):.4f}, gap={gap:+.1f} SE")
        ok_all &= abs(gap) > 10.0

    # 上限 M を変えた比較（合否外、シード0相当）
    print("--- 打ち切り上限 M の比較 (lam=1, mu=0.6, m=2, R=40000) ---")
    rcut = np.random.default_rng(np.random.SeedSequence(SEED + 2))
    r_ratio = 0.6
    for M in (5, 10, 30):
        e_m = sim_extinction_prob(rcut, 1.0, 0.6, 2, M, 40_000)
        th_m = (r_ratio ** 2 - r_ratio ** M) / (1.0 - r_ratio ** M)
        err_bound = r_ratio ** M
        se_m = e_m.std(ddof=1) / math.sqrt(e_m.size)
        print(f"M={M:2d}: sim={e_m.mean():.5f}±{se_m:.5f}, finite_theory={th_m:.5f}, true=0.36000, bound={err_bound:.2e}")

    print(f"max |z| = {zmax:.2f}")
    make_figures(sis_sim_points)
    print(f"elapsed: {time.time() - t0:.1f}s")
    if not ok_all:
        raise SystemExit("不合格の項目がある")
    print("すべて合格")


if __name__ == "__main__":
    main()
