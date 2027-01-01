"""第7章「感染症の統計モデル」の数値実験と図の生成。

目的:
  (i)   階段状に R_t が変わる再生の模型で患者数を作り、窓の長さを変えた R_t の事後平均の
        偏りと、95%区間（等裾）の被覆率を調べる。
  (ii)  世代時間の分布の平均を間違えたときの偏りを調べる。
  (iii) 増加期に「時刻 T までに報告された分」だけを見た遅れの平均と、右側切断の尤度で
        直した推定を比べる。
  (iv)  負の対照として、「見かけの平均が真の平均 5 日に合う」という主張が棄却されることを見る。

実行前の事前固定基準（結果を見た後に変更しない）:
  母数はすべて説明用の値で、実データではない。
  乱数は numpy.random.SeedSequence(20270702).spawn(3) の独立な3本（シード 0,1,2）。
  流行の模型: w=(0.1,0.25,0.3,0.2,0.1,0.05)（s=1..6、平均 3.1 日）、t<=0 で I_t=20、
    R_t=1.5（t=1..30）、0.8（t=31..60）、I_t | 過去 ~ Po(R_t * Lambda_t)。反復 M=4000 / シード。
  推定: 事前分布は形状 a=1、率 b=0.2。事後平均 (a+K)/(b+L)。
  実験(i): 報告日 t=25（変化の前）と t=34（R が下がって4日目）、窓 tau=3,7,14。
    C1: t=25 の各 tau で、|事後平均の反復平均 - 1.5| <= 0.02、かつ被覆率が [0.93, 0.97]。
    C2: t=34 で、偏り(事後平均-0.8) の反復平均について、tau=14 - tau=7 > 3SE、
        tau=7 - tau=3 > 3SE（SE は対応のある差の標準誤差）、tau=3 の偏りの絶対値 <= 0.02、
        tau=14 の被覆率 < 0.5。
  実験(ii): tau=7。推定に使う分布を、短い w=(0.3,0.4,0.2,0.1)（平均 2.1 日）と、
    長い w（真の w を1日後ろへずらしたもの、平均 4.1 日）にする。
    C3: t=25 で 短い側の平均 < 1.45、長い側の平均 > 1.55。
        t=55（R=0.8）で 短い側の平均 - 0.8 > 3SE、かつ 0.8 - 長い側の平均 > 3SE。
  実験(iii): 発生は率 c*exp(r*s)（0<=s<=T、c=1、r=0.1、T=40）のポアソン過程、遅れは
    率 mu=0.2 の指数分布（平均 5 日）。s+d<=T の組だけを観測する。反復 M=2000 / シード。
    右側切断の尤度 prod g(d_i)/G(T-s_i) を二分法で最大化する。
    最大化の解がない反復（sum d >= sum L / 2、L=T-s）は数えて除く。
    C4: 各シードで、mu の最尤推定値の反復の中央値が [0.19, 0.21]。
    C5: 各シードで、見かけの平均の反復平均が、理論値（開始時刻 0 を考慮した積分の比）の
        ±0.05 に入る。
  実験(iv): C6: 各シードで |見かけの平均の反復平均 - 5| > 3SE（「合う」が棄却される）。
  刻みの比較（記述であり、合否の基準にしない）: 発生日と報告日を刻み h=1 日、h=0.25 日に
    切り捨てて記録し、連続時間の切断の尤度をそのまま当てはめた mu の中央値を並べる。
  失敗条件: C1〜C6 のどれかがどれかのシードで偽なら、不合格として出力に残し、非0で終了する。

使い方:
    PYTHONIOENCODING=utf-8 python sim_ch07.py
"""
import json
import pathlib
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.integrate import quad
from scipy.stats import gamma

HERE = pathlib.Path(__file__).resolve().parent
FIGS = HERE.parent / "figs"

W_TRUE = np.array([0.1, 0.25, 0.3, 0.2, 0.1, 0.05])
W_SHORT = np.array([0.3, 0.4, 0.2, 0.1])
W_LONG = np.concatenate([[0.0], W_TRUE])
A0, B0 = 1.0, 0.2
TDAYS, M_EPI, M_DEL = 60, 4000, 2000
PAD = 10  # t<=0 の日数


def R_true(t):
    return 1.5 if t <= 30 else 0.8


def simulate(rng, m):
    """I[:, PAD-1+t] が I_t。"""
    I = np.zeros((m, PAD + TDAYS))
    I[:, :PAD] = 20
    k = len(W_TRUE)
    for t in range(1, TDAYS + 1):
        col = PAD - 1 + t
        lam = I[:, col - k:col][:, ::-1] @ W_TRUE
        I[:, col] = rng.poisson(R_true(t) * lam)
    return I


def lam_all(I, w):
    lam = np.zeros_like(I)
    for s, ws in enumerate(w, start=1):
        lam[:, s:] += ws * I[:, :-s]
    return lam


def posterior(I, lam, t, tau):
    cols = slice(PAD - 1 + t - tau + 1, PAD - 1 + t + 1)
    shape = A0 + I[:, cols].sum(axis=1)
    rate = B0 + lam[:, cols].sum(axis=1)
    return shape, rate


def mean_se(x):
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))


def fit_mu(d, L, n_iter=50):
    """右側切断の指数分布の最尤推定。d, L は (反復, 点) の配列で、欠けは nan。"""
    n = np.sum(~np.isnan(d), axis=1)
    sd = np.nansum(d, axis=1)
    ok = sd < np.nansum(L, axis=1) / 2
    lo = np.full(len(n), 1e-8)
    hi = np.full(len(n), 10.0)
    for _ in range(n_iter):
        mid = (lo + hi) / 2
        x = mid[:, None] * L
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            term = np.where(L > 0, L / np.expm1(x), 1 / mid[:, None])
        term[np.isnan(d)] = np.nan
        score = n / mid - sd - np.nansum(term, axis=1)
        lo = np.where(score > 0, mid, lo)
        hi = np.where(score > 0, hi, mid)
    return (lo + hi) / 2, ok


def delays(rng, m, mu=0.2, r=0.1, T=40.0, c=1.0):
    mean_n = c * np.expm1(r * T) / r
    counts = rng.poisson(mean_n, size=m)
    width = counts.max()
    u = rng.random((m, width))
    s = np.log1p(u * np.expm1(r * T)) / r
    d = rng.exponential(1 / mu, size=(m, width))
    obs = (np.arange(width)[None, :] < counts[:, None]) & (s + d <= T)
    return s, d, obs


def main():
    t0 = time.time()
    plt.rcParams["axes.unicode_minus"] = False
    for fname in ("Yu Gothic", "MS Gothic", "IPAexGothic", "Noto Sans CJK JP"):
        if any(f.name == fname for f in matplotlib.font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = fname
            break
    FIGS.mkdir(exist_ok=True)
    res = {"numpy": np.__version__, "scipy": scipy.__version__,
           "python": sys.version.split()[0], "seeds": []}
    streams = np.random.SeedSequence(20270702).spawn(3)
    fails = []
    mu, r, T = 0.2, 0.1, 40.0
    dens = lambda u: mu * np.exp(-mu * u) * np.expm1(r * (T - u))
    theory_app = quad(lambda u: u * dens(u), 0, T)[0] / quad(dens, 0, T)[0]
    res["theory_apparent_mean"] = theory_app
    fig4_data = None
    for k, ss in enumerate(streams):
        s_epi, s_del = ss.spawn(2)
        rng = np.random.default_rng(s_epi)
        I = simulate(rng, M_EPI)
        lam = lam_all(I, W_TRUE)
        out = {"i": {}, "ii": {}, "iii": {}}
        for t in (25, 34):
            ests = {}
            for tau in (3, 7, 14):
                sh, ra = posterior(I, lam, t, tau)
                est = sh / ra
                lo = gamma.ppf(0.025, sh, scale=1 / ra)
                hi = gamma.ppf(0.975, sh, scale=1 / ra)
                cov = float(np.mean((lo <= R_true(t)) & (R_true(t) <= hi)))
                ests[tau] = est
                m, se = mean_se(est - R_true(t))
                out["i"][f"t{t}_tau{tau}"] = {"bias": m, "se": se, "coverage": cov,
                                              "width": float(np.mean(hi - lo))}
                if t == 25 and not (abs(m) <= 0.02 and 0.93 <= cov <= 0.97):
                    fails.append(f"C1 seed{k} tau{tau}")
            if t == 34:
                for a, b in ((14, 7), (7, 3)):
                    m, se = mean_se(ests[a] - ests[b])
                    out["i"][f"diff{a}_{b}"] = {"mean": m, "se": se}
                    if not m > 3 * se:
                        fails.append(f"C2 seed{k} diff{a}-{b}")
                if not abs(out["i"]["t34_tau3"]["bias"]) <= 0.02:
                    fails.append(f"C2 seed{k} bias3")
                if not out["i"]["t34_tau14"]["coverage"] < 0.5:
                    fails.append(f"C2 seed{k} cov14")
        for name, w in (("short", W_SHORT), ("long", W_LONG)):
            lw = lam_all(I, w)
            for t in (25, 55):
                sh, ra = posterior(I, lw, t, 7)
                m, se = mean_se(sh / ra)
                out["ii"][f"{name}_t{t}"] = {"mean": m, "se": se}
        q = out["ii"]
        if not (q["short_t25"]["mean"] < 1.45 and q["long_t25"]["mean"] > 1.55
                and q["short_t55"]["mean"] - 0.8 > 3 * q["short_t55"]["se"]
                and 0.8 - q["long_t55"]["mean"] > 3 * q["long_t55"]["se"]):
            fails.append(f"C3 seed{k}")

        rng = np.random.default_rng(s_del)
        s, d, obs = delays(rng, M_DEL, mu, r, T)
        dd = np.where(obs, d, np.nan)
        LL = np.where(obs, T - s, np.nan)
        muh, ok = fit_mu(dd, LL)
        app = np.nanmean(dd, axis=1)
        am, ase = mean_se(app)
        out["iii"] = {"median_mu": float(np.median(muh[ok])), "n_no_mle": int((~ok).sum()),
                      "iqr_mu": [float(np.quantile(muh[ok], 0.25)), float(np.quantile(muh[ok], 0.75))],
                      "apparent_mean": am, "apparent_se": ase,
                      "mean_nobs": float(obs.sum(axis=1).mean())}
        if not 0.19 <= out["iii"]["median_mu"] <= 0.21:
            fails.append(f"C4 seed{k}")
        if not abs(am - theory_app) <= 0.05:
            fails.append(f"C5 seed{k}")
        if not abs(am - 5) > 3 * ase:
            fails.append(f"C6 seed{k}")
        for h in (1.0, 0.25):
            on = h * np.floor(s / h)
            rep = h * np.floor((s + d) / h)
            dh = np.where(obs, rep - on, np.nan)
            Lh = np.where(obs, T - on, np.nan)
            mh, okh = fit_mu(dh, Lh)
            out["iii"][f"median_mu_h{h}"] = float(np.median(mh[okh]))
        res["seeds"].append(out)
        if k == 0:
            fig4_data = (I, lam, dd, muh[ok])
    res["fails"] = fails
    res["passed"] = not fails
    (HERE / "sim_ch07_results.json").write_text(
        json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")

    lines = [f"python {res['python']} numpy {res['numpy']} scipy {res['scipy']}",
             f"theory apparent mean delay: {theory_app:.4f}"]
    for k, o in enumerate(res["seeds"]):
        lines.append(f"--- seed {k}")
        for key, v in o["i"].items():
            lines.append(f"(i) {key}: " + " ".join(f"{a}={b:.4f}" for a, b in v.items()))
        for key, v in o["ii"].items():
            lines.append(f"(ii) {key}: mean={v['mean']:.4f} se={v['se']:.4f}")
        for key, v in o["iii"].items():
            lines.append(f"(iii) {key}: {v}")
    lines.append(f"fails: {fails}")
    lines.append("RESULT: " + ("PASS" if not fails else "FAIL"))
    (HERE / "sim_ch07_output.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    make_figures(fig4_data)
    print(f"elapsed {time.time() - t0:.1f}s")
    return 1 if fails else 0


def make_figures(fig4):
    # 図1: 冒頭の10日の患者数（説明用の値）とうつす力
    I10 = np.array([2, 3, 5, 6, 9, 12, 17, 22, 26, 24], float)
    w = np.array([0.2, 0.5, 0.3])
    days = np.arange(1, 11)
    lam = np.array([sum(w[s - 1] * I10[t - 1 - s] for s in (1, 2, 3)) for t in range(4, 11)])
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 2.6))
    ax[0].bar(days, I10, color="#9db8d2", label="新規の患者数 $I_t$")
    ax[0].plot(days[3:], lam, "o-", color="#A12A2A", label=r"うつす力 $\Lambda_t$")
    ax[0].set_xlabel("日 $t$")
    ax[0].legend(fontsize=8.5)
    ax[1].plot(days[3:], I10[3:] / lam, "s-", color="#1F4E79")
    ax[1].axhline(1, color="gray", lw=0.8, ls="--")
    ax[1].set_ylim(0.8, 2.2)
    ax[1].set_xlabel("日 $t$")
    ax[1].set_ylabel(r"$I_t/\Lambda_t$")
    fig.tight_layout()
    fig.savefig(FIGS / "fig_ch07_opening.pdf")
    plt.close(fig)

    # 図2: 世代時間の幅と R
    fig, ax = plt.subplots(figsize=(5.6, 2.6))
    k = np.linspace(0.5, 20, 300)
    for rT, col in ((0.5, "#2E6B30"), (1.0, "#1F4E79")):
        ax.plot(k, (1 + rT / k) ** k, color=col, label=f"$rT_g={rT}$")
        ax.axhline(np.exp(rT), color=col, lw=0.8, ls="--")
        ax.plot([1], [1 + rT], "o", color=col)
    ax.axvline(1, color="gray", lw=0.8, ls=":")
    ax.set_xlabel("ガンマ分布の形状 $k$（平均 $T_g$ は固定。大きいほど幅が狭い）")
    ax.set_ylabel("$R=(1+rT_g/k)^k$")
    ax.legend(fontsize=8.5, loc="center right")
    fig.tight_layout()
    fig.savefig(FIGS / "fig_ch07_width.pdf")
    plt.close(fig)

    # 図4: 推定の結果（シード0）
    I, lamt, dd, muh = fig4
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 2.8))
    ts = np.arange(15, 51)
    for tau, col in ((3, "#2E6B30"), (7, "#1F4E79"), (14, "#B35C00")):
        vals = []
        for t in ts:
            sh, ra = posterior(I, lamt, int(t), tau)
            vals.append(np.mean(sh / ra))
        ax[0].plot(ts, vals, color=col, label=rf"$\tau={tau}$")
    ax[0].step(ts, [R_true(t) for t in ts], where="mid", color="black", lw=0.9, ls="--", label="真の $R_t$")
    ax[0].set_xlabel("日 $t$")
    ax[0].set_ylabel("事後平均の反復平均")
    ax[0].legend(fontsize=8)
    ax[1].hist(np.nanmean(dd, axis=1), bins=30, color="#d9a5a5", label="見かけの平均")
    ax[1].hist(1 / muh, bins=30, color="#9db8d2", alpha=0.8, label=r"切断の尤度の $1/\hat\mu$")
    ax[1].axvline(5, color="black", lw=0.9, ls="--")
    ax[1].set_xlabel("遅れの平均（日）")
    ax[1].set_ylabel("反復の回数")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_ch07_result.pdf")
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
