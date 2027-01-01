"""SV3 第11章の数値実験（人工データ）。追跡の長さと治癒割合の推定。

=== 実行の前に固定したこと（結果を見た後で変えない） ===
データ生成（1人分）
  B ~ Bernoulli(pi)（1 = 治癒。T = 無限大）
  B = 0 なら T は生存関数 S_u(t) = exp{-(t/2)^1.5} のワイブル分布
  打ち切り C ~ U(0, c)（T と独立）。観測は (min(T,C), 1{T<=C})
  本設定  : pi = 0.3、c = 2, 3, 5, 10（短い追跡から十分な追跡へ）
  負の対照: pi = 0  、c = 2
推定量
  (i)   カプラン・マイヤー推定量の最後の値
  (ii)  正しいモデル：ワイブルの混合治癒モデルの最尤推定
  (iii) 誤ったモデル：指数分布の混合治癒モデルの最尤推定
  最尤推定は L-BFGS-B。0 <= pi <= 0.999、log(形状)は[-2,2]、log(率)は[-5,3]。
  初期値は閉じた式：pi0 = max(カプラン・マイヤーの最後の値, 0.01)（上限0.9）、
  形状 1、率 = イベント数 / 観測時間の和（指数分布の最尤推定量）。
  収束しない（success が False かつ勾配の最大値が 1e-3 を超える）回は失敗として数え、
  平均から除く。
反復     : 1標本 n = 500 人、反復 R = 400、シード 20261101 と 20261102
理論値   : (i) の極限は S(c) = pi + (1-pi) S_u(c)（本文の定理11.8）
合格の基準（シードごと・c ごと）
  P1: |(i) の平均 - S(c)| <= 0.02   （有限の標本の偏りを見込んだ幅）
  P2: c = 10 で |(ii) の平均 - 0.3| <= 3*MCSE + 0.01
  P3: 負の対照で (i) の平均が 0 より大きく、|平均 - S_u(2)| <= 0.02
  F : 最尤推定の失敗の割合が 2% を超えたら不合格
(iii) には合格の基準を置かず、偏りを報告する。予想は、追跡が短いと pi を
大きく見積もるか小さく見積もるかは形に依り、事前には決めない。
MCSE = 反復の標準偏差 / sqrt(成功した反復の数)。
"""
import json
import pathlib
import sys
from multiprocessing import Pool

import numpy as np
from scipy.optimize import minimize

N, R = 500, 400
SEEDS = [20261101, 20261102]
SETTINGS = [(0.3, 2.0), (0.3, 3.0), (0.3, 5.0), (0.3, 10.0), (0.0, 2.0)]
HERE = pathlib.Path(__file__).resolve().parent
FIGS = HERE.parent / "figs"


def s_u(t):
    return np.exp(-(np.asarray(t, float) / 2.0) ** 1.5)


def km_last(t, d):
    order = np.lexsort((-d, t))
    d = d[order]
    at_risk = np.arange(len(t), 0, -1)
    return float(np.prod(1.0 - d / at_risk))


def nll(par, t, d, logt, weibull):
    """負の対数尤度と勾配。par = (pi, log k, log a)。S_u = exp(-(a t)^k)。"""
    if weibull:
        pi, lk, la = par
    else:
        pi, la = par
        lk = 0.0
    np.seterr(divide="ignore", invalid="ignore", over="ignore")  # pi=0 の端で S が 0 になる探索点
    k = np.exp(lk)
    z = np.exp(k * (la + logt))          # (a t)^k
    su = np.exp(-z)
    surv = pi + (1.0 - pi) * su
    ev = d == 1
    ll = np.sum(np.log1p(-pi) + lk + k * la + (k - 1.0) * logt[ev] - z[ev])
    ll += np.sum(np.log(surv[~ev]))
    ratio = (1.0 - pi) * su[~ev] / surv[~ev]
    g_pi = -ev.sum() / (1.0 - pi) + np.sum((1.0 - su[~ev]) / surv[~ev])
    dz_la = k * z
    dz_lk = z * k * (la + logt)
    g_la = np.sum(k - dz_la[ev]) - np.sum(ratio * dz_la[~ev])
    g_lk = np.sum(1.0 + k * (la + logt[ev]) - dz_lk[ev]) - np.sum(ratio * dz_lk[~ev])
    grad = [g_pi, g_lk, g_la] if weibull else [g_pi, g_la]
    return -ll, -np.array(grad)


def fit(t, d, logt, pi0, weibull):
    la0 = np.log(d.sum() / t.sum())
    x0 = [pi0, 0.0, la0] if weibull else [pi0, la0]
    bounds = [(0.0, 0.999), (-2.0, 2.0), (-5.0, 3.0)]
    if not weibull:
        bounds = [bounds[0], bounds[2]]
    res = minimize(nll, x0, args=(t, d, logt, weibull), jac=True,
                   method="L-BFGS-B", bounds=bounds)
    g = res.jac.copy()
    for j, (lo, hi) in enumerate(bounds):
        if (res.x[j] <= lo + 1e-8 and g[j] > 0) or (res.x[j] >= hi - 1e-8 and g[j] < 0):
            g[j] = 0.0
    ok = bool(res.success) or np.max(np.abs(g)) <= 1e-3
    return res.x[0], ok


def one(args):
    seed_seq, pi, c = args
    rng = np.random.default_rng(seed_seq)
    cured = rng.random(N) < pi
    T = 2.0 * rng.exponential(size=N) ** (1.0 / 1.5)
    T[cured] = np.inf
    C = c * (1.0 - rng.random(N))
    t = np.minimum(T, C)
    d = (T <= C).astype(float)
    logt = np.log(t)
    km = km_last(t, d)
    pi0 = min(max(km, 0.01), 0.9)
    pw, okw = fit(t, d, logt, pi0, True)
    pe, oke = fit(t, d, logt, pi0, False)
    return km, pw, okw, pe, oke


def summary(x):
    x = np.asarray(x)
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x))), float(x.std(ddof=1))


def main():
    results, all_pass, draws = [], True, {}
    with Pool() as pool:
        for seed in SEEDS:
            children = np.random.SeedSequence(seed).spawn(len(SETTINGS))
            for (pi, c), ch in zip(SETTINGS, children):
                out = pool.map(one, [(s, pi, c) for s in ch.spawn(R)], chunksize=10)
                km = [o[0] for o in out]
                pw = [o[1] for o in out if o[2]]
                pe = [o[3] for o in out if o[4]]
                limit = float(pi + (1 - pi) * s_u(c))
                row = {"seed": seed, "pi": pi, "c": c, "limit": limit,
                       "km": summary(km), "weib": summary(pw), "expo": summary(pe),
                       "fail_w": R - len(pw), "fail_e": R - len(pe),
                       "zero_w": float(np.mean(np.asarray(pw) < 1e-6))}
                checks = {"F": max(row["fail_w"], row["fail_e"]) <= 0.02 * R}
                if pi > 0:
                    checks["P1"] = abs(row["km"][0] - limit) <= 0.02
                    if c == 10.0:
                        checks["P2"] = abs(row["weib"][0] - 0.3) <= 3 * row["weib"][1] + 0.01
                else:
                    checks["P3"] = row["km"][0] > 0 and abs(row["km"][0] - limit) <= 0.02
                row["checks"] = {k: bool(v) for k, v in checks.items()}
                all_pass &= all(row["checks"].values())
                results.append(row)
                if seed == SEEDS[0] and pi > 0:
                    draws[c] = (km, pw, pe, limit)
                print(f"seed={seed} pi={pi} c={c} S(c)={limit:.4f} "
                      + " ".join(f"{n}={row[n][0]:.4f}({row[n][1]:.4f},sd{row[n][2]:.3f})"
                                 for n in ("km", "weib", "expo"))
                      + f" fail={row['fail_w']},{row['fail_e']} zero={row['zero_w']:.3f} {row['checks']}")
    (HERE / "sim_ch11_results.json").write_text(
        json.dumps({"n": N, "R": R, "seeds": SEEDS, "rows": results,
                    "all_pass": bool(all_pass)}, ensure_ascii=False, indent=1), encoding="utf-8")
    figure(draws)
    print("ALL PASS" if all_pass else "FAIL")
    return 0 if all_pass else 1


def figure(draws):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
    plt.rcParams["pdf.fonttype"] = 42
    cs = sorted(draws)
    fig, ax = plt.subplots(figsize=(6.2, 2.9))
    styles = [(0, "カプラン・マイヤーの最後の値", "o", "#1F4E79", -0.22),
              (1, "混合治癒モデル（ワイブル）", "s", "#2E6B30", 0.0),
              (2, "混合治癒モデル（指数、誤った形）", "^", "#B35C00", 0.22)]
    for idx, label, mk, col, off in styles:
        med = [np.mean(draws[c][idx]) for c in cs]
        lo = [np.quantile(draws[c][idx], 0.025) for c in cs]
        hi = [np.quantile(draws[c][idx], 0.975) for c in cs]
        x = np.arange(len(cs)) + off
        ax.errorbar(x, med, yerr=[np.subtract(med, lo), np.subtract(hi, med)],
                    fmt=mk, color=col, capsize=3, label=label)
    ax.plot(np.arange(len(cs)), [draws[c][3] for c in cs], "k--", lw=1, label="S(c)（理論値）")
    ax.axhline(0.3, color="#A12A2A", lw=1)
    ax.text(-0.35, 0.315, "真の治癒割合", color="#A12A2A", fontsize=8, ha="left")
    ax.set_xticks(range(len(cs)), [f"c = {c:g}" for c in cs])
    ax.set_xlabel("打ち切り時刻の上端 c（追跡の長さ）", fontsize=9)
    ax.set_ylabel("治癒割合の推定値", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / "ch11_sim.pdf")
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
