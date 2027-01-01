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
  目的関数は負の対数尤度を n で割ったもの。複数の初期値から解き、値が最小の解を採る。
  初期値は pi0 = max(カプラン・マイヤーの最後の値, 0.01)（上限0.9）と 0.001, 0.3, 0.6、
  log(形状) = 0 と 0.5（ワイブルのみ）、率 = イベント数 / 観測時間の和。
  成功の判定：採った解で、上の目的関数の勾配（境界の外向きの成分は0とする）の
  絶対値の最大が 1e-5 以下。そうでない回は失敗として数え、平均から除く。
反復     : 1標本 n = 500 人、反復 R = 400、シード 20261101 と 20261102
理論値   : (i) の極限は S(c) = pi + (1-pi) S_u(c)（本文の定理11.16）
合格の基準（シードごと・c ごと）
  P1: |(i) の平均 - S(c)| <= 0.02   （有限の標本の偏りを見込んだ幅）
  P2: c = 10 で |(ii) の平均 - 0.3| <= 3*MCSE + 0.01
  P3: 負の対照で (i) の平均が 0 より大きく、|平均 - S_u(2)| <= 0.02
  F : 最尤推定の失敗の割合が 2% を超えたら不合格
(iii) には合格の基準を置かず、偏りを報告する。予想は、追跡が短いと pi を
大きく見積もるか小さく見積もるかは形に依り、事前には決めない。
MCSE = 反復の標準偏差 / sqrt(成功した反復の数)。

=== 1回目の失敗の記録と、変えた点 ===
1回目（結果は sim_ch11_results_run1.json）は、基準をすべて通り「失敗0回」と出たが、
最尤推定が解けていなかった。負の対数尤度の和をそのまま L-BFGS-B に渡し、初期値を1つだけ
使い、success をそのまま信じていた。勾配が大きいまま1回の反復で「収束」となり、初期値を
返す回が多かった。1回目のワイブル列（シード20261101、c = 2, 3, 5, 10、pi = 0 の順）は
0.272, 0.365, 0.314, 0.298, 0.339、指数列は 0.008, 0.002, 0.034, 0.263, 0.000。
変えた点は、目的関数を n で割る、複数の初期値を使う、成功を最終点の勾配で判定する、の3つ。
データの生成、シード、反復数、基準 P1, P2, P3 と 2% の線（F）は変えていない。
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


def bounds_for(weibull):
    b = [(0.0, 0.999), (-2.0, 2.0), (-5.0, 3.0)]
    return b if weibull else [b[0], b[2]]


def mean_nll(par, t, d, logt, weibull):
    f, g = nll(par, t, d, logt, weibull)
    return f / len(t), g / len(t)


def projected_grad(x, g, bounds):
    """境界にいて、外へ出ようとする成分を0にした勾配。"""
    g = np.array(g, float)
    for j, (lo, hi) in enumerate(bounds):
        if (x[j] <= lo + 1e-8 and g[j] > 0) or (x[j] >= hi - 1e-8 and g[j] < 0):
            g[j] = 0.0
    return g


def fit(t, d, logt, pi0, weibull):
    """複数の初期値から解き、(母数, 成功か) を返す。"""
    la0 = np.log(d.sum() / t.sum())
    bounds = bounds_for(weibull)
    best = None
    for p in (pi0, 0.001, 0.3, 0.6):
        for lk in ((0.0, 0.5) if weibull else (0.0,)):
            x0 = [p, lk, la0] if weibull else [p, la0]
            res = minimize(mean_nll, x0, args=(t, d, logt, weibull), jac=True,
                           method="L-BFGS-B", bounds=bounds,
                           options={"ftol": 1e-15, "gtol": 1e-9, "maxiter": 2000})
            if np.isfinite(res.fun) and (best is None or res.fun < best.fun):
                best = res
    g = projected_grad(best.x, mean_nll(best.x, t, d, logt, weibull)[1], bounds)
    return best.x, bool(np.max(np.abs(g)) <= 1e-5)


def generate(rng, pi, c):
    cured = rng.random(N) < pi
    T = 2.0 * rng.exponential(size=N) ** (1.0 / 1.5)
    T[cured] = np.inf
    C = c * (1.0 - rng.random(N))
    t = np.minimum(T, C)
    return t, (T <= C).astype(float)


def one(args):
    seed_seq, pi, c = args
    t, d = generate(np.random.default_rng(seed_seq), pi, c)
    logt = np.log(t)
    km = km_last(t, d)
    pi0 = min(max(km, 0.01), 0.9)
    xw, okw = fit(t, d, logt, pi0, True)
    xe, oke = fit(t, d, logt, pi0, False)
    # 形状と率が探索範囲の端にあるか
    edge = any(abs(xw[j] - e) < 1e-6 for j in (1, 2) for e in bounds_for(True)[j])
    return km, xw[0], okw, xe[0], oke, edge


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
                       "zero_w": float(np.mean(np.asarray(pw) < 1e-6)),
                       "zero_e": float(np.mean(np.asarray(pe) < 1e-6)),
                       "edge_w": float(np.mean([o[5] for o in out]))}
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
                      + f" fail={row['fail_w']},{row['fail_e']} zero={row['zero_w']:.3f},{row['zero_e']:.3f} edge={row['edge_w']:.3f} {row['checks']}")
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
