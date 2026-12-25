"""SV1 第6章の数値実験：追跡3年のデータから10年の境界内平均生存時間 RMST(10) を外挿する。

使い方: python sim_ch06.py
出力: sim_ch06_result.json、../figs/ch06_extrap.pdf

以下の設定と合否の基準は、結果を見る前に書いて固定した。
- 真の分布：対数ロジスティック S(t)=1/(1+(t/3)^1.5)（t は年）。
- 打ち切り：3年で追跡終了。それとは独立に、率 0.05/年の指数分布で脱落する。
- 1回の標本は n=300、反復数 R=1000、シード 20261225（SeedSequence(seed).spawn(R)）。
- 当てはめる分布：指数、ワイブル、ゴンペルツ、対数正規、対数ロジスティック、一般化ガンマ。
- 報告：RMST(10) の偏りとモンテカルロ標準誤差（MCSE）、標準偏差、S(3) の平均、AIC が最小になった割合。
- 合否（プログラムの点検用）：
  (C1) 正しいモデル（対数ロジスティック）の RMST(10) の偏りの絶対値が max(3*MCSE, 0.05年) 以下。
  (C2) どのモデルでも、最適化に失敗した反復の割合が 1% 以下。
  (C3) 一般化ガンマの最大対数尤度が、ワイブルの最大対数尤度より 1e-4 を超えて小さい反復の割合が 1% 以下
       （ワイブルは一般化ガンマに含まれる）。
- 予想（合否に使わない。外れたら本文に書く）：3年の範囲では多くのモデルの S(3) の平均が真値から 0.03 以内だが、
  RMST(10) では、ワイブルとゴンペルツの偏りの絶対値が対数ロジスティックの5倍を超える。
"""
import json
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammainc, gammaincc, gammaln, ndtr, log_ndtr

SEED, R, N = 20261225, 1000, 300
K_TRUE, TH_TRUE, TAU_F, DROP, HORIZON = 1.5, 3.0, 3.0, 0.05, 10.0
GRID = np.linspace(0.0, HORIZON, 2001)
MODELS = ["exp", "weibull", "gompertz", "lognormal", "loglogistic", "gengamma"]
HERE = pathlib.Path(__file__).resolve().parent
LABELS = {"exp": "指数", "weibull": "ワイブル", "gompertz": "ゴンペルツ", "lognormal": "対数正規",
          "loglogistic": "対数ロジスティック", "gengamma": "一般化ガンマ"}


def s_true(t):
    return 1.0 / (1.0 + (t / TH_TRUE) ** K_TRUE)


def logfS(model, p, t):
    """(log f, log S) を返す。t は正の配列。"""
    lt = np.log(t)
    if model == "exp":
        a = np.exp(p[0])
        return p[0] - a * t, -a * t
    if model == "weibull":  # Lambda = a t^k
        a, k = np.exp(p[0]), np.exp(p[1])
        L = a * t ** k
        return p[0] + p[1] + (k - 1) * lt - L, -L
    if model == "gompertz":  # lambda = a e^{bt}
        a, b = np.exp(p[0]), p[1]
        L = a * t if abs(b) < 1e-10 else a * np.expm1(b * t) / b
        return p[0] + b * t - L, -L
    if model == "lognormal":
        mu, sg = p[0], np.exp(p[1])
        w = (lt - mu) / sg
        return -0.5 * w * w - 0.5 * np.log(2 * np.pi) - p[1] - lt, log_ndtr(-w)
    if model == "loglogistic":
        th, k = np.exp(p[0]), np.exp(p[1])
        u = k * (lt - p[0])
        lS = -np.logaddexp(0.0, u)
        return p[1] - lt + u + 2 * lS, lS
    mu, sg, Q = p[0], np.exp(p[1]), p[2]  # gengamma (Prentice)
    if abs(Q) < 0.02:
        return logfS("lognormal", p[:2], t)
    k = Q ** -2
    w = (lt - mu) / sg
    x = k * np.exp(np.clip(Q * w, -700, 50))
    lf = np.log(abs(Q)) + k * np.log(k) - gammaln(k) + k * Q * w - x - p[1] - lt
    S = gammaincc(k, x) if Q > 0 else gammainc(k, x)
    return lf, np.log(np.maximum(S, 1e-300))


def nll(p, model, t, d):
    with np.errstate(all="ignore"):
        lf, lS = logfS(model, p, t)
        v = -np.sum(np.where(d, lf, lS))
    return v if np.isfinite(v) else 1e10


def fit(model, t, d):
    lam = d.sum() / t.sum()
    starts = {
        "exp": [[np.log(lam)]],
        "weibull": [[np.log(lam), 0.0]],
        "gompertz": [[np.log(lam), 0.0]],
        "lognormal": [[1.0, 0.0]],
        "loglogistic": [[1.0, 0.3]],
        "gengamma": [[1.0, 0.0, 0.5], [1.0, 0.0, 1.0], [1.0, 0.0, -0.5]],
    }[model]
    best = None
    for s in starts:
        r = minimize(nll, s, args=(model, t, d), method="BFGS", options={"gtol": 1e-5})
        if best is None or r.fun < best.fun:
            best = r
    g = np.max(np.abs(best.jac))
    okflag = bool(best.success or g < 1e-2)
    if not okflag:
        r = minimize(nll, best.x, args=(model, t, d), method="Nelder-Mead",
                     options={"xatol": 1e-7, "fatol": 1e-9, "maxiter": 4000})
        if r.fun <= best.fun + 1e-9:
            best, okflag = r, bool(r.success)
    return best.x, best.fun, okflag


def survival(model, p, t):
    out = np.ones_like(t)
    pos = t > 0
    out[pos] = np.exp(logfS(model, p, t[pos])[1])
    return out


def one(ss):
    rng = np.random.default_rng(ss)
    u = rng.random(N)
    T = TH_TRUE * (u / (1 - u)) ** (1 / K_TRUE)
    C = np.minimum(rng.exponential(1 / DROP, N), TAU_F)
    t, d = np.minimum(T, C), T <= C
    res = {}
    for m in MODELS:
        p, f, okflag = fit(m, t, d)
        S = survival(m, p, GRID)
        res[m] = dict(rmst=float(np.trapz(S, GRID)), s3=float(survival(m, p, np.array([3.0]))[0]),
                      aic=float(2 * f + 2 * len(p)), ll=float(-f), ok=okflag, curve=S[::20].tolist())
    return res


def main():
    seeds = np.random.SeedSequence(SEED).spawn(R)
    with ProcessPoolExecutor(max_workers=8) as ex:
        out = list(ex.map(one, seeds, chunksize=10))
    true_rmst = float(np.trapz(s_true(GRID), GRID))
    summary = {"seed": SEED, "R": R, "n": N, "true_rmst": true_rmst, "true_s3": float(s_true(3.0)), "models": {}}
    aic = np.array([[o[m]["aic"] for m in MODELS] for o in out])
    win = np.bincount(aic.argmin(axis=1), minlength=len(MODELS)) / R
    for i, m in enumerate(MODELS):
        v = np.array([o[m]["rmst"] for o in out])
        summary["models"][m] = dict(
            bias=float(v.mean() - true_rmst), mcse=float(v.std(ddof=1) / np.sqrt(R)), sd=float(v.std(ddof=1)),
            mean=float(v.mean()), s3=float(np.mean([o[m]["s3"] for o in out])), aic_win=float(win[i]),
            fail=float(np.mean([not o[m]["ok"] for o in out])))
    summary["nest_viol"] = float(np.mean([o["gengamma"]["ll"] < o["weibull"]["ll"] - 1e-4 for o in out]))
    ll = summary["models"]["loglogistic"]
    checks = {"C1": abs(ll["bias"]) <= max(3 * ll["mcse"], 0.05),
              "C2": all(summary["models"][m]["fail"] <= 0.01 for m in MODELS),
              "C3": summary["nest_viol"] <= 0.01}
    summary["checks"] = checks
    (HERE / "sim_ch06_result.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Yu Gothic", "Meiryo", "MS Gothic"], "pdf.fonttype": 42})
    g = GRID[::20]
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    ax.plot(g, s_true(g), color="black", lw=2.6, label="真の分布（対数ロジスティック）")
    sty = {"exp": ("#A12A2A", ":"), "weibull": ("#B35C00", "--"), "gompertz": ("#5B3A8C", "-."),
           "lognormal": ("#2E6B30", "--"), "loglogistic": ("#1F4E79", "-"), "gengamma": ("#555555", "-.")}
    for m in MODELS:
        curve = np.mean([o[m]["curve"] for o in out], axis=0)
        ax.plot(g, curve, color=sty[m][0], ls=sty[m][1], lw=1.3, label=LABELS[m])
    ax.axvline(3.0, color="gray", lw=0.8)
    ax.text(3.1, 0.04, "追跡の終わり", fontsize=8, color="gray")
    ax.set_xlabel("時間（年）")
    ax.set_ylabel("生存確率")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(HERE.parent / "figs" / "ch06_extrap.pdf", metadata={"CreationDate": None})
    if not all(checks.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
