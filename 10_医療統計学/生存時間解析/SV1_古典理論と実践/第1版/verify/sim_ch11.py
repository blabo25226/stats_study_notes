"""SV1 第11章：第5章の検出力の実験に、RMST の章で要る指標だけを足す（乱数を使う実験）。

データは第5章の実験（sim_ch05.py）と同じものを作り直す。シード、条件、反復数、乱数を引く順序を
そのまま使い、まず RMST(τ=3) の棄却割合が sim_ch05_result.json の値と一致することを確かめる。
第5章のスクリプトと結果のファイルは変えない。

足す指標（どれも両側5%、正規近似。時間の単位は年）
  RMST の差の検定：τ = 1, 1.5, 2, 2.5, 3（分散はグリーンウッド型。延長の扱いは sim_ch05 と同じ）
  最大値の手順：上の5つの |Z| の最大値を 1.96 と比べる（データを見てから τ を選ぶことにあたる）
  マイルストーン生存率の差の検定：t0 = 1, 2（分散はグリーンウッドの式）
  中央値の差：推定値の平均と標準偏差（検定はしない）。曲線が 0.5 まで下がらない標本の割合も数える

合否の基準（結果を見る前に固定した。2026-12-25）
  (i)   6条件すべてで、τ=3 の RMST の検定の棄却割合が sim_ch05_result.json の値と完全に一致する。
  (ii)  帰無a・帰無bで、固定した τ の5つの検定と、2つのマイルストーンの検定の棄却割合が 4.1%〜5.9%。
  (iii) 帰無a で、最大値の手順の棄却割合が 5.9% を超え、漸近理論（相関のある5次元正規分布。下の
        asymptotic_max が計算する）との差が 0.8 ポイント以内。0.8 は 3 MCSE（約 0.6）に、
        正規近似の誤差を見込んだもの。
  (iv)  帰無a、比例、遅発、早期、交差で、RMST(3) の差の推定値の平均と真の値の差が、3 MCSE + 0.005 年以内。
  どれかが破れたら非0で終わる。
使い方: python sim_ch11.py
"""
import json
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor
from math import log

import numpy as np
from scipy.integrate import quad

import sim_ch05 as s5

HERE = pathlib.Path(__file__).resolve().parent
TAUS = (1.0, 1.5, 2.0, 2.5, 3.0)
TIMES = (1.0, 2.0)


def km(x, d):
    """各行を1標本とみて、並べた時刻、生存率（直後の値）、グリーンウッドの累積和を返す"""
    order = np.argsort(x, axis=1)
    x, d = np.take_along_axis(x, order, 1), np.take_along_axis(d, order, 1)
    n = x.shape[1]
    risk = (n - np.arange(n)).astype(float)
    s = np.cumprod(np.where(d, 1 - 1 / risk, 1.0), axis=1)
    with np.errstate(divide="ignore"):
        inc = np.where(risk > 1, 1 / (risk * np.maximum(risk - 1, 1)), 0.0)
    return x, s, np.cumsum(np.where(d, inc, 0.0), axis=1)


def at(x, s, g, t0):
    k = (x <= t0).sum(1)
    rows = np.arange(len(x))
    st = np.where(k > 0, s[rows, np.maximum(k - 1, 0)], 1.0)
    gt = np.where(k > 0, g[rows, np.maximum(k - 1, 0)], 0.0)
    return st, st ** 2 * gt


def median(x, s):
    hit = s <= 0.5 + 1e-12
    j = hit.argmax(1)
    return np.where(hit.any(1), x[np.arange(len(x)), j], np.nan)


def run(job):
    name, ss = job
    cut, h1, h2, (lo, hi) = s5.SCEN[name]
    rng = np.random.default_rng(ss)
    NG, LAM = s5.NG, s5.LAM
    rej_tau, rej_ms = np.zeros(len(TAUS)), np.zeros(len(TIMES))
    rej_max, done, diff3, med = 0, 0, [], []
    while done < s5.R:
        m = min(2500, s5.R - done)
        t0 = rng.exponential(1 / LAM, (m, NG))
        e = rng.exponential(1 / LAM, (m, NG))
        t1 = np.where(e <= h1 * cut, e / h1, cut + (e - h1 * cut) / h2)
        c0, c1 = rng.uniform(1, 4, (m, NG)), rng.uniform(lo, hi, (m, NG))
        x1, d1, x0, d0 = np.minimum(t1, c1), t1 <= c1, np.minimum(t0, c0), t0 <= c0
        z = []
        for tau in TAUS:
            s5.TAU = tau
            a1, v1, _ = s5.rmst(x1, d1)
            a0, v0, _ = s5.rmst(x0, d0)
            z.append((a1 - a0) / np.sqrt(v1 + v0))
        diff3.append(a1 - a0)  # 最後の τ は 3
        z = np.abs(np.array(z))
        rej_tau += (z > s5.Z975).sum(1)
        rej_max += (z.max(0) > s5.Z975).sum()
        k1, k0 = km(x1, d1), km(x0, d0)
        for i, t in enumerate(TIMES):
            p1, w1 = at(*k1, t)
            p0, w0 = at(*k0, t)
            rej_ms[i] += (np.abs(p1 - p0) / np.sqrt(w1 + w0) > s5.Z975).sum()
        med.append(median(k1[0], k1[1]) - median(k0[0], k0[1]))
        done += m
    diff3, med = np.concatenate(diff3), np.concatenate(med)
    return name, {
        "rmst_reject": (rej_tau / s5.R).tolist(), "max_reject": float(rej_max / s5.R),
        "milestone_reject": (rej_ms / s5.R).tolist(),
        "rmst3_mean": float(diff3.mean()), "rmst3_mcse": float(diff3.std(ddof=1) / np.sqrt(s5.R)),
        "median_mean": float(np.nanmean(med)), "median_sd": float(np.nanstd(med, ddof=1)),
        "median_undefined": float(np.isnan(med).mean())}


def true_surv(name, t):
    cut, h1, h2, _ = s5.SCEN[name]
    return s5.surv1(t, cut, h1, h2), np.exp(-s5.LAM * t)


def true_rmst_diff(name, tau):
    cut = s5.SCEN[name][0]
    pts = [cut] if cut < tau else None
    return quad(lambda t: true_surv(name, t)[0] - true_surv(name, t)[1], 0, tau, points=pts)[0]


def asymptotic_max(draws=4_000_000):
    """帰無a（両群 C~U(1,4)）での、最大値の手順の漸近的な棄却確率と相関行列"""
    lam = s5.LAM
    y = lambda s: np.exp(-lam * s) * s5.cens(s)
    psi = lambda tau, s: (np.exp(-lam * s) - np.exp(-lam * tau)) / lam

    def cov(a, b):
        top = min(a, b)
        f = lambda s: psi(a, s) * psi(b, s) * lam / y(s)
        return quad(f, 0, top, points=[1.0] if top > 1 else None)[0]

    c = np.array([[cov(a, b) for b in TAUS] for a in TAUS])
    corr = c / np.sqrt(np.outer(np.diag(c), np.diag(c)))
    z = np.random.default_rng(1).multivariate_normal(np.zeros(len(TAUS)), corr, size=draws)
    return float((np.abs(z).max(1) > s5.Z975).mean()), corr


def main():
    old = json.loads((HERE / "sim_ch05_result.json").read_text(encoding="utf-8"))["scenarios"]
    jobs = list(zip(s5.SCEN, np.random.SeedSequence(s5.SEED).spawn(len(s5.SCEN))))
    with ProcessPoolExecutor() as ex:
        res = dict(ex.map(run, jobs))
    asy, corr = asymptotic_max()
    failed = []
    print("条件     RMST(τ=1,1.5,2,2.5,3)  最大値  マイルストーン(1,2)  中央値の差 平均/SD/未定義")
    for k, r in res.items():
        print(f"{k:7s} " + " ".join(f"{100 * q:5.1f}" for q in r["rmst_reject"]) + f"  {100 * r['max_reject']:5.1f}  "
              + " ".join(f"{100 * q:5.1f}" for q in r["milestone_reject"])
              + f"  {r['median_mean']:+.3f} {r['median_sd']:.3f} {r['median_undefined']:.4f}")
        if r["rmst_reject"][-1] != old[k]["reject"][4]:
            failed.append(f"(i) {k}")
        if k.startswith("null") and not all(0.041 <= q <= 0.059 for q in r["rmst_reject"] + r["milestone_reject"]):
            failed.append(f"(ii) {k}")
        r["true_rmst3"] = true_rmst_diff(k, 3.0)
        print(f"        RMST(3) の差：真値 {r['true_rmst3']:+.4f}、平均 {r['rmst3_mean']:+.4f}（MCSE {r['rmst3_mcse']:.4f}）")
        if k != "null_b" and abs(r["rmst3_mean"] - r["true_rmst3"]) > 3 * r["rmst3_mcse"] + 0.005:
            failed.append(f"(iv) {k}")
    a = res["null_a"]["max_reject"]
    print(f"最大値の手順：帰無a {100 * a:.2f}%、漸近理論 {100 * asy:.2f}%、相関の最小 {corr.min():.3f}")
    if not (a > 0.059 and abs(a - asy) <= 0.008):
        failed.append("(iii)")
    (HERE / "sim_ch11_result.json").write_text(json.dumps(
        {"taus": TAUS, "times": TIMES, "asymptotic_max": asy, "scenarios": res}, indent=1), encoding="utf-8")
    if failed:
        sys.exit("基準を満たさない：" + "、".join(failed))
    print("基準 (i)〜(iv) を満たした")


if __name__ == "__main__":
    main()
