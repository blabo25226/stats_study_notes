"""MS1-A 第5章の乱数実験：MMRM の漸近分散（命題 prop:05-info）と多重代入法の分散（congeniality の3類型）。

実行の前に決めたこと（結果を見て変えない）。シード 20261231（SeedSequence で実験ごとに分ける）。

実験A（2時点の単調欠測、MAR）
  Y1~N(0,1)、Y2=0.8*Y1+e（e~N(0,0.36)）、Y1<0 なら必ず、Y1>=0 なら確率0.2で Y2 を観測。
  K=400、反復 20000。推定量は閉じた式の mu2_hat（真値0）。
  理論値（漸近）：K*Var = 1.4768。指示を固定した値は 1.2400。
  合格：(1) |K*標本分散 - 1.4768| <= 3*MCSE + 0.01*1.4768（有限の K の分の余裕1%）。
        (2) K*標本分散 - 1.2400 > 3*MCSE。
        (3) 観測情報量の分散の K 倍の平均と 1.4768 の差が 1.4768 の1%以内。
  MCSE は K*標本分散*sqrt(2/(R-1))（正規近似）。
  失敗の条件：観測が2人未満、または S11=0。件数を報告し、集計から除く。

実験B（多重代入法。分散1は既知、各群 K=200 人、観測 100 人、p=0.5、m=5、真の群差 delta=1、反復 20000）
  欠けた値を実際に m 回引いて埋め、ルービンの規則を計算する。
  型1：両群の観測を合わせた共通の平均で代入。型2：層2（全員観測、同じ平均）と共通の平均で代入、層1の平均を推定。
  型3：参照群の平均の事後から実薬の欠けを代入。
  理論値（K 倍しない値。p=0.5、K=200、m=5）：Qbar の平均、Qbar の分散、T の期待値を本文の式から下の THEORY に置く。
  合格：Qbar の平均は理論値と 3*MCSE 以内、Qbar の分散は 3*MCSE 以内、T の平均は 3*MCSE 以内。
"""
import json
import math
import pathlib
import sys

import numpy as np

R, SEED = 20000, 20261231
ss = np.random.SeedSequence(SEED).spawn(2)
out = {"seed": SEED, "reps": R}
ok = True


def expA(rng):
    K = 400
    y1 = rng.standard_normal((R, K))
    obs = (y1 < 0) | (rng.random((R, K)) < 0.2)
    y2 = 0.8 * y1 + 0.6 * rng.standard_normal((R, K))
    c = obs.sum(1)
    m1c = (y1 * obs).sum(1) / c
    m2c = (y2 * obs).sum(1) / c
    d1 = (y1 - m1c[:, None]) * obs
    S11 = (d1 ** 2).sum(1)
    good = (c >= 2) & (S11 > 0)
    beta = (d1 * (y2 - m2c[:, None])).sum(1) / S11
    ybar = y1.mean(1)
    mu2 = m2c + beta * (ybar - m1c)
    rss = (((y2 - m2c[:, None]) - beta[:, None] * (y1 - m1c[:, None])) ** 2 * obs).sum(1)
    s11 = y1.var(axis=1)
    vobs = beta ** 2 * s11 / K + rss / c * (1 / c + (ybar - m1c) ** 2 / S11)
    mu2, vobs = mu2[good], vobs[good]
    n = good.sum()
    v = K * mu2.var(ddof=1)
    mcse = v * math.sqrt(2 / (n - 1))
    t = 1.4768
    res = dict(failures=int(R - n), emp=v, mcse=mcse, theory=t, fixed_pattern=1.24,
               mean_obsinfo=float(K * vobs.mean()), mean_mu2=float(mu2.mean()),
               se_mean=float(mu2.std() / math.sqrt(n)))
    res["pass"] = bool(abs(v - t) <= 3 * mcse + 0.01 * t and v - 1.24 > 3 * mcse
                       and abs(K * vobs.mean() - t) <= 0.01 * t)
    return res


def expB(rng):
    K, c, m, p, delta = 200, 100, 5, 0.5, 1.0
    res = {}
    types = {
        "type1": dict(mean=p * delta, var=2 * p / K + 2 * (1 - p) / K / m,
                      ET=2 / K + (1 + 1 / m) * 2 * (1 - p) / K),
        "type2": dict(mean=0.0, var=1 / K + 2 * (1 - p) / (1 + p) / K / m,
                      ET=1 / K + (1 + 1 / m) * 2 * (1 - p) / (1 + p) / K),
        "type3": dict(mean=p * delta, var=(p * (1 + p) + (1 - p) * (2 - p) / m) / K,
                      ET=(2 + (1 + 1 / m) * (1 - p) * (2 - p)) / K),
    }
    n_mis = K - c
    for name, th in types.items():
        Q = np.empty((R, m))
        chunk = 5000
        W = {"type1": 2 / K, "type2": 1 / K, "type3": 2 / K}[name]
        for s in range(0, R, chunk):
            r = min(chunk, R - s)
            if name == "type1":
                y1o = delta + rng.standard_normal((r, c))
                y0o = rng.standard_normal((r, c))
                pooled = (y1o.sum(1) + y0o.sum(1)) / (2 * c)
                for k in range(m):
                    mu = pooled + rng.standard_normal(r) / math.sqrt(2 * c)
                    i1 = mu[:, None] + rng.standard_normal((r, n_mis))
                    i0 = mu[:, None] + rng.standard_normal((r, n_mis))
                    Q[s:s + r, k] = (y1o.sum(1) + i1.sum(1) - y0o.sum(1) - i0.sum(1)) / K
            elif name == "type2":
                y1o = rng.standard_normal((r, c))
                y2 = rng.standard_normal((r, K))
                pooled = (y1o.sum(1) + y2.sum(1)) / (c + K)
                for k in range(m):
                    mu = pooled + rng.standard_normal(r) / math.sqrt(c + K)
                    imp = mu[:, None] + rng.standard_normal((r, n_mis))
                    Q[s:s + r, k] = (y1o.sum(1) + imp.sum(1)) / K
            else:
                y1o = delta + rng.standard_normal((r, c))
                y0 = rng.standard_normal((r, K))
                m0 = y0.mean(1)
                for k in range(m):
                    mu = m0 + rng.standard_normal(r) / math.sqrt(K)
                    imp = mu[:, None] + rng.standard_normal((r, n_mis))
                    Q[s:s + r, k] = (y1o.sum(1) + imp.sum(1)) / K - m0
        Qbar = Q.mean(1)
        T = W + (1 + 1 / m) * Q.var(axis=1, ddof=1)
        e = dict(mean=Qbar.mean(), var=Qbar.var(ddof=1), ET=T.mean())
        se = dict(mean=Qbar.std(ddof=1) / math.sqrt(R), var=e["var"] * math.sqrt(2 / (R - 1)),
                  ET=T.std(ddof=1) / math.sqrt(R))
        res[name] = {k: dict(emp=float(e[k]), theory=th[k], mcse=float(se[k]),
                             z=float((e[k] - th[k]) / se[k])) for k in e}
        res[name]["pass"] = bool(all(abs(e[k] - th[k]) <= 3 * se[k] for k in e))
    return res


out["A"] = expA(np.random.default_rng(ss[0]))
out["B"] = expB(np.random.default_rng(ss[1]))
ok = out["A"]["pass"] and all(v["pass"] for v in out["B"].values())
out["pass"] = bool(ok)
pathlib.Path(__file__).with_name("sim_ch05_result.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=1))
sys.exit(0 if ok else 1)
