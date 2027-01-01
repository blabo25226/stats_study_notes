"""MS1-A 第6章の乱数実験：重みつき推定方程式、MAR/MNAR の3設定、デルタ調整の分散。

実行の前に決めたこと（結果を見て変えない）。シード 20261301（SeedSequence で実験ごとに分ける）。
MCSE はモンテカルロ標準誤差。平均の MCSE は s/sqrt(R)、K*標本分散の MCSE は K*s^2*sqrt(2/(R-1))。

実験A（2時点の2値、命題の最小の例。K=2000、反復20000。人の8通りの型の人数を多項分布で引く）
  理論値：正しい重み（真値）の mu2 は K*Var=5/9。重みを推定（Y1 の群ごとの観測割合）すると K*Var=0.445556。
  対称化した重み（作業相関0.5、重みは真値）の根は (0.443233, 0.428643) に近づく（真値は 0.5, 0.5）。
  合格：K*標本分散と理論値の差 <= 3*MCSE + 理論値の1%。推定量の平均と理論値の差 <= 3*MCSE + 0.001。
  失敗の条件：ある Y1 の群で Y2 が1人も観測されない。件数を報告し、集計から除く。

実験B（MAR・MNAR の3設定。各群2000人、反復1000）
  量：完全ケースの平均差、ANCOVA の群の係数、P(R=1|Y1) を重みにした平均差（群ごとの比の形）。
  理論値は check_ch06.py の数値積分の値（下の THEORY_B）。
  合格：平均と理論値の差 <= 3*MCSE + 0.002。

実験C（デルタ調整。実薬は K=400、脱落確率 0.25、観測値 N(0,100)。対照は K=400、全員観測、N(-4,100)。
  推定量 = 実薬の観測平均 + (脱落割合)*delta - 対照の平均、delta=-20、反復20000）
  理論値：平均 4 + 0.25*(-20) = -1、K*Var = 100/0.75 + 400*0.25*0.75 + 100 = 308.333。
  合格：(1) |K*標本分散 - 308.333| <= 3*MCSE + 1%。(2) K*標本分散 - 233.333 > 3*MCSE
        （脱落割合の揺れを無視した値と区別できる）。(3) 平均の差 <= 3*MCSE + 0.01。
"""
import json
import math
import pathlib
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

SEED = 20261301
ssA, ssB, ssC = np.random.SeedSequence(SEED).spawn(3)
out = {"seed": SEED}
ok = True


def expit(x):
    return 1 / (1 + np.exp(-x))


def summary(name, x, theory_mean=None, theory_kvar=None, K=None, tol_mean=0.0):
    global ok
    R = len(x)
    res = {"mean": float(x.mean()), "mcse_mean": float(x.std(ddof=1) / math.sqrt(R))}
    if theory_mean is not None:
        res["theory_mean"] = theory_mean
        res["pass_mean"] = abs(res["mean"] - theory_mean) <= 3 * res["mcse_mean"] + tol_mean
        ok &= res["pass_mean"]
    if theory_kvar is not None:
        kv = float(K * x.var(ddof=1))
        se = kv * math.sqrt(2 / (R - 1))
        res.update(kvar=kv, mcse_kvar=se, theory_kvar=theory_kvar,
                   pass_kvar=abs(kv - theory_kvar) <= 3 * se + 0.01 * theory_kvar)
        ok &= res["pass_kvar"]
    out[name] = res
    print(name, {k: (round(v, 5) if isinstance(v, float) else v) for k, v in res.items()})
    return res


def expA():
    rng = np.random.default_rng(ssA)
    K, R = 2000, 20000
    types = [(y1, y2, r) for y1 in (0, 1) for y2 in (0, 1) for r in (0, 1)]
    lam = {1: 0.9, 0: 0.3}
    m = {1: 0.8, 0: 0.2}
    p = [0.5 * (m[a] if b else 1 - m[a]) * (lam[a] if r else 1 - lam[a]) for a, b, r in types]
    N = rng.multinomial(K, p, size=R).astype(float)
    Y1 = np.array([t[0] for t in types], float)
    Y2 = np.array([t[1] for t in types], float)
    Rr = np.array([t[2] for t in types], float)
    pi = np.where(Y1 == 1, 0.9, 0.3)
    obs1 = N @ (Rr * Y1)
    obs0 = N @ (Rr * (1 - Y1))
    good = (obs1 > 0) & (obs0 > 0)
    N = N[good]
    obs1, obs0 = obs1[good], obs0[good]
    out["A_dropped"] = int((~good).sum())
    print("A dropped", out["A_dropped"])
    known = (N @ (Rr * Y2 / pi)) / (N @ (Rr / pi))
    summary("A_known", known, 0.5, 5 / 9, K, 0.001)
    n1 = N @ Y1
    est = (n1 * (N @ (Rr * Y1 * Y2)) / obs1 + (K - n1) * (N @ (Rr * (1 - Y1) * Y2)) / obs0) / K
    summary("A_estimated", est, 0.5, 0.445556, K, 0.001)
    # 対称化：a11 mu1 + a12 mu2 = b1, a21 mu1 + a22 mu2 = b2
    al = 0.5
    w = np.where(Rr == 1, 1 / pi, 0.0)
    s = np.sqrt(w)
    a11 = N @ np.ones(8)
    a12 = -al * (N @ s)
    a22 = N @ w
    b1 = N @ (Y1 - al * s * Y2)
    b2 = N @ (-al * s * Y1 + w * Y2)
    det = a11 * a22 - a12 ** 2
    mu1 = (a22 * b1 - a12 * b2) / det
    mu2 = (a11 * b2 - a12 * b1) / det
    summary("A_sym_mu1", mu1, 0.443233, tol_mean=0.001)
    summary("A_sym_mu2", mu2, 0.428643, tol_mean=0.001)


THEORY_B = {"a": (0.193525, 0.5, 0.5), "b": (0.424869, 0.449188, 0.447832), "c": (0.557080, 0.657737, 0.672579)}
GH_x, GH_w = np.polynomial.hermite_e.hermegauss(80)
GH_w = GH_w / GH_w.sum()
MECH = {"a": (("y1", 1, 1), ("y1", 1, -1)), "b": (("y2", 0.5, 1), ("y2", 0.5, 1)),
        "c": (("y1", 0.5, 1), ("y2", 0.5, 1))}


def one_setting(args):
    key, seq = args
    rng = np.random.default_rng(seq)
    n, R, chunk = 2000, 1000, 100
    res = []
    grid = np.linspace(-7, 7, 2801)
    tables = []
    for a in (0, 1):
        var, h, g = MECH[key][a]
        if var == "y1":
            tables.append(expit(h + g * grid))
        else:
            tables.append(expit(h + g * (0.5 * a + 0.6 * grid[:, None] + 0.8 * GH_x[None, :])) @ GH_w)
    for start in range(0, R, chunk):
        stats = []
        for a in (0, 1):
            var, h, g = MECH[key][a]
            y1 = rng.standard_normal((chunk, n))
            y2 = 0.5 * a + 0.6 * y1 + 0.8 * rng.standard_normal((chunk, n))
            obs = rng.random((chunk, n)) < expit(h + g * (y1 if var == "y1" else y2))
            c = obs.sum(1)
            m1 = (y1 * obs).sum(1) / c
            m2 = (y2 * obs).sum(1) / c
            d = (y1 - m1[:, None]) * obs
            w = obs / np.interp(y1, grid, tables[a])
            stats.append((m1, m2, (d * d).sum(1), (d * (y2 - m2[:, None])).sum(1), (w * y2).sum(1) / w.sum(1)))
        beta = (stats[0][3] + stats[1][3]) / (stats[0][2] + stats[1][2])
        cc = stats[1][1] - stats[0][1]
        anc = cc - beta * (stats[1][0] - stats[0][0])
        res.append(np.stack([cc, anc, stats[1][4] - stats[0][4]]))
    return key, np.concatenate(res, axis=1)


def expB():
    with ThreadPoolExecutor(3) as ex:
        for key, x in ex.map(one_setting, zip("abc", ssB.spawn(3))):
            for i, name in enumerate(("cc", "ancova", "ipw")):
                summary(f"B_{key}_{name}", x[i], THEORY_B[key][i], tol_mean=0.002)


def expC():
    global ok
    rng = np.random.default_rng(ssC)
    K, R, d = 400, 20000, -20.0
    c = rng.binomial(K, 0.75, size=R)
    out["C_dropped"] = int((c == 0).sum())
    ybar = rng.standard_normal(R) * 10 / np.sqrt(c)
    y0 = -4 + rng.standard_normal(R) * 10 / math.sqrt(K)
    est = ybar + (K - c) / K * d - y0
    res = summary("C_delta", est, -1.0, 100 / 0.75 + 400 * 0.1875 + 100, K, 0.01)
    res["pass_distinct"] = res["kvar"] - (100 / 0.75 + 100) > 3 * res["mcse_kvar"]
    ok &= res["pass_distinct"]
    print("C distinct", res["pass_distinct"])


expA()
expB()
expC()
out["all_pass"] = bool(ok)
pathlib.Path(__file__).with_name("sim_ch06_result.json").write_text(
    json.dumps(out, indent=1, default=lambda v: bool(v)), encoding="utf-8")
print("all_pass", bool(ok))
sys.exit(0 if ok else 1)
