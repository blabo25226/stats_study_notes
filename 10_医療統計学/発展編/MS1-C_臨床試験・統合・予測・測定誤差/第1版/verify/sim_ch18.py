"""第18章の数値実験（すべて人工データ）。

実行の前に固定した設定・理論値・合格の基準（結果を見た後で変えない）
----------------------------------------------------------------
乱数      : numpy.random.SeedSequence(s).spawn で (i)〜(iv) に系列を分ける。s = 18001, 18002, 18003。
反復      : 各シードで各項目 R 回。MCSE は反復間の標準偏差 / sqrt(R)。
モデル    : Z ~ N(0,1)、X = 0.8 Z + R、R ~ N(0,1)、W_j = X + U_j、U_j ~ N(0,1)（j=1,2、独立）。
            lambda = 0.5、gamma_z = 0.8。
(i) 定理18.1: Y = 1.0 X + 0.0 Z + e、e ~ N(0,1)。n=2000、R=200。Y を (W1, Z) に回帰。
            理論値 beta_x*=0.5、beta_z*=0.4。
            合格: 各シードで |平均 - 理論値| <= 3 MCSE（2係数とも）。
(ii) 回帰較正: sigma_u^2 = mean((W1-W2)^2)/2、lambda = 1 - sigma_u^2 / (W1 の Z への回帰の残差分散)。
            説明変数は W1 だけから作る X* = fitted(W1|Z) + lambda (W1 - fitted)。n=4000、R=200。
    線形    : Y = 1.0 X + 0.5 Z + e。理論値 (1.0, 0.5)。
            合格: 較正した2係数が真値から 3 MCSE 以内。較正なしの X の係数は 3 MCSE の外。
    ロジスティック: P(Y=1) = expit(-1 + 1.0 X + 0.5 Z)。
            合格: 較正した X の係数は真値 1.0 より小さく、差が 3 MCSE を超え、
                  かつ較正なしより 1.0 に近い。
(iii) SIMEX  : Y = 1.0 X + e、X ~ N(0,1)、W = X + U。n=2000、R=100、zeta = 0,1,2、各 zeta の擬似雑音 B=50。
            理論値: 有理式の外挿 1.0、2次式の外挿 0.75、補正なし 0.5。
            合格: 有理式の外挿は 1.0 から 3 MCSE 以内。2次式の外挿は 0.75 から 3 MCSE 以内かつ 1.0 の 3 MCSE の外。
(iv) 負の対照: バークソン誤差。W ~ N(0,1)、X = W + U、U ~ N(0,1)、Y = 1.0 X + e。n=2000、R=200。
            合格: 補正なしの傾きが 1.0 から 3 MCSE 以内。
失敗の条件: lambda の推定値が 0 以下、IRLS が 50 回で収束しない（最大更新量 >= 1e-8）、
            有理式の当てはめで傾き 1/a が 0 以下になった反復。件数を報告し、1件でもあれば不合格とする。
"""
from __future__ import annotations

import json
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SEEDS = (18001, 18002, 18003)
HERE = pathlib.Path(__file__).resolve().parent


def ols(cols, y):
    """cols: list of (R,n)。切片つき最小二乗。返り値 (R, 1+len(cols))。"""
    D = np.stack([np.ones_like(y), *cols], axis=2)
    A = np.einsum("rni,rnj->rij", D, D)
    b = np.einsum("rni,rn->ri", D, y)
    return np.linalg.solve(A, b[..., None])[..., 0]


def logistic(cols, y):
    D = np.stack([np.ones_like(y), *cols], axis=2)
    beta = np.zeros((y.shape[0], D.shape[2]))
    for _ in range(50):
        p = 1.0 / (1.0 + np.exp(-np.einsum("rni,ri->rn", D, beta)))
        g = np.einsum("rni,rn->ri", D, y - p)
        H = np.einsum("rni,rn,rnj->rij", D, p * (1 - p), D, optimize=True)
        step = np.linalg.solve(H, g[..., None])[..., 0]
        beta += step
        if np.abs(step).max() < 1e-8:
            break
    return beta, int((np.abs(step).max(axis=1) >= 1e-8).sum())


def summary(v):
    v = np.asarray(v)
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(v.size))


def xz(rng, R, n):
    Z = rng.standard_normal((R, n))
    X = 0.8 * Z + rng.standard_normal((R, n))
    return X, Z


def exp_thm(rng):
    R, n = 200, 2000
    X, Z = xz(rng, R, n)
    W = X + rng.standard_normal((R, n))
    Y = 1.0 * X + rng.standard_normal((R, n))
    b = ols([W, Z], Y)
    return {"bx": summary(b[:, 1]), "bz": summary(b[:, 2])}, 0


def calibrate(W1, W2, Z):
    n = W1.shape[1]
    su2 = ((W1 - W2) ** 2).mean(axis=1) / 2
    a = ols([Z], W1)
    fit = a[:, :1] + a[:, 1:2] * Z
    s2 = ((W1 - fit) ** 2).sum(axis=1) / (n - 2)
    lam = 1 - su2 / s2
    return fit + lam[:, None] * (W1 - fit), int((lam <= 0).sum())


def exp_rc(rng):
    R, n, chunk = 200, 4000, 50
    keys = ("lin_naive_x", "lin_rc_x", "lin_rc_z", "log_naive_x", "log_rc_x", "log_rc_z")
    store = {k: [] for k in keys}
    fail = 0
    for _ in range(R // chunk):
        X, Z = xz(rng, chunk, n)
        W1 = X + rng.standard_normal((chunk, n))
        W2 = X + rng.standard_normal((chunk, n))
        Xs, f = calibrate(W1, W2, Z)
        fail += f
        Y = X + 0.5 * Z + rng.standard_normal((chunk, n))
        store["lin_naive_x"] += list(ols([W1, Z], Y)[:, 1])
        b = ols([Xs, Z], Y)
        store["lin_rc_x"] += list(b[:, 1])
        store["lin_rc_z"] += list(b[:, 2])
        p = 1.0 / (1.0 + np.exp(-(-1 + X + 0.5 * Z)))
        Yb = (rng.random((chunk, n)) < p).astype(float)
        bn, f1 = logistic([W1, Z], Yb)
        bc, f2 = logistic([Xs, Z], Yb)
        fail += f1 + f2
        store["log_naive_x"] += list(bn[:, 1])
        store["log_rc_x"] += list(bc[:, 1])
        store["log_rc_z"] += list(bc[:, 2])
    return {k: summary(v) for k, v in store.items()}, fail


def exp_simex(rng):
    R, n, B = 100, 2000, 50
    zetas = (0.0, 1.0, 2.0)
    naive, rat, quad = [], [], []
    fail = 0
    for _ in range(R):
        X = rng.standard_normal(n)
        W = X + rng.standard_normal(n)
        Y = X + rng.standard_normal(n)
        yc = Y - Y.mean()
        bs = []
        for z in zetas:
            if z == 0:
                Wz = W[None, :]
            else:
                Wz = W + np.sqrt(z) * rng.standard_normal((B, n))
            wc = Wz - Wz.mean(axis=1, keepdims=True)
            bs.append(float(((wc @ yc) / (wc * wc).sum(axis=1)).mean()))
        b0, b1, b2 = bs
        naive.append(b0)
        quad.append(3 * b0 - 3 * b1 + b2)
        # 1/b = (c + zeta)/a を3点に最小二乗で当てはめる
        slope, inter = np.polyfit(zetas, 1 / np.array(bs), 1)
        if slope <= 0:
            fail += 1
        rat.append(1 / (inter - slope))
    return {"naive": summary(naive), "quad": summary(quad), "rational": summary(rat)}, fail


def exp_berkson(rng):
    R, n = 200, 2000
    W = rng.standard_normal((R, n))
    X = W + rng.standard_normal((R, n))
    Y = X + rng.standard_normal((R, n))
    return {"naive": summary(ols([W], Y)[:, 1])}, 0


def run_seed(seed):
    ss = np.random.SeedSequence(seed).spawn(4)
    out, fails = {}, {}
    for name, fn, s in zip(("thm", "rc", "simex", "berkson"),
                           (exp_thm, exp_rc, exp_simex, exp_berkson), ss):
        out[name], fails[name] = fn(np.random.default_rng(s))
    return seed, out, fails


def judge(out):
    def near(pair, t):
        return abs(pair[0] - t) <= 3 * pair[1]
    t, r, s, b = out["thm"], out["rc"], out["simex"], out["berkson"]
    return {
        "i_thm": near(t["bx"], 0.5) and near(t["bz"], 0.4),
        "ii_linear": near(r["lin_rc_x"], 1.0) and near(r["lin_rc_z"], 0.5) and not near(r["lin_naive_x"], 1.0),
        "ii_logistic": (r["log_rc_x"][0] < 1.0 and not near(r["log_rc_x"], 1.0)
                        and abs(r["log_rc_x"][0] - 1) < abs(r["log_naive_x"][0] - 1)),
        "iii_simex": near(s["rational"], 1.0) and near(s["quad"], 0.75) and not near(s["quad"], 1.0),
        "iv_berkson": near(b["naive"], 1.0),
    }


def main():
    with ProcessPoolExecutor(max_workers=3) as ex:
        results = list(ex.map(run_seed, SEEDS))
    record, ok = {}, True
    for seed, out, fails in results:
        verdict = judge(out)
        record[seed] = {"estimates": out, "failures": fails, "verdict": verdict}
        print("seed", seed, "failures", fails)
        for k, v in out.items():
            print(" ", k, {kk: (round(a, 4), round(c, 4)) for kk, (a, c) in v.items()})
        print("  verdict", verdict)
        ok = ok and all(verdict.values()) and not any(fails.values())
    (HERE / "sim_ch18_result.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    print("ALL PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
