"""第8章の数値実験。重みの推定量と、ランダム化試験の共変量調整の漸近分散を確かめる。

実行の前に固定した設計（結果を見てから変えない）。
- シード 20261231（numpy.random.SeedSequence(20261231).spawn で実験と区画ごとに系列を分ける）。
- 実験A（設計書の表の条件）：n=1000、反復1500。X1,X2 は独立な N(0,1)、
  logit e = 0.25 + 0.7 X1 - 0.2 X2^2、Y = A + X1 + X2^2 + N(0,1)。真値 1。
  推定した傾向スコアは、正しいロジスティックモデル (1, X1, X2^2) の最尤推定で、[0.005, 0.995] に切り詰める。
  共変量が有界でないので本章の定理の仮定の外であり、重みつきの推定量の4次の積率が無限大で
  標準偏差の見積もりが不安定になる。合格の基準は偏りだけにし、標準偏差は参考として報告する。
- 実験B（定理の仮定をみたす条件）：A の X1,X2 を独立な一様分布 U(-2,2) に替える。n=1000、反復4000。
- 実験C（ランダム化試験）：n=500、反復4000。A は確率 0.8 のベルヌーイ、X は N(0,1)、
  Y(1) = 2X + N(0,1)、Y(0) = N(0,1)。真値 0。無調整、交互作用なしの回帰、交互作用ありの回帰。
  理論値 n×分散 は 11.25、19.25、10.25。
合格の基準
- 偏り：|平均 - 真値| <= 4×モンテカルロ標準誤差 + 0.01（全実験）。
- 分散（実験B、C）：|n×標本分散/理論値 - 1| <= 4×se + 0.05。se = sqrt((尖度-1)/反復数)。
失敗の条件：ニュートン法が50回で収束しない、または片方の群が空。件数を数え、1件でもあれば不合格にする
（除外して数え直さない）。
"""
import json
import pathlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SEED = 20261231
CHUNK = 500


def expit(t):
    return 1.0 / (1.0 + np.exp(-t))


def fit_logit(Z, A):
    """反復ごとのロジスティック回帰。Z: (R, n, p)、A: (R, n)。"""
    R, _, p = Z.shape
    eta = np.zeros((R, p))
    done = np.zeros(R, dtype=bool)
    for _ in range(50):
        e = expit(np.einsum("rnp,rp->rn", Z, eta))
        g = np.einsum("rnp,rn->rp", Z, A - e)
        H = np.einsum("rnp,rn,rnq->rpq", Z, e * (1 - e), Z)
        step = np.linalg.solve(H, g[..., None])[..., 0]
        eta += step
        done = np.max(np.abs(step), axis=1) < 1e-8
        if done.all():
            break
    return eta, int((~done).sum())


def weights_est(A, Y, e):
    w1, w0 = A / e, (1 - A) / (1 - e)
    ht = (w1 * Y).mean(1) - (w0 * Y).mean(1)
    hj = (w1 * Y).sum(1) / w1.sum(1) - (w0 * Y).sum(1) / w0.sum(1)
    return ht, hj


def chunk_weight(args):
    ss, R, uniform = args
    rng = np.random.default_rng(ss)
    n = 1000
    if uniform:
        x1, x2 = rng.uniform(-2, 2, (2, R, n))
    else:
        x1, x2 = rng.standard_normal((2, R, n))
    e = expit(0.25 + 0.7 * x1 - 0.2 * x2 ** 2)
    A = (rng.random((R, n)) < e).astype(float)
    Y = A + x1 + x2 ** 2 + rng.standard_normal((R, n))
    Z = np.stack([np.ones_like(x1), x1, x2 ** 2], axis=2)
    eta, fail = fit_logit(Z, A)
    eh = np.clip(expit(np.einsum("rnp,rp->rn", Z, eta)), 0.005, 0.995)
    empty = int(((A.sum(1) == 0) | (A.sum(1) == n)).sum())
    a, b = weights_est(A, Y, e)
    c, d = weights_est(A, Y, eh)
    return np.stack([a, c, b, d]), fail + empty


def chunk_rct(args):
    ss, R = args
    rng = np.random.default_rng(ss)
    n, p = 500, 0.8
    X = rng.standard_normal((R, n))
    A = (rng.random((R, n)) < p).astype(float)
    Y = A * 2 * X + rng.standard_normal((R, n))
    ybar, xbar, sxx, sxy, m = {}, {}, {}, {}, {}
    for a in (0, 1):
        I = (A == a).astype(float)
        m[a] = I.sum(1)
        xbar[a] = (I * X).sum(1) / m[a]
        ybar[a] = (I * Y).sum(1) / m[a]
        sxx[a] = (I * X * X).sum(1) - m[a] * xbar[a] ** 2
        sxy[a] = (I * X * Y).sum(1) - m[a] * xbar[a] * ybar[a]
    empty = int(((m[0] < 2) | (m[1] < 2)).sum())
    unadj = ybar[1] - ybar[0]
    bc = (sxy[0] + sxy[1]) / (sxx[0] + sxx[1])
    anc = unadj - bc * (xbar[1] - xbar[0])
    xm = X.mean(1)
    lin = (ybar[1] - sxy[1] / sxx[1] * (xbar[1] - xm)) - (ybar[0] - sxy[0] / sxx[0] * (xbar[0] - xm))
    return np.stack([unadj, anc, lin]), empty


def theory(uniform):
    """V（n×分散の極限）。4つの推定量の順は HT真, HT推定, ハイエク真, ハイエク推定。"""
    if uniform:
        t, w = np.polynomial.legendre.leggauss(120)
        t, w = 2 * t, w / 2
    else:
        t, w = np.polynomial.hermite_e.hermegauss(120)
        w = w / np.sqrt(2 * np.pi)
    x1, x2 = np.meshgrid(t, t, indexing="ij")
    W = np.outer(w, w).ravel()
    x1, x2 = x1.ravel(), x2.ravel()
    e = expit(0.25 + 0.7 * x1 - 0.2 * x2 ** 2)
    m0 = x1 + x2 ** 2
    m1 = 1 + m0
    X = np.stack([np.ones_like(x1), x1, x2 ** 2], axis=1)
    info = (X * (W * e * (1 - e))[:, None]).T @ X
    psi1, psi0 = W @ m1, W @ m0
    out = []
    for shift1, shift0, ht in ((0, 0, True), (psi1, psi0, False)):
        a, b = m1 - shift1, m0 - shift0
        V = W @ ((a ** 2 + 1) / e + (b ** 2 + 1) / (1 - e)) - ((psi1 - psi0) ** 2 if ht else 0)
        C = X.T @ (W * ((1 - e) * a + e * b))
        out += [V, V - C @ np.linalg.solve(info, C)]
    return [float(v) for v in out]


def summarize(vals, truth, n, names, V, check_var):
    rows, ok = [], True
    R = vals.shape[1]
    for k, name in enumerate(names):
        v = vals[k]
        sd = v.std(ddof=1)
        mcse = sd / np.sqrt(R)
        bias = v.mean() - truth
        kurt = float(np.mean((v - v.mean()) ** 4) / v.var() ** 2)
        ratio = n * sd ** 2 / V[k]
        se = np.sqrt((kurt - 1) / R)
        pass_bias = abs(bias) <= 4 * mcse + 0.01
        pass_var = (abs(ratio - 1) <= 4 * se + 0.05) if check_var else None
        ok &= bool(pass_bias) and pass_var is not False
        rows.append(dict(name=name, bias=float(bias), mcse=float(mcse), sd=float(sd),
                         sd_theory=float(np.sqrt(V[k] / n)), n_var=float(n * sd ** 2), V=float(V[k]),
                         ratio=float(ratio), ratio_se=float(se), kurt=kurt,
                         pass_bias=bool(pass_bias), pass_var=None if pass_var is None else bool(pass_var)))
    return rows, ok


def main():
    root = np.random.SeedSequence(SEED).spawn(3)
    w_names = ["HT_true", "HT_est", "Hajek_true", "Hajek_est"]
    result, ok = {}, True
    with ProcessPoolExecutor(max_workers=4) as ex:
        for key, ss, R, uniform in (("A", root[0], 1500, False), ("B", root[1], 4000, True)):
            jobs = [(s, CHUNK, uniform) for s in ss.spawn(R // CHUNK)]
            res = list(ex.map(chunk_weight, jobs))
            vals = np.concatenate([r[0] for r in res], axis=1)
            fail = sum(r[1] for r in res)
            rows, good = summarize(vals, 1.0, 1000, w_names, theory(uniform), check_var=uniform)
            result[key] = dict(rows=rows, failures=fail)
            ok &= good and fail == 0
        res = list(ex.map(chunk_rct, [(s, CHUNK) for s in root[2].spawn(8)]))
    vals = np.concatenate([r[0] for r in res], axis=1)
    fail = sum(r[1] for r in res)
    rows, good = summarize(vals, 0.0, 500, ["unadjusted", "ancova", "lin"], [11.25, 19.25, 10.25], True)
    result["C"] = dict(rows=rows, failures=fail)
    ok &= good and fail == 0
    result["ok"] = bool(ok)
    pathlib.Path(__file__).with_name("sim_ch08_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    for key in "ABC":
        print(key, "failures", result[key]["failures"])
        for r in result[key]["rows"]:
            print(f"  {r['name']:11s} bias {r['bias']:+.4f} ({r['mcse']:.4f}) sd {r['sd']:.4f} th {r['sd_theory']:.4f} "
                  f"nvar {r['n_var']:.3f} V {r['V']:.3f} kurt {r['kurt']:.1f} {r['pass_bias']} {r['pass_var']}")
    print("OK" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
