"""MS1-A 第4章の乱数実験：変量切片ロジスティックモデルの PQL、ラプラス近似、15点の適応ガウス・エルミート求積。

実行の前に決めたこと（結果を見て変えない）。
モデル：logit P(Y_ij=1 | b_i, x_i) = beta0 + beta1 x_i + b_i、b_i ~ N(0, sigma^2)。x_i はクラスタ単位の
  0/1（各クラスタで確率1/2）。真値 beta0=-1、beta1=1。クラスタ数 K=500、クラスタの大きさ n=2,5,20、
  sigma=1,2 の6条件。反復 500。シード 20261401（SeedSequence で条件ごとに分ける）。
理論値：各方法が K→∞ で収束する先（パターンの確率を真の値にして同じ計算をした値。limits()）。
  偏りは、データを作った真の値との差として報告する（合否には使わない）。
合格：除かなかった反復の平均と、その方法の K→∞ の値の差 <= 3*MCSE + 0.03（beta0, beta1）、
  3*MCSE + 0.05（sigma）。後ろの定数は有限の K の偏りの許容幅。
失敗の条件：(a) 発散・分離（|beta0| か |beta1| > 10、または sigma > 10）、(b) 反復計算が収束しない。
  件数を報告し、平均から除く。sigma の推定値が 0.01 未満（境界に張りつく）は失敗にせず、値のまま
  平均に入れて件数を報告する。
MCSE は平均の s/sqrt(R)。
"""
import json
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit, gammaln

BETA = (-1.0, 1.0)
KCL = 500
REPS = 500
SEED = 20261401
CONDS = [(n, s) for n in (2, 5, 20) for s in (1.0, 2.0)]
METHODS = ("PQL", "Laplace", "AGHQ15")

ZT, WT = np.polynomial.hermite_e.hermegauss(120)
WT = WT / WT.sum()


def patterns(n):
    """(x, s) の全パターン。s はクラスタ内の1の個数。"""
    x = np.repeat([0.0, 1.0], n + 1)
    s = np.tile(np.arange(n + 1, dtype=float), 2)
    return x, s


def true_probs(n, sigma, beta=BETA):
    x, s = patterns(n)
    p = expit(beta[0] + beta[1] * x[:, None] + sigma * ZT[None, :])
    logc = gammaln(n + 1) - gammaln(s + 1) - gammaln(n - s + 1)
    pr = np.exp(logc) * ((p ** s[:, None]) * ((1 - p) ** (n - s[:, None])) * WT).sum(axis=1)
    return 0.5 * pr


def mode(eta, s, n, sigma, iters=60):
    """psi'(b) = -(s - n p) + b/sigma^2 = 0 の解（安全つきニュートン法）。"""
    b = np.zeros_like(eta)
    for _ in range(iters):
        p = expit(eta + b)
        g = -(s - n * p) + b / sigma ** 2
        h = n * p * (1 - p) + 1 / sigma ** 2
        step = np.clip(g / h, -1.0, 1.0)
        b = b - step
        if np.max(np.abs(step)) < 1e-11:
            break
    return b


def loglik(theta, x, s, n, nodes, weights):
    """適応求積（nodes=[0] ならラプラス近似）による、パターンごとの対数尤度（二項係数を除く）。"""
    b0, b1, sigma = theta
    eta = b0 + b1 * x
    bh = mode(eta, s, n, sigma)
    p = expit(eta + bh)
    tau = 1 / np.sqrt(n * p * (1 - p) + 1 / sigma ** 2)
    bk = bh[:, None] + tau[:, None] * nodes[None, :]
    u = eta[:, None] + bk
    t = nodes[None, :] ** 2 / 2 + s[:, None] * u - n * np.logaddexp(0, u) - bk ** 2 / (2 * sigma ** 2)
    m = t.max(axis=1, keepdims=True)
    return np.log(tau) - np.log(sigma) + m[:, 0] + np.log((np.exp(t - m) * weights[None, :]).sum(axis=1))


Z15, W15 = np.polynomial.hermite_e.hermegauss(15)
W15 = W15 / W15.sum()
NODES = {"Laplace": (np.array([0.0]), np.array([1.0])), "AGHQ15": (Z15, W15)}


def fit_ml(freq, x, s, n, method, start=(-1.0, 1.0, 1.0)):
    """freq はパターンの相対度数。戻り値は (beta0, beta1, sigma, 収束)。"""
    nodes, weights = NODES[method]
    use = freq > 0

    def f(th):
        return -np.dot(freq[use], loglik(th, x[use], s[use], n, nodes, weights))

    r = minimize(f, np.array(start), method="L-BFGS-B", jac="3-point",
                 bounds=[(-15, 15), (-15, 15), (1e-3, 15)],
                 options={"ftol": 1e-14, "gtol": 1e-8, "maxiter": 500})
    th = r.x
    # 勾配で収束を確かめる（境界の成分は外向きの勾配を許す）
    g = np.array([(f(th + e) - f(th - e)) / 2e-5 for e in np.eye(3) * 1e-5]) if th[2] > 2e-3 else \
        np.array([(f(th + e) - f(th - e)) / 2e-5 for e in np.eye(3)[:2] * 1e-5] + [0.0])
    return th[0], th[1], th[2], bool(np.max(np.abs(g)) < 1e-4)


def fit_pql(freq, x, s, n, tol=1e-9, maxit=2000):
    """PQL。作業変量の線形混合モデル（分散成分は最尤法）を繰り返し解く。"""
    use = freq > 0
    f, x, s = freq[use], x[use], s[use]
    beta = np.zeros(2)
    b = np.zeros_like(x)
    s2 = 1.0
    g0, g1 = x == 0, x == 1
    if not (g0.any() and g1.any()):
        return np.nan, np.nan, np.nan, False
    for _ in range(maxit):
        eta = beta[0] + beta[1] * x + b
        p = expit(eta)
        w = np.maximum(p * (1 - p), 1e-12)
        ys = eta + (s / n - p) / w          # クラスタ内の作業変量の平均
        v = 1 / (n * w)

        def gls(t2):
            a = f / (t2 + v)
            m0 = np.dot(a[g0], ys[g0]) / a[g0].sum()
            m1 = np.dot(a[g1], ys[g1]) / a[g1].sum()
            return np.array([m0, m1 - m0])

        def score(t2):
            be = gls(t2)
            r = ys - be[0] - be[1] * x
            return np.dot(f, -1 / (t2 + v) + r ** 2 / (t2 + v) ** 2)

        if score(0.0) <= 0:
            s2n = 0.0
        else:
            hi = 1.0
            while score(hi) > 0:
                hi *= 2
                if hi > 1e6:
                    return np.nan, np.nan, np.inf, False
            s2n = brentq(score, 0.0, hi, xtol=1e-12)
        bn = gls(s2n)
        bb = s2n / (s2n + v) * (ys - bn[0] - bn[1] * x)
        done = max(np.max(np.abs(bn - beta)), np.max(np.abs(bb - b)), abs(s2n - s2)) < tol
        beta, b, s2 = bn, bb, s2n
        if np.max(np.abs(beta)) > 15:
            return beta[0], beta[1], np.sqrt(s2), False
        if done:
            return beta[0], beta[1], float(np.sqrt(s2)), True
    return beta[0], beta[1], float(np.sqrt(s2)), False


def fit(freq, x, s, n, method, start=(-1.0, 1.0, 1.0)):
    if method == "PQL":
        return fit_pql(freq, x, s, n)
    return fit_ml(freq, x, s, n, method, start)


def limits():
    out = {}
    for n, sg in CONDS:
        x, s = patterns(n)
        pr = true_probs(n, sg)
        out[f"{n}_{sg:g}"] = {m: fit(pr, x, s, n, m, (-1.0, 1.0, sg)) for m in METHODS}
    return out


def run_cond(args):
    (n, sg), seed = args
    rng = np.random.default_rng(seed)
    x, s = patterns(n)
    pr = true_probs(n, sg)
    pr = pr / pr.sum()
    res = {m: [] for m in METHODS}
    for _ in range(REPS):
        freq = rng.multinomial(KCL, pr) / KCL
        for m in METHODS:
            res[m].append(fit(freq, x, s, n, m, (-1.0, 1.0, sg)))
    out = {}
    for m in METHODS:
        a = np.array([r[:3] for r in res[m]], float)
        conv = np.array([r[3] for r in res[m]])
        div = ~np.isfinite(a).all(axis=1) | (np.abs(a[:, :2]) > 10).any(axis=1) | (a[:, 2] > 10)
        nonconv = ~conv & ~div
        ok = ~div & ~nonconv
        out[m] = {"mean": a[ok].mean(axis=0).tolist(),
                  "mcse": (a[ok].std(axis=0, ddof=1) / np.sqrt(ok.sum())).tolist(),
                  "diverged": int(div.sum()), "nonconverged": int(nonconv.sum()),
                  "boundary": int((ok & (a[:, 2] < 0.01)).sum()), "used": int(ok.sum())}
    return f"{n}_{sg:g}", out


def main():
    lim = limits()
    seeds = np.random.SeedSequence(SEED).spawn(len(CONDS))
    with ProcessPoolExecutor(max_workers=6) as ex:
        sim = dict(ex.map(run_cond, list(zip(CONDS, seeds))))
    allok = True
    tol = np.array([0.03, 0.03, 0.05])
    for key, d in sim.items():
        for m in METHODS:
            r = d[m]
            diff = np.abs(np.array(r["mean"]) - np.array(lim[key][m][:3]))
            r["limit"] = [float(v) for v in lim[key][m][:3]]
            r["limit_converged"] = bool(lim[key][m][3])
            r["pass"] = bool(np.all(diff <= 3 * np.array(r["mcse"]) + tol))
            allok &= r["pass"]
            print(f"n_sigma={key} {m:8s} mean={np.round(r['mean'],3)} mcse={np.round(r['mcse'],3)} "
                  f"lim={np.round(r['limit'],3)} div={r['diverged']} nonconv={r['nonconverged']} "
                  f"bound={r['boundary']} used={r['used']} pass={r['pass']}")
    path = pathlib.Path(__file__).with_name("sim_ch04_result.json")
    path.write_text(json.dumps(sim, ensure_ascii=False, indent=1), encoding="utf-8")
    print("ALL PASS" if allok else "SOME FAILED")
    return 0 if allok else 1


if __name__ == "__main__":
    sys.exit(main())
