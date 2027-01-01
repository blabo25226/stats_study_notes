"""第7章の数値実験。ECE の偏りと、再較正の方法の比較。

目的と理論値
  (E) 完全に較正された予測でも ECE の推定値の平均は正（定理 thm:07-ece）。
      Q が 0.05, 0.15, ..., 0.95 を等確率でとり、幅 0.1 の10区分なら、二項分布の厳密計算で
      E[ECE] = 0.100325（n=100）, 0.031624（n=1000）（check_ch07.py で計算）。
  (R) 真の確率 eta = sigma(z*)、z* ~ N(0, 1.5^2)。式の出力は
      場面A: z = 2 z*（温度の変換の族に真の確率が入る。T=2）
      場面B: z = 2 z* + 1.5（温度の族に入らない。切片が要る）
      較正用 n_cal 件で、温度・切片と傾き・単調回帰を当てはめ、
      固定した評価用の z* 20000点で、超過ブライアー E(p - eta)^2 と AUC の変化を測る。

合否の基準（実行の前に固定。結果を見て変えない）
  E1: 2つの n で |平均 - 理論値| <= 4 SE。
  E2: Q が一様分布 U(0,1) の場合は、n=100 の平均が 0.10±0.005、n=1000 が 0.03±0.003。
  R1: 場面A の n_cal = 100, 1000, 5000 すべてで、超過ブライアーの対応のある差
      （温度 - 単調回帰）が負で、大きさが 4 SE を超える。
  R2: 場面B の n_cal = 5000 で、差（単調回帰 - 温度）が負で、大きさが 4 SE を超える。
  R3: n_cal = 5000 の切片と傾きの超過ブライアーの平均が、両場面で 0.001 未満。
  R4: 温度の傾きが正の回では AUC の変化の絶対値が 1e-12 未満。
      単調回帰の AUC の変化の平均は負。
失敗条件（実験で見せる）: 場面B で温度の変換は n_cal を増やしても超過が残る。
  単調回帰は評価点に 0 や 1 の確率を与えうる（対数損失が無限大になる）。

シード: SeedSequence(20270107) から3本の独立な流れ。反復は、ECE が1本あたり4000回、
再較正が1本あたり200回。
"""
import platform
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy

SEED = 20270107
EXACT = {100: 0.100325, 1000: 0.031624}


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def ece_batch(q, y, M=10):
    """q, y: (反復, n)。区分ごとの |sum(y-q)| を足して n で割る。"""
    R, n = q.shape
    b = np.minimum((q * M).astype(int), M - 1) + M * np.arange(R)[:, None]
    d = np.bincount(b.ravel(), weights=(y - q).ravel(), minlength=R * M)
    return np.abs(d.reshape(R, M)).sum(axis=1) / n


def run_ece(args):
    ss, n, kind = args
    rng = np.random.default_rng(ss)
    out = []
    for _ in range(8):
        if kind == "disc":
            q = (rng.integers(0, 10, size=(500, n)) + 0.5) / 10
        else:
            q = rng.random((500, n))
        y = (rng.random((500, n)) < q).astype(float)
        out.append(ece_batch(q, y))
    return np.concatenate(out)


def fit_logistic(X, y, iters=60):
    """切片の有無は X で決める。ニュートン法と step の半減。"""
    b = np.zeros(X.shape[1])

    def ll(b):
        e = X @ b
        return float(np.sum(y * e - np.logaddexp(0, e)))

    cur = ll(b)
    for _ in range(iters):
        p = sig(X @ b)
        g = X.T @ (y - p)
        H = (X * (p * (1 - p))[:, None]).T @ X
        step = np.linalg.solve(H + 1e-12 * np.eye(len(b)), g)
        t = 1.0
        while ll(b + t * step) < cur - 1e-12 and t > 1e-8:
            t /= 2
        b = b + t * step
        cur = ll(b)
        if np.max(np.abs(t * step)) < 1e-10:
            break
    return b


def pava(y, w):
    """重み w、値 y の非減少な最小二乗解。"""
    vals, wts, lens = [], [], []
    for yi, wi in zip(y.tolist(), w.tolist()):
        v, ww, ln = yi, wi, 1
        while vals and vals[-1] > v:
            pv, pw, pl = vals.pop(), wts.pop(), lens.pop()
            v = (pv * pw + v * ww) / (pw + ww)
            ww += pw
            ln += pl
        vals.append(v)
        wts.append(ww)
        lens.append(ln)
    return np.repeat(vals, lens)


def auc_weighted(score, eta):
    """評価点の x を固定し、y の平均をとった AUC（同点は半分）。"""
    order = np.argsort(score, kind="stable")
    s = score[order]
    pos = eta[order]
    neg = 1 - pos
    start = np.r_[True, s[1:] != s[:-1]]
    grp = np.cumsum(start) - 1
    P = np.bincount(grp, weights=pos)
    N = np.bincount(grp, weights=neg)
    below = np.cumsum(N) - N
    # 同じ点の陽性と陰性の組（自分どうし）は除く
    self_pairs = np.sum(pos * neg)
    num = np.sum(P * (below + N / 2)) - self_pairs / 2
    den = pos.sum() * neg.sum() - self_pairs
    return num / den


def run_recal(args):
    ss, scen, ncal, test_z = args
    rng = np.random.default_rng(ss)
    shift = 0.0 if scen == "A" else 1.5
    eta = sig(test_z)
    z_test = 2 * test_z + shift
    base_auc = auc_weighted(z_test, eta)
    rows = []
    for _ in range(200):
        zs = rng.normal(0, 1.5, ncal)
        y = (rng.random(ncal) < sig(zs)).astype(float)
        z = 2 * zs + shift
        beta = fit_logistic(z[:, None], y)[0]
        ab = fit_logistic(np.column_stack([np.ones(ncal), z]), y)
        o = np.argsort(z)
        m = pava(y[o], np.ones(ncal))
        idx = np.clip(np.searchsorted(z[o], z_test, side="right") - 1, 0, ncal - 1)
        p_iso = m[idx]
        p_t = sig(beta * z_test)
        p_s = sig(ab[0] + ab[1] * z_test)
        rows.append([
            np.mean((p_t - eta) ** 2),
            np.mean((p_s - eta) ** 2),
            np.mean((p_iso - eta) ** 2),
            auc_weighted(p_t, eta) - base_auc,
            auc_weighted(p_iso, eta) - base_auc,
            np.mean((p_iso <= 0) | (p_iso >= 1)),
            beta,
        ])
    return np.array(rows)


def mean_se(x):
    x = np.asarray(x)
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))


def main():
    print("python", platform.python_version(), "numpy", np.__version__, "scipy", scipy.__version__)
    root = np.random.SeedSequence(SEED)
    ss_test, ss_ece, ss_rec = root.spawn(3)
    test_z = np.random.default_rng(ss_test).normal(0, 1.5, 20000)
    ok = True

    def check(name, cond):
        nonlocal ok
        print(("PASS " if cond else "FAIL ") + name)
        ok = ok and bool(cond)

    streams = ss_ece.spawn(3)
    conds = [(n, k) for n in (100, 1000) for k in ("disc", "unif")]
    subs = [s.spawn(len(conds)) for s in streams]
    jobs = [(subs[r][i], n, k) for i, (n, k) in enumerate(conds) for r in range(3)]
    rstreams = ss_rec.spawn(3)
    rconds = [(s, n) for s in "AB" for n in (100, 1000, 5000)]
    rsubs = [s.spawn(len(rconds)) for s in rstreams]
    rjobs = [(rsubs[r][i], s, n, test_z) for i, (s, n) in enumerate(rconds) for r in range(3)]
    with ProcessPoolExecutor() as ex:
        eres = list(ex.map(run_ece, jobs))
        rres = list(ex.map(run_recal, rjobs))

    print("--- ECE")
    for i, (n, k) in enumerate(conds):
        x = np.concatenate(eres[3 * i:3 * i + 3])
        m, se = mean_se(x)
        print(f"n={n} {k}: mean={m:.5f} se={se:.5f} min={x.min():.5f}")
        if k == "disc":
            check(f"E1 n={n}", abs(m - EXACT[n]) <= 4 * se)
        else:
            tgt, tol = (0.10, 0.005) if n == 100 else (0.03, 0.003)
            check(f"E2 n={n}", abs(m - tgt) <= tol)

    print("--- recalibration")
    for i, (s, n) in enumerate(rconds):
        x = np.vstack(rres[3 * i:3 * i + 3])
        t, sl, iso = (mean_se(x[:, j]) for j in range(3))
        d, dse = mean_se(x[:, 0] - x[:, 2])
        dauc = mean_se(x[:, 4])
        print(f"{s} n={n}: temp={t[0]:.5f}({t[1]:.5f}) slope={sl[0]:.5f}({sl[1]:.5f}) "
              f"iso={iso[0]:.5f}({iso[1]:.5f}) temp-iso={d:.5f}({dse:.5f}) "
              f"dAUC_iso={dauc[0]:.5f}({dauc[1]:.5f}) frac01={x[:,5].mean():.4f} "
              f"beta={x[:,6].mean():.4f} min_beta={x[:,6].min():.3f}")
        if s == "A":
            check(f"R1 n={n}", d < 0 and abs(d) > 4 * dse)
        if s == "B" and n == 5000:
            check("R2", d > 0 and abs(d) > 4 * dse)
        if n == 5000:
            check(f"R3 {s}", sl[0] < 0.001)
        pos = x[:, 6] > 0
        check(f"R4 {s} n={n}", np.max(np.abs(x[pos, 3])) < 1e-12 and dauc[0] < 0)
    print("ALL PASS" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
