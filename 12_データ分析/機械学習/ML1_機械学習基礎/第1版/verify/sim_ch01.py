"""ML1 第1章の乱数実験（定理の根拠ではなく、誤りを見つけるための検査）。

実行前に固定した設定（結果を見て変えない）
  シード: 独立な3個 [20261226, 7, 12345]。各シードから SeedSequence.spawn で実験ごとの流れを作る。
  実験1（固定した説明変数の楽観, 定理: 固定設計）
        n=30, p=5（切片を含む）, sigma=1.5, mu は線形でない関数。反復 200000。
        比べる量: T の平均, 標本内予測誤差の平均, 対応のある差 (Err - T)。理論値は
        |(I-H)mu|^2/n + sigma^2(1 -+ p/n), 差 2 sigma^2 p/n。
  実験2（無作為な説明変数, 定理: 無作為設計）
        n=20, p=5, Sigma は相関 0.5 の等相関, sigma=1。新しい点は各反復で1点。反復 200000。
        理論値 Err_out = sigma^2 (1 + p/(n-p-1)), E T = sigma^2 (1 - p/n)。
  実験3（切片あり, 演習C2(4)） n=20, p=5（切片を含む。説明変数は q=p-1=4 個）, 反復 200000。理論値 sigma^2 (1+1/n)(n-2)/(n-p-1)。
  実験4（2次の真と直線, 例題） sigma^2=1/4, 雑音は正規, n=2, 反復 400000。
        理論値 E R = 22/27 + 43/72（新しい x の3点と新しい雑音は解析的に平均）。
  合否: |推定 - 理論| <= z SE（z は両側確率 0.005/k, k は比べる量の総数）かつ SE <= 0.02 |理論|。
  失敗条件: どれか1つでも外れたら非0で終了。系統誤差の許容幅は 0（理論値は厳密）。
  理論の仮定を外した設定: 実験1b 誤差が全成分共通（相関1）では差が 2 sigma^2 となり 2 sigma^2 p/n から外れることを確認。
所要は約1分以内。
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import norm

SEEDS = [20261226, 7, 12345]
REPS = 200_000
CHUNK = 20_000


def stats(x):
    x = np.asarray(x)
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))


def exp1(rng, corr=False):
    n, p, sig = 30, 5, 1.5
    t = np.linspace(-1, 1, n)
    X = np.column_stack([np.ones(n)] + [np.cos((k + 1) * t * 2.1) for k in range(p - 1)])
    H = X @ np.linalg.solve(X.T @ X, X.T)
    mu = np.exp(t) + t ** 3
    T, E = [], []
    for _ in range(REPS // CHUNK):
        if corr:
            e1 = sig * rng.standard_normal((CHUNK, 1)) * np.ones(n)
            e2 = sig * rng.standard_normal((CHUNK, 1)) * np.ones(n)
        else:
            e1 = sig * rng.standard_normal((CHUNK, n))
            e2 = sig * rng.standard_normal((CHUNK, n))
        y = mu + e1
        fit = y @ H
        T.append(((y - fit) ** 2).mean(1))
        E.append(((mu + e2 - fit) ** 2).mean(1))
    T, E = np.concatenate(T), np.concatenate(E)
    bias = np.sum(((np.eye(n) - H) @ mu) ** 2) / n
    th = (bias + sig ** 2 * (1 - p / n), bias + sig ** 2 * (1 + p / n), 2 * sig ** 2 * p / n)
    return [("T", *stats(T), th[0]), ("Err_in", *stats(E), th[1]), ("diff", *stats(E - T), th[2])]


def exp23(rng, intercept):
    n, sig = 20, 1.0
    q = 4 if intercept else 5
    Sig = 0.5 * np.eye(q) + 0.5
    L = np.linalg.cholesky(Sig)
    beta = np.arange(1, q + 1) / q
    nu = np.linspace(1, 2, q) if intercept else np.zeros(q)
    T, E = [], []
    for _ in range(REPS // CHUNK):
        Z = nu + rng.standard_normal((CHUNK, n, q)) @ L.T
        z0 = nu + rng.standard_normal((CHUNK, q)) @ L.T
        e = sig * rng.standard_normal((CHUNK, n))
        e0 = sig * rng.standard_normal(CHUNK)
        a = 0.7 if intercept else 0.0
        y = a + Z @ beta + e
        y0 = a + z0 @ beta + e0
        if intercept:
            X = np.concatenate([np.ones((CHUNK, n, 1)), Z], axis=2)
            x0 = np.concatenate([np.ones((CHUNK, 1)), z0], axis=1)
        else:
            X, x0 = Z, z0
        XtX = np.swapaxes(X, 1, 2) @ X
        b = np.linalg.solve(XtX, np.swapaxes(X, 1, 2) @ y[..., None])[..., 0]
        T.append(((y - np.einsum("rij,rj->ri", X, b)) ** 2).mean(1))
        E.append((y0 - np.einsum("rj,rj->r", x0, b)) ** 2)
    T, E = np.concatenate(T), np.concatenate(E)
    if intercept:
        return [("Err_out(int)", *stats(E), sig ** 2 * (1 + 1 / n) * (n - 2) / (n - q - 2))]
    return [("Err_out", *stats(E), sig ** 2 * (1 + q / (n - q - 1))),
            ("T_rand", *stats(T), sig ** 2 * (1 - q / n))]


def exp4(rng):
    s2, R = 0.25, 400_000
    X = np.array([-1.0, 0.0, 1.0])
    xs = X[rng.integers(0, 3, (R, 2))]
    ys = xs ** 2 + np.sqrt(s2) * rng.standard_normal((R, 2))
    same = xs[:, 0] == xs[:, 1]
    dx = np.where(same, 1.0, xs[:, 1] - xs[:, 0])
    b = np.where(same, 0.0, (ys[:, 1] - ys[:, 0]) / dx)
    a = np.where(same, ys.mean(1), ys[:, 0] - b * xs[:, 0])
    risk = s2 + ((a[:, None] + b[:, None] * X - X ** 2) ** 2).mean(1)
    return [("E_R_fit", *stats(risk), 22 / 27 + 43 / 18 * s2)]


def one_seed(seed):
    ch = np.random.SeedSequence(seed).spawn(5)
    rng = [np.random.default_rng(c) for c in ch]
    out = exp1(rng[0]) + exp23(rng[1], False) + exp23(rng[2], True) + exp4(rng[3])
    broken = exp1(rng[4], corr=True)
    return seed, out, broken


def main():
    print("numpy", np.__version__)
    with ProcessPoolExecutor(max_workers=3) as ex:
        results = list(ex.map(one_seed, SEEDS))
    k = sum(len(o) for _, o, _ in results)
    z = norm.ppf(1 - 0.005 / k / 2)
    ok = True
    print(f"comparisons k={k}, z={z:.3f}")
    for seed, out, broken in results:
        for name, m, se, th in out:
            dev = abs(m - th) / se
            res = se <= 0.02 * abs(th)
            passed = dev <= z and res
            ok &= passed
            print(f"seed={seed} {name:13s} est={m:.5f} SE={se:.5f} theory={th:.5f} dev={dev:.2f}SE "
                  f"{'OK' if passed else 'NG'}")
        name, m, se, th = broken[2]
        sig, p, n = 1.5, 5, 30
        off = abs(m - th) / se > z and abs(m - 2 * sig ** 2) / se <= z
        ok &= off
        print(f"seed={seed} broken(corr) diff={m:.4f} SE={se:.4f} 2s^2p/n={th:.4f} 2s^2={2*sig**2:.4f} "
              f"{'OK' if off else 'NG'}")
    print("sim_ch01:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
