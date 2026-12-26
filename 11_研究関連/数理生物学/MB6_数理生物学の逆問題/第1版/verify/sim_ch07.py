"""第7章の数値実験：積分観測を点の観測とみなす尤度と、正しい尤度の比較。

目的
  実験1（ブラウン運動の区間平均）：増分を独立な正規とみなす尤度と、MA(1)の正しい尤度（PR9 命題6.4）で、
    s=sigma^2 の推定値の平均と95%区間の被覆率を比べる。
  実験2（定常OU過程の区間平均）：区間平均をAR(1)の点の観測とみなす当てはめと、
    カルマンフィルタの正しい尤度（PR9 命題6.14、ノイズなし）で、theta の推定値と95%区間の被覆率を比べる。
  失敗条件の実験（実験1b）：真の露光幅が Delta/2 なのに、正しい尤度の側が Delta と仮定する。

実行前に固定した設定（結果を見て変えない）
  実験1: s=1, Delta=1, n=100, 反復 R=20000。種 101, 202, 303（SeedSequence の独立な流れ）。
  実験2: theta=1, sigma^2=2, Delta=0.5, n=1000, 反復 R=1000。種 11, 22, 33。
    正しい尤度は (log theta, log sigma^2) について数値微分のニュートン法で最大化し、
    区間は log theta のワルド型（観測情報行列）。AR(1)は切片なしの回帰、区間は
    phi_hat +- 1.96 sqrt((1-phi_hat^2)/n) を theta に変換する。
合否の基準（3つの種のすべてで）
  初めの版は理論値との比較を 4SE にしていた。独立検証の後（結果を見た後）に、設計書の 3SE にそろえ、
  隣り合う増分の相関 1/4 の集計と、実験2を n=4000 にした実験2c を加えた。
  実験1: 正しい区間の被覆率が 0.95 +- 3SE。点の観測の区間の被覆率が 0.5 未満。
         点の観測の推定値の平均が 2/3 +- 3SE、正しい推定値の平均が 1 +- 3SE。
         隣り合う増分の相関（反復をまとめた比）が 1/4 +- 3SE。
         点の観測の推定値の分散が (9n-1)/(9n^2) の 1 +- 0.05 倍。
  実験2: AR(1)の theta の平均が、PR9 定理6.10 の極限 theta_a から 0.02 以内。その区間の被覆率が 0.2 未満。
         正しい推定の収束した割合が 0.99 以上、収束したものの被覆率が 0.95 +- 3SE、theta の平均が 1 +- 0.05。
         theta の平均と 1 の差が 3SE を超える場合は、最尤推定量の有限標本の偏りかを実験2cで調べる。
  実験2c: n=4000（ほかは実験2と同じ）。theta の平均が 1 +- 3SE。
  実験1b: 基準は置かず、偏りと被覆率を報告する（理論値 E[s_hat]/s は計算して並べる）。
失敗条件
  いずれかの基準を満たさなければ非0で終了する。
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import scipy
from scipy.stats import chi2

print("numpy", np.__version__, "scipy", scipy.__version__, "python", sys.version.split()[0])

# ---------- 実験1 ----------
N1, R1, S1 = 100, 20_000, (101, 202, 303)


def bm_increments(rng, n, R, w):
    """X=W (s=1), Delta=1, 露光幅 w。区間 [i-w, i] の平均の増分 D_1..D_n。"""
    m = n + 1
    # 1区間を、露光していない長さ 1-w と露光 w に分けて厳密に生成する
    gap = np.sqrt(1 - w) * rng.standard_normal((R, m))
    dW = np.sqrt(w) * rng.standard_normal((R, m))
    # 露光中の (W の増分, 区間平均 - 始点) の同時分布: Var avg = w/3, Cov = w/2
    avg = dW / 2 + np.sqrt(w / 12) * rng.standard_normal((R, m))
    start = np.cumsum(gap + dW, axis=1) - dW
    Y = start + avg
    return np.diff(Y, axis=1)


def exp1(seed, w):
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    D = bm_increments(rng, N1, R1, w)
    M = (2 / 3) * np.eye(N1) + (1 / 6) * (np.eye(N1, k=1) + np.eye(N1, k=-1))
    Minv = np.linalg.inv(M)
    s_naive = np.sum(D * D, axis=1) / N1
    cross = np.sum(D[:, 1:] * D[:, :-1], axis=1) / (N1 - 1)
    corr = cross.mean() / s_naive.mean()
    se_corr = (cross - corr * s_naive).std(ddof=1) / np.sqrt(R1) / s_naive.mean()
    s_ml = np.einsum("ri,ij,rj->r", D, Minv, D) / N1
    lo, hi = N1 / chi2.ppf(0.975, N1), N1 / chi2.ppf(0.025, N1)
    cov = lambda s: np.mean((s * lo <= 1) & (1 <= s * hi))
    return dict(corr=corr, se_corr=se_corr, m_naive=s_naive.mean(), v_naive=s_naive.var(ddof=1), m_ml=s_ml.mean(),
                se_naive=s_naive.std(ddof=1) / np.sqrt(R1), se_ml=s_ml.std(ddof=1) / np.sqrt(R1),
                c_naive=cov(s_naive), c_ml=cov(s_ml))


# ---------- 実験2 ----------
TH, SIG2, DT, N2, R2, S2 = 1.0, 2.0, 0.5, 1000, 1000, (11, 22, 33)


def step_cov(th, s2, dt):
    ph = np.exp(-th * dt)
    qxx = s2 * (1 - ph**2) / (2 * th)
    qxj = s2 * (1 - ph) ** 2 / (2 * th**2)
    qjj = s2 / th**2 * (dt - 2 * (1 - ph) / th + (1 - ph**2) / (2 * th))
    return ph, (1 - ph) / th, qxx, qxj, qjj


def simulate(rng, n):
    ph, h, qxx, qxj, qjj = step_cov(TH, SIG2, DT)
    L = np.linalg.cholesky(np.array([[qxx, qxj], [qxj, qjj]]))
    x = np.sqrt(SIG2 / (2 * TH)) * rng.standard_normal(R2)
    Z = np.empty((R2, n))
    for i in range(n):
        e = L @ rng.standard_normal((2, R2))
        Z[:, i] = (h * x + e[1]) / DT
        x = ph * x + e[0]
    return Z


def kalman_loglik(p, Z):
    """p: (R,2) = (log theta, log sigma^2)。戻り値 (R,)。"""
    th, s2 = np.exp(p[:, 0]), np.exp(p[:, 1])
    ph, h, qxx, qxj, qjj = step_cov(th, s2, DT)
    m = np.zeros(len(th))
    P = s2 / (2 * th)
    ll = np.zeros(len(th))
    for i in range(Z.shape[1]):
        S = (h * h * P + qjj) / DT**2
        K = (ph * h * P + qxj) / (DT * S)
        v = Z[:, i] - h * m / DT
        ll += -0.5 * (np.log(2 * np.pi * S) + v * v / S)
        m = ph * m + K * v
        P = ph**2 * P + qxx - K * K * S
    return ll


def derivs(p, Z, e=1e-4):
    f0 = kalman_loglik(p, Z)
    f = {}
    for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1)):
        f[a, b] = kalman_loglik(p + e * np.array([a, b]), Z)
    g = np.stack([(f[1, 0] - f[-1, 0]) / (2 * e), (f[0, 1] - f[0, -1]) / (2 * e)], axis=1)
    haa = (f[1, 0] - 2 * f0 + f[-1, 0]) / e**2
    hbb = (f[0, 1] - 2 * f0 + f[0, -1]) / e**2
    hab = (f[1, 1] + f[-1, -1] - f[1, 0] - f[-1, 0] - f[0, 1] - f[0, -1] + 2 * f0) / (2 * e**2)
    H = np.stack([np.stack([haa, hab], 1), np.stack([hab, hbb], 1)], 1)
    return g, H


def exp2(seed, n_obs=N2):
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    Z = simulate(rng, n_obs)
    # 点の観測とみなす AR(1)
    ph = np.sum(Z[:, 1:] * Z[:, :-1], 1) / np.sum(Z[:, :-1] ** 2, 1)
    n = n_obs - 1
    half = 1.96 * np.sqrt((1 - ph**2) / n)
    th_w = -np.log(ph) / DT
    cov_w = np.mean((-np.log(ph + half) / DT <= TH) & (TH <= -np.log(ph - half) / DT))
    # 正しい尤度（ニュートン法）。初期値は点の観測の当てはめを 1.5 倍する
    p = np.stack([np.log(th_w * 1.5), np.log(3.0 * th_w * np.mean(Z**2, 1))], axis=1)
    for _ in range(12):
        g, H = derivs(p, Z)
        det = H[:, 0, 0] * H[:, 1, 1] - H[:, 0, 1] ** 2
        step = np.stack([(H[:, 1, 1] * g[:, 0] - H[:, 0, 1] * g[:, 1]) / det,
                         (H[:, 0, 0] * g[:, 1] - H[:, 0, 1] * g[:, 0]) / det], 1)
        bad = ~((det > 0) & (H[:, 0, 0] < 0))
        step[bad] = -g[bad] / n_obs
        p = p - np.clip(step, -0.5, 0.5)
    g, H = derivs(p, Z)
    det = H[:, 0, 0] * H[:, 1, 1] - H[:, 0, 1] ** 2
    ok = (det > 0) & (H[:, 0, 0] < 0) & (np.abs(g).max(1) < 0.05)
    se = np.sqrt(-H[:, 1, 1] / det)
    cov = np.mean(np.abs(p[ok, 0] - np.log(TH)) <= 1.96 * se[ok])
    th_c = np.exp(p[ok, 0])
    return dict(m_w=th_w.mean(), se_w=th_w.std(ddof=1) / np.sqrt(R2), c_w=cov_w,
                m_c=th_c.mean(), se_c=th_c.std(ddof=1) / np.sqrt(ok.sum()), c_c=cov, ok=ok.mean())


def main():
    fail = []
    with ProcessPoolExecutor(6) as ex:
        a = list(ex.map(partial(exp1, w=1.0), S1))
        b = list(ex.map(partial(exp1, w=0.5), S1))
        c = list(ex.map(exp2, S2))
        d = list(ex.map(partial(exp2, n_obs=4 * N2), S2))
    se_cov = np.sqrt(0.95 * 0.05 / R1)
    v_th = (9 * N1 - 1) / (9 * N1**2)
    for s, r in zip(S1, a):
        print(f"exp1 seed {s}: naive mean {r['m_naive']:.4f} (SE {r['se_naive']:.4f}) var/theory {r['v_naive']/v_th:.3f} "
              f"cover {r['c_naive']:.4f} | exact mean {r['m_ml']:.4f} (SE {r['se_ml']:.4f}) cover {r['c_ml']:.4f} | "
              f"adjacent corr {r['corr']:.4f} (SE {r['se_corr']:.4f})")
        for name, cond in [("cov_ml", abs(r["c_ml"] - 0.95) <= 3 * se_cov), ("cov_naive", r["c_naive"] < 0.5),
                           ("mean_naive", abs(r["m_naive"] - 2 / 3) <= 3 * r["se_naive"]),
                           ("mean_ml", abs(r["m_ml"] - 1) <= 3 * r["se_ml"]),
                           ("adj_corr", abs(r["corr"] - 0.25) <= 3 * r["se_corr"]),
                           ("var_naive", abs(r["v_naive"] / v_th - 1) <= 0.05)]:
            if not cond:
                fail.append(f"exp1 {s} {name}")
    M = (2 / 3) * np.eye(N1) + (1 / 6) * (np.eye(N1, k=1) + np.eye(N1, k=-1))
    Sig = (5 / 6) * np.eye(N1) + (1 / 12) * (np.eye(N1, k=1) + np.eye(N1, k=-1))
    print(f"exp1b theory E[s_ml]/s = {np.trace(np.linalg.solve(M, Sig))/N1:.4f}, E[s_naive]/s = {5/6:.4f}")
    for s, r in zip(S1, b):
        print(f"exp1b seed {s}: naive mean {r['m_naive']:.4f} cover {r['c_naive']:.4f} | "
              f"assume w=Delta mean {r['m_ml']:.4f} (SE {r['se_ml']:.4f}) cover {r['c_ml']:.4f}")
    x = TH * DT
    phi1 = (1 - np.exp(-x)) ** 2 / (2 * (x - 1 + np.exp(-x)))
    th_a = -np.log(phi1) / DT
    print(f"exp2 theta_a = {th_a:.4f}")
    se2 = np.sqrt(0.95 * 0.05 / R2)
    for s, r in zip(S2, c):
        print(f"exp2 seed {s}: AR1 mean {r['m_w']:.4f} (SE {r['se_w']:.4f}) cover {r['c_w']:.3f} | "
              f"Kalman mean {r['m_c']:.4f} (SE {r['se_c']:.4f}) cover {r['c_c']:.3f} conv {r['ok']:.3f}")
        for name, cond in [("ar_mean", abs(r["m_w"] - th_a) <= 0.02), ("ar_cov", r["c_w"] < 0.2),
                           ("conv", r["ok"] >= 0.99), ("kf_cov", abs(r["c_c"] - 0.95) <= 3 * se2),
                           ("kf_mean", abs(r["m_c"] - TH) <= 0.05)]:
            if not cond:
                fail.append(f"exp2 {s} {name}")
    for s, r in zip(S2, d):
        print(f"exp2c n=4000 seed {s}: AR1 mean {r['m_w']:.4f} (SE {r['se_w']:.4f}) | "
              f"Kalman mean {r['m_c']:.4f} (SE {r['se_c']:.4f}) cover {r['c_c']:.3f} conv {r['ok']:.3f}")
        if not (r["ok"] >= 0.99 and abs(r["m_c"] - TH) <= 3 * r["se_c"]):
            fail.append(f"exp2c {s} kf_mean")
    if fail:
        print("FAIL:", fail)
        sys.exit(1)
    print("all criteria passed")


if __name__ == "__main__":
    main()
