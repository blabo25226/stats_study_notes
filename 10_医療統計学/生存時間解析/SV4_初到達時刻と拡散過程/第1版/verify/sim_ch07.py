"""SV4 第7章の数値実験。

合格の基準・失敗の条件・乱数の種は実行の前にここへ書き、結果を見た後で変えない。

(i) ウィーナー劣化（nu=1, sigma=1, c=3, t=3）。刻み Delta = 0.5, 0.1 の格子で到達を判定する。
    理論値は F(3) = P(T<=3)（逆ガウス分布の分布関数）。
    - 補正あり（格子の値で条件づけ、各区間の通過確率 exp(-2xy/(sigma^2 Delta)) を使う）:
      |推定値 - F| <= 4 MCSE。
    - 格子の値だけ: F - 推定値 > 4 MCSE（低く見積もる）。
(ii) ガンマ過程（alpha=2, beta=1, c=3, t=2）。刻み Delta = 1, 0.25 で増分を作り、
    格子の上で一度でも c 以上になった割合を、Gamma(alpha t, beta c)/Gamma(alpha t) と比べる:
    |推定値 - 理論値| <= 4 MCSE。
(iii) 測定誤差（nu=1, sigma=1, tau=0.5, t_n=4, Delta = 1, 0.25, 0.0625）。
    誤差を無視した分散の推定値の平均を sigma^2 (n-1)/n + (2 tau^2/Delta)(1 - 1/n^2) と比べる:
    |平均 - 式| <= 4 MCSE かつ MCSE <= 0.02 * 式。
失敗の条件: 上の判定が1つでも外れること（終了コード1）。
乱数の種: 20270102, 20270103, 20270104（SeedSequence で条件ごとに分ける）。
反復数: (i) 200000、(ii) 200000、(iii) 40000。
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy
from scipy.special import gammaincc, ndtr

SEEDS = [20270102, 20270103, 20270104]


def wiener_cdf(t, c, nu, sigma):
    s = sigma * np.sqrt(t)
    return ndtr((nu * t - c) / s) + np.exp(2 * nu * c / sigma**2) * ndtr((-c - nu * t) / s)


def exp_wiener(args):
    ss, dt = args
    rng = np.random.default_rng(ss)
    nu, sigma, c, t, n_rep = 1.0, 1.0, 3.0, 3.0, 200_000
    m = int(round(t / dt))
    y = np.zeros(n_rep)
    alive_grid = np.ones(n_rep, bool)
    surv = np.ones(n_rep)  # 格子の値を与えたときの、超えていない確率
    for _ in range(m):
        new = y + nu * dt + sigma * np.sqrt(dt) * rng.standard_normal(n_rep)
        alive_grid &= new < c
        gap = np.clip(c - y, 0, None) * np.clip(c - new, 0, None)
        surv *= -np.expm1(-2 * gap / (sigma**2 * dt))
        y = new
    naive = (~alive_grid).astype(float)
    corr = 1 - surv * alive_grid
    return [(x.mean(), x.std(ddof=1) / np.sqrt(n_rep)) for x in (naive, corr)]


def exp_gamma(args):
    ss, dt = args
    rng = np.random.default_rng(ss)
    alpha, beta, c, t, n_rep = 2.0, 1.0, 3.0, 2.0, 200_000
    m = int(round(t / dt))
    inc = rng.gamma(alpha * dt, 1 / beta, size=(n_rep, m))
    hit = (np.cumsum(inc, axis=1) >= c).any(axis=1).astype(float)
    return hit.mean(), hit.std(ddof=1) / np.sqrt(n_rep)


def exp_error(args):
    ss, dt = args
    rng = np.random.default_rng(ss)
    nu, sigma, tau, tn, n_rep = 1.0, 1.0, 0.5, 4.0, 40_000
    n = int(round(tn / dt))
    dy = nu * dt + sigma * np.sqrt(dt) * rng.standard_normal((n_rep, n))
    y = np.concatenate([np.zeros((n_rep, 1)), np.cumsum(dy, axis=1)], axis=1)
    z = y + tau * rng.standard_normal(y.shape)
    d = np.diff(z, axis=1)
    nu_hat = (z[:, -1] - z[:, 0]) / tn
    s2 = ((d - nu_hat[:, None] * dt) ** 2 / dt).mean(axis=1)
    return s2.mean(), s2.std(ddof=1) / np.sqrt(n_rep)


def main():
    print("numpy", np.__version__, "scipy", scipy.__version__)
    jobs = []
    for seed in SEEDS:
        ch = np.random.SeedSequence(seed).spawn(7)
        jobs += [("w", seed, 0.5, ch[0]), ("w", seed, 0.1, ch[1]),
                 ("g", seed, 1.0, ch[2]), ("g", seed, 0.25, ch[3]),
                 ("e", seed, 1.0, ch[4]), ("e", seed, 0.25, ch[5]), ("e", seed, 0.0625, ch[6])]
    fn = {"w": exp_wiener, "g": exp_gamma, "e": exp_error}
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(fn[k], (ss, dt)) for k, _, dt, ss in jobs]
        res = [f.result() for f in futs]

    ok = True
    f_w = wiener_cdf(3.0, 3.0, 1.0, 1.0)
    f_g = gammaincc(4.0, 3.0)
    print(f"theory F_wiener={f_w:.5f} F_gamma={f_g:.5f}")
    for (k, seed, dt, _), r in zip(jobs, res):
        if k == "w":
            (m0, s0), (m1, s1) = r
            p0 = f_w - m0 > 4 * s0
            p1 = abs(m1 - f_w) <= 4 * s1
            print(f"(i) seed={seed} dt={dt} grid={m0:.5f}({s0:.5f}) corr={m1:.5f}({s1:.5f}) "
                  f"z_corr={(m1 - f_w) / s1:+.2f} pass={p0},{p1}")
            ok &= bool(p0 and p1)
        elif k == "g":
            m0, s0 = r
            p = abs(m0 - f_g) <= 4 * s0
            print(f"(ii) seed={seed} dt={dt} est={m0:.5f}({s0:.5f}) z={(m0 - f_g) / s0:+.2f} pass={p}")
            ok &= bool(p)
        else:
            m0, s0 = r
            n = round(4.0 / dt)
            th = (n - 1) / n + 2 * 0.25 / dt * (1 - 1 / n**2)
            p = abs(m0 - th) <= 4 * s0 and s0 <= 0.02 * th
            print(f"(iii) seed={seed} dt={dt} mean={m0:.4f}({s0:.4f}) theory={th:.4f} "
                  f"z={(m0 - th) / s0:+.2f} pass={p}")
            ok &= bool(p)
    print("ALL PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
