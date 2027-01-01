"""第14章の数値実験（計算機を使う）。

以下は結果を見る前に決めて固定した。
シード 20261225（実験と条件ごとに SeedSequence で分ける）。合否を外れたら、そのまま記録する。

実験1（混合の重み）：2母数が非負の正規平均、情報行列の相関 rho=0.5、0、-0.5。反復 100000。
  P(LR=0) と P(LR>4) を、重み w=arccos(rho)/(2pi) の混合の値と比べる。
  合否：|割合-理論| <= 4*SE。
実験2（1元配置の変量効果、小標本）：r=4、m=5 と m=400。反復 200000。
  P(LR=0) は F 分布の厳密値と比べる（合否：|差| <= 4*SE）。
  P(LR>2.7055) は m=400 だけ 0.05 と比べる（合否：|差| <= 4*SE + 0.004）。m=5 は値を記録するだけ。
実験3（立方根の速さ）：標準正規、幅2の区間の度数が最大の位置。n=1000 と 8000、反復 4000。
  n^(1/3)*(推定値) の四分位範囲の比（n=8000 / n=1000）が [0.85, 1.18] に入れば合格。
  参考に、n^(1/2)*(推定値) の四分位範囲の比も表示する（合否には使わない）。
実験4（演習14.16、単峰性と正規性の尤度比検定の実際の水準）：密度 exp(-a x^4 - b x^2)。
  限界 2.7055（名目5%）。n=10,20,50,100,500、帰無仮説は端の点（単峰は b=0、正規は a=0）。反復 200000。
  尤度比は kappa=(x^4の平均)/(x^2の平均)^2 だけで決まるので、棄却は kappa<kappa*(n) と同じ。
  割合と SE を記録する（合否はない）。解答では、水準が [0.04, 0.06] に入る n を使えるとする。
"""
import math
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import integrate, optimize, stats

SEED = 20261225


def exp1(args):
    ss, rho = args
    rng = np.random.default_rng(ss)
    R = 100000
    I = np.array([[1.0, rho], [rho, 1.0]])
    L = np.linalg.cholesky(np.linalg.inv(I))
    z = rng.standard_normal((R, 2)) @ L.T
    q = np.einsum("ij,jk,ik->i", z, I, z)
    h1 = z[:, 0] + rho * z[:, 1]
    h2 = z[:, 1] + rho * z[:, 0]
    lr = np.maximum(np.maximum(h1, 0) ** 2, np.maximum(h2, 0) ** 2)
    inside = (z[:, 0] >= 0) & (z[:, 1] >= 0)
    lr = np.where(inside, q, lr)
    return rho, R, np.mean(lr == 0), np.mean(lr > 4)


def exp2(args):
    ss, m = args
    rng = np.random.default_rng(ss)
    R, r = 200000, 4
    ssw = rng.chisquare(m * (r - 1), R)
    ssb = rng.chisquare(m - 1, R)
    s2, lam, s0 = ssw / (m * (r - 1)), ssb / m, (ssw + ssb) / (m * r)
    lr = np.where(lam > s2, m * r * np.log(s0) - m * (r - 1) * np.log(s2) - m * np.log(lam), 0.0)
    return m, r, R, np.mean(lr == 0), np.mean(lr > 2.7055)


def mode_est(x):
    """幅2の閉区間の度数が最大となる中心のうち最小のもの（x は整列済み）。"""
    right = np.searchsorted(x, x + 2.0, side="right")
    cnt = right - np.arange(x.size)
    k = cnt.max()
    i = np.nonzero(cnt == k)[0]
    # 度数 k を与える中心の区間は [x[i+k-1]-1, x[i]+1]
    return float(np.min(x[i + k - 1] - 1.0))


def exp3(args):
    ss, n, R = args
    rng = np.random.default_rng(ss)
    return np.array([mode_est(np.sort(rng.standard_normal(n))) for _ in range(R)])


def quartic(t):
    """密度 exp(-u^4 - t u^2) の (log 規格化定数, E u^2, E u^4)。"""
    top = t * t / 4 if t < 0 else 0.0  # -u^4-t u^2 の最大値
    peak = math.sqrt(-t / 2) if t < 0 else 0.0
    end = peak + 6.0 if t < 1 else 7.0 / math.sqrt(t)

    def mom(k):
        f = lambda u: u ** k * math.exp(-u ** 4 - t * u * u - top)
        return 2 * integrate.quad(f, 0, end, points=[peak] if peak > 0 else None,
                                  epsabs=0, epsrel=1e-11, limit=200)[0]

    z0 = mom(0)
    return math.log(z0) + top, mom(2) / z0, mom(4) / z0


def lr_per_obs(t, null):
    """形 t の点を最尤推定値とする標本（x^2の平均を1にそろえる）の kappa と LR/(2n)。"""
    logz, m2, m4 = quartic(t)
    kappa = m4 / m2 ** 2
    full = -m4 - t * m2 - logz + 0.5 * math.log(m2)
    if null == "unimodal":  # b=0 の下の最尤推定値は a=1/(4 kappa)
        rest = -0.25 + 0.25 * math.log(1 / (4 * kappa)) - math.log(2 * math.gamma(1.25))
    else:  # 正規分布
        rest = -0.5 - 0.5 * math.log(2 * math.pi)
    return kappa, full - rest


def kappa_star(n, null):
    c = 2.705543 / (2 * n)
    hi = 0.0 if null == "unimodal" else 30.0
    t = optimize.brentq(lambda t: lr_per_obs(t, null)[1] - c, -30.0, hi, xtol=1e-12)
    return lr_per_obs(t, null)[0]


def exp4(args):
    ss, n, null = args
    rng = np.random.default_rng(ss)
    ks = kappa_star(n, null)
    R, hit, done = 200000, 0, 0
    while done < R:
        r = min(R - done, 2_000_000 // n)
        if null == "unimodal":  # |X|^4 は形 1/4 のガンマ分布
            g = rng.gamma(0.25, 1.0, (r, n))
            m4, m2 = g.mean(axis=1), np.sqrt(g).mean(axis=1)
        else:
            y = rng.standard_normal((r, n)) ** 2
            m4, m2 = (y * y).mean(axis=1), y.mean(axis=1)
        hit += int(np.sum(m4 / m2 ** 2 < ks))
        done += r
    return null, n, R, ks, hit / R


def main():
    root = np.random.SeedSequence(SEED)
    s1, s2, s3, s4 = root.spawn(4)
    ok = True
    with ProcessPoolExecutor() as ex:
        r1 = list(ex.map(exp1, zip(s1.spawn(3), (0.5, 0.0, -0.5))))
        r2 = list(ex.map(exp2, zip(s2.spawn(2), (5, 400))))
        parts = 8
        jobs = [(s, n, 500) for n, sub in zip((1000, 8000), s3.spawn(2)) for s in sub.spawn(parts)]
        r3 = list(ex.map(exp3, jobs))
        jobs4 = [(n, null) for null in ("unimodal", "normal") for n in (10, 20, 50, 100, 500)]
        r4 = list(ex.map(exp4, [(s, n, null) for s, (n, null) in zip(s4.spawn(len(jobs4)), jobs4)]))
    print("numpy", np.__version__)
    for rho, R, p0, p4 in r1:
        w = math.acos(rho) / (2 * math.pi)
        for name, obs, th in (("P0", p0, 0.5 - w), ("P4", p4, w * stats.chi2.sf(4, 2) + 0.5 * stats.chi2.sf(4, 1))):
            se = math.sqrt(th * (1 - th) / R)
            good = abs(obs - th) <= 4 * se
            ok &= good
            print(f"exp1 rho={rho} {name}: {obs:.4f} theory {th:.4f} SE {se:.4f} {'ok' if good else 'NG'}")
    for m, r, R, p0, p27 in r2:
        th = stats.f.cdf(m / (m - 1), m - 1, m * (r - 1))
        se = math.sqrt(th * (1 - th) / R)
        good = abs(p0 - th) <= 4 * se
        ok &= good
        print(f"exp2 m={m} P0: {p0:.4f} exact {th:.4f} SE {se:.4f} {'ok' if good else 'NG'}")
        se = math.sqrt(p27 * (1 - p27) / R)
        if m == 400:
            good = abs(p27 - 0.05) <= 4 * se + 0.004
            ok &= good
            print(f"exp2 m={m} P(LR>2.7055): {p27:.4f} SE {se:.4f} {'ok' if good else 'NG'}")
        else:
            print(f"exp2 m={m} P(LR>2.7055): {p27:.4f} SE {se:.4f} (record only)")
    iqr = {}
    for k, n in enumerate((1000, 8000)):
        v = np.concatenate(r3[k * 8:(k + 1) * 8])
        q = np.subtract(*np.percentile(v, [75, 25]))
        iqr[n] = q
        print(f"exp3 n={n}: IQR n^(1/3) {q * n ** (1 / 3):.4f}, n^(1/2) {q * n ** 0.5:.4f}")
    ratio = iqr[8000] * 2 / iqr[1000]
    good = 0.85 <= ratio <= 1.18
    ok &= good
    print(f"exp3 ratio (n^(1/3)) {ratio:.3f} {'ok' if good else 'NG'}; n^(1/2) ratio {ratio * 8 ** (1 / 6):.3f}")
    for null, n, R, ks, p in r4:
        print(f"exp4 {null} n={n}: kappa* {ks:.5f} rate {p:.4f} SE {math.sqrt(p * (1 - p) / R):.4f}")
    if not ok:
        sys.exit(1)
    print("sim_ch14: all passed")


if __name__ == "__main__":
    main()
