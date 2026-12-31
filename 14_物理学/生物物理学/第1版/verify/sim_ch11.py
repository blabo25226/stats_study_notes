"""第11章の数値実験：ゆらぎ試験（2つの仮説）、0個の割合と最尤法の推定、雑音のある持続的な酔歩。

目的  本文の定理11.3（変異した細胞の数の分布）、定理11.7（0個の割合からの推定）、
      命題11.15の隣り合う変位の共分散を、本文の式を使わない直接の模擬で確かめる。
模型  (B) ユール型のゆらぎ試験。beta=1、R=Nf/N0=1000、tf=log R、m=1。変異は累積強度
          muN0 (e^t - 1) の非斉次ポアソン過程、muN0 = m/(R-1)。耐性菌は1個ずつ率1で分裂する。
          次の事象（次の変異か、次の分裂）を指数時計で1回ずつ進める（直接法）。幾何分布の式は使わない。
      (A) 出会ってから身につける：M ~ Bin(Nf=10^6, m/Nf)。
      (C) 速度がOU過程の1成分。D=0.5、tau=10、h=5、位置誤差の標準偏差1。位置と速度の
          正確な同時正規分布で1刻みずつ進める。
シード 1101, 1102, 1103（SeedSequence で実験ごとに分ける）。各シード (B) C=20000 本。

実行の前に決めた合否の基準（両側 z=3.5、比較の数は約10）
 (A1) 3シードをまとめた P(M=0), P(M=1), P(M=2) が、e^-m と漸化式(phi=1-1/R)の値から z*SE 以内。
      かつ SE/値 <= 0.02。
 (A2) P(M>=100) が漸化式の値から z*SE 以内（分解能は問わない）。
 (A3) 平均 M が mu Nf log R = 6.915 から z*SE 以内（裾が重く、分解能 2% は満たさない予定。ずれだけで判定）。
 (A4) (A) の 分散/平均 が 1-q から z*sqrt(2/C) 以内（3シードまとめ）。
 (B1) C=200本の培養を2000回（逆関数法。分布は(A1)で確かめた漸化式）で、p0法の推定値の
      標準偏差が sqrt((e^m-1)/C) の 0.9〜1.1 倍、平均からの推定の標準偏差は p0 法の3倍以上。
 (B2) 同じ標本の最尤法の標準偏差は p0 法の標準偏差より小さい。
 (C1) 隣り合う変位の共分散が K - sigma^2 から z*SE 以内、1つ離れが K e^{-h/tau} から z*SE 以内。
      SE は独立な軌跡200本の間の標準偏差から計算する。
失敗条件  (F1) C=40本、m=8 では P(Z=0)=(1-e^-8)^40=0.987 で、p0 法はほぼ使えない（割合を数えて確かめる）。
"""
import sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor

M_TRUE, R, C_CULT = 1.0, 1000.0, 20000
SEEDS = (1101, 1102, 1103)
Z = 3.5


def pmf(m, phi, nmax):
    p = np.zeros(nmax + 1)
    p[0] = np.exp(-m)
    k = np.arange(1, nmax + 1)
    kc = m * phi ** (k - 1) * (1.0 - phi * k / (k + 1.0))   # k * c_k
    for n in range(1, nmax + 1):
        p[n] = np.dot(kc[:n], p[n - 1::-1]) / n
    return p


def direct_cultures(seed):
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(3)[0])
    mu_n0 = M_TRUE / (R - 1.0)
    tf = np.log(R)
    exp = rng.standard_exponential
    out = np.empty(C_CULT)
    for i in range(C_CULT):
        t, k = 0.0, 0
        while True:
            t_mut = np.log(np.exp(t) + exp() / mu_n0)
            t_div = t + exp() / k if k else np.inf
            t_new = min(t_mut, t_div)
            if t_new > tf:
                break
            t = t_new
            k += 1                      # 変異でも分裂でも耐性菌は1個増える
        out[i] = k
    return out


def induced(seed):
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(3)[1])
    return rng.binomial(10**6, M_TRUE / 10**6, size=C_CULT)


def ou_cov(seed):
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(3)[2])
    D, tau, h, se = 0.5, 10.0, 5.0, 1.0
    ntr, n = 200, 2000
    rho = np.exp(-h / tau)
    vxi = D / tau * (1 - rho**2)
    veta = 2 * D * tau * (h / tau - 1.5 + 2 * rho - 0.5 * rho**2)
    cov = D * (1 - rho) ** 2
    L = np.linalg.cholesky(np.array([[vxi, cov], [cov, veta]]))
    u = rng.normal(0, np.sqrt(D) / np.sqrt(tau) , ntr)   # 定常の速度の分散 D/tau
    z = rng.standard_normal((n, 2, ntr))
    X = np.zeros((n + 1, ntr))
    for k in range(n):
        xi, eta = L @ z[k]
        X[k + 1] = X[k] + tau * (1 - rho) * u + eta
        u = rho * u + xi
    Y = X + rng.normal(0, se, X.shape)
    dY = np.diff(Y, axis=0)
    c1 = (dY[1:] * dY[:-1]).mean(axis=0)
    c2 = (dY[2:] * dY[:-2]).mean(axis=0)
    K = D * tau * (1 - rho) ** 2
    return c1, c2, K - se**2, K * rho


def main():
    print("python", sys.version.split()[0], "numpy", np.__version__)
    ok = True

    def check(name, cond):
        nonlocal ok
        ok &= bool(cond)
        print(("PASS " if cond else "FAIL ") + name)

    with ProcessPoolExecutor(max_workers=3) as ex:
        res_b = list(ex.map(direct_cultures, SEEDS))
    M = np.concatenate(res_b)
    N = M.size
    phi = 1 - 1 / R
    p = pmf(M_TRUE, phi, 2000)
    for n in range(3):
        est = np.mean(M == n)
        se = np.sqrt(p[n] * (1 - p[n]) / N)
        check(f"A1 p{n} est={est:.4f} th={p[n]:.4f} se={se:.4f} rel={se/p[n]:.4f}",
              abs(est - p[n]) <= Z * se and se / p[n] <= 0.02)
    tail_th = 1 - p[:100].sum()
    est = np.mean(M >= 100)
    se = np.sqrt(tail_th * (1 - tail_th) / N)
    check(f"A2 P(M>=100) est={est:.5f} th={tail_th:.5f} se={se:.5f}", abs(est - tail_th) <= Z * se)
    mean_th = M_TRUE / phi * np.log(R)
    se = M.std(ddof=1) / np.sqrt(N)
    var_th = M_TRUE / phi * (2 * (R - 1) - np.log(R))
    check(f"A3 mean est={M.mean():.3f} th={mean_th:.3f} se={se:.3f} rel={se/mean_th:.3f} var est={M.var(ddof=1):.0f} th={var_th:.0f}",
          abs(M.mean() - mean_th) <= Z * se)
    A = np.concatenate([induced(s) for s in SEEDS])
    ratio = A.var(ddof=1) / A.mean()
    check(f"A4 induced var/mean={ratio:.4f} th={1-1e-6:.4f}", abs(ratio - 1) <= Z * np.sqrt(2 / A.size))

    # B: estimators
    C, reps = 200, 2000
    nmax = 3000
    p = pmf(M_TRUE, phi, nmax)
    cdf = np.cumsum(p)
    rng = np.random.default_rng(1104)
    grid = np.linspace(0.6, 1.5, 181)
    tab = np.array([np.log(pmf(mm, phi, 300)) for mm in grid])     # 0..300 の対数確率
    # 300 を超える値の対数確率は漸近形 m/n^2 * phi^n で近似する（最尤の比較用）
    u = rng.random((reps, C))
    S = np.searchsorted(cdf, u)                       # nmax を超える値は nmax+1
    z0 = (S == 0).sum(axis=1)
    m_p0 = -np.log(z0 / C)
    m_mean = S.mean(axis=1) * phi / np.log(R)
    hist = np.zeros((reps, 301))
    big = np.zeros(reps)
    for r in range(reps):
        s = S[r]
        hist[r] = np.bincount(s[s <= 300], minlength=301)
        big[r] = (s > 300).sum()
    ll = hist @ tab.T + np.outer(big, np.log(grid))
    j = ll.argmax(axis=1)
    j = np.clip(j, 1, len(grid) - 2)
    a, b, c = (ll[np.arange(reps), j + d] for d in (-1, 0, 1))
    m_ml = grid[j] + 0.5 * (a - c) / (a - 2 * b + c) * (grid[1] - grid[0])
    sd_th = np.sqrt((np.e - 1) / C)
    s0, sm, sl = m_p0.std(ddof=1), m_mean.std(ddof=1), m_ml.std(ddof=1)
    check(f"B1 sd p0={s0:.4f} th={sd_th:.4f}; sd mean-estimator={sm:.3f} ratio={sm/s0:.1f}",
          0.9 <= s0 / sd_th <= 1.1 and sm / s0 >= 3)
    check(f"B2 sd ML={sl:.4f} ratio to p0={sl/s0:.2f}; mean ML={m_ml.mean():.3f} mean p0={m_p0.mean():.3f}", sl < s0)

    for name, idx in (("C1 lag1", 0), ("C1 lag2", 1)):
        vals, ths = [], None
        for s in SEEDS:
            r_ = ou_cov(s)
            vals.append(r_[idx])
            ths = r_[2 + idx]
        v = np.concatenate(vals)
        se = v.std(ddof=1) / np.sqrt(v.size)
        check(f"{name} est={v.mean():.4f} th={ths:.4f} se={se:.4f}", abs(v.mean() - ths) <= Z * se)

    rng = np.random.default_rng(1105)
    allpos = np.mean((rng.binomial(40, np.exp(-8.0), size=20000)) == 0)
    print(f"F1 m=8, C=40: fraction of experiments with no zero culture = {allpos:.3f} (theory {(1-np.exp(-8))**40:.3f})")
    print("OK" if ok else "NG")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
