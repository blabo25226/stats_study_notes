"""第11章の数値実験 E10（反応の道の全観測と離散観測での推定の比較）。

目的
  A: 出生死滅過程を全部観測したときの最尤推定量の漸近分散 c_j/gamma_j（定理11.3 の独立な道の版、定理11.4 の長時間の版）
  B: テレグラフモデルを全部観測したときの同じ量
  C: 出生死滅過程を間隔 Delta だけ見た離散観測で、厳密な尤度、有限状態射影、
     線形ノイズ近似（再出発型と非再出発型）、化学ランジュバン方程式（CIR型）の推定を比べる
比べる理論値
  A, B: T * Var(c_hat) -> c_j / gamma_j（gamma_j は G_j(T)/T の極限）
  C: 0 <= l - l^J <= sum eps_i / p^J_i（命題11.5）
シード  SEED = 20261226。SeedSequence(SEED).spawn(3) で A, B, C に独立な流れを割り当てる。

合否の基準と失敗の条件（実行前に固定した。結果を見て変えない）
  A: R=4000 本、T=50。比 T*Var(c_hat)/(c/gamma) が k, delta とも [0.90, 1.12]。比の標準誤差は 0.03 以下。
  B: R=2000 本、T=200。比が4母数とも [0.85, 1.18]。比の標準誤差は 0.04 以下。
  C1: 真の母数で、200組のすべてで 0 <= l - l^J <= sum eps_i/p^J_i（箱 J={0..12}、丸め 1e-9 を許す）。
  C2: 箱 J={0..30} の有限状態射影の推定値が、厳密な尤度の推定値と最初の10組で相対差 1e-4 以内。
  C3: 厳密な尤度の推定値の delta の平均が、1 から（4*標準誤差 + 0.05）以内。
  近似の3方法（線形ノイズ近似2種、CIR型）には合否を付けず、偏りと標準偏差を報告する。
  失敗の範囲: 箱 J={0..5} の有限状態射影（小さすぎる箱）の推定値の偏りを報告する。
結果を見た後に加えた出力（合否には使わない）: 線形ノイズ近似（再出発型）の平均が1組の外れた推定値で
  大きくなったので、近似も含む各方法の中央値と delta の推定値が 5 を超えた組の数を表示する。
実行すると figs/ch11_transition.pdf も作る。
"""
import pathlib
import sys
import time

import numpy as np
import scipy
from scipy.linalg import expm
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import ncx2, norm, poisson

SEED = 20261226
HERE = pathlib.Path(__file__).resolve().parent
FIGS = HERE.parent / "figs"
failures = []


def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok:
        failures.append(name)


def paths_bd(rng, k, delta, T, R):
    """出生死滅過程を R 本まとめて直接法で作る。初期値は Po(k/delta)。"""
    n = rng.poisson(k / delta, R).astype(float)
    t = np.zeros(R)
    rb = np.zeros(R); rd = np.zeros(R); G = np.zeros(R)
    idx = np.arange(R)
    while idx.size:
        a0 = k + delta * n[idx]
        w = rng.exponential(1.0, idx.size) / a0
        over = t[idx] + w > T
        G[idx] += n[idx] * np.where(over, T - t[idx], w)
        t[idx] += w
        go = idx[~over]
        birth = rng.random(go.size) * a0[~over] < k
        rb[go[birth]] += 1; rd[go[~birth]] += 1
        n[go] += np.where(birth, 1.0, -1.0)
        idx = go
    return rb, rd, np.full(R, T), G


def paths_tele(rng, kon, koff, k, delta, T, R):
    g = (rng.random(R) < kon / (kon + koff)).astype(float)
    n = rng.poisson(k / delta * g).astype(float)   # 初期値は定常分布でなくてよい（長時間の枠組み）
    t = np.zeros(R)
    r = np.zeros((R, 4)); G = np.zeros((R, 4))
    idx = np.arange(R)
    nu_g = np.array([1., -1., 0., 0.]); nu_n = np.array([0., 0., 1., -1.])
    while idx.size:
        h = np.stack([1 - g[idx], g[idx], g[idx], n[idx]], axis=1)
        a = h * np.array([kon, koff, k, delta])
        c = np.cumsum(a, axis=1)
        w = rng.exponential(1.0, idx.size) / c[:, -1]
        over = t[idx] + w > T
        G[idx] += h * np.where(over, T - t[idx], w)[:, None]
        t[idx] += w
        go = idx[~over]
        u = rng.random(go.size) * c[~over, -1]
        j = (u[:, None] >= c[~over]).sum(axis=1)
        r[go, j] += 1
        g[go] += nu_g[j]; n[go] += nu_n[j]
        idx = go
    return r, G


# ---------- 離散観測の尤度 ----------
def make_exact(x, y):
    """p(y|x) = sum_j Bin(j;x,p) Po(y-j; lam) をまとめて計算する関数を返す。"""
    J = int(max(x.max(), y.max())) + 1
    j = np.arange(J)
    X = x[:, None]; Y = y[:, None]
    ok = (j <= X) & (j <= Y)
    lc = np.where(ok, gammaln(X + 1) - gammaln(j + 1) - gammaln(np.where(ok, X - j, 0) + 1)
                  - gammaln(np.where(ok, Y - j, 0) + 1), -np.inf)

    def pmf(k, delta):
        p = np.exp(-delta); lam = k / delta * (1 - p)
        e = lc + j * np.log(p) + np.where(ok, X - j, 0) * np.log1p(-p) - lam + np.where(ok, Y - j, 0) * np.log(lam)
        return np.where(ok, np.exp(e), 0.0).sum(axis=1)
    return pmf


def fsp_matrix(k, delta, K):
    """J={0..K} の切り出した行列 A_J（列が移る前の状態）。対角には箱の外へ出る率も含める。"""
    n = np.arange(K + 1)
    A = np.diag(-(k + delta * n))
    A += np.diag(np.full(K, k), -1) + np.diag(delta * n[1:], 1)
    return A


def mle(nll, start=(np.log(2.0), 0.0)):
    res = minimize(lambda u: nll(np.exp(u[0]), np.exp(u[1])), np.array(start), method="Nelder-Mead",
                   options={"xatol": 1e-7, "fatol": 1e-9, "maxiter": 2000})
    return np.exp(res.x)


def main():
    t0 = time.time()
    print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__)
    sA, sB, sC = np.random.SeedSequence(SEED).spawn(3)

    # A
    rng = np.random.default_rng(sA)
    k, delta, T, R = 2.0, 1.0, 50.0, 4000
    rb, rd, G1, G2 = paths_bd(rng, k, delta, T, R)
    for name, c, gam, est in [("k", k, 1.0, rb / G1), ("delta", delta, k / delta, rd / G2)]:
        v = T * est.var(ddof=1); th = c / gam
        m4 = np.mean((est - est.mean()) ** 4); s2 = est.var(ddof=1)
        se = T * np.sqrt((m4 - s2 ** 2) / R) / th
        print(f"A {name}: mean={est.mean():.4f} (SE {est.std(ddof=1)/np.sqrt(R):.4f}) "
              f"T*Var={v:.4f} theory={th:.4f} ratio={v/th:.3f} (SE {se:.3f})")
        check(f"A ratio {name}", 0.90 <= v / th <= 1.12 and se <= 0.03)

    # B
    rng = np.random.default_rng(sB)
    par = np.array([0.5, 1.0, 8.0, 1.0]); T, R = 200.0, 2000
    r, G = paths_tele(rng, *par, T, R)
    pon = par[0] / (par[0] + par[1])
    gam = np.array([1 - pon, pon, pon, par[2] * pon / par[3]])
    for i, name in enumerate(["k_on", "k_off", "k", "delta"]):
        est = r[:, i] / G[:, i]
        th = par[i] / gam[i]; s2 = est.var(ddof=1)
        m4 = np.mean((est - est.mean()) ** 4)
        se = T * np.sqrt((m4 - s2 ** 2) / R) / th
        print(f"B {name}: mean={est.mean():.4f} (SE {est.std(ddof=1)/np.sqrt(R):.4f}) "
              f"T*Var={T*s2:.4f} theory={th:.4f} ratio={T*s2/th:.3f} (SE {se:.3f})")
        check(f"B ratio {name}", 0.85 <= T * s2 / th <= 1.18 and se <= 0.04)

    # C
    rng = np.random.default_rng(sC)
    k, delta, n, R = 2.0, 1.0, 100, 200
    p = np.exp(-delta); rho = k / delta
    X = np.empty((R, n + 1), dtype=int)
    X[:, 0] = rng.poisson(rho, R)
    for i in range(n):
        X[:, i + 1] = rng.binomial(X[:, i], p) + rng.poisson(rho * (1 - p), R)
    print("C max state", X.max())
    names = ["exact", "lna_restart", "lna_path", "cir", "fsp_K5"]
    est = {m: np.empty((R, 2)) for m in names}
    viol = 0; worst_gap = 0.0; worst_bound = 0.0
    c2 = 0.0
    E12 = expm(fsp_matrix(k, delta, 12)); w12 = 1 - E12.sum(axis=0)
    for r_ in range(R):
        x = X[r_, :-1]; y = X[r_, 1:]
        pmf = make_exact(x, y)
        est["exact"][r_] = mle(lambda a, b: -np.log(pmf(a, b)).sum())

        def nll_restart(a, b):
            q = np.exp(-b); rr = a / b
            m = x * q + rr * (1 - q); v = x * q * (1 - q) + rr * (1 - q)
            return 0.5 * np.sum(np.log(v) + (y - m) ** 2 / v)

        def nll_path(a, b):
            q = np.exp(-b); rr = a / b
            phi = rr + (x[0] - rr) * q ** np.arange(n)
            m = x * q + rr * (1 - q); v = phi * q * (1 - q) + rr * (1 - q)
            return 0.5 * np.sum(np.log(v) + (y - m) ** 2 / v)

        def nll_cir(a, b):
            q = np.exp(-b); rr = a / b
            c = 4 / (1 - q)
            d = c * ncx2.pdf(c * (y + rr), 8 * rr, c * (x + rr) * q)
            return -np.log(np.maximum(d, 1e-300)).sum()

        est["lna_restart"][r_] = mle(nll_restart)
        est["lna_path"][r_] = mle(nll_path)
        est["cir"][r_] = mle(nll_cir)

        # C1: 箱 {0..12} の下界と上界（観測が箱に入る組だけが対象。外に出たら失敗）
        if max(x.max(), y.max()) > 12:
            viol += 1
        else:
            pJ = E12[y, x]; pe = pmf(k, delta)
            gap = np.log(pe).sum() - np.log(pJ).sum()
            bound = np.sum(w12[x] / pJ)
            worst_gap = max(worst_gap, gap); worst_bound = max(worst_bound, bound)
            viol += not (-1e-9 <= gap <= bound + 1e-9)

        for K, key in ((5, "fsp_K5"),):
            keep = (x <= K) & (y <= K)   # 箱の外の観測は尤度に入れられないので除く

            def nll_fsp(a, b, K=K, keep=keep):
                E = expm(fsp_matrix(a, b, K))
                return -np.log(E[y[keep], x[keep]]).sum()
            if r_ < 50:
                est[key][r_] = mle(nll_fsp)
        if r_ < 10:
            def nll30(a, b):
                return -np.log(expm(fsp_matrix(a, b, 30))[y, x]).sum()
            e30 = mle(nll30)
            c2 = max(c2, np.max(np.abs(e30 / est["exact"][r_] - 1)))
    print(f"C1 violations={viol}  max gap={worst_gap:.3g}  max bound={worst_bound:.3g}")
    check("C1 bounds", viol == 0)
    print(f"C2 max relative difference={c2:.2e}")
    check("C2 fsp K=30", c2 <= 1e-4)
    for m in names:
        e = est[m][:50] if m == "fsp_K5" else est[m]
        kk, dd = e[:, 0], e[:, 1]; M = len(e)
        print(f"C {m:12s} M={M} k: {kk.mean():.3f} (SE {kk.std(ddof=1)/np.sqrt(M):.3f}, sd {kk.std(ddof=1):.3f})  "
              f"delta: {dd.mean():.3f} (SE {dd.std(ddof=1)/np.sqrt(M):.3f}, sd {dd.std(ddof=1):.3f})  "
              f"rho: {(kk/dd).mean():.3f}")
        print(f"   median k={np.median(kk):.3f} delta={np.median(dd):.3f}  count(delta>5)={(dd>5).sum()}  "
              f"mean without them: k={kk[dd<=5].mean():.3f} delta={dd[dd<=5].mean():.3f} sd_delta={dd[dd<=5].std(ddof=1):.3f}")
    d = est["exact"][:, 1]
    check("C3 exact mean delta", abs(d.mean() - 1) <= 4 * d.std(ddof=1) / np.sqrt(R) + 0.05)

    figure()
    print(f"elapsed {time.time()-t0:.1f}s")
    if failures:
        print("FAILED:", failures)
        sys.exit(1)


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIGS.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
    # 左: 出生死滅 rho=2, x=2, p=1/2 の遷移分布
    rho, x, q = 2.0, 2, 0.5
    y = np.arange(0, 8)
    pmf = make_exact(np.full(8, x), y)(rho * np.log(2), np.log(2))
    ax[0].bar(y, pmf, width=0.55, color="0.75", label="exact")
    z = np.linspace(-2, 8, 400)
    ax[0].plot(z, norm.pdf(z, rho + (x - rho) * q, np.sqrt(x * q * (1 - q) + rho * (1 - q))), "k-", lw=1.1, label="LNA")
    c = 4 / (1 - q)
    ax[0].plot(z, c * ncx2.pdf(c * (z + rho), 8 * rho, c * (x + rho) * q), "k--", lw=1.1, label="CLE")
    ax[0].set_xlabel("next count y"); ax[0].set_ylabel("probability / density")
    ax[0].legend(frameon=False); ax[0].set_title(r"birth-death, $\rho=2$, $x=2$, $p=1/2$", fontsize=9)
    # 右: テレグラフの定常分布と、同じ平均・分散の正規分布
    kon = koff = 0.3; kk = 30.0
    N = 90
    size = 2 * (N + 1)
    Q = np.zeros((size, size))
    for g in (0, 1):
        for m in range(N + 1):
            s = g * (N + 1) + m
            def add(t, rate):
                Q[t, s] += rate; Q[s, s] -= rate
            add((1 - g) * (N + 1) + m, kon if g == 0 else koff)
            if g == 1 and m < N:
                add(s + 1, kk)
            if m > 0:
                add(s - 1, float(m))
    M = Q.copy(); M[-1, :] = 1
    b = np.zeros(size); b[-1] = 1
    pi = np.linalg.solve(M, b)
    pn = pi[:N + 1] + pi[N + 1:]
    nn = np.arange(N + 1)
    mean = (nn * pn).sum(); var = ((nn - mean) ** 2 * pn).sum()
    ax[1].bar(nn[:51], pn[:51], width=0.8, color="0.75", label="exact")
    z = np.linspace(-25, 50, 400)
    ax[1].plot(z, norm.pdf(z, mean, np.sqrt(var)), "k-", lw=1.1, label="LNA")
    ax[1].set_ylim(0, 0.06); ax[1].set_xlim(-25, 50)
    ax[1].set_xlabel("mRNA count n"); ax[1].legend(frameon=False)
    ax[1].set_title("telegraph (stationary)", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGS / "ch11_transition.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    print(f"figure: telegraph mean={mean:.4f} var={var:.3f} pi0={pn[0]:.4f} pi15={pn[15]:.4f}")


if __name__ == "__main__":
    main()
