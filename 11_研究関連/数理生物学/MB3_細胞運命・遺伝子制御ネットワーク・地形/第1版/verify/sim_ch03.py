"""MB3 第3章の数値実験と図。

目的（本文の定理との比較。数値は証明の代わりにしない）
  E1 切り替え率が定数の PDMP（定理 03-beta）。時刻 T の状態の標本と Beta 分布を比べる。
  E2 固定刻みの近似（h=0.05, 0.025）の定常分散の偏り。離散時間の連鎖の分散は厳密に計算できる。
  E3 速い切り替え（定理 03-fast）。E|Y_T-ybar_T|^2 の厳密値との一致、E sup|Y-ybar|^2 の上界と 1/nu の次数。
  E4 フィードバックつきの対称な族（c=2, s=4, kappa=0.7）の定常密度（定理 03-feedback）。
  図 figs/ch03_compare.pdf：CME（有限状態射影、n<=Nmax で切る）、PDMP の定常密度、速い極限の安定な平衡点。

結果を見る前に決めた基準（2026-12-26）
  シード：SeedSequence(20261226).spawn で、実験ごとに独立な流れを3本。
  合格1（ずれ）：|推定値-理論値| <= z*SE。z は両側確率 0.005/k（k はこのスクリプトで基準1を当てる比較の総数）。
  合格2（分解能）：SE <= 0.02*|理論値|。
  E1 の打ち切り（有限の T=12）の偏りは、系 03-conv の上界により 1e-4 未満（SE より小さい）。
  E3 の追加の基準：すべての nu とシードで E sup の推定値が上界 8(4 nu T+1)/nu^2 以下。
      nu*E sup の推定値の、nu=10,40,160 のあいだの最大と最小の比が 3 未満。
  E2 は合否を付けず、偏りを報告する（連鎖の厳密な分散との一致は基準1・2で判定する）。
  標本数は初回の実行（基準はすべて合格）の後、実行時間を約1分にするため半分にした。基準は変えていない。
  失敗条件：上のどれかが外れたら非0で終了する。刻み：E1・E3・E4 は切り替えの時刻を直接作るので
  時間の刻みはない。刻みの比較は E2 で行う。
"""
import pathlib
import platform
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy
from scipy import integrate, sparse, stats
from scipy.sparse.linalg import spsolve

SEED = 20261226
NSEED = 3
# E1: 3量, E2: 2刻み, E3: 3 nu, E4: 2量。シードごと
K = NSEED * (3 + 2 + 3 + 2)
Z = stats.norm.isf(0.005 / K / 2)


def simulate(rng, n, T, nu_bar, switch_prob, y0, g0, track=None):
    """率 nu_bar の時計の刻みで切り替えを決める（間引き）。間の y は厳密に解く。
    switch_prob(y, g) はその刻みで状態を反転する確率。track は sup|y-track| を測る中心。"""
    y = np.full(n, float(y0))
    g = np.full(n, g0, dtype=np.int8) if np.isscalar(g0) else g0.copy()
    t = np.zeros(n)
    sup = np.zeros(n) if track is None else np.abs(y - track)
    idx = np.arange(n)
    while idx.size:
        tau = rng.exponential(1.0 / nu_bar, idx.size)
        done = t[idx] + tau >= T
        dt = np.where(done, T - t[idx], tau)
        y[idx] = g[idx] + (y[idx] - g[idx]) * np.exp(-dt)
        t[idx] += dt
        if track is not None:
            sup[idx] = np.maximum(sup[idx], np.abs(y[idx] - track))
        idx = idx[~done]
        u = rng.random(idx.size)
        flip = u < switch_prob(y[idx], g[idx])
        g[idx] = np.where(flip, 1 - g[idx], g[idx])
    return y, g, sup


def mean_se(x):
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(x.size))


ALPHA, BETA = 0.5, 1.5


def e1(seed):
    rng = np.random.default_rng(seed)
    nu = ALPHA + BETA
    y, g, _ = simulate(rng, 200_000, 12.0, nu,
                       lambda y, g: np.where(g == 0, ALPHA / nu, BETA / nu), 0.9, 1)
    return [mean_se(y), mean_se(y**2), mean_se((y < 0.1).astype(float))]


def e1_exact():
    b = stats.beta(ALPHA, BETA)
    return [b.mean(), b.var() + b.mean() ** 2, b.cdf(0.1)]


def chain_var(h):
    nu = ALPHA + BETA
    p = ALPHA / nu
    r, q = 1 - nu * h, 1 - h
    return h**2 * p * (1 - p) * (1 + q * r) / ((1 - q**2) * (1 - q * r))


def e2(seed):
    rng = np.random.default_rng(seed)
    out = []
    p = ALPHA / (ALPHA + BETA)
    for h in (0.05, 0.025):
        n = 200_000
        y = np.full(n, p)
        g = rng.random(n) < p
        for _ in range(int(round(10 / h))):
            y += h * (g - y)
            u = rng.random(n)
            g = np.where(g, u >= BETA * h, u < ALPHA * h)
        out.append(mean_se((y - p) ** 2))
    return out


P3, T3, NUS = 0.3, 2.0, (10.0, 40.0, 160.0)


def e3(seed):
    out = []
    for nu, s in zip(NUS, seed.spawn(len(NUS))):
        rng = np.random.default_rng(s)
        n = 50_000
        g0 = (rng.random(n) < P3).astype(np.int8)
        y, _, sup = simulate(rng, n, T3, nu,
                             lambda y, g, nu=nu: np.where(g == 0, P3, 1 - P3), P3, g0, track=P3)
        out.append((mean_se((y - P3) ** 2), mean_se(sup**2)))
    return out


def e3_exact(nu, T=T3, p=P3):
    """G_0 が定常、y0=p のときの E(Y_T-p)^2。"""
    f = lambda r: np.exp(-2 * (T - r)) * (1 - np.exp(-(nu + 1) * r)) / (nu + 1)
    return 2 * p * (1 - p) * integrate.quad(f, 0, T, epsabs=1e-14)[0]


C4, S4, K4 = 2.0, 4.0, 0.7


def lam0(y, c=C4, s=S4, k=K4):
    return k * (c + s * y**2)


def lam1(y, c=C4, s=S4, k=K4):
    return k * (c + s * (1 - y) ** 2)


def sym_density(c, s, k):
    """定理の定常密度 m（正規化済み）と正規化定数。"""
    f = lambda y: (y * (1 - y)) ** (k * c - 1) * np.exp(-k * s * (y * (1 - y) - 0.25))
    Zc = integrate.quad(f, 0, 0.5, limit=200)[0] * 2
    return lambda y: f(y) / Zc


def e4(seed):
    rng = np.random.default_rng(seed)
    bar = K4 * (C4 + S4)
    y, _, _ = simulate(rng, 200_000, 20.0, bar,
                       lambda y, g: np.where(g == 0, lam0(y), lam1(y)) / bar, 0.5,
                       (rng.random(200_000) < 0.5).astype(np.int8))
    return [mean_se((y - 0.5) ** 2), mean_se((y < 0.2).astype(float))]


def e4_exact():
    m = sym_density(C4, S4, K4)
    a = integrate.quad(lambda y: (y - 0.5) ** 2 * m(y), 0, 1, limit=200)[0]
    b = integrate.quad(m, 0, 0.2, limit=200)[0]
    return [a, b]


def cme(c, s, k, Om, Nmax):
    """状態 (g, n)。合成は g=1 のとき率 Om、分解は率 n、切り替えは kappa*lambda_g(n/Om)。"""
    N = Nmax + 1
    rows, cols, vals = [], [], []

    def add(i, j, r):
        rows.extend([i, i]); cols.extend([j, i]); vals.extend([r, -r])

    for n in range(N):
        y = n / Om
        for g in (0, 1):
            i = g * N + n
            if n > 0:
                add(i, i - 1, float(n))
            if g == 1 and n < Nmax:
                add(i, i + 1, float(Om))
            lam = lam0(y, c, s, k) if g == 0 else lam1(y, c, s, k)
            add(i, (1 - g) * N + n, lam)
    Q = sparse.csr_matrix((vals, (rows, cols)), shape=(2 * N, 2 * N))
    A = Q.T.tolil()
    A[0, :] = 1.0
    rhs = np.zeros(2 * N)
    rhs[0] = 1.0
    pi = spsolve(A.tocsc(), rhs)
    return pi[:N] + pi[N:]


CASES = [(2.0, 0.25), (2.0, 0.7), (2.0, 8.0), (0.5, 8.0)]


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Om, Nmax = 60, 140
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.4))
    for ax, (c, k), lab in zip(axes.ravel(), CASES, "abcd"):
        pi = cme(c, 4.0, k, Om, Nmax)
        big = cme(c, 4.0, k, Om, Nmax + 60)
        tv = 0.5 * (np.abs(big[: Nmax + 1] - pi).sum() + big[Nmax + 1:].sum())
        assert tv < 1e-8 and pi.min() > -1e-12, (tv, pi.min())
        n = np.arange(Nmax + 1)
        ax.bar(n / Om, pi * Om, width=1 / Om, color="0.75", label="CME")
        yy = np.linspace(0.002, 0.998, 600)
        ax.plot(yy, sym_density(c, 4.0, k)(yy), color="C0", lw=1.4, label="PDMP")
        eq = [0.5]
        if c < 1.0:
            d = np.sqrt(1 - c) / 2
            eq = [0.5 - d, 0.5 + d]
        for j, e in enumerate(eq):
            ax.axvline(e, color="C3", ls="--", lw=1, label="fast limit" if j == 0 else None)
        ax.set_xlim(0, 1.6)
        ax.set_ylim(0, min(5.0, ax.get_ylim()[1]))
        ax.set_title(f"({lab}) c={c:g}, $\\kappa$={k:g}", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.set_xlabel("$y=n/\\Omega$", fontsize=8)
    axes[0, 0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    out = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch03_compare.pdf"
    fig.savefig(out, metadata={"CreationDate": None})
    print("figure", out.name)


def check(label, est, se, exact, fails):
    z = (est - exact) / se
    ok = abs(z) <= Z and se <= 0.02 * abs(exact)
    print(f"  {label}: est={est:.6f} se={se:.6f} exact={exact:.6f} z={z:+.2f} {'ok' if ok else 'NG'}")
    if not ok:
        fails.append(label)


def main():
    print("python", platform.python_version(), "numpy", np.__version__, "scipy", scipy.__version__)
    print(f"z threshold {Z:.2f}")
    streams = np.random.SeedSequence(SEED).spawn(4)
    fails = []
    with ProcessPoolExecutor() as ex:
        futs = [[ex.submit(f, s) for s in st.spawn(NSEED)]
                for f, st in zip((e1, e2, e3, e4), streams)]
        r1, r2, r3, r4 = [[f.result() for f in fs] for fs in futs]
    for i, res in enumerate(r1):
        for name, (m, se), ex_ in zip(("mean", "m2", "P(y<0.1)"), res, e1_exact()):
            check(f"E1 seed{i} {name}", m, se, ex_, fails)
    print("E2 continuous var", 0.25 * 0.75 / 3, "chain var h=.05,.025", chain_var(0.05), chain_var(0.025))
    for i, res in enumerate(r2):
        for h, (m, se) in zip((0.05, 0.025), res):
            check(f"E2 seed{i} h={h}", m, se, chain_var(h), fails)
    for i, res in enumerate(r3):
        sups = []
        for nu, ((m, se), (ms, ses)) in zip(NUS, res):
            check(f"E3 seed{i} nu={nu:g} e_T^2", m, se, e3_exact(nu), fails)
            bound = 8 * (4 * nu * T3 + 1) / nu**2
            print(f"  E3 sup: nu={nu:g} E sup={ms:.5f} se={ses:.5f} nu*E={nu*ms:.3f} bound={bound:.4f}")
            if ms > bound:
                fails.append("bound")
            sups.append(nu * ms)
        if max(sups) / min(sups) >= 3:
            fails.append(f"E3 order seed{i} {sups}")
    ex4 = e4_exact()
    for i, res in enumerate(r4):
        for name, (m, se), ex_ in zip(("E(y-.5)^2", "P(y<0.2)"), res, ex4):
            check(f"E4 seed{i} {name}", m, se, ex_, fails)
    figure()
    print("FAILS", fails)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
