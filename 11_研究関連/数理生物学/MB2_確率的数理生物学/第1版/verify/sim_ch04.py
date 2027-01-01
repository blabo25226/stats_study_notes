"""MB2 第4章の数値実験: 時間変更の表現（定理の構成: 残りの内部時間）で道を作り、厳密な値と比べる。図 figs/ch04_sim.pdf も作る。

合否の基準（実行前に固定。結果を見て変えない）
  シード: SeedSequence(20261225).spawn(…)。反復数: 各実験 N=200000 本（対称な2次の例は N=500000 本）。
  比較の個数 K=10。|推定値-理論値| <= z*SE（z は両側確率 0.005/K の正規分位点）かつ SE <= 0.02*|理論値|。
  本文の図を作った環境: Python 3.12.5、NumPy 1.26.4、SciPy 1.13.1（実行時に画面にも出す）。
"""
import math
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.stats import norm

SEED = 20261225
N = 200_000
K = 10
Z = norm.ppf(1 - 0.005 / K / 2)


def simulate(nu, prop, x0, T, n, rng):
    """n 本の道を同時に作る。戻り値: 時刻 T の状態と反応の回数。残りの内部時間 R を持つ。"""
    nu = np.asarray(nu, dtype=np.int64)
    m, d = nu.shape
    X = np.tile(np.asarray(x0, dtype=np.int64), (n, 1))
    R = rng.exponential(size=(n, m))
    t = np.zeros(n)
    cnt = np.zeros((n, m), dtype=np.int64)
    idx = np.arange(n)
    while idx.size:
        a = prop(X[idx])
        with np.errstate(divide="ignore"):
            dt = np.where(a > 0, R[idx] / np.where(a > 0, a, 1), np.inf)
        k = dt.argmin(axis=1)
        h = dt[np.arange(idx.size), k]
        go = t[idx] + h <= T
        g, kg, hg = idx[go], k[go], h[go]
        R[g] -= a[go] * hg[:, None]
        R[g, kg] = rng.exponential(size=g.size)
        t[g] += hg
        X[g] += nu[kg]
        cnt[g, kg] += 1
        idx = g
    return X, cnt


def main():
    print(f"python {sys.version.split()[0]} numpy {np.__version__} scipy {scipy.__version__} z={Z:.3f}")
    rngs = [np.random.default_rng(s) for s in np.random.SeedSequence(SEED).spawn(8)]
    rows = []

    def cmp(name, sample, truth):
        est = sample.mean()
        se = sample.std(ddof=1) / math.sqrt(sample.size)
        good = abs(est - truth) <= Z * se and se <= 0.02 * abs(truth)
        rows.append(good)
        print(f"{name}: est={est:.5f} true={truth:.5f} SE={se:.5f} diff/SE={(est-truth)/se:+.2f} {'ok' if good else 'NG'}")
        return est, se

    # 1-3: 2A -> 0, c=1, x0=4
    dimer = lambda X: (0.5 * X[:, 0] * (X[:, 0] - 1))[:, None]
    exact = lambda s: 2.4 * np.exp(-s) + 1.6 * np.exp(-6 * s)
    pts = []
    for j, ct in enumerate((0.3, 1.0, 3.0)):
        X, _ = simulate([[-2]], dimer, [4], ct, N, rngs[j])
        e, se = cmp(f"2A->0 mean ct={ct}", X[:, 0].astype(float), float(exact(ct)))
        pts.append((ct, e, se))
    # 4-6: 2A <-> B, kappa=1, (4,0), t=20 の分布（定常分布 1/25,12/25,12/25）
    rev = lambda X: np.stack([X[:, 0] * (X[:, 0] - 1), X[:, 1]], axis=1).astype(float)
    X, _ = simulate([[-2, 1], [2, -1]], rev, [4, 0], 20.0, N, rngs[3])
    for a, q in ((4, 1 / 25), (2, 12 / 25), (0, 12 / 25)):
        cmp(f"2A<->B P(x_A={a})", (X[:, 0] == a).astype(float), q)
    # 7-8: 0<->A の反応の回数, k=3, delta=1, t=2
    bd = lambda k, d: (lambda X: np.stack([np.full(len(X), float(k)), d * X[:, 0]], axis=1))
    X, cnt = simulate([[1], [-1]], bd(3, 1), [0], 2.0, N, rngs[4])
    cmp("E N_birth", cnt[:, 0].astype(float), 6.0)
    cmp("E N_death", cnt[:, 1].astype(float), 6.0 - 3 * (1 - math.exp(-2)))
    # 9-10: 対称な2次の例, x0=2, ct=1
    sym = lambda X: np.repeat((0.5 * X[:, 0] * (X[:, 0] - 1))[:, None], 2, axis=1)
    X, _ = simulate([[1], [-1]], sym, [2], 1.0, 500_000, rngs[5])
    cmp("symmetric mean", X[:, 0].astype(float), 2.0)
    # P(X_t=1) は状態を打ち切った行列指数で求めた値と比べる
    from scipy.linalg import expm
    M = 300
    Q = np.zeros((M, M))
    for i in range(2, M - 1):
        Q[i, i - 1] = Q[i, i + 1] = 0.5 * i * (i - 1)
        Q[i, i] = -i * (i - 1)
    p1 = expm(Q)[2, 1]
    cmp("symmetric P(X=1)", (X[:, 0] == 1).astype(float), float(p1))

    # --- 図 ---
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    rng = rngs[6]
    ts = np.linspace(0, 6, 400)
    for Om, col in ((10, "tab:orange"), (1000, "tab:blue")):
        x, t, tt, xx = 0, 0.0, [0.0], [0.0]
        while t < 6:
            a1, a2 = float(Om), float(x)
            t += rng.exponential(1 / (a1 + a2))
            x += 1 if rng.random() * (a1 + a2) < a1 else -1
            tt.append(t)
            xx.append(x / Om)
        ax[0].step(tt, xx, where="post", lw=0.9, color=col, label=rf"$\Omega={Om}$")
    ax[0].plot(ts, 1 - np.exp(-ts), "k--", lw=1.2, label="ODE")
    ax[0].set_xlim(0, 6)
    ax[0].set_xlabel("$t$")
    ax[0].set_ylabel(r"$X_t/\Omega$")
    ax[0].legend(frameon=False, loc="upper left", ncol=3, fontsize=8)
    ax[0].set_ylim(0, 1.7)
    s = np.linspace(0, 3.2, 300)
    ax[1].plot(s, exact(s), "k-", label="exact")
    ax[1].plot(s, 4 / (1 + 4 * s), "--", color="tab:green", label=r"$4/(1+4ct)$")
    ax[1].plot(s, 1 / (1 - 0.75 * np.exp(-s)), "-.", color="tab:red", label=r"$1/(1-\frac{3}{4}e^{-ct})$")
    ax[1].errorbar([p[0] for p in pts], [p[1] for p in pts], yerr=[Z * p[2] for p in pts], fmt="o", color="tab:blue",
                   label="simulation")
    ax[1].set_xlabel("$ct$")
    ax[1].set_ylabel(r"$E[X_t]$")
    ax[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    out = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch04_sim.pdf"
    fig.savefig(out, metadata={"CreationDate": None})
    print(f"figure: {out.name}; passed {sum(rows)}/{len(rows)}")
    assert len(rows) == K
    sys.exit(0 if all(rows) else 1)


if __name__ == "__main__":
    main()
