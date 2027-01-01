"""第8章の数値実験。(E1) 最近傍則の誤りと理論の極限、(E2) 次元を上げたときの距離の集中。

以下の基準は、実行して結果を見る前に決めて固定した。

共通
- シードは 20260801, 20260802, 20260803 の3個（独立な実験）。
- 推定値は反復の平均、誤差は反復の間の標準誤差 SE。

E1: X は [0,1]^d の一様分布、eta(x)=x_1。d=1,5。学習の大きさ n=10,100,1000。
- 反復 R=400。各反復で学習用の標本を引き直し、新しい点 T=500 個で
  条件付きの誤りの確率 eta(X)(1-eta(X_N))+(1-eta(X))eta(X_N) を平均する。
  同じ標本で k=3 の条件付きの誤りも計算し、k=1 との対応のある差を出す。
- 理論の極限は k=1 で 1/3、k=3 で 3/10。
- 合格（d=1, n=1000, 各シード）: |平均-1/3| <= 4SE + 1/n（1/n は有限の n の偏りの許容）。
  同じく k=3 は |平均-3/10| <= 4SE + 3/n。
- 合格（d=1, n=1000, 各シード）: k=1 と k=3 の差 > 4SE。
- 失敗: 上のどれかが破れる。d=5 は収束の遅さを見るための参考で、合否に入れない。

E2: 点と新しい点は [0,1]^d の一様分布。d=1,10,100,1000。学習の点 n=1000、反復 R=200。
- 各反復で、D^2 の標準偏差/平均（1000点の中）と、最大距離/最小距離を出す。
- 理論は、新しい点も動かしたときの sqrt(7/(5d))。1回の反復では新しい点を固定するので、
  反復をまたいで、D^2 の1次と2次の平均をまとめてから標準偏差/平均を作る。
- 合格（各シード、各 d）: |推定-理論|/理論 <= 0.05。
- 直線の上の点 X=V(1,...,1) では、標準偏差/平均は d によらず sqrt(7/5) になるはずで、
  合格は各 d で相対誤差 0.05 以下。
"""
import pathlib
import platform
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SEEDS = [20260801, 20260802, 20260803]
NS = [10, 100, 1000]
DIMS1 = [1, 5]
DIMS2 = [1, 10, 100, 1000]
R1, T1 = 400, 500
R2, N2 = 200, 1000


def e1(args):
    seed, d, n = args
    rng = np.random.default_rng([seed, d, n])
    res = np.empty((R1, 2))
    for r in range(R1):
        X = rng.random((n, d))
        Z = rng.random((T1, d))
        dist = (Z * Z).sum(1)[:, None] + (X * X).sum(1)[None, :] - 2 * Z @ X.T
        nb = np.argpartition(dist, 2, axis=1)[:, :3]
        sub = np.take_along_axis(dist, nb, axis=1)
        first = nb[np.arange(T1), sub.argmin(1)]
        eta = Z[:, 0]
        e = X[first, 0]
        res[r, 0] = np.mean(eta * (1 - e) + (1 - eta) * e)
        p = X[nb, 0]  # T1 x 3
        a, b, c = p[:, 0], p[:, 1], p[:, 2]
        vote1 = a * b * c + a * b * (1 - c) + a * (1 - b) * c + (1 - a) * b * c
        res[r, 1] = np.mean(eta * (1 - vote1) + (1 - eta) * vote1)
    mean = res.mean(0)
    se = res.std(0, ddof=1) / np.sqrt(R1)
    diff = res[:, 0] - res[:, 1]
    return (seed, d, n, mean, se, diff.mean(), diff.std(ddof=1) / np.sqrt(R1))


def e2(args):
    seed, d = args
    rng = np.random.default_rng([seed, 100 + d])
    m1 = m2 = l1 = l2 = 0.0
    ratio = []
    for _ in range(R2):
        X = rng.random((N2, d))
        z = rng.random(d)
        D2 = ((X - z) ** 2).sum(1)
        m1 += D2.mean()
        m2 += (D2 ** 2).mean()
        ratio.append(np.sqrt(D2.max() / D2.min()))
        V = rng.random(N2)
        v = rng.random()
        L2 = d * (V - v) ** 2
        l1 += L2.mean()
        l2 += (L2 ** 2).mean()
    m1, m2, l1, l2 = m1 / R2, m2 / R2, l1 / R2, l2 / R2
    rel = np.sqrt(m2 - m1 ** 2) / m1
    rel_line = np.sqrt(l2 - l1 ** 2) / l1
    return (seed, d, rel, rel_line, float(np.median(ratio)))


def main():
    print("python", platform.python_version(), "numpy", np.__version__)
    with ProcessPoolExecutor(max_workers=6) as ex:
        r1 = list(ex.map(e1, [(s, d, n) for s in SEEDS for d in DIMS1 for n in NS]))
        r2 = list(ex.map(e2, [(s, d) for s in SEEDS for d in DIMS2]))
    ok = True
    for seed, d, n, mean, se, dm, dse in r1:
        line = (f"E1 seed={seed} d={d} n={n}: k1 {mean[0]:.4f} (SE {se[0]:.4f}) "
                f"k3 {mean[1]:.4f} (SE {se[1]:.4f}) diff {dm:.4f} (SE {dse:.4f})")
        if d == 1 and n == 1000:
            c1 = abs(mean[0] - 1 / 3) <= 4 * se[0] + 1 / n
            c3 = abs(mean[1] - 3 / 10) <= 4 * se[1] + 3 / n
            cd = dm > 4 * dse
            line += f"  pass={c1},{c3},{cd}"
            ok &= bool(c1 and c3 and cd)
        print(line)
    for seed, d, rel, rel_line, ratio in r2:
        th = np.sqrt(7 / (5 * d))
        c = abs(rel - th) / th <= 0.05
        cl = abs(rel_line - np.sqrt(7 / 5)) / np.sqrt(7 / 5) <= 0.05
        ok &= bool(c and cl)
        print(f"E2 seed={seed} d={d}: rel {rel:.4f} theory {th:.4f} line {rel_line:.4f} "
              f"median max/min {ratio:.3f} pass={c},{cl}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(5.2, 2.3))
    for d, mk in [(1, "o"), (5, "s")]:
        ys = [np.mean([m[0] for s, dd, n, m, se, a, b in r1 if dd == d and n == nn]) for nn in NS]
        es = [2 * np.mean([se[0] for s, dd, n, m, se, a, b in r1 if dd == d and n == nn]) / np.sqrt(3)
              for nn in NS]
        ax[0].errorbar(NS, ys, yerr=es, marker=mk, capsize=3, label=f"d={d}")
    ax[0].axhline(1 / 3, color="gray", ls="--", label="limit 1/3")
    ax[0].axhline(1 / 4, color="gray", ls=":", label="Bayes 1/4")
    ax[0].set_xscale("log")
    ax[0].set_xlabel("n")
    ax[0].set_ylabel("error of 1-NN")
    ax[0].legend(fontsize=6.5, ncol=2, loc="lower center", bbox_to_anchor=(0.56, 0.08))
    rel = [np.mean([r for s, dd, r, l, q in r2 if dd == d]) for d in DIMS2]
    line = [np.mean([l for s, dd, r, l, q in r2 if dd == d]) for d in DIMS2]
    ds = np.logspace(0, 3, 100)
    ax[1].loglog(DIMS2, rel, "o", label="cube")
    ax[1].loglog(ds, np.sqrt(7 / (5 * ds)), color="gray", ls="--", label="sqrt(7/(5d))")
    ax[1].loglog(DIMS2, line, "s-", label="points on a line")
    ax[1].set_xlabel("d")
    ax[1].set_ylabel("sd / mean of $D^2$")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    out = pathlib.Path(__file__).resolve().parents[1] / "figs" / "ch08_sim.pdf"
    fig.savefig(out, metadata={"CreationDate": None})
    print("saved", out.name)
    print("ALL PASS" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
