"""第12章の数値実験：確率的PCA、等方な分散を0に近づけたEM、k-means、t-SNE。

目的と合否の基準は、実行の前にここへ固定した。
  乱数: 各実験で SeedSequence(根).spawn(本数)。根は E1=1201、E2=1202、E3=1203、E4=1204。
  E1（確率的PCAの閉じた解。d=5, q=2, n=200、母共分散 W0 W0^T + 0.5 I、シード3本）
      閉じた解、EM、BFGS（W と log σ² の数値最適化）を同じ標本で比べる。
      合否（シードごと）: 平均対数尤度で 閉じた解 >= EM - 1e-8 かつ >= BFGS - 1e-8、
      閉じた解との差が EM、BFGS とも 1e-6 以内、σ² の相対差 1e-3 以内、
      列空間への射影行列の差（フロベニウス）1e-3 以内。
    失敗条件の設定（合否ではなく記録）: S=diag(3,3,1)、q=1 では、EM の初期値ごとに
      列空間が違い、対数尤度は一致する。
  E2（ε→0。n=60, d=2, K=3、混合比 (0.5,0.3,0.2)、シード3本）
      ε = 1, 0.1, 0.01, 0.001。δ を「各点の2番目に近い中心までの2乗距離 - 最も近い中心までの2乗距離」
      の最小値とする。
      合否: すべてのシードと ε で、負担率と0-1の割り当ての差の最大値が
      (K max π / min π) exp(-δ/(2ε)) + 1e-12 以下。
  E3（一様分布。中身にまとまりはない）
      1次元の一様分布から n=200000 点、K=2,3,4、ロイド法を初期値10組で実行して最小の J を使う。シード3本。
      合否: （群内平方和/全平方和）と 1/K^2 の差が 0.005 以下。
      図: 正方形の一様分布 600 点に K=2,3,5 の k-means（図だけ。合否なし）。
  E4（t-SNE。自作。2群各50点、d=10、標準偏差 1 と 5、中心間距離 D=50 と 250、
      perplexity 15、反復 1000、初期の誇張 4 を50回、学習率 50、シード5本。D の2条件は同じ乱数を使う）
      地図の上の量: 半径 = 群の中心からの2乗距離の平均の平方根。距離 = 2群の中心の距離。
      合否: T1 すべてのシードと D で、半径の比（大きい群/小さい群）が 2.5 未満（データでは約5）。
            T2 すべてのシードで、(距離/小さい群の半径) の D=250 と D=50 の比が 2 未満（データでは約5）。
            T3 すべての実行で、地図の上の最近傍が同じ群の点の割合が 0.99 以上（群が分かれていること）。
失敗条件: E1〜E4 の合否が1つでも外れたら非0で終了する。シードを変えて通るまで試さない。
限界: E4 は1つの模型と1組の調整値の観察で、t-SNE の一般の性質の証明ではない。
"""
import pathlib
import platform
import sys
from concurrent.futures import ProcessPoolExecutor

import matplotlib
import numpy as np
import scipy
from scipy.optimize import minimize

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"


def loglik(W, s2, S):
    d = S.shape[0]
    C = W @ W.T + s2 * np.eye(d)
    return -0.5 * (d * np.log(2 * np.pi) + np.linalg.slogdet(C)[1] + np.trace(np.linalg.solve(C, S)))


def closed(S, q):
    lam, U = np.linalg.eigh(S)
    lam, U = lam[::-1], U[:, ::-1]
    s2 = lam[q:].mean()
    return U[:, :q] * np.sqrt(lam[:q] - s2), s2


def em_ppca(S, W, s2=1.0, iters=20000):
    d, q = W.shape
    for _ in range(iters):
        Minv = np.linalg.inv(W.T @ W + s2 * np.eye(q))
        SW = S @ W
        Wn = SW @ np.linalg.inv(s2 * np.eye(q) + Minv @ W.T @ SW)
        s2n = np.trace(S - SW @ Minv @ Wn.T) / d
        done = np.abs(Wn - W).max() < 1e-12 and abs(s2n - s2) < 1e-13
        W, s2 = Wn, s2n
        if done:
            break
    return W, s2


def proj(W):
    U = np.linalg.svd(W, full_matrices=False)[0]
    return U @ U.T


def e1(ss):
    rng = np.random.default_rng(ss)
    d, q, n = 5, 2, 200
    W0 = np.array([[2, 0], [1, 1], [0, 1.5], [0.5, 0], [0, 0.5]])
    X = rng.standard_normal((n, q)) @ W0.T + np.sqrt(0.5) * rng.standard_normal((n, d))
    Xc = X - X.mean(0)
    S = Xc.T @ Xc / n
    Wc, sc = closed(S, q)
    We, se = em_ppca(S, rng.standard_normal((d, q)))

    def neg(t):
        return -loglik(t[:-1].reshape(d, q), np.exp(t[-1]), S)

    res = minimize(neg, np.r_[rng.standard_normal(d * q), 0.0], method="BFGS",
                   options={"gtol": 1e-9, "maxiter": 5000})
    Wb, sb = res.x[:-1].reshape(d, q), np.exp(res.x[-1])
    lc, le, lb = loglik(Wc, sc, S), loglik(We, se, S), loglik(Wb, sb, S)
    out = dict(lc=lc, gap_em=lc - le, gap_bfgs=lc - lb, s2=sc,
               ds=max(abs(se - sc), abs(sb - sc)) / sc,
               dp=max(np.linalg.norm(proj(We) - proj(Wc)), np.linalg.norm(proj(Wb) - proj(Wc))))
    out["ok"] = (min(out["gap_em"], out["gap_bfgs"]) >= -1e-8 and max(out["gap_em"], out["gap_bfgs"]) <= 1e-6
                 and out["ds"] <= 1e-3 and out["dp"] <= 1e-3)
    return out


def e2(ss):
    rng = np.random.default_rng(ss)
    n, K = 60, 3
    X = rng.standard_normal((n, 2)) * 2
    mu = X[rng.choice(n, K, replace=False)] + 0.1 * rng.standard_normal((K, 2))
    pi = np.array([0.5, 0.3, 0.2])
    A = ((X[:, None, :] - mu[None]) ** 2).sum(2)
    As = np.sort(A, 1)
    delta = (As[:, 1] - As[:, 0]).min()
    H = np.eye(K)[A.argmin(1)]
    km = (H.T @ X) / H.sum(0)[:, None]
    rows, ok = [], True
    for eps in [1, 0.1, 0.01, 0.001]:
        L = np.log(pi) - A / (2 * eps)
        L -= L.max(1, keepdims=True)
        R = np.exp(L)
        R /= R.sum(1, keepdims=True)
        err = np.abs(R - H).max()
        bound = K * pi.max() / pi.min() * np.exp(-delta / (2 * eps))
        dmu = np.abs((R.T @ X) / R.sum(0)[:, None] - km).max()
        ok &= bool(err <= bound + 1e-12)
        rows.append((eps, err, bound, dmu))
    return delta, rows, ok


def lloyd(X, K, rng, starts=10, iters=300):
    best = (np.inf, None, None)
    for _ in range(starts):
        mu = X[rng.choice(len(X), K, replace=False)].copy()
        lab = None
        for _ in range(iters):
            D = np.stack([((X - m) ** 2).sum(1) for m in mu], 1)
            new = D.argmin(1)
            if lab is not None and np.array_equal(new, lab):
                break
            lab = new
            for k in range(K):
                if np.any(lab == k):
                    mu[k] = X[lab == k].mean(0)
        J = ((X - mu[lab]) ** 2).sum()
        if J < best[0]:
            best = (J, lab, mu)
    return best


def e3(ss):
    rng = np.random.default_rng(ss)
    X = rng.random((200000, 1))
    tot = ((X - X.mean(0)) ** 2).sum()
    return [lloyd(X, K, rng)[0] / tot for K in (2, 3, 4)]


def p_matrix(X, perp):
    D = ((X[:, None, :] - X[None]) ** 2).sum(2)
    n = len(X)
    P = np.zeros((n, n))
    target = np.log(perp)
    for i in range(n):
        a = np.delete(D[i], i)
        a = a - a.min()
        lo, hi = 0.0, None
        beta = 1.0 / np.median(a)
        for _ in range(100):
            w = np.exp(-beta * a)
            p = w / w.sum()
            h = -(p[p > 0] * np.log(p[p > 0])).sum()
            if h > target:
                lo = beta
                beta = beta * 2 if hi is None else (lo + hi) / 2
            else:
                hi = beta
                beta = (lo + hi) / 2
        P[i, np.arange(n) != i] = p
    return (P + P.T) / (2 * n)


def tsne(P, rng, iters=1000, lr=50.0):
    n = len(P)
    Y = 1e-2 * rng.standard_normal((n, 2))
    V = np.zeros_like(Y)
    for t in range(iters):
        diff = Y[:, None, :] - Y[None]
        N = 1 / (1 + (diff ** 2).sum(2))
        np.fill_diagonal(N, 0)
        Q = N / N.sum()
        PP = 4 * P if t < 50 else P
        G = 4 * (((PP - Q) * N)[:, :, None] * diff).sum(1)
        V = (0.5 if t < 250 else 0.8) * V - lr * G
        Y = Y + V
        Y -= Y.mean(0)
    return Y


def e4(ss):
    rng = np.random.default_rng(ss)
    m, d = 50, 10
    ZA, ZB = rng.standard_normal((m, d)), rng.standard_normal((m, d))
    start = rng.integers(2**31)
    lab = np.r_[np.zeros(m, int), np.ones(m, int)]
    out = {}
    for D in (50, 250):
        e = np.zeros(d)
        e[0] = D
        X = np.vstack([ZA, 5 * ZB + e])
        Y = tsne(p_matrix(X, 15), np.random.default_rng(start))
        cA, cB = Y[:m].mean(0), Y[m:].mean(0)
        rA = np.sqrt(((Y[:m] - cA) ** 2).sum(1).mean())
        rB = np.sqrt(((Y[m:] - cB) ** 2).sum(1).mean())
        DY = ((Y[:, None] - Y[None]) ** 2).sum(2)
        np.fill_diagonal(DY, np.inf)
        out[D] = dict(ratio=rB / rA, sep=np.linalg.norm(cA - cB) / rA,
                      nn=np.mean(lab[DY.argmin(1)] == lab), X=X, Y=Y)
    return out


def figures(tsne_run):
    rng = np.random.default_rng(np.random.SeedSequence(1203).spawn(4)[3])
    X = rng.random((600, 2))
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))
    for ax, K in zip(axes, (2, 3, 5)):
        _, lab, mu = lloyd(X, K, rng)
        for k in range(K):
            ax.scatter(*X[lab == k].T, s=5, marker="os^Dv"[k], color=f"C{k}")
        ax.scatter(*mu.T, s=80, marker="x", color="black")
        ax.set_title(f"K = {K}", fontsize=10)
        ax.set_aspect("equal")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
    fig.tight_layout()
    fig.savefig(FIGS / "ch12_uniform.pdf", metadata={"CreationDate": None})
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    X = tsne_run[50]["X"]
    panels = [("data, D = 50 (axes 1, 2)", X[:, :2]), ("t-SNE, D = 50", tsne_run[50]["Y"]),
              ("t-SNE, D = 250", tsne_run[250]["Y"])]
    for ax, (title, Z) in zip(axes, panels):
        ax.scatter(*Z[:50].T, s=8, marker="o", color="C0")
        ax.scatter(*Z[50:].T, s=8, marker="^", color="C1")
        ax.set_title(title, fontsize=9)
        ax.set_aspect("equal", adjustable="datalim")
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(FIGS / "ch12_tsne.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def main():
    print("versions:", platform.python_version(), np.__version__, scipy.__version__, matplotlib.__version__)
    with ProcessPoolExecutor(max_workers=6) as ex:
        f1 = [ex.submit(e1, s) for s in np.random.SeedSequence(1201).spawn(3)]
        f2 = [ex.submit(e2, s) for s in np.random.SeedSequence(1202).spawn(3)]
        f3 = [ex.submit(e3, s) for s in np.random.SeedSequence(1203).spawn(3)]
        f4 = [ex.submit(e4, s) for s in np.random.SeedSequence(1204).spawn(5)]
        r1, r2, r3, r4 = ([f.result() for f in fs] for fs in (f1, f2, f3, f4))
    fails = []
    for i, o in enumerate(r1):
        print(f"E1 seed{i}: loglik={o['lc']:.6f} gap_em={o['gap_em']:.1e} gap_bfgs={o['gap_bfgs']:.1e} "
              f"s2={o['s2']:.4f} ds={o['ds']:.1e} dproj={o['dp']:.1e} ok={o['ok']}")
        if not o["ok"]:
            fails.append("E1")
    S = np.diag([3.0, 3.0, 1.0])
    rng = np.random.default_rng(1)
    for _ in range(3):
        W, s2 = em_ppca(S, rng.standard_normal((3, 1)))
        u = W[:, 0] / np.linalg.norm(W)
        print(f"E1 tie: u={np.round(u, 4)} s2={s2:.6f} loglik={loglik(W, s2, S):.8f}")
    for i, (delta, rows, ok) in enumerate(r2):
        print(f"E2 seed{i}: delta={delta:.4f} ok={ok} " +
              "; ".join(f"eps={e}: err={a:.2e} bound={b:.2e} dmu={c:.2e}" for e, a, b, c in rows))
        if not ok:
            fails.append("E2")
    arr = np.array(r3)
    target = 1 / np.array([2, 3, 4]) ** 2
    print("E3 ratio mean:", np.round(arr.mean(0), 5), "se:", np.round(arr.std(0, ddof=1) / np.sqrt(3), 6),
          "max dev:", np.abs(arr - target).max())
    if np.abs(arr - target).max() > 0.005:
        fails.append("E3")
    for D in (50, 250):
        for key in ("ratio", "sep", "nn"):
            v = np.array([o[D][key] for o in r4])
            print(f"E4 D={D} {key}: mean={v.mean():.3f} se={v.std(ddof=1) / np.sqrt(len(v)):.3f} "
                  f"min={v.min():.3f} max={v.max():.3f}")
    rel = np.array([o[250]["sep"] / o[50]["sep"] for o in r4])
    print(f"E4 sep(250)/sep(50): mean={rel.mean():.3f} se={rel.std(ddof=1) / np.sqrt(len(rel)):.3f} max={rel.max():.3f}")
    if not all(o[D]["ratio"] < 2.5 for o in r4 for D in (50, 250)):
        fails.append("E4-T1")
    if not np.all(rel < 2):
        fails.append("E4-T2")
    if not all(o[D]["nn"] >= 0.99 for o in r4 for D in (50, 250)):
        fails.append("E4-T3")
    FIGS.mkdir(exist_ok=True)
    figures(r4[0])
    print("FAILED:" if fails else "ALL PASSED", fails if fails else "")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
