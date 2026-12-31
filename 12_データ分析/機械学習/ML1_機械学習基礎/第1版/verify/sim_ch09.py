"""第9章の数値実験。ソフトマージンの双対を2通りに解く（E1）と、ガウスカーネルの幅の効果（E2）。

以下の合否の基準と失敗条件は、実行の前に書いて固定した。乱数のシードは3個（20260901, 20260902, 20260903）。

E1（双対の2通りの解）
  データ: 2次元、各群20点（n=40）、平均 (±1, 0)、単位共分散の正規分布。C は 0.5 と 5。カーネルは線形と
  ガウス（幅1）。解き方1は scikit-learn の SVC（tol=1e-10）、解き方2は自作の「2変数ずつの座標上昇」。
  合格: (a) 2つの双対の値の相対差が 1e-6 以下、(b) 判定関数の値の差の最大が 1e-4 以下、
  (c) 自作の解の KKT の破れ（y f(x) と α の3分類の関係）の最大が 1e-6 以下、(d) 主の値と双対の値の差が
  相対 1e-6 以下。
  失敗条件: (a)〜(d) のどれか1つでも破れる。

E2（幅の効果）
  データ: X は [-1,1]^2 の一様分布。X の2乗ノルムが 0.5 より小さければ P(Y=+1)=0.9、そうでなければ 0.1
  （ベイズリスク 0.1）。学習 n=100、テスト 4000 点（各反復で引き直す）、C=10、幅 h は 0.02, 0.2, 0.8, 3.2。
  反復は各シードで100回。同じ標本で4つの幅を比べ、差の標準誤差は対応のある差から出す。
  合格: (a) h=0.02 の訓練誤差の平均が 0.03 以下、(b) h=0.02 のテスト誤差の平均が 0.30 以上、
  (c) h=0.8 のテスト誤差が h=0.02 より小さく、対応のある差が標準誤差の4倍を超える。
  失敗条件: (a)〜(c) のどれか1つでも破れる。h=3.2 については基準を置かず、結果を書くだけにする。

モンテカルロの誤差は、反復の間の標準偏差を反復数の平方根で割った標準誤差。
"""
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.svm import SVC

FIG = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch09_sim.pdf"
SEEDS = [20260901, 20260902, 20260903]
HS = [0.02, 0.2, 0.8, 3.2]


def gauss_gram(A, B, h):
    d2 = ((A[:, None, :] - B[None, :, :]) ** 2).sum(axis=2)
    return np.exp(-d2 / (2 * h * h))


def pair_ascent(K, y, C, tol=1e-9, max_iter=200000):
    """双対 max Σα - (1/2) α^T Q α を、2変数ずつ厳密に最大化して解く。

    制約 Σ α y = 0 があるので1変数だけは動かせない。c = y*α とおき、2つの番号 i, j で
    c_i を +t、c_j を -t 動かす。i, j は KKT の破れが最も大きい組を選ぶ。"""
    n = len(y)
    a = np.zeros(n)
    f = np.zeros(n)  # f_k = Σ α_i y_i K(x_k, x_i)
    for _ in range(max_iter):
        r = y - f  # 点 k を余白の上に置く切片
        up = ((y > 0) & (a < C)) | ((y < 0) & (a > 0))  # c を増やせる
        low = ((y > 0) & (a > 0)) | ((y < 0) & (a < C))  # c を減らせる
        i = np.flatnonzero(up)[np.argmax(r[up])]
        j = np.flatnonzero(low)[np.argmin(r[low])]
        gap = r[i] - r[j]
        if gap < tol:
            break
        eta = K[i, i] + K[j, j] - 2 * K[i, j]
        t = gap / eta if eta > 1e-12 else np.inf
        t = min(t,
                C - a[i] if y[i] > 0 else a[i],
                a[j] if y[j] > 0 else C - a[j])
        a[i] += y[i] * t
        a[j] -= y[j] * t
        a[np.abs(a) < 1e-12] = 0.0
        a[np.abs(a - C) < 1e-12] = C
        f += t * (K[:, i] - K[:, j])
    free = (a > 1e-8) & (a < C - 1e-8)
    r = y - f
    if free.any():
        b = r[free].mean()
    else:
        up = ((y > 0) & (a < C)) | ((y < 0) & (a > 0))
        low = ((y > 0) & (a > 0)) | ((y < 0) & (a < C))
        b = 0.5 * (r[up].max() + r[low].min())
    return a, f, b


def e1():
    ok = True
    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        y = np.repeat([1.0, -1.0], 20)
        X = rng.standard_normal((40, 2))
        X[:, 0] += y
        for name, K in (("linear", X @ X.T), ("gauss", gauss_gram(X, X, 1.0))):
            for C in (0.5, 5.0):
                a, f, b = pair_ascent(K, y, C)
                c = a * y
                dual = a.sum() - 0.5 * c @ K @ c
                primal = 0.5 * c @ K @ c + C * np.maximum(0, 1 - y * (f + b)).sum()
                m = SVC(C=C, kernel="precomputed", tol=1e-10).fit(K, y)
                c2 = np.zeros(40)
                c2[m.support_] = m.dual_coef_[0]
                dual2 = np.abs(c2).sum() - 0.5 * c2 @ K @ c2
                dec = m.decision_function(K)
                yf = y * (f + b)
                viol = np.where(a == 0, np.maximum(0, 1 - yf),
                                np.where(a == C, np.maximum(0, yf - 1), np.abs(yf - 1))).max()
                m1 = abs(dual - dual2) / abs(dual)
                m2 = np.abs(f + b - dec).max()
                gap = abs(primal - dual) / abs(dual)
                good = m1 <= 1e-6 and m2 <= 1e-4 and viol <= 1e-6 and gap <= 1e-6
                ok &= good
                n0, nf, nC = (a == 0).sum(), ((a > 0) & (a < C)).sum(), (a == C).sum()
                rows.append((seed, name, C, dual, m1, m2, viol, gap, n0, nf, nC, good))
    for r in rows:
        print("E1 seed=%d %-6s C=%.1f dual=%.6f rel=%.1e dec=%.1e kkt=%.1e gap=%.1e cases=(%d,%d,%d) %s" % r)
    print("E1 max: rel=%.1e dec=%.1e kkt=%.1e gap=%.1e" % tuple(max(r[k] for r in rows) for k in (4, 5, 6, 7)))
    return ok


def one_rep(args):
    ss, = args
    rng = np.random.default_rng(ss)

    def draw(m):
        X = rng.uniform(-1, 1, (m, 2))
        p = np.where((X ** 2).sum(axis=1) < 0.5, 0.9, 0.1)
        return X, np.where(rng.random(m) < p, 1, -1)

    X, y = draw(100)
    T, t = draw(4000)
    out = []
    for h in HS:
        m = SVC(C=10, kernel="rbf", gamma=1 / (2 * h * h), tol=1e-6).fit(X, y)
        out.append((np.mean(m.predict(X) != y), np.mean(m.predict(T) != t)))
    return out


def e2():
    res = {}
    with ProcessPoolExecutor(max_workers=6) as ex:
        for seed in SEEDS:
            kids = np.random.SeedSequence(seed).spawn(100)
            res[seed] = np.array(list(ex.map(one_rep, [(k,) for k in kids], chunksize=5)))
    ok = True
    for seed, a in res.items():
        mean = a.mean(axis=0)
        se = a.std(axis=0, ddof=1) / np.sqrt(len(a))
        d = a[:, 0, 1] - a[:, 2, 1]
        dse = d.std(ddof=1) / np.sqrt(len(d))
        for k, h in enumerate(HS):
            print("E2 seed=%d h=%.2f train=%.4f(%.4f) test=%.4f(%.4f)" % (seed, h, mean[k, 0], se[k, 0], mean[k, 1], se[k, 1]))
        print("E2 seed=%d paired test(0.02)-test(0.8)=%.4f se=%.4f" % (seed, d.mean(), dse))
        ok &= mean[0, 0] <= 0.03 and mean[0, 1] >= 0.30 and d.mean() > 4 * dse
    return ok, res


def figure(res):
    a = np.concatenate(list(res.values()))
    mean = a.mean(axis=0)
    se = a.std(axis=0, ddof=1) / np.sqrt(len(a))
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    ax.errorbar(HS, mean[:, 1], yerr=2 * se[:, 1], marker="o", label="test error")
    ax.errorbar(HS, mean[:, 0], yerr=2 * se[:, 0], marker="s", ls="--", label="training error")
    ax.axhline(0.1, color="gray", lw=0.8, ls=":", label="Bayes risk")
    ax.set_xscale("log")
    ax.set_xticks(HS, [str(h) for h in HS])
    ax.minorticks_off()
    ax.set_xlabel("kernel width h")
    ax.set_ylabel("misclassification rate")
    ax.set_ylim(-0.01, 0.5)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG)


def main():
    import sklearn
    print("python", sys.version.split()[0], "numpy", np.__version__, "sklearn", sklearn.__version__)
    ok1 = e1()
    ok2, res = e2()
    figure(res)
    print("E1", "PASS" if ok1 else "FAIL", "E2", "PASS" if ok2 else "FAIL")
    sys.exit(0 if ok1 and ok2 else 1)


if __name__ == "__main__":
    main()
