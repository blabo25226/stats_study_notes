"""MB2 第7章の数値実験と図。

目的: 不足量 w_J(T)（行列指数関数で計算）が「時刻 T までに箱を一度でも出た確率」であること（定理7.3）を、
直接法の道で確かめる。モデルは合成 0->A（率 k=10）と分解（率 x、delta=1）、x0=0、T=5、J={0..N}。

実行前に固定した条件（2026-12-26、実行の前に書いた）:
  シード: numpy.random.SeedSequence(20261227).spawn(3)
  反復数: 各シード 100000 本
  比較: N = 12, 15, 18, 21 の4通り x 3シード = 12 個
  合格: |推定値 - w_J| <= 3.6 * sqrt(w_J (1-w_J) / 100000)
        （3.6 は両側確率 0.005/12 に対応する値の切り上げ）
  失敗を意図した比較: 「T に箱の外にいる割合」を w_J の推定値とする。同じ基準で不合格にならなければ失敗。
  失敗したら非0で終わる。結果を見てから基準やシードを変えない。

追記（実行の後）: 分解能の条件 SE <= 0.02 w_J は上の基準に入れていなかった。出力の SE/w で確かめると
  N=21 の3個（約0.032）だけが満たさないので、本文では参考値としている。
"""
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import expm
from scipy.stats import poisson

K, DELTA, T, M = 10.0, 1.0, 5.0, 100000
NS = [12, 15, 18, 21]
SEED = 20261227
HERE = pathlib.Path(__file__).resolve().parent


def box(N):
    A = np.zeros((N + 1, N + 1))
    for x in range(N + 1):
        A[x, x] -= K + DELTA * x
        if x < N:
            A[x + 1, x] += K
        if x > 0:
            A[x - 1, x] += DELTA * x
    return A


def run(ss):
    rng = np.random.default_rng(ss)
    x = np.zeros(M, dtype=np.int64)
    top = np.zeros(M, dtype=np.int64)  # これまでの最大
    t = np.zeros(M)
    alive = np.arange(M)
    while alive.size:
        xa = x[alive]
        a0 = K + DELTA * xa
        t[alive] += rng.exponential(1.0, alive.size) / a0
        go = t[alive] <= T
        alive, xa, a0 = alive[go], xa[go], a0[go]
        up = rng.random(alive.size) * a0 < K
        x[alive] = xa + np.where(up, 1, -1)
        top[alive] = np.maximum(top[alive], x[alive])
    return [(np.mean(top > N), np.mean(x > N)) for N in NS]


def main():
    with ProcessPoolExecutor(3) as ex:
        res = list(ex.map(run, np.random.SeedSequence(SEED).spawn(3)))
    exact_w = [1 - expm(box(N) * T)[:, 0].sum() for N in NS]
    ok_right = ok_wrong_rejected = 0
    for s, r in enumerate(res):
        for N, w, (ever, now) in zip(NS, exact_w, r):
            se = np.sqrt(w * (1 - w) / M)
            good = abs(ever - w) <= 3.6 * se
            bad_rejected = abs(now - w) > 3.6 * se
            ok_right += good
            ok_wrong_rejected += bad_rejected
            print(f"seed{s} N={N} w={w:.6f} ever={ever:.6f} z={(ever-w)/se:+.2f} now={now:.6f} "
                  f"SE={se:.6f} SE/w={se/w:.4f} pass={good} wrong_rejected={bad_rejected}")
    print(f"right passed {ok_right}/12, wrong rejected {ok_wrong_rejected}/12")

    # 図
    plt.rcParams.update({"font.family": "Yu Gothic", "pdf.fonttype": 42, "axes.unicode_minus": False})
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.3))
    ts = np.linspace(0, T, 60)
    mean = K / DELTA * (1 - np.exp(-DELTA * ts))
    cols = ["C0", "C1", "C2", "C3"]
    for N, c in zip(NS, cols):
        step = expm(box(N) * (ts[1] - ts[0]))
        v = np.zeros(N + 1)
        v[0] = 1
        w = []
        for _ in ts:
            w.append(max(1 - v.sum(), 1e-12))
            v = step @ v
        ax[0].semilogy(ts, w, c=c, label=f"N={N}")
        ax[0].semilogy(ts, np.maximum(poisson.sf(N, mean), 1e-12), c=c, ls=":")
    ax[0].set_ylim(1e-6, 1.5)
    ax[0].set_xlabel("t")
    ax[0].set_ylabel("確率")
    ax[0].legend(fontsize=8, loc="lower right")
    Ns = np.arange(8, 27)
    err, ws = [], []
    for N in Ns:
        pj = expm(box(N) * T)[:, 0]
        truth = poisson.pmf(np.arange(N + 1), mean[-1])
        err.append(np.abs(truth - pj).sum() + poisson.sf(N, mean[-1]))
        ws.append(1 - pj.sum())
    ax[1].semilogy(Ns, ws, c="k", label=r"$w_J(5)$")
    ax[1].semilogy(Ns, err, "o", mfc="none", c="C0", label=r"$\|p-p^J\|_1$")
    for r in res:
        ax[1].semilogy(NS, [max(e, 1e-7) for e, _ in r], "x", c="C3")
    ax[1].plot([], [], "x", c="C3", label="乱数実験")
    ax[1].set_xlabel("N")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    out = HERE.parent / "figs" / "ch07_leak.pdf"
    fig.savefig(out)
    print("figure:", out.name, "max |err - w| =", max(abs(a - b) for a, b in zip(err, ws)))
    if ok_right != 12 or ok_wrong_rejected != 12:
        sys.exit(1)


if __name__ == "__main__":
    main()
