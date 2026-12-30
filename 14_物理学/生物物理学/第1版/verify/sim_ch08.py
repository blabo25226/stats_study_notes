"""第8章の数値実験（直接法＝ギレスピー法）。細胞を横に並べて同時に進める。

実行の前に決めたこと（結果を見てから変えない）
  シード: 801, 802, 803（SeedSequence で実験ごとに独立な流れを作る）。1シードあたり細胞 40000 個。
  時間の単位は 1/delta_m。すべて 0 個から始め、決めた時刻 T の値を読む（スナップショット）。
  (A) テレグラフモデル k_on=1, k_off=4, k_syn=20, delta_m=1, T=12。
      理論: 平均 4、ファノ因子 1 + 20*4/(5*6) = 11/3。
  (B) 2段階モデル k_m=2, delta_m=1, k_p=5, delta_p=0.2, T=40。
      理論: タンパク質の平均 50、ファノ因子 1 + 5/(1+0.2) = 31/6、mRNAとの共分散 5*2/1.2 = 25/3。
  (C) 2色のレポーター。環境 Z は細胞ごとに 0.5 か 1.5（確率1/2）。2色の mRNA は Z を与えると独立で、
      合成 10*Z、分解 1、T=12。理論: 外因性 CV^2 = 0.25、内因性 CV^2 = 0.1、片方の色のファノ因子 3.5。
  合否: 3シードの平均と理論値の差が、平均の標準誤差（20組に分けた値のばらつきから求める）の 3.3 倍以内
      （両側 0.001 程度。比べる量は8個）で、かつ標準誤差が理論値の 2% 以下。
      どちらかを満たさなければ非0で終わる。
  失敗条件の確認: (B) を T=2 で打ち切ると、定常に達していないことが分かるはず。
      最初に決めた基準は「ファノ因子が理論値から標準誤差の10倍以上ずれる」だったが、最初の実行
      (2026-12-31) でこの基準は満たされなかった（ファノ因子 5.10、z=-2.6。平均は 9.82 で定常値 50 から遠い）。
      ファノ因子だけでは未緩和を見落とす。この結果を見た後で、基準を「平均が理論値 50 から標準誤差の
      10倍以上ずれる」に改めた。(A)〜(C) の合否の基準は変えていない。
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SEEDS = (801, 802, 803)
CELLS = 40000
BATCHES = 20


def gillespie(rng, state, rates, jumps, T):
    """state: (細胞数, 次元)。rates(state, idx) は (細胞数, 反応数)。時刻 T の状態を返す。"""
    t = np.zeros(len(state))
    idx = np.arange(len(state))
    while idx.size:
        a = rates(state[idx], idx)
        cum = np.cumsum(a, axis=1)
        tot = cum[:, -1]
        t_new = t[idx] + rng.exponential(1.0, idx.size) / tot
        go = t_new <= T
        r = (rng.random(idx.size)[:, None] * tot[:, None] >= cum).sum(axis=1)
        idx_go = idx[go]
        state[idx_go] += jumps[r[go]]
        t[idx_go] = t_new[go]
        idx = idx_go
    return state


def telegraph(rng):
    jumps = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])

    def rates(s, idx):
        g, m = s[:, 0], s[:, 1]
        return np.stack([1.0 * (1 - g), 4.0 * g, 20.0 * g, 1.0 * m], axis=1)

    return gillespie(rng, np.zeros((CELLS, 2), dtype=np.int64), rates, jumps, 12.0)


def two_stage(rng, T):
    jumps = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])

    def rates(s, idx):
        m, n = s[:, 0], s[:, 1]
        return np.stack([np.full(len(s), 2.0), 1.0 * m, 5.0 * m, 0.2 * n], axis=1)

    return gillespie(rng, np.zeros((CELLS, 2), dtype=np.int64), rates, jumps, T)


def dual(rng, extrinsic=True):
    jumps = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])
    Z = rng.choice([0.5, 1.5], size=CELLS) if extrinsic else np.ones(CELLS)

    def rates(s, idx):
        k = 10.0 * Z[idx]
        return np.stack([k, 1.0 * s[:, 0], k, 1.0 * s[:, 1]], axis=1)

    return gillespie(rng, np.zeros((CELLS, 2), dtype=np.int64), rates, jumps, 12.0)


def batch_stats(fun, data):
    """全体の推定値と、BATCHES 組に分けて求めた標準誤差。"""
    parts = np.array_split(data, BATCHES)
    vals = np.array([fun(p) for p in parts])
    return fun(data), vals.std(axis=0, ddof=1) / np.sqrt(BATCHES)


def f_tel(s):
    m = s[:, 1]
    return np.array([m.mean(), m.var(ddof=1) / m.mean()])


def f_two(s):
    m, n = s[:, 0], s[:, 1]
    return np.array([n.mean(), n.var(ddof=1) / n.mean(), np.cov(m, n)[0, 1]])


def f_dual(s):
    x, y = s[:, 0].astype(float), s[:, 1].astype(float)
    norm = x.mean() * y.mean()
    ext = np.cov(x, y)[0, 1] / norm
    intr = ((x - y) ** 2).mean() / (2 * norm)
    fano = x.var(ddof=1) / x.mean()
    return np.array([ext, intr, fano])


def run_seed(seed):
    ss = np.random.SeedSequence(seed).spawn(5)
    r = [np.random.default_rng(s) for s in ss]
    out = {}
    out["A"] = batch_stats(f_tel, telegraph(r[0]))
    out["B"] = batch_stats(f_two, two_stage(r[1], 40.0))
    out["C"] = batch_stats(f_dual, dual(r[2]))
    out["Bshort"] = batch_stats(f_two, two_stage(r[3], 2.0))
    if seed == SEEDS[0]:
        out["fig"] = (dual(r[4], extrinsic=False)[:1500], dual(r[2], extrinsic=True)[:1500])
    return out


def make_figure(flat, ext):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Yu Gothic"
    plt.rcParams["pdf.fonttype"] = 42
    rng = np.random.default_rng(1)
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.1), sharex=True, sharey=True)
    for ax, data, title in zip(axes, (flat, ext), ("内因性だけ（Z = 1）", "Z = 0.5 または 1.5")):
        jit = data + rng.uniform(-0.3, 0.3, data.shape)
        ax.plot(jit[:, 0], jit[:, 1], ".", ms=2, color="#1F4E79", alpha=0.5)
        ax.plot([0, 30], [0, 30], color="#A12A2A", lw=0.8)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("レポーター1のmRNAの数 $X_1$（個）", fontsize=9)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("レポーター2のmRNAの数 $X_2$（個）", fontsize=9)
    fig.tight_layout()
    path = Path(__file__).resolve().parent.parent / "figs" / "ch08_dual.pdf"
    fig.savefig(path, metadata={"CreationDate": None})


def main():
    start = time.time()
    print("numpy", np.__version__)
    with ProcessPoolExecutor(max_workers=3) as ex:
        res = list(ex.map(run_seed, SEEDS))
    theory = {
        "A": [4.0, 11 / 3],
        "B": [50.0, 31 / 6, 25 / 3],
        "C": [0.25, 0.1, 3.5],
    }
    ok = True
    for key, th in theory.items():
        vals = np.array([r[key][0] for r in res])
        se = np.sqrt(sum(r[key][1] ** 2 for r in res)) / len(res)
        mean = vals.mean(axis=0)
        for i, t in enumerate(th):
            z = (mean[i] - t) / se[i]
            passed = abs(z) <= 3.3 and se[i] <= 0.02 * t
            ok &= passed
            print(f"{key}{i}: theory {t:.5f} sim {mean[i]:.5f} se {se[i]:.5f} z {z:+.2f} {'OK' if passed else 'NG'}")
    vals = np.array([r["Bshort"][0] for r in res]).mean(axis=0)
    se = np.sqrt(sum(r["Bshort"][1] ** 2 for r in res)) / len(res)
    zf = (vals[1] - 31 / 6) / se[1]
    zm = (vals[0] - 50) / se[0]
    print(f"B short T=2: fano {vals[1]:.3f} (z {zf:+.1f}) mean {vals[0]:.2f} (z {zm:+.0f})")
    ok &= abs(zm) >= 10
    make_figure(*res[0]["fig"])
    print(f"{'PASS' if ok else 'FAIL'}  {time.time() - start:.1f} s")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
