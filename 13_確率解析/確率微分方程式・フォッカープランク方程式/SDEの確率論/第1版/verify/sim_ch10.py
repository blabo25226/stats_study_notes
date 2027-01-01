"""第10章の数値実験：折れ線の雑音で動く常微分方程式の解と、ストラトノビッチ型の解の差の次数。

目的
  dX = -X dt + sqrt(1+X^2) o dW, X_0 = 1, T = 1。
  W^n は幅 delta = 2^-n の分点で W と一致する折れ線、x^n は x' = -x + sqrt(1+x^2) (W^n)' の解。
比べる量
  E_sup  = E max_{t: 細かい格子} |x^n_t - X_t|   （全時刻の差）
  E_grid = E max_{t: 幅 delta の分点} |x^n_t - X_t| （分点だけの差）
理論（本文）
  定理10.4 より E_sup は道の差 max|W^n - W| 以下の大きさで、道の差は sqrt(delta log(1/delta)) の程度。
  分点では w の差が 0 で、残るのは Y の差（橋の積分の和と2次の項）で、delta の1次の程度と予想する
  （この予想は本文で証明していない）。
方法
  ドス・サスマンの表現 X = u(W, Y), u(w,y) = sinh(arsinh y + w), Y' = -u/du_y を、
  幅 2^-15 の細かい格子のホイン法で解く。参照解は細かい格子の折れ線で駆動した解。
  参照解の離散化の誤差の目安として、n = 14 の折れ線と参照解の差も出す（回帰には入れない）。
固定した条件（結果を見る前に書いた）
  シード 20261226（SeedSequence で 8 本に分ける）、M = 4000 本、n = 5,6,7,8,9。
合格の基準（結果を見る前に書いた）
  (1) 各 n で、E_sup, E_grid の標準誤差 / 平均 <= 0.02。
  (2) log2 平均を n に回帰した傾きの符号を変えた値（収束の次数）が、
      E_sup は [0.35, 0.60]（理論 1/2。対数の因子のため、有限の n では少し小さく出る）、
      E_grid は [0.85, 1.15]。
  どれかを外れたら非 0 で終わる。
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SEED = 20261226
M = 4000
NPROC = 8
NFINE = 15
LEVELS = [5, 6, 7, 8, 9]
ALL = LEVELS + [14]


def F(w, y):
    e = np.exp(w)
    ch = 0.5 * (e + 1.0 / e)
    sh = e - ch
    r = np.sqrt(1.0 + y * y)
    u = y * ch + r * sh
    return -u / (ch + y * sh / r)


def u_of(w, y):
    return y * np.cosh(w) + np.sqrt(1.0 + y * y) * np.sinh(w)


def run(args):
    seed, m = args
    rng = np.random.default_rng(seed)
    nf = 2 ** NFINE
    h = 1.0 / nf
    nblock = 2 ** min(LEVELS)          # 一番粗い区間ごとに乱数を作る
    per = nf // nblock
    Y = np.ones((len(ALL) + 1, m))     # 行0が参照解
    W0 = np.zeros(m)
    esup = np.zeros((len(ALL), m))
    egrid = np.zeros((len(ALL), m))
    for _ in range(nblock):
        dW = rng.standard_normal((per, m)) * np.sqrt(h)
        W = np.vstack([W0, W0 + np.cumsum(dW, axis=0)])
        w = np.empty((len(ALL) + 1, m))
        wprev = np.empty_like(w)
        wprev[:] = W[0]
        for k in range(per):
            w[0] = W[k + 1]
            for i, n in enumerate(ALL):
                s = 2 ** (NFINE - n)
                a = (k // s) * s
                th = (k + 1 - a) / s
                w[i + 1] = (1 - th) * W[a] + th * W[a + s]
            k1 = F(wprev, Y)
            k2 = F(w, Y + h * k1)
            Y += 0.5 * h * (k1 + k2)
            X = u_of(w, Y)
            d = np.abs(X[1:] - X[0])
            np.maximum(esup, d, out=esup)
            for i, n in enumerate(ALL):
                if (k + 1) % 2 ** (NFINE - n) == 0:
                    np.maximum(egrid[i], d[i], out=egrid[i])
            wprev[:] = w
        W0 = W[-1]
    return esup, egrid


def main():
    seeds = np.random.SeedSequence(SEED).spawn(NPROC)
    with ProcessPoolExecutor(NPROC) as ex:
        res = list(ex.map(run, [(s, M // NPROC) for s in seeds]))
    esup = np.concatenate([r[0] for r in res], axis=1)
    egrid = np.concatenate([r[1] for r in res], axis=1)
    print("numpy", np.__version__, "seed", SEED, "M", M)
    ok = True
    means = {}
    for name, e in (("sup", esup), ("grid", egrid)):
        mean = e.mean(axis=1)
        se = e.std(axis=1, ddof=1) / np.sqrt(M)
        means[name] = mean
        for n, a, b in zip(ALL, mean, se):
            print(f"{name} n={n:2d} mean={a:.5f} se={b:.5f} rel={b / a:.4f}")
        k = len(LEVELS)
        x = np.array(LEVELS, dtype=float)
        slope = -np.polyfit(x, np.log2(mean[:k]), 1)[0]
        bs = [-np.polyfit(x, np.log2(e[:k, j::20].mean(axis=1)), 1)[0] for j in range(20)]
        slope_se = np.std(bs, ddof=1) / np.sqrt(20)
        lo, hi = (0.35, 0.60) if name == "sup" else (0.85, 1.15)
        passed = lo <= slope <= hi and np.all((se / mean)[:k] <= 0.02)
        ok &= bool(passed)
        print(f"{name} order={slope:.3f} se={slope_se:.3f} range=[{lo},{hi}] pass={passed}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pathlib import Path

    d = 2.0 ** -np.array(LEVELS, dtype=float)
    k = len(LEVELS)
    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    ax.loglog(d, means["sup"][:k], "o-", label="all times")
    ax.loglog(d, means["grid"][:k], "s-", label="grid points")
    ax.loglog(d, means["sup"][0] * (d / d[0]) ** 0.5, "k:", label="slope 1/2")
    ax.loglog(d, means["grid"][0] * (d / d[0]) ** 1.0, "k--", label="slope 1")
    ax.set_xlabel(r"width $\delta$")
    ax.set_ylabel("mean of max error")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(Path(__file__).resolve().parent.parent / "figs" / "ch10_rate.pdf")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
