"""第1章の実験 E1: OU過程の連続観測の最尤推定量の偏りと漸近分散。

以下は結果を見る前に固定した設定と基準である。

設定
  dX = -theta X dt + sigma dW, theta = 1, sigma = 0.7, X0 は定常分布 N(0, sigma^2/(2 theta))。
  厳密な遷移分布で刻み h = 0.002 の経路を作る（経路の離散化誤差はない）。
  T = 20, 100, 500 は同じ経路の先頭部分を使う（3つの T の誤差は独立でない）。反復 3000。
  乱数は numpy.random.default_rng([20261226, ブロック番号])、ブロックは 250 本ずつ 12 個。
推定量
  A: 閉形式 (sigma^2 T + X0^2 - X_T^2) / (2 S_h)。S_h は X^2 の台形和（離散化誤差は S_h だけ）。
  A2: 同じ経路を 10 点おき（刻み 0.02）に間引いた S で作った A。離散化の影響を見る。
  B: 伊藤和（左端点） -sum X dX / sum X^2 h。
  C: 台形和 -sum (X_i + X_{i+1})/2 dX / sum X^2 h。第1章の命題では 0 に近づく。
理論値
  偏りの厳密値は check_ch01.py の数値積分（T=20: 0.0975, 100: 0.0199, 500: 0.0040 付近）。
  形式的な主要項は 2/T。T Var の極限は 2 theta = 2。
合否の基準（すべて満たせば合格。満たさなければ非0で終わる）
  (1) T=500 で、T Var(A)/(2 theta) が [0.9, 1.15] に入る（設計書の失敗条件）。
  (2) 各 T で、|A の偏りの標本平均 - 厳密値| <= 4 * モンテカルロ標準誤差。
  (3) 各 T で、同じ経路の |A - A2| の平均が、A の偏りの標準誤差の 0.5 倍以下。
  (4) 各 T で、C の平均の絶対値が、A の平均の 0.2 倍以下。

1回目の実行の後に書き足した事項（基準(1)〜(4)は変えていない）
  1回目は基準(3)だけが不合格だった（3つの T で 0.505〜0.560）。品質基準 7.4 に従い、引数 --rerun で
  シード 20261227、反復 12000 の再実行を1回だけ行う（実行前に決めた）。
  基準(3)は作り方が誤っていた。経路ごとの |A - A2| の平均には、平均 0 で偏りに影響しないゆらぎが
  入るので、反復を増やすと標準誤差との比は大きくなる。偏りへの影響を見る量 |mean(A - A2)|/SE は、
  結果を見た後で加えた参考値であり、合否には使わない。
"""
import pathlib
import sys
from multiprocessing import Pool

import numpy as np

THETA, SIGMA, H = 1.0, 0.7, 0.002
TS = (20, 100, 500)
BLOCK, NBLOCK, SEED = 250, 12, 20261226
EXACT = {20: 0.0975, 100: 0.0199, 500: 0.0040}


def block(arg):
    seed, k = arg
    rng = np.random.default_rng([seed, k])
    phi = np.exp(-THETA * H)
    sd = SIGMA * np.sqrt((1 - phi**2) / (2 * THETA))
    x0 = rng.standard_normal(BLOCK) * SIGMA / np.sqrt(2 * THETA)
    x = x0.copy()
    # 和: X^2（左端点）, X^2（10点おき、左端点）, X_i dX, dX^2
    s2 = np.zeros(BLOCK)
    s2c = np.zeros(BLOCK)
    ito = np.zeros(BLOCK)
    out, done, chunk = {}, 0, 500
    path = np.empty((chunk + 1, BLOCK))
    for T in TS:
        n = round(T / H)
        while done < n:
            m = min(chunk, n - done)
            z = rng.standard_normal((m, BLOCK)) * sd
            path[0] = x
            for i in range(m):
                path[i + 1] = phi * path[i] + z[i]
            p = path[: m + 1]
            s2 += np.einsum("ij,ij->j", p[:-1], p[:-1])
            c = p[:-1:10]  # done は 500 の倍数なので間引きの位置はそろう
            s2c += np.einsum("ij,ij->j", c, c)
            ito += np.einsum("ij,ij->j", p[:-1], np.diff(p, axis=0))
            x = p[m].copy()
            done += m
        num = SIGMA**2 * T + x0**2 - x**2
        trap = H * (s2 + 0.5 * (x**2 - x0**2))
        trapc = 10 * H * (s2c + 0.5 * (x**2 - x0**2))
        left = H * s2
        trap_sum = 0.5 * (x**2 - x0**2)  # 中点の和は望遠鏡和で厳密にこうなる
        out[T] = np.stack([num / (2 * trap), num / (2 * trapc), -ito / left, -trap_sum / left])
    return out


def main():
    rerun = "--rerun" in sys.argv
    seed, nblock = (20261227, 4 * NBLOCK) if rerun else (SEED, NBLOCK)
    print(f"python {sys.version.split()[0]}, numpy {np.__version__}, seed {seed}, reps {BLOCK * nblock}")
    with Pool(8) as pool:
        res = pool.map(block, [(seed, k) for k in range(nblock)])
    ok = True
    hist = {}
    print("T  estimator  mean-theta  SE  T*Var/(2theta)")
    for T in TS:
        a = np.concatenate([r[T] for r in res], axis=1)
        N = a.shape[1]
        for name, v in zip(("A", "A2", "B", "C"), a):
            bias = v.mean() - (THETA if name != "C" else 0.0)
            se = v.std(ddof=1) / np.sqrt(N)
            print(f"{T:4d} {name:3s} {bias:+.5f} {se:.5f} {T * v.var(ddof=1) / (2 * THETA):.3f}")
        A, A2, C = a[0], a[1], a[3]
        se = A.std(ddof=1) / np.sqrt(N)
        ratio = T * A.var(ddof=1) / (2 * THETA)
        d = np.abs(A - A2).mean()
        print(f"     |bias-exact|/SE={abs(A.mean() - THETA - EXACT[T]) / se:.2f}  mean|A-A2|/SE={d / se:.3f}"
              f"  mean C={C.mean():.4f}  (post-hoc) |mean(A-A2)|/SE={abs((A - A2).mean()) / se:.4f}")
        if T == 500 and not 0.9 <= ratio <= 1.15:
            ok = False
        if abs(A.mean() - THETA - EXACT[T]) > 4 * se:
            ok = False
        if d > 0.5 * se:
            ok = False
            print("     criterion (3) failed")
        if abs(C.mean()) > 0.2 * abs(A.mean()):
            ok = False
        hist[T] = np.sqrt(T) * (A - THETA)

    print("PASS" if ok else "FAIL (pre-registered criteria)")
    if rerun:
        sys.exit(0 if ok else 1)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "Yu Gothic", "pdf.fonttype": 42, "font.size": 9,
                         "axes.unicode_minus": False})
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3), sharey=True)
    z = np.linspace(-5, 7, 300)
    for ax, T in zip(axes, TS):
        ax.hist(hist[T], bins=np.linspace(-5, 7, 49), density=True, color="#9bb7d4")
        ax.plot(z, np.exp(-z**2 / (4 * THETA)) / np.sqrt(4 * np.pi * THETA), color="#1F4E79")
        ax.axvline(hist[T].mean(), color="#A12A2A", lw=1)
        ax.set_title(f"T = {T}")
        ax.set_xlabel("√T (推定値 − θ)")
    axes[0].set_ylabel("密度")
    fig.tight_layout()
    figs = pathlib.Path(__file__).resolve().parent.parent / "figs"
    figs.mkdir(exist_ok=True)
    fig.savefig(figs / "ch01_e1.pdf", metadata={"CreationDate": None})
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
