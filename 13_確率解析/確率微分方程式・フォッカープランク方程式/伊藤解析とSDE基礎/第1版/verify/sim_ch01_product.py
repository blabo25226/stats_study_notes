"""第1章 演習1.7（enshu:01-C1）の数値実験：積 y_n = prod(1 + Δ_iW) の極限と期待値。

事前に固定した設定（結果を見る前に書いた。変えない）
  目的: T=1 で、(1) E[y_n]=1、(2) y_n -> exp(W_T-1/2)（確率収束）、(3) E[exp(W_T)]=e^{1/2} を確かめる。
  シード: 20261226（SeedSequence.spawn で 20 ブロックに分ける）。道の数 M=20000。
  刻み: 2^-10 で作り、n=16, 64, 256, 1024 等分に間引く（同じ道を使う）。
  比較（k=5 個）: 4つの n での E[y_n]（理論値 1）と、E[exp(W_T)]（理論値 e^{1/2}）。
  合否: |推定-理論| <= z*SE（z は両側 0.005/k）かつ SE <= 0.02*理論。
        P(|y_n - exp(W_T-1/2)| > 0.1) の推定値が n とともに減り、n=1024 で 0.05 以下。
  失敗条件: 上のどれか1つでも外れたら非0で終了する。
"""
import platform
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy
from scipy.stats import norm

SEED, M, BLOCKS = 20261226, 20000, 20
FINE = 1024
NS = [16, 64, 256, 1024]


def block(ss):
    rng = np.random.default_rng(ss)
    m = M // BLOCKS
    dw = rng.standard_normal((m, FINE)) / np.sqrt(FINE)
    y = [np.prod(1 + dw.reshape(m, n, FINE // n).sum(axis=2), axis=1) for n in NS]
    return np.stack(y + [dw.sum(axis=1)])


def main():
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}, seed {SEED}, M {M}")
    with ProcessPoolExecutor(max_workers=4) as ex:
        data = np.concatenate(list(ex.map(block, np.random.SeedSequence(SEED).spawn(BLOCKS))), axis=1)
    w = data[-1]
    z = norm.isf(0.005 / (len(NS) + 1) / 2)
    ok = True
    rows = [(f"E[y_{n}]", data[i], 1.0) for i, n in enumerate(NS)] + [("E[exp(W_T)]", np.exp(w), np.exp(0.5))]
    for name, v, th in rows:
        mean, se = v.mean(), v.std(ddof=1) / np.sqrt(M)
        good = abs(mean - th) <= z * se and se <= 0.02 * th
        ok &= bool(good)
        print(f"{name:12s} mean={mean:.4f} theory={th:.4f} SE={se:.4f} diff/SE={(mean-th)/se:+.2f} {'OK' if good else 'NG'}")
    lim = np.exp(w - 0.5)
    p = [float(np.mean(np.abs(data[i] - lim) > 0.1)) for i in range(len(NS))]
    for n, q in zip(NS, p):
        print(f"P(|y_{n} - exp(W_T-1/2)| > 0.1) = {q:.4f} (SE {np.sqrt(q*(1-q)/M):.4f})")
    good = all(a > b for a, b in zip(p, p[1:])) and p[-1] <= 0.05
    ok &= good
    print("decreasing and last <= 0.05:", "OK" if good else "NG")
    print(f"z={z:.3f}")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
