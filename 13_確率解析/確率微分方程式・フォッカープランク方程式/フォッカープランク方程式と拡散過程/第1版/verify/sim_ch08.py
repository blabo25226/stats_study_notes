"""第8章の数値実験: OU過程の固有関数の期待値をオイラー・丸山法で推定し、離散化の偏りと統計誤差を分ける。

実行の前に固定した条件（2026-12-26、結果を見る前に書いた）
  模型     dX = -X dt + sqrt(2) dW、X_0 = 1.5、t = 1
  量       E[He_n(X_t)]、n = 1, 2, 3。厳密な値は exp(-n t) He_n(1.5)
  刻み     h = 0.2, 0.1, 0.05, 0.025
  反復     1つの h につき 1,000,000 本（10万本の組を10個。SeedSequence(20261226).spawn で作る）
  離散化   オイラー・丸山の連鎖は正規分布に従うので、その下での値 E[He_n(Y)] は式で計算できる（統計誤差なし）
  合否     (1) 12個の組合せすべてで |標本平均 - 連鎖の値| <= 3.5 標準誤差
           (2) 離散化の偏り |連鎖の値 - 厳密な値| が、n ごとに h=0.05 と 0.025 の比で 1.8 以上 2.2 以下
  不合格なら非0で終わる。
"""
import math
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SEED, T, X0, M_BLOCK, BLOCKS = 20261226, 1.0, 1.5, 100_000, 10
HS = (0.2, 0.1, 0.05, 0.025)


def he(n, x):
    return [x, x * x - 1, x**3 - 3 * x][n - 1]


def chain_value(n, h):
    steps = round(T / h)
    m = X0 * (1 - h) ** steps
    v = 2 * h * sum((1 - h) ** (2 * k) for k in range(steps))
    if n == 1:
        return m
    if n == 2:
        return m * m + v - 1
    return m**3 + 3 * m * v - 3 * m


def block(args):
    seed, h = args
    rng = np.random.default_rng(seed)
    x = np.full(M_BLOCK, X0)
    for _ in range(round(T / h)):
        x += -x * h + math.sqrt(2 * h) * rng.standard_normal(M_BLOCK)
    return [(he(n, x).sum(), (he(n, x) ** 2).sum()) for n in (1, 2, 3)]


def main():
    seeds = np.random.SeedSequence(SEED).spawn(BLOCKS * len(HS))
    ok = True
    bias = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for i, h in enumerate(HS):
            res = np.array(list(ex.map(block, [(s, h) for s in seeds[i * BLOCKS:(i + 1) * BLOCKS]])))
            total = res.sum(axis=0)
            M = M_BLOCK * BLOCKS
            for n in (1, 2, 3):
                mean = total[n - 1, 0] / M
                se = math.sqrt((total[n - 1, 1] / M - mean**2) / M)
                cv = chain_value(n, h)
                exact = math.exp(-n * T) * he(n, X0)
                bias[n, h] = abs(cv - exact)
                zs = (mean - cv) / se
                ok &= abs(zs) <= 3.5
                print(f"h={h:<6} n={n} exact={exact:+.5f} chain={cv:+.5f} mc={mean:+.5f} se={se:.5f} z={zs:+.2f}")
    for n in (1, 2, 3):
        ratio = bias[n, 0.05] / bias[n, 0.025]
        print(f"bias ratio n={n}: {ratio:.3f}")
        ok &= 1.8 <= ratio <= 2.2
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
