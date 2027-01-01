# -*- coding: utf-8 -*-
"""SIM-D20 の確認実行（別の種、h=0.01 を含む4つの刻み）。

判定基準は実行の前に固定した。
  主判定: |推定 - 離散の理論値| <= 4 SE          （離散の理論値は s7_d20_discrete.py が乱数なしで計算）
  副判定: |推定 - 連続極限|     <= 4 SE + h^1.5  （以前の許容幅の確認）
種は SeedSequence(20261224, spawn_key=(3, 20))。

実行（2本に分ける。乱数の系列は刻みごとに決めてあるので、分けても結果は同じ）:
  python -u s7_d20_confirm.py 0.1 0.05 0.02 control
  python -u s7_d20_confirm.py 0.01
"""
import sys
import time
from math import sqrt

import numpy as np
from numba import njit

from s7_d20_discrete import GRID, NAMES, boltzmann, continuum, discrete

HS = (0.1, 0.05, 0.02, 0.01)
R, T, BURN, GAP = 1000, 4000, 20, 0.2


@njit
def path(rng, h, nb, ns, thin, cauchy):
    x = 0.0
    p0 = 0.0; p7 = 0.0; c1 = 0.0; c2 = 0.0; m = 0
    a7 = 1 / np.sqrt(2.0)
    for k in range(nb + ns):
        x = x / np.sqrt(1 + x * x * h)
        if cauchy:
            x += h * np.tan(np.pi * (rng.random() - 0.5))
        else:
            x += np.sqrt(2 * h) * rng.standard_normal()
        x = x / np.sqrt(1 + x * x * h)
        if k >= nb and k % thin == 0:
            a = abs(x)
            p0 += a < 0.1
            p7 += abs(a - a7) < 0.05
            c1 += np.cos(x); c2 += np.cos(2 * x)
            m += 1
    return p0 / m, p7 / m, c1 / m, c2 / m


def run(rng, h, n_paths, cauchy=True):
    r = np.array([path(rng, h, round(BURN / h), round(T / h), max(1, round(GAP / h)), cauchy)
                  for _ in range(n_paths)])
    return r.mean(0), r.std(0, ddof=1) / sqrt(n_paths)


def main(args):
    todo = [h for h in HS if not args or str(h) in args]
    cont, bol = continuum(), boltzmann()
    kids = np.random.SeedSequence(20261224, spawn_key=(3, 20)).spawn(len(HS) + 1)
    n_main = n_sub = 0
    for h, kid in zip(HS, kids):
        if h not in todo:
            continue
        t0 = time.time()
        m, se = run(np.random.default_rng(kid), h, R)
        d = discrete(h, GRID[h][0])[0]   # 点数を増やしても 3e-8 以下しか変わらない
        print(f"h={h}  (R={R}, T={T}, {time.time() - t0:.0f}s)")
        for j, nm in enumerate(NAMES):
            ok1 = abs(m[j] - d[j]) <= 4 * se[j]
            ok2 = abs(m[j] - cont[j]) <= 4 * se[j] + h ** 1.5
            n_main += ok1; n_sub += ok2
            rej = [abs(m[j] - bol[j]) > 4 * se[j] + B for B in (0.0, h ** 1.5)]
            print(f"  {nm:20s} est={m[j]:.6f} SE={se[j]:.6f} | 離散 {d[j]:.6f} z={(m[j] - d[j]) / se[j]:+.2f} {'OK' if ok1 else 'NG'}"
                  f" | 連続 {cont[j]:.6f} z={(m[j] - cont[j]) / se[j]:+.2f} B={h ** 1.5:.5f} {'OK' if ok2 else 'NG'}"
                  f" | Boltzmann {bol[j]:.5f} 棄却 {rej[0]}/{rej[1]}")
    n = len(todo) * len(NAMES)
    print(f"主判定 {n_main}/{n}、副判定 {n_sub}/{n}（棄却の欄は主判定/副判定の許容幅）")
    if args and "control" not in args:
        return
    d = discrete(0.02, GRID[0.02][0])[0]
    m, se = run(np.random.default_rng(kids[-1]), 0.02, 200, cauchy=False)
    print("負の対照（ノイズを sqrt2 dW に替える, h=0.02）:")
    for j, nm in enumerate(NAMES):
        print(f"  {nm:20s} est={m[j]:.6f} SE={se[j]:.6f}  安定ノイズの離散の値 {d[j]:.6f}  Boltzmann {bol[j]:.6f}")
    print(f"  窓の確率の比 {m[1] / m[0]:.4f}（安定ノイズ {cont[1] / cont[0]:.4f}、Boltzmann {bol[1] / bol[0]:.4f}）")


if __name__ == "__main__":
    main(sys.argv[1:])
