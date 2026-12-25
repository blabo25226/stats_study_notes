"""第11章の数値実験：指数的な測度変換による重点サンプリング。

目的: X_i ~ Bernoulli(p=0.3) のとき P(S_n >= 0.6 n)（n = 20, 50, 100）を推定し、
  素朴なモンテカルロ法と、q = 0.6 に傾けた重点サンプリングを比べる。
理論値: 二項分布の確率の和（厳密）。重点サンプリングの2次モーメントも和で厳密に計算する
  （本文 補題「測度変換の等式」）。
シード: 20261125（SeedSequence.spawn で6本の独立な流れ。条件ごと・方法ごとに1本）。
標本数: 各条件 N = 10^6。
合否（実行前に固定。重点サンプリングだけを判定する）:
  1. |推定値 - 厳密値| <= 3.15 * SE（SE は厳密な2次モーメントから。3つをまとめて両側 0.005）
  2. SE / 厳密値 <= 0.02
素朴な方法は合否を決めず、当たり数と理論上の相対SEを記録する（n=100 では当たらないと予想：失敗条件の例）。
最後に、本文の表（重点サンプリングと素朴な方法）に書いた値と照合する。
不合格か、表と合わなければ非0で終了する。
"""
import math
import sys

import numpy as np
import scipy
from scipy import stats

SEED, N = 20261125, 10 ** 6
p, x = 0.3, 0.6

# 本文の表の値（文字列は本文の桁数のまま）：正確な値、当たり数、素朴の相対SE、重点の推定値、重点の相対SE
TABLE = {
    20: ("5.138e-03", 5040, "1.4e-02", "5.1376e-03", "1.5e-03"),
    50: ("1.0589e-05", 19, "3.1e-01", "1.0601e-05", "2.0e-03"),
    100: ("5.130e-10", 0, "4.4e+01", "5.1299e-10", "2.4e-03"),
}


def same(value, text):
    """value を text と同じ桁数に丸めると text になるか"""
    digits = len(text.split("e")[0].split(".")[1])
    return f"{value:.{digits}e}" == text


def main() -> int:
    print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__)
    theta = math.log(x * (1 - p) / (p * (1 - x)))
    Lam = math.log(1 - p + p * math.exp(theta))
    streams = np.random.SeedSequence(SEED).spawn(6)
    failed = False
    for i, n in enumerate([20, 50, 100]):
        k = round(n * x)
        j = np.arange(k, n + 1)
        P = float(stats.binom.pmf(j, n, p).sum())
        m2 = float(np.sum(stats.binom.pmf(j, n, x) * np.exp(2 * (-theta * j + n * Lam))))
        m1 = float(np.sum(stats.binom.pmf(j, n, x) * np.exp(-theta * j + n * Lam)))
        assert abs(m1 / P - 1) < 1e-10, "change of measure identity"
        se = math.sqrt((m2 - P * P) / N)
        s_naive = np.random.default_rng(streams[2 * i]).binomial(n, p, N)
        hits = int((s_naive >= k).sum())
        s = np.random.default_rng(streams[2 * i + 1]).binomial(n, x, N)
        est = float(np.where(s >= k, np.exp(-theta * s + n * Lam), 0.0).mean())
        z = (est - P) / se
        ok = abs(z) <= 3.15 and se / P <= 0.02
        failed |= not ok
        naive_rel = math.sqrt((1 - P) / (P * N))
        print(f"n={n} exact={P:.4e} naive_hits={hits} naive_relSE={naive_rel:.2e} "
              f"IS={est:.5e} IS_relSE={se / P:.2e} z={z:.2f} {'PASS' if ok else 'FAIL'}")
        t = TABLE[n]
        match = (same(P, t[0]) and hits == t[1] and same(naive_rel, t[2])
                 and same(est, t[3]) and same(se / P, t[4]))
        if not match:
            print(f"  table mismatch at n={n}: {t}")
        failed |= not match
    if not failed:
        print("sim_ch11: passed, and the table in the text matches")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
