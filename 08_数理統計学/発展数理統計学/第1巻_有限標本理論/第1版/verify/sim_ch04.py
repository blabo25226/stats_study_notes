"""第4章の数値実験：ロジスティック回帰で最尤推定量が存在しない割合を、線形計画の分離判定で測る。

結果を見る前に固定した設定と基準（変えない）:
- 切片なし。x_i は独立な p 次元標準正規、y_i は x と独立に確率 1/2 で 0/1。
- (p, n) は PAIRS、反復 R = 4000。
- シード numpy.random.default_rng(20261223 + 4) から、設定ごと、反復ごとに spawn した子生成器を使う。
- 判定: s_i = 2y_i - 1 とし、 max sum_i s_i x_i・a  s.t. s_i x_i・a >= 0, -1 <= a_j <= 1 の最適値が 1e-7 より大きければ
  分離あり（最尤推定量なし）。最適化の「収束」では判定しない。
- 理論値 q = 2^{1-n} sum_{k<p} C(n-1,k)（Cover の数え上げ）。標準誤差 sqrt(q(1-q)/R)。
- 合否: 全設定で |実測 - q| <= 3 標準誤差。1つでも外れたら非0で終了する。
"""
import math
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import linprog

PAIRS = [(2, 3), (2, 4), (2, 8), (5, 8), (5, 10), (5, 15), (10, 20), (10, 30)]
R = 4000
CHUNK = 500
TOL = 1e-7


def theory(p: int, n: int) -> float:
    return sum(math.comb(n - 1, k) for k in range(p)) / 2 ** (n - 1)


def separated(x: np.ndarray, y: np.ndarray) -> bool:
    m = (2 * y - 1)[:, None] * x
    res = linprog(-m.sum(axis=0), A_ub=-m, b_ub=np.zeros(len(y)), bounds=[(-1, 1)] * x.shape[1], method="highs")
    if res.status != 0:
        raise RuntimeError(res.message)
    return -res.fun > TOL


def chunk(args) -> int:
    p, n, rngs = args
    count = 0
    for rng in rngs:
        x = rng.standard_normal((n, p))
        y = rng.integers(0, 2, size=n)
        count += separated(x, y)
    return count


def main() -> int:
    root = np.random.default_rng(20261223 + 4)
    settings = root.spawn(len(PAIRS))
    jobs, owner = [], []
    for i, ((p, n), g) in enumerate(zip(PAIRS, settings)):
        kids = g.spawn(R)
        for j in range(0, R, CHUNK):
            jobs.append((p, n, kids[j:j + CHUNK]))
            owner.append(i)
    total = [0] * len(PAIRS)
    with ProcessPoolExecutor() as ex:
        for i, c in zip(owner, ex.map(chunk, jobs)):
            total[i] += c
    failed = 0
    print("p n theory observed se z")
    for (p, n), c in zip(PAIRS, total):
        q = theory(p, n)
        se = math.sqrt(q * (1 - q) / R)
        obs = c / R
        z = (obs - q) / se
        failed += abs(z) > 3
        print(f"{p} {n} {q:.4f} {obs:.4f} {se:.4f} {z:+.2f}")
    print("PASS" if not failed else f"FAIL: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
