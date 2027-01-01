"""SV4 第7章の図「2種類の道」の座標を作る。

乱数の種 SEED は、20270102 から順に調べて次の条件を満たす最初のものとして選んだ
（ウィーナー過程とガンマ過程の違いが図で見えるようにするためで、無作為な1例ではない）。
- 4本とも値が図の範囲 [-1.5, 8] に収まる。
- ウィーナー過程の道の少なくとも1本が限界 c=4 を超え（値が 4.5 以上）、その後 3.5 以下に戻る。
- ガンマ過程の2本はどちらも限界を超える。
実行すると、種と addplot の座標を出力する。check_ch07.py は本文の座標をこの結果と照合する。
"""
import numpy as np

STEP, T_END, C = 0.15, 6.0, 4.0
N = int(round(T_END / STEP))


def paths(seed):
    """[ウィーナー1, ウィーナー2, ガンマ1, ガンマ2]（nu=sigma=1、alpha=beta=1）。"""
    rng = np.random.default_rng(seed)
    w = STEP + np.sqrt(STEP) * rng.standard_normal((2, N))
    g = rng.gamma(STEP, 1.0, size=(2, N))
    return [np.r_[0.0, np.cumsum(x)] for x in (*w, *g)]


def ok(p):
    if min(x.min() for x in p) < -1.5 or max(x.max() for x in p) > 8:
        return False
    back = any((x >= C + 0.5).any() and (x[np.argmax(x >= C + 0.5):] <= C - 0.5).any() for x in p[:2])
    return back and all(x[-1] >= C for x in p[2:])


def find_seed(start=20270102):
    seed = start
    while not ok(paths(seed)):
        seed += 1
    return seed


def coords(x):
    return "".join(f"({round(k * STEP, 2):g},{round(float(v), 2) + 0.0:g})" for k, v in enumerate(x))


if __name__ == "__main__":
    s = find_seed()
    print("SEED", s)
    for x in paths(s):
        print(coords(x))
