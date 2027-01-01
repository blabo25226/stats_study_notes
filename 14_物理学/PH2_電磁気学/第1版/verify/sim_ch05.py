"""PH2 第5章の数値実験（乱数を使う）。基準は結果を見る前に決めた。

実験A：抵抗の回路網とランダムウォーク
  6x6 の格子の36点。隣どうしの辺のコンダクタンスは {1,2,4} から一様に選ぶ（配置のシード 12345）。
  a=(0,0) を電位1、z=(5,5) を電位0にする。
  理論値（連立方程式の解）: 出発点 (1,1),(2,3),(4,1) から z より先に a に着く確率、
  および a から出て a に戻る前に z に着く確率 G_eff/d_a。
実験B：ドルーデの模型の時間平均の速度
  衝突の直後の速度は N(0,3^2)、衝突の間は加速度1で進む。衝突の間の時間は
  平均1の指数分布（理論値1）と、いつも1（理論値0.5）。
  1系列あたり衝突 10^6 回。

シード: 独立な3個（101, 202, 303 を根とする SeedSequence）。
歩行者数: 量とシードの組ごとに 200000。
合否: |推定 - 理論| <= z*SE かつ SE <= 0.02*|理論|。
  比べる数は A が 4x3=12、B が 2x3=6 の計18。z は両側確率 0.005/18 の点。
  SE は、A では二項分布の sqrt(p(1-p)/N)、B では比の推定量のデルタ法。
失敗条件の再現: コンダクタンスを無視して隣を等確率で選ぶ歩行（辺の重みを落とす誤り）は、
  4つの量の少なくとも1つで |推定 - 理論| > z*SE になるはず。ならなければ失敗とする。
"""
import sys
import time

import numpy as np
from scipy.stats import norm

N_WALK = 200_000
N_COLL = 1_000_000
SEEDS = [101, 202, 303]
Z = norm.ppf(1 - 0.005 / 18 / 2)
NX = 6


def build():
    rng = np.random.default_rng(12345)
    n = NX * NX
    G = np.zeros((n, n))
    idx = lambda i, j: i * NX + j
    for i in range(NX):
        for j in range(NX):
            for di, dj in ((1, 0), (0, 1)):
                k, l = i + di, j + dj
                if k < NX and l < NX:
                    g = float(rng.choice([1, 2, 4]))
                    G[idx(i, j), idx(k, l)] = G[idx(k, l), idx(i, j)] = g
    return G


def solve(G, a, z):
    n = len(G)
    d = G.sum(1)
    L = np.diag(d) - G
    V = np.zeros(n)
    V[a] = 1.0
    free = [i for i in range(n) if i not in (a, z)]
    V[free] = np.linalg.solve(L[np.ix_(free, free)], -L[np.ix_(free, [a])].ravel())
    geff = float(L[a] @ V)
    return V, geff, d


def table(P):
    n = len(P)
    deg = int((P > 0).sum(1).max())
    nb = np.zeros((n, deg), dtype=np.int64)
    cum = np.ones((n, deg))
    for i in range(n):
        js = np.nonzero(P[i])[0]
        c = np.cumsum(P[i, js])
        nb[i, :len(js)] = js
        nb[i, len(js):] = js[-1]
        cum[i, :len(js)] = c
        cum[i, len(js) - 1:] = 1.0
    return nb, cum


def walk(nb, cum, start, a, z, rng):
    """start を出て、時刻1以後に初めて a か z に着くまで歩く。z に着いた歩行者の割合を返す。"""
    pos = np.full(N_WALK, start, dtype=np.int64)
    hit_z = 0
    while pos.size:
        u = rng.random(pos.size)
        k = (u[:, None] >= cum[pos]).sum(1)
        pos = nb[pos, k]
        hit_z += int((pos == z).sum())
        pos = pos[(pos != a) & (pos != z)]
    return hit_z / N_WALK


def main():
    t0 = time.time()
    G = build()
    a, z = 0, NX * NX - 1
    V, geff, d = solve(G, a, z)
    starts = [1 * NX + 1, 2 * NX + 3, 4 * NX + 1]
    theory = [V[s] for s in starts] + [geff / d[a]]
    print(f"z={Z:.3f}  G_eff={geff:.6f}  d_a={d[a]:.0f}")
    print("theory:", " ".join(f"{x:.6f}" for x in theory))
    ok = True
    good = table(G / G.sum(1, keepdims=True))
    bad = table((G > 0) / (G > 0).sum(1, keepdims=True))
    bad_detected = False
    for seed in SEEDS:
        streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(10)]
        for label, tab, offset in (("weighted", good, 0), ("unweighted", bad, 4)):
            for q in range(4):
                if q < 3:
                    est = 1 - walk(*tab, starts[q], a, z, streams[offset + q])
                else:
                    est = walk(*tab, a, a, z, streams[offset + q])
                th = theory[q]
                se = np.sqrt(est * (1 - est) / N_WALK)
                passed = abs(est - th) <= Z * se and se <= 0.02 * abs(th)
                if label == "weighted":
                    ok &= bool(passed)
                    print(f"A seed={seed} q={q} est={est:.5f} th={th:.5f} "
                          f"dev={(est - th) / se:+.2f}SE se/th={se / th:.4f} {'ok' if passed else 'NG'}")
                else:
                    bad_detected |= bool(abs(est - th) > Z * se)
                    print(f"  wrong-walk seed={seed} q={q} est={est:.5f} dev={(est - th) / se:+.1f}SE")
        for k, (kind, th) in enumerate((("exp", 1.0), ("fixed", 0.5))):
            rng = streams[8 + k]
            T = rng.exponential(1.0, N_COLL) if kind == "exp" else np.ones(N_COLL)
            U = rng.normal(0.0, 3.0, N_COLL)
            X = U * T + 0.5 * T**2
            est = X.sum() / T.sum()
            se = np.std(X - est * T, ddof=1) / (T.mean() * np.sqrt(N_COLL))
            passed = abs(est - th) <= Z * se and se <= 0.02 * th
            ok &= bool(passed)
            print(f"B seed={seed} {kind}: est={est:.5f} th={th} dev={(est - th) / se:+.2f}SE "
                  f"se/th={se / th:.4f} {'ok' if passed else 'NG'}")
    ok &= bad_detected
    print(f"wrong walk detected: {bad_detected}  elapsed {time.time() - t0:.1f}s")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
