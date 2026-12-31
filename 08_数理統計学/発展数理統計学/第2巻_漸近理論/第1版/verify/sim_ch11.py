"""第11章の局所検出力の数値実験。基準は実行前にここに固定した（本文の数値実験の節）。

目的: ラプラス誤差の位置の検定（片側5%）の棄却の割合を、第3補題から出る極限値と比べる。
データ: X_i = θ + e_i、e_i はラプラス分布（密度 exp(-|x|)/2、分散2）。
帰無仮説 θ=0、対立仮説 θ=h/sqrt(n)、h=2。
検定: t検定（sqrt(n) Xbar/S > z）、符号検定（n^{-1/2} Σ sgn X_i > z）、
      符号付き順位検定（sqrt(3) n^{-1/2} Σ sgn(X_i) R_i/(n+1) > z）。z=1.6448536。
理論の極限値: Φ(h/√2 - z)、Φ(h - z)、Φ(√3 h/2 - z)。
仮定を外す設定: 独立な n/5 個の値を5回ずつ使う（長さ n）。符号検定だけ。
  帰無の極限 1-Φ(z/√5)、対立の極限 1-Φ((z-2)/√5)（対立は θ=2/sqrt(n) を全観測に加える）。
シード 20261234、反復 R=20000、SeedSequence.spawn で条件ごとに独立な流れ。
合否（n=1600 だけ）: |割合-極限値| <= 3*SE + 0.01。SE=sqrt(p(1-p)/R)、0.01 は有限の n の近似誤差の許容分。
設計書 §3.0（3*SE だけで判定し、反復ごとに子生成器を割り当てる）と違い、0.01 の余裕を足し、
500 反復ごとに1つの子生成器でまとめて作る。3*SE だけの結果は within3se に表示する（合否には使わない）。
n=50 は参考値で合否に使わない。外れてもシードは変えない。
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from math import erf, sqrt

import numpy as np

SEED, R, H = 20261234, 20000, 2.0
Z = 1.6448536269514722
NS = [50, 1600]
CHUNK = 500
Phi = lambda x: 0.5 * (1 + erf(x / sqrt(2)))


def indep(args):
    ss, n, m = args
    rng = np.random.default_rng(ss)
    x = rng.laplace(0.0, 1.0, size=(m, n)) + H / sqrt(n)
    t = sqrt(n) * x.mean(axis=1) / x.std(axis=1, ddof=1)
    sg = np.sign(x)
    s = sg.sum(axis=1) / sqrt(n)
    order = np.argsort(np.abs(x), axis=1)
    sorted_sg = np.take_along_axis(sg, order, axis=1)
    v = sorted_sg @ np.arange(1, n + 1) / (n + 1) / sqrt(n)
    return np.array([(t > Z).sum(), (s > Z).sum(), (sqrt(3) * v > Z).sum()])


def dep(args):
    ss, n, m = args
    rng = np.random.default_rng(ss)
    base = rng.laplace(0.0, 1.0, size=(m, n // 5))
    out = []
    for theta in (0.0, H / sqrt(n)):
        s = 5 * np.sign(base + theta).sum(axis=1) / sqrt(n)
        out.append((s > Z).sum())
    return np.array(out)


def run(fn, ss, n, pool):
    kids = ss.spawn(R // CHUNK)
    return sum(pool.map(fn, [(k, n, CHUNK) for k in kids])) / R


def main():
    print("python", sys.version.split()[0], "numpy", np.__version__)
    root = np.random.SeedSequence(SEED)
    streams = root.spawn(2 * len(NS))
    lim = [Phi(H / sqrt(2) - Z), Phi(H - Z), Phi(sqrt(3) * H / 2 - Z)]
    lim_dep = [1 - Phi(Z / sqrt(5)), 1 - Phi((Z - 2) / sqrt(5))]
    ok = True
    with ProcessPoolExecutor() as pool:
        for i, n in enumerate(NS):
            for fn, ss, limits, name in ((indep, streams[2 * i], lim, "indep"),
                                         (dep, streams[2 * i + 1], lim_dep, "dep")):
                p = run(fn, ss, n, pool)
                for q, target in zip(p, limits):
                    se = sqrt(q * (1 - q) / R)
                    passed = abs(q - target) <= 3 * se + 0.01
                    print(f"{name} n={n}: rate={q:.4f} se={se:.4f} limit={target:.4f} within={passed} "
                          f"within3se={abs(q - target) <= 3 * se}")
                    if n == NS[-1]:
                        ok &= passed
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
