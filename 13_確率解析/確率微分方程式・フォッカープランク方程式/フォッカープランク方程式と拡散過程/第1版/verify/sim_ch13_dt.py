"""第13章の実験Aの補足：時間の刻みの偏りだけを取り出す。

sim_ch13.py の結果を見たあとで加えた比較で、合格の基準は置かない（値を報告するだけ）。
同じブラウン運動の増分を使い、刻み h=0.01 と h/2 の粒子系を並べて進め、
M_N(T)^2 の差（h の値 - h/2 の値）の平均と標準誤差を出す。増分を共有するので、
統計のばらつきの大部分が差し引かれる。
設定：theta=1、N=100、T=40、反復 1000、beta=4 と beta=1、シードは 20261314 から2個。
"""

import numpy as np

N, R, T, H = 100, 1000, 40.0, 0.01

def run(args):
    beta, seed = args
    rng = np.random.default_rng(seed)
    one = np.float32(1.0)
    coarse = np.zeros((R, N), dtype=np.float32)
    fine = np.zeros((R, N), dtype=np.float32)

    def step(x, dt, noise):
        m = x.mean(axis=1, keepdims=True)
        drift = x * (one - x * x) - (x - m)
        drift *= np.float32(dt)
        x += drift
        x += noise

    sd = np.float32(np.sqrt(2 * (H / 2) / beta))
    for _ in range(int(round(T / H))):
        w1 = sd * rng.standard_normal(coarse.shape, dtype=np.float32)
        w2 = sd * rng.standard_normal(coarse.shape, dtype=np.float32)
        step(fine, H / 2, w1)
        step(fine, H / 2, w2)
        step(coarse, H, w1 + w2)
    a = coarse.mean(axis=1, dtype=np.float64) ** 2
    b = fine.mean(axis=1, dtype=np.float64) ** 2
    d = a - b
    return beta, a.mean(), b.mean(), d.mean(), d.std(ddof=1) / np.sqrt(R)

def main():
    seeds = np.random.SeedSequence(20261314).spawn(2)
    for beta, a, b, d, se in map(run, [(4.0, seeds[0]), (1.0, seeds[1])]):
        print(f"beta={beta:g} N={N}: h={a:.5f} h/2={b:.5f} diff={d:.5f} se={se:.5f}")

if __name__ == "__main__":
    main()
