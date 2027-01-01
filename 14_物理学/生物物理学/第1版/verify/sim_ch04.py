"""第4章の乱数の実験。理論値・合格の基準・失敗の条件は、実行の前にここに書いて固定した。

(1) 自由連結鎖（向きが球面上で一様、N=100）と、隣との角の余弦が a=0.8 の鎖（方角は一様、N=50）の E|R|^2（b=1）。
    理論値：定理4.1の N、定理4.4の式。
(2) 曲げの鎖（K=Lp/Δs=10、リンク50本）。隣の向きを exp(K cosθ) の分布から直接引く。
    理論値：定理4.4の式に a=coth K-1/K（定理4.13）。
(3) ラウス模型（玉21個、w=1、kT/κ=1）の中央の玉の1成分の平均二乗変位。玉の座標をオイラー・丸山法で
    刻み wΔt=0.02 で動かす。初期値はエネルギーから直接（隣の差が独立な正規分布）作る。
    理論値：固有モードの和（式 eq:04-msd）。wt=1, 5, 20。

合格の基準：(1)(2) |推定値-理論値| <= 3 標準誤差。(3) <= 3 標準誤差 + 理論値の 3 %（時間刻みの偏りの許容）。
失敗の条件：どれか1点でも基準を超える。刻みを大きくすると (3) は偏りで失敗し、標本を減らすと標準誤差が
大きくなって誤りを見逃す。
シード 1, 2, 3。標本数 (1)(2) 20000、(3) 20000。
"""
import math
import sys

import numpy as np

SEEDS = (1, 2, 3)
M = 20000


def unit(rng, m):
    v = rng.standard_normal((m, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def turn(rng, t, cos):
    """t のまわりに、余弦 cos の角だけ傾けた向き（方角は一様）。"""
    g = rng.standard_normal(t.shape)
    g -= np.sum(g * t, axis=1, keepdims=True) * t
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    return cos[:, None] * t + np.sqrt(np.clip(1 - cos**2, 0, None))[:, None] * g


def chain(rng, N, draw_cos):
    t = unit(rng, M)
    R = t.copy()
    for _ in range(N - 1):
        t = turn(rng, t, draw_cos(rng))
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        R += t
    return np.sum(R * R, axis=1)


def formula(N, a):
    return N * (1 + a) / (1 - a) - 2 * a * (1 - a**N) / (1 - a) ** 2


def rouse(rng, N=21, dt=0.02, times=(1.0, 5.0, 20.0)):
    X = np.concatenate([np.zeros((M, 1)), np.cumsum(rng.standard_normal((M, N - 1)), axis=1)], axis=1)
    mid = N // 2
    x0 = X[:, mid].copy()
    out, step = [], 0
    for t in times:
        while step < round(t / dt):
            d = np.diff(X, axis=1)
            lapx = np.zeros_like(X)
            lapx[:, :-1] += d
            lapx[:, 1:] -= d
            X += lapx * dt + math.sqrt(2 * dt) * rng.standard_normal(X.shape)
            step += 1
        out.append((X[:, mid] - x0) ** 2)
    return out


def rouse_theory(t, N=21):
    p = np.arange(1, N)
    n = N // 2 + 1
    u = math.sqrt(2 / N) * np.cos(p * math.pi * (n - 0.5) / N)
    nu = 4 * np.sin(p * math.pi / (2 * N)) ** 2
    return 2 * t / N + float(np.sum(u**2 * 2 / nu * -np.expm1(-nu * t)))


def main():
    ok = True
    a_bend = 1 / math.tanh(10) - 0.1
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        rows = [("FJC N=100", chain(rng, 100, lambda r: r.uniform(-1, 1, M)), 100.0, 0.0),
                ("a=0.8 N=50", chain(rng, 50, lambda r: np.full(M, 0.8)), formula(50, 0.8), 0.0),
                ("bend K=10 N=50",
                 chain(rng, 50, lambda r: 1 + np.log(r.random(M) * (1 - math.exp(-20)) + math.exp(-20)) / 10),
                 formula(50, a_bend), 0.0)]
        rows += [(f"Rouse wt={t:g}", y, rouse_theory(t), 0.03) for t, y in zip((1.0, 5.0, 20.0), rouse(rng))]
        for name, y, th, bias in rows:
            m, se = float(y.mean()), float(y.std(ddof=1) / math.sqrt(len(y)))
            good = abs(m - th) <= 3 * se + bias * th
            ok &= good
            print(f"seed {seed} {name:16s} est {m:10.4f} se {se:8.4f} theory {th:10.4f} {'OK' if good else 'NG'}")
    print("sim_ch04:", "OK" if ok else "NG")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
