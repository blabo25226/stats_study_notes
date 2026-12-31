"""第3章の数値実験。合否の基準は実行の前にここで固定した。

実験1: dX = -X^3 dt + dL（L はコーシー過程）の定常分布。
  分割法（4次の流れを厳密に解き、尺度 h のコーシー増分を足す）の連鎖を h=0.02 で回す。
  2万本の道を T=20 まで進めた後、時間1ごとに200回記録する。
  合格: 3量 P(|X|<0.1), P(||X|-0.707|<0.05), E cos X の推定値が、離散化した連鎖の定常値
        （check_ch03.py と同じ求積で計算）から 3.29 SE 以内。
  対照: ボルツマン分布 exp(-x^4/4) の 2つの窓の確率は、3.29 SE を超えて外れる。
  SE は道ごとの平均（道は独立）から求める。
実験2: dX = -X dt + dJ（率 k=2、大きさは平均1の指数分布）の X_20（X_0=0）を厳密に 2x10^5 回作る。
  合格: 平均2, 分散2, P(X>6)=7e^{-6} との差が 3.29 SE 以内。
  対照: 正規分布 N(2,2) の P(Y>6) は 3.29 SE を超えて外れる。
乱数の種: SeedSequence(20270103) から各実験に子を作る。
不合格があれば非0で終わる。
"""
import math
import sys

import numpy as np

from chain_ch03 import discrete_values, boltzmann_values

Z = 3.29
ss = np.random.SeedSequence(20270103)
s1, s2 = ss.spawn(2)
failed = []


def check(name, est, se, target, expect_pass=True):
    z = (est - target) / se
    ok = (abs(z) <= Z) if expect_pass else (abs(z) > Z)
    print(f"{name}: est={est:.5f} se={se:.5f} target={target:.5f} z={z:+.2f} {'OK' if ok else 'NG'}")
    if not ok:
        failed.append(name)


def cauchy_chain():
    rng = np.random.default_rng(s1)
    h, n, burn, rec, every = 0.02, 20000, 1000, 200, 50
    x = np.zeros(n)
    acc = np.zeros((3, n))

    def step(x):
        y = x / np.sqrt(1.0 + 2.0 * h * x * x)
        u = rng.random(n, dtype=np.float32).astype(np.float64)
        return y + h * np.tan(np.pi * (u - 0.5))

    for _ in range(burn):
        x = step(x)
    for _ in range(rec):
        for _ in range(every):
            x = step(x)
        a = np.abs(x)
        acc[0] += a < 0.1
        acc[1] += np.abs(a - 0.707) < 0.05
        acc[2] += np.cos(x)
    acc /= rec
    disc = discrete_values(h)
    bolt = boltzmann_values()
    names = ["P(|X|<0.1)", "P(||X|-0.707|<0.05)", "E cos X"]
    for i, name in enumerate(names):
        est = acc[i].mean()
        se = acc[i].std(ddof=1) / math.sqrt(n)
        check("chain " + name, est, se, disc[i])
        if i < 2:
            check("control Boltzmann " + name, est, se, bolt[i], expect_pass=False)


def burst():
    rng = np.random.default_rng(s2)
    k, delta, m, T, M = 2.0, 1.0, 1.0, 20.0, 200000
    counts = rng.poisson(k * T, M)
    total = int(counts.sum())
    owner = np.repeat(np.arange(M), counts)
    times = rng.random(total) * T
    sizes = rng.exponential(m, total)
    x = np.bincount(owner, weights=sizes * np.exp(-delta * (T - times)), minlength=M)
    mean = x.mean()
    check("burst mean", mean, x.std(ddof=1) / math.sqrt(M), 2.0)
    d2 = (x - mean) ** 2
    check("burst var", d2.mean(), d2.std(ddof=1) / math.sqrt(M), 2.0)
    p = (x > 6).mean()
    se = math.sqrt(p * (1 - p) / M)
    check("burst P(X>6)", p, se, 7 * math.exp(-6))
    normal_tail = 0.5 * math.erfc((6 - 2) / math.sqrt(2) / math.sqrt(2))
    check("control normal P(Y>6)", p, se, normal_tail, expect_pass=False)


if __name__ == "__main__":
    cauchy_chain()
    burst()
    if failed:
        print("FAILED:", failed)
        sys.exit(1)
    print("all passed")
