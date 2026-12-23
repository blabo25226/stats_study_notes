"""設計書 R7 の査読で残った4項目の検算。

(1) B05: 平均遷移時間（低い固定点の整数点から高い固定点まで）を正の項だけの漸化式で求める。
(2) D15: 正弦50モードで打ち切ったときの E u(1/2)^2。
(3) L05: 逆過程を Euler-Maruyama 法で解いたときの、全体の分散と山の中の分散。
(4) D13: 観測時間 T=10 のドリフト推定量の標準偏差。

使い方: python r7_open_items_check.py b05 d15 l05 d13
乱数の種は 20261224 に固定する。
"""
import sys
import numpy as np
from scipy.optimize import brentq

SEED = 20261224


def b05():
    b = lambda x: 0.1 + 4 * x ** 4 / (16 + x ** 4)
    f = lambda x: b(x) - x
    grid = np.linspace(0.01, 5, 2000)
    roots = [brentq(f, u, v) for u, v in zip(grid[:-1], grid[1:]) if f(u) * f(v) < 0]
    print("fixed points", np.round(roots, 5))
    for V in (5, 10, 20, 40):
        lo, hi = round(roots[0] * V), round(roots[-1] * V)
        # e[n]: n から n+1 へ初めて移るまでの平均時間。e[n] = {1 + d(n) e[n-1]} / birth(n)
        e, total = 0.0, 0.0
        for n in range(hi):
            e = (1 + n * e) / (V * b(n / V))
            if n >= lo:
                total += e
        print("V", V, "from", lo, "to", hi, "mean time %.3e" % total)


def d15():
    k = np.arange(1, 51)
    print("50 modes", float((2 * np.sin(k * np.pi / 2) ** 2 / (2 * np.pi ** 2 * k ** 2)).sum()), "limit", 1 / 8)


def l05():
    rng = np.random.default_rng(SEED)
    M, T = 400000, 5.0
    for h in (0.02, 0.01, 0.005):
        n = round(T / h)
        x = rng.standard_normal(M) * 1.0
        for i in range(n):
            t = T - i * h
            m, v = 2 * np.exp(-t), 0.25 * np.exp(-2 * t) + 1 - np.exp(-2 * t)
            score = (-x + m * np.tanh(m * x / v)) / v
            x = x + (x + 2 * score) * h + np.sqrt(2 * h) * rng.standard_normal(M)
        s = np.sign(x)
        print("h", h, "total var %.4f" % x.var(), "within var %.4f" % np.var(x - 2 * s),
              "SE within %.4f" % (0.25 * np.sqrt(2 / M)), "weight %.4f" % np.mean(x > 0))


def d13():
    rng = np.random.default_rng(SEED)
    R, dt = 20000, 0.01
    for T in (10, 100):
        n = round(T / dt)
        rho, s = np.exp(-dt), np.sqrt((1 - np.exp(-2 * dt)) / 2)
        r = R if T == 10 else 4000
        x = rng.standard_normal(r) * np.sqrt(0.5)
        a = np.zeros(r); c = np.zeros(r)
        for _ in range(n):
            y = rho * x + s * rng.standard_normal(r)
            a += x * y; c += x * x
            x = y
        th = -np.log(np.maximum(a / c, 1e-12)) / dt
        print("T", T, "mean %.4f" % th.mean(), "sd %.4f" % th.std(), "asymptotic", round(np.sqrt(2 / T), 4))


if __name__ == "__main__":
    for name in sys.argv[1:]:
        print("==", name)
        globals()[name]()
