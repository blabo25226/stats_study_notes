"""コーシーノイズの離散化した連鎖の定常値を求積で求める（乱数を使わない）。

連鎖: Y = F(X) = X/sqrt(1+2hX^2)、次の X = Y + C（C は尺度 h のコーシー）。
Y は (-r, r)（r = 1/sqrt(2h)）に値をとる。Y の区間を分割し、遷移確率はコーシーの分布関数の差で厳密に作る。
"""
import math

import numpy as np


def _cdf(x, h):
    return 0.5 + np.arctan(x / h) / np.pi


def discrete_values(h=0.02, n=2400, iters=4000, tol=1e-14):
    r = 1.0 / math.sqrt(2 * h)
    # 原点の近くを細かくした格子
    s = np.linspace(-1.0, 1.0, n + 1)
    edges = r * np.sign(s) * np.abs(s) ** 1.6
    mids = 0.5 * (edges[1:] + edges[:-1])
    inner = edges[1:-1]
    pre = inner / np.sqrt(1.0 - 2 * h * inner * inner)  # F の逆関数
    cdf = _cdf(pre[None, :] - mids[:, None], h)
    P = np.diff(np.hstack([np.zeros((n, 1)), cdf, np.ones((n, 1))]), axis=1)
    v = np.full(n, 1.0 / n)
    for _ in range(iters):
        w = v @ P
        done = np.abs(w - v).sum() < tol
        v = w
        if done:
            break

    def window(a, b):
        return float(v @ (_cdf(b - mids, h) - _cdf(a - mids, h)))

    p0 = window(-0.1, 0.1)
    p1 = window(0.657, 0.757) + window(-0.757, -0.657)
    ecos = float(v @ np.cos(mids)) * math.exp(-h)
    return p0, p1, ecos


def _integrate(f, a, b, n=200001):
    x = np.linspace(a, b, n)
    y = f(x)
    return float((y[:-1] + y[1:]).sum() * (x[1] - x[0]) / 2)


def boltzmann_values():
    w = lambda x: np.exp(-x ** 4 / 4)
    z = _integrate(w, -8, 8)
    return (_integrate(w, -0.1, 0.1) / z, 2 * _integrate(w, 0.657, 0.757) / z,
            _integrate(lambda x: np.cos(x) * w(x), -8, 8) / z)


def limit_values():
    p = lambda x: 1.0 / (np.pi * (1 - x ** 2 + x ** 4))
    p0 = _integrate(p, -0.1, 0.1)
    p1 = 2 * _integrate(p, 0.657, 0.757)
    # E cos X は特性関数の値
    s = math.sqrt(3) / 2
    ecos = math.exp(-0.5) * (math.cos(s) + math.sin(s) / math.sqrt(3))
    return p0, p1, ecos
