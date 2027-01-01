# -*- coding: utf-8 -*-
"""SIM-D20: 分割法の連鎖 X' = phi(phi(X) + h C) の定常期待値を、乱数を使わずに求める。

dX = -X^3 dt + dL (Cauchy), phi(x) = x / sqrt(1 + h x^2)（時間 h/2 の厳密な流れ）。
流れをかける前の状態を v = c tan(theta), c = 1/sqrt(2h) と置くと phi(phi(v)) = c sin(theta)。
theta での定常密度 r は滑らかな核の積分方程式を満たすので、Gauss-Legendre 求積で解く。

実行（2本に分ける。各2分以内）:
  python s7_d20_discrete.py 0.2 0.1 0.05 0.025 0.02
  python s7_d20_discrete.py 0.01
刻みごとの離散の値と、連続極限からの偏りを表示する。
"""
import sys
import time
from math import cos, exp, pi, sin, sqrt

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad

A = 1 / sqrt(2)
NAMES = ("P(|X|<0.1)", "P(||X|-0.707|<0.05)", "E cos X", "E cos 2X")


def continuum():
    """連続極限の密度 1/{pi(1-x^2+x^4)} による値。"""
    p = lambda x: 1 / (pi * (1 - x * x + x ** 4))
    ph = lambda k: exp(-k / 2) * (cos(sqrt(3) / 2 * k) + sin(sqrt(3) / 2 * k) / sqrt(3))
    return np.array([quad(p, -0.1, 0.1)[0], 2 * quad(p, A - 0.05, A + 0.05)[0], ph(1), ph(2)])


def boltzmann():
    """負の対照: exp(-x^4/4) による値。"""
    q = lambda x: exp(-x ** 4 / 4)
    z = quad(q, -np.inf, np.inf)[0]
    g = lambda f, lo, hi: quad(lambda x: f(x) * q(x) / z, lo, hi, epsabs=1e-12)[0]
    one = lambda x: 1.0
    return np.array([g(one, -0.1, 0.1), 2 * g(one, A - 0.05, A + 0.05),
                     g(np.cos, -8, 8), g(lambda x: np.cos(2 * x), -8, 8)])


def nodes(lo, hi, n):
    x, w = leggauss(n)
    return (hi - lo) / 2 * x + (hi + lo) / 2, (hi - lo) / 2 * w


def discrete(h, n):
    """対称性で theta を (0, pi/2) に折り返し、n 点で解く。"""
    c = 1 / sqrt(2 * h)
    t, w = nodes(0.0, pi / 2, n)

    def kernel(tp):
        s, co = np.sin(tp)[:, None], np.cos(tp)[:, None]
        st = np.sin(t)[None, :]
        num, h2 = h * c / pi, (h * co) ** 2
        return num / ((c * s - c * st * co) ** 2 + h2) + num / ((c * s + c * st * co) ** 2 + h2)

    M = kernel(t) * w[None, :]
    lhs = np.eye(n) - M
    lhs[-1, :] = 2 * w          # 1本を正規化 2∫r = 1 に替える
    rhs = np.zeros(n); rhs[-1] = 1.0
    r = np.linalg.solve(lhs, rhs)
    resid = abs(M[-1] @ r - r[-1]) * 2 * w[-1]   # 外した1本の式の食い違い（確率の単位）

    xof = lambda th: c * np.tan(th) / np.sqrt(1 + np.tan(th) ** 2 / 2)   # 観測する点 phi(v)
    # phi の逆 v = x / sqrt(1 - h x^2)
    thof = lambda x: np.arctan(x / sqrt(1 - h * x * x) / c)

    def prob(lo, hi):
        tt, ww = nodes(thof(lo), thof(hi), 40)
        return 2 * ww @ (kernel(tt) @ (w * r))

    x = xof(t)
    vals = np.array([prob(0.0, 0.1), prob(A - 0.05, A + 0.05),
                     2 * w @ (r * np.cos(x)), 2 * w @ (r * np.cos(2 * x))])
    return vals, resid


GRID = {0.2: (400, 600), 0.1: (600, 900), 0.05: (1000, 1500), 0.025: (1800, 2600),
        0.02: (2200, 3200), 0.01: (4000, 5500)}


def table(hs, verbose=True):
    th = continuum()
    out = {}
    for h in hs:
        n1, n2 = GRID[h]
        t0 = time.time()
        a, _ = discrete(h, n1)
        b, res = discrete(h, n2)
        out[h] = (b, np.abs(a - b).max())
        if verbose:
            print(f"h={h}: n={n1},{n2}  max change={np.abs(a - b).max():.1e}  residual={res:.1e}  {time.time() - t0:.0f}s")
            for nm, v, c0 in zip(NAMES, b, th):
                print(f"   {nm:22s} discrete={v:.7f} continuum={c0:.7f} bias={v - c0:+.2e}"
                      f"  bias/h^1.5={(v - c0) / h ** 1.5:+.3f}  bias/h^2={(v - c0) / h ** 2:+.3f}")
    return out


if __name__ == "__main__":
    hs = [float(s) for s in sys.argv[1:]] or [0.2, 0.1, 0.05, 0.025, 0.02, 0.01]
    print("continuum", continuum(), " Boltzmann", boltzmann())
    table(hs)
