# -*- coding: utf-8 -*-
"""先行ノートと S7・R7 の残りの修正に対する第三者の検算。執筆者のスクリプトは使わない。

  python notes_residual_verify.py weak           弱形式、地形の漸近、不連続なドリフト（乱数なし、数秒）
  python notes_residual_verify.py det 0.1 0.05   SIM-D20 の離散の定常値（乱数なし。h=0.01 は約20秒）
  python notes_residual_verify.py mc 0.02 6000   SIM-D20 のモンテカルロ（h と本数。T=4000、約30秒）

det は、|v|（流れをかける前の状態）の格子上で u を区分線形に補間し、Cauchy 密度との積を閉じた形で
積分して確率行列を作る。格子を2倍ずつ細かくして Richardson 外挿する（s7_d20_discrete.py は theta での Nystrom 法）。
"""
import sys
import time
from math import cos, exp, log, pi, sin, sqrt

import numpy as np
from scipy.integrate import quad

A = 1 / sqrt(2)


def continuum():
    p = lambda x: 1 / (pi * (1 - x * x + x ** 4))
    ph = lambda k: exp(-k / 2) * (cos(sqrt(3) / 2 * k) + sin(sqrt(3) / 2 * k) / sqrt(3))
    return np.array([quad(p, -.1, .1)[0], 2 * quad(p, A - .05, A + .05)[0], ph(1), ph(2)])


# ---------- weak ----------
def weak():
    # (1) dX = X dt + dL（Cauchy）, X_0=0: X_t は尺度 c=e^t-1 の Cauchy 分布。f=(1-x^2)^3 (|x|<1) は C_c^2。
    f = lambda x: (1 - x * x) ** 3 if abs(x) < 1 else 0.0
    df = lambda x: -6 * x * (1 - x * x) ** 2 if abs(x) < 1 else 0.0
    d2f0 = lambda x: -6 * (1 - x * x) ** 2 + 24 * x * x * (1 - x * x) if abs(x) < 1 else 0.0

    def gen(x):      # (1/pi) ∫_0^∞ [f(x+z)+f(x-z)-2f(x)]/z^2 dz
        br = sorted({b for b in (abs(x - 1), abs(x + 1)) if b > 1e-9})
        hi = br[-1]
        g = lambda z: (f(x + z) + f(x - z) - 2 * f(x)) / z ** 2 if z > 1e-5 else d2f0(x)
        s = sum(quad(g, a, b, limit=200)[0] for a, b in zip([0.0] + br[:-1], br))
        return x * df(x) + (s - 2 * f(x) / hi) / pi

    dens = lambda x, c: c / (pi * (c * c + x * x))
    Ef = lambda t: 2 * quad(lambda x: f(x) * dens(x, exp(t) - 1), 0, 1, epsabs=1e-13)[0]
    for t in (0.3, 1.0):
        c, d = exp(t) - 1, 1e-4
        lhs = (Ef(t + d) - Ef(t - d)) / (2 * d)
        rhs = 2 * (quad(lambda x: gen(x) * dens(x, c), 0, 1, limit=200)[0]
                   + quad(lambda x: gen(x) * dens(x, c), 1, 50, limit=300)[0]
                   + quad(lambda x: gen(x) * dens(x, c), 50, np.inf, limit=200)[0])
        print(f"(1) t={t}: d/dt∫f dp = {lhs:.7f}, ∫Lf dp = {rhs:.7f}")
    # (2) 地形の漸近: U=x^2/2+x^4/4, ノイズ sqrt(eps)。Phi - V/eps は x によらないが、log(eps) で発散する
    V = lambda x: x * x + x ** 4 / 2
    for e in (1e-1, 1e-2, 1e-3, 1e-4):
        Z = 2 * quad(lambda y: exp(-V(y * sqrt(e)) / e), 0, 12)[0] * sqrt(e)
        print(f"(2) eps={e:.0e}: Phi-V/eps = {log(Z):+.4f},  (1/2)log(pi eps) = {0.5 * log(pi * e):+.4f}")
    # (3) 局所有界だが不連続なドリフト b=1 (x<0), 2 (x>=0), X_0=-1: t=1 の左右の微分が違う
    X = lambda t: t - 1 if t <= 1 else 2 * (t - 1)
    g = lambda x: (1 - (x - 0.5) ** 2 / 4) ** 3      # x=0 の近くで C_c^2 の関数に一致
    d = 1e-6
    print("(3) 左微分", (g(X(1)) - g(X(1 - d))) / d, " 右微分", (g(X(1 + d)) - g(X(1))) / d)


# ---------- det ----------
def solve(h, n):
    c = 1 / sqrt(2 * h)
    v = c * np.tan(np.linspace(0, pi / 2, n + 1)[:-1])
    y = v / np.sqrt(1 + 2 * h * v ** 2)          # 時間 h の流れ
    P = np.zeros((n, n)); dv = np.diff(v)[None, :]
    for s in (1.0, -1.0):                         # v<0 の側は折り返す
        r = v[None, :] - s * y[:, None]
        dF = np.diff(np.arctan(r / h) / pi, axis=1)
        dG = np.diff(h / (2 * pi) * np.log(r ** 2 + h * h), axis=1)
        w = (dG - r[:, :-1] * dF) / dv
        P[:, :-1] += dF - w; P[:, 1:] += w
        P[:, -1] += 0.5 - np.arctan(r[:, -1] / h) / pi
    assert abs(P.sum(1) - 1).max() < 1e-10
    M = P.T - np.eye(n); M[0] = 1
    p = np.linalg.solve(M, np.eye(n)[0])
    inv = lambda x: x / sqrt(1 - h * x * x)

    def win(lo, hi):
        lo, hi = inv(lo), inv(hi)
        return p @ sum(np.arctan((hi - s * y) / h) - np.arctan((lo - s * y) / h) for s in (1, -1)) / pi
    X = v / np.sqrt(1 + h * v ** 2)               # 観測する点（時間 h/2 の流れ）
    return np.array([win(0, .1), win(A - .05, A + .05), p @ np.cos(X), p @ np.cos(2 * X)])


def det(h):
    N = (750, 1500, 3000) if h >= .02 else (1250, 2500, 5000)
    a, b, c = (solve(h, n) for n in N)
    e1, e2 = (4 * b - a) / 3, (4 * c - b) / 3
    return e2, abs(e2 - e1).max()


# ---------- mc ----------
def mc(h, R, T=4000, seed=912345678):
    from numba import njit, prange

    @njit(parallel=True)
    def sim(h, R, nb, n, seed):
        out = np.zeros((R, 4)); a7 = 1 / np.sqrt(2.0)
        for i in prange(R):
            np.random.seed(seed + i)
            v = 0.0; s0 = 0.0; s1 = 0.0; s2 = 0.0; s3 = 0.0
            for k in range(nb + n):
                # Cauchy 乱数は正規乱数の比
                v = v / np.sqrt(1 + 2 * h * v * v) + h * np.random.standard_normal() / np.random.standard_normal()
                if k >= nb:
                    x = abs(v) / np.sqrt(1 + h * v * v)
                    s0 += x < 0.1; s1 += abs(x - a7) < 0.05
                    c = np.cos(x); s2 += c; s3 += 2 * c * c - 1
            out[i] = np.array([s0, s1, s2, s3]) / n
        return out
    r = sim(h, R, round(20 / h), round(T / h), seed + int(1e5 * h) * 5000)
    return r.mean(0), r.std(0, ddof=1) / sqrt(R)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "weak"
    np.set_printoptions(precision=7, suppress=True, linewidth=150)
    t0 = time.time()
    if mode == "weak":
        weak()
    elif mode == "det":
        for h in map(float, sys.argv[2:]):
            v, ch = det(h)
            b = v - continuum()
            print(f"h={h} 離散の定常値 {v} 外挿の変化 {ch:.0e}  偏り", [f"{x:+.1e}" for x in b],
                  " 窓/h^2", b[:2] / h ** 2, " cos/h^1.5", b[2:] / h ** 1.5)
    else:
        h, R = float(sys.argv[2]), int(sys.argv[3])
        m, se = mc(h, R)
        print(f"h={h} R={R} 推定 {m} SE {se} z {(m - det(h)[0]) / se}")
    print(f"{time.time() - t0:.0f}s")
