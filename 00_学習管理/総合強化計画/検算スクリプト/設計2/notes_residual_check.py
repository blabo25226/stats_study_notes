# -*- coding: utf-8 -*-
"""先行ノートと設計書S7の残りの修正についての数値確認（乱数なし）。

1. dX = X dt + dL（Cauchy）, X_0 = 0 で、|x cos x| の切断した積分が log M に比例して増えること。
2. 小ジャンプの Gauss 近似: Asmussen–Rosinski の条件 sigma(k sigma(e) ^ e)/sigma(e) -> 1 と、
   十分条件 sigma(e)/e -> infinity が、原子をもつ Levy 測度では一致しないこと。
   nu = sum_n n delta_{x_n}, x_n = exp(-n^2)。
3. Gamma 過程（nu = c e^{-bz}/z dz）では sigma(e)/e -> sqrt(c/2) で、Gauss 近似が成り立たないこと。
4. y -> (e^{y1} cos y2, e^{y1} sin y2) は Jacobi 行列式が正だが単射でないこと。
"""
import numpy as np
from scipy.integrate import quad

# 1
t = 1.0
c = np.exp(t) - 1
print("1. Cauchy の尺度", c)
prev = None
for M in (1e2, 1e3, 1e4, 1e5):
    x = np.linspace(0, M, int(40 * M) + 1)   # 周期 pi に対して刻み 0.025
    y = 2 * np.abs(x * np.cos(x)) * c / (np.pi * (x * x + c * c))
    v = float(np.sum((y[1:] + y[:-1]) / 2) * (x[1] - x[0]))
    print(f"   M={M:.0e}  integral={v:.4f}" + ("" if prev is None else f"  増分={v - prev:.4f}"))
    prev = v
print(f"   予想される増分 (4c/pi^2) log 10 = {4 * c / np.pi ** 2 * np.log(10):.4f}")


# 2: 対数で計算する。sigma(e)^2 = sum_{x_n <= e} n x_n^2
def log_sigma(n0, terms=6):
    """x_{n0} <= e < x_{n0-1} のときの log sigma(e)"""
    n = np.arange(n0, n0 + terms)
    a = np.log(n) - 2.0 * n ** 2
    return 0.5 * (a[0] + np.log(np.sum(np.exp(a - a[0]))))


def first_index(loge):
    """x_n <= e となる最小の n"""
    return max(1, int(np.ceil(np.sqrt(max(-loge, 0)) - 1e-12)))


print("2. nu = sum n delta_{exp(-n^2)}")
xi = np.array([0.5, 1.0, 2.0, 3.0])
for n0 in (5, 20, 100, 1000):
    ls = log_sigma(n0)
    top = -(n0 - 1.0) ** 2 - 1e-9 * n0 ** 2      # e を x_{n0-1} の直前にとる
    ratio = np.exp(ls - top)
    ar = []
    for k in (0.1, 1.0, 10.0):
        m = first_index(min(np.log(k) + ls, top))
        ar.append(np.exp(log_sigma(m) - ls))
    # 正規化した補償付き小ジャンプの和（t=1）の特性指数
    n = np.arange(n0, n0 + 6)
    z = np.exp(-n.astype(float) ** 2 - ls)
    psi = np.array([np.sum(n * (np.exp(1j * u * z) - 1 - 1j * u * z)) for u in xi])
    err = np.abs(np.exp(psi) - np.exp(-xi ** 2 / 2)).max()
    print(f"   n={n0:5d}  sigma/e={ratio:.2e}  条件の比(k=0.1,1,10)={np.round(ar, 6)}  特性関数の差={err:.4f}")

# 3
print("3. Gamma 過程")
for cc in (0.25, 1.0, 4.0):
    e = 1e-6
    s2 = quad(lambda z: cc * z * np.exp(-z), 0, e, epsabs=0)[0]
    s = np.sqrt(s2)
    ek = min(0.5 * s, e)
    s_k = np.sqrt(quad(lambda z: cc * z * np.exp(-z), 0, ek, epsabs=0)[0])
    print(f"   c={cc}: sigma/e={s / e:.6f}  sqrt(c/2)={np.sqrt(cc / 2):.6f}  条件の比(k=0.5)={s_k / s:.4f}")

# 4
g = lambda y: np.array([np.exp(y[0]) * np.cos(y[1]), np.exp(y[0]) * np.sin(y[1])])
print("4.", g([0.3, 0.7]), g([0.3, 0.7 + 2 * np.pi]))
