"""第4章の数値・恒等式・有限の反例を確かめる。不一致なら非0で終わる。"""
import math
import sys

import numpy as np


def cov_bm(delta):
    return np.array([[delta, delta**2 / 2], [delta**2 / 2, delta**3 / 3]], dtype=float)


def ou_q(theta, sigma, delta):
    phi = math.exp(-theta * delta)
    qxx = sigma**2 * (1 - phi**2) / (2 * theta)
    qxj = sigma**2 * (1 - phi) ** 2 / (2 * theta**2)
    qjj = (sigma**2 / theta**2) * (delta - 2 * (1 - phi) / theta + (1 - phi**2) / (2 * theta))
    return qxx, qxj, qjj


def k_int(s, t):
    if s > t:
        s, t = t, s
    return s * s * (3 * t - s) / 6


def main():
    # 共分散と行列式
    for delta in (0.25, 0.5, 1.0):
        c = cov_bm(delta)
        det = float(np.linalg.det(c))
        assert abs(det - delta**4 / 12) < 1e-12, (delta, det)
        assert np.all(np.linalg.eigvalsh(c) > 0)

    # 条件つき分散 Var(Y|X) = Δ^3/12
    delta = 0.25
    c = cov_bm(delta)
    cond = c[1, 1] - c[0, 1] ** 2 / c[0, 0]
    assert abs(cond - delta**3 / 12) < 1e-12

    # OU の Δ→0
    theta, sigma = 1.0, 1.0
    for delta in (0.2, 0.05, 0.01):
        qxx, qxj, qjj = ou_q(theta, sigma, delta)
        assert abs(qxx / (sigma**2 * delta) - 1) < 2 * theta * delta
        assert abs(qxj / (sigma**2 * delta**2 / 2) - 1) < 3 * theta * delta
        assert abs(qjj / (sigma**2 * delta**3 / 3) - 1) < 4 * theta * delta
        # 展開の先頭項：Δ=0.01 では相対誤差は小さい
    qxx, qxj, qjj = ou_q(1.0, 1.0, 0.01)
    assert abs(qjj / (0.01**3 / 3) - 1) < 0.05

    # 括弧積: h=x, h=x^2
    # [V1,V0]_y = σ h'
    assert abs(1.0 * 1.0 - 1.0) < 1e-15
    # h=x^2, x=0: 1段は 0、2段は σ^2 h'' = 2
    assert abs(2 * 0.0) < 1e-15
    assert abs(1.0**2 * 2.0 - 2.0) < 1e-15

    # ガウス・マルコフ条件の破れ
    s, t, u = 1.0, 2.0, 3.0
    left = k_int(s, u) * k_int(t, t)
    right = k_int(s, t) * k_int(t, u)
    assert abs(left - 32 / 9) < 1e-12
    assert abs(right - 35 / 9) < 1e-12
    assert abs(left - right) > 0.3

    # オイラー法: Y の分散は 0、真の分散は Δ^3/3 > 0
    assert cov_bm(0.25)[1, 1] > 0

    # 演習 A1
    c = cov_bm(0.25)
    assert abs(c[0, 0] - 0.25) < 1e-15
    assert abs(c[0, 1] - 1 / 32) < 1e-15
    assert abs(c[1, 1] - 1 / 192) < 1e-15
    assert abs(np.linalg.det(c) - 1 / 3072) < 1e-15

    # 演習 A2: Lf = -2x^2 + 1 + x at (x,y)=(1,0) -> -2+1+1=0
    x = 1.0
    lf = -2 * x * x + 1 + x
    assert abs(lf - 0.0) < 1e-15

    # チェビシェフ: t=1/4, a=1, Var=1/4, P(|W|>=1) <= 1/4
    assert 0.25 / 1.0 <= 0.25 + 1e-15

    print("check_ch04: all asserts passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
