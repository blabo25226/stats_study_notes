"""第1章の数値、有限の反例、恒等式を確かめる。不一致なら非0で終了する。"""
from fractions import Fraction as F
from itertools import product
import math

import numpy as np


def rs(f, g, pts, tags):
    return sum(f(u) * (g(b) - g(a)) for a, b, u in zip(pts, pts[1:], tags))


def check_examples():
    # 例1.x: ∫_0^1 t d(t^2) = 2/3、演習A1: g = x^2 + 1_{[1,2]}, ∫x dg = 19/3, V(g)=5
    n = 20000
    pts = [F(2 * i, n) for i in range(n + 1)]
    mids = [(a + b) / 2 for a, b in zip(pts, pts[1:])]
    g = lambda x: x * x + (1 if x >= 1 else 0)
    v = rs(lambda x: x, g, pts, mids)
    assert abs(float(v) - 19 / 3) < 1e-3, v
    assert sum(abs(g(b) - g(a)) for a, b in zip(pts, pts[1:])) == 5
    u = [F(i, 2000) for i in range(2001)]
    m = [(a + b) / 2 for a, b in zip(u, u[1:])]
    assert abs(float(rs(lambda x: x, lambda x: x * x, u, m)) - 2 / 3) < 1e-6
    # 反例: f=g=1_{[c,b]}: 評価点で 0 と 1
    c = F(1, 3)
    ind = lambda x: 1 if x >= c else 0
    pts = [F(i, 16) for i in range(17)]
    assert rs(ind, ind, pts, pts[:-1]) == 0 and rs(ind, ind, pts, pts[1:]) == 1


def check_converse():
    rng = np.random.default_rng(1)
    g = np.cumsum(rng.standard_normal(9))
    d = np.diff(g)
    eps = np.sign(d)
    assert math.isclose(float(eps @ d), float(np.abs(d).sum()))
    # (H1)を外す反例: 3^{-k} は2進の分点にならない。点と間の点を分点にすると V_Pi(g)=2K
    K = 8
    for n in range(1, 12):
        assert all(F(j, 2**n) not in {F(1, 3**k) for k in range(1, 30)} for j in range(2**n + 1))
    A = {F(1, 3**k) for k in range(1, K + 1)}
    pts = sorted(A | {F(2, 3 ** (k + 1)) for k in range(1, K + 1)} | {F(0), F(1)})
    assert not A & {F(2, 3 ** (k + 1)) for k in range(1, K + 1)}
    vals = [1 if p in A else 0 for p in pts]
    total = sum(abs(b - a) for a, b in zip(vals, vals[1:]))
    assert total == 2 * K, total
    # (H2)を外す反例: t cos(pi/t)
    for k in range(1, 50):
        t = 1 / k
        assert math.isclose(t * math.cos(math.pi / t), (-1) ** k / k, abs_tol=1e-12)


def check_identities():
    """評価点の恒等式（任意の道で成り立つ代数の式）と、誤差の式の厳密な列挙。"""
    rng = np.random.default_rng(2)
    w = np.concatenate([[0], np.cumsum(rng.standard_normal(40))])
    c = w[::2]  # 分点
    u = w[1::2]  # 途中の点
    d = np.diff(c)
    Q = np.sum(d**2)
    T_W = c[-1]
    for lam in (0, 0.25, 0.5, 1):
        A = np.sum(((1 - lam) * c[:-1] + lam * c[1:]) * d)
        assert math.isclose(A, T_W**2 / 2 + (lam - 0.5) * Q, rel_tol=1e-9, abs_tol=1e-9)
    B = np.sum(u * d)
    al, be = u - c[:-1], c[1:] - u
    assert math.isclose(B - T_W**2 / 2, 0.5 * np.sum(al**2 - be**2), abs_tol=1e-9)

    # 誤差の式: Gauss-Hermite 求積（多項式には正確）で E を計算
    x, wt = np.polynomial.hermite_e.hermegauss(8)
    wt = wt / wt.sum()
    Delta = [0.5, 1.5]
    T = sum(Delta)
    for lam in (0.0, 1 / 3, 0.5, 0.8, 1.0):
        eA = eB = mB = 0.0
        for idx in product(range(len(x)), repeat=4):
            z = [x[i] for i in idx]
            p = np.prod([wt[i] for i in idx])
            al = [math.sqrt(lam * D) * z[2 * i] for i, D in enumerate(Delta)]
            be = [math.sqrt((1 - lam) * D) * z[2 * i + 1] for i, D in enumerate(Delta)]
            W0 = 0.0
            A = B = 0.0
            for a, b in zip(al, be):
                dw = a + b
                A += (W0 + lam * dw) * dw
                B += (W0 + a) * dw
                W0 += dw
            J = W0**2 / 2 + (lam - 0.5) * T
            eA += p * (A - J) ** 2
            eB += p * (B - J) ** 2
            mB += p * B
        s2 = sum(D * D for D in Delta)
        assert math.isclose(eA, 2 * (lam - 0.5) ** 2 * s2, abs_tol=1e-9), (lam, eA)
        assert math.isclose(eB, 0.5 * (lam**2 + (1 - lam) ** 2) * s2, abs_tol=1e-9), (lam, eB)
        assert math.isclose(mB, lam * T, abs_tol=1e-9)


def check_numbers():
    # 例題: T^2/(2n) <= 1e-4 T^2
    assert min(n for n in range(1, 10**4) if F(1, 2 * n) <= F(1, 10**4)) == 5000
    # 演習A2
    a = lambda n: F(2) * (F(1, 3) - F(1, 2)) ** 2 / n
    b = lambda n: F(1, 2) * (F(1, 9) + F(4, 9)) / n
    assert a(1) == F(1, 18) and b(1) == F(5, 18)
    assert min(n for n in range(1, 10**4) if a(n) <= F(1, 10**4)) == 556
    assert min(n for n in range(1, 10**4) if b(n) <= F(1, 10**4)) == 2778
    # 演習B2
    for n in (1, 2, 7, 100):
        T = F(3, 2)
        assert sum((i * T / n) * (T / n) for i in range(n)) == T**2 / 2 * (1 - F(1, n))
    # B3: 部分和の組み替え
    rng = np.random.default_rng(3)
    f, g = rng.standard_normal(12), rng.standard_normal(12)
    lhs = np.sum(f[:-1] * np.diff(g))
    rhs = f[-1] * g[-1] - f[0] * g[0] - np.sum(g[1:] * np.diff(f))
    assert math.isclose(lhs, rhs, abs_tol=1e-9)
    n = 10**5
    t = np.arange(n) / n
    assert abs(np.sum(t**2) / n - 1 / 3) < 1e-4
    # C1: |log(1+u)-u+u^2/2| <= (2/3)|u|^3 (|u|<=1/2)
    u = np.linspace(-0.5, 0.5, 200001)
    assert np.all(np.abs(np.log1p(u) - u + u**2 / 2) <= 2 / 3 * np.abs(u) ** 3 + 1e-15)
    # 付表の値: P(|Z|>=2) は約0.046
    assert abs(math.erfc(2 / math.sqrt(2)) - 2 * 0.0228) < 2e-4


def gauss(dim, deg=12):
    """独立な N(0,1) を dim 個並べた点と重み。次数 2*deg-1 までの多項式の期待値は正確。"""
    x, w = np.polynomial.hermite_e.hermegauss(deg)
    w = w / w.sum()
    pts = np.array(list(product(x, repeat=dim))).T
    wts = np.prod(np.array(list(product(w, repeat=dim))), axis=1)
    return pts, wts


def check_expectations():
    """演習1.3、反例1.13、演習1.4、演習1.6(2) の期待値を求積で確かめる。"""
    (d1, d2), p = gauss(2)
    W1, W2 = d1, d1 + d2
    close = lambda v, th: math.isclose(float(v), th, abs_tol=1e-9)
    # 演習1.3 の(ア)(イ)(ウ)
    assert close(p @ (1 * d1 + W1 * d2), 0)
    assert close(p @ (W1 * d1 + W1 * d2), 1)
    assert close(p @ ((W2 - W1) * d2), 1)
    # 反例1.13(1): xi_i=W_{t_i} と xi_i=W_T。等分でない分点で E[I]=T。左端なら 0
    Delta = np.array([0.3, 0.5, 1.2])
    T = Delta.sum()
    z, p3 = gauss(3, 6)
    d = z * np.sqrt(Delta)[:, None]
    W = np.cumsum(d, axis=0)
    assert close(p3 @ (W * d).sum(axis=0), T)
    assert close(p3 @ (W[-1] * d).sum(axis=0), T)
    assert close(p3 @ ((W - d) * d).sum(axis=0), 0)
    # 反例1.13(2): E[W_1^2]=1
    assert close(p @ W1**2, 1)
    # 反例1.13(3): e^{x^2} の期待値を [-R,R] に切ると、R とともに限りなく増える
    vals = []
    for R in (2, 4, 6, 8):
        x = np.linspace(-R, R, 200001)
        y = np.exp(x**2 / 2) / math.sqrt(2 * math.pi)
        vals.append(float(np.sum((y[1:] + y[:-1]) / 2) * (x[1] - x[0])))
    assert all(b > 100 * a for a, b in zip(vals, vals[1:])), vals
    # 演習1.4: 重みつきのずれの2乗の期待値 2*sum g^2 Delta^2
    g = np.array([0.7, -1.1, 2.0])
    s = (g[:, None] * (d**2 - Delta[:, None])).sum(axis=0)
    assert close(p3 @ s**2, 2 * float(np.sum(g**2 * Delta**2)))
    # 演習1.6(2): Var(W_1 - int_0^1 W_s ds) = 1 - 2*(1/2) + 1/3 = 1/3（Cov(W_s,W_t)=min(s,t) を中点の和で積分）
    s_ = (np.arange(1000) + 0.5) / 1000
    v = 1 - 2 * s_.mean() + np.minimum.outer(s_, s_).mean()
    assert abs(v - 1 / 3) < 1e-3, v


def check_random_partition():
    """命題1.8 の後の反例: f(t)=sum 2^-i tri(64^i t) と、道に合わせて選んだ分割。"""

    def f_grid(j):
        # 点 m/(2*64^j)（m=0,...,2*64^j）での f の値。i>j の項は 0。分母は2のべきなので浮動小数点で正確
        m = np.arange(2 * 64**j + 1)
        val = np.zeros(len(m))
        for i in range(1, j + 1):
            u = (m / (2 * 64 ** (j - i))) % 1.0
            val += 2.0**-i * (1 - np.abs(2 * u - 1))
        return val

    for j in (1, 2, 3):
        f = f_grid(j)
        inc = f[1::2] - f[:-1:2]
        assert inc.min() >= 30 / 31 * 2.0**-j
        gain = inc.sum() * math.sqrt(0.5 * 64.0**-j / (2 * math.pi))
        assert gain >= 30 / 31 * 4**j / (2 * math.sqrt(math.pi))
        assert abs(gain / (4**j / (2 * math.sqrt(math.pi))) - 1) < 1 / 31, gain
    # E[max(Z,0)] = sqrt(v/(2 pi))（v=1）
    x = np.linspace(0, 12, 200001)
    y = x * np.exp(-(x**2) / 2) / math.sqrt(2 * math.pi)
    assert abs(np.sum((y[1:] + y[:-1]) / 2) * (x[1] - x[0]) - 1 / math.sqrt(2 * math.pi)) < 1e-8
    # 選んだ分割の左端の和 = r_k だけの和 + sum (f(s)-f(r)) max(W_{r+}-W_s, 0)
    rng = np.random.default_rng(4)
    j = 2
    f = f_grid(j)
    for _ in range(20):
        w = np.concatenate([[0], np.cumsum(rng.standard_normal(2 * 64**j) * math.sqrt(0.5 * 64.0**-j))])
        up = w[2::2] - w[1:-1:2]
        keep = np.ones(len(w), bool)
        keep[1::2] = up > 0
        lhs = np.sum(f[keep][:-1] * np.diff(w[keep]))
        base = np.sum(f[::2][:-1] * np.diff(w[::2]))
        rhs = base + np.sum((f[1::2] - f[:-1:2]) * np.maximum(up, 0))
        assert math.isclose(lhs, rhs, abs_tol=1e-9)


def check_polyline():
    """1.6節の折れ線の積分と、演習1.7(3)(4)。"""
    rng = np.random.default_rng(5)
    n, m = 8, 20000
    knots = np.concatenate([[0], np.cumsum(rng.standard_normal(n) / math.sqrt(n))])
    x = np.interp(np.arange(n * m + 1) / m, np.arange(n + 1), knots)
    WT = knots[-1]
    dx = np.diff(x)
    left, right = np.sum(x[:-1] * dx), np.sum(x[1:] * dx)
    assert abs(left - WT**2 / 2) < 1e-3 and abs(right - WT**2 / 2) < 1e-3
    # 方程式 y=1+int y dx をオイラー法で解くと exp(W_T) に近づく（折れ線を固定し、分割だけを細かくする）
    assert abs(np.prod(1 + dx) / math.exp(WT) - 1) < 1e-3
    # P(y_n<0)>0、P(y_n<=0)<=n P(Delta W<=-1)->0（T=1、n 等分。因子の符号は独立）
    pr = []
    for n in (1, 2, 4, 8, 16, 32, 64):
        q = 0.5 * math.erfc(math.sqrt(n) / math.sqrt(2))
        pr.append((1 - (1 - 2 * q) ** n) / 2 if q > 1e-12 else n * q)
        assert 0 < pr[-1] <= n * q * (1 + 1e-9)
    assert all(b < a for a, b in zip(pr, pr[1:])) and pr[-1] < 1e-12, pr


if __name__ == "__main__":
    check_examples()
    check_converse()
    check_identities()
    check_numbers()
    check_expectations()
    check_random_partition()
    check_polyline()
    print("check_ch01: OK")
