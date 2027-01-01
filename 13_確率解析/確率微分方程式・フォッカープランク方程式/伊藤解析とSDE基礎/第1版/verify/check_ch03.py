"""第3章の本文・解答の式と数値、有限の模型での恒等式と反例を確かめる（乱数を使わない）。

不一致なら AssertionError で非0終了する。
"""
import itertools
import math
import platform

import numpy as np
import scipy
import sympy as sp
from scipy import integrate
from scipy.stats import norm

GX, GW = np.polynomial.hermite_e.hermegauss(120)
GW = GW / GW.sum()


def nmean(f, var):
    """N(0,var) についての f の平均。"""
    return float(np.sum(GW * f(math.sqrt(var) * GX)))


def close(a, b, tol=1e-9):
    assert abs(a - b) <= tol * max(1.0, abs(b)), (a, b)


def zero(expr):
    assert sp.simplify(expr) == 0, sp.simplify(expr)


def symbolic():
    t, x, y, s, mu, sig, a, b, kap = sp.symbols("t x y s mu sigma a b kappa", real=True)
    # 幾何ブラウン運動：ドリフトと拡散係数、および逆数 Z
    E = sp.exp((mu - sig**2 / 2) * t + sig * x)
    zero(E.diff(t) + E.diff(x, 2) / 2 - mu * E)
    zero(E.diff(x) - sig * E)
    Z = 1 / E
    zero(Z.diff(t) + Z.diff(x, 2) / 2 - (sig**2 - mu) * Z)
    zero(Z.diff(x) + sig * Z)
    # d(YZ) の dt の係数（dY = mu Y dt + sig Y dW）
    zero((sig**2 - mu) + mu + (sig) * (-sig))
    # e^{t/2} cos x, y^4+6y^2 s+3s^2, e^x cos y
    f = sp.exp(t / 2) * sp.cos(x)
    zero(f.diff(t) + f.diff(x, 2) / 2)
    u = y**4 + 6 * y**2 * s + 3 * s**2
    zero(u.diff(s) - u.diff(y, 2) / 2)
    h = sp.exp(x) * sp.cos(y)
    zero(h.diff(x, 2) + h.diff(y, 2))
    zero(h.diff(x) ** 2 + h.diff(y) ** 2 - sp.exp(2 * x))
    # 原点からの距離の関数（m = 2,...,5）
    for m in range(2, 6):
        v = sp.symbols(f"y1:{m + 1}", real=True)
        r = sp.sqrt(sum(c**2 for c in v))
        lap = lambda g: sum(g.diff(c, 2) for c in v)
        zero(lap(r) - (m - 1) / r)
        zero(lap(sp.log(r) if m == 2 else r ** (2 - m)))
        zero(lap(r**4) - 4 * (m + 2) * r**2)
        if m == 3:
            g = 1 / r
            zero(sum(g.diff(c) ** 2 for c in v) - g**4)
    # f_eps の 2 階の導関数
    eps = sp.symbols("eps", positive=True)
    fe = sp.sqrt(x**2 + eps**2)
    zero(fe.diff(x, 2) - eps**2 / (x**2 + eps**2) ** sp.Rational(3, 2))
    assert sp.integrate(fe.diff(x, 2), (x, -sp.oo, sp.oo)) == 2
    # E[X^2] の常微分方程式（演習 A4）
    m_ = sp.Rational(1, 4) + (9 - sp.Rational(1, 4)) * sp.exp(-4 * t)
    zero(m_.diff(t) - (1 - 4 * m_))
    zero(m_ - (9 * sp.exp(-4 * t) + (1 - sp.exp(-4 * t)) / 4))
    # 線形 SDE の平均（演習 C1）
    x0 = sp.symbols("x0")
    mm = x0 * sp.exp(a * t) + b / a * (sp.exp(a * t) - 1)
    zero(mm.diff(t) - a * mm - b)
    zero(mm.subs(t, 0) - x0)
    # 確率フビニの分散
    assert sp.integrate((1 - s) ** 2, (s, 0, 1)) == sp.Rational(1, 3)
    assert sp.integrate(((4 - s**2) / 2) ** 2, (s, 0, 2)) == sp.Rational(64, 15)
    # 球からの脱出の 2 次モーメント（演習 C3）
    d, A = sp.symbols("d A", positive=True)
    I = A**4 / (2 * (d + 2))
    Et = A**2 / d
    Et2 = 2 / d * (A**2 * Et - I)
    zero(Et2 - A**4 * (d + 4) / (d**2 * (d + 2)))
    assert sp.simplify(Et2.subs(d, 1) - 5 * A**4 / 3) == 0
    # E[W^{2n}] の帰納
    for n in range(1, 7):
        prev = sp.factorial2(2 * n - 3) if n > 1 else 1
        zero(n * (2 * n - 1) * sp.integrate(prev * s ** (n - 1), (s, 0, t)) - sp.factorial2(2 * n - 1) * t**n)
    print("symbolic: ok")


def moments():
    for t in (0.3, 1.0, 2.0):
        close(nmean(lambda w: w**4, t), 3 * t * t)
        close(nmean(lambda w: w**6, t), 15 * t**3)
        close(nmean(np.cos, t), math.exp(-t / 2))
        for p, mu, sig in ((0.5, 0.1, 0.4), (2.0, 0.05, 0.6)):
            close(nmean(lambda w: np.exp(p * ((mu - sig**2 / 2) * t + sig * w)), t),
                  math.exp(p * t * (mu + (p - 1) * sig**2 / 2)))
    for x, T in ((0.7, 1.5), (-1.0, 0.4)):
        close(nmean(lambda w: (x + w) ** 4, T), x**4 + 6 * x * x * T + 3 * T * T)
    # 刻みの誤差の定数
    c = 0.5 * integrate.quad(lambda s: (1 - math.exp(-2 * s)) / 2, 0, 1)[0]
    close(c, (1 + math.exp(-2)) / 8)
    close(c, 0.5 * integrate.quad(lambda s: nmean(lambda w: np.sin(w) ** 2, s), 0, 1)[0])
    close(nmean(lambda w: (w**2 - 0.25) ** 2, 0.25), 2 * 0.25**2)
    # 2 次元の log の下界（演習 B4）：負の部分の積分と、いくつかの中心での値
    close(integrate.quad(lambda r: -r * math.log(r), 0, 1)[0], 0.25)
    for a in (0.0, 0.5, 1.0, 3.0):
        rng_r = np.linspace(1e-4, 9, 3000)
        th = np.linspace(0, 2 * math.pi, 721)[:-1]
        R, T = np.meshgrid(rng_r, th)
        dist = np.sqrt((a + R * np.cos(T)) ** 2 + (R * np.sin(T)) ** 2)
        dens = np.exp(-R**2 / 2) / (2 * math.pi) * R
        val = float(np.sum(np.where(dist < 1, -np.log(np.maximum(dist, 1e-12)), 0) * dens)
                    * (rng_r[1] - rng_r[0]) * (th[1] - th[0]))
        assert val <= 0.25 + 1e-3, (a, val)
    # 3 次元の 1/|x+W| の平均は 1/r より小さく、減少する
    vals = [2 * norm.cdf(1 / math.sqrt(t)) - 1 for t in (0.1, 0.5, 1, 4, 16)]
    assert all(v < 1 for v in vals) and all(a > b for a, b in zip(vals, vals[1:]))
    # 環の中の到達確率は n を大きくすると 0 に近づく
    r, N = 1.0, 10.0
    for m in (2, 3, 4):
        ps = []
        for n in (10.0, 1e3, 1e6):
            if m == 2:
                p = (math.log(N) - math.log(r)) / (math.log(N) + math.log(n))
                close(p * math.log(1 / n) + (1 - p) * math.log(N), math.log(r))
            else:
                p = (r ** (2 - m) - N ** (2 - m)) / (n ** (m - 2) - N ** (2 - m))
                close(p * n ** (m - 2) + (1 - p) * N ** (2 - m), r ** (2 - m))
            ps.append(p)
        assert ps[0] > ps[1] > ps[2] and 0 < ps[2] < 0.2
    print("moments: ok")


def poisson_identities():
    for n in range(1, 30):
        left2 = sum(2 * k for k in range(n))
        right2 = sum(2 * (k + 1) for k in range(n))
        assert left2 == n * (n - 1) and right2 == n * (n + 1)
        assert left2 != n**2 and right2 != n**2
        assert left2 + n == n**2
        assert sum(3 * k * k + 3 * k for k in range(n)) == n**3 - n
    print("poisson: ok")


def binary_tree():
    """歩幅 ±sqrt(dt) のランダムウォーク（全経路）で、補題の直交性と E[Q^2] <= 6C^4 を確かめる。"""
    n, dt = 10, 0.1
    eps = np.array(list(itertools.product([-1.0, 1.0], repeat=n))) * math.sqrt(dt)
    C = 2 * math.sqrt(dt)  # この高さに着いたら止める
    M = np.zeros((len(eps), n + 1))
    br = np.zeros((len(eps), n + 1))
    for i in range(n):
        alive = np.abs(M[:, i]) < C - 1e-12
        M[:, i + 1] = M[:, i] + alive * eps[:, i]
        br[:, i + 1] = br[:, i] + alive * dt
    assert np.abs(M).max() <= C + 1e-12
    dM, dB = np.diff(M, axis=1), np.diff(br, axis=1)
    eta = dM**2 - dB
    G = np.cos(3 * M[:, :-1])  # 適合した有界な係数
    S = np.sum(G * eta, axis=1)
    close(S.mean(), 0.0)
    close((S**2).mean(), (G**2 * eta**2).mean(axis=0).sum())
    Q = np.sum(dM**2, axis=1)
    assert (Q**2).mean() <= 6 * C**4
    close(Q.mean(), (M[:, -1] ** 2).mean())
    # 恒等式 f(X_n)-f(X_0) = sum f'dX + 1/2 sum f''(dX)^2 + 剰余（x^2 では剰余 0）
    close(float(np.abs(M[:, -1] ** 2 - 2 * np.sum(M[:, :-1] * dM, axis=1) - Q).max()), 0.0)
    print("binary tree: ok")


def new_examples():
    x, y, mu, sig, a, b = sp.symbols("x y mu sigma a b", real=True)
    s = sp.exp(-2 * mu * y / sig**2)
    zero(mu * s.diff(y) + sig**2 / 2 * s.diff(y, 2))
    f = x / y
    assert [f.diff(x), f.diff(y), f.diff(x, 2), f.diff(x, y), f.diff(y, 2)] == [1 / y, -x / y**2, 0, -1 / y**2, 2 * x / y**3]
    # 比の平均：指数が正規分布であることからの直接計算と一致する
    m1, m2, s1, s2, rho, t = sp.symbols("m1 m2 s1 s2 rho t", real=True)
    mean_exp = (m1 - s1**2 / 2 - m2 + s2**2 / 2) * t
    var_exp = (s1**2 + s2**2 - 2 * rho * s1 * s2) * t
    zero(mean_exp + var_exp / 2 - (m1 - m2 + s2**2 - rho * s1 * s2) * t)
    # 脱出確率：mu -> 0 の極限
    A, B, X = sp.symbols("A B X", real=True)
    e = sp.symbols("e")
    sc = lambda v: sp.exp(-2 * e * v)
    lim = sp.limit((sc(X) - sc(A)) / (sc(B) - sc(A)), e, 0)
    zero(lim - (X - A) / (B - A))
    # OU の 1 ステップの分散
    k, d, u = sp.symbols("k d u", positive=True)
    zero(sp.integrate(sp.exp(-2 * k * (d - u)), (u, 0, d)) - (1 - sp.exp(-2 * k * d)) / (2 * k))
    # 正の伊藤過程の log と 1/x（例題）：ドリフトと拡散係数
    xp = sp.symbols("xp", positive=True)
    for f_, drift, diff_ in ((sp.log(xp), mu / xp - sig**2 / (2 * xp**2), sig / xp),
                             (1 / xp, -mu / xp**2 + sig**2 / xp**3, -sig / xp**2)):
        zero(mu * f_.diff(xp) + sig**2 / 2 * f_.diff(xp, 2) - drift)
        zero(sig * f_.diff(xp) - diff_)
    # 脱出時間の平均（例題）：(sig^2/2) u'' + mu u' = -1、u(a) = u(b) = 0
    phi = lambda v_: sp.exp(-2 * mu * v_ / sig**2)
    u_ = (A + (B - A) * (phi(X) - phi(A)) / (phi(B) - phi(A)) - X) / mu
    zero(sig**2 / 2 * u_.diff(X, 2) + mu * u_.diff(X) + 1)
    zero(u_.subs(X, A))
    zero(u_.subs(X, B))
    # 演習 A3：U = W1 W2、V = W1^2 + W2^2 のドリフトと共変分
    U_, V_ = x * y, x**2 + y**2
    grad = lambda h_: (h_.diff(x), h_.diff(y))
    half_lap = lambda h_: (h_.diff(x, 2) + h_.diff(y, 2)) / 2
    dot = lambda p_, q_: p_[0] * q_[0] + p_[1] * q_[1]
    zero(half_lap(U_))
    zero(half_lap(V_) - 2)
    zero(dot(grad(U_), grad(U_)) - V_)
    zero(dot(grad(V_), grad(V_)) - 4 * V_)
    zero(dot(grad(U_), grad(V_)) - 4 * U_)
    print("new examples: ok")


if __name__ == "__main__":
    print("python", platform.python_version(), "numpy", np.__version__, "scipy", scipy.__version__,
          "sympy", sp.__version__)
    symbolic()
    moments()
    poisson_identities()
    binary_tree()
    new_examples()
    print("check_ch03: PASS")
