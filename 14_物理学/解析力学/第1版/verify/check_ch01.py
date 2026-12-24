"""第1章「変分法の準備と作用」の本文と解答の数値・恒等式・反例を assert で確かめる。

使い方: python verify/check_ch01.py   （不一致なら非0で終了。乱数は使わない）
"""
import platform

import numpy as np
import scipy
import sympy as sp
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq, minimize_scalar

G = 9.8
pi = np.pi


def near(a, b, tol, what):
    assert abs(a - b) <= tol, f"{what}: {a} != {b} (許容 {tol})"


def close(a, b, what, rel=1e-8):
    near(a, b, rel * max(1.0, abs(b)), what)


def ball():
    m, T = 0.15, 1.0
    near(G * T / 2, 4.9, 1e-12, "初速")
    near(G * T**2 / 8, 1.2, 0.03, "最高点")
    K = lambda c: quad(lambda t: m / 2 * (c * (T - 2 * t)) ** 2, 0, T)[0]
    U = lambda c: quad(lambda t: m * G * c * t * (T - t), 0, T)[0]
    for c in (0.3 * G, G / 2, G):
        close(K(c), m * c**2 * T**3 / 6, "∫K")
        close(U(c), m * G * c * T**3 / 6, "∫U")
    near(K(G / 2) - U(G / 2), -0.60, 0.005, "実際の運動の作用")
    close(K(G / 2) - U(G / 2), -m * G**2 * T**3 / 24, "作用の式")
    near(minimize_scalar(lambda c: K(c) - U(c)).x, G / 2, 1e-6, "最小の c")
    # 放物線でない変分でも増える: S[x+eta]-S[x] = m/2 ∫eta'^2
    eta = lambda t: 0.3 * np.sin(2 * pi * t) + 0.1 * np.sin(5 * pi * t)
    deta = lambda t: 0.6 * pi * np.cos(2 * pi * t) + 0.5 * pi * np.cos(5 * pi * t)
    x, dx = (lambda t: G / 2 * t * (T - t)), (lambda t: G / 2 * (T - 2 * t))
    S = lambda a, da: quad(lambda t: m / 2 * da(t) ** 2 - m * G * a(t), 0, T, limit=200)[0]
    d = S(lambda t: x(t) + eta(t), lambda t: dx(t) + deta(t)) - S(x, dx)
    close(d, m / 2 * quad(lambda t: deta(t) ** 2, 0, T, limit=200)[0], "ボールの差")


def identities():
    t, m, k, eps = sp.symbols("t m k epsilon", positive=True)
    q = sp.Function("q")(t)
    U = sp.Function("U")
    v = sp.Symbol("v")
    X = sp.Symbol("X")
    # ベルトラミの恒等式 (1)（時刻に依存する一般の例）
    L = m * v**2 / 2 * (1 + X**2) - k * X**4 * sp.cos(t) + t * v * X
    sub = lambda e: e.subs({v: q.diff(t), X: q})
    h = sub(v * L.diff(v) - L)
    el = sub(L.diff(v)).diff(t) - sub(L.diff(X))
    assert sp.simplify(h.diff(t) - (q.diff(t) * el - sub(L.diff(t)))) == 0
    # 逆算: K-U なら m x''=-U'、K+U なら m x''=+U'
    for s in (1, -1):
        L = m * v**2 / 2 - s * U(X)
        el = sub(L.diff(v)).diff(t) - m * q.diff(t, 2)
        assert sp.simplify(el) == 0
        assert sp.simplify(L.diff(X) + s * U(X).diff(X)) == 0
    # 反例: 自由端の等速運動。eta=t の向きの微分は m v0 T
    v0, T = sp.symbols("v0 T", positive=True)
    S = sp.integrate(m * (v0 + eps) ** 2 / 2, (t, 0, T))
    assert sp.simplify(S.diff(eps).subs(eps, 0) - m * v0 * T) == 0
    # 基本補題の eta が C^2 でつながる
    a, b = sp.symbols("a b")
    f = (t - a) ** 3 * (b - t) ** 3
    for n in range(3):
        assert sp.simplify(f.diff(t, n).subs(t, a)) == 0 == sp.simplify(f.diff(t, n).subs(t, b))
    f = (t - a) ** 5 * (b - t) ** 5
    for n in range(5):
        assert sp.simplify(f.diff(t, n).subs(t, a)) == 0 == sp.simplify(f.diff(t, n).subs(t, b))


def cyc(X, Y):
    p = brentq(lambda p: (p - np.sin(p)) / (1 - np.cos(p)) - X / Y, 1e-3, 2 * pi - 1e-7)
    return p, Y / (1 - np.cos(p))


def brachistochrone():
    p, R = cyc(2.0, 0.5)
    near(p, 4.38, 0.005, "phi1")
    near(R, 0.376, 5e-4, "R")
    t = p * np.sqrt(R / G)
    near(t, 0.86, 0.005, "サイクロイドの時間")
    near(4.38 * np.sqrt(0.376 / G), 0.86, 0.005, "手計算")
    near(2 * np.hypot(2, 0.5) / np.sqrt(2 * G * 0.5), 1.32, 0.005, "直線")
    near(np.sqrt(1 / G) + 2 / np.sqrt(G), 0.96, 0.005, "落ちて水平")
    near(2 * R - 0.5, 0.25, 0.005, "B より低い深さ")
    near(np.sqrt(1 / G), 0.32, 0.005, "落ちる時間")
    near(2 / np.sqrt(G), 0.64, 0.005, "水平の時間")
    Lc = quad(lambda q: R * np.sqrt(2 * (1 - np.cos(q))), 0, p)[0]
    close(Lc, 4 * R * (1 - np.cos(p / 2)), "サイクロイドの長さの式")
    near(Lc, 2.4, 0.05, "サイクロイドの長さ")
    near(2.5 / Lc - 1, 0.05, 0.005, "長さの差")
    near(np.sqrt(2 * G * 0.5), 3.1, 0.05, "水平の部分の速さ")
    near(np.sqrt(4 * G * R), 3.8, 0.05, "サイクロイドの最大の速さ")
    # sin(theta)/v = 1/(2 sqrt(gR))（演習 B3(4)）
    q = np.linspace(0.1, 6.2, 50)
    sn = 1 / np.sqrt(1 + (np.sin(q) / (1 - np.cos(q))) ** 2)
    assert np.allclose(sn / np.sqrt(2 * G * R * (1 - np.cos(q))), 1 / (2 * np.sqrt(G * R)))
    # c(phi) の単調性と微分の分子
    ph = np.linspace(1e-3, 2 * pi - 1e-3, 4001)
    c = (ph - np.sin(ph)) / (1 - np.cos(ph))
    assert np.all(np.diff(c) > 0)
    num = (1 - np.cos(ph)) ** 2 - (ph - np.sin(ph)) * np.sin(ph)
    assert np.allclose(num, 2 * np.sin(ph / 2) * (2 * np.sin(ph / 2) - ph * np.cos(ph / 2)))
    # y(1+y'^2)=2R、F についてのオイラー・ラグランジュ方程式
    s, r = sp.symbols("s r", positive=True)
    x, y = r * (s - sp.sin(s)), r * (1 - sp.cos(s))
    yp = y.diff(s) / x.diff(s)
    assert sp.simplify(y * (1 + yp**2) - 2 * r) == 0
    z = sp.sqrt(2 * y)
    zp = z.diff(s) / x.diff(s)
    F = sp.sqrt(1 / z**2 + zp**2)
    res = (zp / F).diff(s) / x.diff(s) + 1 / (z**3 * F)
    for val in (0.3, 1.0, 2.5, 3.3, 5.0, 6.0):
        assert abs(sp.N(res.subs({s: val, r: 0.7}))) < 1e-10
    # 比べる曲線では時間が長い: サイクロイドに c*eta(x) を足す（端は固定）。phi で積分する
    X = 2.0
    for amp in (-0.2, -0.05, 0.05, 0.3, 1.0):
        def f(q):
            xx, yy = R * (q - np.sin(q)), R * (1 - np.cos(q))
            e, de = amp * xx * (X - xx) ** 2 * 0.3, amp * 0.3 * ((X - xx) ** 2 - 2 * xx * (X - xx))
            return np.sqrt((1 + (np.sin(q) / (1 - np.cos(q)) + de) ** 2) / (2 * G * (yy + e))) * yy
        assert quad(f, 1e-9, p, limit=400)[0] > t + 1e-5
    # F の凸性（ヘッセ行列の半正定値）
    zz, w = np.meshgrid(np.linspace(0.05, 3, 60), np.linspace(-4, 4, 61))
    Z, W = sp.symbols("Z W", positive=True)
    Fs = sp.sqrt(Z**-2 + W**2)
    H = [sp.lambdify((Z, W), e) for e in (Fs.diff(Z, 2), Fs.diff(W, 2), Fs.diff(Z, 2) * Fs.diff(W, 2) - Fs.diff(Z, W) ** 2)]
    for h in H:
        assert np.min(h(zz, w)) >= -1e-9


def chain():
    X, l = 1.0, 1.2
    a = brentq(lambda a: 2 * a * np.sinh(X / 2 / a) - l, 0.05, 50)
    near(a, 0.47, 0.005, "a")
    near(a * np.cosh(X / 2 / a) - a, 0.29, 0.005, "下がり")
    near(0.030 * G * a, 0.14, 0.005, "張力")
    y0 = lambda s: np.sqrt(s * s + a * a) - np.sqrt(l * l / 4 + a * a)
    U0 = quad(y0, -l / 2, l / 2)[0]
    for xx in (-0.5, -0.2, 0.3):
        close(y0(a * np.sinh(xx / a)), a * np.cosh(xx / a) - a * np.cosh(X / 2 / a), "懸垂線の式")
    # 比べる形: V 字、長方形（鉛直に下りて水平）、放物線。どれも長さ 1.2、間隔 1.0
    V = -np.sqrt((l / 2) ** 2 - (X / 2) ** 2) / 2 * l
    rect = 2 * (-0.1**2 / 2) + X * (-0.1)
    c = brentq(lambda c: quad(lambda x: np.sqrt(1 + (2 * c * x) ** 2), -X / 2, X / 2)[0] - l, 0.1, 5)
    par = quad(lambda x: c * (x * x - X * X / 4) * np.sqrt(1 + (2 * c * x) ** 2), -X / 2, X / 2)[0]
    assert U0 < min(V, rect, par), (U0, V, rect, par)
    close(2 * a * np.arcsinh(l / 2 / a), X, "端の間隔")
    # X→l で a→無限大
    assert brentq(lambda a: 2 * a * np.sinh(X / 2 / a) - 1.0001, 0.05, 500) > 20


def second_variation():
    m, w = 1.3, 2.1
    for T in (0.6 * pi / w, 1.5 * pi / w, 3.3 * pi / w):
        c = np.array([0.4, -0.7, 0.2, 0.05])
        k = np.arange(1, 5)
        eta = lambda t: c @ np.sin(k * pi * t / T)
        deta = lambda t: (c * k * pi / T) @ np.cos(k * pi * t / T)
        d2 = m * quad(lambda t: deta(t) ** 2 - w**2 * eta(t) ** 2, 0, T, limit=300)[0]
        mu = m * ((k * pi / T) ** 2 - w**2)
        close(d2, np.sum(mu * c**2 * T / 2), "第二変分の和")
    # 三角形の eta（区分的に C^1）でパーセバル
    T = 1.7
    tri = lambda t: min(t, T - t)
    b = np.array([np.sqrt(2 / T) * 2 * T**2 / (k * pi) ** 2 * np.sin(k * pi / 2) for k in range(1, 200001)])
    k = np.arange(1, 200001)
    near(b[0], np.sqrt(2 / T) * quad(lambda t: tri(t) * np.sin(pi * t / T), 0, T, points=[T / 2])[0], 1e-9, "b1")
    near(np.sum(b**2), T**3 / 12, 1e-9, "∫eta^2")
    near(np.sum((k * pi / T) ** 2 * b**2), T, 1e-4, "∫eta'^2")
    # 端が 0 でない eta=1: (k pi/T)^2 b_k^2 = 8/T（k 奇数）
    for kk in (1, 3, 7):
        bk = np.sqrt(2 / T) * quad(lambda t: np.sin(kk * pi * t / T), 0, T)[0]
        close((kk * pi / T) ** 2 * bk**2, 8 / T, "eta=1")
    # 谷底の例: T=3pi/(2w)
    T, cc = 1.5 * pi / w, 0.37
    S = quad(lambda t: m / 2 * ((cc * pi / T * np.cos(pi * t / T)) ** 2 - w**2 * (cc * np.sin(pi * t / T)) ** 2), 0, T)[0]
    close(S, -5 * pi / 24 * m * w * cc**2, "谷底の例")
    # 振り子の時間
    near(pi * np.sqrt(1 / G), 1.0, 0.005, "振り子")
    near(pi * 6.4e6 / 1e3, 2.0e4, 200, "地球の半周")
    # T_N の展開
    for N in (2, 4, 8):
        near(1 - 2 * N / pi * np.sin(pi / 2 / N), {2: 0.10, 4: 0.026, 8: 0.0064}[N], {2: 0.001, 4: 0.0006, 8: 0.0001}[N], "T_N")
    assert pi**2 / 24 / 49 < 0.01 < pi**2 / 24 / 36
    assert 0.60 / 1.05e-34 > 1e33


def short_time():
    """定理「U'' が上に有界なら、短い時間で最小」を振り子で試し、仮定を外した反例と、固有関数を確かめる"""
    # 固有関数: J eta = mu_k eta
    t, T, m, w = sp.symbols("t T m w", positive=True)
    for k in (1, 2, 5):
        e = sp.sin(k * sp.pi * t / T)
        assert sp.simplify(-m * (e.diff(t, 2) + w**2 * e) - m * ((k * sp.pi / T) ** 2 - w**2) * e) == 0
    # 振り子（g/l = m = 1、kappa = 1）。大きく振れる運動、T = 0.95 pi、ずれ c sin(k pi t/T)
    TT = 0.95 * pi
    for th0, v0 in ((0.0, 1.9), (1.0, 1.0), (0.3, 2.6)):
        s = solve_ivp(lambda t, y: [y[1], -np.sin(y[0])], (0, TT), [th0, v0], rtol=1e-11, atol=1e-12, dense_output=True)
        tt = np.linspace(0, TT, 4001)
        x, dx = s.sol(tt)
        S = lambda e, de: np.trapezoid((dx + de) ** 2 / 2 - (1 - np.cos(x + e)), tt) if hasattr(np, "trapezoid") else np.trapz((dx + de) ** 2 / 2 - (1 - np.cos(x + e)), tt)
        for k in (1, 2, 3):
            for c in (-6.0, -1.0, -0.2, 0.2, 1.0, 3.0, 6.0):
                f = k * pi / TT
                d = S(c * np.sin(f * tt), c * f * np.cos(f * tt)) - S(0 * tt, 0 * tt)
                assert d >= 0.5 * (f**2 - 1) * c**2 * TT / 2 - 1e-5 and d > 0, (th0, v0, k, c, d)
    # 反例: U = b x^4/4、x = 0 と c sin(pi t/T)
    mm, b = 1.3, 0.7
    for TT in (1.0, 0.1, 0.01):
        S = lambda c: quad(lambda t: mm / 2 * (c * pi / TT * np.cos(pi * t / TT)) ** 2 - b / 4 * (c * np.sin(pi * t / TT)) ** 4, 0, TT)[0]
        c0 = pi / TT * np.sqrt(8 * mm / (3 * b))
        for c in (0.5 * c0, 2 * c0):
            close(S(c), mm * pi**2 * c**2 / (4 * TT) - 3 * b * TT * c**4 / 32, "4次のばね")
        assert S(0.99 * c0) > 0 > S(1.01 * c0)


def weierstrass():
    for e in (1.0, 0.2, 0.04, 0.001):
        A = np.arctan(1 / e)
        J = 2 * quad(lambda x: e**2 * x * x / (x * x + e * e) ** 2, 0, 1, points=[min(e, 0.5)], limit=300)[0] / A**2
        assert 0 < J <= 2 * e / A


def discrete():
    m, w, N, T = 1.7, 1.1, 9, 4.0
    dt = T / N
    H = m / dt * (2 * np.eye(N - 1) - np.eye(N - 1, k=1) - np.eye(N - 1, k=-1)) - m * w**2 * dt * np.eye(N - 1)
    k = np.arange(1, N)
    th = m * ((2 / dt * np.sin(k * pi / 2 / N)) ** 2 - w**2)
    assert np.allclose(np.linalg.eigvalsh(H / dt), th)


def ex_A():
    near(0.5 * 2 * 4 * 3, 12, 0, "A1")
    near(0.5 * 2 * (1 + 9) * 1.5, 15, 0, "A1")
    w = np.sqrt(50 / 0.5)
    near(pi / w, 0.314, 5e-4, "A3")
    assert [sum(1 for k in range(1, 50) if k < w * T / pi) for T in (0.2, 0.5, 1.0)] == [0, 1, 3]
    near(0.5 * ((pi / 0.5) ** 2 - 100), -30, 0.5, "A3 mu1")
    near(0.5 * ((2 * pi / 0.5) ** 2 - 100), 29, 0.5, "A3 mu2")
    near(pi * np.sqrt(0.4 / G), 0.63, 0.005, "A4")
    near(np.sqrt(9.8 / 1.6), 2.5, 0.05, "A4")
    p, R = cyc(1000.0, 1.0)
    near(p, 2 * pi, 0.15, "A4(4)")
    near(2 * R, 1000 / pi, 10, "A4(4)")


def ex_B():
    # B1
    x, l, B, rg = sp.symbols("x l B rg", positive=True)
    y = -rg / (24 * B) * x**2 * (l - x) ** 2
    assert sp.simplify(B * y.diff(x, 4) + rg) == 0
    for e in (y, y.diff(x)):
        assert sp.simplify(e.subs(x, 0)) == 0 == sp.simplify(e.subs(x, l))
    assert sp.simplify(y.subs(x, l / 2) + rg * l**4 / (384 * B)) == 0
    near(0.2 * G / (384 * 0.42), 0.012, 5e-4, "B1")
    near(16 * 0.2 * G / (384 * 0.42), 0.19, 0.005, "B1")
    # B2
    t, T, m, g = sp.symbols("t T m g", positive=True)
    S = lambda x: sp.integrate(m * x.diff(t) ** 2 / 2 - m * g * x, (t, 0, T))
    assert sp.simplify(S(g * T * t - g * t**2 / 2) + m * g**2 * T**3 / 6) == 0
    assert sp.simplify(S(g * t * (T - t) / 2) + m * g**2 * T**3 / 24) == 0
    # B3
    f = lambda s: np.hypot(15, s) / 6 + np.hypot(20, 23.2 - s) / 1.2
    r = minimize_scalar(f, bounds=(0, 23.2), method="bounded", options={"xatol": 1e-10})
    near(r.x, 20.0, 0.05, "B3 s")
    near(r.fun, 21.0, 0.05, "B3 時間")
    near(25 / 6 + 20 / 0.987 / 1.2, 21.05, 0.02, "B3 手計算")
    near(np.hypot(35, 23.2), 42.0, 0.05, "B3")
    near(18.0 / 6 + 24.0 / 1.2, 23.0, 1e-9, "B3")
    near(np.hypot(35, 23.2) * (15 / 35 / 6 + 20 / 35 / 1.2), 23.0, 0.05, "B3")
    # B4
    a0 = sp.Symbol("a0")
    X = sp.Function("X")(t)
    F = m * a0 * t * X + m * a0 * (a0 - g) * t**3 / 6
    lhs = m * (X.diff(t) + a0 * t) ** 2 / 2 - m * g * (X + a0 * t**2 / 2)
    assert sp.simplify(lhs - (m * X.diff(t) ** 2 / 2 - m * (g + a0) * X + F.diff(t))) == 0
    # B5
    for al in (0.0, 0.3, 0.8):
        J = 2 * quad(lambda x: x**al * ((1 - al) * x**-al) ** 2, 0, 1)[0]
        near(J, 2 * (1 - al), 1e-6, "B5 最小値")
        assert 2 / (al + 1) >= 2 * (1 - al) - 1e-12  # y=x の J
    for d in (1e-2, 1e-6):
        for al in (1.0, 1.5, 2.0):
            J = 2 / np.log(1 / d) ** 2 * quad(lambda x: x ** (al - 2), d, 1, points=[10 * d], limit=500)[0]
            assert J <= 2 / np.log(1 / d) * (1 + 1e-6)


def ex_C():
    # C1
    m, w, T, A = 1.2, 1.4, 0.9, 0.8
    k = np.arange(1, 4)
    c = np.array([0.5, -0.2, 0.3])
    om = (k - 0.5) * pi / T
    x = lambda t: A * np.cos(w * (T - t)) / np.cos(w * T)
    dx = lambda t: A * w * np.sin(w * (T - t)) / np.cos(w * T)
    S = lambda f, df: quad(lambda t: m / 2 * (df(t) ** 2 - w**2 * f(t) ** 2), 0, T, limit=300)[0]
    d = S(lambda t: x(t) + c @ np.sin(om * t), lambda t: dx(t) + (c * om) @ np.cos(om * t)) - S(x, dx)
    close(d, 0.5 * np.sum(m * (om**2 - w**2) * c**2 * T / 2), "C1(3)")
    T = pi / 2 / w
    for cc in (0.7, 30.0):
        close(S(lambda t: A * np.cos(w * t) + cc * np.sin(w * t), lambda t: w * (-A * np.sin(w * t) + cc * np.cos(w * t))),
              -m * A * w * cc, "C1(4)")
    # C1(4): 運動方程式をみたさない経路でも、eta = sin(wt) の向きの第一変分は -m w A
    for f, df in ((lambda t: A + 2 * t * t, lambda t: 4 * t), (lambda t: A * np.exp(t), lambda t: A * np.exp(t))):
        close(m * quad(lambda t: w * df(t) * np.cos(w * t) - w**2 * f(t) * np.sin(w * t), 0, T)[0], -m * w * A, "C1(4) 第一変分")
    near(np.sqrt(G), 3.13, 0.005, "C1(5)")
    near(pi / 2 / np.sqrt(G), 0.50, 0.005, "C1(5)")
    # C2
    R, Ph, e = 6.4e3, 1.2 * pi, 0.1
    app = R * Ph * e * e / 4 * ((pi / Ph) ** 2 - 1)
    near(app, -18, 0.5, "C2(5)")
    near(60.3 * (1 / 1.44 - 1), -18.4, 0.1, "C2 手計算")
    f = lambda l: np.sqrt((e * pi / Ph * np.cos(pi * l / Ph)) ** 2 + np.cos(e * np.sin(pi * l / Ph)) ** 2)
    ex = R * (quad(f, 0, Ph)[0] - Ph)
    assert abs(ex / app - 1) < 0.01
    near(0.4 * pi * R, 8.0e3, 50, "C2(5)")
    # C2(3): Lambda の第二変分は R∫(u'^2-u^2)（係数は R）
    h = 1e-2
    g = lambda l: np.sqrt((h * pi / Ph * np.cos(pi * l / Ph)) ** 2 + np.cos(h * np.sin(pi * l / Ph)) ** 2) - 1
    near(2 * R * quad(g, 0, Ph, epsabs=1e-13)[0] / h**2 / (R * Ph / 2 * ((pi / Ph) ** 2 - 1)), 1, 1e-3, "C2(3)")
    # C3
    u = brentq(lambda u: u * np.tanh(u) - 1, 1, 1.5)
    near(u, 1.1997, 5e-5, "u*")
    near(np.cosh(u) / u, 1.5089, 5e-5, "min cosh u/u")
    near(2 / 1.5089, 1.325, 0.001, "d/r")
    r, d = 4.0, 3.0
    area = lambda a, d: pi * a * (d + a * np.sinh(d / a))
    a1 = brentq(lambda a: a * np.cosh(d / 2 / a) - r, d / 2 / u, 10)
    a2 = brentq(lambda a: a * np.cosh(d / 2 / a) - r, 0.2, d / 2 / u)
    near(a1, 3.69, 0.005, "a1")
    near(a2, 0.568, 5e-4, "a2")
    near(np.sinh(0.813), 0.906, 1e-3, "sinh")
    near(np.sinh(5.28), 98.2, 0.05, "sinh")
    near(area(a1, d), 73.5, 0.1, "A1")
    near(area(a2, d), 105, 0.5, "A2")
    near(pi * 3.69 * (3 + 3.69 * 0.906), 73.5, 0.1, "手計算")
    near(pi * 0.568 * (3 + 0.568 * 98.2), 105, 0.5, "手計算")
    near(2 * pi * 16, 101, 0.5, "平らな膜")
    a_of = lambda d: brentq(lambda a: a * np.cosh(d / 2 / a) - 1, d / 2 / u, 60)
    d0 = brentq(lambda d: area(a_of(d), d) - 2 * pi, 0.8, 1.3)
    near(d0, 1.055, 5e-4, "面積が等しい d/r")
    near(1.055 * 4, 4.2, 0.05, "cm")
    near(1.325 * 4, 5.3, 0.05, "cm")
    # 力: d(エネルギー)/dd = 2 sigma dA/dd = 4 pi sigma a
    h = 1e-5
    dA = (area(a_of(0.75 + h), 0.75 + h) - area(a_of(0.75 - h), 0.75 - h)) / (2 * h)
    near(dA, 2 * pi * a_of(0.75), 1e-5, "dA/dd=2 pi a")
    near(4 * pi * 0.025 * 0.0369, 0.012, 5e-4, "力")
    near(0.0116 / G * 1000, 1.2, 0.05, "g")


def ex_D():
    ev = lambda t, y: y[0] + t * y[1] if t > 1e-6 else 1.0
    zero = lambda t, y: y[0] if t > 1e-6 else 1.0
    s = solve_ivp(lambda t, y: [y[1], -y[0] ** 3], (0, 5), [0, 1 / np.sqrt(2)], rtol=1e-11, atol=1e-13, events=[ev, zero], max_step=0.05)
    near(s.t_events[0][0], 2.289, 1e-3, "D1 根")
    near(s.t_events[1][0], 3.708, 1e-3, "D1 半周期")
    near(s.t_events[0][0] / s.t_events[1][0], 0.617, 1e-3, "D1 比")
    # (c) 振り子の、最初の共役点と半周期の比
    e1 = lambda t, y: y[2] if t > 1e-6 else 1.0
    for deg, want in ((30, 1.035), (60, 1.147), (90, 1.289), (120, 1.380)):
        s = solve_ivp(lambda t, y: [y[1], -np.sin(y[0]), y[3], -np.cos(y[0]) * y[2]], (0, 8), [0, 2 * np.sin(np.radians(deg) / 2), 0, 1],
                      rtol=1e-11, atol=1e-13, events=[e1, zero], max_step=0.05)
        near(s.t_events[0][0] / s.t_events[1][0], want, 6e-4, "D1 振り子の比")
    # (e) ずれの値は sim_ch01.py の出力（共役点の時刻までを N 等分）。ここでは -0.22 h^2 と合うことだけを見る
    for N, e in ((50, -4.6e-4), (100, -1.15e-4), (200, -2.87e-5)):
        near(e / (2.289 / N) ** 2, -0.22, 0.005, "D1(e)")


if __name__ == "__main__":
    print("Python", platform.python_version(), "NumPy", np.__version__, "SciPy", scipy.__version__, "SymPy", sp.__version__)
    for f in (ball, identities, brachistochrone, chain, second_variation, short_time, weierstrass, discrete, ex_A, ex_B, ex_C, ex_D):
        f()
        print("OK", f.__name__)
