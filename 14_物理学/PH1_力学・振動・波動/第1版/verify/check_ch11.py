"""第11章の本文と演習の数値・式の検算。乱数は使わない。

使い方: python verify/check_ch11.py   （1つでも合わなければ AssertionError で非0終了）
本文と解答に書いた値を右辺に直接書き、独立に計算した値と比べる。
"""
import math

import numpy as np
import sympy as sp
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq
from scipy.special import jn_zeros

PI = math.pi


def near(x, y, rel=0.0, tol=0.0, name=""):
    assert abs(x - y) <= rel * abs(y) + tol, (name, x, y)


def guitar():
    rho = 7.8e3 * PI * (0.125e-3) ** 2
    near(rho, 3.8e-4, rel=0.01)
    c = 2 * 0.648 * 329.6
    near(c, 427, tol=0.5)
    T = rho * c**2
    near(T, 70, rel=0.01)
    near((2e-3 / 0.324) ** 2 / 2, 2e-5, rel=0.06)
    A = PI * (0.125e-3) ** 2
    near(A, 4.9e-8, rel=0.01)
    YA = 2e11 * A
    near(YA, 9.8e3, rel=0.01); near(YA / 70, 140, rel=0.01)
    near(YA * (2e-3 / 0.324) ** 2 / 2, 0.2, rel=0.1)
    near(5e3 / 427, 12, rel=0.05)
    alpha = 2e11 * PI * (0.125e-3) ** 4 / 4 / rho
    near(alpha, 0.10, rel=0.01)
    near(alpha * (PI / 0.648) ** 2 / c**2, 1.3e-5, rel=0.03)
    near(rho * 9.8 * 0.648**2 / (8 * 70), 3e-6, rel=0.1)
    near(T / c, 0.16, rel=0.03)
    near(59 / 3.0e8, 2e-7, rel=0.02); near(500 * 2e-7, 1e-4, rel=1e-9)


def dalembert():
    x, t, c, xi = sp.symbols("x t c xi", real=True)
    F = sp.Function("F"); G = sp.Function("G")
    u = F(x - c * t) + G(x + c * t)
    assert sp.simplify(sp.diff(u, t, 2) - c**2 * sp.diff(u, x, 2)) == 0
    e = (sp.diff(u, t) ** 2 + c**2 * sp.diff(u, x) ** 2) / 2  # rho=1, T=c^2
    S = -c**2 * sp.diff(u, t) * sp.diff(u, x)
    assert sp.simplify(sp.diff(e, t) + sp.diff(S, x)) == 0
    # 張力が時刻で変わる場合
    w = sp.Function("w")(x, t); T = sp.Function("T")(t)
    e2 = (sp.diff(w, t) ** 2 + T * sp.diff(w, x) ** 2) / 2
    S2 = -T * sp.diff(w, t) * sp.diff(w, x)
    r = (sp.diff(e2, t) + sp.diff(S2, x)).subs(sp.diff(w, t, 2), T * sp.diff(w, x, 2))
    assert sp.simplify(r - sp.diff(T, t) * sp.diff(w, x) ** 2 / 2) == 0
    # 演習11-A4
    def u4(x0, t0):
        return max(0.0, min(x0 + t0, 1) - max(x0 - t0, -1)) / 2
    for x0, v in [(0, 1), (1.5, 1), (2, 1), (3, 0.5), (4, 0), (5, 0)]:
        near(u4(x0, 3), v, tol=1e-12)
    near(u4(0, 0.4), 0.4, tol=1e-12); near(u4(0, 7), 1, tol=1e-12)


def junction():
    for Z1, Z2 in [(1, 2), (3, 0.5), (1, 1), (2, 7)]:
        r, d = (Z1 - Z2) / (Z1 + Z2), 2 * Z1 / (Z1 + Z2)
        near(1 + r, d, tol=1e-12); near(r**2 + Z2 / Z1 * d**2, 1, tol=1e-12)
        for m in (0.3, 2.0):
            for w in (0.1, 1.0, 30.0):
                rr = (Z1 - Z2 + 1j * m * w) / (Z1 + Z2 - 1j * m * w)
                dd = 2 * Z1 / (Z1 + Z2 - 1j * m * w)
                near(abs(rr) ** 2 + Z2 / Z1 * abs(dd) ** 2, 1, tol=1e-12)
                # 境界条件そのもの
                assert abs(1 + rr - dd) < 1e-12
                T = 1.0
                q1, q2 = w * Z1 / T, w * Z2 / T
                assert abs(-m * w**2 * dd - T * (1j * q2 * dd - 1j * q1 * (1 - rr))) < 1e-9
    near((1 - 2) / 3, -1 / 3, tol=1e-12)
    # パルス：m h' + (Z1+Z2) h = 2 Z1 f
    Z1, Z2, m = 1.0, 2.0, 0.7
    f = lambda s: math.exp(-((s - 3) ** 2))
    sol = solve_ivp(lambda t, h: [(2 * Z1 * f(t) - (Z1 + Z2) * h[0]) / m], [-5, 5], [0.0], rtol=1e-10, atol=1e-12)
    val = 2 * Z1 / m * quad(lambda s: math.exp(-(Z1 + Z2) * (5 - s) / m) * f(s), -5, 5)[0]
    near(sol.y[0, -1], val, rel=1e-6)
    # 端の抵抗
    for g in (0.0, 0.4, 1.0, 5.0):
        Z = 1.0
        r = (Z - g) / (Z + g)
        near(g * (1 + r) ** 2, Z * (1 - r**2), tol=1e-12)
    # 超音波
    Z1, Z2 = 1.5e6, 4.0e2
    near(4 * Z1 * Z2 / (Z1 + Z2) ** 2, 1.07e-3, rel=0.01)
    near((1.07e-3) ** 2, 1.1e-6, rel=0.05)


def modes():
    L, T, h, al = 1.3, 2.0, 0.01, 0.2
    a = al * L
    phi = lambda x: h * x / a if x <= a else h * (L - x) / (L - a)
    b = lambda n: 2 * h * math.sin(n * PI * al) / (PI**2 * n**2 * al * (1 - al))
    for n in (1, 2, 3, 7):
        num = 2 / L * quad(lambda x: phi(x) * math.sin(n * PI * x / L), 0, L, points=[a])[0]
        near(b(n), num, tol=1e-10)
    E = T * h**2 / (2 * L * al * (1 - al))
    near(E, T * h**2 / 2 * (1 / a + 1 / (L - a)), rel=1e-12)
    n = np.arange(1, 200001, dtype=float)
    En = T * h**2 * np.sin(n * PI * al) ** 2 / (PI**2 * n**2 * al**2 * (1 - al) ** 2 * L)
    near(En.sum(), E, rel=1e-4)
    near(En[0] / E, 0.438, tol=5e-4)
    assert En[4] < 1e-30
    s2 = math.sin(math.radians(36)) ** 2
    near(s2, (5 - math.sqrt(5)) / 8, tol=1e-12); near(s2, 0.3455, tol=5e-5)
    near(2 * s2 / (PI**2 * 0.16), 0.438, tol=5e-4)
    # 演習 A1
    c = 2 * 0.650 * 330
    near(c, 429, tol=1e-9)
    near(4e-4 * c**2, 73.6, tol=0.05)
    near(330 * math.sqrt(1.01), 331.6, tol=0.05)
    near(2 * 0.650 / 6, 0.217, tol=5e-4)
    # 先に物を付けたばね
    y = brentq(lambda y: y * math.tan(y) - 0.1, 1e-6, 1.5)
    near(y, 0.3111, tol=5e-5); near(y * math.sqrt(10), 0.9836, tol=5e-5)
    for mu in (0.02, 0.01):
        y = brentq(lambda y: y * math.tan(y) - mu, 1e-9, 1.5)
        assert abs(y**2 - (mu - mu**2 / 3)) < 0.3 * mu**3
        assert abs(y**2 / mu * (1 + mu / 3) - 1) < 0.2 * mu**2
    mu = 0.7
    f = lambda y: y * math.tan(y) - mu
    y1 = brentq(f, 1e-6, PI / 2 - 1e-6); y2 = brentq(f, PI, 3 * PI / 2 - 1e-6)
    rho_s, m, L = mu, 1.0, 1.0
    val = rho_s * quad(lambda x: math.sin(y1 * x) * math.sin(y2 * x), 0, L)[0] + m * math.sin(y1) * math.sin(y2)
    near(val, 0, tol=1e-10)


def media():
    near(math.sqrt(1.01e5 / 1.20), 290, tol=0.5)
    near(math.sqrt(1.4 * 1.01e5 / 1.20), 343, tol=0.5)
    lam = 343 / 1000
    near((lam / (2 * PI)) ** 2 / 2e-5, 1.5e2, rel=0.02)
    Za, Zw = 1.2 * 343, 1.5e6
    near(Za, 4.1e2, rel=0.01); near(1.5e6 / 4.1e2, 3700, rel=0.02)
    # (M3)：張力が一様になる弦に沿うずれ。u = A sin(pi x/L) の最大値 A^2 pi/(8L)
    near(2e-3**2 * PI / (8 * 0.648), 2e-6, rel=0.25)
    # 層の透過率：境目の条件を数値で解いて、閉じた式と比べる
    Z1, Z2 = 3.0, 0.7
    for ql in (0.2, 1.3, 2.9):
        e, f = np.exp(1j * ql), np.exp(-1j * ql)
        M = np.array([[-1, 1, 1, 0], [Z1, Z2, -Z2, 0], [0, e, f, -1], [0, Z2 * e, -Z2 * f, -Z1]])
        r, a, b, d = np.linalg.solve(M, np.array([1, Z1, 0, 0]))
        near(abs(d) ** 2, 1 / (1 + 0.25 * (Z1 / Z2 - Z2 / Z1) ** 2 * math.sin(ql) ** 2), tol=1e-12)
    t1 = 4 * 1.5e6 * 4.0e2 / (1.5e6 + 4.0e2) ** 2
    near(t1 / (2 - t1), 5.3e-4, rel=0.01)
    near(sum(t1**2 * (1 - t1) ** (2 * k) for k in range(20000)), t1 / (2 - t1), rel=1e-9)
    near(4 * Za * Zw / (Za + Zw) ** 2, 1.1e-3, rel=0.02)
    z = [jn_zeros(0, 2)[0], jn_zeros(1, 1)[0], jn_zeros(2, 1)[0], jn_zeros(0, 2)[1]]
    for v, w in zip(z, [2.405, 3.832, 5.136, 5.520]):
        near(v, w, tol=5e-4)
    for v, w in zip(z, [1, 1.59, 2.14, 2.30]):
        near(v / z[0], w, tol=5e-3)
    # 直線状の波源：2つの積分表示と尾
    g = lambda s: math.sin(PI * s) ** 2 if 0 < s < 1 else 0.0
    rho, t, c = 1.0, 6.0, 1.0
    zz = quad(lambda z: g(t - math.hypot(rho, z) / c) / (4 * PI * math.hypot(rho, z)), -8, 8,
              limit=400, points=[-math.sqrt(35), -math.sqrt(24), math.sqrt(24), math.sqrt(35)])[0]
    R = quad(lambda R: g(t - R / c) / math.sqrt(R**2 - rho**2), c * (t - 1), c * t)[0] / (2 * PI)
    near(zz, R, rel=1e-6)
    near(R, c * 0.5 / (2 * PI * math.sqrt((c * (t - 0.5)) ** 2 - rho**2)), rel=0.01)
    assert R > 0.01


def telegraph():
    for eps in np.linspace(1e-3, 0.5, 500):
        tau = 1.0
        q = eps  # c = 1
        sp_ = (-1 + math.sqrt(max(0.0, 1 - 4 * eps**2))) / (2 * tau)
        D = tau
        assert D * q**2 * (1 - 1e-9) <= -sp_ <= D * q**2 * (1 + 4 * eps**2) * (1 + 1e-9)
    # c = lambda = 1, f = cos の解 (1+t)e^{-t}
    t = sp.symbols("t")
    a = (1 + t) * sp.exp(-t)
    assert sp.simplify(a.diff(t, 2) + 2 * a.diff(t) + a) == 0 and a.subs(t, 0) == 1 and a.diff(t).subs(t, 0) == 0
    # E X^2
    tau, c = sp.symbols("tau c", positive=True)
    m2 = 2 * c**2 * tau * (t - tau * (1 - sp.exp(-t / tau)))
    assert sp.simplify(m2.diff(t, 2) - 2 * c**2 * sp.exp(-t / tau)) == 0 and m2.subs(t, 0) == 0
    assert sp.simplify(m2.diff(t).subs(t, 0)) == 0
    # 演習 B4
    tau = 1 / (2 * math.log(2)); w = 2 * PI * 330
    near(tau, 0.72, tol=5e-3); near(w, 2.07e3, rel=2e-3)
    z = 1 / (2 * w * tau)
    near(z, 3.3e-4, rel=0.02); near(z**2 / 2, 6e-8, rel=0.1)
    E = 4e-4 * 0.650 / 4 * w**2 * (2e-3) ** 2
    near(E, 1.1e-3, rel=0.02); near(0.75 * E, 0.84e-3, rel=0.01)
    # 演習 B5
    c, lam = 20e-6, 1.0
    tau = 1 / (2 * lam); D = c**2 * tau
    near(D, 2.0e-10, rel=1e-12)
    for tt, v, ct, sq in [(0.1, 1.9, 2.0, 6.3), (1, 15, 20, 20), (10, 62, 200, 63)]:
        near(math.sqrt(2 * D * (tt - tau * (1 - math.exp(-tt / tau)))) * 1e6, v, rel=0.03)
        near(c * tt * 1e6, ct, rel=1e-9); near(math.sqrt(2 * D * tt) * 1e6, sq, rel=0.01)
    near(math.exp(-10), 4.5e-5, rel=0.02)
    # D2：tau -> 0
    for tau in (1e-2, 1e-4):
        D, q, t = 1.0, 1.7, 0.8
        r = math.sqrt(1 - 4 * D * q**2 * tau)
        sp_, sm = (-1 + r) / (2 * tau), (-1 - r) / (2 * tau)
        a = (sm * math.exp(sp_ * t) - sp_ * math.exp(sm * t)) / (sm - sp_)
        assert abs(a - math.exp(-D * q**2 * t)) < 20 * tau


def scheme():
    # 固定端の格子の増幅行列の固有値
    for J, C in [(8, 1.0), (8, 1.01), (8, 1.03), (100, 1.0), (100, 1.0002), (50, 0.7)]:
        th = PI * np.arange(1, J) / J
        kap = 1 - 2 * C**2 * np.sin(th / 2) ** 2
        unstable = bool((np.abs(kap) > 1 + 1e-12).any())
        assert unstable == (C > 1 / math.cos(PI / (2 * J))), (J, C)
    near(1 / math.cos(PI / 200), 1.00012, tol=5e-6)
    k = 1 - 2 * 1.02**2 * math.sin(PI * 199 / 400) ** 2
    near(abs(k) + math.sqrt(k * k - 1), 1.49, tol=5e-3)
    # 発散の種：初期値の m=195 の正弦の係数と倍率
    x = np.arange(201) / 200
    phi = np.sin(PI * x) ** 3 * np.exp(-20 * (x - 0.4) ** 2)
    near(2 / 200 * np.sum(phi * np.sin(195 * PI * x)), 2.6e-12, rel=0.05)
    k = 1 - 2 * 1.02**2 * math.sin(PI * 195 / 400) ** 2
    g = abs(k) + math.sqrt(k * k - 1)
    near(g, 1.48, tol=5e-3); near(1.48**84, 2e14, rel=0.1)
    # 初速0なので、増える側は初めの係数の半分（84ステップ目の m=195 の大きさ）
    near(2.6e-12 * g**84 / 2, 2.5e2, rel=0.05)
    # C=1 の非有界な解
    u = lambda n, j: n * (-1) ** (n + j)
    for n in range(1, 6):
        for j in range(5):
            assert u(n + 1, j) == u(n, j + 1) + u(n, j - 1) - u(n - 1, j)
    # 数値分散の主要項
    for C in (0.3, 0.8):
        th = 0.05
        rel = 2 * math.asin(C * math.sin(th / 2)) / (C * th) - 1
        near(rel, -(1 - C**2) * th**2 / 24, rel=2e-3)


for fn in (guitar, dalembert, junction, modes, media, telegraph, scheme):
    fn()
    print("OK", fn.__name__)
print("check_ch11: all passed")
