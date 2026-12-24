"""第8章「線形振動：減衰・強制・共鳴・グリーン関数」の本文と解答の数値・恒等式・反例を assert で確かめる。

使い方: python verify/check_ch08.py   （不一致があれば AssertionError で非0終了）

乱数は使わない。数値解との一致は有限個のパラメータで確かめるだけなので、証明の代わりにはならない。
過減衰極限の収束次数（表・図）と、演習 D1 の乱数実験は sim_ch08.py に分けた。
"""
import math
import platform

import numpy as np
import scipy
import sympy as sp
from scipy.integrate import quad, solve_ivp
from scipy.optimize import minimize_scalar

pi = math.pi


def near(value, printed, digits):
    """value を有効数字 digits 桁に丸めると printed になるか。"""
    got = float(f"{value:.{digits - 1}e}")
    assert math.isclose(got, printed, rel_tol=1e-9), (value, printed)


def ivp(f, t1, y0, **kw):
    kw = {"rtol": 1e-10, "atol": 1e-12, "method": "DOP853", **kw}
    s = solve_ivp(f, (0, t1), y0, **kw)
    assert s.success
    return s


def green(m, g, k):
    """eq:08-G（3つの場合）。"""
    w0, z = math.sqrt(k / m), g / (2 * math.sqrt(m * k))
    if abs(z - 1) < 1e-12:
        return lambda t: t * np.exp(-w0 * t) / m
    if z < 1:
        wd = w0 * math.sqrt(1 - z * z)
        return lambda t: np.exp(-z * w0 * t) * np.sin(wd * t) / (m * wd)
    s = math.sqrt(z * z - 1)
    ls, lf = w0 * (z - s), w0 * (z + s)
    return lambda t: (np.exp(-ls * t) - np.exp(-lf * t)) / (m * (lf - ls))


def chi(w, m, g, k):
    return 1 / (k - m * w * w - 1j * g * w)


CASES = [(0.7, 0.5, 2.0), (1.3, 2 * math.sqrt(1.3 * 0.8), 0.8), (0.4, 3.0, 1.1)]     # ζ<1, =1, >1


# ---------- 8.1 自由振動 ----------
def free():
    t, w, z, x0, v0 = sp.symbols("t w z x0 v0", positive=True)
    s = sp.sqrt(z**2 - 1)
    ls, lf = w * (z - s), w * (z + s)
    wd = w * sp.sqrt(1 - z**2)
    X = [sp.exp(-z * w * t) * (x0 * sp.cos(wd * t) + (v0 + z * w * x0) / wd * sp.sin(wd * t)),
         ((v0 + lf * x0) * sp.exp(-ls * t) - (v0 + ls * x0) * sp.exp(-lf * t)) / (lf - ls)]
    for x, zz in zip(X, (sp.Rational(1, 3), sp.Rational(5, 4))):
        r = (sp.diff(x, t, 2) + 2 * z * w * sp.diff(x, t) + w**2 * x).subs(z, zz)
        assert sp.simplify(r) == 0
        assert sp.simplify((x.subs(t, 0) - x0).subs(z, zz)) == 0 and sp.simplify((sp.diff(x, t).subs(t, 0) - v0).subs(z, zz)) == 0
    x = sp.exp(-w * t) * (x0 + (v0 + w * x0) * t)
    assert sp.simplify(sp.diff(x, t, 2) + 2 * w * sp.diff(x, t) + w**2 * x) == 0 and sp.diff(x, t).subs(t, 0).equals(v0)
    # 最も遅い減衰率は ζ=1 で最大
    rho = lambda z: z if z <= 1 else z - math.sqrt(z * z - 1)
    zs = np.linspace(0.01, 5, 5000)
    assert abs(zs[np.argmax([rho(z) for z in zs])] - 1) < 2e-3
    # 整定時間（反例）
    def settle(z):
        u = np.linspace(0, 40, 400001)
        if z == 1:
            y = (1 + u) * np.exp(-u)
        else:
            d = math.sqrt(1 - z * z)
            y = np.exp(-z * u) * (np.cos(d * u) + z / d * np.sin(d * u))
        return u[np.nonzero(np.abs(y) > 0.05)[0][-1]]
    near(settle(1), 4.74, 3); near(settle(0.7), 2.90, 3)
    near(math.exp(-0.7 * pi / math.sqrt(0.51)), 0.046, 2)
    # 音叉と車
    near(pi * 440 * 3, 4e3, 1)
    w0 = math.sqrt(2e4 / 300)
    near(w0, 8.2, 2); near(w0 / (2 * pi), 1.3, 2); near(2 * 0.3 * math.sqrt(300 * 2e4), 1500, 2)
    near(math.exp(-0.6 * pi / math.sqrt(0.91)), 0.14, 2)


# ---------- 8.2 共鳴 ----------
def resonance():
    tab = {0.05: (.9987, .9975, 10.01), 0.1: (.9950, .9899, 5.03), 0.3: (.954, .906, 1.75), 0.5: (.866, .707, 1.15)}
    for z, (d, r, h) in tab.items():
        f = lambda u: abs(chi(u, 1, 2 * z, 1))
        o = minimize_scalar(lambda u: -f(u), bounds=(0.2, 2), method="bounded", options={"xatol": 1e-10})
        assert abs(o.x - math.sqrt(1 - 2 * z * z)) < 1e-5 and abs(f(o.x) - 1 / (2 * z * math.sqrt(1 - z * z))) < 1e-9
        near(math.sqrt(1 - z * z), d, len(f"{d}") - 2); near(o.x, r, len(f"{r}") - 2)
        assert abs(f(o.x) - h) < 0.0051, (f(o.x), h)
        o = minimize_scalar(lambda u: -u * f(u), bounds=(0.2, 3), method="bounded", options={"xatol": 1e-10})
        assert abs(o.x - 1) < 1e-5 and abs(o.fun + 1 / (2 * z)) < 1e-9
        assert math.sqrt(1 - 2 * z * z) < math.sqrt(1 - z * z) < 1
    for z in (1 / math.sqrt(2), 0.9, 2):
        v = [abs(chi(u, 1, 2 * z, 1)) for u in np.linspace(0.01, 5, 2000)]
        assert np.all(np.diff(v) < 0)
    # 定常応答：任意の初期値から近づく。変位は遅れる
    m, g, k = CASES[0]
    F, w = 1.2 * np.exp(0.7j), 1.9
    s = ivp(lambda t, y: [y[1], ((F * np.exp(-1j * w * t)).real - g * y[1] - k * y[0]) / m], 90, [2.0, -3.0])
    assert abs(s.y[0][-1] - (chi(w, m, g, k) * F * np.exp(-1j * w * 90)).real) < 1e-8
    # γ=0, ω=ω0：t sin の解
    t, F0, m_, w0 = sp.symbols("t F m w", positive=True)
    x = F0 / (2 * m_ * w0) * t * sp.sin(w0 * t)
    assert sp.simplify(m_ * sp.diff(x, t, 2) + m_ * w0**2 * x - F0 * sp.cos(w0 * t)) == 0


# ---------- 8.3 グリーン関数、8.4 過渡現象 ----------
def green_transient():
    f = lambda t: math.sin(1.7 * t) + 0.3 * t
    for m, g, k in CASES:
        G = green(m, g, k)
        h = 1e-6
        assert abs(G(0.0)) < 1e-15 and abs(G(h) / h - 1 / m) < 1e-5
        x0, v0, T = 0.8, -1.1, 3.3
        dG = (G(T + 1e-5) - G(T - 1e-5)) / 2e-5
        x = quad(lambda s: G(T - s) * f(s), 0, T, epsabs=1e-12)[0] + m * v0 * G(T) + x0 * (m * dG + g * G(T))
        y = ivp(lambda t, y: [y[1], (f(t) - g * y[1] - k * y[0]) / m], T, [x0, v0]).y[0][-1]
        assert abs(x - y) < 1e-8, (x, y)
        u = np.linspace(0, 20, 20001)
        assert np.max(np.abs(np.gradient(G(u), u))) <= 1 / m + 1e-9
        for w in (0.02, 0.3):                                                  # 打撃の幅：|x-pG| <= p w/m
            for t in (w, 1.0, 4.0):
                assert abs(quad(lambda s: G(t - s), 0, w)[0] / w - G(t)) <= w / m
    # 2乗抵抗の打撃
    c, p, m = 0.6, 1.5, 0.9
    y = ivp(lambda t, y: [y[1], -c * y[1] ** 2 / m], 5, [0, p / m]).y[0][-1]
    assert abs(y - m / c * math.log(1 + c * p * 5 / m**2)) < 1e-9
    # 例題：急に載せた荷重
    m, k, z = 0.10, 100.0, 0.10
    g = 2 * z * math.sqrt(m * k)
    s = ivp(lambda t, y: [y[1], (0.98 - g * y[1] - k * y[0]) / m], 0.3, [0, 0], max_step=1e-3)
    i = np.argmax(s.y[0])
    near(math.exp(-pi * z / math.sqrt(1 - z * z)), 0.729, 3); near(math.sqrt(k / m), 32, 2)
    assert abs(s.y[0][i] - 0.0098 * 1.7292) < 1e-6 and abs(s.t[i] - 0.10) < 0.002
    near(s.y[0][i], 0.017, 2)
    # うなり、育つ振れ
    w, w0, t = 0.9, 1.0, np.linspace(0, 60, 500)
    s = ivp(lambda t, y: [y[1], math.cos(w * t) - y[0]], 60, [0, 0], t_eval=t)
    assert np.allclose(s.y[0], (np.cos(w * t) - np.cos(t)) / 0.19, atol=1e-8)
    assert np.allclose(s.y[0], 2 / 0.19 * np.sin(0.05 * t) * np.sin(0.95 * t), atol=1e-8)
    for Q in (20, 5):
        z = 1 / (2 * Q); d = math.sqrt(1 - z * z)
        s = ivp(lambda t, y: [y[1], math.cos(t) - 2 * z * y[1] - y[0]], 60, [0, 0], t_eval=t)
        assert np.allclose(s.y[0], Q * (np.sin(t) - np.exp(-z * t) * np.sin(d * t) / d), atol=1e-8)
        assert np.max(np.abs(s.y[0] - Q * (1 - np.exp(-z * t)) * np.sin(t))) < Q * z          # 誤差は最大の振れの ζ 倍の桁
    near(math.sqrt(1 - 0.025**2), 0.99969, 5)
    w0 = 2 * pi * 5e4
    near(200 / w0, 0.64e-3, 2); near(1e5 / w0, 0.32, 2)


# ---------- 8.5 因果律 ----------
def pv(f, w, L=4000.0):
    """主値積分（w の両側を対称にまとめる）。"""
    g = lambda u: (f(w + u) - f(w - u)) / u
    pts = [0, 0.5, 1, 2, 4, 8, 16, 64, 512, L]
    return sum(quad(g, a, b, limit=400, epsabs=1e-11)[0] for a, b in zip(pts, pts[1:]))


def causality():
    for m, g, k in CASES:
        G = green(m, g, k)
        for z in (0.0, 1.3, 0.8 + 0.4j):
            c = quad(lambda t: (G(t) * np.exp(1j * z * t)).real, 0, 90, limit=800)[0] + 1j * quad(lambda t: (G(t) * np.exp(1j * z * t)).imag, 0, 90, limit=800)[0]
            assert abs(c - 1 / (k - m * z * z - 1j * g * z)) < 1e-7
        r = np.roots([-m, -1j * g, k])
        assert np.all(r.imag < 0)
        for w in (0.0, 0.7, 2.2):                                              # eq:08-kk の符号
            c = chi(w, m, g, k)
            assert abs(pv(lambda u: chi(u, m, g, k).imag, w) / pi - c.real) < 1e-5
            assert abs(-pv(lambda u: chi(u, m, g, k).real, w) / pi - c.imag) < 1e-5
        s = 2 / pi * quad(lambda u: chi(u, m, g, k).imag / u, 0, np.inf, limit=800)[0]
        assert abs(s - 1 / k) < 1e-7
        s = quad(lambda u: u * chi(u, m, g, k).imag, 0, np.inf, limit=800)[0]
        assert abs(s - pi / (2 * m)) < 1e-6
    # 極の位置と逆変換（γ<0 では時間が逆の関数）
    m, k = 1.0, 1.0
    for g, t, val in ((0.6, 2.0, None), (0.6, -2.0, 0.0), (-0.6, 2.0, 0.0), (-0.6, -2.0, None)):
        L = 400.0
        v = quad(lambda w: (chi(w, m, g, k) * np.exp(-1j * w * t)).real, 0, L, limit=4000)[0] / pi
        d = math.sqrt(1 - 0.09)
        want = val if val is not None else (math.exp(-0.3 * t) if g > 0 else -math.exp(0.3 * t)) * math.sin(d * t) / d
        assert abs(v - want) < 1e-4, (g, t, v, want)
    # 反例：両側の指数関数
    c = 2 * quad(lambda t: math.exp(-t) / 2 * math.cos(1.4 * t), 0, 60)[0]
    assert abs(c - 1 / (1 + 1.4**2)) < 1e-9


# ---------- 8.6 吸収仕事率 ----------
def power():
    for m, g, k in CASES:
        w0, Q = math.sqrt(k / m), math.sqrt(m * k) / g
        for w in (0.5, w0, 3.0):
            F = 1.1 - 0.4j
            c = chi(w, m, g, k)
            f = lambda t: (F * np.exp(-1j * w * t)).real * (-1j * w * c * F * np.exp(-1j * w * t)).real
            P = w / (2 * pi) * quad(f, 0, 2 * pi / w)[0]
            A = abs(F) ** 2
            assert abs(P - 0.5 * w * A * c.imag) < 1e-10 and abs(P - 0.5 * g * w * w * abs(c) ** 2 * A) < 1e-10
            assert abs(P - A / (2 * g) / (1 + Q * Q * (w / w0 - w0 / w) ** 2)) < 1e-10
        a = math.sqrt(w0**2 + g * g / (4 * m * m))
        w1, w2 = a - g / (2 * m), a + g / (2 * m)
        assert abs(w1 * w2 - w0**2) < 1e-12 and abs(w2 - w1 - g / m) < 1e-12
        for w in (w1, w2):
            assert abs(1 / (1 + Q * Q * (w / w0 - w0 / w) ** 2) - 0.5) < 1e-12
    assert abs(math.sqrt(1 + 0.01) - 0.1 - 0.905) < 1e-3 and abs(math.sqrt(1 + 0.01) + 0.1 - 1.105) < 1e-3   # 図の矢印


# ---------- 8.7 過減衰極限 ----------
def overdamped():
    worst = 0
    for eps in (3 / 16, 0.1, 0.01, 1e-3):
        R = math.sqrt(1 - 4 * eps)
        a, b = 2 / (1 + R), (1 + R) / (2 * eps)
        assert 0 <= a - 1 <= 16 / 9 * eps + 1e-15 and 0 <= 1 - (1 + R) / 2 <= 4 / 3 * eps + 1e-15
        z = 1 / (2 * math.sqrt(eps))
        assert abs(a - (z - math.sqrt(z * z - 1)) / math.sqrt(eps)) < 1e-9 and abs(b - (z + math.sqrt(z * z - 1)) / math.sqrt(eps)) < 1e-9
        g = lambda u: abs((math.exp(-a * u) - math.exp(-b * u)) / R - math.exp(-u))
        cut = [0, 2 / b, 10 / b, 40 / b, 3, 60] if 40 / b < 3 else [0, 1 / b, 3 / b, 3, 60]
        I = sum(quad(g, p, q, limit=400)[0] for p, q in zip(cut, cut[1:]))
        worst = max(worst, I / eps)
        assert I <= 28 / 3 * eps
        for f, x0, v0 in ((lambda t: math.cos(3 * t), 1.0, 2.0), (lambda t: 1.0 if int(2 * t) % 2 else -1.0, -0.5, 0.0)):
            t = np.linspace(0, 6, 400)
            s = ivp(lambda t, y: [y[1], (f(t) - y[1] - y[0]) / eps, f(t) - y[2]], 6, [x0, v0, x0], t_eval=t, rtol=1e-8, atol=1e-10,
                    method="Radau", max_step=0.01)
            assert np.max(np.abs(s.y[0] - s.y[2])) <= eps * (4 * abs(x0) + 10) + 2 * eps * abs(v0)
    print("   L1 norm of G-G_od, max/eps = %.3f" % worst)
    # 光ピンセット
    r0 = 0.5e-6; k = 1e-5; m = 4 / 3 * pi * r0**3 * 1e3
    g = 6 * pi * 1e-3 * r0
    near(m * k / g**2, 5.9e-5, 2); near(g / k, 0.94e-3, 2); near(m / g, 0.056e-6, 2); assert (g / k) / (m / g) > 1e4
    # 反例：短く強い打撃
    eps, w = 1e-3, 1e-5                                    # 時間 γ/k、p/γ=1
    x = quad(lambda s: green(eps, 1, 1)(w - s), 0, w)[0] / w
    y = (1 - math.exp(-w)) / w
    assert abs(y - 1) < 1e-4 and abs(x / (w / (2 * eps)) - 1) < 0.01 and abs(green(eps, 1, 1)(0.5) - math.exp(-0.5)) < 3 * eps
    # χ と χ_od（1階の方程式の感受率）の割合の差
    for w in (0.1, 1, 30, 1000, 5000):
        r = abs(chi(w, eps, 1, 1) * (1 - 1j * w) - 1)
        q = eps * w * w / abs(1 - 1j * w)
        assert q <= eps * w and (r <= 1.1 * q if q < 0.05 else True)


# ---------- 独立検証の指摘への対応で加えた式と数値 ----------
def review():
    # 8.2 位相の図：ζ=0.1 での遅れ（度）
    for r, ph in ((0.2, 2.39), (1.0, 90.0), (4.0, 176.95)):
        assert abs(math.degrees(np.angle(chi(r, 1, 0.2, 1))) - ph) < 0.01
    # 8.3 短い打撃：動く距離、ばねと摩擦の力積の上界
    for m, g, k in CASES:
        p, w = 1.0, 0.05
        s = ivp(lambda t, y: [y[1], (p / w - g * y[1] - k * y[0]) / m, abs(k * y[0]), abs(g * y[1])], w, [0, 0, 0, 0])
        x, v, Jk, Jg = s.y[:, -1]
        assert 0 < x <= p * w / m and Jk <= k * p * w * w / m and Jg <= g * p * w / m and v <= p / m
    # 8.3 摩擦があれば、運動エネルギーは増えることがあるが、力学的エネルギーは増えない
    G = green(1, 0.2, 1); u = np.linspace(0, 20, 20001); dG = np.gradient(G(u), u)
    K, E = dG**2 / 2, dG**2 / 2 + G(u) ** 2 / 2
    assert np.max(np.diff(K)) > 1e-5 and np.max(np.diff(E[2:-2])) < 1e-9
    # 8.4 うなり：速い振動の1周期の平均仕事率の符号は、位相のずれ |ω0-ω|t が π の前後で変わる
    w = 0.9
    v = lambda t: (-w * math.sin(w * t) + math.sin(t)) / 0.19
    T = 2 * pi / 0.95
    P = lambda c: quad(lambda t: math.cos(w * t) * v(t), c - T / 2, c + T / 2)[0] / T
    assert P(10 * pi * 0.95) > 0 > P(10 * pi * 1.05) and P(5 * pi) > 0 > P(15 * pi) and P(25 * pi) > 0
    # 8.4 2つの音の和（1秒に2回）と、時間から振動数への換算
    t = np.linspace(0, 3, 1001); a, b = 2 * pi * 442, 2 * pi * 440
    assert np.allclose(np.cos(a * t) + np.cos(b * t), 2 * np.cos((a - b) * t / 2) * np.cos((a + b) * t / 2), atol=1e-9)
    assert abs((a - b) / 2 / pi - 2) < 1e-9                                   # |cos((a-b)t/2)| の1秒あたりの山の数
    near(1 / (2 * pi * 0.32), 0.5, 1); near(1 / (1e5 / (5e4)) , 0.5, 1)       # 1/(2πτ) = f0/(2Q)
    # 8.5 eq:08-kkhalf の第1式（正の振動数だけの式）
    def half(w, m, g, k):
        f = lambda u: u * chi(u, m, g, k).imag / (u + w)
        s = quad(lambda h: (f(w + h) - f(w - h)) / h, 0, w, limit=400)[0]
        return 2 / pi * (s + quad(lambda u: f(u) / (u - w), 2 * w, np.inf, limit=400)[0])
    for w, want in ((0.7, 1.50665), (1.6, -0.54868)):
        assert abs(half(w, 1, 0.4, 1) - chi(w, 1, 0.4, 1).real) < 1e-7 and abs(chi(w, 1, 0.4, 1).real - want) < 1e-5
    # 8.5 極が下半平面だけでも因果律をみたさない例
    t1 = 0.6
    for w in (0.7, 2.0):
        c = quad(lambda t: math.exp(-(t + t1)) * math.cos(w * t), -t1, 60, limit=400)[0] + 1j * quad(lambda t: math.exp(-(t + t1)) * math.sin(w * t), -t1, 60, limit=400)[0]
        assert abs(c - np.exp(-1j * w * t1) / (1 - 1j * w)) < 1e-9
    v = [math.exp(t1 * y) / (1 + y) for y in (1, 10, 30)]
    assert v[0] < 1 < v[1] < v[2] and v[2] > 1e6
    # 8.5 摩擦のない振動子：χ''=0 で χ' は変わる。負の摩擦では周期解があるが、ほかの解は離れる
    assert chi(0.5, 1, 0, 1).imag == 0 == chi(2, 1, 0, 1).imag and abs(chi(0.5, 1, 0, 1).real - 4 / 3) < 1e-12 and abs(chi(2, 1, 0, 1).real + 1 / 3) < 1e-12
    g, w = -0.4, 0.9; c = chi(w, 1, g, 1)
    d0 = 1e-3
    s = ivp(lambda t, y: [y[1], math.cos(w * t) - g * y[1] - y[0]], 30, [c.real + d0, (-1j * w * c).real])
    assert abs(s.y[0][-1] - (c * np.exp(-1j * w * 30)).real) > 50 * d0 and 0.5 * w * c.imag < 0
    # 8.6 吸収仕事率の合計は γ によらない（|F0|=1、m=1.3）。ローレンツ型の近似 eq:08-lorentz
    for g in (0.05, 0.5, 3.0):
        s = sum(quad(lambda u: 0.5 * u * chi(u, 1.3, g, 0.8).imag, a, b, limit=800)[0] for a, b in ((0, 0.7), (0.7, 0.9), (0.9, 3), (3, np.inf)))
        assert abs(s - pi / (4 * 1.3)) < 1e-6
    for Q in (50, 500):
        f = lambda r: 1 / (1 + Q * Q * (r - 1 / r) ** 2)
        L = lambda r: 1 / (1 + (2 * Q * (r - 1)) ** 2)
        assert max(abs(f(1 + d / Q) - L(1 + d / Q)) for d in np.linspace(-3, 3, 61)) < 0.5 / Q
    # 8.6 演習 B5(c)：止めれば減衰する系でも ω Im χ は負になりうる
    assert abs(pi / t1 * (np.exp(1j * pi) / (1 - 1j * pi / t1)).imag + 0.965) < 1e-3
    # 8.7 ε が大きければ、時間がたっても1階の方程式は使えない（ε=25、ω=ω0）
    eps = 25.0; w = 1 / math.sqrt(eps)
    assert abs(abs(1 / (1 - eps * w * w - 1j * w)) - 5) < 1e-9 and abs(abs(1 / (1 - 1j * w)) - 0.98) < 1e-3
    # 演習 B1(4)
    near(1.3 * 5.0, 6.5, 2); near(6.5 * 3.6, 23, 2)
    # 演習 B2(3) クレーン：一定の力を1周期だけ加えると、位置も速度も0に戻る
    s = ivp(lambda t, y: [y[1], 1 - y[0]], 2 * pi, [0, 0])
    assert np.max(np.abs(s.y[:, -1])) < 1e-8
    # 演習 B6(4)：押した直後の速度 S_n と、次に押す直前の速度
    z = 0.01; rq = math.exp(-z * pi / math.sqrt(1 - z * z))
    S = [1.0]
    for _ in range(2000):
        S.append(1 - rq * S[-1])
    assert min(S) > 0; near(S[1], 0.03, 1); near(S[2], 0.97, 2); near(S[-1], 0.51, 2); near(-rq * S[-1], -0.49, 2)
    # 演習 C4(4)：山の位置と高さ
    def peaks(Q):
        r = np.exp(np.linspace(math.log(0.085), math.log(1.3), 200001))
        n = np.arange(1, 400, 2)
        y = sum(1 / j**2 / (1 + Q * Q * (j * r - 1 / (j * r)) ** 2) for j in n)
        i = np.nonzero((y[1:-1] > y[:-2]) & (y[1:-1] > y[2:]))[0] + 1
        return r[i][::-1], y[i][::-1]
    x, y = peaks(1); assert len(x) == 1 and abs(x[0] - 1) < 0.1
    x, y = peaks(30)
    assert np.allclose(x[:4], [1, 1 / 3, 1 / 5, 1 / 7], rtol=2e-2) and np.allclose(y[:4] * np.array([1, 9, 25, 49]), 1, atol=0.02)
    # 演習 D1(b)：境目と、それ以外の場合の増え方
    T, sm, sig = sp.symbols("T m sigma", positive=True); u = sp.symbols("u", positive=True); k0, g0 = sp.symbols("k gamma", positive=True)
    assert sp.simplify(sp.integrate((u / sm) ** 2, (u, 0, T)) - T**3 / (3 * sm**2)) == 0                       # γ=k=0 の位置
    assert sp.simplify(sp.integrate((sp.exp(-g0 * u / sm) / sm) ** 2, (u, 0, sp.oo)) - 1 / (2 * g0 * sm)) == 0   # k=0 の速度
    assert sp.limit(sp.integrate(sp.cos(u) ** 2, (u, 0, T)) / T, T, sp.oo) == sp.Rational(1, 2)                 # γ=0、k>0 の速度
    for m, g, k in ((1, -0.3, 1), (1, 0.5, -0.4)):                             # γ<0、k<0：指数関数的
        lam = max(np.roots([m, g, k]).real)
        V = [ivp(lambda t, y: [y[1], (-g * y[1] - k * y[0]) / m, y[0] ** 2], t, [0, 1 / m, 0]).y[2][-1] for t in (40, 60)]
        assert lam > 0 and abs(math.log(V[1] / V[0]) / (2 * lam * 20) - 1) < 0.05
    # 演習 D2(c)：待ち時間
    near(math.exp(-1), 0.37, 2); near(1 - math.exp(-1), 0.63, 2); assert math.exp(-5) < 0.01


# ---------- 演習 A・B ----------
def ex_ab():
    a = math.log(2) / 5; wd = 4 * pi; w0 = math.hypot(a, wd)
    near(a, 0.139, 3); near(w0, 12.57, 4); near(a / w0, 0.011, 2); near(w0 / (2 * a), 45, 2)
    near(0.5 * w0**2, 79, 2); near(2 * 0.5 * a, 0.14, 2); near(1 - math.exp(-a), 0.13, 2); near(2 * pi * 2 * a / w0, 0.14, 2)
    near(10 * math.sqrt(0.96), 9.8, 2); near(10 * math.sqrt(0.92), 9.6, 2)
    for r, amp, d, ph in ((0.1, 1.01, 3, 2.3), (1, 2.5, 2, 90), (10, 0.0101, 3, 177.7)):
        c = chi(r, 1, 0.4, 1)
        near(abs(c), amp, d); assert abs(math.degrees(np.angle(c)) - ph) < 0.05
    r0, k = 0.5e-6, 1e-5
    m = 4 / 3 * pi * r0**3 * 1e3; w0 = math.sqrt(k / m)
    near(m, 5.24e-16, 3); near(math.sqrt(m * k), 7.24e-11, 3); near(w0, 1.38e5, 3)
    for mu, gg, z, ts, tf in ((1e-3, 9.42e-9, 65, 9.4e-4, 5.6e-8), (1.8e-5, 1.70e-10, 1.17, 1.3e-5, 4.1e-6)):
        g = 6 * pi * mu * r0; zz = g / (2 * math.sqrt(m * k)); s = math.sqrt(zz * zz - 1)
        near(g, gg, 3); near(zz, z, len(str(z).replace(".", ""))); near((zz + s) / w0, ts, 2); near(1 / (w0 * (zz + s)), tf, 2)
    near(s, 0.612, 3); near(zz - s, 0.56, 2); near(zz + s, 1.78, 3); near(1 / (4 * zz**2), 0.18, 2)
    assert 3 < (zz + s) / (zz - s) < 3.3
    # A4
    m, g, k = CASES[0]
    ce = lambda z: 1 / (k - m * z * z + 1j * g * z)
    assert abs(ce(1.1) - np.conj(chi(1.1, m, g, k))) < 1e-15 and np.all(np.roots([-m, 1j * g, k]).imag > 0)
    # B1
    T = lambda r, z: math.sqrt((1 + 4 * z * z * r * r) / ((1 - r * r) ** 2 + 4 * z * z * r * r))
    assert all(abs(T(math.sqrt(2), z) - 1) < 1e-12 for z in (0.1, 0.5, 2)) and T(3, .1) < T(3, .3) < T(3, 1) < 1 and T(1, .1) > T(1, .3)
    c = (k - 1j * g * 1.4) / (k - m * 1.4**2 - 1j * g * 1.4)
    assert abs(abs(c) - T(1.4 / math.sqrt(k / m), g / (2 * math.sqrt(k * m)))) < 1e-12
    near(T(4 / 1.3, 0.3), 0.24, 2); near((4 / 1.3) ** 2, 9.47, 3); near(0.36 * (4 / 1.3) ** 2, 3.41, 3)
    # B2
    for w in (0.7, 2 * pi, 9.0):
        s = ivp(lambda t, y: [y[1], min(t / w, 1) - y[0]], 14, [0, 0], max_step=0.01)
        assert abs(s.y[0][-1] - (1 - math.sin(w / 2) / (w / 2) * math.cos(14 - w / 2))) < 1e-7
    near(40 / (2 * pi), 6.4, 2)
    # B3
    for z in (0.1, 0.5):
        o = minimize_scalar(lambda u: -u * u * abs(chi(u, 1, 2 * z, 1)), bounds=(0.5, 3), method="bounded", options={"xatol": 1e-10})
        assert abs(o.x - 1 / math.sqrt(1 - 2 * z * z)) < 1e-4
    v = [u * u * abs(chi(u, 1, 1.5, 1)) for u in np.linspace(0.01, 50, 5000)]
    assert np.all(np.diff(v) > 0) and v[-1] < 1
    zz = lambda a: math.sqrt((1 - (a / 104) ** 2) / 2)
    near(100 / 104, 0.9615, 4); near((100 / 104) ** 2, 0.9246, 4); near(zz(100) ** 2, 0.0377, 3); near(zz(100), 0.19, 2)
    near(104**2 / 100, 108.2, 4); near(zz(101), 0.17, 2); near(zz(99), 0.22, 2)
    # B4
    w0 = 2 * pi * 5e4; Q = 100; k = 2.0
    near(w0, 3.14e5, 3); near(k / w0**2, 2.0e-11, 2); near(k / (w0 * Q), 6.4e-8, 2); near(10e-12 / k, 5e-12, 2); near(2 * Q / w0, 6.4e-4, 2)
    near(Q / pi, 32, 2); th = math.sqrt(4.1e-21 / 2); near(th, 4.5e-11, 2); near(th / 5e-12, 9, 1); near(5e-10 / th, 11, 2)
    near(5e4 * 5e-12, 0.25e-6, 2); near(1e5 / w0, 0.32, 2); near(256**2 * 0.32 / 3600, 6, 1)
    # B5
    I = lambda f, a, b, w: quad(lambda t: f(t) * math.cos(w * t), a, b, limit=400)[0] + 1j * quad(lambda t: f(t) * math.sin(w * t), a, b, limit=400)[0]
    w, t1 = 1.7, 0.6
    assert abs(I(lambda t: math.exp(-t), 0, 50, w) - 1 / (1 - 1j * w)) < 1e-9
    assert abs(I(math.exp, -50, 0, w) - 1 / (1 + 1j * w)) < 1e-9
    c = np.exp(1j * w * t1) / (1 - 1j * w)
    assert abs(I(lambda t: math.exp(-(t - t1)), t1, 50, w) - c) < 1e-9
    assert abs(c.imag - (math.sin(w * t1) + w * math.cos(w * t1)) / (1 + w * w)) < 1e-12
    assert (np.exp(1j * pi) / (1 - 1j * pi / t1)).imag < 0
    # B6
    z = 0.01; d = math.sqrt(1 - z * z); G = green(1, 2 * z, 1); Td = 2 * pi / d; q = math.exp(-z * Td)
    near(q, 0.939, 3); near(1 / (1 - q), 16, 2); near(1 / (1 + math.sqrt(q)), 0.51, 2); assert abs(1 / (2 * pi * z) - 16) < 0.5
    n = next(n for n in range(1, 99) if 1 - q**n > 0.9); assert n == 37
    near(math.log(10) / (z * Td), 36.6, 3)
    for n in (1, 4, 60):
        assert abs(sum(G(0.9 + j * Td) for j in range(n)) - (1 - q**n) / (1 - q) * G(0.9)) < 1e-12
    G = green(1, 0.4, 1); d = math.sqrt(0.96); q = math.exp(-0.2 * 2 * pi / d)
    for u in (0.3, 2.0):
        assert abs(G(pi / d + u) + math.sqrt(q) * G(u)) < 1e-12                # 2回目の力積 p√q で止まる


# ---------- 演習 C・D ----------
def ex_cd():
    # C1(4)
    near(math.atan(20), 1.521, 4); near(2 / pi * math.atan(20), 0.968, 3)
    z = 1e-3                                              # m=k=1, γ=2ζ, c=10γ
    v = 2 / pi * quad(lambda w: chi(w, 1, 2 * z, 1).imag / w, 1 - 20 * z, 1 + 20 * z, points=[1], limit=800)[0]
    assert abs(v - 0.968) < 2e-3
    # C2(1)(2)：矩形の力
    m, g, k = CASES[0]; p, w = 1.3, 0.8
    G = green(m, g, k)
    W = p / w * p / w * quad(G, 0, w)[0]
    f2 = lambda u: p * p * (math.sin(u * w / 2) / (u * w / 2)) ** 2 if u else p * p
    R = quad(lambda u: u * chi(u, m, g, k).imag * f2(u), 0, 200, limit=2000)[0] / pi
    assert abs(W - R) < 1e-5
    s = ivp(lambda t, y: [y[1], ((p / w if t < w else 0) - g * y[1] - k * y[0]) / m, g * y[1] ** 2], 80, [0, 0, 0], max_step=0.01)
    assert abs(s.y[2][-1] - W) < 1e-4
    w = 1e-4
    assert abs((p / w) ** 2 * quad(G, 0, w)[0] / (p * p / (2 * m)) - 1) < 1e-3
    # C3：速度の誤差の不等式
    for m in (0.1, 0.02, 0.004):
        x0, v0 = 1.0, 2.0
        t = np.linspace(0, 8, 4001)
        s = ivp(lambda t, y: [y[1], (math.sin(2 * t) - y[1] - y[0]) / m, math.sin(2 * t) - y[2]], 8, [x0, v0, x0], t_eval=t, max_step=m)
        x, u, y = s.y
        X = np.max(np.abs(x)); V = abs(v0) + 1 + X
        a = np.sin(2 * t) - x
        E = abs(u[0] - a[0]) * np.exp(-t / m) + m * (2 + V)
        assert np.max(np.abs(u)) <= V and np.all(np.abs(u - a) <= E + 1e-9)
        assert np.all(np.abs(u - (np.sin(2 * t) - y)) <= E + np.abs(x - y) + 1e-9)
    # C4
    amp = lambda n: 4 / (pi * n) * abs(chi(n / 3, 1, 1 / 30, 1))
    near(amp(1), 1.43, 3); near(amp(3), 12.7, 3); near(amp(5), 0.143, 3)
    near(4 / pi, 1.273, 4); near(4 / (3 * pi), 0.424, 3); near(4 / (5 * pi), 0.255, 3)
    near(abs(chi(1 / 3, 1, 1 / 30, 1)), 1.125, 4); near(abs(chi(5 / 3, 1, 1 / 30, 1)), 0.562, 3)
    P = lambda n: 0.5 * n / 3 * (4 / (pi * n)) ** 2 * chi(n / 3, 1, 1 / 30, 1).imag
    assert abs(P(1) / P(3) - 9 / 6401) < 1e-12; near(9 / 6401, 1.4e-3, 2)
    T = 6 * pi; m, g, k = 1, 1 / 30, 1
    s = ivp(lambda t, y: [y[1], (1 if (t % T) < T / 2 else -1) - g * y[1] - y[0]], 60 * T, [0, 0], rtol=1e-9, atol=1e-11, max_step=0.05,
            t_eval=60 * T - np.linspace(T, 0, 50))
    ser = sum(4 / (pi * n) * (1j * chi(n / 3, 1, g, 1) * np.exp(-1j * n / 3 * s.t)).real for n in range(1, 400, 2))
    assert np.max(np.abs(s.y[0] - ser)) < 1e-2
    # D1：分散の極限
    for m, g, k in CASES:
        G = green(m, g, k)
        dG = lambda t: (G(t + 1e-6) - G(t - 1e-6)) / 2e-6
        assert abs(quad(lambda t: G(t) ** 2, 0, 80, limit=800)[0] - 1 / (2 * g * k)) < 1e-7
        assert abs(quad(lambda t: dG(t) ** 2, 0, 80, limit=800)[0] - 1 / (2 * g * m)) < 1e-6
    # D2：最適な測定時間
    i = [lambda u, j=j: quad(lambda s: s**j * math.exp(-2 * s), 0, u)[0] for j in range(3)]
    A = lambda u: i[2](u) / u
    B = lambda u: (i[2](u) - i[1](u) ** 2 / i[0](u)) / u
    for f, best in ((A, 1.69), (B, 2.02)):
        o = minimize_scalar(lambda u: -f(u), bounds=(0.3, 8), method="bounded")
        near(o.x, best, 3)
    # 包絡線の近似そのものの確認（ζ=0.01、A だけ既知、総和で計算した情報量の最大の位置）
    z = 0.01
    def info(u):
        t = np.linspace(0, u / z, 4000)
        return np.mean((t * np.exp(-z * t) * np.cos(t)) ** 2)
    us = np.linspace(1, 3, 401)
    assert abs(us[np.argmax([info(u) for u in us])] - 1.69) < 0.06


if __name__ == "__main__":
    for fn in (free, resonance, green_transient, causality, power, overdamped, review, ex_ab, ex_cd):
        fn()
        print("ok", fn.__name__)
    print("python", platform.python_version(), "numpy", np.__version__, "scipy", scipy.__version__, "sympy", sp.__version__)
