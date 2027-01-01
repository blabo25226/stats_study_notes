"""第4章「1次元運動・相平面・ポテンシャル地形」の本文と解答の数値・恒等式・有限の反例を assert で確かめる。

使い方: python verify/check_ch04.py   （不一致があれば AssertionError で非0終了）

乱数は使わない。数値解との一致は有限個のパラメータで確かめるだけなので、証明の代わりにはならない。
4つの数値解法の比較と二重井戸の相図は sim_ch04.py に分けた。
"""
import math
import platform

import numpy as np
import scipy
import sympy as sp
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq
from scipy.special import ellipk, gamma as Gam

pi = math.pi
G0 = 9.8


def near(value, printed, digits):
    """value を有効数字 digits 桁に丸めると printed になるか。"""
    got = float(f"{value:.{digits - 1}e}")
    assert math.isclose(got, printed, rel_tol=1e-9), (value, printed)


def ivp(f, t1, y0, **kw):
    kw = {"rtol": 1e-11, "atol": 1e-13, "method": "DOP853", **kw}
    s = solve_ivp(f, (0, t1), y0, **kw)
    assert s.success
    return s


def ode_period(force, x0, tmax, m=1.0):
    """x0（右の転回点）から静かに放し、速度が正から負へ戻る時刻（1周期）を返す。"""
    ev = lambda t, z: z[1]
    ev.direction = -1
    s = ivp(lambda t, z: [z[1], force(z[0]) / m], tmax, [x0, 0.0], events=ev, max_step=tmax / 200)
    t = [u for u in s.t_events[0] if u > 1e-6]
    return t[0]


# ---------- 4.2 周期 ----------
def period():
    # 端での可積分性：U'=0 で C^2 なら発散、ドームでは有限
    f = lambda e: quad(lambda x: 1 / math.sqrt(0.25 * (1 - x * x) ** 2), 0, 1 - e, limit=400)[0]    # E-U=(1-x^2)^2/4
    assert f(1e-6) - f(1e-3) > 0.9 * math.log(1e3)
    r0, g, R = 0.3, 1.0, 1.0
    t = quad(lambda r: 1 / math.sqrt(4 / 3 * g * r**1.5 / math.sqrt(R)), 0, r0)[0]
    assert abs(t - (144 * R * r0 / g**2) ** 0.25) < 1e-7                                          # cex:dome と一致
    # cex:dome-time：U=x^2-|x|^{3/2}、E=0、x1=-1、x2=0
    W = lambda x: x * x - abs(x) ** 1.5
    assert W(-1) == 0 and all(W(x) < 0 for x in np.linspace(-0.999, -1e-6, 500))
    assert abs((W(-1 + 1e-6) - W(-1 - 1e-6)) / 2e-6 + 0.5) < 1e-6
    t = quad(lambda x: 4 * x**3 / math.sqrt(2 * (x**6 - x**8)), 0, 1)[0]                             # |x|=(置換の変数)^4
    assert abs(t - math.sqrt(2) * pi) < 1e-7
    # 小さい振動（非対称な U = x^2/2 + x^3/5）と eq:04-Ty の極限
    U = lambda x: x * x / 2 + x**3 / 5
    F = lambda x: -(x + 0.6 * x * x)
    dev = [abs(ode_period(F, A, 8) / (2 * pi) - 1) for A in (0.4, 0.2, 0.1)]
    assert dev[0] > dev[1] > dev[2] and dev[2] < 2e-3 and 3.4 < dev[1] / dev[2] < 4.6                # ずれは振れ幅の2乗
    # 4乗
    I4 = quad(lambda s: 1 / math.sqrt(1 - s**4), 0, 1)[0]
    near(I4, 1.3110, 5)
    near(2 * math.sqrt(2) * I4, 3.708, 4)
    for A in (0.5, 1.0, 2.0):
        assert abs(ode_period(lambda x: -4 * x**3, A, 12 / A) * A - 2 * math.sqrt(2) * I4) < 1e-7
    x, t, b, m, x0 = sp.symbols("x t b m x0", positive=True)
    ts = sp.sqrt(m / (2 * b)) / x0
    X = x0 / (1 - t / ts)
    assert sp.simplify(m * sp.diff(X, t, 2) - 4 * b * X**3) == 0
    assert sp.simplify(sp.diff(X, t) - sp.sqrt(2 * b / m) * X**2) == 0


# ---------- 4.3 相平面 ----------
def phase():
    x, v, t, g, m = sp.symbols("x v t gamma m", positive=True)
    xt = x + m * v / g * (1 - sp.exp(-g * t / m))
    vt = v * sp.exp(-g * t / m)
    assert sp.simplify(m * sp.diff(xt, t, 2) + g * sp.diff(xt, t)) == 0
    J = sp.Matrix([xt, vt]).jacobian([x, v])
    assert sp.simplify(J.det() - sp.exp(-g * t / m)) == 0
    # 図 04-area の右：e^{-gamma t/m}=0.2。(0.4,0.8)->(1.68,0.16) は m/gamma=2 の場合
    for (a, b), (c, d) in (((0.4, 0.8), (1.68, 0.16)), ((1.4, 0.8), (2.68, 0.16)), ((1.4, 1.8), (4.28, 0.36)), ((0.4, 1.8), (3.28, 0.36))):
        assert abs(a + 2 * b * 0.8 - c) < 1e-9 and abs(0.2 * b - d) < 1e-9
    # 二重井戸の流れで、差分で作ったヤコビ行列式が 1（gamma=0）、e^{-gamma t}（gamma=0.3）
    for gam in (0.0, 0.3):
        def flow(z):
            return ivp(lambda s, z: [z[1], z[0] - z[0] ** 3 - gam * z[1]], 5.0, z).y[:, -1]
        h = 1e-5
        z = np.array([0.7, 0.4])
        c1 = (flow(z + [h, 0]) - flow(z - [h, 0])) / (2 * h)
        c2 = (flow(z + [0, h]) - flow(z - [0, h])) / (2 * h)
        assert abs(c1[0] * c2[1] - c1[1] * c2[0] - math.exp(-gam * 5)) < 1e-6


# ---------- 4.4 振り子 ----------
def pendulum():
    th = sp.symbols("th", positive=True)
    q2 = sp.sin(th / 2) ** 2
    ser = sp.series(1 + q2 / 4 + sp.Rational(9, 64) * q2**2, th, 0, 6).removeO()
    assert sp.expand(ser - (1 + th**2 / 16 + sp.Rational(11, 3072) * th**4)) == 0
    tab = {10: (1.00191, 1.00190, 1.00191), 45: (1.03997, 1.03855, 1.03992), 90: (1.18034, 1.15421, 1.17601),
           150: (1.76220, 1.42837, 1.59658)}
    for deg, (e, s2, s4) in tab.items():
        a = math.radians(deg)
        assert round(2 / pi * ellipk(math.sin(a / 2) ** 2), 5) == e
        assert round(1 + a * a / 16, 5) == s2 and round(1 + a * a / 16 + 11 * a**4 / 3072, 5) == s4
        coef = [(math.prod(range(1, 2 * n, 2)) / math.prod(range(2, 2 * n + 1, 2))) ** 2 for n in range(150)]
        assert abs(sum(c * math.sin(a / 2) ** (2 * n) for n, c in enumerate(coef)) - 2 / pi * ellipk(math.sin(a / 2) ** 2)) < 1e-6
    near((2 / pi * ellipk(math.sin(math.radians(5)) ** 2) - 1) * 86400 / 60, 3, 1)
    near(4 * ellipk(math.cos(math.radians(1) / 2) ** 2) / (2 * pi), 3.9, 2)
    near(4 * ellipk(math.cos(math.radians(0.1) / 2) ** 2) / (2 * pi), 5.4, 2)
    # C1
    d = []
    for eta in (1e-2, 1e-4, 1e-6):
        q = math.sqrt(1 - eta)
        qp = math.sqrt(eta)
        I = quad(lambda s: q * math.cos(s) / math.sqrt(eta + (q * math.sin(s)) ** 2), 0, pi / 2, points=[qp], limit=400)[0]
        assert abs(I - math.log((1 + q) / qp)) < 1e-7
        d.append(abs(ellipk(1 - eta) - math.log(4 / qp)))
        s = np.linspace(1e-9, pi / 2, 4001)
        assert np.max((1 - q * np.cos(s)) / np.sqrt(eta + (q * np.sin(s)) ** 2)) <= 2
    assert d[0] > d[1] > d[2] and d[2] < 1e-5
    # 回転の時間（ell=g=1、E=2Q^2）
    Q = 1.3
    ev = lambda t, z: z[0] - pi
    s = ivp(lambda t, z: [z[1], -math.sin(z[0])], 10, [-pi, 2 * math.sqrt(Q * Q - 1)], events=ev)
    assert abs(s.t_events[0][0] - 2 / Q * ellipk(1 / Q**2)) < 1e-8
    rat = [4 * ellipk(1 - e) / (2 / math.sqrt(1 + e) * ellipk(1 / (1 + e))) for e in (1e-2, 1e-5, 1e-10)]
    assert abs(rat[0] - 2) > abs(rat[1] - 2) > abs(rat[2] - 2) and abs(rat[2] - 2) < 1e-6


# ---------- 4.5 二重井戸 ----------
def double_well():
    x, k, l, d = sp.symbols("x k l d", positive=True)
    U = k * (sp.sqrt(d**2 + x**2) - l) ** 2
    s = sp.series(U, x, 0, 6).removeO()
    assert sp.simplify(s.coeff(x, 2) + k * (l / d - 1)) == 0
    assert sp.simplify(s.coeff(x, 4) - k * l / d**3 / 4) == 0
    kk, l0, dd, m = 100, 0.100, 0.090, 0.10
    a, b = 2 * kk * (l0 / dd - 1), kk * l0 / dd**3
    near(math.sqrt(l0**2 - dd**2), 0.044, 2); near(math.sqrt(a / b), 0.040, 2)
    near(kk * (l0 - dd) ** 2, 0.010, 2); near(a * a / 4 / b, 0.0090, 2)
    near((l0**2 - dd**2) / dd**2, 0.23, 2); near(math.sqrt(2 * kk * (l0 - dd) ** 2 / m), 0.45, 2)
    U2 = 2 * kk * (l0**2 - dd**2) / l0**2
    xm = math.sqrt(l0**2 - dd**2)
    assert abs(float(sp.diff(U, x, 2).subs({x: xm, k: kk, l: l0, d: dd})) - U2) < 1e-9
    near(U2, 38, 2); near(2 * pi * math.sqrt(m / U2), 0.32, 2)
    V = lambda y: -y * y / 2 + y**4 / 4
    assert abs(V(0.2) + 0.0196) < 1e-12 and abs(V(0.2) - V(1.4)) < 1e-12
    # 勾配流は単調、摩擦のある系は行き過ぎる
    g = ivp(lambda t, z: [z[0] - z[0] ** 3], 30, [0.2]).y[0]
    assert np.all(np.diff(g) > -1e-9) and g.max() <= 1 + 1e-9 and abs(g[-1] - 1) < 1e-9
    w = ivp(lambda t, z: [z[1], z[0] - z[0] ** 3 - 0.3 * z[1]], 100, [0.2, 0.0]).y[0]
    assert w.max() > 1.1 and abs(w[-1] - 1) < 1e-5


# ---------- 4.6 散逸 ----------
def dissipation():
    # 慣性を無視できる条件：谷底の eps が小さくても、広い範囲で m|U''|/gamma^2 が小さくなければ行き先が変わる
    near(2 / 10**2, 0.02, 1); near((3 * 12**2 - 1) / 10**2, 4.3, 2)
    for g, x0, goal in ((10, 12.0, -1), (20, 30.0, -1), (10, 3.0, 1), (20, 5.0, 1)):
        s = solve_ivp(lambda t, z: [z[1], z[0] - z[0] ** 3 - g * z[1]], (0, 600), [x0, 0.0], method="LSODA", rtol=1e-10, atol=1e-12)
        assert s.success and abs(s.y[0][-1] - goal) < 1e-6, (g, x0)
    s = solve_ivp(lambda t, z: [(z[0] - z[0] ** 3) / 10], (0, 600), [12.0], method="LSODA", rtol=1e-10, atol=1e-12).y[0]
    assert np.all(np.diff(s) <= 1e-9) and abs(s[-1] - 1) < 1e-6
    # cex:flat の U'=x^3 sin^2(1/x)：C^1、x_n で 0、正
    f = lambda x: x**3 * math.sin(1 / x) ** 2
    assert all(abs(f(1 / (n * pi))) < 1e-20 for n in range(1, 50))
    df = lambda x: 3 * x * x * math.sin(1 / x) ** 2 - x * math.sin(2 / x)
    x = sp.symbols("x", positive=True)
    e = sp.diff(x**3 * sp.sin(1 / x) ** 2, x)
    assert all(abs(float(e.subs(x, s)) - df(s)) < 1e-12 for s in (0.3, 0.07))
    assert max(abs(df(s)) for s in np.linspace(1e-6, 1e-3, 2000)) < 2e-3
    # 渦（cex:nongradient、C3）
    c = 10.0
    s = ivp(lambda t, z: [-z[0] - c * z[1], c * z[0] - z[1]], 1.0, [1, 0]).y[:, -1]
    assert np.allclose(s, [math.exp(-1) * math.cos(c), math.exp(-1) * math.sin(c)], atol=1e-9)
    r = 0.7
    w = quad(lambda p: (-r * math.cos(p) - c * r * math.sin(p)) * (-r * math.sin(p)) + (c * r * math.cos(p) - r * math.sin(p)) * r * math.cos(p), 0, 2 * pi)[0]
    assert abs(w - 2 * pi * c * r * r) < 1e-9
    near(math.exp(-2 * pi / 10), 0.53, 2)


# ---------- 4.7 逆問題 ----------
def inverse():
    # 非対称で放物線でない U=x^2/2+x^3/5 の周期から幅を戻す
    U = lambda x: x * x / 2 + x**3 / 5
    x1 = lambda u: brentq(lambda x: U(x) - u, -5 / 3, 0)
    x2 = lambda u: brentq(lambda x: U(x) - u, 0, 3)
    F = lambda x: -(x + 0.6 * x * x)

    def T(E):                                       # 平方根の特異性を x=c+r sin(p) で除く
        a, b = x1(E), x2(E)
        c, r = (a + b) / 2, (b - a) / 2
        n = 400
        p = (np.arange(n) + 0.5) * pi / n - pi / 2
        x = c + r * np.sin(p)
        return math.sqrt(2) * np.sum(r * np.cos(p) / np.sqrt(E - x * x / 2 - x**3 / 5)) * pi / n
    assert abs(T(0.3) - ode_period(F, x2(0.3), 9)) < 1e-4
    for u in (0.1, 0.25, 0.4):                          # 左の山の高さ 0.463 より下
        n = 200                                    # E=u sin^2 p
        p = (np.arange(n) + 0.5) * pi / 2 / n
        val = sum(T(u * math.sin(q) ** 2) * 2 * math.sqrt(u) * math.sin(q) for q in p) * pi / 2 / n
        assert abs(val / (pi * math.sqrt(2)) - (x2(u) - x1(u))) < 1e-4
    # D1：等時性をもつ、放物線でない地形
    k, sg = 1.0, 0.5
    V = lambda x: (math.sqrt(1 / k + 2 * sg * x) - 1 / math.sqrt(k)) ** 2 / (2 * sg**2)
    x = sp.symbols("x")
    Vs = (sp.sqrt(1 + 2 * sp.Rational(1, 2) * x) - 1) ** 2 / (2 * sp.Rational(1, 4))
    dV = sp.lambdify(x, sp.diff(Vs, x))
    assert sp.diff(Vs, x, 2).subs(x, 0) == 1 and sp.diff(Vs, x, 3).subs(x, 0) == -3 * sp.Rational(1, 2)
    for E in (0.1, 0.5, 1.0, 1.5):
        y = math.sqrt(2 * E)
        a = y + sg / 2 * y * y
        assert abs(V(a) - E) < 1e-12
        assert abs(ode_period(lambda z: -float(dV(z)), a, 9) / (2 * pi) - 1) < 1e-7
    # 4次の項を加えると変わる
    assert abs(ode_period(lambda z: -z - 0.1 * z**3, 1.0, 9) / (2 * pi) - 1) > 0.02
    # もう1つの例 U=C(x-1/x)^2
    C = 0.5
    per = [ode_period(lambda z: -2 * C * (z - 1 / z) * (1 + 1 / z**2), a, 6) for a in (1.2, 2.0, 4.0)]
    assert max(abs(p / (2 * pi / (2 * math.sqrt(2 * C))) - 1) for p in per) < 1e-7


# ---------- 4.8 数値解法の式 ----------
def numerics():
    th, X, V = sp.symbols("th X V", real=True)                      # X=omega x、V=v
    assert sp.expand((1 - th**2 / 2 + th**4 / 24) ** 2 + (th - th**3 / 6) ** 2 - (1 - th**6 / 72 + th**8 / 576)) == 0
    V1 = V - th * X; X1 = X + th * V1                                # シンプレクティック オイラー法
    assert sp.expand(X1**2 + V1**2 - th * X1 * V1 - (X**2 + V**2 - th * X * V)) == 0
    Vh = V - th * X / 2; Xv = X + th * Vh; Vv = Vh - th * Xv / 2     # 速度ベレ法
    q = lambda a, b: b**2 + (1 - th**2 / 4) * a**2
    assert sp.expand(q(Xv, Vv) - q(X, V)) == 0
    J = sp.Matrix([Xv, Vv]).jacobian([X, V])
    assert sp.expand(J.det()) == 1 and sp.expand(J.trace() - (2 - th**2)) == 0
    assert sp.expand(sp.Matrix([X1, V1]).jacobian([X, V]).det()) == 1
    # theta=2：固有値 -1 の重根、歩数に比例して増える
    M = sp.Matrix([Xv, Vv]).jacobian([X, V]).subs(th, 2)
    assert M.eigenvals() == {-1: 2} and not M.is_diagonalizable()
    assert (M**1000 * sp.Matrix([0, 1]))[0] == -2000
    # 摩擦のある系を陽的オイラー法で：1歩の行列式 1-gamma*dt+dt^2（omega=m=1）
    near(1 - 0.001 + 0.1**2 - 1, 0.009, 1)
    y, u = 1.0, 0.0
    for _ in range(2000):
        y, u = y + 0.1 * u, u + 0.1 * (-y - 0.01 * u)
    assert y * y + u * u > 1e7
    r = lambda t: 1 - t**6 / 72 + t**8 / 576
    assert r(2.8) < 1 < r(2.85)
    near(1.25**40, 7.5e3, 2); near(r(0.5) ** 2000, 0.657, 3)
    near(2 * pi / 0.5, 13, 2); near(2000 * 0.5 / (2 * pi), 160, 2)


# ---------- 演習 A・B ----------
def ex_ab():
    near(math.sqrt(2 * (4 - 2) / 2), 1.4, 2); near(math.sqrt(2 * 4 / 2), 2.0, 2); near(math.sqrt(5), 2.2, 2)
    k = 2 * 1.8e-18 * (2.3e10) ** 2
    near(k, 1.9e3, 2)
    w = math.sqrt(k / 1.14e-26)
    near(w, 4.1e14, 2); near(2 * pi / w, 1.5e-14, 2); near(w / 2 / pi, 6.5e13, 2)
    s = sp.symbols("s", positive=True)
    De, al = sp.symbols("De al", positive=True)
    assert sp.simplify(sp.diff(De * (1 - sp.exp(-al * s)) ** 2, s, 2).subs(s, 0) - 2 * De * al**2) == 0
    assert sorted(np.roots([1, 5, 4]).real) == [-4.0, -1.0]
    c = (25 - 16) * math.radians(1) ** 2 / 16
    near(c, 1.7e-4, 2); near(86400 * c, 15, 2); near(11 / 3072 * math.radians(5) ** 4, 2e-7, 1)
    # B1(3)
    z = ivp(lambda t, x: [-(x[0] ** 3)], 20, [0.8]).y[0][-1]
    assert abs(z - 0.8 / math.sqrt(1 + 2 * 0.64 * 20)) < 1e-9
    # B2
    for n in (1, 1.5, 2, 4, 7):
        val = 2 * math.sqrt(2 * pi) * Gam(1 + 1 / n) / Gam(0.5 + 1 / n)
        ref = 2 * math.sqrt(2) * quad(lambda s: 1 / math.sqrt(1 - s**n), 0, 1)[0]
        assert abs(val - ref) < 1e-6
    assert abs(2 * math.sqrt(2 * pi) * Gam(2) / Gam(1.5) - 4 * math.sqrt(2)) < 1e-12
    f15 = lambda x: -1.5 * math.copysign(math.sqrt(abs(x)), x)            # 1<n<2（C^2 級でない）でも運動方程式の周期と一致
    assert abs(ode_period(f15, 1.0, 9) - 2 * math.sqrt(2 * pi) * Gam(1 + 1 / 1.5) / Gam(0.5 + 1 / 1.5)) < 1e-6
    # B3
    lam = math.sqrt(9.8 / 0.15)
    near(lam, 8.1, 2); near(math.log(200) / lam, 0.66, 2); near(math.log(2000) / lam, 0.94, 2)
    near(math.log(10) / lam, 0.28, 2)
    d0 = 2 * math.exp(-10 * lam)
    near(10 * lam, 80.8, 3); near(2 * math.exp(-80.8), 1.6e-35, 2)
    near(d0, 1.6e-35, 2); near(0.15 * d0, 2e-36, 1); near(1e-15 / (0.15 * d0), 4e20, 1)
    near(5e-3 * 9.8 * 0.15, 7.35e-3, 3)
    th = math.sqrt(4.1e-21 / (5e-3 * 9.8 * 0.15))
    near(th, 7e-10, 1); near(math.log(2 / th) / lam, 2.7, 2)
    # B4
    b = lambda x: 2.5 * x * x / (1 + x * x) - x
    U = lambda x: x * x / 2 - 2.5 * (x - math.atan(x))
    assert all(abs(b(x)) < 1e-14 for x in (0, 0.5, 2))
    db = lambda x: 5 * x / (1 + x * x) ** 2 - 1
    assert abs(db(0.5) - 0.6) < 1e-12 and abs(db(2) + 0.6) < 1e-12
    for x in (0.3, 1.7):
        assert abs(U(x) + quad(b, 0, x)[0]) < 1e-12
    near(U(0.5), 0.034, 2); near(U(2), -0.232, 3); near(U(0.6), 0.0310, 3); near(U(0.5), 0.0341, 3)
    xr = brentq(lambda x: U(x) - U(0.6), 2, 5)
    near(xr, 2.87, 3)
    for x0, goal in ((0.4, 0.0), (0.6, 2.0)):
        y = ivp(lambda t, z: [b(z[0])], 80, [x0]).y[0]
        assert abs(y[-1] - goal) < 1e-6 and (np.all(np.diff(y) <= 1e-9) or np.all(np.diff(y) >= -1e-9))
    y = ivp(lambda t, z: [z[1], b(z[0])], 60, [0.6, 0], max_step=0.02).y[0]
    assert abs(y.max() - xr) < 1e-3 and y.min() > 0.6 - 1e-6
    # B4(6)：beta の両側と境目での安定な状態
    be_hi = (2.1 + math.sqrt(2.1**2 - 4)) / 2
    for be, x0, goal in ((2.1, 3.0, be_hi), (2.1, 0.8, be_hi), (2.1, 0.6, 0.0), (1.9, 3.0, 0.0), (2.0, 0.9, 0.0)):
        y = ivp(lambda t, z: [be * z[0] ** 2 / (1 + z[0] ** 2) - z[0]], 400, [x0]).y[0]
        assert abs(y[-1] - goal) < 1e-6, (be, x0)
    # B5：運動方程式の数値解と公式（R=g=1）
    for A in (0.3, 1.0):
        ev = lambda t, z: z[1]
        ev.direction = -1
        s = ivp(lambda t, z: [z[1], -(z[0] * z[1] ** 2 + z[0]) / (1 + z[0] ** 2)], 12, [A, 0], events=ev, max_step=0.05)
        t1 = [t for t in s.t_events[0] if t > 1e-6][0]
        T = 4 * quad(lambda p: math.sqrt(1 + (A * math.sin(p)) ** 2), 0, pi / 2)[0]
        assert abs(t1 - T) < 1e-7
    T = 4 * quad(lambda p: math.sqrt(1 + (0.1 * math.sin(p)) ** 2), 0, pi / 2)[0]
    assert abs(T / (2 * pi) - (1 + 0.01 / 4)) < 1e-5
    # B5(5)：左右対称でない等時性の針金（h=y^2/2、s=y+0.15y^2）。傾き |dh/ds|<1 なので平面の曲線にできる
    sl = lambda y: y / (1 + 0.3 * y)
    assert max(abs(sl(y)) for y in np.linspace(-0.6, 0.6, 201)) < 1
    ys = lambda s: (math.sqrt(1 + 0.6 * s) - 1) / 0.3
    for y0 in (0.1, 0.3, 0.6):
        assert abs(ode_period(lambda s: -sl(ys(s)), y0 + 0.15 * y0 * y0, 9) / (2 * pi) - 1) < 1e-7
    hor = lambda b: abs(quad(lambda y: math.sqrt((1 + 0.3 * y) ** 2 - y * y), 0, b)[0])
    assert abs(hor(0.6) - hor(-0.6)) > 0.1                                # 同じ高さでの左右の水平距離が違う


# ---------- 演習 C・D ----------
def ex_cd():
    a, b, x = sp.symbols("a b x", positive=True)
    f = a * x - b * x**3
    xc = sp.sqrt(a / (3 * b))
    hc = 2 * a ** sp.Rational(3, 2) / (3 * sp.sqrt(3 * b))
    assert sp.simplify(f.subs(x, xc) - hc) == 0
    assert sp.simplify(f.subs(x, 2 * xc) + hc) == 0
    y = sp.symbols("y", real=True)
    g = a * (y - xc) - b * (y - xc) ** 3 + hc
    assert sp.simplify(sp.expand(g - (sp.sqrt(3 * a * b) * y**2 - b * y**3))) == 0
    A, B, gam = 1.3, 0.7, 2.0
    kap = math.sqrt(3 * A * B)
    lim, val = pi * gam / math.sqrt(kap), []
    for dl in (1e-2, 1e-4, 1e-6):
        w = math.sqrt(dl / kap)
        T = quad(lambda s: gam * w / (dl + (w * s) ** 2 * (kap - B * w * s)), -0.8 / w, 0.8 / w, limit=2000, points=[-10, 0, 10])[0]
        val.append(abs(math.sqrt(dl) * T / lim - 1))
    assert val[0] > val[1] > val[2] and val[2] < 5e-3, val
    # C2(4)：h>h_c で慣性があっても1点へ
    h = 2 / (3 * math.sqrt(3)) * 1.05
    root = brentq(lambda z: z - z**3 + h, 1, 2)
    for z0 in ((-2, 0), (-1, 3), (2, -4)):
        assert np.allclose(ivp(lambda t, z: [z[1], z[0] - z[0] ** 3 + h - 0.2 * z[1]], 300, z0).y[:, -1], [root, 0], atol=1e-6)
    # D2：1周で失うエネルギーと、行き先の順番
    assert abs(2 * quad(lambda s: s * math.sqrt(1 - s * s / 2), 0, math.sqrt(2))[0] - 4 / 3) < 1e-9
    def J(E):                                       # E>0 の軌道の x>0 の部分での ∮v dx
        xm = math.sqrt(1 + math.sqrt(1 + 4 * E))
        g = lambda p: math.sqrt(max(0.0, 2 * (E + (xm * math.sin(p)) ** 2 / 2 - (xm * math.sin(p)) ** 4 / 4))) * xm * math.cos(p)
        return 2 * quad(g, 0, pi / 2)[0]
    assert abs(J(0) - 4 / 3) < 1e-9
    near(J(0.5), 3.5, 2)
    g0 = 0.02
    v = [0.2396, 0.3505]                                             # sim_ch04.py の C7 の値
    for v0, side in ((0.15, 1), (0.295, -1), (0.38, 1)):
        e = ivp(lambda t, z: [z[1], z[0] - z[0] ** 3 - g0 * z[1]], 600, [0, v0], rtol=1e-9, atol=1e-11).y[0][-1]
        assert abs(e - side) < 0.05, (v0, e)
    assert 0.15 < v[0] < 0.295 < v[1] < 0.38
    near(0.5 * v[0] ** 2 / (4 * g0 / 3), 1.08, 3)


if __name__ == "__main__":
    for fn in (period, phase, pendulum, double_well, dissipation, inverse, numerics, ex_ab, ex_cd):
        fn()
        print("ok", fn.__name__)
    print("python", platform.python_version(), "numpy", np.__version__, "scipy", scipy.__version__, "sympy", sp.__version__)
