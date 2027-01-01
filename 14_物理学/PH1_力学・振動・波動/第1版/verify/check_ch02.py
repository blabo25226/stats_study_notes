"""第2章「ニュートンの法則と運動方程式」の本文と解答の数値・恒等式・有限の反例を assert で確かめる。

使い方: python verify/check_ch02.py   （不一致があれば AssertionError で非0終了）

乱数は使わない。数値解との一致は有限個のパラメータで確かめるだけなので、証明の代わりにはならない。
"""
import math
import platform

import numpy as np
import scipy
import sympy as sp
from scipy.integrate import solve_ivp

pi = math.pi
G, RHO_A, MU_A, RHO_W = 9.8, 1.2, 1.8e-5, 1.0e3


def near(value, printed, digits):
    """value を有効数字 digits 桁に丸めると printed になるか。"""
    got = float(f"{value:.{digits - 1}e}")
    assert math.isclose(got, printed, rel_tol=1e-9), (value, printed)


def ivp(f, t1, y0, **kw):
    s = solve_ivp(f, (0, t1), y0, rtol=1e-11, atol=1e-13, **kw)
    assert s.success
    return s


# ---------- 2.1 運動学と座標系 ----------
def kinematics():
    t, w, ell = sp.symbols("t omega ell", positive=True)
    r = sp.Matrix([ell * sp.cos(w * t), ell * sp.sin(w * t)])
    assert sp.simplify(r.diff(t, 2) + w**2 * r) == sp.zeros(2, 1)
    near(10**2 / 50, 2.0, 2)
    a_eq = 6.4e6 * (2 * pi / 86400) ** 2
    near(a_eq, 0.034, 2)
    near(a_eq / G * 100, 0.35, 2)
    near((250 / 3.0e8) ** 2, 7e-13, 1)
    # 反例2.3：回転する座標系で、静止した点は大きさ d*Omega^2 の加速度をもつ
    d, W = sp.symbols("d Omega", positive=True)
    rot = sp.Matrix([[sp.cos(W * t), sp.sin(W * t)], [-sp.sin(W * t), sp.cos(W * t)]])
    rp = rot * sp.Matrix([d, 0])
    a = rp.diff(t, 2)
    assert sp.simplify(a.dot(a) - (d * W**2) ** 2) == 0
    assert sp.simplify(a + W**2 * rp) == sp.zeros(2, 1)
    # 3次元で、軸から d、高さ z の点：加速度は軸からの距離 d で決まり、軸の上（d=0）の点は止まったまま
    z = sp.symbols("z", real=True)
    rot3 = sp.diag(rot, 1)
    a3 = (rot3 * sp.Matrix([d, 0, z])).diff(t, 2)
    assert sp.simplify(a3.dot(a3) - (d * W**2) ** 2) == 0
    assert (rot3 * sp.Matrix([0, 0, z])).diff(t) == sp.zeros(3, 1)
    # 地球の回転：進路の曲がりの割合 Omega*t（コリオリの加速度 2*Omega*v を2回積分し、v*t で割る）
    om = 2 * pi / 86400
    near(om, 7.3e-5, 2)
    near(om * 100 * 100, 0.7, 1)
    tau, vv = sp.symbols("tau v", positive=True)
    dev = sp.integrate(sp.integrate(2 * W * vv, (tau, 0, tau)), (tau, 0, t))
    assert sp.simplify(dev / (vv * t) - W * t) == 0


# ---------- 2.2, 2.3 質量、重さ、力の法則 ----------
def laws():
    near(60 * G, 588, 3)
    near(60 * 1.6, 96, 2)
    near(1 / 6.0e24, 2e-25, 1)
    near(2 * 10 / 6400 * 100, 0.3, 1)
    # MICROSCOPE の上限（誤差は 1 標準偏差）は 1e-14 より小さい
    assert 1.5e-15 + 2 * math.hypot(2.3e-15, 1.5e-15) < 1e-14
    # 2つの抵抗の式が等しくなるレイノルズ数 12/C_D
    mu, rho, r0, v, cd = sp.symbols("mu rho r0 v C_D", positive=True)
    sol = sp.solve(6 * sp.pi * mu * r0 * v - cd * rho * sp.pi * r0**2 * v**2 / 2, v)
    assert any(sp.simplify(rho * s * r0 / mu - 12 / cd) == 0 for s in sol)
    assert 12 / 0.5 < 30 <= 12 / 0.4
    # 第1章の C rho r0^2 v^2 と書き直した C_D の関係
    assert sp.simplify(cd * rho * sp.pi * r0**2 / 2 - (sp.pi / 2 * cd) * rho * r0**2) == 0
    # 本の片面が受ける大気の力、空気の浮力と水の重さの比
    near(1.0e5 * 0.20 * 0.15, 3000, 1)
    near(RHO_A / RHO_W, 1e-3, 1)


# ---------- 2.4 例題 ----------
def examples():
    s20, s30, c20, c30 = (f(math.radians(x)) for f in (math.sin, math.cos) for x in (20, 30))
    near(math.tan(math.radians(20)), 0.36, 2)
    near(math.tan(math.radians(30)), 0.58, 2)
    assert math.tan(math.radians(20)) <= 0.40 < math.tan(math.radians(30))
    near(G * (s30 - 0.30 * c30), 2.4, 2)
    near(s20, 0.34, 2)
    near(0.40 * c20, 0.38, 2)
    # エレベーター
    for a, shown in ((1.5, 69), (0, 60), (-1.5, 51), (-G, 0)):
        assert round(60 * (1 + a / G)) == shown
    near((6400 / 6800) ** 2, 0.89, 2)
    # 糸でつながれた2物体
    m1, m2, g, a, T = sp.symbols("m1 m2 g a T", positive=True)
    s = sp.solve([m1 * a - T, m2 * a - m2 * g + T], [a, T], dict=True)[0]
    assert sp.simplify(s[a] - m2 * g / (m1 + m2)) == 0
    assert sp.simplify(s[T] - m1 * m2 * g / (m1 + m2)) == 0
    assert sp.limit(s[a], m1, 0) == g and sp.limit(s[T], m1, 0) == 0
    assert sp.limit(s[a], m1, sp.oo) == 0 and sp.simplify(sp.limit(s[T], m1, sp.oo) - m2 * g) == 0
    near(0.10 / 0.50 * G, 2.0, 2)
    near(0.40 * 0.10 / 0.50 * G, 0.78, 2)
    # 軽い糸：張力の差の割合は、水平な部分で m_str/m1、吊り下がった部分で m_str/m2
    ms = sp.symbols("m_str", positive=True)
    a0 = m2 * g / (m1 + m2)
    assert sp.simplify(ms * a0 / (m1 * a0) - ms / m1) == 0
    assert sp.simplify(ms * (g - a0) / (m2 * (g - a0)) - ms / m2) == 0
    assert sp.simplify(m2 * (g - a0) - m1 * a0) == 0
    # m1+m2 より十分小さいだけでは足りない例（糸はすべて机の上）
    M1, M2, MS = 0.01, 1.0, 0.01
    acc = M2 * G / (M1 + M2 + MS)
    assert MS / (M1 + M2) < 0.01 and math.isclose((M1 + MS) * acc / (M1 * acc), 2)
    # 加速度のずれ。糸の質量 ms のうち h が吊り下がっているとき、箱・糸・おもりの運動方程式から求める
    h, Tb, Tc, Tw, Ip = sp.symbols("h T_box T_corner T_weight I_p", positive=True)  # Ip = I/(滑車の半径)^2
    s = sp.solve([m1 * a - Tb, (ms - h) * a - (Tc - Tb), h * a - (h * g + Tw - Tc), m2 * a - (m2 * g - Tw)],
                 [a, Tb, Tc, Tw], dict=True)[0]
    dev = sp.simplify(s[a] / a0 - 1)
    assert sp.simplify(dev - (h * (m1 + m2) - m2 * ms) / (m2 * (m1 + m2 + ms))) == 0
    assert sp.simplify(dev.subs(h, ms) - ms * m1 / (m2 * (m1 + m2 + ms))) == 0
    # dev は h の1次式で増加。両端 h=0, ms での大きさがどちらも ms/m2 未満なので、0<=h<=ms で |dev| < ms/m2
    assert sp.simplify(dev.subs(h, 0) + ms / (m1 + m2 + ms)) == 0
    assert sp.simplify(ms / m2 - dev.subs(h, ms) - ms * (m2 + ms) / (m2 * (m1 + m2 + ms))) == 0
    # m_str/(m1+m2) が 0.01 未満でも加速度が約2倍になる本文の例（糸はすべて吊り下がった部分）
    ex = {m1: 1, m2: sp.Rational(1, 100), ms: sp.Rational(1, 100), h: sp.Rational(1, 100)}
    assert (ms / (m1 + m2)).subs(ex) < 0.01 and abs(float(dev.subs(ex)) + 1 - 1.98) < 0.005
    # 滑車（回転の式 I*a/rho = (T_corner - T_box)*rho）：動かす質量に I/rho^2 が加わるだけ
    s = sp.solve([m1 * a - Tb, Ip * a - (Tc - Tb), m2 * a - (m2 * g - Tc)], [a, Tb, Tc], dict=True)[0]
    assert sp.simplify(s[a] - m2 * g / (m1 + m2 + Ip)) == 0
    # 図2.3 の矢印の長さ（mg=2.5 とした (イ) の場合）
    assert abs(2.5 * c30 - 2.165) < 1e-3 and abs(2.5 * s30 - 1.25) < 1e-9 and abs(0.30 * 2.5 * c30 - 0.65) < 1e-3
    # 水平に投げた球の図：r = 1.2 lam/(1+(lam-1)cos th) は運動方程式の解で、地面 r=1 に着く角度が図と合う
    for lam, deg in ((0.3, 23.9), (0.7, 57.76)):
        ev = lambda t, y: math.hypot(y[0], y[1]) - 1
        ev.terminal = True
        f = lambda t, y: [y[2], y[3], -y[0] / math.hypot(y[0], y[1]) ** 3, -y[1] / math.hypot(y[0], y[1]) ** 3]
        s = ivp(f, 5, [0, 1.2, math.sqrt(lam / 1.2), 0], events=ev)
        th = np.arctan2(s.y[0], s.y[1])
        assert np.allclose(np.hypot(s.y[0], s.y[1]), 1.2 * lam / (1 + (lam - 1) * np.cos(th)), atol=1e-8)
        assert abs(math.degrees(th[-1]) - deg) < 0.05


def pendulum():
    t = sp.symbols("t")
    g, m, ell = sp.symbols("g m ell", positive=True)
    th = sp.Function("theta")(t)
    er = sp.Matrix([sp.sin(th), -sp.cos(th)])
    et = sp.Matrix([sp.cos(th), sp.sin(th)])
    assert sp.simplify(er.diff(t) - th.diff(t) * et) == sp.zeros(2, 1)
    assert sp.simplify(et.diff(t) + th.diff(t) * er) == sp.zeros(2, 1)
    acc = (ell * er).diff(t, 2)
    assert sp.simplify(acc - ell * th.diff(t, 2) * et + ell * th.diff(t) ** 2 * er) == sp.zeros(2, 1)
    grav = sp.Matrix([0, -m * g])
    assert sp.simplify(grav + m * g * sp.sin(th) * et - m * g * sp.cos(th) * er) == sp.zeros(2, 1)
    # 数値解で、最も低い点での張力 = m g (3 - 2 cos theta0)
    for th0 in (math.radians(60), math.radians(30), math.radians(85)):
        ev = lambda t, y: y[0]
        ev.terminal = True
        s = ivp(lambda t, y: [y[1], -G * math.sin(y[0])], 5, [th0, 0], events=ev)
        thd = s.y_events[0][0][1]
        assert math.isclose(1 + thd**2 / G, 3 - 2 * math.cos(th0), rel_tol=1e-7)
    assert math.isclose(3 - 2 * math.cos(math.radians(60)), 2)


# ---------- 2.5 解ける例 ----------
def falls():
    near(math.sqrt(2 * 0.80 / G), 0.40, 2)
    near(math.sqrt(2 * G * 0.80), 4.0, 2)
    near(math.sqrt(2 * G * 1000), 140, 2)
    s = sp.symbols("s", positive=True)
    for p, y, x in ((1, 1 - sp.exp(-s), s - (1 - sp.exp(-s))), (2, sp.tanh(s), sp.log(sp.cosh(s)))):
        assert sp.simplify((y.diff(s) - 1 + y**p).rewrite(sp.exp)) == 0
        assert sp.simplify((x.diff(s) - y).rewrite(sp.exp)) == 0 and x.subs(s, 0) == 0
    assert sp.series(1 - (1 - sp.exp(-s)) / s, s, 0, 2).removeO() == s / 2
    assert sp.series(1 - sp.tanh(s) / s, s, 0, 3).removeO() == s**2 / 3
    # 元の変数での数値解と式（線形・2乗）
    m, gam, c = 0.7, 0.5, 0.3
    for f, vinf, v, X in (
        (lambda u: gam * u, m * G / gam, lambda t, V: V * (1 - math.exp(-G * t / V)),
         lambda t, V: V * t - V / G * V * (1 - math.exp(-G * t / V))),
        (lambda u: c * u * u, math.sqrt(m * G / c), lambda t, V: V * math.tanh(G * t / V),
         lambda t, V: V**2 / G * math.log(math.cosh(G * t / V)))):
        for t1 in (0.1, 1.0, 5.0):
            sol = ivp(lambda t, y: [y[1], G - f(y[1]) / m], t1, [0, 0]).y[:, -1]
            assert abs(sol[1] - v(t1, vinf)) < 1e-7 and abs(sol[0] - X(t1, vinf)) < 1e-7
    # パラシュート
    v1, v2 = math.sqrt(80 * G / 0.25), math.sqrt(80 * G / 25)
    near(v1, 56, 2); near(v2, 5.6, 2); near(v1 * 3.6, 200, 1)
    s99 = math.atanh(0.99)
    near(s99, 2.65, 3); near(0.5 * math.log(1.99 / 0.01), 2.65, 3)
    near(s99 * v1 / G, 15, 2)
    near(math.log(math.cosh(s99)), 1.96, 3)
    near(1.96 * 56**2 / G, 6.3e2, 2)
    near(RHO_A * 56 * 0.5 / MU_A, 2e6, 1)
    assert RHO_A * 56 * 0.5 / MU_A > 1e5      # なめらかな球の C_D が一定とみなせる範囲の外
    near(7.0**2 / G, 5, 1)
    # 反例2.5：一定の抵抗 b < mg では速さが限りなく増える
    mm_, gg, bb, tt = sp.symbols("m g b t", positive=True)
    vb = (gg - bb / mm_) * tt
    assert sp.simplify(mm_ * vb.diff(tt) - (mm_ * gg - bb)) == 0
    near(5.6**2 / (2 * G), 1.6, 2)
    near(25 * 56**2, 7.8e4, 2)
    assert math.isclose(25 * 56**2 / (80 * G), 100, rel_tol=1e-9)
    # ロケット
    near(math.exp(3), 20, 2); near((1 - math.exp(-3)) * 100, 95, 2)
    u, q, m0, tb = 3.0, 0.2, 1.0, 4.0
    vv = ivp(lambda t, y: [q * u / (m0 - q * t)], tb, [0]).y[0, -1]
    assert math.isclose(vv, u * math.log(m0 / (m0 - q * tb)), rel_tol=1e-8)
    # ガスを少しずつ離散的に噴き出す（1回ごとに運動量が釣り合う）と、刻みを細かくして u log(m0/m1) に近づく
    err = []
    for n in (1000, 2000):
        dm, mm, v = 0.8 / n, 1.0, 0.0
        for _ in range(n):
            v += u * dm / mm          # 残り mm-dm の速度増加 dv: (mm-dm)dv = dm(u-dv)
            mm -= dm
        err.append(abs(v - u * math.log(1 / 0.2)))
    assert err[1] < 0.55 * err[0] < 0.01


# ---------- 2.6 決定論 ----------
def determinism():
    t, g, R, tw = sp.symbols("t g R t_w", positive=True)
    r = g**2 / (144 * R) * (t - tw) ** 4
    assert sp.simplify(r.diff(t, 2) - g**2 * (t - tw) ** 2 / (12 * R)) == 0
    assert sp.simplify(r.diff(t, 2) ** 2 - g**2 * r / R) == 0
    assert all(r.diff(t, k).subs(t, tw) == 0 for k in (0, 1, 2))
    x = sp.symbols("x", positive=True)     # x = r/R
    h = sp.Rational(2, 3) * R * x ** sp.Rational(3, 2)
    assert sp.simplify(h.diff(x) / R - sp.sqrt(x)) == 0
    # 垂直抗力 N/(mg) = cos(phi) - v^2 kappa/g。sin(phi)=sqrt(x)、v^2 = 2 g h、kappa = dphi/dr
    cosphi = sp.sqrt(1 - x)
    kappa = sp.asin(sp.sqrt(x)).diff(x) / R
    N = cosphi - 2 * h * kappa
    assert sp.simplify(N * cosphi - (1 - sp.Rational(5, 3) * x)) == 0      # 0 になるのは x = 3/5
    v2 = sp.simplify((r.diff(t)) ** 2 - 2 * g * h.subs(x, r / R))
    assert sp.simplify(v2.subs({t: 3, tw: 1, g: 2, R: 5})) == 0
    near((0.6 * 144 / G**2) ** 0.25, 0.97, 2)
    # 符号つきの道のりでの力 sgn(r) sqrt|r| は連続で、r=0 での差分商だけが発散する
    F = lambda y: math.copysign(math.sqrt(abs(y)), y)
    assert all(abs(F(e)) <= 1e-3 and F(e) == -F(-e) for e in (1e-6, 1e-8, 1e-10))
    assert F(1e-10) / 1e-10 > 1e4
    # 図2.8左（ドーム）の垂直抗力の矢印：面に垂直で、長さは mg cos(phi)（重力の矢印は 0.365）
    xr = 1 - (1 - 1.5 * 0.445) ** (2 / 3)
    sn, cs = math.sqrt(xr), math.sqrt(1 - xr)
    dx, dy = 0.627 - 0.445, -0.080 + 0.255
    assert abs(math.degrees(math.atan2(dx, dy) - math.atan2(sn, cs))) < 0.5
    assert abs(math.hypot(dx, dy) - 0.365 * cs) < 3e-3
    # 図の断面 (2/3)(1-(1-x)^{3/2}), (2/3)x^{3/2} は、弧長 x で測った傾き sqrt(x) の曲線
    X, Y = sp.Rational(2, 3) * (1 - (1 - x) ** sp.Rational(3, 2)), sp.Rational(2, 3) * x ** sp.Rational(3, 2)
    assert sp.simplify(X.diff(x) ** 2 + Y.diff(x) ** 2 - 1) == 0
    # 引力による落下
    r0, k = 1.5e11, 1.33e20
    near(math.sqrt(2 * r0**3 / k) / 86400, 82, 2)
    exact = pi / 2 * math.sqrt(r0**3 / (2 * k))
    near(exact / 86400, 65, 2)
    # r0=k=1 で、r=eps に達する時刻が pi/(2 sqrt 2) に近づく
    ev = lambda t, y: y[0] - 1e-3
    ev.terminal = True
    s = ivp(lambda t, y: [y[1], -1 / y[0] ** 2], 2, [1, 0], events=ev)
    assert abs(s.t_events[0][0] - pi / (2 * math.sqrt(2))) < 1e-4
    assert np.all(s.y[0] <= 1 - s.t**2 / 2 + 1e-9)


# ---------- 演習 A, B ----------
def ex_ab():
    near(96 / G, 9.8, 2); near(60 * 8.6 / 9.8, 53, 2); near(G * (6400 / 6800) ** 2, 8.7, 2)
    near(400 / (2 * 0.70 * G), 29, 2); near(400 / (2 * 0.10 * G), 2.0e2, 2)
    m1, m2, g = sp.symbols("m1 m2 g", positive=True)
    a, T = (m2 - m1) * g / (m1 + m2), 2 * m1 * m2 * g / (m1 + m2)
    assert sp.simplify(m1 * a - T + m1 * g) == 0 and sp.simplify(m2 * a - m2 * g + T) == 0
    assert sp.simplify((m1 + m2) * g - 2 * T - (m2 - m1) ** 2 * g / (m1 + m2)) == 0
    assert sp.simplify((m1 + m2) * g - 2 * T - (m2 - m1) * a) == 0
    an = 0.02 / 1.02 * G
    # 差 20 g に 1 g の誤差があると g は 5% ずれる
    near((1 / 0.019 - 1 / 0.020) * 0.020 * 100, 5, 1); near((1 - 0.020 / 0.021) * 100, 5, 1)
    near(an, 0.192, 3); near(math.sqrt(2 / an), 3.2, 2); near(math.sqrt(2 / G), 0.45, 2)
    # B3
    r = 1e-5
    v = 2 * RHO_W * G * r**2 / (9 * MU_A)
    near(v, 1.2e-2, 2); near(RHO_A * v * r / MU_A, 8e-3, 1); near(1 / v, 80, 1)
    v = math.sqrt(8 * RHO_W * G * 1e-3 / (3 * 0.45 * RHO_A))
    near(v**2, 48.4, 3); near(v, 7.0, 2); near(RHO_A * v * 1e-3 / MU_A, 5e2, 1)
    vs = 2 * RHO_W * G * 1e-6 / (9 * MU_A)
    near(vs, 1.2e2, 2); near(RHO_A * vs * 1e-3 / MU_A, 8e3, 1)
    near((v / 6.49 - 1) * 100, 7, 1)
    big = v * math.sqrt(2.9)
    near(big, 12, 2); near(big / 9.17, 1.3, 2); near((big / 9.17) ** 2, 1.7, 2)
    near(math.sqrt(2) * 0.50, 0.71, 2)
    # B5
    assert 2500 * 800 > 1e5 * G
    assert abs(2500 * 1.609 - 4022) < 1
    sol = ivp(lambda t, y: [2500 * 800 / (1e5 - 800 * t) - G], 100, [0]).y[0, -1]
    near(sol, 3.0e3, 2); assert abs(sol - (4022 - 980)) < 3
    near(4022 - 490, 3.5e3, 2)
    near(2500 * 800 / 2e4 - G, 90, 2); near(2500 * 1600 / 2e4 - G, 190, 2); near((200 - G) / G, 19, 2)


# ---------- 演習 C, D ----------
def ex_c1():
    t = sp.symbols("t")
    m, g, ell = sp.symbols("m g ell", positive=True)
    x, y, vx, vy, lam = sp.symbols("x y v_x v_y lambda")
    L = m * (vx**2 + vy**2 + g * y) / (x**2 + y**2)

    def D(e, l):
        """運動方程式に沿う時間微分（張力の係数を l とする）。"""
        return (e.diff(x) * vx + e.diff(y) * vy + e.diff(vx) * (-l * x / m) + e.diff(vy) * (g - l * y / m))

    phi = x**2 + y**2 - ell**2
    assert lam not in D(phi, lam).free_symbols
    dd = sp.expand(D(D(phi, lam), lam))
    assert sp.simplify(sp.solve(dd, lam)[0] - L) == 0          # 2回の微分で lambda が決まる
    assert sp.simplify(D(D(phi, L), L)) == 0                    # phi'' = 0
    ldot = D(L, L)
    assert sp.simplify(ldot * (x**2 + y**2) - (3 * m * g * vy - 4 * L * (x * vx + y * vy))) == 0
    th, om = sp.symbols("theta omega")
    val = L.subs({x: ell * sp.sin(th), y: ell * sp.cos(th), vx: ell * om * sp.cos(th), vy: -ell * om * sp.sin(th)}, simultaneous=True)
    assert sp.simplify(val * ell - m * g * sp.cos(th) - m * ell * om**2) == 0
    # 数値：拘束条件に合わない初速から解くと phi が1次関数で変わる
    def f(t, z):
        l = (z[2] ** 2 + z[3] ** 2 + G * z[1]) / (z[0] ** 2 + z[1] ** 2)
        return [z[2], z[3], -l * z[0], G - l * z[1]]
    z0 = [math.sin(1.0), math.cos(1.0) + 0.01, 0.0, 0.02]
    p0 = z0[0] ** 2 + z0[1] ** 2 - 1
    dp0 = 2 * (z0[0] * z0[2] + z0[1] * z0[3])
    s = ivp(f, 5, z0)
    assert abs(s.y[0, -1] ** 2 + s.y[1, -1] ** 2 - 1 - p0 - 5 * dp0) < 1e-7


def ex_c2():
    m, M, g = sp.symbols("m M g", positive=True)
    al = sp.symbols("alpha", positive=True)
    ax, ay, AX, N = sp.symbols("a_x a_y A_X N")
    s = sp.solve([m * ax - N * sp.sin(al), m * ay - N * sp.cos(al) + m * g, M * AX + N * sp.sin(al),
                  ay + (ax - AX) * sp.tan(al)], [ax, ay, AX, N], dict=True)[0]
    den = M + m * sp.sin(al) ** 2
    assert sp.simplify(s[N] - m * M * g * sp.cos(al) / den) == 0
    assert sp.simplify(s[AX] + m * g * sp.sin(al) * sp.cos(al) / den) == 0
    rel = (M + m) * sp.sin(al) * g / den
    assert sp.simplify((s[ax] - s[AX]) / sp.cos(al) - rel) == 0
    assert sp.simplify(sp.limit(rel, M, sp.oo) - g * sp.sin(al)) == 0
    assert sp.simplify(rel.subs(M, 0) - g / sp.sin(al)) == 0
    assert sp.simplify(sp.simplify(s[ax]).subs(M, 0)) == 0 and sp.simplify(sp.simplify(s[ay]).subs(M, 0) + g) == 0
    R = M * g + s[N] * sp.cos(al)
    assert sp.simplify((M + m) * g - R - m * (M + m) * sp.sin(al) ** 2 * g / den) == 0


def ex_d1():
    t, m, g, gam, c, e = sp.symbols("t m g gamma c epsilon", positive=True)
    v = g * t - gam * g * t**2 / (2 * m) - c * g**2 * t**3 / (3 * m)
    X = g * t**2 / 2 - gam * g * t**3 / (6 * m) - c * g**2 * t**4 / (12 * m)
    assert sp.simplify(X.diff(t) - v) == 0
    res = (m * v.diff(t) - m * g + gam * v + c * v**2).subs({gam: e * gam, c: e * c}, simultaneous=True)
    assert sp.simplify(sp.expand(res).coeff(e, 0)) == 0 and sp.simplify(sp.expand(res).coeff(e, 1)) == 0
    assert 1**2 + (-2) ** 2 + 1**2 == 6
    y = sp.symbols("y")
    vs = sp.sqrt(m * g / c)
    assert sp.simplify((m * g - gam * vs * y - c * vs**2 * y**2) / (m * g)
                       - (1 - gam / sp.sqrt(m * g * c) * y - y**2)) == 0
    # Pi*s = gamma*t/m（s = g t/v_*）。落ち始めの展開が使えるのは s と Pi*s がともに小さいとき
    assert sp.simplify(gam / sp.sqrt(m * g * c) * g * t / vs - gam * t / m) == 0

    def dist(Pi, s1, **kw):
        """無次元の距離 X g/v_*^2 と速さ v/v_*。"""
        return ivp(lambda s, z: [z[1], 1 - Pi * z[1] - z[1] ** 2], s1, [0, 0], **kw).y[:, -1]

    approx = lambda Pi, s: s**2 / 2 - Pi * s**3 / 6 - s**4 / 12
    assert abs(dist(0.1, 0.1)[0] / approx(0.1, 0.1) - 1) < 1e-4
    assert dist(10, 0.3)[0] < 0.5 * 0.3**2 / 2 and approx(10, 0.3) < 0     # s だけが小さくても使えない
    # 遅れ L = (v^2/g) log(1+q)/q。運動方程式の数値解の切片と比べる（m=g=1）
    q = sp.symbols("q", positive=True)
    for gg, cc in ((0.0, 1.0), (0.25, 0.75), (0.5, 0.5), (0.75, 0.25), (1.0, 0.0), (1.0, 0.1)):
        vi = 1 / gg if cc == 0 else (-gg + math.sqrt(gg**2 + 4 * cc)) / (2 * cc)
        th = cc * vi**2
        L = vi**2 * (math.log1p(th) / th if th > 0 else 1.0)
        x = ivp(lambda s, z: [z[1], 1 - gg * z[1] - cc * z[1] ** 2], 30, [0, 0]).y[0, -1]
        assert abs(vi * 30 - x - L) < 1e-6
    # log(1+q)/q は 0<q<=1 で狭義に減る（導関数の分子 q/(1+q)-log(1+q) は q=0 で 0、導関数 -q/(1+q)^2 < 0）
    num = q / (1 + q) - sp.log(1 + q)
    assert num.subs(q, 0) == 0 and sp.simplify(num.diff(q) + q / (1 + q) ** 2) == 0
    near(1 - math.log(2), 0.31, 2)
    # Pi=10 で s<=0.1 のデータ（誤差は最後の距離の0.1%）：gamma はよく決まるが c はほとんど決まらない
    ss = np.linspace(0.1 / 30, 0.1, 30)
    sig = 1e-3 * dist(10, 0.1)[0]
    curve = lambda ga, cq: ivp(lambda s, z: [z[1], 1 - ga * z[1] - cq * z[1] ** 2], 0.1, [0, 0], t_eval=ss).y[0]
    J = np.column_stack([(curve(10 * 1.001, 1) - curve(10 * 0.999, 1)) / 0.002,
                         (curve(10, 1.1) - curve(10, 0.9)) / 0.2])          # 相対変化あたり
    sd = np.sqrt(np.diag(np.linalg.inv(J.T @ J))) * sig
    assert sd[0] < 0.03 and sd[1] > 1


if __name__ == "__main__":
    for fn in (kinematics, laws, examples, pendulum, falls, determinism, ex_ab, ex_c1, ex_c2, ex_d1):
        fn()
        print("ok", fn.__name__)
    print("python", platform.python_version(), "numpy", np.__version__, "scipy", scipy.__version__, "sympy", sp.__version__)
