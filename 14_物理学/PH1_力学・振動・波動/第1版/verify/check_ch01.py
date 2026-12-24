"""第1章「次元解析・単位・無次元化・スケーリング則」の本文と解答の数値・恒等式・有限の反例を assert で確かめる。

使い方: python verify/check_ch01.py   （不一致があれば AssertionError で非0終了）

不等式は有限個の格子点で確かめるだけなので、命題の証明の代わりにはならない。
"""
import math
import platform

import mpmath as mp
import numpy as np
import scipy
import sympy as sp
from scipy.integrate import quad, solve_ivp
from scipy.special import ellipk

pi = math.pi
KB, KBT = 1.380649e-23, 1.380649e-23 * 300
G, MU, RHO = 9.8, 1.0e-3, 1.0e3


def near(value, printed, digits):
    """value を有効数字 digits 桁に丸めると printed になるか。"""
    got = float(f"{value:.{digits - 1}e}")
    assert math.isclose(got, printed, rel_tol=1e-9), (value, printed)


def rank_ker(rows):
    a = sp.Matrix(rows)
    return a, a.rank(), a.nullspace()


# ---------- 1.1 物理量 ----------
def quantities():
    near(KBT, 4.14e-21, 3)
    near(KBT / (1e-12 * 1e-9), 4.14, 3)
    near(KBT / 1.602176634e-19 * 1e3, 25.9, 3)
    near(0.10 * G, 0.98, 2)
    assert abs(1.0e5 * 1e-4 / G - 1) < 0.05            # 大気圧は 1 cm^2 に 1 kg の重さ
    assert math.isclose(1e-3 * 3600, 3.6)
    near(4 / 3 * pi * (1e-3) ** 3 * RHO, 4e-6, 1)       # 直径 2 mm の雨粒
    near(24 * 3600, 8.6e4, 2)
    near(365.25 * 86400, 3.2e7, 2)
    near(2000 * 4184, 8e6, 1)


# ---------- 1.2 π定理 ----------
def pi_theorem():
    a, r, ker = rank_ker([[0, 0, 1, 0, 0], [0, 1, 0, 1, 0], [1, 0, 0, -2, 0]])
    assert r == 3 and len(ker) == 2
    for c in ([1, sp.Rational(-1, 2), 0, sp.Rational(1, 2), 0], [0, 0, 0, 0, 1]):
        assert a * sp.Matrix(c) == sp.zeros(3, 1)
    # 反例: 応力・圧力・長さ・力
    a, r, ker = rank_ker([[1, 1, 0, 1], [-1, -1, 1, 1], [-2, -2, 0, -2]])
    assert r == 2 and len(ker) == 2 and a.row(2) == -2 * a.row(0)
    for c in ([1, -1, 0, 0], [0, -1, -2, 1]):
        assert a * sp.Matrix(c) == sp.zeros(3, 1)
    # (ker A)^perp = im A^T を乱数でない整数行列で確認
    a = sp.Matrix([[1, 2, 0, -1, 3], [0, 1, 1, 0, -2], [1, 3, 1, -1, 1]])
    k = sp.Matrix.hstack(*a.nullspace())
    assert a.rank() == 2 and (a * k) == sp.zeros(3, k.shape[1])
    assert k.T.nullspace() and sp.Matrix.hstack(a.T, *k.T.nullspace()).rank() == a.rank()
    # 球の抵抗 F, mu, r0, v, rho
    a, r, ker = rank_ker([[1, 1, 0, 0, 1], [1, -1, 1, 1, -3], [-2, -1, 0, -1, 0]])
    assert r == 3 and len(ker) == 2
    for c in ([1, -1, -1, -1, 0], [0, -1, 1, 1, 1]):
        assert a * sp.Matrix(c) == sp.zeros(3, 1)
    # (H2)を外した反例: s=4.9t^2 は cm で 490t^2
    assert math.isclose(4.9 * 100, 490)
    # 周期: 楕円積分と運動方程式の数値解
    ratio = lambda deg: 2 / pi * ellipk(math.sin(math.radians(deg) / 2) ** 2)
    for deg, v in [(10, 1.002), (22.5, 1.010), (30, 1.017), (45, 1.040), (90, 1.180), (150, 1.762)]:
        near(ratio(deg), v, 4)
    ev = lambda t, y: y[0]
    ev.terminal, ev.direction = True, -1
    s = solve_ivp(lambda t, y: [y[1], -math.sin(y[0])], (0, 20), [pi / 2, 0], events=ev, rtol=1e-11, atol=1e-12)
    assert abs(4 * s.t_events[0][0] / (2 * pi) - ratio(90)) < 1e-7
    assert abs(ratio(10) - (1 + math.radians(10) ** 2 / 16)) < 1e-5
    near(2 * pi * math.sqrt(1 / G), 2.0, 2)
    near(1.180 / 1.040, 1.13, 3)
    near(1.040 / 1.010, 1.03, 3)
    near(math.sqrt(6), 2.4, 2)


# ---------- 1.3 レイノルズ数と微小球 ----------
def bead():
    r0 = 0.5e-6
    gam = 6 * pi * MU * r0
    m = 4 / 3 * pi * r0 ** 3 * RHO
    near(gam, 9.42e-9, 3)
    near(6 * 3.1416e-3 * 0.5e-6, 9.42e-9, 3)
    near(m, 5.24e-16, 3)
    near(m / gam, 5.6e-8, 2)
    near(5.24e-16 / 9.42e-9, 5.6e-8, 2)                 # 本文に印刷した数字どうしの割り算
    near(4.14e-21 / 9.42e-9, 4.4e-13, 2)
    near(30e-6 * m / gam, 1.7e-12, 2)
    near(RHO * 30e-6 * r0 / MU, 1.5e-5, 2)
    near(KBT / gam, 4.4e-13, 2)
    near(math.sqrt(2 * 0.44), 0.9, 1)
    # 密度が水の2倍の球：重さから浮力を引いた残りは、水と同じ密度の球の重さに等しい
    net = 4 / 3 * pi * r0 ** 3 * (2 * RHO - RHO) * G
    near(net, 5.1e-15, 2)
    near(5.2e-16 * G, 5.1e-15, 2)
    near(net * 1e-6 / KBT, 1.2, 2)
    assert 0.98 / KBT > 1e20
    near(1e-11 / (30e-6 * m / gam), 6, 1)                # パーセルの距離 0.1 Å との比
    for size, v, lg in [(1e-6, 30e-6, -4.52), (1e-4, 1e-3, -1), (0.03, 0.1, 3.48), (1, 1, 6), (300, 10, 9.48)]:
        assert abs(math.log10(RHO * v * size / MU) - lg) < 0.01
    # 弱いばね
    k = 1.0e-5
    eps = m * k / gam ** 2
    near(k * 1e-6, 1.0e-11, 2)
    near(gam / k, 9.4e-4, 2)
    near(eps, 5.9e-5, 2)
    near(4 * eps * 100, 0.02, 1)
    near(2 * m / gam * 1e6, 0.11, 2)
    assert 8000 < (gam / k) / (2 * m / gam) < 9000
    return m / gam, eps


def water_lag():
    """水の流れの遅れ。線形化した流体の方程式での、密度が水と同じ球の運動。

    ラプラス変換した抵抗力は gamma*v*(1+sqrt(s*tw)+s*tw/9)、tw=rho*r0^2/mu、m/gamma=(2/9)*tw。
    時間を tw、長さを v0*tw で測る。
    """
    r0, v0, k = 0.5e-6, 30e-6, 1.0e-5
    gam, m = 6 * pi * MU * r0, 4 / 3 * pi * r0 ** 3 * RHO
    tw = RHO * r0 ** 2 / MU
    near(tw, 2.5e-7, 2)
    assert math.isclose(m / gam, 2 / 9 * tw)
    inv = lambda F, T: float(mp.invertlaplace(F, T, method="talbot"))
    # 一定の力で定常に動いていた球の力を時刻0で切る。v/v0 の変換は (1-Y)/s、Y=1/(1+sqrt(s)+s/3)
    Y = lambda s: 1 / (1 + mp.sqrt(s) + s / 3)
    dist = lambda t: v0 * tw * inv(lambda s: (1 - Y(s)) / s ** 2, t / tw)
    near(dist(1e-6), 1.3e-11, 2)
    near(dist(1.0), 1.7e-8, 2)
    assert abs(dist(1.0) / (2 * v0 * math.sqrt(tw * 1.0 / pi)) - 1) < 0.01     # 長い時間の漸近式
    near(1e-6 / dist(1.0), 60, 1)
    # 時間領域の差分でも確かめる: (1/3)v' + int_0^T v'(s)/sqrt(pi(T-s)) ds + v = 0, v(0)=1
    T, n = 4.0, 2000
    h = T / n
    q = 2 / math.sqrt(pi) * np.diff(np.sqrt(np.arange(n + 1) * h)) / h
    v, d = np.ones(n + 1), np.empty(n)
    for j in range(n):
        hist = float(np.dot(q[1:j + 1][::-1], d[:j]))
        d[j] = -(hist + v[j]) / (1 / (3 * h) + q[0] + 1)
        v[j + 1] = v[j] + d[j]
    X = h * (v.sum() - 0.5 * (v[0] + v[-1]))
    assert abs(X - dist(T * tw) / (v0 * tw)) < 2e-3
    # 例: 弱いばね。静止から放す。時間を gamma/k で測り、a=tw*k/gamma
    a = tw * k / gam
    near(1 / a, 4e3, 1)
    Z = lambda s: 1 + mp.sqrt(a * s) + a * s / 3
    dev = [abs(inv(lambda s: Z(s) / (s * Z(s) + 1), T) - math.exp(-T)) for T in np.arange(0.05, 6, 0.05)]
    near(100 * max(dev), 0.7, 1)


# ---------- 1.4 初期層 ----------
def sol(t, eps, beta, y0=1.0):
    R = math.sqrt(1 - 4 * eps)
    lp, lm = (-1 + R) / (2 * eps), (-1 - R) / (2 * eps)
    cm = (lp * y0 - beta) / (lp - lm)
    cp = y0 - cm
    a, b = np.exp(lp * t), np.exp(lm * t)
    return cp * a + cm * b, cp * lp * a + cm * lm * b


def layer():
    assert 16 / 9 / math.e + 8 / 3 <= 4
    assert 32 / 9 + 16 / 9 + 16 / 9 / math.e <= 6 and 8 / 3 <= 3
    # 厳密解の式そのものを数値解と比べる
    num = solve_ivp(lambda t, y: [y[1], -(y[1] + y[0]) / 0.1], (0, 5), [1, 2], rtol=1e-11, atol=1e-13, t_eval=[0.05, 1, 5])
    assert np.max(np.abs(num.y - np.array(sol(num.t, 0.1, 2.0)))) < 1e-8
    t = np.concatenate([np.linspace(0, 0.02, 4001), np.linspace(0.02, 15, 60001)])
    for eps in [3 / 16, 0.1, 0.03, 0.01, 1e-3, 1e-4]:
        for beta in [-10, -1, 0, 1, 10]:
            y, dy = sol(t, eps, beta)
            assert np.all(np.abs(y - np.exp(-t)) <= (4 + 2 * abs(beta)) * eps + 1e-12)
            bound = (6 + 3 * abs(beta)) * eps + (2 + 1.5 * abs(beta)) * np.exp(-3 * t / (4 * eps))
            assert np.all(np.abs(dy + np.exp(-t)) <= bound + 1e-12)
    # (H2)を外した反例: beta=b/eps なら (1+b)e^-t に近づく
    for b in (0.5, 2.0):
        y, _ = sol(np.array([0.5, 1.0, 3.0]), 1e-6, b / 1e-6)
        assert np.max(np.abs(y - (1 + b) * np.exp(-np.array([0.5, 1.0, 3.0])))) < 1e-4
        # 不等式そのものは成り立つが、差は0に近づかない
        s = np.linspace(0, 10, 200001)
        for eps in (0.1, 0.01, 0.001):
            z, _ = sol(s, eps, b / eps)
            gap = np.max(np.abs(z - np.exp(-s)))
            assert 0.8 * b < gap <= 4 * eps + 2 * b
    near(2 / ((1 + math.sqrt(0.96)) / 0.02), 0.0202, 3)


# ---------- 1.5 相似則・爆風・拡散 ----------
def similar():
    near(5.20 ** 1.5, 11.9, 3)
    # 相似則: U=x^4 (s=4) で c=2 倍の軌道は c^(1-s/2)=1/2 倍の時間
    f = lambda t, y: [y[1], -4 * y[0] ** 3]
    a = solve_ivp(f, (0, 2), [1, 0.3], rtol=1e-11, atol=1e-12, dense_output=True).sol
    b = solve_ivp(f, (0, 1), [2, 0.3 * 2 * 2], rtol=1e-11, atol=1e-12, dense_output=True).sol
    tt = np.linspace(0, 1, 50)
    assert np.max(np.abs(b(tt)[0] - 2 * a(2 * tt)[0])) < 1e-7
    # 爆風
    E = 1.25 * 130 ** 5 / 0.025 ** 2
    near(E, 7.4e13, 2)
    assert 17500 < E / 4.184e9 < 18500 and abs(E / 4.184e9 / 16800 - 1) < 0.1
    near(1.0e5 * 130 ** 3 / E, 3e-3, 1)
    near((E / 1.0e5) ** (1 / 3), 900, 1)
    assert 10 <= math.log10(1.25 * 130 * (130 / 0.025) / 1.8e-5) < 11
    # テイラーの表3：E は K=C^(-5) に比例する（K は比熱比で決まる定数）
    near(0.856 ** -0.2, 1.03, 3)
    for K, tons in [(1.727, 34000), (0.487, 9500)]:
        assert abs(16800 * K / 0.856 / tons - 1) < 0.01
    # 拡散の解
    x, t, D, N = sp.symbols("x t D N", positive=True)
    n = N / sp.sqrt(4 * sp.pi * D * t) * sp.exp(-x ** 2 / (4 * D * t))
    assert sp.simplify(sp.diff(n, t) - D * sp.diff(n, x, 2)) == 0
    assert sp.simplify(2 * sp.integrate(n, (x, 0, sp.oo)) - N) == 0
    assert sp.simplify(2 * sp.integrate(x ** 2 * n, (x, 0, sp.oo)) / N - 2 * D * t) == 0
    near(1e3 / 60, 17, 2)
    near(1e9 / 3.156e7, 30, 1)
    near(2 ** 2 / 8, 0.5, 1)
    near(0.5 / 1200, 4e-4, 1)
    near(87 / 7.7, 11, 2)
    assert math.isclose(4.0 * 0.25, 1.0)                # 模型: 長さ1/4、風速4倍で v*r0 は同じ


# ---------- 演習 ----------
def exercises(tau_m, eps_bead):
    # A1
    a, r, ker = rank_ker([[0, 0, 0, 1], [1, 1, 1, -3], [-1, 0, -2, 0]])
    assert r == 3 and a * sp.Matrix([1, -sp.Rational(1, 2), -sp.Rational(1, 2), 0]) == sp.zeros(3, 1)
    # A2
    near(2000 * 4184 / 86400, 97, 2)
    near(6 * 8 / 4.14, 12, 2)
    # A3
    assert math.isclose(math.log(2) / math.log(8), 1 / 3)
    near(math.log(200) / math.log(800), 0.79, 2)
    near(1 / 0.3, 3.3, 2)
    # A4
    near(RHO * 30e-6 * 1e-6 / MU, 3e-5, 1)
    near(RHO / 3e-5, 3e7, 1)
    # B1
    a, r, ker = rank_ker([[0, 1, 1, 0], [1, 1, 0, 1], [0, -2, -2, 0]])
    assert r == 2
    for c in ([1, -1, 1, 0], [0, 1, -1, -1]):
        assert a * sp.Matrix(c) == sp.zeros(3, 1)
    # B2
    near(math.sqrt(0.073 / (RHO * 1e-9)), 2.7e2, 2)
    near(8 ** -0.5, 0.35, 2)
    near(math.sqrt(0.073 / (RHO * G)), 2.7e-3, 2)
    near(RHO * G * 1e-6 / 0.073, 0.13, 2)
    # B3: 無次元化した式が元の式と一致するか（数値解で比較）。階数も確認
    kp, km, al, ka, dm, dp = 0.3, 0.7, 5.0, 2.0, 1.5, 0.2
    A = sp.Matrix([[-1, -1, -1, -1, -1, -1], [0, 0, 1, -1, 0, 0], [0, 0, 0, 1, 0, 0]])
    assert A.rank() == 3
    s1 = solve_ivp(lambda t, y: [kp * (1 - y[0]) - km * y[0], al * y[0] - dm * y[1], ka * y[1] - dp * y[2]],
                   (0, 7), [0.1, 1, 3], rtol=1e-10, atol=1e-12).y[:, -1]
    m0, p0, eta = al / dm, al * ka / (dm * dp), dp / dm
    s2 = solve_ivp(lambda t, y: [kp / dp * (1 - y[0]) - km / dp * y[0], (y[0] - y[1]) / eta, y[1] - y[2]],
                   (0, 7 * dp), [0.1, 1 / m0, 3 / p0], rtol=1e-10, atol=1e-12).y[:, -1]
    assert np.allclose(s1, s2 * np.array([1, m0, p0]), rtol=1e-6)
    near(5 / 100, 0.05, 1)
    # 準定常近似 M=z は、K± が 1/eta と同じ桁だと崩れる（初期値はすべて0）
    gaps = []
    for K in (1.0, 20.0):
        r = solve_ivp(lambda t, y: [K * (1 - y[0]) - K * y[0], (y[0] - y[1]) / 0.05], (0, 3), [0, 0],
                      rtol=1e-9, atol=1e-12, max_step=0.01)
        gaps.append(np.max(np.abs(r.y[0] - r.y[1])))
    assert gaps[0] < 0.05 and gaps[1] > 0.2
    # B4
    near(1e12 / 10 / 3.156e7, 3e3, 1)
    near(1e6 / 86400, 12, 2)
    # B5
    gam = 6 * pi * 1.8e-5 * 0.020
    near(gam, 6.8e-6, 2)
    near(math.sqrt(1 / G), 0.32, 2)
    dl = gam / 0.10 * math.sqrt(1 / G)
    near(dl, 2.2e-5, 2)
    v = 0.10 * math.sqrt(G)
    near(v, 0.31, 2)
    near(1.2 * v * 0.020 / 1.8e-5, 4e2, 1)
    near(1.2 * 0.020 ** 2 * v ** 2, 4.7e-5, 2)
    ratio = 1.2 * 0.020 ** 2 * v ** 2 / (0.10 * G * 0.10)
    near(ratio, 5e-4, 1)
    assert ratio / dl > 20
    # C1
    assert (2 + 4) / (1 + 1) == 3
    near((200 + 200 ** 2) / (100 + 100 ** 2), 3.98, 3)
    # C2
    assert 16 / 3 + 16 / 9 / math.e < 6
    t = np.concatenate([np.linspace(0, 0.05, 20001), np.linspace(0.05, 15, 60001)])
    for eps in [3 / 16, 0.1, 0.01, 1e-3]:
        y, _ = sol(t, eps, 1 / eps, y0=0.0)
        assert np.all(np.abs(y - np.exp(-t)) <= 6 * eps + 2 * np.exp(-3 * t / (4 * eps)) + 1e-12)
        R = math.sqrt(1 - 4 * eps)
        ts = eps / R * math.log((1 + R) / (1 - R))
        assert abs(sol(np.array([ts]), eps, 1 / eps, y0=0.0)[1][0]) < 1e-9 / eps
        assert abs(t[np.argmax(y)] - ts) < 5e-4
        lhs = ts / (eps * math.log(1 / eps))
        assert math.isclose(lhs, (1 + 2 * math.log((1 + R) / 2) / math.log(1 / eps)) / R)
    lg = 5 * 2.303 - 1.775
    near(lg, 9.74, 3)
    near(5.6e-8 * lg, 5.5e-7, 2)
    R = math.sqrt(1 - 4 * eps_bead)
    exact = tau_m / R * math.log((1 + R) / (1 - R))
    assert abs(exact / 5.5e-7 - 1) < 0.03
    # C3
    x, t = sp.symbols("x t", positive=True)
    N, ka = sp.Rational(3), sp.Rational(2)
    xi = x / (N * ka * t) ** sp.Rational(1, 3)
    xi0sq = sp.Integer(9) ** sp.Rational(2, 3)
    u = (N ** 2 / (ka * t)) ** sp.Rational(1, 3) * (xi0sq - xi ** 2) / 12
    assert sp.simplify(sp.diff(u, t) - ka * sp.diff(u ** 2, x, 2)) == 0
    val = quad(lambda s: (9 ** (2 / 3) - s * s) / 12, -9 ** (1 / 3), 9 ** (1 / 3))[0]
    assert abs(val - 1) < 1e-12
    near(9 ** (1 / 3), 2.08, 3)
    # D1: 形だけ違う初期分布（w=D=1, t=1/4 での x=0 の値）
    peak = 1 / math.sqrt(4 * pi * 0.25)
    near(peak, 0.56, 2)
    near(peak * math.exp(-1 / (4 * 0.25)), 0.21, 2)
    # D1: 分子が割合 lam で消える場合
    xx, tt, DD, lam = sp.symbols("xx tt DD lam", positive=True)
    g0 = sp.exp(-xx ** 2 / (4 * DD * tt)) / sp.sqrt(4 * sp.pi * DD * tt) * sp.exp(-lam * tt)
    assert sp.simplify(sp.diff(g0, tt) - DD * sp.diff(g0, xx, 2) + lam * g0) == 0
    # D1: 台が [-w,w] の初期分布（箱型と、重心が原点でない箱型）
    D, w = 1.0, 1.0
    Gk = lambda x, t: np.exp(-x * x / (4 * D * t)) / math.sqrt(4 * pi * D * t)
    err = {}
    for name, (lo, hi) in {"centered": (-1.0, 1.0), "shifted": (0.0, 1.0)}.items():
        ys = lo + (np.arange(200) + 0.5) * (hi - lo) / 200
        for T in (10.0, 40.0, 160.0):
            X = np.linspace(-12 * math.sqrt(2 * D * T), 12 * math.sqrt(2 * D * T), 6001)
            nn = Gk(X[:, None] - ys[None, :], T).mean(axis=1)
            e = np.sum(np.abs(nn - Gk(X, T))) * (X[1] - X[0])
            assert e <= w / math.sqrt(pi * D * T)
            err[name, T] = e
    for name, p in (("centered", 1.0), ("shifted", 0.5)):
        assert abs(math.log(err[name, 40.0] / err[name, 160.0]) / math.log(4) - p) < 0.05


if __name__ == "__main__":
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}, "
          f"SymPy {sp.__version__}, mpmath {mp.__version__}")
    quantities()
    pi_theorem()
    tm, eb = bead()
    water_lag()
    layer()
    similar()
    exercises(tm, eb)
    print("check_ch01: all assertions passed")
